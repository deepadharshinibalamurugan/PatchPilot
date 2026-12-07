"""Isolated sandbox for trying patches without touching the real repo.

    with SandboxSession(repo_root) as sandbox:
        ctx = ASTExtractor(sandbox.sandbox_dir).extract("calc.py", 18)
        sandbox.apply_context_patch(ctx, fixed_source)
        result = sandbox.run_tests()          # TestRunner inside the copy
        print(sandbox.generate_unified_diff())
        if result.passed:
            sandbox.promote_to_repo()         # the ONLY call that writes to repo_root

What this is: *filesystem* isolation. Edits and test runs happen in a temp copy (or a throwaway
git worktree), so the original is untouched until ``promote_to_repo()``. What it is not: a
security boundary. Tests still run as your user, with your network and interpreter; if the
project is installed in editable mode, imports can still resolve to the original. Process /
container isolation is a separate layer.

Safety rules baked in:
  * ``promote_to_repo`` refuses unless the *current* sandbox state passed a test run
    (``run_tests`` / ``mark_verified``), and refuses if the original changed since the copy.
  * Only files modified through ``apply_function_patch`` are diffed or promoted; stray artifacts
    written by test runs are never copied back.
  * Patches cannot escape the sandbox (``..``, absolute paths, symlinks pointing outside).
  * Cleanup is Windows-safe: it clears read-only flags and retries briefly on locks. If a tree
    still cannot be removed, that is logged and exposed as ``cleanup_error`` / ``leftover``
    (never raised from ``__exit__``, never silently ignored).

Quick try:  python -m core.sandbox demo_repo
"""

from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import io
import logging
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import tokenize
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Iterable, Literal, Mapping, Sequence

if TYPE_CHECKING:  # keep this module importable on its own
    from core.extractor import ExtractedContext
    from core.runner import RunResult, TestRunner

logger = logging.getLogger(__name__)

IsolationMode = Literal["copy", "git", "auto"]

# Never copied into a filesystem sandbox.
DEFAULT_IGNORE_PATTERNS: tuple[str, ...] = (
    ".git", "__pycache__", "*.pyc", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    ".tox", ".venv", "venv", "node_modules", ".DS_Store",
)
GIT_TIMEOUT_S = 60

# Cleanup retries: Windows briefly keeps files locked (antivirus, indexer, a just-exited process).
# Total worst-case wait is ~1.5s: 0.05 + 0.1 + 0.2 + 0.4 + 0.8.
RMTREE_ATTEMPTS = 6
RMTREE_BASE_DELAY_S = 0.05
_HAS_ONEXC = sys.version_info >= (3, 12)  # shutil.rmtree(onexc=) replaced onerror= in 3.12

# Splits on \r\n, \r and \n only - exactly how `ast` numbers lines (str.splitlines() would also
# split on \x0c, \u2028, ... and shift every line number after them).
_LINE_RE = re.compile(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+")


# --------------------------------------------------------------------------- errors / results
class SandboxError(Exception):
    """Base class for sandbox failures."""


class PatchError(SandboxError):
    """A patch could not be applied (bad range, drifted source, syntax error, path escape...)."""


class PromotionError(SandboxError):
    """Promotion to the real repo failed."""


class PromotionRefused(PromotionError):
    """The current sandbox state has not been verified by a passing test run."""


class PromotionConflict(PromotionError):
    """The original file changed after the sandbox was created; promoting would clobber it."""


@dataclass(frozen=True)
class PatchResult:
    rel_path: str
    start_line: int  # range that was replaced (1-indexed, inclusive, pre-patch numbering)
    end_line: int
    new_end_line: int  # last line of the replacement, post-patch numbering
    line_delta: int  # new_line_count - old_line_count; shifts every later line in this file
    changed: bool  # False if the replacement was identical to the old text


@dataclass(frozen=True)
class PromotionResult:
    promoted: list[str]


# --------------------------------------------------------------------------- text helpers
def _split_lines(text: str) -> list[str]:
    return _LINE_RE.findall(text)


def _decode(data: bytes, label: str) -> tuple[str, str]:
    """Bytes -> (text, encoding), honouring BOMs and PEP 263 cookies; newlines untouched."""
    try:
        encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
        return data.decode(encoding), encoding
    except (SyntaxError, UnicodeDecodeError, LookupError) as exc:
        raise PatchError(f"Cannot decode {label}: {exc}") from exc


def _newline_style(lines: list[str]) -> str:
    for line in lines:
        for eol in ("\r\n", "\n", "\r"):
            if line.endswith(eol):
                return eol
    return "\n"


def _leading_ws(line: str) -> str:
    return line[: len(line) - len(line.lstrip(" \t"))]


def _block_text(lines: list[str]) -> str:
    return "\n".join(line.rstrip("\r\n") for line in lines)


def _clean_new_code(new_code: str) -> list[str]:
    """Split, strip line endings, drop leading/trailing blank lines."""
    lines = [l.rstrip("\r\n") for l in _split_lines(new_code)]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        raise PatchError("new_code is empty")
    return lines


def _reindent(lines: list[str], indent: str) -> list[str]:
    """Shift the block so its first line sits at ``indent`` (what the replaced code had).

    Works whether the model returned a dedented method or an already-indented one. Lines less
    indented than the first line (e.g. the body of a multi-line string) are left alone.
    """
    first = next(l for l in lines if l.strip())
    current = _leading_ws(first)
    if current == indent:
        return lines
    out: list[str] = []
    for line in lines:
        if not line.strip():
            out.append("")
        elif line.startswith(current):
            out.append(indent + line[len(current):])
        else:
            out.append(line)
    return out


def _sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except FileNotFoundError:
        return None


def _make_writable(path: str | os.PathLike[str]) -> None:
    """Clear the read-only flag (Windows) / add owner rwx bits (POSIX). Best effort, never raises."""
    try:
        mode = os.lstat(path).st_mode
        if stat.S_ISLNK(mode):  # deleting a symlink needs no permission on the link itself
            return
        extra = stat.S_IRUSR | stat.S_IWUSR | (stat.S_IXUSR if stat.S_ISDIR(mode) else 0)
        os.chmod(path, mode | extra)
    except (OSError, NotImplementedError):
        pass


def _write_atomic(path: Path, data: bytes) -> None:
    """Write via a sibling temp file + rename so a crash never leaves a half-written file."""
    tmp = path.with_name(f".{path.name}.pp-tmp")
    mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else None
    try:
        tmp.write_bytes(data)
        try:
            os.replace(tmp, path)
        except PermissionError:  # Windows refuses to replace a read-only file (copytree keeps the flag)
            _make_writable(path)
            os.replace(tmp, path)
        if mode is not None:
            os.chmod(path, mode)  # keep the original permissions (exec bit, read-only flag)
    finally:
        tmp.unlink(missing_ok=True)


def _on_rmtree_exc(func: object, path: str, exc: BaseException) -> None:
    """``rmtree`` error hook: clear read-only on the entry and its parent, retry the delete once.

    Anything that is not a permission problem propagates; a still-failing retry propagates to
    ``_rmtree_robust``, which retries the whole tree after a short pause.
    """
    if isinstance(exc, FileNotFoundError):
        return  # already gone
    if not isinstance(exc, PermissionError):
        raise exc
    _make_writable(path)
    _make_writable(os.path.dirname(path))
    if func in (os.unlink, os.remove, os.rmdir):
        try:
            func(path)  # type: ignore[operator]
        except FileNotFoundError:
            pass
    else:  # e.g. an unreadable directory: permissions are fixed now, the next full pass will work
        raise exc


def _rmtree_once(path: Path) -> None:
    if _HAS_ONEXC:
        shutil.rmtree(path, onexc=_on_rmtree_exc)
    else:  # Python 3.10 / 3.11
        shutil.rmtree(path, onerror=lambda func, p, exc_info: _on_rmtree_exc(func, p, exc_info[1]))


def _path_exists(path: Path) -> bool:
    try:
        return path.exists()
    except OSError:  # e.g. Windows "delete pending" can raise; treat as still present
        return True


def _rmtree_robust(path: Path) -> str | None:
    """Delete a directory tree, coping with read-only files and transient locks.

    Returns None on success, otherwise the last error as text (the tree is partly or fully
    still there). Does not raise for ordinary OS errors.
    """
    last = "directory still exists after removal"
    for attempt in range(RMTREE_ATTEMPTS):
        try:
            _rmtree_once(path)
        except FileNotFoundError:
            pass
        except OSError as exc:
            last = f"{type(exc).__name__}: {exc}"
        if not _path_exists(path):
            return None
        if attempt < RMTREE_ATTEMPTS - 1:
            time.sleep(RMTREE_BASE_DELAY_S * 2**attempt)
    return last


def _diff_side(lines: list[str]) -> list[str]:
    """Make a missing final newline visible to difflib, as `git diff` does."""
    if lines and not lines[-1].endswith(("\n", "\r")):
        return [*lines[:-1], lines[-1] + "\n\\ No newline at end of file\n"]
    return lines


# --------------------------------------------------------------------------- session
@dataclass
class SandboxSession:
    """Temporary isolated copy of ``repo_root``. Use as a context manager.

    ``isolation``:
      * ``"copy"`` (default): filesystem copy; works for any folder and includes uncommitted work.
      * ``"git"``: a throwaway ``git worktree`` on a new branch (fast for big repos). Needs a git
        repo with commits and a *clean* working tree, because a worktree only contains HEAD.
        Raises ``SandboxError`` otherwise.
      * ``"auto"``: try ``"git"``, silently fall back to ``"copy"``.

    ``keep_on_error=True`` leaves the sandbox on disk (and logs its path) when the ``with`` body
    raises, so you can inspect it.
    """

    repo_root: Path | str
    keep_on_error: bool = False
    isolation: IsolationMode = "copy"
    ignore_patterns: tuple[str, ...] = DEFAULT_IGNORE_PATTERNS
    temp_root: Path | str | None = None
    validate_syntax: bool = True  # reject .py patches that don't parse; nothing is written

    mode: str = field(init=False, default="")  # "copy" | "git" once started
    last_result: RunResult | None = field(init=False, default=None, repr=False)
    kept: bool = field(init=False, default=False)  # True if close() left the sandbox on disk
    cleanup_error: str | None = field(init=False, default=None)  # set if removal failed
    leftover: Path | None = field(init=False, default=None)  # temp dir that could not be removed

    _tmp_dir: Path | None = field(init=False, default=None, repr=False)
    _sandbox_dir: Path | None = field(init=False, default=None, repr=False)
    _baseline: dict[str, str | None] = field(init=False, default_factory=dict, repr=False)
    _originals: dict[str, bytes] = field(init=False, default_factory=dict, repr=False)  # pre-patch bytes
    _verified_fp: str | None = field(init=False, default=None, repr=False)
    _active: bool = field(init=False, default=False, repr=False)
    _git_top: Path | None = field(init=False, default=None, repr=False)
    _git_worktree: Path | None = field(init=False, default=None, repr=False)
    _git_branch: str | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        self.repo_root = Path(self.repo_root).resolve()

    # -- lifecycle ----------------------------------------------------------
    def __enter__(self) -> "SandboxSession":
        return self.start()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool:
        self.close(failed=exc_type is not None)
        return False  # never swallow the caller's exception

    @property
    def sandbox_dir(self) -> Path:
        """Root of the isolated copy; point ``TestRunner`` / ``ASTExtractor`` here."""
        if self._sandbox_dir is None:
            raise SandboxError("Sandbox not started; use `with SandboxSession(...)` or start()")
        return self._sandbox_dir

    def start(self) -> "SandboxSession":
        if self._active or self._sandbox_dir is not None:
            raise SandboxError("Sandbox already started")
        root: Path = self.repo_root  # type: ignore[assignment]
        if not root.is_dir():
            raise SandboxError(f"repo_root is not a directory: {root}")

        parent = Path(self.temp_root).resolve() if self.temp_root else None
        tmp = Path(tempfile.mkdtemp(prefix="patchpilot-sandbox-", dir=parent)).resolve()  # mode 0700
        self._tmp_dir = tmp
        try:
            if tmp.is_relative_to(root):  # copying a dir into itself would never terminate
                raise SandboxError(f"temp dir {tmp} is inside repo_root; choose another temp_root")

            sandbox_dir: Path | None = None
            if self.isolation in ("git", "auto"):
                try:
                    sandbox_dir = self._create_git_worktree(tmp)
                    self.mode = "git"
                except SandboxError as exc:
                    if self.isolation == "git":
                        raise
                    logger.info("git isolation unavailable (%s); using filesystem copy", exc)
            if sandbox_dir is None:
                sandbox_dir = tmp / (root.name or "repo")
                self._copy_repo(root, sandbox_dir)
                self.mode = "copy"

            self._sandbox_dir = sandbox_dir
            self._active = True
        except BaseException:
            self._release_resources()
            raise
        return self

    def close(self, failed: bool = False) -> None:
        """Remove temp resources (idempotent). Kept instead if ``failed and keep_on_error``."""
        if not self._active:
            return
        self._active = False
        if failed and self.keep_on_error:
            self.kept = True
            logger.warning("Sandbox kept for debugging: %s", self._sandbox_dir)
            if self._git_branch:
                logger.warning("It is a git worktree on branch %s (repo: %s); remove with "
                               "`git worktree remove --force` when done.", self._git_branch, self._git_top)
            return
        self._release_resources()

    # -- patching -----------------------------------------------------------
    def apply_function_patch(
        self,
        rel_file_path: str,
        start_line: int,
        end_line: int,
        new_code: str,
        *,
        expected_old_code: str | None = None,
    ) -> PatchResult:
        """Replace lines ``start_line..end_line`` (1-indexed, inclusive) of a sandbox file.

        Preserves the file's encoding/BOM, newline style (LF/CRLF) and whether it ends with a
        newline; re-indents ``new_code`` to the replaced block's indentation. If
        ``expected_old_code`` is given (e.g. ``ctx.source_code``) the current text of the range
        must match it, which catches line numbers that drifted after an earlier patch.

        Line numbers are pre-patch numbering: after a patch that changes the line count, re-extract
        (``ASTExtractor(sandbox.sandbox_dir)``) before patching again in the same file.
        """
        self._require_active()
        path, rel = self._resolve_in_sandbox(rel_file_path)
        data = path.read_bytes()
        text, encoding = _decode(data, rel)
        lines = _split_lines(text)

        if not (1 <= start_line <= end_line <= len(lines)):
            raise PatchError(f"{rel}: invalid range {start_line}-{end_line} (file has {len(lines)} lines)")
        old_block = lines[start_line - 1 : end_line]
        if expected_old_code is not None and _block_text(old_block) != expected_old_code.replace("\r\n", "\n").rstrip("\n"):
            raise PatchError(f"{rel}:{start_line}-{end_line} no longer matches the expected code "
                             "(stale line numbers? re-extract and retry)")

        newline = _newline_style(lines)
        new_lines = _reindent(_clean_new_code(new_code), _leading_ws(old_block[0]))
        replacement = [l + newline for l in new_lines]
        if not old_block[-1].endswith(("\n", "\r")):  # range ends at an unterminated last line
            replacement[-1] = new_lines[-1]

        new_text = "".join(lines[: start_line - 1] + replacement + lines[end_line:])
        if self.validate_syntax and path.suffix == ".py":
            try:
                ast.parse(new_text)
            except SyntaxError as exc:
                raise PatchError(f"{rel}: patch would not parse (line {exc.lineno}: {exc.msg}); nothing written") from exc

        self._baseline.setdefault(rel, hashlib.sha256(data).hexdigest())  # remember pre-patch state
        self._originals.setdefault(rel, data)  # ...and its bytes, so rollback() can restore it
        changed = new_text != text
        if changed:
            _write_atomic(path, new_text.encode(encoding))
        return PatchResult(
            rel_path=rel,
            start_line=start_line,
            end_line=end_line,
            new_end_line=start_line + len(replacement) - 1,
            line_delta=len(replacement) - len(old_block),
            changed=changed,
        )

    def apply_context_patch(self, context: ExtractedContext, new_code: str) -> PatchResult:
        """Convenience for the extractor -> fixer flow: patch exactly what was extracted."""
        return self.apply_function_patch(
            context.file_path, context.start_line, context.end_line, new_code,
            expected_old_code=context.source_code,
        )

    # -- inspection ---------------------------------------------------------
    def changed_files(self) -> list[str]:
        """Patched files whose sandbox content now differs from what was copied."""
        self._require_active()
        return sorted(rel for rel, base in self._baseline.items()
                      if _sha256(self.sandbox_dir / rel) != base)

    def generate_unified_diff(self, context_lines: int = 3) -> str:
        """Unified diff of original (``repo_root``) vs patched (sandbox); '' if nothing changed."""
        self._require_active()
        root: Path = self.repo_root  # type: ignore[assignment]
        chunks: list[str] = []
        for rel in self.changed_files():
            before = self._read_lines(root / rel, rel)
            after = self._read_lines(self.sandbox_dir / rel, rel)
            chunks.extend(difflib.unified_diff(
                _diff_side(before), _diff_side(after),
                fromfile=f"a/{rel}", tofile=f"b/{rel}", n=context_lines,
            ))
        return "".join(chunks)

    def checkpoint(self) -> dict[str, bytes]:
        """Snapshot every patched file's current content; hand it to ``rollback`` to undo later patches.

        Lets a retry loop discard one failed attempt without losing earlier accepted patches,
        even when they are in the same file.
        """
        self._require_active()
        return {rel: (self.sandbox_dir / rel).read_bytes() for rel in self._originals}

    def rollback(self, checkpoint: Mapping[str, bytes]) -> list[str]:
        """Restore patched files to ``checkpoint``. Files first patched *after* the checkpoint go
        back to their original content. Returns the files that were rewritten."""
        self._require_active()
        restored: list[str] = []
        for rel, original in self._originals.items():
            target = checkpoint.get(rel, original)
            path = self.sandbox_dir / rel
            if path.read_bytes() != target:
                _write_atomic(path, target)
                restored.append(rel)
        return sorted(restored)

    def diff_since(self, checkpoint: Mapping[str, bytes], context_lines: int = 3) -> str:
        """Unified diff of what changed since ``checkpoint`` (e.g. a single attempt's patch)."""
        self._require_active()
        chunks: list[str] = []
        for rel in sorted(self._originals):
            before = checkpoint.get(rel, self._originals[rel])
            after = (self.sandbox_dir / rel).read_bytes()
            if before == after:
                continue
            chunks.extend(difflib.unified_diff(
                _diff_side(_split_lines(_decode(before, rel)[0])),
                _diff_side(_split_lines(_decode(after, rel)[0])),
                fromfile=f"a/{rel}", tofile=f"b/{rel}", n=context_lines,
            ))
        return "".join(chunks)

    # -- verification & promotion ------------------------------------------
    def run_tests(self, runner: TestRunner | None = None) -> RunResult:
        """Run the test suite *inside the sandbox*; a pass unlocks ``promote_to_repo``."""
        self._require_active()
        if runner is None:
            from core.runner import TestRunner  # local import keeps sandbox.py self-contained

            runner = TestRunner()
        result = runner.run(self.sandbox_dir)
        self.last_result = result
        if result.passed:
            self.mark_verified(result)
        return result

    def mark_verified(self, result: RunResult) -> None:
        """Record that the sandbox's *current* contents passed (call right after the run)."""
        self._require_active()
        if not result.passed:
            raise PromotionRefused("Cannot verify: the test run did not pass")
        if not Path(result.target).resolve().is_relative_to(self.sandbox_dir):
            raise PromotionRefused(f"Cannot verify: that run targeted {result.target}, not this sandbox")
        self._verified_fp = self._fingerprint()

    def promote_to_repo(self, *, require_verified: bool = True, allow_conflicts: bool = False) -> PromotionResult:
        """Copy patched files back into ``repo_root``. Never called implicitly.

        Refuses unless the current sandbox state passed ``run_tests``/``mark_verified`` (any later
        edit invalidates that), and refuses if an original file changed since the sandbox was
        created. Files are staged first, then renamed into place.
        """
        self._require_active()
        changed = self.changed_files()
        if not changed:
            return PromotionResult(promoted=[])
        if require_verified and self._verified_fp != self._fingerprint():
            raise PromotionRefused("Sandbox state has not passed a test run; call run_tests() first "
                                   "(any edit after a passing run invalidates it)")

        root: Path = self.repo_root  # type: ignore[assignment]
        targets: dict[str, Path] = {}
        for rel in changed:
            dst = root / rel
            if dst.is_symlink() or not dst.resolve().is_relative_to(root):
                raise PromotionError(f"Refusing to overwrite {rel}: symlink or path outside the repo")
            if dst.exists() and not os.access(dst, os.W_OK):  # e.g. checked-in/locked files on Windows
                raise PromotionError(f"{rel} is read-only in the original repo; refusing to overwrite it")
            if not allow_conflicts and _sha256(dst) != self._baseline[rel]:
                raise PromotionConflict(f"{rel} changed in the original repo since the sandbox was "
                                        "created; re-run on a fresh sandbox (or allow_conflicts=True)")
            targets[rel] = dst

        staged: list[tuple[Path, Path]] = []
        try:
            for rel, dst in targets.items():
                tmp = dst.with_name(f".{dst.name}.pp-promote")
                shutil.copyfile(self.sandbox_dir / rel, tmp)
                shutil.copymode(dst if dst.exists() else self.sandbox_dir / rel, tmp)
                staged.append((tmp, dst))
        except OSError as exc:
            for tmp, _ in staged:
                tmp.unlink(missing_ok=True)
            raise PromotionError(f"Staging failed, repo untouched: {exc}") from exc

        for tmp, dst in staged:
            os.replace(tmp, dst)
        for rel in targets:  # the sandbox now matches the repo; later patches diff from here
            self._baseline[rel] = _sha256(self.sandbox_dir / rel)
        return PromotionResult(promoted=list(targets))

    # -- internals ----------------------------------------------------------
    def _require_active(self) -> None:
        if not self._active:
            raise SandboxError("Sandbox is not active (not started, or already closed)")

    def _resolve_in_sandbox(self, rel_file_path: str) -> tuple[Path, str]:
        if not rel_file_path or Path(rel_file_path).is_absolute():
            raise PatchError(f"Expected a repo-relative path, got {rel_file_path!r}")
        base = self.sandbox_dir
        resolved = (base / rel_file_path).resolve()  # follows symlinks
        if not resolved.is_relative_to(base):
            raise PatchError(f"{rel_file_path!r} resolves outside the sandbox")
        rel_path = resolved.relative_to(base)
        if ".git" in rel_path.parts:
            raise PatchError("Refusing to patch inside .git")
        if not resolved.is_file():
            raise PatchError(f"No such file in sandbox: {rel_file_path!r}")
        return resolved, rel_path.as_posix()

    @staticmethod
    def _read_lines(path: Path, label: str) -> list[str]:
        if not path.is_file():
            return []
        return _split_lines(_decode(path.read_bytes(), label)[0])

    def _fingerprint(self) -> str:
        digest = hashlib.sha256()
        for rel in self.changed_files():
            digest.update(f"{rel}\0{_sha256(self.sandbox_dir / rel)}\n".encode())
        return digest.hexdigest()

    def _copy_repo(self, src: Path, dst: Path) -> None:
        try:
            shutil.copytree(src, dst, symlinks=True, ignore=shutil.ignore_patterns(*self.ignore_patterns))
        except (OSError, shutil.Error) as exc:
            raise SandboxError(f"Could not copy {src}: {exc}") from exc

    def _git(self, *args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
        try:
            return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True,
                                  check=False, timeout=GIT_TIMEOUT_S)
        except (subprocess.TimeoutExpired, OSError) as exc:  # report as a failed command instead
            return subprocess.CompletedProcess(["git", *args], 1, "", f"{type(exc).__name__}: {exc}")

    def _create_git_worktree(self, tmp: Path) -> Path:
        root: Path = self.repo_root  # type: ignore[assignment]
        if shutil.which("git") is None:
            raise SandboxError("git is not installed")
        top_res = self._git("rev-parse", "--show-toplevel", cwd=root)
        if top_res.returncode != 0:
            raise SandboxError("not inside a git repository")
        top = Path(top_res.stdout.strip()).resolve()
        if self._git("rev-parse", "--verify", "HEAD", cwd=top).returncode != 0:
            raise SandboxError("git repository has no commits")
        status = self._git("status", "--porcelain", "--untracked-files=all", "--", ".", cwd=root)
        if status.returncode != 0 or status.stdout.strip():
            raise SandboxError("working tree has uncommitted changes (a worktree only contains HEAD)")

        worktree = tmp / "worktree"
        branch = f"patchpilot/sandbox-{uuid.uuid4().hex[:8]}"
        added = self._git("worktree", "add", "-b", branch, str(worktree), "HEAD", cwd=top)
        if added.returncode != 0:
            raise SandboxError(f"git worktree add failed: {added.stderr.strip()}")
        self._git_top, self._git_worktree, self._git_branch = top, worktree, branch
        return (worktree / root.relative_to(top)).resolve()

    def _release_resources(self) -> None:
        """Remove the worktree/branch (git mode) and the temp dir. Safe to call repeatedly.

        Never raises: this runs from ``__exit__`` and must not mask the caller's exception. If the
        temp dir cannot be fully removed (Windows lock, antivirus scan, a shell whose cwd is inside
        it...) that is logged and recorded in ``cleanup_error`` / ``leftover``, not swallowed.
        """
        top, worktree, branch, tmp = self._git_top, self._git_worktree, self._git_branch, self._tmp_dir
        if worktree is not None and top is not None:
            self._git("worktree", "remove", "--force", str(worktree), cwd=top)
        error = _rmtree_robust(tmp) if tmp is not None else None
        if top is not None:
            self._git("worktree", "prune", cwd=top)  # drop the registration once the dir is gone
            if branch:
                deleted = self._git("branch", "-D", branch, cwd=top)
                if deleted.returncode != 0:
                    logger.warning("Could not delete sandbox branch %s: %s", branch, deleted.stderr.strip())
        if error is not None and tmp is not None:
            self.cleanup_error, self.leftover = error, tmp
            logger.warning("Sandbox %s was not fully removed (%s). Close anything using files inside "
                           "it and delete it manually.", tmp, error)
        self._tmp_dir = self._git_worktree = self._git_top = self._git_branch = None


# --------------------------------------------------------------------------- CLI self-test
_DEMO_FILE = "calculator_and_orders.py"
_DEMO_PATCH = '''def average(numbers: Sequence[float]) -> float:
    """Return the arithmetic mean of ``numbers``.

    An empty sequence has an average of 0.0 (it must not raise).
    """
    if not numbers:
        return 0.0
    return sum(numbers) / len(numbers)
'''


def main(argv: Sequence[str] | None = None) -> int:
    from core.extractor import ASTExtractor  # CLI-only imports

    parser = argparse.ArgumentParser(description="Sandbox self-test: patch `average` in a sandbox only.")
    parser.add_argument("target", nargs="?", default=os.environ.get("PATCHPILOT_TARGET_REPO", "demo_repo"))
    parser.add_argument("--isolation", choices=["copy", "git", "auto"], default="copy")
    parser.add_argument("--run-tests", action="store_true", help="also run pytest inside the sandbox")
    args = parser.parse_args(argv)

    repo = Path(args.target).resolve()
    original = repo / _DEMO_FILE
    if not original.is_file():
        print(f"{_DEMO_FILE} not found in {repo}; this self-test targets demo_repo.", file=sys.stderr)
        return 2

    checks: list[tuple[str, bool]] = []

    def check(name: str, ok: bool) -> None:
        checks.append((name, ok))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")

    hash_before = _sha256(original)
    def_line = next(n.lineno for n in ast.walk(ast.parse(original.read_text()))
                    if isinstance(n, ast.FunctionDef) and n.name == "average")

    with SandboxSession(repo, isolation=args.isolation) as sandbox:
        sandbox_dir = sandbox.sandbox_dir
        print(f"Sandbox ({sandbox.mode}): {sandbox_dir}\n")

        ctx = ASTExtractor(sandbox_dir).extract(_DEMO_FILE, def_line)
        result = sandbox.apply_context_patch(ctx, _DEMO_PATCH)
        print(f"Patched {result.rel_path}:{result.start_line}-{result.end_line} "
              f"(line delta {result.line_delta:+d})\n")

        print("Unified diff (original vs sandbox):\n")
        print(sandbox.generate_unified_diff() or "(no changes)")

        patched = ASTExtractor(sandbox_dir).extract(_DEMO_FILE, def_line).source_code
        untouched = ASTExtractor(repo).extract(_DEMO_FILE, def_line).source_code
        print("Checks:")
        check("sandbox copy contains the patched `average`", "if not numbers" in patched)
        check("original repo source still has the bug", "if not numbers" not in untouched)
        check("original file bytes unchanged (sha256)", _sha256(original) == hash_before)
        check("exactly one file reported as changed", sandbox.changed_files() == [_DEMO_FILE])

        if args.run_tests:
            run = sandbox.run_tests()
            print(f"\n  pytest in sandbox: exit {run.return_code}, {len(run.failures)} failing test(s)")
        try:
            sandbox.promote_to_repo()
            check("promotion refused while unverified", False)
        except PromotionRefused:
            check("promotion refused while unverified", True)
        check("original still unchanged after refused promotion", _sha256(original) == hash_before)

    check("sandbox directory removed on exit", not sandbox_dir.exists())
    if sandbox.cleanup_error:
        print(f"      cleanup error: {sandbox.cleanup_error}")
    check("original file bytes unchanged after cleanup", _sha256(original) == hash_before)

    failed = [name for name, ok in checks if not ok]
    print(f"\n{len(checks) - len(failed)}/{len(checks)} checks passed" + (f"; FAILED: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
