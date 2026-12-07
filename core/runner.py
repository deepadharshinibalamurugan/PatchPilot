from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence


TIMEOUT_RETURN_CODE = -1

MAX_SNIPPET_LINES = 30
MAX_MESSAGE_CHARS = 500


# --------------------------------------------------------------------------- models
@dataclass(frozen=True)
class FailureRecord:
    """One failing (or erroring) test, in the shape later stages will consume."""

    test_nodeid: str  
    file_path: str  
    line_number: int | None
    error_type: str  
    error_message: str
    traceback_snippet: str  


@dataclass
class RunResult:
    target: Path
    command: list[str]
    return_code: int
    stdout: str
    stderr: str
    duration_s: float
    timed_out: bool = False
    failures: list[FailureRecord] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.return_code == 0 and not self.timed_out

    def to_dict(self) -> dict:
        data = asdict(self)
        data["target"] = str(self.target)
        data["passed"] = self.passed
        return data


# --------------------------------------------------------------------------- parsing
_SECTION_RE = re.compile(r"^={3,} (?P<title>.+?) ={3,}$")  # "=== FAILURES ==="
_HEADER_RE = re.compile(r"^_+ (?P<name>.+?) _+$")  # "___ test_name ___"
_SUMMARY_RE = re.compile(r"^(?:FAILED|ERROR) (?P<nodeid>.+?)(?: - (?P<msg>.*))?$")
_FRAME_RE = re.compile(r"^(?P<path>.+?):(?P<line>\d+): in (?P<func>.+)$")
_E_PREFIX_RE = re.compile(r"^E {1,3}")
_EXC_RE = re.compile(r"^(?P<type>[A-Za-z_][\w.]*):\s?(?P<msg>.*)$")
_CAPTURED_RE = re.compile(r"^-{3,} Captured .+ -{3,}$")
_HEADER_PREFIXES = ("ERROR collecting ", "ERROR at setup of ", "ERROR at teardown of ")


def parse_failures(output: str, repo_root: str | Path) -> list[FailureRecord]:
    """Extract one ``FailureRecord`` per failure/error from pytest ``--tb=short`` output."""
    root = Path(repo_root).resolve()
    lines = output.splitlines()
    summary = _parse_summary(lines)
    return [
        _build_record(*_resolve_nodeid(name, summary), body, root)
        for name, body in _split_failure_blocks(lines)
    ]


def _parse_summary(lines: list[str]) -> list[tuple[str, str]]:
    """Read the 'short test summary info' section -> [(nodeid, summary_message)]."""
    entries: list[tuple[str, str]] = []
    in_summary = False
    for line in lines:
        section = _SECTION_RE.match(line)
        if section:
            in_summary = section["title"] == "short test summary info"
            continue
        if in_summary and (m := _SUMMARY_RE.match(line)):
            entries.append((m["nodeid"], m["msg"] or ""))
    return entries


def _split_failure_blocks(lines: list[str]) -> list[tuple[str, list[str]]]:
    """Split the FAILURES / ERRORS sections into (header_name, body_lines) blocks."""
    blocks: list[tuple[str, list[str]]] = []
    current: tuple[str, list[str]] | None = None
    in_section = False
    for line in lines:
        section = _SECTION_RE.match(line)
        if section:
            in_section = section["title"] in ("FAILURES", "ERRORS")
            current = None
            continue
        if not in_section:
            continue
        if header := _HEADER_RE.match(line):
            current = (header["name"], [])
            blocks.append(current)
        elif current is not None:
            current[1].append(line)
    return blocks


def _header_key(name: str) -> str:
    for prefix in _HEADER_PREFIXES:
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def _nodeid_key(nodeid: str) -> str:
    """'a.py::TestX::test_y' -> 'TestX.test_y' (how pytest names it in block headers)."""
    return nodeid.split("::", 1)[1].replace("::", ".") if "::" in nodeid else nodeid


def _resolve_nodeid(header: str, summary: list[tuple[str, str]]) -> tuple[str, str]:
    """Match a block header back to the full node id (headers only carry the short name)."""
    key = _header_key(header)
    for nodeid, msg in summary:
        if _nodeid_key(nodeid) == key:
            return nodeid, msg
    return key, ""


def _is_project_file(path: str, root: Path) -> bool:
    resolved = (root / path).resolve()
    return resolved.is_relative_to(root) and "site-packages" not in resolved.parts


def _normalise_path(path: str, root: Path) -> str:
    resolved = (root / path).resolve()
    return resolved.relative_to(root).as_posix() if resolved.is_relative_to(root) else str(resolved)


def _split_error(text: str) -> tuple[str, str]:
    """First 'E' line -> (error_type, first_message_line)."""
    if text.startswith("assert"):  # bare assert: pytest omits the exception name
        return "AssertionError", text
    if m := _EXC_RE.match(text):
        return m["type"], m["msg"]
    return "UnknownError", text


def _build_record(nodeid: str, summary_msg: str, body: list[str], root: Path) -> FailureRecord:
    # Drop "Captured stdout/log" noise that follows the traceback.
    for i, line in enumerate(body):
        if _CAPTURED_RE.match(line):
            body = body[:i]
            break

    frame_idx = [i for i, line in enumerate(body) if _FRAME_RE.match(line)]
    frames = [(m["path"], int(m["line"])) for i in frame_idx if (m := _FRAME_RE.match(body[i]))]
    e_idx = [i for i, line in enumerate(body) if line == "E" or line.startswith("E ")]
    e_lines = [_E_PREFIX_RE.sub("", body[i]).rstrip() for i in e_idx]

    # Error type + message (fall back to the summary line if there are no 'E' lines).
    if e_lines:
        error_type, first = _split_error(e_lines[0].strip())
        message = "\n".join([first, *e_lines[1:]]).strip()
    else:
        error_type, message = _split_error(summary_msg) if summary_msg else ("UnknownError", "")
    message = message[:MAX_MESSAGE_CHARS]

    # Crash site: deepest frame inside the repo (skips site-packages / stdlib frames).
    site = next(((p, n) for p, n in reversed(frames) if _is_project_file(p, root)), None)
    site = site or (frames[-1] if frames else None)
    if site:
        file_path, line_number = _normalise_path(site[0], root), site[1]
    else:  # e.g. collection errors with no frames
        file_path, line_number = nodeid.split("::", 1)[0], None

    # Snippet: first frame -> last 'E' line, keeping the lines nearest the error if too long.
    start = frame_idx[0] if frame_idx else 0
    end = (e_idx[-1] if e_idx else len(body) - 1) + 1
    snippet_lines = body[start:end]
    if len(snippet_lines) > MAX_SNIPPET_LINES:
        snippet_lines = ["    ...", *snippet_lines[-MAX_SNIPPET_LINES:]]

    return FailureRecord(
        test_nodeid=nodeid,
        file_path=file_path,
        line_number=line_number,
        error_type=error_type,
        error_message=message,
        traceback_snippet="\n".join(snippet_lines).rstrip(),
    )


# --------------------------------------------------------------------------- runner
class TestRunner:
    """Runs pytest against a repo/file path with a hard timeout and structured results."""

    __test__ = False  # tell pytest this is not a test class despite the "Test" prefix

    def __init__(
        self,
        timeout: float = 60.0,
        python_executable: str | None = None,
        pytest_args: Sequence[str] = (),
    ) -> None:
        self.timeout = timeout
        self.python_executable = python_executable or sys.executable
        self.pytest_args = list(pytest_args)

    @classmethod
    def from_env(cls) -> "TestRunner":
        return cls(timeout=float(os.environ.get("PATCHPILOT_TEST_TIMEOUT", "60")))

    def build_command(self, target: Path) -> list[str]:
        """Same interpreter as PatchPilot (-m pytest) so the repo is tested with our env."""
        arg = "." if target.is_dir() else target.name
        return [
            self.python_executable, "-m", "pytest", arg,
            f"--rootdir={self._cwd(target)}",
            "--tb=short",  # predictable traceback format for the parser
            "-rfE",  # always print FAILED/ERROR summary lines (they carry full node ids)
            "-q", "--color=no", "-p", "no:cacheprovider",
            *self.pytest_args,
        ]

    @staticmethod
    def _cwd(target: Path) -> Path:
        return target if target.is_dir() else target.parent

    def run(self, target: str | Path) -> RunResult:
        path = Path(target).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Target does not exist: {path}")

        cwd = self._cwd(path)
        command = self.build_command(path)
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}

        timed_out = False
        start = time.perf_counter()
        try:
            proc = subprocess.run(
                command, cwd=cwd, env=env, capture_output=True,
                text=True, encoding="utf-8", errors="replace",
                timeout=self.timeout, check=False,
            )
            return_code, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out, return_code = True, TIMEOUT_RETURN_CODE
            stdout = _to_text(exc.stdout)
            stderr = _to_text(exc.stderr) + f"\n[PatchPilot] pytest killed after {self.timeout}s timeout\n"
        duration = time.perf_counter() - start

        return RunResult(
            target=path, command=command, return_code=return_code,
            stdout=stdout, stderr=stderr, duration_s=duration, timed_out=timed_out,
            failures=parse_failures(stdout, cwd),
        )


def _to_text(value: str | bytes | None) -> str:
    """TimeoutExpired may hand back bytes even when text=True was requested."""
    if value is None:
        return ""
    return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value


# --------------------------------------------------------------------------- CLI
def main(argv: Sequence[str] | None = None) -> int:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    parser = argparse.ArgumentParser(description="Run pytest and print structured failures.")
    parser.add_argument("target", nargs="?", default=os.environ.get("PATCHPILOT_TARGET_REPO", "demo_repo"))
    parser.add_argument("--timeout", type=float, default=float(os.environ.get("PATCHPILOT_TEST_TIMEOUT", "60")))
    parser.add_argument("--json", action="store_true", help="dump the full result as JSON")
    args = parser.parse_args(argv)

    result = TestRunner(timeout=args.timeout).run(args.target)

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        status = "TIMED OUT" if result.timed_out else f"exit code {result.return_code}"
        print(f"{status} in {result.duration_s:.2f}s, {len(result.failures)} failure(s)\n")
        for f in result.failures:
            print(f"{f.test_nodeid}\n  {f.error_type}: {f.error_message.splitlines()[0] if f.error_message else ''}"
                  f"\n  at {f.file_path}:{f.line_number}\n")
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
