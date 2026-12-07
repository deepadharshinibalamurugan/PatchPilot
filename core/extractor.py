from __future__ import annotations

import argparse
import ast
import os
import re
import sys
import tokenize
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Iterable, Sequence

from core.runner import FailureRecord, TestRunner

_FUNC_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef)
FuncNode = ast.FunctionDef | ast.AsyncFunctionDef

DEFAULT_WINDOW_RADIUS = 10
MAX_CLASS_ATTRIBUTES = 20
MAX_REEXPORT_DEPTH = 3  # how many `from .x import name` hops to follow when locating a symbol


class ExtractionError(Exception):
    """The crash site could not be turned into a context (bad path, unreadable file...)."""


# --------------------------------------------------------------------------- models
@dataclass(frozen=True)
class ExtractedContext:
    file_path: str  # repo-relative posix path
    function_name: str  # "<module>" for the fallback window
    qualified_name: str  # "Class.method", "outer.<locals>.inner", or plain name
    start_line: int  # 1-indexed, inclusive; includes decorators
    end_line: int  # 1-indexed, inclusive
    source_code: str  # exact lines start_line..end_line (original indentation)
    imports_and_globals: str  # only the imports / constants the code above refers to
    class_header: str | None  # class line(s) + attributes + __init__ (methods only)
    is_fallback: bool = False  # True -> line was outside any function; this is a line window


@dataclass
class TargetGroup:
    """One function to fix plus every failure that leads to it.

    ``context`` is the code to patch: the function under test when the crash site was inside a
    test and could be resolved (see ``ASTExtractor.resolve_callees``), otherwise the crash-site
    function itself. ``test_contexts`` holds the failing test function(s) that exercise it, as
    read-only evidence of the expected behaviour.
    """

    context: ExtractedContext
    failures: list[FailureRecord] = field(default_factory=list)
    test_contexts: list[ExtractedContext] = field(default_factory=list)

    @property
    def test_nodeids(self) -> list[str]:
        return [f.test_nodeid for f in self.failures]


@dataclass
class DedupResult:
    groups: list[TargetGroup]
    unresolved: list[tuple[FailureRecord, str]]  # (record, reason) - never silently dropped
    redirected: list[FailureRecord] = field(default_factory=list)  # crash in a test -> callee


# --------------------------------------------------------------------------- ast helpers
def _start_line(node: ast.AST) -> int:
    """First line of a node, counting decorators (ast reports the ``def`` line only)."""
    decorators = getattr(node, "decorator_list", [])
    return min([node.lineno, *(d.lineno for d in decorators)])  # type: ignore[attr-defined]


def _end_line(node: ast.AST) -> int:
    return getattr(node, "end_lineno", None) or node.lineno  # type: ignore[attr-defined]


def _slice(lines: list[str], start: int, end: int) -> str:
    return "\n".join(lines[start - 1 : end])


def _overlaps(node: ast.AST, start: int, end: int) -> bool:
    return _start_line(node) <= end and _end_line(node) >= start


def _names_used(*nodes: ast.AST) -> set[str]:
    return {n.id for node in nodes for n in ast.walk(node) if isinstance(n, ast.Name)}


def _bound_names(stmt: ast.stmt) -> set[str]:
    """Names a top-level import/assignment makes available to the rest of the module."""
    if isinstance(stmt, ast.Import):
        return {(a.asname or a.name.split(".")[0]) for a in stmt.names}
    if isinstance(stmt, ast.ImportFrom):
        return {(a.asname or a.name) for a in stmt.names if a.name != "*"}
    if isinstance(stmt, ast.Assign):
        return {
            n.id for t in stmt.targets for n in ast.walk(t)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        }
    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
        return {stmt.target.id}
    return set()


def _is_import_or_global(stmt: ast.stmt) -> bool:
    return isinstance(stmt, (ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign))


def _always_needed(stmt: ast.stmt) -> bool:
    """`from __future__ import ...` changes semantics; `import *` can't be pruned safely."""
    return isinstance(stmt, ast.ImportFrom) and (
        stmt.module == "__future__" or any(a.name == "*" for a in stmt.names)
    )


def _imports_and_globals(
    tree: ast.Module, lines: list[str], seed_names: set[str], exclude: tuple[int, int]
) -> str:
    """Top-level imports/constants reachable from ``seed_names``, in source order.

    Transitive: if ``TOTAL = BASE * 2`` is needed, ``BASE`` (and the import behind any name
    it uses) is pulled in too.
    """
    candidates = [s for s in tree.body if not _overlaps(s, *exclude)]
    selected: dict[int, ast.stmt] = {id(s): s for s in candidates if _always_needed(s)}
    needed = set(seed_names)

    changed = True
    while changed:
        changed = False
        for stmt in candidates:
            if id(stmt) in selected or not _is_import_or_global(stmt):
                continue
            if _bound_names(stmt) & needed:
                selected[id(stmt)] = stmt
                needed |= _names_used(stmt)
                changed = True

    ordered = sorted(selected.values(), key=lambda s: s.lineno)
    return "\n".join(_slice(lines, _start_line(s), _end_line(s)) for s in ordered)


def _build_class_header(
    lines: list[str], cls: ast.ClassDef, target: FuncNode
) -> tuple[str, list[ast.AST]]:
    """Class decorators + signature, class-level attributes, and ``__init__`` (if any).

    Attributes matter for e.g. dataclasses, where fields *are* the constructor.
    Returns the text plus the AST nodes it was built from (to scan for used names).
    """
    first_body_start = _start_line(cls.body[0])
    sig_end = max(cls.lineno, first_body_start - 1)
    text = _slice(lines, _start_line(cls), sig_end).rstrip()
    used_nodes: list[ast.AST] = [*cls.decorator_list, *cls.bases, *(k.value for k in cls.keywords)]

    attrs = [s for s in cls.body if isinstance(s, (ast.Assign, ast.AnnAssign))]
    if attrs:
        shown = attrs[:MAX_CLASS_ATTRIBUTES]
        used_nodes.extend(shown)
        text += "\n" + "\n".join(_slice(lines, _start_line(s), _end_line(s)) for s in shown)
        if len(attrs) > len(shown):
            text += f"\n    # ... ({len(attrs) - len(shown)} more class attributes)"

    init = next((s for s in cls.body if isinstance(s, _FUNC_TYPES) and s.name == "__init__"), None)
    if init is not None and init is not target:
        used_nodes.append(init)
        text += "\n\n" + _slice(lines, _start_line(init), _end_line(init))

    return text, used_nodes


def _is_test_path(rel_path: str) -> bool:
    path = PurePosixPath(rel_path)
    return (
        path.name.startswith("test_")
        or path.name.endswith("_test.py")
        or path.name == "conftest.py"
        or any(part in ("test", "tests") for part in path.parts[:-1])
    )


def _is_test_context(ctx: ExtractedContext) -> bool:
    return _is_test_path(ctx.file_path) or ctx.function_name.startswith("test_")


def _context_key(ctx: ExtractedContext) -> tuple[str, int, int]:
    return (ctx.file_path, ctx.start_line, ctx.end_line)


def _dotted_parts(node: ast.expr) -> list[str] | None:
    """``a.b.c`` -> ['a', 'b', 'c']; None if the chain isn't plain names (e.g. ``f().x``)."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return parts[::-1]


# --------------------------------------------------------------------------- file index
@dataclass(frozen=True)
class _FunctionInfo:
    node: FuncNode
    scope: tuple[ast.AST, ...]  # enclosing ClassDef/FunctionDef nodes, outermost first


class _FunctionCollector(ast.NodeVisitor):
    """Collects every function with its chain of enclosing classes/functions."""

    def __init__(self) -> None:
        self.functions: list[_FunctionInfo] = []
        self._scope: list[ast.AST] = []

    def _enter(self, node: ast.AST) -> None:
        self._scope.append(node)
        self.generic_visit(node)
        self._scope.pop()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._enter(node)

    def visit_FunctionDef(self, node: FuncNode) -> None:
        self.functions.append(_FunctionInfo(node, tuple(self._scope)))
        self._enter(node)

    visit_AsyncFunctionDef = visit_FunctionDef  # type: ignore[assignment]


@dataclass
class _ParsedFile:
    stamp: tuple[int, int]  # (mtime_ns, size): re-parse if the file changed (e.g. after a patch)
    lines: list[str]
    tree: ast.Module | None  # None when the file has a syntax error
    functions: list[_FunctionInfo]


def _qualified_name(info: _FunctionInfo) -> str:
    """Mirrors ``__qualname__``: ``Class.method``, ``outer.<locals>.inner``."""
    parts: list[str] = []
    for scope in info.scope:
        parts.append(scope.name)  # type: ignore[attr-defined]
        if isinstance(scope, _FUNC_TYPES):
            parts.append("<locals>")
    parts.append(info.node.name)
    return ".".join(parts)


@dataclass(frozen=True)
class _Symbol:
    """A function or class defined in a repo module, found by following an import."""

    kind: str  # "function" | "class"
    path: Path  # absolute path of the defining module
    node: FuncNode | ast.ClassDef


@dataclass
class _ImportTable:
    """What a file's imports bring in from *inside the repo* (third-party imports are ignored)."""

    symbols: dict[str, _Symbol] = field(default_factory=dict)  # local name -> function/class
    modules: dict[str, Path] = field(default_factory=dict)  # local alias -> module file


# --------------------------------------------------------------------------- extractor
class ASTExtractor:
    """Maps a crash site (file, line) to the smallest useful chunk of source."""

    def __init__(self, repo_root: str | Path, window_radius: int = DEFAULT_WINDOW_RADIUS) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.window_radius = window_radius
        self._cache: dict[Path, _ParsedFile] = {}

    # -- public API ---------------------------------------------------------
    def extract(self, file_path: str, line_number: int | None) -> ExtractedContext:
        parsed, rel_path = self._load(file_path)
        # Clamp: a stale/missing line (None, 0, beyond EOF) must not crash the pipeline.
        line = min(max(line_number or 1, 1), max(len(parsed.lines), 1))

        containing = [
            f for f in parsed.functions if f.node.lineno <= line <= _end_line(f.node)
        ]
        if not containing:
            return self._fallback_context(parsed, rel_path, line)
        # Containing functions form a nesting chain, so the deepest scope is the innermost.
        innermost = max(containing, key=lambda f: len(f.scope))
        return self._function_context(parsed, rel_path, innermost)

    def extract_for(self, record: FailureRecord) -> ExtractedContext:
        return self.extract(record.file_path, record.line_number)

    def deduplicate_targets(
        self, records: Iterable[FailureRecord], follow_callees: bool = True
    ) -> DedupResult:
        """Group failures by the function that needs fixing, so each is handled once.

        A failure whose crash site is inside a test is redirected to the repo function(s) the
        test calls (``resolve_callees``); if nothing resolves it stays on the test function.
        If a test's crash line calls several repo functions, the failure is listed under each
        candidate. Group order = first appearance. Fallback windows only merge when identical.
        """
        groups: dict[tuple[str, int, int], TargetGroup] = {}
        unresolved: list[tuple[FailureRecord, str]] = []
        redirected: list[FailureRecord] = []

        for record in records:
            try:
                crash_ctx = self.extract_for(record)
            except ExtractionError as exc:
                unresolved.append((record, str(exc)))
                continue

            callees = self.resolve_callees(crash_ctx, record.line_number) if follow_callees else []
            test_ctx = self._test_context_for(record)
            if callees:
                redirected.append(record)
                targets, test_ctx = callees, test_ctx or crash_ctx
            else:
                targets = [crash_ctx]

            for target in targets:
                key = _context_key(target)
                group = groups.setdefault(key, TargetGroup(context=target))
                group.failures.append(record)
                if test_ctx is not None and _context_key(test_ctx) != key and all(
                    _context_key(t) != _context_key(test_ctx) for t in group.test_contexts
                ):
                    group.test_contexts.append(test_ctx)

        return DedupResult(groups=list(groups.values()), unresolved=unresolved, redirected=redirected)

    def clear_cache(self) -> None:
        self._cache.clear()

    # -- callee resolution --------------------------------------------------
    def resolve_callees(
        self, context: ExtractedContext, crash_line: int | None = None
    ) -> list[ExtractedContext]:
        """If ``context`` is a test, return the repo functions it calls (the code under test).

        A call counts only if it can be traced through the test file's imports to a function
        defined in the repo: ``from mod import f`` -> ``f(...)``, ``import mod`` / ``import pkg.mod
        as m`` -> ``m.f(...)``, and ``obj.method(...)`` when exactly the imported repo classes
        define ``method`` (name-based; no type inference). Calls on the crash line are tried first;
        if none resolve, every call in the test is considered. Helpers living in test files are
        never returned. Returns [] when ``context`` isn't a test or nothing resolves, so the
        caller keeps ``context`` as the target.
        """
        if context.is_fallback or not _is_test_context(context):
            return []
        parsed, rel_path = self._load(context.file_path)
        info = next(
            (f for f in parsed.functions
             if _start_line(f.node) == context.start_line and _end_line(f.node) == context.end_line),
            None,
        )
        if info is None:
            return []

        table = self._import_table(parsed, self.repo_root / rel_path)
        if not (table.symbols or table.modules):
            return []

        # Body only: decorators (e.g. parametrize arguments) are not what the test exercises.
        calls = sorted(
            (n for stmt in info.node.body for n in ast.walk(stmt) if isinstance(n, ast.Call)),
            key=lambda c: (c.lineno, c.col_offset),
        )
        on_crash_line = [
            c for c in calls if crash_line is not None and c.lineno <= crash_line <= _end_line(c)
        ]
        for batch in (on_crash_line, calls):
            resolved = self._contexts_for_calls(batch, table)
            if resolved:
                return resolved
        return []

    def _test_context_for(self, record: FailureRecord) -> ExtractedContext | None:
        """The failing test function itself, located from its node id (best effort)."""
        path, _, rest = record.test_nodeid.partition("::")
        if not rest:
            return None
        qualname = ".".join(re.sub(r"\[.*\]$", "", rest).split("::"))  # drop [param-ids]
        try:
            parsed, rel_path = self._load(path)
        except ExtractionError:
            return None
        info = next((f for f in parsed.functions if _qualified_name(f) == qualname), None)
        return self._function_context(parsed, rel_path, info) if info else None

    def _contexts_for_calls(self, calls: list[ast.Call], table: _ImportTable) -> list[ExtractedContext]:
        seen: set[tuple[str, int, int]] = set()
        out: list[ExtractedContext] = []
        for call in calls:
            for symbol in self._callee_symbols(call, table):
                rel = symbol.path.relative_to(self.repo_root).as_posix()
                try:
                    ctx = self.extract(rel, symbol.node.lineno)  # def line -> that exact function
                except ExtractionError:
                    continue
                if ctx.is_fallback or _is_test_context(ctx) or _context_key(ctx) in seen:
                    continue
                seen.add(_context_key(ctx))
                out.append(ctx)
        return out

    def _callee_symbols(self, call: ast.Call, table: _ImportTable) -> list[_Symbol]:
        func = call.func
        if isinstance(func, ast.Name):  # f(...)
            symbol = table.symbols.get(func.id)
            return [symbol] if symbol and symbol.kind == "function" else []
        if not isinstance(func, ast.Attribute):
            return []

        parts = _dotted_parts(func)
        if parts and parts[0] in table.modules:  # mod.f(...) / pkg.sub.f(...)
            module: Path | None = table.modules[parts[0]]
            for child in parts[1:-1]:
                module = self._child_module(module, child) if module else None
            symbol = self._find_symbol(module, parts[-1]) if module else None
            return [symbol] if symbol and symbol.kind == "function" else []

        # obj.method(...): match the attribute name against methods of imported repo classes.
        methods: list[_Symbol] = []
        for symbol in table.symbols.values():
            if symbol.kind == "class":
                methods += [
                    _Symbol("function", symbol.path, stmt)
                    for stmt in symbol.node.body  # type: ignore[union-attr]
                    if isinstance(stmt, _FUNC_TYPES) and stmt.name == func.attr
                ]
        return methods

    def _import_table(self, parsed: _ParsedFile, importer: Path) -> _ImportTable:
        table = _ImportTable()
        if parsed.tree is None:
            return table
        importer_dir = importer.parent
        for node in ast.walk(parsed.tree):  # includes imports done inside test functions
            if isinstance(node, ast.Import):
                for alias in node.names:
                    bound = alias.asname or alias.name.split(".")[0]
                    # `import a.b` binds `a`; `import a.b as x` binds `x` to a.b itself
                    module = self._resolve_module(alias.name if alias.asname else bound, 0, importer_dir)
                    if module:
                        table.modules[bound] = module
            elif isinstance(node, ast.ImportFrom):
                module_path = self._resolve_module(node.module or "", node.level, importer_dir)
                for alias in node.names:
                    if alias.name == "*":
                        if module_path:
                            self._add_star_symbols(table, module_path)
                        continue
                    local = alias.asname or alias.name
                    symbol = self._find_symbol(module_path, alias.name) if module_path else None
                    if symbol:
                        table.symbols[local] = symbol
                        continue
                    dotted = ".".join(p for p in (node.module, alias.name) if p)  # `from pkg import mod`
                    submodule = self._resolve_module(dotted, node.level, importer_dir)
                    if submodule:
                        table.modules[local] = submodule
        return table

    def _add_star_symbols(self, table: _ImportTable, module_path: Path) -> None:
        parsed = self._parsed_at(module_path)
        if parsed is None or parsed.tree is None:
            return
        for stmt in parsed.tree.body:
            if isinstance(stmt, (*_FUNC_TYPES, ast.ClassDef)) and not stmt.name.startswith("_"):
                kind = "class" if isinstance(stmt, ast.ClassDef) else "function"
                table.symbols.setdefault(stmt.name, _Symbol(kind, module_path, stmt))

    def _resolve_module(self, dotted: str, level: int, importer_dir: Path) -> Path | None:
        """Dotted module name -> file inside the repo (None for stdlib / third-party)."""
        parts = [p for p in dotted.split(".") if p]
        if level > 0:  # relative import: `.` = importer's package, `..` = its parent, ...
            base = importer_dir
            for _ in range(level - 1):
                base = base.parent
            roots = [base]
        else:  # mirror common pytest layouts: repo root, the test's own dir, src/
            roots = list(dict.fromkeys([self.repo_root, importer_dir, self.repo_root / "src"]))
        for root in roots:
            candidates = [root.joinpath(*parts, "__init__.py")]  # package wins over module
            if parts:
                candidates.append(root.joinpath(*parts[:-1], parts[-1] + ".py"))
            for candidate in candidates:
                if candidate.is_file():
                    resolved = candidate.resolve()
                    if resolved.is_relative_to(self.repo_root) and "site-packages" not in resolved.parts:
                        return resolved
        return None

    @staticmethod
    def _child_module(module_path: Path, name: str) -> Path | None:
        """Submodule `name` of the package whose ``__init__.py`` is ``module_path``."""
        if module_path.name != "__init__.py":
            return None
        base = module_path.parent
        for candidate in (base / name / "__init__.py", base / f"{name}.py"):
            if candidate.is_file():
                return candidate.resolve()
        return None

    def _parsed_at(self, path: Path) -> _ParsedFile | None:
        try:
            return self._load(path.relative_to(self.repo_root).as_posix())[0]
        except (ValueError, ExtractionError):
            return None

    def _find_symbol(self, module_path: Path, name: str, depth: int = 0) -> _Symbol | None:
        """Top-level function/class ``name`` in a module, following ``from .x import name``."""
        parsed = self._parsed_at(module_path)
        if parsed is None or parsed.tree is None:
            return None
        for stmt in parsed.tree.body:
            if isinstance(stmt, _FUNC_TYPES) and stmt.name == name:
                return _Symbol("function", module_path, stmt)
            if isinstance(stmt, ast.ClassDef) and stmt.name == name:
                return _Symbol("class", module_path, stmt)
        if depth >= MAX_REEXPORT_DEPTH:
            return None
        for stmt in parsed.tree.body:  # re-export, e.g. a package __init__ importing from a submodule
            if isinstance(stmt, ast.ImportFrom):
                for alias in stmt.names:
                    if alias.name != "*" and (alias.asname or alias.name) == name:
                        target = self._resolve_module(stmt.module or "", stmt.level, module_path.parent)
                        if target is not None and target != module_path:
                            return self._find_symbol(target, alias.name, depth + 1)
        return None

    # -- internals ----------------------------------------------------------
    def _load(self, file_path: str) -> tuple[_ParsedFile, str]:
        abs_path = (self.repo_root / file_path).resolve()
        if not abs_path.is_relative_to(self.repo_root):  # blocks ../ traversal & abs paths
            raise ExtractionError(f"{file_path!r} is outside the repo root")
        if not abs_path.is_file():
            raise ExtractionError(f"No such file: {file_path!r}")
        rel_path = abs_path.relative_to(self.repo_root).as_posix()

        stat = abs_path.stat()
        stamp = (stat.st_mtime_ns, stat.st_size)
        cached = self._cache.get(abs_path)
        if cached is not None and cached.stamp == stamp:
            return cached, rel_path

        try:
            with tokenize.open(abs_path) as fh:  # honours PEP 263 coding cookies / BOM
                text = fh.read()
        except (OSError, SyntaxError, UnicodeDecodeError) as exc:
            raise ExtractionError(f"Cannot read {file_path!r}: {exc}") from exc

        # split("\n"), not splitlines(): ast counts lines by \n only (not \x0c, \u2028, ...).
        lines = text.split("\n")
        if text.endswith("\n"):
            lines.pop()

        tree: ast.Module | None
        functions: list[_FunctionInfo] = []
        try:
            tree = ast.parse(text, filename=str(abs_path))
        except (SyntaxError, ValueError):
            tree = None  # still usable via the line-window fallback
        else:
            collector = _FunctionCollector()
            collector.visit(tree)
            functions = collector.functions

        parsed = _ParsedFile(stamp=stamp, lines=lines, tree=tree, functions=functions)
        self._cache[abs_path] = parsed
        return parsed, rel_path

    def _function_context(
        self, parsed: _ParsedFile, rel_path: str, info: _FunctionInfo
    ) -> ExtractedContext:
        assert parsed.tree is not None  # functions only exist when parsing succeeded
        node = info.node
        start, end = _start_line(node), _end_line(node)

        enclosing_class = next(
            (s for s in reversed(info.scope) if isinstance(s, ast.ClassDef)), None
        )
        class_header: str | None = None
        seed: list[ast.AST] = [node]
        if enclosing_class is not None:
            class_header, class_nodes = _build_class_header(parsed.lines, enclosing_class, node)
            seed.extend(class_nodes)

        return ExtractedContext(
            file_path=rel_path,
            function_name=node.name,
            qualified_name=_qualified_name(info),
            start_line=start,
            end_line=end,
            source_code=_slice(parsed.lines, start, end),
            imports_and_globals=_imports_and_globals(
                parsed.tree, parsed.lines, _names_used(*seed), (start, end)
            ),
            class_header=class_header,
        )

    def _fallback_context(self, parsed: _ParsedFile, rel_path: str, line: int) -> ExtractedContext:
        """Crash line is module-level (or in a decorator / class body / unparseable file)."""
        start = max(1, line - self.window_radius)
        end = min(len(parsed.lines), line + self.window_radius)

        imports = ""
        if parsed.tree is not None:
            # Names used by plain module-level statements in the window (or the statement
            # holding `line`, e.g. a class body) decide which imports/constants to show.
            relevant = [
                s for s in parsed.tree.body
                if _overlaps(s, start, end)
                and (not isinstance(s, (*_FUNC_TYPES, ast.ClassDef)) or _overlaps(s, line, line))
            ]
            imports = _imports_and_globals(
                parsed.tree, parsed.lines, _names_used(*relevant), (start, end)
            )

        return ExtractedContext(
            file_path=rel_path,
            function_name="<module>",
            qualified_name="<module>",
            start_line=start,
            end_line=end,
            source_code=_slice(parsed.lines, start, end),
            imports_and_globals=imports,
            class_header=None,
            is_fallback=True,
        )


# --------------------------------------------------------------------------- CLI
def _numbered(ctx: ExtractedContext) -> list[str]:
    return [f"  {n:>4} | {text}" for n, text in enumerate(ctx.source_code.split("\n"), ctx.start_line)]


def _format_group(index: int, total: int, group: TargetGroup, via_test: set[str]) -> str:
    ctx = group.context
    kind = "line window (no enclosing function)" if ctx.is_fallback else ctx.qualified_name
    out = [
        "=" * 78,
        f"Target {index}/{total}: {kind}",
        f"  {ctx.file_path}:{ctx.start_line}-{ctx.end_line}",
        f"  Failures ({len(group.failures)}):",
    ]
    for f in group.failures:
        first = f.error_message.splitlines()[0] if f.error_message else ""
        note = "  (crash was in the test -> resolved to callee)" if f.test_nodeid in via_test else ""
        out.append(f"    - {f.test_nodeid}  [{f.error_type}: {first}]{note}")

    if ctx.imports_and_globals:
        out += ["", "  # imports_and_globals", *(f"  {l}" for l in ctx.imports_and_globals.split("\n"))]
    if ctx.class_header:
        out += ["", "  # class_header", *(f"  {l}" for l in ctx.class_header.split("\n"))]
    out += ["", "  # source_code", *_numbered(ctx)]
    for test_ctx in group.test_contexts:
        where = f"{test_ctx.file_path}:{test_ctx.start_line}-{test_ctx.end_line}"
        out += ["", f"  # failing test (read-only evidence): {test_ctx.qualified_name}  {where}", *_numbered(test_ctx)]
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    parser = argparse.ArgumentParser(description="Run pytest, then extract each failing function.")
    parser.add_argument("target", nargs="?", default=os.environ.get("PATCHPILOT_TARGET_REPO", "demo_repo"))
    parser.add_argument("--timeout", type=float, default=float(os.environ.get("PATCHPILOT_TEST_TIMEOUT", "60")))
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW_RADIUS,
                        help="lines of context either side for module-level crashes")
    parser.add_argument("--no-callees", action="store_true",
                        help="keep test-file crash sites as targets instead of resolving to the code under test")
    args = parser.parse_args(argv)

    target = Path(args.target).resolve()
    repo_root = target if target.is_dir() else target.parent  # same cwd TestRunner uses

    result = TestRunner(timeout=args.timeout).run(target)
    status = "TIMED OUT" if result.timed_out else f"exit code {result.return_code}"
    print(f"pytest: {status} in {result.duration_s:.2f}s, {len(result.failures)} failing test(s)")

    if not result.failures:
        if result.passed:
            print("All tests passed - nothing to extract.")
        else:  # non-zero exit but nothing parsed: collection/usage problem, show why
            tail = "\n".join((result.stderr or result.stdout).strip().splitlines()[-15:])
            print(f"No failures could be parsed. Last output:\n{tail}")
        return 0 if result.passed else 1

    extractor = ASTExtractor(repo_root, window_radius=args.window)
    dedup = extractor.deduplicate_targets(result.failures, follow_callees=not args.no_callees)
    print(f"{len(result.failures)} failure(s) -> {len(dedup.groups)} unique target(s) "
          f"({len(dedup.redirected)} redirected from a test to the code under test)\n")
    via_test = {f.test_nodeid for f in dedup.redirected}

    for i, group in enumerate(dedup.groups, start=1):
        print(_format_group(i, len(dedup.groups), group, via_test), end="\n\n")
    for record, reason in dedup.unresolved:
        print(f"UNRESOLVED {record.test_nodeid}: {reason}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
