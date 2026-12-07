"""Gemini-powered structured patch generator.

    fixer = PatchFixer()                                    # GEMINI_API_KEY from env / .env
    proposal = fixer.propose_patch_for_group(group)         # group = TargetGroup from the extractor
    sandbox.apply_context_patch(group.context, proposal.fixed_code)

Pipeline position:  runner -> extractor -> **fixer** -> sandbox -> runner (verify) -> orchestrator.

Design notes
------------
* Structured output: a Pydantic model is passed as ``response_schema`` with
  ``response_mime_type="application/json"``, so Gemini's decoder is constrained to the schema.
  The model is deliberately *plain* (no validators, defaults or numeric bounds): the SDK does not
  support Pydantic validators and can silently return ``parsed=None`` when one fires, so range
  clamping happens after parsing instead.
* Field order is deliberate: diagnosis -> code -> explanation -> confidence. The model reasons
  before it writes code, and rates its confidence after seeing what it wrote.
* ``fixed_code`` is validated locally before it is returned (syntax, "exactly one definition of
  the target function", not a no-op). A rejected proposal is re-requested once with the rejection
  reason appended as a failed attempt; if it is still bad, ``InvalidPatchError`` carries the raw
  proposal so the orchestrator can log it.
* Prompt building and validation are plain functions, so they can be tested (and reused by the
  orchestrator) without an API key or network.

Quick try:  python -m core.fixer demo_repo        (add --show-prompt to see what Gemini receives)
"""

from __future__ import annotations

import argparse
import ast
import logging
import math
import os
import random
import re
import sys
import textwrap
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from pydantic import BaseModel, Field, ValidationError

try:
    from google import genai
    from google.genai import errors as genai_errors
    from google.genai import types
except ImportError as exc:  # pragma: no cover - environment problem, give an actionable message
    raise ImportError(
        "core.fixer needs the Google GenAI SDK: pip install -r requirements.txt (google-genai)"
    ) from exc

from core.extractor import ASTExtractor, ExtractedContext, TargetGroup
from core.runner import FailureRecord, RunResult, TestRunner
from core.sandbox import SandboxError, SandboxSession

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gemini-3.5-flash-lite"
ENV_API_KEY = "GEMINI_API_KEY"
ENV_MODEL = "PATCHPILOT_GEMINI_MODEL"

# Prompt budget guards (characters / lines), so one noisy failure can't flood the context window.
MAX_TRACEBACK_CHARS = 1500
MAX_MESSAGE_CHARS = 600
MAX_TEST_SOURCE_LINES = 60
MAX_ATTEMPTS_IN_PROMPT = 3
MAX_ATTEMPT_CODE_CHARS = 4000
MAX_ATTEMPT_ERROR_CHARS = 2000

RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
BASE_BACKOFF_S = 1.0
MAX_BACKOFF_S = 20.0

_TRANSIENT_EXC: tuple[type[BaseException], ...] = (TimeoutError, ConnectionError)
try:  # httpx ships with google-genai; its transport errors can surface un-wrapped
    import httpx

    _TRANSIENT_EXC += (httpx.TransportError,)
except ImportError:  # pragma: no cover
    pass

SETUP_MESSAGE = f"""\
Gemini is not configured: no usable {ENV_API_KEY} was found.

  1. Create an API key:  https://aistudio.google.com/apikey
  2. Put it in PatchPilot/.env (copy .env.example) or export it:
         {ENV_API_KEY}=your-key
  3. Optional: pick a model with {ENV_MODEL} (default: {DEFAULT_MODEL}).
  4. pip install -r requirements.txt, then re-run:  python -m core.fixer demo_repo
"""


# --------------------------------------------------------------------------- errors
class FixerError(Exception):
    """Base class for fixer failures."""


class MissingAPIKeyError(FixerError):
    """No usable GEMINI_API_KEY."""


class GeminiAPIError(FixerError):
    """The Gemini API call failed (after retries for transient errors)."""

    def __init__(self, message: str, code: int | None = None) -> None:
        super().__init__(message)
        self.code = code


class ModelOutputError(FixerError):
    """Gemini answered, but with nothing usable (empty, blocked, truncated, off-schema)."""


class InvalidPatchError(FixerError):
    """``fixed_code`` failed local validation. ``proposal`` holds the raw model output, if any."""

    def __init__(self, message: str, proposal: PatchProposal | None = None) -> None:
        super().__init__(message)
        self.proposal = proposal


# --------------------------------------------------------------------------- schema
class PatchProposal(BaseModel):
    """What Gemini must return. Keep this model plain: no validators, defaults or bounds."""

    root_cause_analysis: str = Field(
        description="Concise technical diagnosis of why the tests fail: the faulty logic and the "
        "condition that triggers it."
    )
    fixed_code: str = Field(
        description="Complete replacement for the target block exactly as it should appear in the "
        "file: same indentation as the original, decorators and def line included. Raw Python "
        "only - no markdown fences, no commentary."
    )
    explanation: str = Field(
        description="One or two sentences on what changed and why that fixes the bug."
    )
    confidence_score: float = Field(
        description="Calibrated probability between 0.0 and 1.0 that this patch makes the failing "
        "tests pass without breaking other tests."
    )


# --------------------------------------------------------------------------- prompt building
SYSTEM_INSTRUCTION = """\
You are a senior Python engineer inside an automated bug-repair pipeline. You receive one target \
function (or line window), the tests that fail, and their errors. Return a patch as JSON.

Rules:
1. Fix the code under test, never the tests. The failing tests and the docstrings describe the \
intended behaviour.
2. Make the smallest change that fixes the root cause. Keep the function's name, signature, \
decorators, docstring and style unless the failure requires otherwise.
3. `fixed_code` replaces the target block exactly as shown: same indentation as the original, \
decorators and `def` line included. Raw Python only - no markdown fences, no commentary.
4. Return exactly ONE function definition. Put any helper inside the function body, and do any \
new import inside the function body (module-level code is not part of the target block).
5. `confidence_score` is a calibrated probability (0.0-1.0) that the patch makes the failing \
tests pass without breaking others. Use values below 0.5 when the cause is unclear or the \
context is insufficient.
6. If previous attempts are shown, they FAILED. Work out why from their errors and write a \
different fix; never resubmit earlier code.\
"""


def _fence(text: str, lang: str = "") -> str:
    """Markdown code fence that cannot be closed early by backticks inside ``text``."""
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    ticks = "`" * max(3, longest + 1)
    return f"{ticks}{lang}\n{text.rstrip()}\n{ticks}"


def _clip(text: str, limit: int, *, keep: str = "tail") -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return f"...[truncated]\n{text[-limit:]}" if keep == "tail" else f"{text[:limit]}\n...[truncated]"


def _clip_lines(text: str, max_lines: int) -> str:
    lines = text.split("\n")
    if len(lines) <= max_lines:
        return text
    return "\n".join(lines[:max_lines]) + f"\n# ... ({len(lines) - max_lines} more lines)"


def _first_line(text: str) -> str:
    return text.strip().splitlines()[0] if text.strip() else ""


def _format_failure(index: int, failure: FailureRecord) -> str:
    where = f"{failure.file_path}:{failure.line_number}" if failure.line_number else failure.file_path
    out = [f"### {index}. `{failure.test_nodeid}`", f"Error: {failure.error_type}", f"Crash site: {where}"]
    if failure.error_message.strip():
        out += ["Message:", _fence(_clip(failure.error_message, MAX_MESSAGE_CHARS, keep="head"))]
    if failure.traceback_snippet.strip():
        out += ["Traceback:", _fence(_clip(failure.traceback_snippet, MAX_TRACEBACK_CHARS))]
    return "\n".join(out)


def _format_attempt(number: int, attempt: Mapping[str, Any]) -> str:
    stage = attempt.get("stage") or "unknown"
    out = [f"### Attempt {number} - failed at: {stage}"]
    if attempt.get("root_cause_analysis"):
        out.append(f"Diagnosis it was based on: {_clip(str(attempt['root_cause_analysis']), 600, keep='head')}")
    if attempt.get("fixed_code"):
        out += ["Code it tried:", _fence(_clip(str(attempt["fixed_code"]), MAX_ATTEMPT_CODE_CHARS, keep="head"), "python")]
    error = attempt.get("error") or attempt.get("pytest_output") or ""
    if error:
        out += ["What went wrong:", _fence(_clip(str(error), MAX_ATTEMPT_ERROR_CHARS, keep="head"))]
    return "\n".join(out)


def build_prompt(
    context: ExtractedContext,
    failures: Sequence[FailureRecord] = (),
    test_contexts: Sequence[ExtractedContext] = (),
    previous_attempts: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    """Assemble the user prompt. Pure function: no SDK, no I/O.

    ``previous_attempts`` are dicts (see ``build_attempt_record``); only the last
    ``MAX_ATTEMPTS_IN_PROMPT`` are included, numbered by their original position.
    """
    span = f"lines {context.start_line}-{context.end_line} of `{context.file_path}`"
    if context.is_fallback:
        task = (
            f"Fix the bug in module-level code at `{context.file_path}`.\n"
            f"The crash is not inside a function, so the target is a window of source lines. Your "
            f"`fixed_code` replaces exactly {span} and must be a drop-in for them (rule 4 about a "
            "single function definition does not apply)."
        )
    else:
        task = (
            f"Fix the bug in `{context.qualified_name}` (`{context.file_path}`).\n"
            f"Your `fixed_code` replaces exactly {span}: decorators and the `def` line included."
        )

    parts = [f"# Task\n{task}"]
    if context.imports_and_globals.strip():
        parts.append("## Module context (read-only)\n" + _fence(context.imports_and_globals, "python"))
    if context.class_header:
        parts.append("## Enclosing class (read-only)\n" + _fence(context.class_header, "python"))
    parts.append(f"## Code to fix ({span})\n" + _fence(context.source_code, "python"))

    if test_contexts:
        tests = [
            f"### `{t.qualified_name}` ({t.file_path}:{t.start_line}-{t.end_line})\n"
            + _fence(_clip_lines(t.source_code, MAX_TEST_SOURCE_LINES), "python")
            for t in test_contexts
        ]
        parts.append("## Failing tests (read-only; they define the expected behaviour)\n\n" + "\n\n".join(tests))

    unique_failures = list(dict.fromkeys(failures))
    if unique_failures:
        formatted = [_format_failure(i, f) for i, f in enumerate(unique_failures, start=1)]
        parts.append("## Failures observed\n\n" + "\n\n".join(formatted))

    attempts = list(previous_attempts or [])
    if attempts:
        first = max(0, len(attempts) - MAX_ATTEMPTS_IN_PROMPT)
        shown = [_format_attempt(first + i + 1, a) for i, a in enumerate(attempts[first:])]
        parts.append(
            "## Previous attempts that did NOT work\n"
            "Each attempt below FAILED. Compare its error with its code, work out why it failed, "
            "then write a different fix. Do not resubmit any earlier code.\n\n" + "\n\n".join(shown)
        )
    return "\n\n".join(parts)


# --------------------------------------------------------------------------- attempt records
def summarize_run(result: RunResult) -> str:
    """Condense a failed ``RunResult`` into the text shown to Gemini on the next attempt."""
    if result.passed:
        return ""
    if result.failures and not result.timed_out:
        blocks = [
            f"{f.test_nodeid}: {f.error_type}: {_first_line(f.error_message)}\n{f.traceback_snippet}".rstrip()
            for f in result.failures
        ]
        return _clip("\n\n".join(blocks), MAX_ATTEMPT_ERROR_CHARS, keep="head")
    header = "pytest timed out and was killed." if result.timed_out else (
        f"pytest exited with code {result.return_code} and no failures could be parsed."
    )
    tail = "\n".join(f"{result.stdout}\n{result.stderr}".strip().splitlines()[-40:])
    return _clip(f"{header}\n{tail}", MAX_ATTEMPT_ERROR_CHARS, keep="tail")


def build_attempt_record(
    proposal: PatchProposal,
    *,
    stage: str,
    error: str | None = None,
    run_result: RunResult | None = None,
) -> dict[str, Any]:
    """Standard ``previous_attempts`` entry for the orchestrator's retry loop.

    ``stage``: "syntax" (rejected before applying), "apply" (sandbox refused it) or "tests"
    (applied, but pytest still failed - pass ``run_result``).
    """
    if error is None and run_result is not None:
        error = summarize_run(run_result)
    return {
        "stage": stage,
        "fixed_code": proposal.fixed_code,
        "root_cause_analysis": proposal.root_cause_analysis,
        "explanation": proposal.explanation,
        "error": error or "",
    }


# --------------------------------------------------------------------------- patch validation
_FENCE_RE = re.compile(r"^\s*```[A-Za-z0-9_+-]*[ \t]*\n(?P<body>.*?)\n?[ \t]*```\s*$", re.DOTALL)


def _clean_code(code: str) -> str:
    """Normalise newlines, unwrap a markdown fence, drop leading blank lines and trailing space.

    The first line's indentation is preserved (it must match the replaced block).
    """
    code = code.replace("\r\n", "\n").replace("\r", "\n")
    fenced = _FENCE_RE.match(code)
    if fenced:
        code = fenced.group("body")
    lines = code.split("\n")
    while lines and not lines[0].strip():
        lines.pop(0)
    return "\n".join(line.rstrip() for line in lines).rstrip()


def _parse_block(code: str) -> list[ast.stmt]:
    """Parse a block that may be indented (a method) as its statements.

    Tries it as-is, then nested under ``if True:`` - which accepts any consistent indentation and,
    unlike dedenting, can't be confused by docstring lines that start at column 0.
    """
    try:
        return ast.parse(code).body
    except (SyntaxError, ValueError) as direct:
        try:
            wrapped = ast.parse("if True:\n" + code)
        except (SyntaxError, ValueError) as nested:
            indented = code[:1].isspace()
            err = nested if indented else direct
            line = max((getattr(err, "lineno", None) or 1) - (1 if indented else 0), 1)
            raise InvalidPatchError(
                f"fixed_code is not valid Python (line {line}: {getattr(err, 'msg', err)})"
            ) from None
        return wrapped.body[0].body  # type: ignore[attr-defined]


def _describe_stmt(stmt: ast.stmt) -> str:
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return f"def {stmt.name}"
    if isinstance(stmt, ast.ClassDef):
        return f"class {stmt.name}"
    return type(stmt).__name__


def validate_fixed_code(code: str, expected_name: str | None, original: str | None = None) -> str:
    """Clean ``code`` and verify it is a usable replacement; returns the cleaned code.

    With ``expected_name`` (a function target): must parse, and must be exactly one definition of
    that function. With ``expected_name=None`` (a module-level line window): only cleaned and
    checked for emptiness, because a window can legitimately start or end mid-statement; the
    sandbox still parses the whole patched file. ``original`` enables the "not a no-op" check.
    """
    cleaned = _clean_code(code)
    if not cleaned.strip():
        raise InvalidPatchError("fixed_code is empty")

    if expected_name is not None:
        stmts = _parse_block(cleaned)
        defs = [s for s in stmts if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))]
        if len(stmts) != 1 or len(defs) != 1 or defs[0].name != expected_name:
            found = ", ".join(_describe_stmt(s) for s in stmts) or "nothing"
            raise InvalidPatchError(
                f"fixed_code must be exactly one definition of `{expected_name}` (found: {found}); "
                "keep helpers nested inside the function and imports inside its body"
            )

    if original is not None and textwrap.dedent(cleaned).strip() == textwrap.dedent(original).strip():
        raise InvalidPatchError("fixed_code is identical to the original code; it must change the behaviour")
    return cleaned


# --------------------------------------------------------------------------- environment
def _load_env() -> None:
    """Load ``.env`` (next to the project, then the cwd); real environment variables win."""
    try:
        from dotenv import find_dotenv, load_dotenv
    except ImportError:  # python-dotenv is optional at runtime
        return
    load_dotenv()
    load_dotenv(find_dotenv(usecwd=True))


def _usable_key(value: str | None) -> str | None:
    key = (value or "").strip()
    return None if not key or key.lower().startswith("your-") else key  # blank / copied placeholder


def resolve_model(model: str | None = None) -> str:
    """Explicit argument > PATCHPILOT_GEMINI_MODEL (env / .env) > ``DEFAULT_MODEL``."""
    _load_env()
    return model or os.environ.get(ENV_MODEL) or DEFAULT_MODEL


def api_key_configured() -> bool:
    _load_env()
    return _usable_key(os.environ.get(ENV_API_KEY)) is not None


def _api_error_hint(code: int | None) -> str:
    if code in (401, 403):
        return f" Check {ENV_API_KEY}, and that this key/project has access to the model."
    if code == 404:
        return f" The model may not exist or may not be available to this key; set {ENV_MODEL}."
    return ""


# --------------------------------------------------------------------------- fixer
class PatchFixer:
    """Asks Gemini for a structured patch for one target and validates it locally.

    ``client`` can be injected (tests, custom auth); otherwise one is built from
    ``GEMINI_API_KEY``. Transient API errors (429/5xx/timeouts) are retried with jittered
    exponential backoff; everything else raises a ``FixerError`` subclass.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        *,
        temperature: float = 0.2,
        max_output_tokens: int = 8192,
        thinking_budget: int | None = None,
        timeout_s: float = 60.0,
        max_retries: int = 3,
        max_format_retries: int = 1,
        client: Any | None = None,
    ) -> None:
        _load_env()
        self.model = resolve_model(model)
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens  # thinking tokens count toward this limit
        self.thinking_budget = thinking_budget  # None = model default; only send to thinking models
        self.max_retries = max_retries  # extra API attempts for transient errors
        self.max_format_retries = max_format_retries  # re-asks after a locally rejected patch
        self._sleep = time.sleep  # replaceable in tests

        if client is None:
            key = _usable_key(api_key or os.environ.get(ENV_API_KEY))
            if key is None:
                raise MissingAPIKeyError(SETUP_MESSAGE)
            client = genai.Client(
                api_key=key, http_options=types.HttpOptions(timeout=int(timeout_s * 1000))  # ms
            )
        self._client = client

    # -- public API ---------------------------------------------------------
    def propose_patch(
        self,
        context: ExtractedContext,
        failures: Sequence[FailureRecord] = (),
        test_contexts: Sequence[ExtractedContext] = (),
        previous_attempts: Sequence[Mapping[str, Any]] | None = None,
    ) -> PatchProposal:
        """Return a validated patch for ``context``.

        Raises ``InvalidPatchError`` if Gemini keeps returning unusable code, and
        ``GeminiAPIError`` / ``ModelOutputError`` for API-level problems.
        """
        attempts = [dict(a) for a in previous_attempts or ()]
        expected_name = None if context.is_fallback else context.function_name
        rejection: InvalidPatchError | None = None

        for round_no in range(self.max_format_retries + 1):
            prompt = build_prompt(context, failures, test_contexts, attempts)
            proposal = self._generate(prompt)
            try:
                code = validate_fixed_code(proposal.fixed_code, expected_name, context.source_code)
            except InvalidPatchError as exc:
                exc.proposal = proposal
                rejection = exc
                logger.info("Patch for %s rejected locally (round %d): %s", context.qualified_name, round_no + 1, exc)
                attempts.append(build_attempt_record(proposal, stage="syntax", error=str(exc)))
                continue
            return proposal.model_copy(update={
                "fixed_code": code,
                "confidence_score": _clamp_unit(proposal.confidence_score),
            })

        assert rejection is not None
        raise rejection

    def propose_patch_for_group(
        self, group: TargetGroup, previous_attempts: Sequence[Mapping[str, Any]] | None = None
    ) -> PatchProposal:
        """Convenience for the extractor's output: target + its failures + failing tests."""
        return self.propose_patch(group.context, group.failures, group.test_contexts, previous_attempts)

    # -- Gemini call --------------------------------------------------------
    def _build_config(self) -> Any:
        kwargs: dict[str, Any] = {
            "system_instruction": SYSTEM_INSTRUCTION,
            "response_mime_type": "application/json",
            "response_schema": PatchProposal,
            "temperature": self.temperature,
            "max_output_tokens": self.max_output_tokens,
        }
        if self.thinking_budget is not None:
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=self.thinking_budget)
        return types.GenerateContentConfig(**kwargs)

    def _generate(self, prompt: str) -> PatchProposal:
        response = self._call_with_retries(prompt, self._build_config())
        return self._parse_response(response)

    def _call_with_retries(self, prompt: str, config: Any) -> Any:
        for attempt in range(self.max_retries + 1):
            last_try = attempt == self.max_retries
            try:
                return self._client.models.generate_content(model=self.model, contents=prompt, config=config)
            except genai_errors.APIError as exc:
                code = getattr(exc, "code", None)
                if code in RETRYABLE_STATUS_CODES and not last_try:
                    self._backoff(attempt, f"HTTP {code}")
                    continue
                detail = getattr(exc, "message", None) or str(exc)
                raise GeminiAPIError(f"Gemini API error {code}: {detail}.{_api_error_hint(code)}", code) from exc
            except _TRANSIENT_EXC as exc:
                if not last_try:
                    self._backoff(attempt, type(exc).__name__)
                    continue
                raise GeminiAPIError(f"Network error talking to Gemini: {exc}") from exc
        raise AssertionError("unreachable")  # pragma: no cover

    def _backoff(self, attempt: int, reason: str) -> None:
        delay = min(MAX_BACKOFF_S, BASE_BACKOFF_S * 2**attempt) * (0.5 + random.random() / 2)
        logger.warning("Gemini call failed (%s); retrying in %.1fs", reason, delay)
        self._sleep(delay)

    def _parse_response(self, response: Any) -> PatchProposal:
        finish = _finish_reason(response)
        try:
            parsed = getattr(response, "parsed", None)
            if isinstance(parsed, PatchProposal):
                return parsed
            if isinstance(parsed, dict):
                return PatchProposal.model_validate(parsed)
            text = getattr(response, "text", None)
            if not text:  # truncated structured output returns None for both text and parsed
                raise ModelOutputError(self._describe_empty(response, finish))
            return PatchProposal.model_validate_json(text)
        except ValidationError as exc:
            hint = " (output was cut off; raise max_output_tokens)" if finish == "MAX_TOKENS" else ""
            raise ModelOutputError(f"Gemini output did not match the PatchProposal schema{hint}: {exc}") from exc

    @staticmethod
    def _describe_empty(response: Any, finish: str | None) -> str:
        feedback = getattr(response, "prompt_feedback", None)
        block = getattr(feedback, "block_reason", None)
        if block:
            return f"Gemini blocked the prompt ({getattr(block, 'name', block)})"
        if finish == "MAX_TOKENS":
            return ("Gemini hit max_output_tokens before finishing the JSON (thinking tokens count "
                    "toward the limit); raise max_output_tokens or lower thinking_budget")
        return f"Gemini returned no text (finish_reason={finish or 'unknown'})"


def _finish_reason(response: Any) -> str | None:
    try:
        reason = response.candidates[0].finish_reason
    except (AttributeError, IndexError, TypeError):
        return None
    return None if reason is None else str(getattr(reason, "name", reason))


def _clamp_unit(value: float) -> float:
    return 0.0 if math.isnan(value) else min(1.0, max(0.0, value))


# --------------------------------------------------------------------------- CLI smoke test
def _print_proposal(proposal: PatchProposal) -> None:
    print(f"\nDiagnosis:\n  {proposal.root_cause_analysis}")
    print(f"\nConfidence: {proposal.confidence_score:.2f}")
    print(f"\nExplanation:\n  {proposal.explanation}")
    print("\nProposed fixed_code:\n" + textwrap.indent(proposal.fixed_code, "  | ", lambda _line: True))


def main(argv: Sequence[str] | None = None) -> int:
    _load_env()
    parser = argparse.ArgumentParser(description="Smoke test: extract the first failing target and ask Gemini for a patch.")
    parser.add_argument("target", nargs="?", default=os.environ.get("PATCHPILOT_TARGET_REPO", "demo_repo"))
    parser.add_argument("--timeout", type=float, default=float(os.environ.get("PATCHPILOT_TEST_TIMEOUT", "60")),
                        help="pytest timeout in seconds")
    parser.add_argument("--model", default=None, help=f"Gemini model (default: ${ENV_MODEL} or {DEFAULT_MODEL})")
    parser.add_argument("--index", type=int, default=1, help="which extracted target to fix (1-based)")
    parser.add_argument("--show-prompt", action="store_true", help="print the exact prompt sent to Gemini")
    args = parser.parse_args(argv)

    target = Path(args.target).resolve()
    repo_root = target if target.is_dir() else target.parent

    result = TestRunner(timeout=args.timeout).run(target)
    print(f"pytest: exit {result.return_code}, {len(result.failures)} failing test(s)")
    if not result.failures:
        if result.passed:
            print("All tests passed - nothing to fix.")
            return 0
        tail = "\n".join((result.stderr or result.stdout).strip().splitlines()[-15:])
        print(f"No failures could be parsed. Last output:\n{tail}")
        return 1

    groups = ASTExtractor(repo_root).deduplicate_targets(result.failures).groups
    if not 1 <= args.index <= len(groups):
        print(f"--index must be between 1 and {len(groups)}", file=sys.stderr)
        return 2
    group = groups[args.index - 1]
    ctx = group.context
    print(f"\nTarget {args.index}/{len(groups)}: {ctx.qualified_name}  "
          f"({ctx.file_path}:{ctx.start_line}-{ctx.end_line}), {len(group.failures)} failure(s)")
    for nodeid in group.test_nodeids:
        print(f"  - {nodeid}")

    if args.show_prompt:
        print("\n" + "-" * 30 + " prompt " + "-" * 30 + "\n" + build_prompt(
            ctx, group.failures, group.test_contexts) + "\n" + "-" * 69)

    if not api_key_configured():
        print("\nNo patch was requested; the extraction above still ran.\n\n" + SETUP_MESSAGE)
        return 0  # an unconfigured smoke test is skipped, not failed

    try:
        proposal = PatchFixer(model=args.model).propose_patch_for_group(group)
    except FixerError as exc:
        print(f"\nFixer error: {exc}", file=sys.stderr)
        return 1
    _print_proposal(proposal)

    # Prove the patch applies cleanly - in a sandbox only; the real repo is never touched here.
    try:
        with SandboxSession(repo_root) as sandbox:
            sandbox.apply_context_patch(ctx, proposal.fixed_code)
            print("\nDiff preview (sandbox only; the repo is unchanged):\n")
            print(sandbox.generate_unified_diff() or "(no changes)")
    except SandboxError as exc:
        print(f"\nPatch did not apply in the sandbox: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
