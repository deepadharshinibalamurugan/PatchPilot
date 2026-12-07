"""Closed-loop self-healing orchestrator: baseline -> extract -> fix -> verify -> (promote).

    report = PatchOrchestrator("demo_repo", max_retries=3, auto_promote=False).run()
    print(report.status)            # healed | partial | failed | no_failures | dry_run

How a run works
---------------
1. Baseline: run the suite on the original repo. All green -> ``no_failures``, nothing else happens.
2. Open a ``SandboxSession``. Every edit and every re-run happens in that copy.
3. Pick the first failing target (``ASTExtractor``, incl. callee resolution + dedup) and give it up
   to ``max_retries`` attempts. Each attempt: ask Gemini -> validate -> apply in the sandbox ->
   re-run the suite. A target is *healed* when its own failing tests pass and nothing new broke;
   otherwise the patch is rolled back and the failure output goes into the next prompt.
4. After a healed target, targets are re-derived from the *new* failures. That keeps line numbers
   correct, and a fix that also cures another target saves a Gemini call.
5. Final verification: full suite in the sandbox. Only if it passes (exit code 0) *and*
   ``auto_promote`` is set are the changes copied back to the real repo.

``max_retries`` is the number of attempts per target (3 = three tries, not 1 + 3).
``dry_run`` is plan-only: baseline + extraction, no Gemini calls, no patches, no promotion.

Quick try:  python -m core.orchestrator demo_repo --dry-run
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

from core.extractor import ASTExtractor, TargetGroup
from core.fixer import (
    SETUP_MESSAGE,
    GeminiAPIError,
    InvalidPatchError,
    MissingAPIKeyError,
    ModelOutputError,
    PatchFixer,
    build_attempt_record,
    build_prompt,
    resolve_model,
    summarize_run,
)
from core.runner import FailureRecord, RunResult, TestRunner
from core.sandbox import PatchError, PromotionError, SandboxSession

RunStatus = Literal["healed", "partial", "failed", "no_failures", "dry_run"]
TargetStatus = Literal["healed", "failed", "skipped", "planned"]
AttemptOutcome = Literal[
    "passed",        # target's tests pass, nothing new broke
    "tests_failed",  # target's tests still fail (or pytest crashed / timed out)
    "regression",    # target's tests pass, but previously passing tests now fail
    "syntax_error",  # fixer could not produce valid code for the target
    "apply_error",   # the sandbox refused the patch
    "model_error",   # Gemini returned nothing usable (empty / blocked / truncated)
]

MAX_FEEDBACK_CHARS = 2000


# --------------------------------------------------------------------------- report model
@dataclass
class PatchAttempt:
    """One try at fixing one target."""

    attempt: int
    outcome: AttemptOutcome
    root_cause_analysis: str = ""
    confidence_score: float | None = None
    explanation: str = ""
    fixed_code: str = ""
    diff: str = ""  # just this attempt's change (empty if nothing was applied)
    error_summary: str = ""  # what went wrong, as fed to the next attempt
    duration_s: float = 0.0

    @property
    def passed(self) -> bool:
        return self.outcome == "passed"


@dataclass
class TargetHealingResult:
    qualified_name: str
    file_path: str
    start_line: int
    end_line: int
    failing_tests: list[str]
    status: TargetStatus
    attempts: list[PatchAttempt] = field(default_factory=list)
    diff: str = ""  # the accepted patch ("" unless healed)
    note: str = ""
    context_metrics: dict[str, Any] = field(default_factory=dict)
    blast_radius: dict[str, Any] = field(default_factory=dict)


@dataclass
class HealingReport:
    status: RunStatus
    repo_root: str
    model: str
    max_retries: int
    dry_run: bool
    auto_promote: bool
    baseline_failing_tests: list[str] = field(default_factory=list)
    targets: list[TargetHealingResult] = field(default_factory=list)
    final_diff: str = ""  # cumulative original-vs-sandbox diff of every kept patch
    final_return_code: int | None = None  # exit code of the last full-suite run
    final_passed: bool = False
    regression_verification: dict[str, Any] = field(default_factory=dict)
    blast_radius: dict[str, Any] = field(default_factory=dict)
    promoted: bool = False
    promoted_files: list[str] = field(default_factory=list)
    duration_s: float = 0.0
    error: str = ""  # fatal problem (API down, promotion refused, nothing extractable...)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


# --------------------------------------------------------------------------- helpers
def _target_key(group: TargetGroup) -> tuple[str, str, int]:
    ctx = group.context
    return (ctx.file_path, ctx.qualified_name, ctx.start_line if ctx.is_fallback else 0)


def _failing_ids(failures: Sequence[FailureRecord]) -> set[str]:
    return {f.test_nodeid for f in failures}


def _build_context_metrics(repo_root: Path, file_path: str, start_line: int, end_line: int) -> dict[str, Any]:
    target_file = repo_root / file_path
    total_lines = 0
    if target_file.is_file():
        total_lines = len(target_file.read_text(encoding="utf-8", errors="replace").splitlines())

    extracted_lines = max(1, (end_line - start_line + 1)) if start_line > 0 and end_line >= start_line else 1
    saved_pct = round(((total_lines - extracted_lines) / total_lines) * 100, 1) if total_lines > extracted_lines else 0.0
    return {
        "extracted_lines": extracted_lines,
        "file_total_lines": total_lines,
        "context_saved_pct": saved_pct,
        "scope": "function_ast",
    }


def _build_diff_blast_radius(diff_text: str, allowed_files: set[str] | None = None) -> dict[str, Any]:
    lines_added = 0
    lines_removed = 0
    modified_files: list[str] = []
    current_file = ""

    for line in diff_text.splitlines():
        if line.startswith("+++ b/"):
            current_file = line[6:].strip()
            if current_file and current_file not in modified_files:
                modified_files.append(current_file)
        elif line.startswith("+") and not line.startswith("+++"):
            lines_added += 1
        elif line.startswith("-") and not line.startswith("---"):
            lines_removed += 1

    if not modified_files and allowed_files and (lines_added or lines_removed):
        modified_files = sorted(allowed_files)

    unexpected_files = (
        [f for f in modified_files if f not in allowed_files]
        if allowed_files is not None
        else []
    )
    return {
        "lines_added": lines_added,
        "lines_removed": lines_removed,
        "net_line_delta": lines_added - lines_removed,
        "modified_files": modified_files,
        "unexpected_files": unexpected_files,
        "within_scope": len(unexpected_files) == 0,
    }


def _judge(run: RunResult, target_ids: set[str], before_ids: set[str]) -> tuple[AttemptOutcome, str]:
    """Decide what a post-patch test run means for this target.

    Healed = the target's own tests pass and no test outside ``before_ids`` fails. Other,
    pre-existing failures are fine: they are other targets' business. Returns the outcome and the
    feedback text for the next attempt.
    """
    if run.passed:
        return "passed", ""
    if run.timed_out or not run.failures:  # nothing parsable: crash, timeout, no tests collected
        return "tests_failed", summarize_run(run)

    after_ids = _failing_ids(run.failures)
    still_failing = sorted(target_ids & after_ids)
    new_failures = sorted(after_ids - before_ids)
    if not still_failing and not new_failures:
        return "passed", ""

    lines: list[str] = []
    if still_failing:
        lines.append("Target tests still failing: " + ", ".join(still_failing))
    if new_failures:
        lines.append("Patch broke tests that passed before: " + ", ".join(new_failures))
    relevant = set(still_failing) | set(new_failures)
    details = "\n\n".join(
        f"{f.test_nodeid}: {f.error_type}: {f.error_message.strip().splitlines()[0] if f.error_message.strip() else ''}"
        f"\n{f.traceback_snippet}".rstrip()
        for f in run.failures if f.test_nodeid in relevant
    )
    feedback = ("\n".join(lines) + "\n\n" + details)[:MAX_FEEDBACK_CHARS]
    return ("tests_failed" if still_failing else "regression"), feedback


@dataclass
class _TargetOutcome:
    result: TargetHealingResult
    failures_after: list[FailureRecord] | None  # failures of the kept state; None if rolled back
    fatal: str = ""  # set when the whole run should stop (e.g. Gemini unreachable)


# --------------------------------------------------------------------------- orchestrator
class PatchOrchestrator:
    """Runs the closed healing loop. Injectable ``runner`` / ``fixer`` make it testable offline."""

    def __init__(
        self,
        repo_root: Path | str,
        max_retries: int = 3,
        model: str | None = None,
        auto_promote: bool = False,
        dry_run: bool = False,
        *,
        runner: TestRunner | None = None,
        fixer: PatchFixer | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        if not self.repo_root.is_dir():
            raise ValueError(f"repo_root is not a directory: {self.repo_root}")
        if max_retries < 1:
            raise ValueError("max_retries must be at least 1")
        self.max_retries = max_retries
        self.auto_promote = auto_promote
        self.dry_run = dry_run
        self.runner = runner or TestRunner.from_env()
        self._fixer = fixer
        self.model = fixer.model if fixer is not None else resolve_model(model)
        self._progress = progress

    # -- public API ---------------------------------------------------------
    def run(self) -> HealingReport:
        started = time.monotonic()
        self._say(f"Baseline: running the test suite in {self.repo_root} ...")
        baseline = self.runner.run(self.repo_root)

        report = HealingReport(
            status="failed", repo_root=str(self.repo_root), model=self.model,
            max_retries=self.max_retries, dry_run=self.dry_run, auto_promote=self.auto_promote,
            baseline_failing_tests=sorted(_failing_ids(baseline.failures)),
        )
        if baseline.passed:
            self._say("All tests already pass - nothing to heal.")
            report.status, report.final_passed, report.final_return_code = "no_failures", True, 0
            report.regression_verification = {
                "passed": True,
                "exit_code": 0,
                "scope": "full_pytest_suite",
                "reason": "baseline_already_green",
            }
            return self._done(report, started)
        if not baseline.failures:
            report.error = "Baseline failed but no failing tests could be parsed:\n" + summarize_run(baseline)
            report.regression_verification = {
                "passed": False,
                "exit_code": baseline.return_code,
                "scope": "full_pytest_suite",
                "reason": "baseline_unparseable",
            }
            return self._done(report, started)

        self._say(f"Baseline: {len(report.baseline_failing_tests)} failing test(s).")
        if self.dry_run:
            return self._done(self._plan(report, baseline), started)

        fixer = self._fixer or PatchFixer(model=self.model)  # may raise MissingAPIKeyError: nothing created yet
        with SandboxSession(self.repo_root) as sandbox:
            report.targets, report.error, report.notes = self._heal_all(sandbox, fixer, baseline.failures)

            final = sandbox.run_tests(self.runner) if sandbox.changed_files() else baseline
            report.final_return_code, report.final_passed = final.return_code, final.passed
            report.final_diff = sandbox.generate_unified_diff()
            allowed_files = {t.file_path for t in report.targets if t.status == "healed"}
            report.blast_radius = _build_diff_blast_radius(report.final_diff, allowed_files=allowed_files)
            report.regression_verification = {
                "passed": bool(final.passed),
                "exit_code": final.return_code,
                "scope": "full_pytest_suite",
            }

            healed = [t for t in report.targets if t.status == "healed"]
            report.status = "healed" if healed and final.passed else "partial" if healed else "failed"

            if report.status == "healed" and self.auto_promote:
                if not report.blast_radius.get("within_scope", True):
                    report.error = (
                        f"Promotion refused: unexpected files modified -> "
                        f"{', '.join(report.blast_radius.get('unexpected_files', []))}"
                    )
                else:
                    try:
                        report.promoted_files = sandbox.promote_to_repo().promoted
                        report.promoted = True
                        self._say(f"Promoted {', '.join(report.promoted_files)} to {self.repo_root}")
                    except PromotionError as exc:
                        report.error = f"Promotion refused: {exc}"
        return self._done(report, started)

    # -- planning (dry run) -------------------------------------------------
    def _plan(self, report: HealingReport, baseline: RunResult) -> HealingReport:
        dedup = ASTExtractor(self.repo_root).deduplicate_targets(baseline.failures)
        for group in dedup.groups:
            ctx = group.context
            prompt = build_prompt(ctx, group.failures, group.test_contexts)
            metrics = _build_context_metrics(self.repo_root, ctx.file_path, ctx.start_line, ctx.end_line)
            report.targets.append(TargetHealingResult(
                qualified_name=ctx.qualified_name, file_path=ctx.file_path,
                start_line=ctx.start_line, end_line=ctx.end_line,
                failing_tests=sorted(set(group.test_nodeids)), status="planned",
                note=f"would send ~{len(prompt):,} prompt characters to {self.model}",
                context_metrics=metrics,
            ))
        report.notes = [f"unresolved: {r.test_nodeid}: {why}" for r, why in dedup.unresolved]
        report.status = "dry_run"
        return report

    # -- the healing loop ---------------------------------------------------
    def _heal_all(
        self, sandbox: SandboxSession, fixer: PatchFixer, baseline_failures: list[FailureRecord]
    ) -> tuple[list[TargetHealingResult], str, list[str]]:
        """Heal targets one at a time, always re-deriving them from the current failures."""
        results: list[TargetHealingResult] = []
        notes: list[str] = []
        attempted: set[tuple[str, str, int]] = set()
        failures = list(baseline_failures)
        fatal = ""

        while failures and not fatal:
            dedup = ASTExtractor(sandbox.sandbox_dir).deduplicate_targets(failures)  # fresh: no stale cache
            if not attempted:
                notes += [f"unresolved: {r.test_nodeid}: {why}" for r, why in dedup.unresolved]
            pending = [g for g in dedup.groups if _target_key(g) not in attempted]
            if not pending:
                if not attempted:
                    fatal = "No failing target could be extracted from the failures."
                break

            group = pending[0]
            attempted.add(_target_key(group))
            self._say(f"Target {len(attempted)}: {group.context.qualified_name} "
                      f"({len(set(group.test_nodeids))} failing test(s))")
            outcome = self._heal_target(sandbox, fixer, group, failures)
            results.append(outcome.result)
            if outcome.failures_after is not None:  # healed: continue from the new failure set
                failures = outcome.failures_after
            if outcome.fatal:
                fatal = outcome.fatal
                results += [self._skipped(g, fatal) for g in pending[1:]]
        return results, fatal, notes

    def _heal_target(
        self, sandbox: SandboxSession, fixer: PatchFixer, group: TargetGroup, before: list[FailureRecord]
    ) -> _TargetOutcome:
        ctx = group.context
        metrics = _build_context_metrics(sandbox.sandbox_dir, ctx.file_path, ctx.start_line, ctx.end_line)
        result = TargetHealingResult(
            qualified_name=ctx.qualified_name, file_path=ctx.file_path,
            start_line=ctx.start_line, end_line=ctx.end_line,
            failing_tests=sorted(set(group.test_nodeids)), status="failed",
            context_metrics=metrics,
        )
        target_ids, before_ids = set(result.failing_tests), _failing_ids(before)
        history: list[dict[str, Any]] = []  # fed to Gemini so it sees what already failed and why

        for number in range(1, self.max_retries + 1):
            started = time.monotonic()
            try:
                attempt, failures_after = self._attempt(
                    number, sandbox, fixer, group, history, target_ids, before_ids)
            except GeminiAPIError as exc:  # fixer already retried transient errors: stop the run
                attempt = PatchAttempt(number, "model_error", error_summary=str(exc))
                attempt.duration_s = time.monotonic() - started
                result.attempts.append(attempt)
                result.note = "stopped: Gemini API unavailable"
                return _TargetOutcome(result, None, fatal=f"Gemini API error: {exc}")

            attempt.duration_s = time.monotonic() - started
            result.attempts.append(attempt)
            self._say(f"  attempt {number}/{self.max_retries}: {attempt.outcome}"
                      + (f" - {attempt.error_summary.splitlines()[0]}" if attempt.error_summary else ""))
            if attempt.passed:
                result.status = "healed"
                result.diff = attempt.diff
                result.blast_radius = _build_diff_blast_radius(attempt.diff, allowed_files={ctx.file_path})
                return _TargetOutcome(result, failures_after)
        return _TargetOutcome(result, None)

    def _attempt(
        self, number: int, sandbox: SandboxSession, fixer: PatchFixer, group: TargetGroup,
        history: list[dict[str, Any]], target_ids: set[str], before_ids: set[str],
    ) -> tuple[PatchAttempt, list[FailureRecord] | None]:
        """One closed-loop cycle: propose -> validate -> apply -> re-run -> judge (-> rollback)."""
        ctx = group.context
        attempt = PatchAttempt(number, "model_error")

        try:
            proposal = fixer.propose_patch_for_group(group, history)  # validates syntax + shape
        except InvalidPatchError as exc:
            attempt.outcome, attempt.error_summary = "syntax_error", str(exc)
            if exc.proposal is not None:
                self._fill(attempt, exc.proposal)
                history.append(build_attempt_record(exc.proposal, stage="syntax", error=str(exc)))
            return attempt, None
        except ModelOutputError as exc:  # nothing to feed back; just try again
            attempt.error_summary = str(exc)
            return attempt, None
        self._fill(attempt, proposal)

        checkpoint = sandbox.checkpoint()
        try:
            sandbox.apply_context_patch(ctx, proposal.fixed_code)
        except PatchError as exc:
            attempt.outcome, attempt.error_summary = "apply_error", str(exc)
            history.append(build_attempt_record(proposal, stage="apply", error=str(exc)))
            return attempt, None
        attempt.diff = sandbox.diff_since(checkpoint)

        run = sandbox.run_tests(self.runner)  # whole suite, inside the sandbox
        outcome, feedback = _judge(run, target_ids, before_ids)
        attempt.outcome, attempt.error_summary = outcome, feedback
        if outcome == "passed":
            return attempt, list(run.failures)

        sandbox.rollback(checkpoint)  # next attempt starts from the untouched code again
        history.append(build_attempt_record(proposal, stage="tests", error=feedback))
        return attempt, None

    # -- small utilities ----------------------------------------------------
    @staticmethod
    def _fill(attempt: PatchAttempt, proposal: Any) -> None:
        attempt.root_cause_analysis = proposal.root_cause_analysis
        attempt.confidence_score = proposal.confidence_score
        attempt.explanation = proposal.explanation
        attempt.fixed_code = proposal.fixed_code

    @staticmethod
    def _skipped(group: TargetGroup, reason: str) -> TargetHealingResult:
        ctx = group.context
        return TargetHealingResult(
            qualified_name=ctx.qualified_name, file_path=ctx.file_path,
            start_line=ctx.start_line, end_line=ctx.end_line,
            failing_tests=sorted(set(group.test_nodeids)), status="skipped", note=f"not attempted: {reason}",
        )

    def _done(self, report: HealingReport, started: float) -> HealingReport:
        report.duration_s = time.monotonic() - started
        return report

    def _say(self, message: str) -> None:
        if self._progress is not None:
            self._progress(message)


# --------------------------------------------------------------------------- report formatting
_MARK = {"healed": "HEALED", "failed": "FAILED", "skipped": "SKIPPED", "planned": "PLANNED"}


def _indent(text: str, prefix: str) -> str:
    return "\n".join(prefix + line if line else prefix.rstrip() for line in text.rstrip("\n").split("\n"))


def format_report(report: HealingReport) -> str:
    """Human-readable summary of a run."""
    out = [
        f"PatchPilot - {report.repo_root}",
        f"model: {report.model} | max attempts per target: {report.max_retries} | "
        f"{'DRY RUN | ' if report.dry_run else ''}auto-promote: {'on' if report.auto_promote else 'off'}",
        f"Baseline failing tests: {len(report.baseline_failing_tests)}",
        "",
    ]
    for i, target in enumerate(report.targets, start=1):
        span = f"{target.file_path}:{target.start_line}-{target.end_line}"
        out.append(f"[{i}/{len(report.targets)}] {target.qualified_name}  ({span})  -> {_MARK[target.status]}")
        out += [f"    failing test: {t}" for t in target.failing_tests]
        if target.context_metrics:
            cm = target.context_metrics
            out.append(
                f"    context: {cm.get('extracted_lines')}/{cm.get('file_total_lines')} lines "
                f"({cm.get('context_saved_pct', 0)}% saved)"
            )
        if target.blast_radius:
            br = target.blast_radius
            out.append(
                f"    blast radius: +{br.get('lines_added', 0)}/-{br.get('lines_removed', 0)} lines "
                f"(within_scope={br.get('within_scope', True)})"
            )
        if target.note:
            out.append(f"    note: {target.note}")
        for att in target.attempts:
            conf = f", confidence {att.confidence_score:.2f}" if att.confidence_score is not None else ""
            out.append(f"    attempt {att.attempt}: {att.outcome.upper()}{conf} ({att.duration_s:.1f}s)")
            if att.root_cause_analysis:
                out.append(f"        diagnosis:   {att.root_cause_analysis}")
            if att.explanation:
                out.append(f"        explanation: {att.explanation}")
            if att.error_summary:
                out += ["        why it failed:", _indent(att.error_summary, "          | ")]
            if att.diff:
                out += ["        diff:", _indent(att.diff, "          ")]
        out.append("")

    if report.targets and not report.dry_run:
        verdict = "PASSED" if report.final_passed else "FAILED"
        out.append(f"Final verification (sandbox, full suite): {verdict} (exit code {report.final_return_code})")
        if report.final_diff:
            out += ["", "Combined diff of kept patches:", _indent(report.final_diff, "  ")]
        if report.promoted:
            out.append(f"\nPromoted to the real repo: {', '.join(report.promoted_files)}")
        elif report.status == "healed":
            out.append("\nNot promoted (sandbox only). Re-run with --promote to apply the patches to the repo.")
        elif report.status == "partial":
            out.append("\nNot promoted: promotion needs the full suite to pass.")
    for note in report.notes:
        out.append(f"note: {note}")
    if report.error:
        out.append(f"ERROR: {report.error}")
    if out[-1] != "":
        out.append("")
    out.append(f"RESULT: {report.status.upper()} in {report.duration_s:.1f}s")
    return "\n".join(out)


# --------------------------------------------------------------------------- CLI
_EXIT_OK = {"healed", "no_failures", "dry_run"}


def main(argv: Sequence[str] | None = None) -> int:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    parser = argparse.ArgumentParser(description="Heal failing tests: extract -> Gemini patch -> verify in a sandbox.")
    parser.add_argument("target", nargs="?", default=os.environ.get("PATCHPILOT_TARGET_REPO", "demo_repo"))
    parser.add_argument("--max-retries", type=int, default=3, help="attempts per target (default: 3)")
    parser.add_argument("--dry-run", action="store_true", help="plan only: no Gemini calls, no patches")
    parser.add_argument("--promote", action="store_true",
                        help="copy the patches back to the repo, but only if the full suite passes in the sandbox")
    parser.add_argument("--json", action="store_true", help="print the report as JSON (progress goes to stderr)")
    parser.add_argument("--model", default=None, help="Gemini model (default: $PATCHPILOT_GEMINI_MODEL or built-in)")
    parser.add_argument("--timeout", type=float, default=float(os.environ.get("PATCHPILOT_TEST_TIMEOUT", "60")),
                        help="pytest timeout in seconds per run")
    args = parser.parse_args(argv)

    try:
        orchestrator = PatchOrchestrator(
            args.target, max_retries=args.max_retries, model=args.model,
            auto_promote=args.promote, dry_run=args.dry_run,
            runner=TestRunner(timeout=args.timeout),
            progress=lambda msg: print(msg, file=sys.stderr, flush=True),
        )
        report = orchestrator.run()
    except MissingAPIKeyError as exc:
        print(f"{exc}\nNothing was patched. Tip: --dry-run previews the plan without an API key.", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(report.to_json() if args.json else format_report(report))
    return 0 if report.status in _EXIT_OK and not report.error else 1


if __name__ == "__main__":
    raise SystemExit(main())