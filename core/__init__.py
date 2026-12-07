"""PatchPilot core: test execution, failure parsing, and AST context extraction.

Exports are resolved lazily (PEP 562). Eagerly importing submodules here would make
``python -m core.runner`` / ``python -m core.extractor`` emit a runpy RuntimeWarning,
because the module would already be in ``sys.modules`` before runpy executes it.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # for IDEs / type checkers only
    from core.extractor import (
        ASTExtractor, DedupResult, ExtractedContext, ExtractionError, TargetGroup,
    )
    from core.fixer import (
        FixerError, GeminiAPIError, InvalidPatchError, MissingAPIKeyError, ModelOutputError,
        PatchFixer, PatchProposal, build_attempt_record, build_prompt,
    )
    from core.orchestrator import (
        HealingReport, PatchAttempt, PatchOrchestrator, TargetHealingResult, format_report,
    )
    from core.runner import FailureRecord, RunResult, TestRunner, parse_failures
    from core.sandbox import (
        PatchError, PatchResult, PromotionConflict, PromotionError, PromotionRefused,
        PromotionResult, SandboxError, SandboxSession,
    )

_EXPORTS = {
    "FailureRecord": "core.runner",
    "RunResult": "core.runner",
    "TestRunner": "core.runner",
    "parse_failures": "core.runner",
    "ASTExtractor": "core.extractor",
    "DedupResult": "core.extractor",
    "ExtractedContext": "core.extractor",
    "ExtractionError": "core.extractor",
    "TargetGroup": "core.extractor",
    **{name: "core.orchestrator" for name in (
        "HealingReport", "PatchAttempt", "PatchOrchestrator", "TargetHealingResult", "format_report",
    )},
    **{name: "core.fixer" for name in (
        "FixerError", "GeminiAPIError", "InvalidPatchError", "MissingAPIKeyError", "ModelOutputError",
        "PatchFixer", "PatchProposal", "build_attempt_record", "build_prompt",
    )},
    **{name: "core.sandbox" for name in (
        "PatchError", "PatchResult", "PromotionConflict", "PromotionError", "PromotionRefused",
        "PromotionResult", "SandboxError", "SandboxSession",
    )},
}
__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module 'core' has no attribute {name!r}")
    return getattr(importlib.import_module(module), name)
