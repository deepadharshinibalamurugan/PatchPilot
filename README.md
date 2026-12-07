# PatchPilot 🦊🛠️

**Autonomous Bug-Surgical Engine for Python Repositories**

PatchPilot is a local-first, self-healing code engine that detects failing `pytest` suites, isolates exact failing functions via Python's Abstract Syntax Tree (`ast`), generates and verifies candidate patches inside an isolated sandbox, and enforces strict blast-radius and full-suite regression checks before waiting for human approval.

---

## ✨ Key Features

- **Surgical AST Context Extraction:** Parses tracebacks and maps failing tests directly to target functions/methods using Python's `ast` module—sending only relevant function spans instead of full source files (saving ~79%+ prompt context).
- **Zero-Mutation Sandbox Execution:** Every candidate patch and `pytest` verification run occurs inside an isolated temporary copy of the repository (`SandboxSession`), automatically rolling back failed attempts without modifying original files.
- **Blast-Radius & Scope Guardrails:** Tracks exact `+added / -removed` line deltas and blocks patch promotion if unexpected files outside the target AST scope are modified.
- **Full-Suite Regression Proof:** Requires the entire `pytest` suite to pass (`exit code 0`) inside the sandbox before unlocking promotion.
- **Human-in-the-Loop Approval:** Defaults to `auto_promote=False` so developers inspect root-cause diagnostics, confidence scores, and unified diffs before clicking **Apply Verified Patch**.
- **Interactive Web Dashboard & CLI:** Includes an **Airy Studio** landing page and Testing Lab supporting both local repository paths and public GitHub repository URLs, alongside a JSON-capable CLI for CI/CD automation.

---

## 🏗️ Closed-Loop Architecture

```text
Failing Pytest Suite
        │
        ▼
[ 1. Baseline Runner ] ──► Captures failing test node IDs & tracebacks
        │
        ▼
[ 2. AST Extractor ]   ──► Isolates exact target function lines & context metrics
        │
        ▼
[ 3. Sandbox Loop ]    ──► Gemini root-cause diagnosis + candidate patch + pytest retry
        │
        ▼
[ 4. Guardrail Gate ]  ──► Verifies blast-radius scope + full-suite exit 0
        │
        ▼
[ 5. Human Approval ]  ──► Unified diff review & guarded promotion to repository
```

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 2. Configure Gemini

Create a `.env` file in the project root:

```dotenv
GEMINI_API_KEY=your_api_key_here
# Optional:
GEMINI_MODEL=gemini-2.5-flash
```

The built-in `demo_repo` can be audited without the API key in dry-run mode.

### 3. Launch the web dashboard

```bash
python -m api.server
```

Open `http://127.0.0.1:8000`.

### 4. Run from the CLI

```bash
python -m core.orchestrator demo_repo --dry-run
python -m core.orchestrator demo_repo
python -m core.orchestrator demo_repo --json
python -m core.orchestrator demo_repo --dry-run --json
```

PatchPilot also accepts public GitHub URLs and local repository paths.

---

## 🧪 How a Run Works

1. **Baseline:** Run the original pytest suite. If everything passes, PatchPilot reports `no_failures` and stops.
2. **Extract:** Map failing test node IDs and tracebacks to exact Python AST targets.
3. **Sandbox:** Copy the repository and apply candidate patches only inside the temporary sandbox.
4. **Verify:** Re-run the target tests and then the full pytest suite.
5. **Promote:** Return to the developer for approval only after scope and regression checks pass.

`--dry-run` performs baseline testing and AST extraction without Gemini calls, patching, or promotion.

---

## ⚙️ CLI Options

```text
--dry-run             Plan the repair without applying or promoting patches
--json                Emit a structured JSON report
--max-retries N       Set the number of repair attempts per target
--auto-promote        Promote only after all verification gates pass
--model NAME          Override the Gemini model
--timeout SECONDS     Set command timeout behavior
```

---

## 📁 Project Structure

```text
api/              FastAPI server and telemetry
core/             AST extraction, sandboxing, test runner, and orchestration
demo_repo/        Built-in failing Python example
demo_repo_test/   Additional demo repository test fixture
ui/               Interactive dashboard
runs/             JSONL telemetry output
```

---

## 🔒 Safety Model

- Original repositories are not modified during audit or candidate attempts.
- Patches remain isolated until explicit promotion is approved.
- Full-suite success is required for promotion.
- Unexpected files outside the target AST scope are treated as a blast-radius violation.
