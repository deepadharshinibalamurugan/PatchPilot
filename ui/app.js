const els = {
  healthPill: document.getElementById("api-health-pill"),
  navEnterLab: document.getElementById("nav-enter-lab"),
  heroQuickLaunch: document.getElementById("hero-quick-launch"),
  heroDryRun: document.getElementById("hero-dry-run"),
  repoInput: document.getElementById("repo-input"),
  retriesInput: document.getElementById("retries-input"),
  dryRunToggle: document.getElementById("dry-run-toggle"),
  runAuditBtn: document.getElementById("run-audit-btn"),
  refreshRunsBtn: document.getElementById("refresh-runs-btn"),
  statusBadge: document.getElementById("run-status-badge"),
  baselineCount: document.getElementById("baseline-count"),
  liveLogs: document.getElementById("live-logs"),
  targetsList: document.getElementById("targets-list"),
  diffViewer: document.getElementById("diff-viewer"),
  applyPatchBtn: document.getElementById("apply-patch-btn"),
  approvalHint: document.getElementById("approval-hint"),
  recentRunsList: document.getElementById("recent-runs-list"),
  metricContext: document.getElementById("metric-context"),
  metricContextSub: document.getElementById("metric-context-sub"),
  metricBlast: document.getElementById("metric-blast"),
  metricBlastSub: document.getElementById("metric-blast-sub"),
  metricRegression: document.getElementById("metric-regression"),
  metricRegressionSub: document.getElementById("metric-regression-sub"),
  heroContextStat: document.getElementById("hero-context-stat"),
  heroBlastStat: document.getElementById("hero-blast-stat"),
  heroRegressionStat: document.getElementById("hero-regression-stat"),
};

let activePollTimer = null;

function enterLab() {
  document.getElementById("testing-lab").scrollIntoView({ behavior: "smooth" });
}

async function checkHealth() {
  try {
    const res = await fetch("/health");
    if (!res.ok) throw new Error("API unavailable");
    els.healthPill.textContent = "Backend Connected";
    els.healthPill.className = "health-pill ok";
  } catch {
    els.healthPill.textContent = "Backend Offline";
    els.healthPill.className = "health-pill bad";
  }
}

function renderReport(report) {
  if (!report) return;

  const status = (report.status || "idle").toLowerCase();
  els.statusBadge.textContent = status.toUpperCase();
  els.statusBadge.className = `status-pill ${status === "healed" || status === "no_failures" ? "healed" : status === "failed" ? "failed" : "running"}`;

  const failingCount = (report.baseline_failing_tests || []).length;
  els.baselineCount.textContent = `${failingCount} failing`;

  // Context Efficiency aggregation
  const targets = report.targets || [];
  const withMetrics = targets.filter((t) => t.context_metrics && t.context_metrics.file_total_lines > 0);
  if (withMetrics.length) {
    const extracted = withMetrics.reduce((acc, t) => acc + (t.context_metrics.extracted_lines || 0), 0);
    const total = withMetrics.reduce((acc, t) => acc + (t.context_metrics.file_total_lines || 0), 0);
    const pct = total > extracted ? Math.round(((total - extracted) / total) * 100) : 0;
    els.metricContext.textContent = `${pct}% Context Saved`;
    els.metricContextSub.textContent = `Sent ${extracted} AST lines vs ${total} file lines`;
    els.heroContextStat.textContent = `${pct}% Saved`;
  } else {
    els.metricContext.textContent = "AST Scoped";
    els.metricContextSub.textContent = `${targets.length} target function(s) analyzed`;
  }

  // Blast Radius Guard
  const br = report.blast_radius || {};
  if (typeof br.lines_added === "number") {
    els.metricBlast.textContent = `+${br.lines_added} / -${br.lines_removed} lines`;
    els.metricBlastSub.textContent = br.within_scope ? "Within target AST scope" : "Unexpected file modified";
    els.heroBlastStat.textContent = `+${br.lines_added}/-${br.lines_removed} lines`;
  } else {
    els.metricBlast.textContent = report.dry_run ? "Dry Run (0 edits)" : "No diff";
    els.metricBlastSub.textContent = "Sandbox isolated";
  }

  // Regression Verification
  const rv = report.regression_verification || {};
  if (typeof rv.passed === "boolean") {
    els.metricRegression.textContent = rv.passed ? "PASSED (exit 0)" : `FAILED (exit ${rv.exit_code ?? 1})`;
    els.metricRegressionSub.textContent = `Scope: ${rv.scope || "full_pytest_suite"}`;
    els.heroRegressionStat.textContent = rv.passed ? "Verified (exit 0)" : "Check Required";
  } else {
    els.metricRegression.textContent = report.dry_run ? "Plan Only" : "Pending";
    els.metricRegressionSub.textContent = "Full pytest suite check";
  }

  // Render Target Cards
  els.targetsList.innerHTML = "";
  if (!targets.length) {
    els.targetsList.innerHTML = `<p class="muted">No failing targets extracted.</p>`;
  } else {
    targets.forEach((t) => {
      const lastAttempt = (t.attempts || [])[t.attempts.length - 1] || {};
      const conf = typeof lastAttempt.confidence_score === "number"
        ? ` • Confidence ${Math.round(lastAttempt.confidence_score * 100)}%`
        : "";
      const card = document.createElement("div");
      card.className = "target-item";
      card.innerHTML = `
        <div class="target-top">
          <span class="target-name">${t.qualified_name}</span>
          <span class="chip">${(t.status || "").toUpperCase()}</span>
        </div>
        <div class="muted">${t.file_path}:${t.start_line}-${t.end_line}${conf}</div>
        <p class="target-diag">${lastAttempt.root_cause_analysis || t.note || "Analyzed via AST target extractor."}</p>
      `;
      els.targetsList.appendChild(card);
    });
  }

  // Render Diff & Approval Gate
  els.diffViewer.textContent = report.final_diff || (report.dry_run ? "Dry-run plan complete. Uncheck Dry Run to generate verified patches." : "No diff produced.");
  const canPromote = !report.dry_run && report.status === "healed" && report.final_passed && !report.promoted;
  els.applyPatchBtn.disabled = !canPromote;
  if (report.promoted) {
    els.approvalHint.textContent = `Promoted to repository: ${(report.promoted_files || []).join(", ")}`;
  } else if (canPromote) {
    els.approvalHint.textContent = "All tests passed in sandbox. Ready to promote to repository.";
  } else {
    els.approvalHint.textContent = "Enabled automatically after full-suite verification passes.";
  }
}

async function loadRecentRuns() {
  try {
    const res = await fetch("/status");
    const data = await res.json();
    const runs = data.recent_runs || [];
    if (!runs.length) {
      els.recentRunsList.innerHTML = `<p class="muted">No recorded runs yet.</p>`;
      return;
    }
    els.recentRunsList.innerHTML = "";
    runs.forEach((entry) => {
      const rep = entry.report || {};
      const item = document.createElement("div");
      item.className = "run-item";
      item.innerHTML = `
        <div class="target-top">
          <span class="target-name">${entry.run_id}</span>
          <span class="chip">${(rep.status || "done").toUpperCase()}</span>
        </div>
        <div class="muted">${(rep.baseline_failing_tests || []).length} baseline failure(s) • ${Number(rep.duration_s || 0).toFixed(1)}s</div>
      `;
      item.addEventListener("click", () => renderReport(rep));
      els.recentRunsList.appendChild(item);
    });
  } catch {
    els.recentRunsList.innerHTML = `<p class="muted">Unable to load run history.</p>`;
  }
}

async function startAudit({ dryRunOverride = null } = {}) {
  enterLab();
  if (dryRunOverride !== null) {
    els.dryRunToggle.checked = dryRunOverride;
  }

  const payload = {
    target_repo: els.repoInput.value.trim() || "demo_repo",
    max_retries: Number(els.retriesInput.value) || 3,
    dry_run: els.dryRunToggle.checked,
    auto_promote: false,
  };

  els.runAuditBtn.disabled = true;
  els.applyPatchBtn.disabled = true;
  els.statusBadge.textContent = "RUNNING";
  els.statusBadge.className = "status-pill running";
  els.liveLogs.textContent = `Starting audit on ${payload.target_repo}...`;

  try {
    const res = await fetch("/run-audit", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Failed to start audit");

    const runId = data.run_id;
    if (activePollTimer) clearInterval(activePollTimer);

    activePollTimer = setInterval(async () => {
      const statusRes = await fetch(`/status?run_id=${encodeURIComponent(runId)}`);
      const statusData = await statusRes.json();
      if (Array.isArray(statusData.logs) && statusData.logs.length) {
        els.liveLogs.textContent = statusData.logs.join("\n");
        els.liveLogs.scrollTop = els.liveLogs.scrollHeight;
      }
      if (statusData.state === "completed") {
        clearInterval(activePollTimer);
        els.runAuditBtn.disabled = false;
        renderReport(statusData.result?.report);
        loadRecentRuns();
      } else if (statusData.state === "error") {
        clearInterval(activePollTimer);
        els.runAuditBtn.disabled = false;
        els.statusBadge.textContent = "ERROR";
        els.statusBadge.className = "status-pill failed";
        els.liveLogs.textContent += `\nError: ${statusData.error || "Unknown error"}`;
      }
    }, 1000);
  } catch (err) {
    els.runAuditBtn.disabled = false;
    els.statusBadge.textContent = "ERROR";
    els.statusBadge.className = "status-pill failed";
    els.liveLogs.textContent = `Error: ${err.message}`;
  }
}

async function applyVerifiedPatch() {
  const targetRepo = els.repoInput.value.trim() || "demo_repo";
  els.applyPatchBtn.disabled = true;
  els.approvalHint.textContent = "Promoting verified patch to repository...";

  try {
    const res = await fetch("/apply-patch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        target_repo: targetRepo,
        max_retries: Number(els.retriesInput.value) || 3,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Promotion refused");
    renderReport(data.report);
    loadRecentRuns();
  } catch (err) {
    els.approvalHint.textContent = `Promotion failed: ${err.message}`;
  }
}

els.navEnterLab.addEventListener("click", enterLab);
els.heroQuickLaunch.addEventListener("click", () => {
  els.repoInput.value = "demo_repo";
  startAudit({ dryRunOverride: false });
});
els.heroDryRun.addEventListener("click", () => startAudit({ dryRunOverride: true }));
els.runAuditBtn.addEventListener("click", () => startAudit());
els.refreshRunsBtn.addEventListener("click", loadRecentRuns);
els.applyPatchBtn.addEventListener("click", applyVerifiedPatch);
document.querySelectorAll(".preset-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    els.repoInput.value = btn.dataset.repo || "demo_repo";
    enterLab();
    els.repoInput.focus();
  });
});

checkHealth();
loadRecentRuns();