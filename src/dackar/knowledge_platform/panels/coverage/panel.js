// ---- coverage: what each part of the page reads (rows from the builder)
(D.coverage_rows || []).forEach(([l, n, what]) => $("cov").insertAdjacentHTML("beforeend",
   `<div class="bar"><span class="l" style="width:330px">${esc(l)}</span><span class="t"><span style="width:${Math.max(0.6, 100*n/CV.all)}%;background:var(--accent2)"></span></span>
    <span class="v" style="width:220px">${fmt(n)} ${esc(what)} (${(100*n/CV.all).toFixed(1)}%)</span></div>`));
if ((D.panels_skipped || []).length) $("cov").insertAdjacentHTML("beforeend", `<div class="hint">Not shown, because the analysis they need did not run
  for this plant: ${D.panels_skipped.map(p => esc(p.panel.replace(/_/g, " "))).join(", ")}.</div>`);
$("covnote").innerHTML = !CV.recurrence ? "" : CV.problem_scope
  ? `The problem lists read only ${esc(CV.problem_scope)} entries, and of those only the ones that contain a problem word (trip, failed, leak,
    vibration, erratic, would not, ...): ${fmt(CV.recurrence)} distinct entries.`
  : `The problem lists read ${(100*CV.recurrence/CV.all).toFixed(1)}% of all entries on purpose: the rest are routine
  status lines or exact repeats. An entry is read for recurrence only if it contains a problem word (trip, failed, leak, vibration, erratic, would not, ...).`;
