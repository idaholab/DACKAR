// ---- 4. problems that keep coming back
const B = D.hookB;
$("hbdesc").innerHTML = `Entries that mean the same thing (by meaning, not exact words), logged at least ${B.min_gap} days apart, grouped into issues.
  Ranked by how many separate months the issue appears in, weighted by problem content. Each strip shows occurrences per quarter.`;
const QALL = (() => { const out = []; for (let y = D.headline.year_first; y <= D.headline.year_last; y++) for (const m of ["01","04","07","10"]) out.push(`${y}-${m}`); return out; })();
function drawIssues(kind, host, tabs) {
  let cur = SITES[SITES.length - 1];
  const draw = () => {
    tabs.querySelectorAll("button").forEach(b => b.classList.toggle("on", b.dataset.s === cur));
    const list = B.top[cur + "|" + kind] || [];
    host.innerHTML = list.length ? list.map(i => {
      const qmax = Math.max(1, ...Object.values(i.quarters));
      const strip = QALL.map(q => { const v = i.quarters[q] || 0;
        return `<span style="height:${v ? 30 + 70 * v / qmax : 6}%;background:${v ? (kind === "recurring problem" ? "var(--accent2)" : "var(--mon)") : "var(--track)"}" title="${q}: ${v}"></span>`; }).join("");
      return `<div class="issue"><div class="top"><span class="nm">${esc(i.label)}${i.name_basis === "model_asserted" ? '<span class="auto" title="Name drafted by a local language model from this issue\'s entries; not yet reviewed">draft name</span>' : ""}${i.name_basis === "none" ? '<span class="auto">unnamed</span>' : ""}${i.auto_label ? '<span class="auto">(label from equipment words)</span>' : ""}${i.merged_from > 1 ? `<span class="auto">(${i.merged_from} groups merged)</span>` : ""}</span>
        <span class="meta">${fmt(i.texts)} entries · ${i.months} months · ${i.first}–${i.last} · ${fmt(i.wo)} cite a work order</span></div>
        <div class="strip">${strip}</div>
        ${i.causes && i.causes.length ? `<div class="sample" style="margin-left:0"><b>stated causes</b> ${i.causes.map(c =>
          `${esc(c.component)}: ${esc(c.cause)}, leading to ${esc(c.outcome)} (${c.n}${c.n_conj ? `, ${c.n_conj} hedged` : ""})`).join(" · ")}</div>` : ""}
        <details><summary>Sample entries</summary>${i.samples.map(x => `<div class="sample"><b>${x.date}</b> ${esc(x.text)}</div>`).join("")}</details></div>`;
    }).join("") : `<div class="hint">No ${kind}s at this site.</div>`;
  };
  tabs.innerHTML = SITES.map(s => `<button data-s="${s}">${SN(s)} · ${fmt(B.stats[s][kind === "recurring problem" ? "recurring" : "monitored"])}</button>`).join("");
  tabs.addEventListener("click", e => { if (e.target.dataset.s) { cur = e.target.dataset.s; draw(); } });
  draw();
}
drawIssues("recurring problem", $("recurring"), $("tabsR"));
