// ---- 7b. stated causes (local LLM, grounded)
const CZ = D.causal;
$("cadesc").innerHTML = `Each problem entry that states a cause and belongs to a recurring issue was read by a language model running on this
  machine, which wrote down the component, the stated cause and the effect, using only words in the entry (anything not in the entry is dropped).
  Effects are grouped into a few outcomes; under each, the causes operators gave most often.`;
(function () {
  let cur = SITES[SITES.length - 1];
  const tabs = $("tabsC");
  const draw = () => {
    tabs.querySelectorAll("button").forEach(b => b.classList.toggle("on", b.dataset.s === cur));
    const v = CZ.sites[cur];
    if (!v || !v.outcomes.length) { $("catab").innerHTML = `<div class="hint">No causal relations read yet for this site.</div>`; $("canote").innerHTML = ""; return; }
    const omax = Math.max(...v.outcomes.map(o => o.n));
    $("catab").innerHTML = v.outcomes.map(o => `<div class="issue"><div class="bar"><span class="l" style="width:150px;font-weight:700;color:var(--ink)">${esc(o.outcome)}</span>
        <span class="t"><span style="width:${100*(o.n-o.n_conj)/omax}%;background:var(--accent2)"></span><span style="width:${100*o.n_conj/omax}%;background:var(--warn)"></span></span>
        <span class="v">${fmt(o.n)}</span></div>
      ${o.mechanisms.map(m => `<div class="sample"><b>${m.n}${m.n_conj ? ` (${m.n_conj} hedged)` : ""}</b> ${esc(m.component)}: ${esc(m.cause)}</div>`).join("")}</div>`).join("");
    $("canote").innerHTML = `${fmt(v.with_relation)} of ${fmt(v.read)} entries read at ${SN(cur)} gave a complete statement (component, cause and effect);
      ${fmt(v.hedged)} of ${fmt(v.relations)} statements are hedged (orange). Counts are entries; unit numbers are removed so "11" and "12 charging pump" pool.`;
  };
  tabs.innerHTML = SITES.map(s => `<button data-s="${s}">${SN(s)}</button>`).join("");
  tabs.addEventListener("click", e => { if (e.target.dataset.s) { cur = e.target.dataset.s; draw(); } });
  draw();
})();
