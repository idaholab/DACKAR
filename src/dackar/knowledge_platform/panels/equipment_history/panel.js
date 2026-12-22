// ---- equipment history (list match)
(function () {
  const E = D.equipment_history; const docs = E.documents_by_tag || {};
  const dl = E.documents_linked || {};
  $("ehdesc").innerHTML = `Components from the plant's equipment list, as the records name them: ${fmt(E.records_linked)} log entries name
    ${fmt(E.tags_linked)} listed components${dl.work_order ? `, and ${fmt(dl.work_order)} work orders and ${fmt(dl.condition_report || 0)} condition reports
    name them by tag` : ""}. Listed here: components named in at least 6 separate months.`;
  let cur = SITES[0]; const tabs = $("tabsE");
  const draw = () => {
    tabs.querySelectorAll("button").forEach(b => b.classList.toggle("on", b.dataset.s === cur));
    const rows = E.top[cur] || [];
    $("ehtab").innerHTML = `<table><tr><th>Component</th><th>Name in the list</th><th class="num">Log entries</th><th class="num">Months</th>
      <th>Span</th><th class="num">Work orders</th><th class="num">Condition reports</th><th>Failure terms</th></tr>` +
      rows.map(r => { const d = docs[r.tag] || {}; return `<tr><td style="font-family:var(--mono);white-space:nowrap">${esc(r.tag)}</td>
        <td>${esc(r.description || "–")}<details><summary>First and last entry</summary>${r.samples.map(x => `<div class="sample"><b>${x.date}</b> ${esc(x.text)}</div>`).join("")}</details></td>
        <td class="num">${fmt(r.entries)}</td><td class="num">${r.months}</td><td style="white-space:nowrap">${r.first}–${r.last}</td>
        <td class="num">${d.work_order == null ? "–" : fmt(d.work_order)}</td><td class="num">${d.condition_report == null ? "–" : fmt(d.condition_report)}</td>
        <td>${r.failures.map(esc).join(", ")}</td></tr>`; }).join("") + `</table>`;
    $("ehnote").innerHTML = `${fmt(E.recurring[cur] || 0)} listed components recur over 6 months or more (top ${rows.length} shown). Log entries are counted as
      distinct texts. Work orders and condition reports are counted where they write the component's full tag. ${E.note || ""}`;
  };
  tabs.innerHTML = SITES.map(s => `<button data-s="${s}">${SN(s)} · ${fmt(E.recurring[s] || 0)}</button>`).join("");
  tabs.addEventListener("click", e => { if (e.target.dataset.s) { cur = e.target.dataset.s; draw(); } });
  draw();
})();
