// ---- 6b. equipment tags
const TG = D.tags;
$("tagdesc").innerHTML = `Equipment IDs written in the problem entries (for example P-123A, CV-12345, 2R-34), listed when the same ID appears
  in problem entries in at least 6 separate months. The description is the one operators write next to the ID; the failure terms come from
  DACKAR's entity recognition on the same entries.`;
(function () {
  let cur = SITES[SITES.length - 1];
  const tabs = $("tabsT");
  const draw = () => {
    tabs.querySelectorAll("button").forEach(b => b.classList.toggle("on", b.dataset.s === cur));
    const v = TG[cur];
    $("tagtab").innerHTML = `<table><tr><th>Equipment ID</th><th>Description in the log</th><th class="num">Entries</th><th class="num">Months</th>
      <th>Span</th><th>Failure terms</th></tr>` + v.top.map(r => `<tr><td style="font-family:var(--mono);white-space:nowrap">${esc(r.tag)}</td>
      <td>${esc(r.description || "–")}${r.monitored ? ' <span class="auto">monitoring plan</span>' : ""}
        <details><summary>First and last entry</summary>${r.samples.map(x => `<div class="sample"><b>${x.date}</b> ${esc(x.text)}</div>`).join("")}</details></td>
      <td class="num">${fmt(r.entries)}</td><td class="num">${r.months}</td><td style="white-space:nowrap">${r.first}–${r.last}</td>
      <td>${r.failures.map(esc).join(", ")}</td></tr>`).join("") + `</table>`;
    $("tagnote").innerHTML = `${fmt(v.entries_with_tag)} of ${fmt(v.entries)} problem entries (${pct(100*v.entries_with_tag/v.entries)}) at ${SN(cur)} write an equipment ID;
      ${fmt(v.tags_recurring)} IDs recur over 6 months or more (top ${v.top.length} shown). ${fmt(v.list_entries)} entries that list more than 3 IDs
      (tests or rounds covering several pieces of equipment) are not counted toward any one ID. Operators often name equipment by word only ("the pump"),
      so this list is partial; the work-order record carries the exact equipment for every entry.`;
  };
  tabs.innerHTML = SITES.map(s => `<button data-s="${s}">${SN(s)} · ${fmt(TG[s].tags_recurring)}</button>`).join("");
  tabs.addEventListener("click", e => { if (e.target.dataset.s) { cur = e.target.dataset.s; draw(); } });
  draw();
})();
