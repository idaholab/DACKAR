// ---- 6. equipment and failure terms (DACKAR NER)
const N = D.ner;
$("nerdesc").innerHTML = `DACKAR's entity recognition read the ${fmt(CV.recurrence)} problem entries and tagged equipment types (pump, fan, seal, breaker, ...)
  and failure terms (leak, trip, vibration, failure, ...). Left: equipment named most often, with the failure terms seen in the same entries.
  Right: equipment and failure pairs that appear together more often than chance, over at least 6 separate months.`;
$("ner").innerHTML = SITES.map((s, i) => {
  const v = N[s], omax = Math.max(1, ...v.offenders.map(o => o.entries));
  const off = v.offenders.map(o => `<div class="bar"><span class="l" style="width:130px">${esc(o.equipment)}</span>
      <span class="t"><span style="width:${100*o.entries/omax}%;background:${SC[i]}"></span></span>
      <span class="v" style="width:60px">${fmt(o.entries)}</span>
      <span style="width:150px;color:var(--faint);font-size:11px">${o.failures.map(f => esc(f.term)).join(", ")}</span></div>`).join("");
  const pr = `<table><tr><th>Equipment</th><th>Failure</th><th class="num">Entries</th><th class="num">Months</th><th class="num">× chance</th></tr>` +
    v.pairs.map(p => `<tr><td>${esc(p.equipment)}</td><td>${esc(p.failure)}</td><td class="num">${fmt(p.n)}</td><td class="num">${p.months}</td><td class="num">${p.lift.toFixed(1)}</td></tr>`).join("") + `</table>`;
  return `<div class="panel"><div class="nm" style="font-weight:700;margin-bottom:4px">${SN(s)}</div>
    <div class="hint" style="margin:0 0 8px">${pct(100*v.with_equipment/v.entries)} of problem entries name equipment, ${pct(100*v.with_failure/v.entries)} a failure term.</div>
    <div class="subh" style="font-size:12px;color:var(--muted);font-weight:600;margin:6px 0">Equipment named most often (entries · failure terms seen with it)</div>${off}
    <div class="subh" style="font-size:12px;color:var(--muted);font-weight:600;margin:14px 0 6px">Equipment and failure seen together</div>${pr}</div>`;
}).join("");
