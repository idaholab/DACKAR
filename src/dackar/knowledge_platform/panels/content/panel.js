// ---- 2. content
SITES.forEach((s, i) => $("tlegend").insertAdjacentHTML("beforeend", `<span><i style="background:${SC[i]}"></i>${SN(s)}</span>`));
const CT = [["% cite a work order", "Entries citing a work order", pct], ["distinct work orders cited", "Distinct work orders cited", fmt],
  ["% cite a work request or action request", "Citing a work request or action request", pct],
  ["% by tag or word", "Entries naming equipment", pct], ["% trip / scram / runback", "Trip / scram / runback", pct],
  ["% failure / degraded", "Failure / degraded", pct], ["% leak", "Leak", pct],
  ["  of 'trip / scram / runback': % citing a work order", "…of trip entries, citing a work order", pct]];
$("content").innerHTML = `<tr><th></th>${SITES.map(s => `<th class="num">${SN(s)}</th>`).join("")}</tr>` +
  CT.map(([k, l, f]) => `<tr><td>${l}</td>${SITES.map(s => `<td class="num">${f(D.content[s][k])}</td>`).join("")}</tr>`).join("");
const wkey = "work-order citations per 1,000";
const wmax = Math.max(...Object.values(D.trend).flatMap(o => SITES.map(s => o[wkey + "|" + s] || 0)));
Object.entries(D.trend).forEach(([y, o]) => {
  $("wotrend").insertAdjacentHTML("beforeend", `<div class="bar"><span class="l">${y}</span><span class="t" style="flex-direction:column;height:16px">${SITES.map((s, i) =>
    `<span style="height:8px;width:${100*(o[wkey+"|"+s]||0)/wmax}%;background:${SC[i]}" title="${SN(s)}: ${(o[wkey+"|"+s]||0).toFixed(0)}"></span>`).join("")}</span>
    <span class="v">${SITES.map(s => (o[wkey+"|"+s]||0).toFixed(0)).join(" / ")}</span></div>`);
});
