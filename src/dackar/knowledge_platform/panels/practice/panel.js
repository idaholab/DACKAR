// ---- 1. practice
const PR = [["log entries", "Log entries", fmt], ["distinct entries", "Distinct entries", fmt], ["% distinct", "Share distinct", pct],
  ["median entry length (chars)", "Median entry length (characters)", fmt], ["entry types used", "Entry types used", fmt],
  ["operator positions", "Operator positions", fmt], ["% rolled forward", "Rolled forward from the previous shift", pct],
  ["% standing orders", "Standing orders", pct], ["% automatic entries", "Automatic entries", pct]];
$("practice").innerHTML = `<tr><th></th>${SITES.map(s => `<th class="num">${SN(s)}</th>`).join("")}</tr>` +
  PR.map(([k, l, f]) => `<tr><td>${l}</td>${SITES.map(s => `<td class="num">${f(D.practice[s][k])}</td>`).join("")}</tr>`).join("");
SITES.forEach((s, i) => $("ylegend").insertAdjacentHTML("beforeend", `<span><i style="background:${SC[i]}"></i>${SN(s)}</span>`));
const ymax = Math.max(...Object.values(D.years).flatMap(o => Object.values(o)));
Object.entries(D.years).forEach(([y, o]) => {
  $("years").insertAdjacentHTML("beforeend", `<div class="bar"><span class="l">${y}</span><span class="t">${SITES.map((s, i) =>
    `<span style="width:${50*o[s]/ymax}%;background:${SC[i]}" title="${SN(s)}: ${fmt(o[s])}"></span>`).join("")}</span><span class="v">${fmt(SITES.reduce((a,s)=>a+o[s],0))}</span></div>`);
});
