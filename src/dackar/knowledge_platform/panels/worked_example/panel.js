// ---- 3. hook A
const A = D.hookA;
$("hadesc").innerHTML = `${SN(A.site)}, work order ${esc(A.wo)}: ${esc(A.title || "one piece of equipment")}. <b>${fmt(A.n_entries)}</b> distinct
  log entries cite this one work order from ${A.first} to ${A.last} (${fmt(A.days)} days), including <b>${fmt(A.n_alert)}</b> alert or failure
  entries and <b>${fmt(A.n_lco)}</b> unplanned limiting conditions.`;
(function () {
  const svg = $("hachart"), W = svg.clientWidth || 1000, Hh = 190, pad = 28, qs = A.quarters;
  const m = Math.max(1, ...qs.map(q => q.alert + q.lco + q.repair)), bw = (W - 2 * pad) / qs.length;
  let s = "";
  qs.forEach((q, i) => {
    let y = Hh - pad; const x = pad + i * bw + 2, w = Math.max(2, bw - 4);
    [["alert", "var(--alert)"], ["lco", "var(--warn)"], ["repair", "var(--good)"]].forEach(([k, c]) => {
      const h = (Hh - 2 * pad) * q[k] / m; if (h > 0) { y -= h; s += `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${c}"><title>${q.q}: ${q[k]} ${k}</title></rect>`; }
    });
    if (i % 2 === 0) s += `<text x="${x + w / 2}" y="${Hh - 8}" font-size="10" text-anchor="middle" fill="currentColor" opacity=".6">${q.q.replace("Q", " Q")}</text>`;
  });
  svg.innerHTML = s;
})();
$("hasamples").innerHTML = `<details><summary>Sample entries (${A.samples.length})</summary>${A.samples.map(x =>
  `<div class="sample"><b>${x.date}</b> ${esc(x.text)}</div>`).join("")}</details>`;
$("hanote").innerHTML = `Found by grouping entries that cite the same work order (${fmt(A.n_threads_event)} work-order threads contain a trip
  or failure entry; ${fmt(A.n_event_first)} of them start with the event, and ${fmt(A.n_precursor)} have earlier, non-routine entries).
  The logs show <i>that</i> the meter kept alerting; the work-order record would show <i>what</i> was found and whether the repair held.`;
