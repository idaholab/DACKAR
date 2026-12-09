// ---- corroboration (anomaly -> variable -> equipment -> records)
(function () {
  const C = D.corroboration; const w = C.window_days;
  $("crdesc").innerHTML = `Each sensor anomaly traced to the equipment its sensor monitors, then to the records about that equipment dated
    ${w[0]} days before to ${w[1]} days after it. <b>${C.corroborated}</b> of ${C.anomalies} anomalies have such records on the monitored equipment
    itself; ${C.neighbour_only} more only on a directly connected component.`;
  const vmax = Math.max(1, ...C.by_variable.map(v => v.anomalies));
  $("crbars").innerHTML = `<div style="font-size:12px;color:var(--muted);margin-bottom:6px">Anomalies per sensor: backed on the equipment (dark),
    only on a neighbour (light), not backed (track)</div>` + C.by_variable.map(v => `<div class="bar"><span class="l" style="width:150px;font-family:var(--mono)">${esc(v.variable)}</span>
    <span class="t"><span style="width:${100*v.corroborated/vmax}%;background:var(--accent2)"></span><span style="width:${100*v.neighbour_only/vmax}%;background:var(--accent2);opacity:.4"></span>
    <span style="width:${100*(v.anomalies-v.corroborated-v.neighbour_only)/vmax}%"></span></span><span class="v">${v.corroborated}/${v.anomalies}</span></div>`).join("");
  const ty = {operator_log: "log entries", work_order: "work orders", condition_report: "condition reports"};
  $("crchains").innerHTML = `<div style="font-size:12px;color:var(--muted);margin-bottom:6px">Examples: anomaly, sensor, equipment, and the records around it</div>` +
    C.chains.slice(0, 12).map(c => `<div class="issue"><div class="top"><span class="nm" style="font-family:var(--mono)">${c.start} · ${esc(c.variable)}</span>
      <span class="meta">${c.equipment.map(esc).join(", ")}</span></div>
      <div class="sample" style="margin-left:0">${Object.entries(c.records).map(([k, n]) => `${n} ${ty[k] || k}`).join(", ")} on the equipment${
        Object.keys(c.neighbour_records || {}).length ? `; ${Object.entries(c.neighbour_records).map(([k, n]) => `${n} ${ty[k] || k}`).join(", ")} on neighbours` : ""}${
        c.outages ? `; ${c.outages} system outage record(s) in the window` : ""}</div></div>`).join("");
  $("crnote").innerHTML = `${C.with_outage} anomalies also fall within a recorded outage of the same system. Corroboration means the records mention the
    monitored equipment around that time; it does not say the anomaly caused anything, or the reverse.`;
})();
