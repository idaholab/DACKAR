// ---- network (topology hubs)
(function () {
  const N = D.network;
  $("nwdesc").innerHTML = `The system model has ${fmt(N.nodes)} components and ${fmt(N.edges)} connections; ${fmt(N.equipment_with_records)} components are named
    in the records. Ranked by the records about each component itself, then by its connections.`;
  $("nwtab").innerHTML = `<tr><th>Component</th><th>Name</th><th class="num">Connections</th><th class="num">Log entries</th><th class="num">Work orders</th>
    <th class="num">Condition reports</th><th class="num">Records incl. neighbours</th></tr>` + N.hubs.slice(0, 15).map(h => {
      const o = h.records_own, n = h.records_with_neighbours;
      return `<tr><td style="font-family:var(--mono)">${esc(h.tag)}</td><td>${esc(h.name)}</td><td class="num">${h.degree}</td>
        <td class="num">${fmt(o.operator_log)}</td><td class="num">${fmt(o.work_order)}</td><td class="num">${fmt(o.condition_report)}</td>
        <td class="num">${fmt(n.operator_log + n.work_order + n.condition_report)}</td></tr>`; }).join("");
  $("nwnote").innerHTML = `A component with many connections but few records of its own is still named through its neighbours (last column).`;
})();
