// ---- 7. fact or guess
const N = D.ner;
const tot = k => SITES.reduce((a, s) => a + N[s][k], 0);
$("fcdesc").innerHTML = `When an operator writes down a cause ("tripped due to ...", "caused by ..."), is it stated as fact or hedged
  ("possible", "suspected", "appears to", "may be")? Of the <b>${fmt(tot("cause"))}</b> problem entries that state a cause, only
  <b>${pct(100*tot("cause_hedged")/tot("cause"))}</b> hedge it.`;
const FC = [["Problem entries that state a cause", s => N[s].cause / N[s].entries],
            ["…of those, the cause is hedged", s => N[s].cause_hedged / Math.max(1, N[s].cause)],
            ["All problem entries with hedging words", s => N[s].hedged / N[s].entries]];
$("fc").innerHTML = FC.map(([l, f]) => `<div style="margin:8px 0"><div style="font-size:12px;color:var(--muted)">${l}</div>` +
  SITES.map((s, i) => `<div class="bar"><span class="l" style="width:170px">${SN(s)}</span><span class="t"><span style="width:${100*f(s)}%;background:${SC[i]}"></span></span>
    <span class="v">${pct(100*f(s))}</span></div>`).join("") + `</div>`).join("");
$("fcnote").innerHTML = `Shift logs record the cause seen at the time, written as fact. Whether it was the real cause is settled later, in the
  condition report or work order, which is one more reason to read those records alongside the logs.
  Hedging is detected with DACKAR's conjecture keywords (${fmt(tot("hedged_dackar"))} entries) plus common shift-log hedges (suspected, appears to,
  may be, might, could be); schedule words such as "upcoming" are not counted.`;
