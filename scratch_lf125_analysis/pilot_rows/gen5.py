"""Chart sources for the pilot-row results: forecast against Snowball (two panels) and the change per recipe."""
import json, sys
d = json.load(open("../debug_%s.json" % (sys.argv[3] if len(sys.argv) > 3 else "sb"))); R = d["R"]
def grp(i): return "muonh" if (i <= 8 or i == 27) else "adam" if i <= 13 else "adamlr" if i <= 16 else "muonhlr" if i <= 19 else "muonhall" if i <= 23 else "other"
GROUPS = "[{key:'muonh', name:'Muon-H banks, 1x'},{key:'adam', name:'Adam banks'},{key:'muonhlr', name:'Muon-H banks at 10x-300x'},{key:'adamlr', name:'Adam banks at 0.3x-10x'},{key:'muonhall', name:'Muon-H on all weights, 3x-100x'},{key:'other', name:'Adam on all weights / RMSProp banks'}]"
COL = ("const col = g => g === 'muonh' ? 'var(--cds-chart-categorical-1)' : g === 'adam' ? 'var(--cds-chart-categorical-2)' : g === 'muonhlr' ? 'var(--cds-chart-categorical-3)' : g === 'adamlr' ? 'var(--cds-chart-categorical-4)' "
       ": g === 'muonhall' ? 'var(--cds-chart-categorical-7)' : 'var(--cds-chart-categorical-5)'; ")
TITLE = sys.argv[1] if len(sys.argv) > 1 else "TITLE_PLACEHOLDER"
SUB = sys.argv[2] if len(sys.argv) > 2 else "SUB_PLACEHOLDER"

# W9: forecast against measured, all SFT sets and without identity-data
rows = []
for r, v in R.items():
    rows.append("{id:'%s', recipe:'%s', group:'%s', seeds:%d, f0:%.3f, m0:%.3f, f1:%.3f, m1:%.3f, off:%s}" % (
        r.lower(), r, grp(int(r[1:])), len(v["seeds"]), min(v["fc_sft"], 1.19), v["meas_sft"], min(v["fc_macro"], 1.19), v["meas_macro"], "true" if v["flag"] else "false"))
w9 = ("export default () => <claude.Visualize data-claude-component='snowball-pilot-rows-forecast' sources={{rows:{kind:'data', data:[" + ",".join(rows) + "]}, groups:{kind:'data', data:" + GROUPS + "}, "
"panels:{kind:'data', data:[{i:0, title:'All SFT sets', xl:'Snowball measured'},{i:1, title:'Without identity-data (9 sources)', xl:'Snowball measured'}]}}}>"
"{({rows, groups, panels, datum}) => { const left0 = 56, gap = 40, pw = 318, ph = 318, y0 = 126, lo = 0.45, hi = 1.1; const ticks = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1]; "
+ COL +
"const fo = (r, p) => p === 0 ? r.f0 : r.f1; const me = (r, p) => p === 0 ? r.m0 : r.m1; "
"const ox = p => left0 + p * (pw + gap); const x = (p, v) => ox(p) + (v - lo) / (hi - lo) * pw; const y = v => y0 + ph - (v - lo) / (hi - lo) * ph; "
"const stat = p => { const rs = rows.filter(r => !r.off); const k = rs.length; const mf = rs.reduce((t, r) => t + fo(r, p), 0) / k, mm = rs.reduce((t, r) => t + me(r, p), 0) / k; "
"const sxy = rs.reduce((t, r) => t + (fo(r, p) - mf) * (me(r, p) - mm), 0), sxx = rs.reduce((t, r) => t + (fo(r, p) - mf) * (fo(r, p) - mf), 0); "
"return {k: k, bias: mf - mm, mae: rs.reduce((t, r) => t + Math.abs(fo(r, p) - me(r, p)), 0) / k, slope: sxy / sxx}; }; "
"return <svg viewBox='0 0 760 528' role='img' aria-label='Ladder forecast from the pilots own rows against Snowball measured, all SFT sets and without the identity-data set' fontSize='11'>"
"<text data-claude-text-id='title' x='20' y='26' fontSize='16' fill='var(--cds-text-primary)'>" + TITLE + "</text>"
"<text data-claude-text-id='subtitle' x='20' y='47' fontSize='12' fill='var(--cds-text-secondary)'>" + SUB + "</text>"
"<g data-claude-anchor='legend'>{groups.map((g, i) => <g key={g.key}><circle cx={24 + (i % 3) * 245} cy={68 + Math.floor(i / 3) * 18} r='5' fill={col(g.key)}/><text x={34 + (i % 3) * 245} y={72 + Math.floor(i / 3) * 18} fill='var(--cds-text-secondary)'>{g.name}</text></g>)}</g>"
"{panels.map(pn => { const p = pn.i; const s = stat(p); return <g key={p} data-claude-anchor={`panel-${p}`}><text x={ox(p)} y={y0 - 10} fontSize='12' fill='var(--cds-text-primary)'>{pn.title}</text>"
"{ticks.map(t => <g key={t}><line x1={x(p, t)} x2={x(p, t)} y1={y0} y2={y0 + ph} stroke='var(--cds-chart-grid)'/><line x1={ox(p)} x2={ox(p) + pw} y1={y(t)} y2={y(t)} stroke='var(--cds-chart-grid)'/>"
"<text x={x(p, t)} y={y0 + ph + 15} textAnchor='middle' fill='var(--cds-text-secondary)'>{t.toFixed(1)}</text><text x={ox(p) - 6} y={y(t) + 4} textAnchor='end' fill='var(--cds-text-secondary)'>{t.toFixed(1)}</text></g>)}"
"<line x1={x(p, lo)} y1={y(lo)} x2={x(p, hi)} y2={y(hi)} stroke='var(--cds-chart-reference)' strokeDasharray='5 4' strokeWidth='1.3'/>"
"{rows.map(r => <g key={r.id}><circle cx={x(p, me(r, p))} cy={y(fo(r, p))} r='5' fill={r.off ? 'none' : col(r.group)} stroke={r.off ? col(r.group) : 'var(--cds-chart-grid)'} strokeWidth={r.off ? 2 : 0.8} {...datum(r, p === 0 ? 'f0' : 'f1')}>"
"<title>{`${r.recipe}${r.off ? ' (flagged on the ladder)' : ''}: forecast ${fo(r, p).toFixed(3)}, measured ${me(r, p).toFixed(3)}`}</title></circle>"
"<text x={x(p, me(r, p)) + 7} y={y(fo(r, p)) + 3} fontSize='9' fill='var(--cds-text-secondary)'>{r.recipe}</text></g>)}"
"<text x={ox(p) + 6} y={y0 + 14} fill='var(--cds-text-primary)'>{`${s.k} recipes, mean error ${s.bias >= 0 ? '+' : ''}${s.bias.toFixed(3)}`}</text>"
"<text x={ox(p) + 6} y={y0 + 28} fill='var(--cds-text-primary)'>{`mean abs. error ${s.mae.toFixed(3)}, slope ${s.slope.toFixed(2)}`}</text>"
"<text x={ox(p) + pw / 2} y={y0 + ph + 34} textAnchor='middle' fill='var(--cds-text-secondary)'>{pn.xl}</text></g>; })}"
"<text data-claude-text-id='y-label' x='14' y={y0 + ph / 2} textAnchor='middle' transform={`rotate(-90 14 ${y0 + ph / 2})`} fill='var(--cds-text-secondary)'>Ladder forecast at width 2560, no calibration</text>"
"<text data-claude-text-id='footnote' x='20' y={y0 + ph + 58} fill='var(--cds-text-secondary)'>Above the line = forecast too high. Rings: recipes the ladder flags (a rung ends above its starting loss); not in the statistics.</text>"
"<text data-claude-text-id='footnote2' x='20' y={y0 + ph + 74} fill='var(--cds-text-secondary)'>S1 and S9 are the mean of two seeds, each compared with the Snowball pilot of the same seed.</text></svg>; }}</claude.Visualize>;")
open("W9.txt", "w").write(w9)

# W10: error per recipe, apportioned rows -> pilot rows (all SFT sets | identity-data alone)
rows = []
order = sorted(R, key=lambda r: int(r[1:]))
for k, r in enumerate(order):
    v = R[r]
    if v["ex_sft"] is None:
        continue
    cl = lambda e: max(-0.3, min(0.3, e))
    rows.append("{id:'%s', recipe:'%s', group:'%s', k:%d, a0:%.3f, b0:%.3f, a1:%.3f, b1:%.3f, off:%s}" % (
        r.lower(), r, grp(int(r[1:])), k, cl(v["ex_sft"] - v["meas_all_sft"]), cl(v["fc_sft"] - v["meas_sft"]), cl(v["ex_ident"] - v["meas_all_ident"]), cl(v["fc_ident"] - v["meas_ident"]), "true" if v["flag"] else "false"))
n = len(rows)
w10 = ("export default () => <claude.Visualize data-claude-component='snowball-pilot-rows-change' sources={{rows:{kind:'data', data:[" + ",".join(rows) + "]}, groups:{kind:'data', data:" + GROUPS + "}, "
"panels:{kind:'data', data:[{i:0, title:'All SFT sets'},{i:1, title:'identity-data alone'}]}}}>"
"{({rows, groups, panels, datum}) => { const left0 = 70, gap = 46, pw = 300, y0 = 130, rh = 19, lo = -0.3, hi = 0.3; const n = rows.length; const ph = n * rh; const ticks = [-0.2, -0.1, 0, 0.1, 0.2]; "
+ COL +
"const av = (r, p) => p === 0 ? r.a0 : r.a1; const bv = (r, p) => p === 0 ? r.b0 : r.b1; const ox = p => left0 + p * (pw + gap); const x = (p, v) => ox(p) + (v - lo) / (hi - lo) * pw; const yr = i => y0 + i * rh + rh / 2; "
"const mae = (p, which) => { const rs = rows.filter(r => !r.off); return rs.reduce((t, r) => t + Math.abs(which === 0 ? av(r, p) : bv(r, p)), 0) / rs.length; }; "
"return <svg viewBox={`0 0 760 ${y0 + ph + 64}`} role='img' aria-label='Forecast error per recipe with apportioned rows and with the pilots own rows' fontSize='11'>"
"<text data-claude-text-id='title' x='20' y='26' fontSize='16' fill='var(--cds-text-primary)'>" + TITLE + "</text>"
"<text data-claude-text-id='subtitle' x='20' y='47' fontSize='12' fill='var(--cds-text-secondary)'>" + SUB + "</text>"
"<g data-claude-anchor='legend'><circle cx='26' cy='70' r='4.5' fill='none' stroke='var(--cds-chart-reference)' strokeWidth='1.6'/><text data-claude-text-id='legend-before' x='36' y='74' fill='var(--cds-text-secondary)'>rows apportioned by source share</text>"
"<circle cx='246' cy='70' r='5' fill='var(--cds-chart-categorical-1)'/><text data-claude-text-id='legend-after' x='256' y='74' fill='var(--cds-text-secondary)'>the pilot's own rows (dot colour: recipe family)</text></g>"
"{panels.map(pn => { const p = pn.i; return <g key={p} data-claude-anchor={`panel-${p}`}><text x={ox(p)} y={y0 - 24} fontSize='12' fill='var(--cds-text-primary)'>{pn.title}</text>"
"<text x={ox(p)} y={y0 - 9} fill='var(--cds-text-secondary)'>{`mean abs. error ${mae(p, 0).toFixed(3)} -> ${mae(p, 1).toFixed(3)}`}</text>"
"{ticks.map(t => <g key={t}><line x1={x(p, t)} x2={x(p, t)} y1={y0} y2={y0 + ph} stroke={t === 0 ? 'var(--cds-chart-axis)' : 'var(--cds-chart-grid)'}/>"
"<text x={x(p, t)} y={y0 + ph + 15} textAnchor='middle' fill='var(--cds-text-secondary)'>{t === 0 ? '0' : (t > 0 ? '+' : '') + t.toFixed(1)}</text></g>)}"
"{rows.map((r, i) => <g key={r.id} opacity={r.off ? 0.45 : 1}><line x1={x(p, av(r, p))} x2={x(p, bv(r, p))} y1={yr(i)} y2={yr(i)} stroke='var(--cds-chart-reference)' strokeWidth='1.5'/>"
"<circle cx={x(p, av(r, p))} cy={yr(i)} r='4.5' fill='var(--cds-surface-primary)' stroke='var(--cds-chart-reference)' strokeWidth='1.6'><title>{`${r.recipe}: apportioned rows, error ${av(r, p) >= 0 ? '+' : ''}${av(r, p).toFixed(3)}`}</title></circle>"
"<circle cx={x(p, bv(r, p))} cy={yr(i)} r='5' fill={col(r.group)} {...datum(r, p === 0 ? 'b0' : 'b1')}><title>{`${r.recipe}: pilot rows, error ${bv(r, p) >= 0 ? '+' : ''}${bv(r, p).toFixed(3)}`}</title></circle>"
"{p === 0 ? <text x={ox(0) - 10} y={yr(i) + 4} textAnchor='end' fill='var(--cds-text-secondary)'>{r.recipe}</text> : null}</g>)}"
"<text x={ox(p) + pw / 2} y={y0 + ph + 34} textAnchor='middle' fill='var(--cds-text-secondary)'>forecast - measured</text></g>; })}"
"<text data-claude-text-id='footnote' x='20' y={y0 + ph + 54} fill='var(--cds-text-secondary)'>Right of zero = forecast too high. Faded rows: recipes the ladder flags. Errors beyond 0.3 are drawn at 0.3.</text></svg>; }}</claude.Visualize>;")
open("W10.txt", "w").write(w10)
print(len(w9), len(w10), n)
