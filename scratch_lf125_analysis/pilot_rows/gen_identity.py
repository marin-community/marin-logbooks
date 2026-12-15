"""Chart source: Snowball's identity-data loss after a pilot against the identity rows that pilot drew."""
import json
rows_in = json.load(open("../identity_draws.json"))
def key(g): return "muonh" if g == "Muon-H banks, 1x" else "adam" if g == "Adam banks" else "other"
rows = []
jit = {}
PLACE = {("S3", 0): (-7, -9, "end"), ("S4", 0): (8, 15, "start"), ("S1", 0): (-7, -9, "end"), ("S2", 0): (8, 15, "start"), ("S11", 0): (10, -5, "start"),
         ("S10", 0): (-9, 15, "end"), ("S9", 2): (0, 19, "middle"), ("S9", 0): (0, -11, "middle")}
for r in rows_in:
    if r["rid"] == "S27":
        continue  # BF16-stored weights learn little on every set; shown in the results chart instead
    g = key(r["group"])
    k = (g, r["n"]); jit[k] = jit.get(k, 0) + 1
    upd = ", ".join(str(u) for u in r["updates"]) if r["updates"] else "none"
    two = r["rid"] in ("S1", "S9")
    label = f"{r['rid']} seed {r['seed']}" if two else r["rid"]
    lx, ly, anchor = PLACE.get((r["rid"], r["seed"]), (0, -11, "middle"))
    rows.append("{id:'%s-%d', recipe:'%s', label:'%s', seed:%d, group:'%s', n:%d, j:%d, ratio:%.3f, upd:'%s', lx:%d, ly:%d, anchor:'%s'}" % (r["rid"].lower(), r["seed"], r["rid"], label, r["seed"], g, r["n"], jit[k] - 1, r["ident"], upd, lx, ly, anchor))
code = ("export default () => <claude.Visualize data-claude-component='snowball-identity-rows-drawn' sources={{rows:{kind:'data', data:[" + ",".join(rows) + "]}, "
"groups:{kind:'data', data:[{key:'muonh', name:'Muon-H banks, 1x (S1-S5)', dx:-0.16},{key:'adam', name:'Adam banks (S9-S11)', dx:0.16},{key:'other', name:'Other recipes (hover for names)', dx:0}]}}}>"
"{({rows, groups, datum}) => { const left = 70, right = 730, y0 = 96, bottom = 400, ylo = 0.2, yhi = 0.65; "
"const x = v => left + (v + 0.5) / 4 * (right - left); const y = v => bottom - (v - ylo) / (yhi - ylo) * (bottom - y0); const yt = [0.2, 0.3, 0.4, 0.5, 0.6]; const xt = [0, 1, 2, 3]; "
"const col = g => g === 'muonh' ? 'var(--cds-chart-categorical-1)' : g === 'adam' ? 'var(--cds-chart-categorical-2)' : 'var(--cds-chart-reference)'; "
"const dx = g => g === 'muonh' ? -0.16 : g === 'adam' ? 0.16 : 0; const px = r => x(r.n + dx(r.group) + (r.group === 'other' ? (r.j % 5 - 2) * 0.035 : r.j * 0.05)); "
"const mean = (g, n) => { const rs = rows.filter(r => r.group === g && r.n === n); return rs.length ? rs.reduce((t, r) => t + r.ratio, 0) / rs.length : null; }; "
"const path = g => xt.filter(n => mean(g, n) !== null).map((n, i) => `${i === 0 ? 'M' : 'L'}${x(n + dx(g))},${y(mean(g, n))}`).join(' '); "
"return <svg viewBox='0 0 760 470' role='img' aria-label='Snowball identity-data loss ratio after a 150-update pilot against the number of identity-data rows the pilot drew' fontSize='12'>"
"<text data-claude-text-id='title' x='20' y='26' fontSize='16' fill='var(--cds-text-primary)'>At Snowball, identity-data loss follows the rows a pilot happened to draw</text>"
"<text data-claude-text-id='subtitle' x='20' y='47' fill='var(--cds-text-secondary)'>identity-data loss after a 150-update pilot / before. Lower is better. One dot per Snowball pilot.</text>"
"<g data-claude-anchor='legend'>{groups.map((g, i) => <g key={g.key}><circle cx={24 + i * 245} cy='68' r='5' fill={col(g.key)}/><text x={34 + i * 245} y='72' fill='var(--cds-text-secondary)'>{g.name}</text></g>)}</g>"
"<g data-claude-anchor='axes'>{yt.map(t => <g key={t}><line x1={left} x2={right} y1={y(t)} y2={y(t)} stroke='var(--cds-chart-grid)'/><text x={left - 8} y={y(t) + 4} textAnchor='end' fill='var(--cds-text-secondary)'>{t.toFixed(1)}</text></g>)}"
"{xt.map(t => <text key={t} x={x(t)} y={bottom + 20} textAnchor='middle' fill='var(--cds-text-secondary)'>{t === 0 ? 'none' : t === 1 ? '1 row' : `${t} rows`}</text>)}"
"<text data-claude-text-id='x-label' x={(left + right) / 2} y={bottom + 42} textAnchor='middle' fill='var(--cds-text-secondary)'>identity-data rows among the pilot's 4,800 training rows</text>"
"<text data-claude-text-id='y-label' x='18' y={(y0 + bottom) / 2} textAnchor='middle' transform={`rotate(-90 18 ${(y0 + bottom) / 2})`} fill='var(--cds-text-secondary)'>identity-data loss, after / before</text></g>"
"{groups.filter(g => g.key !== 'other').map(g => <path key={g.key} d={path(g.key)} fill='none' stroke={col(g.key)} strokeWidth='2' strokeOpacity='0.55'/>)}"
"{rows.map(r => <g key={r.id}><circle cx={px(r)} cy={y(r.ratio)} r={r.group === 'other' ? 4.5 : 6} fill={col(r.group)} stroke='var(--cds-chart-grid)' strokeWidth='1' {...datum(r, 'ratio')}><title>{`${r.recipe} seed ${r.seed}: ratio ${r.ratio.toFixed(3)}; identity rows at updates ${r.upd} of 150`}</title></circle>"
"{r.group !== 'other' ? <text x={px(r) + r.lx} y={y(r.ratio) + r.ly} textAnchor={r.anchor} fontSize='10' fill='var(--cds-text-secondary)'>{r.label}</text> : null}</g>)}"
"<text data-claude-text-id='footnote' x='20' y={bottom + 64} fill='var(--cds-text-secondary)'>A pilot reads the first 4,800 slots of a 64,000-slot shuffled block; identity-data holds 8 to 19 of those 64,000 slots.</text>"
"</svg>; }}</claude.Visualize>;")
open("W11.txt", "w").write(code); print(len(code)); print(len(rows))
