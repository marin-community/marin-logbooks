"""Per-rung comparison of the pilot-row draw with the earlier apportioned draw, against Snowball's measured ratios."""
import json, sys
rows = [json.loads(l[4:]) for l in open(sys.argv[1]) if l.startswith('ROW')]
base = {r['width']: r['sets'] for r in rows if r['kind'] == 'base' and r['family'] == 'snowflake'}
NON = lambda s: [k for k in s if k.startswith('sft/source/') and 'identity' not in k and '|' not in k]
macro = lambda s: sum(s[k]['loss'] for k in NON(s)) / len(NON(s))
ex = {(r['recipe'], r['width']): r['sets'] for r in rows if r['family'] == 'snowflake' and r['kind'] == 'run' and r['gen'] == 'ex'}
T = {tuple(k.split(':')): v for k, v in json.load(open('sb_targets.json')).items()}
sb = sorted((r for r in rows if r.get('gen') == 'sb'), key=lambda r: (int(r['recipe'][1:]), r['seed'], r['width']))
print('pilot-row scores:', len(sb), 'of 69')
print('recipe seed width | pilot rows: all sets, 9-source, identity | apportioned rows (seed 0) | Snowball measured')
for r in sb:
    w = r['width']; s = r['sets']; b = base[w]; e = ex.get((r['recipe'], w))
    f = lambda x: (x['sft']['loss'] / b['sft']['loss'], macro(x) / macro(b), x['sft/source/identity-data']['loss'] / b['sft/source/identity-data']['loss'])
    t = T[(r['recipe'].upper(), str(r['seed']))]
    a = f(s); line = f"{r['recipe']:4s} s{r['seed']} d{w:<4d} | {a[0]:.3f} {a[1]:.3f} {a[2]:.3f}"
    if e: c = f(e); line += f" | {c[0]:.3f} {c[1]:.3f} {c[2]:.3f} (identity {a[2] - c[2]:+.3f})"
    line += f" | {t['sft'] / 0.9248:.3f} {t['macro9'] / 0.6231:.3f} {t['ident'] / 3.8906:.3f}"
    print(line)
