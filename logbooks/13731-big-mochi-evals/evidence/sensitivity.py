"""Sensitivity checks of gains using the frozen issue package."""
from collections import Counter
from pathlib import Path
import csv
from statistics import mean
import json
import sys
p=Path(__file__).resolve().parent
def get(n):
    with (p/(n+'.csv')).open() as f:
        return list(csv.DictReader(f))
def table(n):
    return {(r['model'],r['evaluation']):r for r in get(n)}
sft='mochi-sft-step400407'
rl=sft+'-big-mochi-rl-step200'
base=table("reference")
selected=table("provenance")
tasks=sorted(b for m,b in selected if m==sft)
risk=set(json.loads((p/'context.json').read_text())['notes'])
mapped={r['benchmark'] for r in get('coverage') if int(r['pt_mapped'])}
agents={k for k in tasks if k in ('tb2','ot-tblite','ds-1000') or k.startswith('swebench-')}
both={b for b in tasks if selected[sft,b]['git_sha']==selected[rl,b]['git_sha']}
print('Mismatched serving revisions:',sorted(set(tasks)-both))
for label,subset in [('Full',tasks),('Same serving revision',both),('14 remaining',set(tasks)-risk),('Remaining with some PT mapping',mapped-risk),('Agents',agents),('Agents excluding both SWE Multilingual and Pro Hard',agents-{'swebench-multilingual','swebench-pro-hard'}),('Chat',set(tasks)-agents)]:
    print(label,len(subset))
    for name,data in [('selected',selected),('original',base)]:
        a,b=[100*mean(float(data[m,t]['score']) for t in sorted(subset)) for m in (sft,rl)]
        print(f'{name}: {a:.3f} to {b:.3f}, {b-a:+.3f}')
print('GLM impact on sensitivity')
for m in ['glm-5.3-flash']:
    for a in (base,selected):
        print(100*mean(float(a[m,t]['score']) for t in tasks))
print('Historical audit coverage')
for key in ['run-coverage','judge-coverage','chat-runs']:
    runs={r['run_label'] for r in get(key)}
    panel=[r for (m,t),r in selected.items() if t in (agents if key=='run-coverage' else {r['benchmark'] for r in get(key)})]
    matched=[r for r in panel if r['run_label'] in runs]
    print(key,len(matched),len(panel),sum(r['model']==rl for r in matched),sum(r['model']==rl for r in panel))
matched=dict(selected)
for t in set(tasks)-both:
    for m in (sft,rl):
        matched[m,t]=base[m,t]
for label,subset in [('All 23 with paired fallback',tasks), ('Chat with paired fallback',set(tasks)-agents)]:
    a,b=[100*mean(float(matched[m,t]['score']) for t in sorted(subset)) for m in (sft,rl)]
    print(f'{label}: {a:.4f} to {b:.4f}, {b-a:+.4f}')
for k in ['judge-coverage','run-coverage']:
    print(k,Counter(r['benchmark'] for r in get(k)))
imported = {}
for label in ['judge-coverage','run-coverage','chat-runs']:
    runs=get(label)
    ids={r['run_label'] for r in runs}
    for (m,t),r in selected.items():
        if t in {z['benchmark'] for z in runs}:
            imported.setdefault((m,t),{})[label]=int(r['run_label'] in ids)
with open(p/'coverage-joins.csv','w') as f:
    out=csv.DictWriter(f,fieldnames=['model','evaluation','run_label','judge-coverage','run-coverage','chat-runs'])
    out.writeheader()
    for (m,t),row in imported.items():
        out.writerow(dict(model=m,evaluation=t,run_label=selected[m,t]['run_label'],**row))
assert len(imported)==414
print('Unmapped gain',100*mean(float(selected[rl,b]['score'])-float(selected[sft,b]['score']) for b in set(tasks)-mapped-risk))
print('Matched rerun changes')
for m in (sft,rl):
    diffs={b:round(100*(float(selected[m,b]['score'])-float(base[m,b]['score'])),4) for b in tasks if b not in agents and selected[m,b]['git_sha']!=base[m,b]['git_sha']}
    print(m,sorted(diffs.items(),key=lambda i:i[1]))
    for a in [base,selected]:print('FACTS passes',round(856*float(a[m,'facts-grounding-v2']['score'])))
print('Gaps by model',Counter(m for (m,t),j in imported.items() if j.get('run-coverage')==0))
print('Positive empty trials',[(r['model'],r['empty_credit']) for r in get('judge-coverage') if r['benchmark']=='multichallenge' and r['run_label'] in {s['run_label'] for s in selected.values()}])
print("Mini step 30 dates",sorted({r['date_utc'] for r in get('mini_times') if r['step']=='30'}))
print('Original blank starts',[(r['model'],r['no_steps']) for r in get('run-coverage') if r['benchmark']=='tb2'])
print('GLM',[(t,selected['glm-5.3-flash',t]['date_utc'][:10],selected['glm-5.3-flash',t]['run_label']==base['glm-5.3-flash',t]['run_label']) for t in tasks])
print('MultiChallenge default runs also covered by the thinking study')
ids={r['run_label'] for r in selected.values() if r['evaluation']=='multichallenge'}
print([(r['model'],r['on_empty_final_yes']) for r in get('thinking') if r['on_label'] in ids])
