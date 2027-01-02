# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Run our own harness in a networkless container with projected data on stdin."""

import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

RUN = """cases => cases.map(c => {
 const doc = document;
 const panel = doc.createElement(c.tag);
 panel.className = c.classes;
 panel.id = 'probe';
 const child = panel.appendChild(doc.createElement('span'));
 const sheet = text => {
    let style = doc.createElement('style');
    style.textContent = text;
    doc.head.append(style);
    return style;
 };
 doc.body.replaceChildren(panel);
 const base = sheet(c.css);
 const temp = sheet(c.temp);
 const read = () => [getComputedStyle(panel).getPropertyValue(c.prop),
                     getComputedStyle(child).paddingLeft];
 const initial = read();
 const empty = (() => {base.disabled=true; const x=read(); base.disabled=false; return x[0]})();
 const branches = c.edits.map(edit => {
   panel.classList.add('preview');
   temp.disabled=false;
   const during = read();
   const update=sheet(edit);
   const changed=read();
   if(c.disable) temp.disabled=true;
   else panel.classList.remove('preview');
   const final=read();
   update.remove();
   panel.classList.remove('preview');
   temp.disabled=false;
   const restored=read();
   return [during,changed,final,restored];
 });
 temp.remove();
 base.remove();
 return {initial,empty,branches};
})"""

FULL = """cases => cases.map(c=>{
 const node=document.createElement(c.tag);
 node.className=c.classes;
 document.body.replaceChildren(node);
 const read=()=>Object.fromEntries(['display','position','text-align','font-weight','font-size','color',
 'background-color','padding-left','padding-top','margin-bottom','text-transform','opacity','flex-direction',
 'justify-content','align-items','visibility'].map(k=>[k,getComputedStyle(node).getPropertyValue(k)]));
 const initial=read();
 const removals={};
 for(const name of c.classes.split(' ').filter(Boolean)){
   node.classList.remove(name);
   removals[name]=read();
   node.className=c.classes;
 }
 return {initial,removals,restored:read()};
})"""

with sync_playwright() as engine:
    cases = [json.loads(line) for line in sys.stdin]
    sheet = cases.pop(0)["sheet"] if "sheet" in cases[0] else None
    script = FULL if sheet else RUN
    if cases[0].get("mode") == "joined":
        script = Path("/web_replay.js").read_text()
        cases.pop(0)
    for family in (engine.chromium, engine.firefox):
        browser = family.launch()
        with browser.new_context(
            offline=True,
            service_workers="block",
            viewport={"width": 1024, "height": 768},
            locale="en-US",
            timezone_id="UTC",
        ) as context:
            context.route("**/*", lambda route: route.abort())
            page = context.new_page()
            page.set_content(
                """<!doctype html><meta http-equiv="Content-Security-Policy"
 content="default-src 'none';style-src 'unsafe-inline'"><body></body>"""
            )
            if sheet:
                page.add_style_tag(content=sheet + "\n*{transition:none!important;animation:none!important}")
            results = []
            for start in range(0, len(cases), 100):
                chunk = cases[start : start + 100]
                rows = []
                for width in ([1024, 375] if sheet else [1024]):
                    page.set_viewport_size({"width": width, "height": 768})
                    values = page.evaluate(script, chunk)
                    assert values == page.evaluate(script, chunk)
                    rows.append(values)
                rows = list(zip(*rows, strict=True)) if sheet else rows[0]
                results.extend(rows)
            print(json.dumps([family.name, browser.version, results]))
        browser.close()
