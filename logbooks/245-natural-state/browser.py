# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Run our own harness in a networkless container with projected data on stdin."""

import json
import sys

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

with sync_playwright() as engine:
    cases = [json.loads(line) for line in sys.stdin]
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
            results = []
            for start in range(0, len(cases), 100):
                chunk = cases[start : start + 100]
                rows = page.evaluate(RUN, chunk)
                assert rows == page.evaluate(RUN, chunk)
                results.extend(rows)
            print(json.dumps([family.name, browser.version, results]))
        browser.close()
