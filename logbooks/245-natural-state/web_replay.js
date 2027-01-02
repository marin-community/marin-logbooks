// Copyright The Marin Authors
// SPDX-License-Identifier: Apache-2.0

// Only data enter this function. Recreate a single node, never the raw page.
pages => pages.map(({sheets, nodes, traces}) => {
    const properties = [
        "color", "background-color", "display", "position", "text-align", "font-weight", "font-size",
        "text-transform", "opacity", "visibility", "flex-direction", "justify-content", "align-items",
        "border-top-width", "border-top-style", "padding-left", "padding-top", "margin-left", "margin-top",
        "line-height", "font-style", "white-space", "overflow-x"
    ];
    const add = css => {
        const el = document.createElement("style");
        el.textContent = css;
        document.head.append(el);
        return el;
    };
    const full = sheets.map(add);
    const guard = add("*{animation:none!important;transition:none!important}");
    const rules = full.flatMap((el, sheet) => Array.from(el.sheet.cssRules).flatMap((rule, index) => {
        if (rule.type !== CSSRule.STYLE_RULE || rule.selectorText.length > 1500) return [];
        const selectors = rule.selectorText.split(",").map(s => s.trim())
            .filter(s => /^(?:[a-zA-Z0-9_-]+|\*)?(?:[.#][a-zA-Z_][a-zA-Z0-9_-]*)*$/.test(s) && s);
        if (!selectors.length) return [];
        const declarations = properties.flatMap(p => {
            const value = rule.style.getPropertyValue(p);
            if (!value || !/^(?:[a-z-]+|[\d.]+(?:%|px|em|rem)?|rgba?\([\d.,% ]+\))$/.test(value)) return [];
            return [[p, value, rule.style.getPropertyPriority(p)]];
        });
        return declarations.length ? [{sheet, index, selectors, declarations}] : [];
    }));
    const projected = add("");
    const results = [];
    if (traces) {
        full.forEach(el => {el.disabled = true});
        const pool = new Map();
        for (const r of rules) {
            for (const [p,v] of r.declarations) {
                if (!pool.has(p)) pool.set(p,new Set());
                pool.get(p).add(v);
            }
        }
        for (const c of traces) {
            const node = document.createElement(c.tag);
            node.className = c.classes;
            if (c.id) node.id = c.id;
            document.body.replaceChildren(node);
            const read = () => c.props.map(p => getComputedStyle(node).getPropertyValue(p));
            projected.textContent = c.css;
            const initial = read();
            const options = c.props.map((prop,i) => {
                const distinct = new Map();
                for (const value of pool.get(prop) || []) {
                    node.style.setProperty(prop,value,"important");
                    const resolved = read()[i];
                    node.style.removeProperty(prop);
                    if (resolved !== initial[i]) distinct.set(resolved,value);
                    if (distinct.size >= 2) break;
                }
                return Array.from(distinct.values());
            });
            const i = options[0].length >= 2 ? 0 : 1;
            const j = 1-i;
            if (options[i].length < 2 || !options[j].length) {results.push(null);continue;}
            const [temporary,next] = options[i];
            const other = options[j][0];
            const p = c.props[i];
            const q = c.props[j];
            const source = projected.sheet.cssRules[c.edits[i].rule];
            source.style.setProperty(p,source.style.getPropertyValue(p),"important");
            const selector = source.selectorText;
            const css = Array.from(projected.sheet.cssRules, r => r.cssText).join("\n");
            const preview = p+":"+temporary+"!important;"+q+":"+other+"!important";
            const branches = [];
            for (const priority of ["","!important"]) {
                projected.textContent = css;
                node.style.cssText = preview;
                const during = read();
                const update = selector+"{"+p+":"+next+priority+"}";
                const patch = add(update);
                const masked = read();
                node.style.removeProperty(p);
                const final = read();
                patch.remove();
                node.style.removeProperty(q);
                const restored = read();
                if (initial.some((v,k)=>v!==restored[k] || v===during[k] || during[k]!==masked[k])) continue;
                if (final[j]!==during[j] || final[i]===during[i] || (final[i]===initial[i])!==!priority) continue;
                branches.push({update,answer:final,during});
            }
            results.push(branches.length===2 ? {css,preview,p,branches} : null);
        }
        for (const el of [...full, guard, projected]) el.remove();
        document.body.replaceChildren();
        return results;
    }
    for (const [tag, classes, id] of nodes) {
        const node = document.createElement(tag);
        if (id) node.id = id;
        node.className = classes;
        document.body.replaceChildren(node);
        const matches = rules.flatMap(r => {
            const selected = r.selectors.filter(s => node.matches(s));
            return selected.length ? [{...r, selectors: selected}] : [];
        });
        if (!matches.length || matches.length > 48) continue;
        const props = [...new Set(matches.flatMap(r => r.declarations.map(d => d[0])))];
        if (props.length < 2) continue;
        const read = () => props.map(p => getComputedStyle(node).getPropertyValue(p));
        projected.textContent = "";
        full.forEach(el => {el.disabled = false});
        const reference = read();
        full.forEach(el => {el.disabled = true});
        const empty = read();
        const css = matches.map(r => r.selectors.join(",") + "{" + r.declarations.map(
            ([p,v,i]) => p+":"+v+(i?"!important":"")).join(";")+"}").join("\n");
        projected.textContent = css;
        const initial = read();
        const effects = [];
        for (const [i,r] of matches.entries()) {
            const style = projected.sheet.cssRules[i].style;
            for (const [p,v,priority] of r.declarations) {
                const j = props.indexOf(p);
                if (initial[j] !== reference[j] || initial[j] === empty[j]) continue;
                style.removeProperty(p);
                const changed = read();
                style.setProperty(p,v,priority);
                const restored = read();
                if (initial.some((x,k) => x !== restored[k])) throw Error("failed restoration");
                if (changed[j] === initial[j]) continue;
                const others = matches.flatMap((other,k) => k===i ? [] :
                    other.declarations.filter(d => d[0]===p && d[1]!==v).map(d=>[k,d[2]]));
                effects.push({i,j,changed,competes:others.length>0,
                    earlier:others.some(([k])=>k>i), important:!!priority && others.some(([,q])=>!q)});
            }
        }
        projected.textContent = "";
        full.forEach(el => {el.disabled = false});
        const verified = effects.filter(e => {
            const r = matches[e.i];
            const style = full[r.sheet].sheet.cssRules[r.index].style;
            const previous = style.cssText;
            style.removeProperty(props[e.j]);
            const observed = read();
            style.cssText = previous;
            const restored = read();
            return props.every((_,k) => reference[k] === restored[k]) &&
                observed.every((value,k) => value === e.changed[k] || initial[k] !== reference[k]);
        });
        const pairs = [];
        for (const [a,x] of verified.entries()) {
            for (const y of verified.slice(a+1)) {
                if (x.j===y.j || x.changed[y.j]!==initial[y.j] || y.changed[x.j]!==initial[x.j]) continue;
                pairs.push([x,y]);
            }
        }
        if (!pairs.length) continue;
        const rank = ([x,y]) => 16*(x.earlier+y.earlier)+8*(x.important+y.important)
            + 4*(x.competes+y.competes)+Number(x.i===y.i);
        const [x,y] = pairs.sort((a,b) => rank(b)-rank(a))[0];
        const focus = values => [values[x.j],values[y.j]];
        results.push({tag,classes,id,css,locations:matches.map(r=>[r.sheet,r.index]),
            props:focus(props),initial:focus(initial),empty:focus(empty),edits:[x,y].map(e=>({
                rule:e.i,prop:props[e.j],answer:focus(e.changed),competes:e.competes,
                earlier:e.earlier,important:e.important}))});
    }
    for (const el of [...full, guard, projected]) el.remove();
    document.body.replaceChildren();
    return results;
})
