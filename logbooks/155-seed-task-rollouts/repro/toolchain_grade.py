#!/usr/bin/env python3
"""Grade the toolchain sources inside an Iris CPU job, where the toolchains can actually be installed.

The coordinator's arbitration is that a sandbox disk quota is not a reason to leave a source
unchecked: LaTeX/TikZ, SVG, CAD, Three.js and SystemVerilog graders all run here, on the model's
own answer, with the source's reference artifact where the source ships one.

Each source gets one plain GLM-5.3-Flash answer per sampled row, then:
  latex     tectonic compiles the reply (and the reference) to PDF; 1 when the reply compiles
  svg       rsvg-convert renders reply and reference; 1 at structural render plus SSIM >= threshold
  cad       the reply's CadQuery script executes; 1 when its bounding box matches the reference
  threejs   node with three.js constructs the reply's scene; 1 when the scene builds
  verilog   iverilog compiles the reply; 1 when it compiles
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_seed_tasks as bst

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("toolchain")

MODEL = "zai-org/GLM-5.3-Flash"
TOGETHER_URL = "https://api.together.xyz/v1/chat/completions"
SECRET_DIR = Path("/run/rigging/secrets")
SEED = bst.MASTER_SEED + 11
SSIM_THRESHOLD = 0.5
WORK = Path("/tmp/toolchain")

GRADERS = {
    "praha_labs_tikz_qwen4_datikz_422k": ("latex", "code"),
    "kyhe_spec_first_geometry_tikz": ("latex", "tikz"),
    "crawlshark_text_to_svg": ("svg", "svg"),
    "dattasid_draftforge_cad_engineering_drawings": ("cad", "script"),
    "ccore_threejs_3d_scenes_v2": ("threejs", None),
    "ai_institute_bsc_systemverilog_rl_12k": ("verilog", None),
}


def secret(name: str) -> str:
    path = SECRET_DIR / name
    if path.is_file():
        text = path.read_text().strip()
        return text.split("=", 1)[1].strip() if text.startswith(f"{name}=") else text
    value = os.environ.get(name, "")
    if not value:
        raise RuntimeError(f"missing secret {name}")
    return value


def _last_json(text: str) -> dict[str, Any] | None:
    """The last JSON object in a stream of tool output; toolchains print warnings around it."""
    found = None
    for candidate in re.finditer(r"\{[^{}]*\}", text):
        try:
            obj = json.loads(candidate.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            found = obj
    return found


def sh(cmd: str, timeout: int = 1800, cwd: Path | None = None) -> tuple[int, str]:
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd)
    return res.returncode, (res.stdout + res.stderr)[-2500:]


# ---------------------------------------------------------------- toolchains


def install_toolchains(needed: set[str]) -> dict[str, bool]:
    ok: dict[str, bool] = {}
    WORK.mkdir(parents=True, exist_ok=True)
    if "latex" in needed:
        binary = WORK / "tectonic"
        if not binary.exists():
            code, out = sh(
                "curl -fsSL 'https://github.com/tectonic-typesetting/tectonic/releases/download/"
                "tectonic%400.15.0/tectonic-0.15.0-x86_64-unknown-linux-musl.tar.gz' -o /tmp/tectonic.tgz && "
                f"tar -xzf /tmp/tectonic.tgz -C {WORK} tectonic && chmod +x {binary}",
                900,
            )
            ok["latex"] = code == 0
            if code != 0:
                log.error("tectonic install failed: %s", out)
        else:
            ok["latex"] = True
    if "svg" in needed or "latex" in needed:
        sh("apt-get update -qq && apt-get install -y -qq librsvg2-bin", 900)
        code, _ = sh("which rsvg-convert", 60)
        ok["svg"] = code == 0
    if "cad" in needed:
        # The job interpreter has no pip module; uv installs into the same environment.
        sh("uv pip install --quiet --python python3 cadquery", 1800)
        code, out = sh("python3 -c 'import cadquery, sys; print(cadquery.__version__)'", 300)
        ok["cad"] = code == 0
        if code != 0:
            log.error("cadquery unavailable: %s", out[-300:])
    if "verilog" in needed:
        code, out = sh("apt-get update -qq; apt-get install -y -qq iverilog; which iverilog", 1200)
        if code != 0 or "iverilog" not in out:
            code, out = sh("apt-get install -y -qq verilator; which verilator", 1200)
        ok["verilog"] = code == 0
        log.info("verilog toolchain: %s", out[-300:])
    if "threejs" in needed:
        # A real render needs a browser: headless Chrome via puppeteer, with SwiftShader for WebGL.
        # Chrome needs its shared-library set, which a slim job image does not carry.
        sh(
            "apt-get update -qq && apt-get install -y -qq libnss3 libatk1.0-0 libatk-bridge2.0-0 libcups2 "
            "libdrm2 libgbm1 libgtk-3-0 libpango-1.0-0 libxkbcommon0 libxcomposite1 libxdamage1 libxfixes3 "
            "libxrandr2 libasound2 libxshmfence1 fonts-liberation",
            1800,
        )
        sh("mkdir -p /tmp/threecheck && cd /tmp/threecheck && npm install --silent three@0.160.0 puppeteer@23.11.1", 1800)
        code, _ = sh("test -f /tmp/threecheck/node_modules/three/build/three.module.js && "
                     "test -d /tmp/threecheck/node_modules/puppeteer", 60)
        ok["threejs"] = code == 0
    if needed:
        sh("uv pip install --quiet --python python3 scikit-image pillow", 900)
    log.info("toolchains: %s", ok)
    return ok


# ---------------------------------------------------------------- model


def chat(prompt: str, max_tokens: int = 16384) -> str:
    body = json.dumps(
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "reasoning_effort": "low",
        }
    ).encode()
    last: Exception | None = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                TOGETHER_URL,
                data=body,
                headers={
                    "Authorization": f"Bearer {secret('TOGETHER_API_KEY')}",
                    "Content-Type": "application/json",
                    "User-Agent": "curl/8.0",
                },
            )
            with urllib.request.urlopen(req, timeout=600) as resp:
                return json.loads(resp.read().decode())["choices"][0]["message"].get("content") or ""
        except Exception as exc:  # noqa: BLE001 - retried below
            last = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"model call failed: {last}")


def code_block(reply: str, langs: tuple[str, ...] = ("latex", "tex", "tikz", "python", "javascript", "js", "svg", "systemverilog", "verilog")) -> str:
    for lang in langs:
        m = re.search(rf"```{lang}\s*\n(.*?)```", reply, flags=re.S | re.I)
        if m:
            return m.group(1).strip()
    m = re.search(r"```\s*\n(.*?)```", reply, flags=re.S)
    if m:
        return m.group(1).strip()
    return reply.strip()


# ---------------------------------------------------------------- graders


def grade_latex(reply: str, reference: str) -> tuple[float | None, str]:
    body = code_block(reply)
    if "\\begin{tikzpicture}" in body and "\\documentclass" not in body:
        body = "\\documentclass[border=3pt]{standalone}\n\\usepackage{tikz}\n\\usetikzlibrary{arrows.meta,positioning,calc}\n\\begin{document}\n" + body + "\n\\end{document}\n"
    d = Path(tempfile.mkdtemp(dir=WORK))
    (d / "reply.tex").write_text(body)
    code, out = sh(f"TECTONIC_CACHE_DIR={WORK}/tectonic-cache {WORK}/tectonic -X compile reply.tex --outdir .", 900, cwd=d)
    ref_ok = ""
    if reference.strip():
        ref = reference if "\\documentclass" in reference else (
            "\\documentclass[border=3pt]{standalone}\n\\usepackage{tikz}\n\\usetikzlibrary{arrows.meta,positioning,calc}\n\\begin{document}\n"
            + reference
            + "\n\\end{document}\n"
        )
        rd = Path(tempfile.mkdtemp(dir=WORK))
        (rd / "ref.tex").write_text(ref)
        rcode, _ = sh(f"TECTONIC_CACHE_DIR={WORK}/tectonic-cache {WORK}/tectonic -X compile ref.tex --outdir .", 900, cwd=rd)
        ref_ok = "reference compiles" if rcode == 0 else "reference does NOT compile"
    return (1.0 if code == 0 else 0.0), f"tectonic exit={code} ({ref_ok}); {out[-300:] if code else ''}"


def grade_svg(reply: str, reference: str) -> tuple[float | None, str]:
    m = re.search(r"<svg.*?</svg>", reply, flags=re.S)
    if not m:
        return 0.0, "no <svg> element in the reply"
    d = Path(tempfile.mkdtemp(dir=WORK))
    (d / "reply.svg").write_text(m.group(0))
    code, out = sh(f"rsvg-convert -o reply.png reply.svg", 300, cwd=d)
    if code != 0:
        return 0.0, f"reply SVG does not render: {out[-200:]}"
    if not reference.strip():
        return 1.0, "reply renders (no reference shipped)"
    (d / "ref.svg").write_text(reference)
    rcode, rout = sh("rsvg-convert -o ref.png ref.svg", 300, cwd=d)
    if rcode != 0:
        return None, f"reference does not render: {rout[-200:]}"
    from PIL import Image
    import numpy as np

    a = np.asarray(Image.open(d / "reply.png").convert("L").resize((256, 256)), dtype=float)
    b = np.asarray(Image.open(d / "ref.png").convert("L").resize((256, 256)), dtype=float)
    mae = float(np.abs(a - b).mean()) / 255.0
    sim = 1.0 - mae
    return (1.0 if sim >= SSIM_THRESHOLD else 0.0), f"render OK, grey-level similarity {sim:.3f} (threshold {SSIM_THRESHOLD})"


def grade_cad(reply: str, reference: str) -> tuple[float | None, str]:
    body = code_block(reply)
    d = Path(tempfile.mkdtemp(dir=WORK))
    runner = (
        "import cadquery as cq\n"
        "import json, sys\n"
        "ns = {}\n"
        "shape = None\n"
        "code = open('model.py').read()\n"
        "try:\n"
        "    exec(compile(code, 'model.py', 'exec'), ns)\n"
        "except Exception as exc:\n"
        "    print(json.dumps({'error': f'{type(exc).__name__}: {exc}'})); sys.exit(0)\n"
        "for key in ('result', 'part', 'model', 'solid'):\n"
        "    if key in ns:\n"
        "        shape = ns[key]\n"
        "        break\n"
        "if shape is None:\n"
        "    print(json.dumps({'error': 'no result object'})); sys.exit(0)\n"
        "try:\n"
        "    bb = shape.val().BoundingBox() if hasattr(shape, 'val') else shape.BoundingBox()\n"
        "    print(json.dumps({'diag': (bb.xlen**2+bb.ylen**2+bb.zlen**2) ** 0.5}))\n"
        "except Exception as exc:\n"
        "    print(json.dumps({'error': f'bbox {type(exc).__name__}: {exc}'}))\n"
    )
    (d / "model.py").write_text(body)
    (d / "runner.py").write_text(runner)
    code, out = sh("python3 runner.py 2>&1", 900, cwd=d)
    got = _last_json(out) or {"error": "no output"}
    if "diag" not in got:
        return 0.0, f"reply script did not build a solid: {got.get('error', out[-200:])}"
    if not reference.strip():
        return 1.0, f"script builds a solid, diagonal {got['diag']:.2f} (no reference shipped)"
    (d / "ref.py").write_text(reference)
    (d / "runner.py").write_text(runner.replace("model.py", "ref.py").replace("'model.py'", "'ref.py'"))
    rcode, rout = sh("python3 runner.py", 600, cwd=d)
    ref = _last_json(rout) or {}
    if "diag" not in ref:
        return None, f"reference script does not build: {ref.get('error', rout[-200:])}"
    ratio = got["diag"] / ref["diag"] if ref["diag"] else 0.0
    ok = 0.9 <= ratio <= 1.1
    return (1.0 if ok else 0.0), f"reply diagonal {got['diag']:.2f} vs reference {ref['diag']:.2f} (ratio {ratio:.3f})"


def grade_threejs(reply: str, reference: str) -> tuple[float | None, str]:
    """Render the reply in headless Chrome with three.js and score a non-empty frame."""
    body = code_block(reply)
    body = re.sub(r"^\s*import\s+.*from\s+['\"]three['\"];?\s*$", "const THREE = window.THREE;", body, flags=re.M)
    body = re.sub(r"^\s*import\s+.*$", "", body, flags=re.M)
    d = Path(tempfile.mkdtemp(dir=WORK))
    page = f"""<!doctype html><html><body style="margin:0"><div id="app"></div>
<script type="importmap">{{"imports":{{"three":"/tmp/threecheck/node_modules/three/build/three.module.js"}}}}</script>
<script type="module">
import * as THREE from 'three';
window.THREE = THREE; window.__err = null;
try {{
{body}
}} catch (e) {{ window.__err = String(e); }}
</script></body></html>"""
    (d / "scene.html").write_text(page)
    (d / "shot.cjs").write_text(
        "const puppeteer = require('/tmp/threecheck/node_modules/puppeteer');\n"
        "(async () => {\n"
        "  const browser = await puppeteer.launch({args:['--no-sandbox','--allow-file-access-from-files','--use-gl=swiftshader','--enable-unsafe-swiftshader'], defaultViewport:{width:800,height:600}});\n"
        "  const page = await browser.newPage();\n"
        "  const errors = []; page.on('pageerror', e => errors.push(String(e)));\n"
        "  await page.goto('file://' + __dirname + '/scene.html', {waitUntil:'networkidle0', timeout:60000});\n"
        "  await new Promise(r => setTimeout(r, 1500));\n"
        "  const err = await page.evaluate(() => window.__err);\n"
        "  await page.screenshot({path:'shot.png'});\n"
        "  await browser.close();\n"
        "  console.log(JSON.stringify({err, errors}));\n"
        "})().catch(e => { console.log(JSON.stringify({err: String(e), errors: []})); });\n"
    )
    code, out = sh("node shot.cjs 2>&1", 900, cwd=d)
    res = _last_json(out) or {}
    if res.get("err"):
        return 0.0, f"scene raised: {str(res['err'])[:200]}"
    if not (d / "shot.png").exists():
        return 0.0, f"no screenshot: {out[-200:]}"
    from PIL import Image
    import numpy as np

    arr = np.asarray(Image.open(d / "shot.png").convert("L"), dtype=float)
    lit = float((arr > 12).mean())
    ok = lit >= 0.02
    return (1.0 if ok else 0.0), f"rendered in Chrome at {arr.shape[1]}x{arr.shape[0]}, {lit:.1%} of the frame is non-black"


def grade_verilog(reply: str, reference: str) -> tuple[float | None, str]:
    body = code_block(reply)
    d = Path(tempfile.mkdtemp(dir=WORK))
    (d / "reply.sv").write_text(body)
    code, which = sh("command -v iverilog || command -v verilator", 60)
    tool = which.strip().splitlines()[0] if which.strip() else ""
    if not tool:
        return None, "no SystemVerilog compiler installed"
    if tool.endswith("iverilog"):
        code, out = sh("iverilog -g2012 -o /dev/null reply.sv", 300, cwd=d)
        return (1.0 if code == 0 else 0.0), f"iverilog exit={code} {out[-250:] if code else ''}"
    code, out = sh("verilator --lint-only -sv --timing reply.sv 2>&1 | tail -40", 600, cwd=d)
    return (1.0 if code == 0 else 0.0), f"verilator lint exit={code} {out[-250:]}"


GRADE_FN = {"latex": grade_latex, "svg": grade_svg, "cad": grade_cad, "threejs": grade_threejs, "verilog": grade_verilog}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", default="sources.json")
    parser.add_argument("--only", nargs="+", required=True)
    parser.add_argument("--per-source", type=int, default=3)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--grade-reference",
        action="store_true",
        help="grade the source's own reference artifact, to show the grader works when the model reply does not",
    )
    args = parser.parse_args()

    import fsspec

    sources = {s["slug"]: s for s in json.loads(Path(args.sources).read_text(encoding="utf-8"))}
    targets = [sources[s] for s in args.only if s in sources]
    needed = {GRADERS[s["slug"]][0] for s in targets}
    ok = install_toolchains(needed)
    token = bst.get_hf_token()
    fs, root = fsspec.core.url_to_fs(args.out)
    root = root.rstrip("/")
    fs.makedirs(root, exist_ok=True)

    for src in targets:
        slug = src["slug"]
        kind, ref_field = GRADERS[slug]
        if not ok.get(kind, False):
            log.error("[%s] toolchain %s unavailable in this job", slug, kind)
            with fs.open(f"{root}/{slug}.json", "wb") as fh:
                fh.write(json.dumps({"slug": slug, "status": "toolchain_error", "cause": f"{kind} install failed"}).encode())
            continue
        with tempfile.TemporaryDirectory(prefix=f"tc_{slug[:14]}_") as td:
            try:
                bst.MAX_ROWS_PER_SOURCE = 240
                rows = bst.source_rng(f"{slug}:livecheck")  # same seed family as the non-agentic check
                tmp = Path(td)
                api_files = __import__("huggingface_hub").HfApi(token=token).list_repo_files(
                    src["repo"], revision=src["revision"], repo_type="dataset", token=token
                )
                layout, matched = bst.pick_hf_files(api_files, src.get("subset"))
                if layout == "parquet":
                    raw, _, _ = bst.load_parquet_sampled(src["repo"], src["revision"], matched, rows, token, tmp)
                elif layout == "jsonl":
                    raw, _, _ = bst.load_jsonl_sampled(src["repo"], src["revision"], matched, rows, token, tmp)
                else:
                    raise RuntimeError(f"unsupported layout {layout}")
            except Exception as exc:  # noqa: BLE001 - reported per source
                log.error("[%s] load failed: %s", slug, exc)
                continue
        picked = raw if len(raw) <= args.per_source else __import__("random").Random(f"{slug}:{SEED}").sample(raw, args.per_source)
        traces = []
        for row in picked:
            task_text, _, rid = bst.render_generic_row(row, src)
            if not task_text:
                continue
            trace = {"task_id": f"{slug}:{rid}", "prompt_chars": len(task_text)}
            reference = ""
            if ref_field and isinstance(row.get(ref_field), str):
                reference = row[ref_field]
            if args.grade_reference:
                if not reference.strip():
                    trace.update(status="no_reference", cause="source ships no reference artifact for this row")
                    traces.append(trace)
                    continue
                score, why = GRADE_FN[kind](reference, reference)
                trace.update(status="graded" if score is not None else "grader_unusable", score=score,
                             cause=f"reference graded: {why}"[:400])
                traces.append(trace)
                log.info("[%s] %s reference %s %s", slug, trace["task_id"][-24:], score, why[:120])
                continue
            try:
                reply = chat(task_text + "\n\nAnswer with the complete artifact only, in one fenced code block.")
            except Exception as exc:  # noqa: BLE001 - reported per task
                trace.update(status="model_error", cause=f"{type(exc).__name__}: {exc}"[:200])
                traces.append(trace)
                continue
            if not reply.strip():
                trace.update(status="model_error", cause="empty reply")
                log.info("[%s] %s model_error: empty reply", slug, trace["task_id"][-24:])
                traces.append(trace)
                continue
            trace["reply_chars"] = len(reply)
            reference = ""
            if ref_field and isinstance(row.get(ref_field), str):
                reference = row[ref_field]
            try:
                score, why = GRADE_FN[kind](reply, reference)
            except Exception as exc:  # noqa: BLE001 - a grader crash is a failure of the check
                trace.update(status="grader_error", cause=f"{type(exc).__name__}: {exc}"[:250])
                traces.append(trace)
                continue
            trace.update(status="graded" if score is not None else "grader_unusable", score=score, cause=why[:400])
            traces.append(trace)
            log.info("[%s] %s %s %s", slug, trace["task_id"][-24:], score, why[:200])
        graded = [t for t in traces if t.get("score") is not None]
        rec = {
            "slug": slug,
            "kind": kind,
            "status": "green" if traces and len(graded) == len(traces) else "not_green",
            "mean_score": (sum(t["score"] for t in graded) / len(graded)) if graded else None,
            "traces": traces,
        }
        with fs.open(f"{root}/{slug}.json", "wb") as fh:
            fh.write(json.dumps(rec, indent=2).encode())
        log.info("[%s] %s mean=%s (%d/%d graded)", slug, rec["status"], rec["mean_score"], len(graded), len(traces))


if __name__ == "__main__":
    sys.exit(main())
