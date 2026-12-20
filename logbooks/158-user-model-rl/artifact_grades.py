# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the pilot's shipped Python graders and two small artifact fixtures."""

import ast
import asyncio
import base64
import io
import json
import re
import tokenize
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.async_api import Browser
from shellbox.image import InlineFile
from taskcompendium.models import TaskSpec

IMAGE = "python@sha256:0f59c3b79279cf86522808185036a94dea807d1588f3c954763aeb2b380e15d6"
FENCES = re.compile(r"```(\w*)[^\n]*\n(.*?)```", re.DOTALL)
PAGE_FACTS = ("Lantern Press", "Print Night", "June 12", "7 pm", "Studio 4", "Free")
REVERSE_SPEC = (
    "Write a Python function to reverse a string. Return the result in lowercase and keep spaces and "
    "punctuation. Please make the function well commented so I can follow it."
)
PAGE_SPEC = (
    "Build a single HTML page to showcase the supplied event information. Use an off-white background "
    "and make sure the content column is no wider than 600px."
)
REVERSE_CHECK = """
import json,runpy,sys
namespace=runpy.run_path('/app/answer.txt')
func=namespace[sys.argv[1]]
print(json.dumps([func(s) for s in ('AbC', '', 'PyTHON 3!', ' É tS ', 'aBbA', '123-xyZ')]))
"""


@dataclass(frozen=True)
class Grade:
    passed: bool
    observations: dict


async def isolated_python(files: dict[str, bytes], answer: str, *command: str) -> str | None:
    """Pass only the answer and verifier inputs into a fresh networkless, read-only container."""
    with TemporaryDirectory() as directory:
        root = Path(directory) / "inputs"
        root.mkdir()
        root.chmod(0o755)
        for name, data in files.items():
            assert name in ("grade.py", "config.json")
            (root / name).write_bytes(data)
            (root / name).chmod(0o444)
        path = root / "answer.txt"
        path.write_text(answer)
        path.chmod(0o444)
        process = await asyncio.create_subprocess_exec(
            "docker",
            "run",
            "--rm",
            "--pull=never",
            "--network=none",
            "--read-only",
            "--user=65534:65534",
            "--pids-limit=24",
            "--memory=192m",
            "--cpus=1",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--mount",
            f"type=bind,src={root},dst=/tests,readonly",
            "--mount",
            f"type=bind,src={path},dst=/app/answer.txt,readonly",
            IMAGE,
            "timeout",
            "40",
            "python3",
            "-IB",
            *command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await process.communicate()
        if process.returncode == 124 or (not files and process.returncode == 1):
            return None
        if process.returncode:
            raise RuntimeError(f"Grader exited {process.returncode}: {stderr.decode()[:400]}")
        return stdout.decode().strip()


async def ace_grade(task: TaskSpec, answer: str) -> Grade:
    files = {}
    for resource in task.resources.verifier:
        assert isinstance(resource.source, InlineFile)
        files[resource.path] = base64.b64decode(resource.source.content_base64)
    assert set(files) == {"grade.py", "config.json"}
    assert json.loads(files["config.json"])["answer_path"] == "/app/answer.txt"
    # Preserve the original last-block extraction, tests and reward.
    result = await isolated_python(files, answer, "/tests/grade.py")
    if result not in ("0", "1", None):
        raise ValueError("Unexpected output from AceCode grader")
    return Grade(result == "1", {"verdict": result})


async def reverse_grade(answer: str) -> Grade:
    snippets = [code for lang, code in FENCES.findall(answer) if lang.lower() in ("python", "py", "")]
    code = snippets[0] if snippets else answer
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return Grade(False, {"error": "invalid Python"})
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if not functions:
        return Grade(False, {"error": "no function"})
    function = functions[0]
    notes = [ast.get_docstring(function) or ""]
    for token in tokenize.generate_tokens(io.StringIO(code).readline):
        if token.type == tokenize.COMMENT and function.lineno <= token.start[0] <= (
            function.end_lineno or function.lineno
        ):
            notes.append(token.string)
    documented = len(re.findall(r"\w+", " ".join(notes))) >= 6
    code = ast.unparse(
        ast.Module(
            body=[n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef))], type_ignores=[]
        )
    )
    result = await isolated_python({}, code, "-c", REVERSE_CHECK, function.name)
    expected = [s[::-1].lower() for s in ("AbC", "", "PyTHON 3!", " É tS ", "aBbA", "123-xyZ")]
    outputs = json.loads(result) if result else None
    correct = outputs == expected
    return Grade(documented and correct, {"documented": documented, "outputs": outputs, "correct": correct})


MEASURE = """
() => {
  const bg = [document.body,document.documentElement].map(el=>getComputedStyle(el).backgroundColor)
    .find(c=>c!=='rgba(0, 0, 0, 0)') || 'rgb(255, 255, 255)';
  const walker=document.createTreeWalker(document.body,NodeFilter.SHOW_TEXT);
  const rects=[];
  while(walker.nextNode()){
    const node=walker.currentNode;
    if(!node.textContent.trim()) continue;
    let el=node.parentElement;
    if(!el.checkVisibility({checkOpacity:true,checkVisibilityCSS:true})) continue;
    while(el.parentElement && ['inline','contents'].includes(getComputedStyle(el).display)) el=el.parentElement;
    const r=el.getBoundingClientRect(), s=getComputedStyle(el);
    if(r.width>0) rects.push([r.left+parseFloat(s.paddingLeft),r.right-parseFloat(s.paddingRight)]);
  }
  return {bg,width:rects.length ? Math.max(...rects.map(r=>r[1]))-Math.min(...rects.map(r=>r[0])) : 0,
          text:document.body.innerText};
}
"""


def page_source(answer: str) -> str:
    blocks = FENCES.findall(answer)
    page = next((code for lang, code in blocks if lang.lower() == "html" or code.lstrip().startswith("<")), "")
    if not page:
        page = answer if answer.lstrip().startswith("<") else ""
    css = "\n".join(code for lang, code in blocks if lang.lower() == "css")
    return page + f"<style>{css}</style>"


def missing_facts(text: str) -> list[str]:
    """Accept equivalent time renderings of the supplied event data."""
    visible = re.sub(r"(?<!\d)(?:0?7(?::00)?\s*p\.?m\.?|19:00)(?!\w)", "7 pm", text.casefold())
    compact = re.sub(r"\s+", "", visible)
    return [fact for fact in PAGE_FACTS if fact.lower().replace(" ", "") not in compact]


async def page_grade(browser: Browser, answer: str) -> Grade:
    """Check visible facts, the page background and the rendered column on two desktop viewports."""
    context = await browser.new_context(java_script_enabled=False, offline=True, service_workers="block")
    try:
        page = await context.new_page()
        html = page_source(answer)
        csp = """<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">"""
        await page.set_content("<!doctype html>" + csp + html, timeout=6000)
        samples: list[dict] = []
        for width in (1024, 1536):
            await page.set_viewport_size({"width": width, "height": 900})
            result = await page.evaluate(MEASURE)
            rgb = [int(c) for c in re.findall(r"\d+", result["bg"])]
            offwhite = len(rgb) == 3 and min(rgb) >= 230 and min(rgb) < 255 and max(rgb) - min(rgb) <= 25
            missing = missing_facts(result["text"])
            samples.append(
                dict(viewport=width, background=result["bg"], offwhite=offwhite, width=result["width"], missing=missing)
            )
        passed = all(s["offwhite"] and 0 < s["width"] <= 600.5 and not s["missing"] for s in samples)
        return Grade(passed, {"samples": samples})
    finally:
        await context.close()
