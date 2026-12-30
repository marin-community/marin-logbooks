# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

from experiments.post_training.pedagogical_rl.programs import APPS_REVISION, LIVE_REVISION, Program, hard


def test_private_program_stays_out_of_the_student_target():
    task = Program("apps-train-12", "Print four.", "print(4)")
    response = (
        "<|start_think|>Private: ```python\nprint(4)\n```<|end_think|>"
        "<student_thinking>Double two.</student_thinking>\n```python\nprint(2+2)\n```"
    )
    lesson = task.lesson(response, "stop")
    assert lesson is not None
    assert lesson.target() == "<|start_think|>Double two.<|end_think|>\n```python\nprint(2+2)\n```<|eot_id|>"
    assert task.lesson(response, "length") is None
    assert task.lesson(response + "\n```python\nprint(7)\n```", "stop") is None


def test_screen_respects_split_and_late_success(tmp_path):
    ids = ["apps-test-7", "apps-train-9", "apps-train-2", "apps-train-7", "live-3"]
    rows = [dict(id=key, question="Q", reference="") for key in ids]
    (tmp_path / "problems.json").write_text(json.dumps(dict(apps=APPS_REVISION, live=LIVE_REVISION, rows=rows)))
    scores = {key: [False] * 8 for key in reversed(ids[:-1])}
    scores["apps-train-2"][-1] = True
    summary = dict(pool=str(tmp_path), mode="screen", draws=8, scores=scores)
    (tmp_path / "complete.json").write_text(json.dumps(summary))
    assert [x.id for x in hard(str(tmp_path), "train")] == ["apps-train-9", "apps-train-7"]
    assert [x.id for x in hard(str(tmp_path), "test")] == ["apps-test-7"]
