# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Reconcile real line counts, with counterfactual transaction boundaries."""
import random
import re
import sqlite3
from contextlib import closing

QUERY = "SELECT path,net,sum(net) OVER () FROM delta ORDER BY path;"
CREATE = "CREATE TABLE delta(path TEXT PRIMARY KEY,net INTEGER);"
NAMES = "lint docs build api tests review publish debug deploy".split()


def snapshot(rows, applied):
    values = sorted((name, adds - (drops if i < applied else 0)) for i, (name, adds, drops) in enumerate(rows))
    return [[name, n, sum(x for _, x in values)] for name, n in values]


def episodes(root, source, counts, limit):
    split = "diagnostic" if source == "flask" else "train"
    data = re.split("^@", (root / f"{source}.log").read_text(), flags=re.M)[1:]
    with closing(sqlite3.connect(":memory:", isolation_level=None)) as db:
        for block in data:
            counts["documents"] += 1
            commit, *lines = block.strip().splitlines()
            rows = []
            for line in lines:
                if not line:
                    continue
                a, d, path = line.split("\t")
                if a.isdigit() and int(a) > 0 and int(d) > 0 and re.fullmatch(r"[\w./-]{2,110}", path):
                    rows.append((path, int(a), int(d)))
            if len(rows) < 2:
                counts["few_mixed_files"] += 1
                continue
            rng = random.Random(commit)
            rng.shuffle(rows)
            rows = rows[: rng.randint(4, 8) if split == "diagnostic" else rng.randint(2, 4)]
            names = rng.sample(NAMES, len(rows) + 1)
            a = "\n".join(f"{x}\t{y}\t{p}" for p, x, y in rows)
            if len({p for p, _, _ in rows}) != len(rows):
                counts["repeat_path"] += 1
                continue
            commands = [CREATE, *(f"INSERT INTO delta VALUES('{p}',{x});" for p, x, _ in rows)]
            commands.append("BEGIN;")
            for n, (p, _, y) in zip(names[:-1], rows, strict=True):
                commands.extend([f"SAVEPOINT {n};", f"UPDATE delta SET net=net-{y} WHERE path='{p}';"])

            commands.append(f"SAVEPOINT {names[-1]};")

            def read(extra, commands=commands):
                for sql in [*commands, *extra, "COMMIT;"]:
                    db.execute(sql)
                answer = [list(row) for row in db.execute(QUERY)]
                db.execute("DROP TABLE delta;")
                return answer

            full = read([])
            assert full == snapshot(rows, len(rows))
            branches = []
            start = rng.randrange(1, len(rows))
            for cut in (start, rng.randint(start + 1, len(rows))):
                extra = [f"ROLLBACK TO {names[cut]};"]
                result = read(extra)
                assert result == snapshot(rows, cut)
                actions = "\n".join([*commands, *extra, "COMMIT;", QUERY])
                table = "\n".join(f"{p}\t{x}" for p, x, _ in result) + f"\nTotal\t{result[0][2]}"
                prose = [f"Start {p} at +{x}." for p, x, _ in rows]
                for (p, _, y), name in zip(rows, names[:-1], strict=True):
                    prose.append(f"Checkpoint {name}. Deduct {y} from {p}.")
                prose.append(f"Checkpoint {names[-1]}.")
                prose.append(f"Return to checkpoint {names[cut]}.")
                wording = " ".join(prose)
                if split == "diagnostic":
                    wording = wording.replace("Checkpoint ", "Take snapshot ").replace(
                        "Return to checkpoint ", "Restore snapshot "
                    )
                question = "Report the signed balances by path in ascending order and the grand total."
                branches.append(
                    dict(
                        prompt=actions,
                        answer=result,
                        projection=wording + " " + question,
                        projected=table,
                        restore=cut < len(rows),
                        survive=cut,
                        distance=len(rows) - cut,
                        ignored=False,
                    )
                )
            rng.shuffle(branches)
            first = snapshot(rows, 0)
            last = [[p, -y, -sum(z for _, _, z in rows)] for p, _, y in sorted(rows)]
            yield dict(
                split=split,
                source=source,
                doc=commit,
                group=source,
                raw=a,
                observed=full,
                branches=branches,
                guesses=dict(
                    first=first, last=last, nearest=last, copy=first, ignore=first, apply=full, outer=snapshot(rows, 1)
                ),
                features=dict(
                    assignments=2 * len(rows),
                    bindings=len(rows),
                    depth=len(rows) + 1,
                    updates=1,
                    authority=1,
                    conflicts=0,
                    dependency=1,
                    distractors=len(rows) - 2,
                ),
            )
            if counts["documents"] >= limit:
                break
