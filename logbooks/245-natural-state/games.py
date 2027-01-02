# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Keep only legal moves from CC0 standard games, without player metadata."""
import hashlib
import itertools
import random
import re
from contextlib import closing

import chess
import zstandard


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def state(board):
    return board.board_fen()


def lines(path):
    with path.open("rb") as stream, closing(zstandard.ZstdDecompressor().stream_reader(stream)) as reader:
        buf = b""
        while data := reader.read(2**16):
            parts = (buf + data).split(b"\n")
            buf = parts.pop()
            for line in parts:
                if line.startswith(b"1. "):
                    yield line.decode()


def episodes(root, counts, limit, archive="jan.zst", start=0):
    seen = set()
    for line in itertools.islice(lines(root / archive), start, start + limit):
        if counts["documents"] >= limit:
            break
        counts["documents"] += 1
        moves = [s for s in line.split() if not s.endswith(".")][:-1]
        if len(moves) < 24 or not all(re.fullmatch("[a-h1-8NBRQKOx+#=-]+", m) for m in moves):
            counts["short_or_annotations"] += 1
            continue
        group = digest(" ".join(moves[:8]))
        split = "diagnostic" if int(group[:6], 16) % 32 == 0 else "train"
        doc = digest(" ".join(moves))
        rng = random.Random(doc)
        n = rng.randint(61, 96) if split == "diagnostic" else rng.randint(16, 56)
        if len(moves) < n + 2:
            counts["insufficient_history"] += 1
            continue
        raw = " ".join(f"{i//2+1}. {m}" if i % 2 == 0 else m for i, m in enumerate(moves[: n + 2]))
        if raw in seen:
            counts["repeat_prefix"] += 1
            continue
        seen.add(raw)
        board = chess.Board()
        try:
            for m in moves[:n]:
                board.push_san(m)
            actual = board.parse_san(moves[n])
            reply = board.copy()
            reply.push(actual)
            reply.push_san(moves[n + 1])
        except ValueError:
            counts["illegal"] += 1
            continue
        if board.is_game_over() or len(list(board.legal_moves)) < 2:
            counts["forced"] += 1
            continue
        # A trial that displaces a different piece makes the retraction visible.
        choices = [
            m
            for m in board.legal_moves
            if m.from_square != actual.from_square
            and m.from_square != actual.to_square
            and m.to_square != actual.to_square
        ]
        if not choices:
            counts["forced"] += 1
            continue
        trial = rng.choice(choices)
        trial_san = board.san(trial)
        before = state(board)
        prefix = chess.Board().variation_san(board.move_stack)
        at = rng.randint(4, n - 8)
        checkpoint = board.copy()
        for _ in range(n - at):
            checkpoint.pop()
        earlier = state(checkpoint)
        board.push(trial)
        proposed = state(board)
        board.pop()
        assert before == state(board)
        board.push(actual)
        played = state(board)
        branch = []
        for keep, san, answer in [(False, moves[n], played), (True, trial_san, proposed)]:
            check = chess.Board()
            for tok in [*moves[:n], san]:
                check.push_san(tok)
            assert state(check) == answer
            decision = "ratify" if keep else "discard"
            prompt = (
                f"{prefix}\nMain line: {moves[n]}\nAnalysis instead: {trial_san}\n"
                f"Board after ply {at}: {earlier}\nDecision: {decision} analysis.\nOfficial piece placement (FEN):"
            )
            prose = (
                f"{prefix}\nThe scorer entered {moves[n]}. An analyst proposed {trial_san} instead. "
                f"The arbiter {'accepted' if keep else 'rejected'} the proposal. "
                "What is the piece placement after one more ply from the score above? Use the first FEN field."
            )
            branch.append(
                dict(
                    prompt=prompt,
                    answer=answer,
                    projection=prose,
                    projected=answer,
                    restore=not keep,
                    ignored=not keep,
                    survive=0,
                    distance=1,
                )
            )
        rng.shuffle(branch)
        empty = state(chess.Board())
        yield dict(
            source="lichess",
            doc=doc,
            group=group,
            split=split,
            raw=raw,
            observed=state(reply),
            branches=branch,
            guesses=dict(first=played, last=proposed, nearest=earlier, copy=empty, ignore=before, apply=proposed),
            features=dict(
                assignments=n + 2,
                depth=1,
                bindings=len(board.piece_map()),
                authority=2,
                dependency=1,
                distractors=0,
                conflicts=1,
                history=n,
                checkpoint_distance=n - at,
            ),
        )
