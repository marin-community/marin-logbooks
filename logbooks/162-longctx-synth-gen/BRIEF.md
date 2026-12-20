# Synthetic long-context data generators (OpenCode lane, user request 2026-12-19)

## Rules (binding, read first)
- Never read or use the user's personal credentials. That rules out:
  - `gh auth token`, `gh auth refresh`, `docker login` and `security find-generic-password`;
  - `iris auth` and `iris login`;
  - anything under ~/.config/marin/credentials/;
  - sourcing any local credential file.
- Never print secrets. If Iris auth expires, tell the coordinator; never log in yourself.
- Data generation and tokenization run as in-region Iris jobs named /benfeuer/lcsynth-*, BATCH priority, on cw-us-east-02a (CPU) or cw-rno2a (GPU, if a model generates text). No bulk data through the Mac.
- Register every root with the coordinator over rhizome (b610073d-d871-4fd6-a41f-c087d2723ec1) BEFORE you wait on it.
- Never block for more than 20 minutes in one tool call. Report to the coordinator at least hourly.
- No training launches. No pkill or killall. Never touch tmux. Draft PRs only, labeled agent-generated, no reviewers, no merges.
- Licenses: when in doubt, ban. Generator code we vendor or adapt must be permissively licensed; record each license.
- Worktree: ~/Documents/marin-worktrees/longctx-synth-gen (branch benfeuer/longctx-synth-gen off origin/main).

## Context
This lane is part of the new long-context-extension (LCE) mix program, marin-logbooks#162. Read these first:
- ~/Documents/experiments/active/lce-mix-natural/MIX-PROPOSAL.md (component C: synthetic long instructions, 15% of the mix);
- ~/Documents/experiments/active/lce-mix-natural/research/synthetic-long-instructions.md (the dataset survey and a first MRCR-style generator design).

No released dataset teaches multi-turn instance recall at 128k+, so we build generators. Coordinate with the lce-mix-natural lane (OpenCode session ses_d6fa0de82ffe4ItLv3vXIFAfiv) over rhizome.

## Your job
1. **Survey existing generator codebases.** For each candidate, record:
   - repo@commit and license;
   - which task families it generates;
   - how it scales to 128k–1M tokens;
   - whether its outputs or templates overlap an eval we use.

   Candidates to start with (find others): NVIDIA RULER, BABILong, NeedleBench (OpenCompass), HELMET and LongProc (princeton-nlp), the Nemotron long-context transduction and translation pipelines, LongAlign and LongWriter code (zai-org), the LongPO and QwenLong-L1 data pipelines, LongMagpie, and the Michelangelo "latent structure queries" tasks (paper; check for code).
2. **Contamination rules.** RULER, MRCR, LongBench v2 and AA-LCR are (or will be) evals. Training generators must not reuse their templates, haystack sources or needle formats. Plan held-out template families, and write a decontamination check against each eval's text.
3. **Design and build generators**, in a Marin module under lib/marin or experiments/, with deterministic seeds and a manifest per sample. Use natural long documents from our own permissively usable caches as haystacks. Task families, in priority order:
   a. multi-turn instance recall (MRCR-style): many similar requests and responses in one long conversation, and questions about which instance came where;
   b. multi-hop variable tracking and state tracking over long contexts;
   c. aggregation and counting across a document;
   d. long-document QA with short, cleanly terminated answers. Generate answers with an LLM only where needed: GLM-5.3-Flash on our H100 pool, or Together serverless.
   e. structure queries (Michelangelo-style): lists, sets, and graph relations hidden in natural text.

   Every sample ends with a short, terminated answer. This is deliberate, to counter the looping we saw from raw replay.
4. **Smoke.** Generate about 1,000 samples per family across length buckets (32k, 64k, 128k, 256k, 1M) in an in-region job. Report the token-length distribution, answer-length distribution, decontamination results and a few readable previews.
5. **Records.**
   - Keep STATUS.md here.
   - Post milestone comments, starting with 🤖, on marin-logbooks#162.
   - Commit to a logbooks branch following the research-engineering skill.
   - Open a draft PR in marin for the generator module when the smoke passes.
