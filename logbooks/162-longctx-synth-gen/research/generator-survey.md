# Generator survey: what exists, what we may reuse, what we must not

Lane: longctx-synth-gen, component C of the LCE mix. Surveyed 2026-12-19. Every commit and
license below was read live from the repository at that revision; the two detail files are
`survey-benchmark-generators.md` and `survey-synthetic-pipelines.md`.

Rule applied: **when in doubt, ban.** "Code reusable" means an explicit permissive grant covers the
files named. Data shipped inside a benchmark repo is treated as eval data even when its license is
permissive.

Two brief corrections found during the survey: LongProc is `princeton-pli/LongProc` (arXiv
2501.05414, not `PrincetonPLI` / 2501.05495), and LongPO is arXiv 2502.13922. Michelangelo
"latent structure queries" is arXiv 2409.12640 with **no public code**.

## 1. The table

| Candidate | repo@commit | License (code / data) | Task families | Scales to 128k–1M? | Eval overlap | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| NVIDIA RULER | `NVIDIA/RULER@db43f92ff634bbce1c33d1fb15858aec4bba509a` | Apache-2.0 / haystacks unlicensed (PGE) or CC BY-SA (SQuAD, HotpotQA) | niah (6 variants), variable tracking, common/freq word extraction, qa_1/qa_2 | length is a CLI parameter; haystack extends by repetition of one essay corpus, so 1M is reachable but duplicated | **is an eval**; its templates are the eval's templates; shares PGE corpus with NeedleBench | REFERENCE-ONLY |
| BABILong | `booydar/babilong@7a6efee29f5cac03c3c410e6799c80fd2ffe3610` | Apache-2.0 / no license on the sample datasets | 20 bAbI task files wrapped with `SentenceSampler` + `NoiseInjectionDataset` | best in survey: explicit 1M ladder, token-exact, PG19 haystack, band-limited fact insertion | none (bAbI is not our eval); PG19 is a corpus we also hold | ADAPT-DESIGN |
| NeedleBench / OpenCompass | `open-compass/opencompass@d29f7fbbb1494466cb057b58c730d6acbc3ac5a1` | Apache-2.0 / card says MIT but haystack is unlicensed PGE | single/multi needle, multi-needle reasoning, ancestral trace challenge | `context_lengths` to 1,000,000 but **corpus-capped**: runs out of essays and silently under-lengths | live eval family; same design (and corpus) as RULER niah | ADAPT-DESIGN |
| LongProc | `princeton-pli/LongProc@673ec4c230876e941d674116d66d28783c186b15` | Apache-2.0 / Apache-2.0 in-repo | countdown, html→tsv, path traversal, pseudo→code, tom tracking, travel planning | no: the length axis is **output** (0.5k/2k/8k), inputs are precomputed | **is an eval**; HELMET also loads it | REFERENCE-ONLY |
| HELMET | `princeton-nlp/HELMET@aeadacc6593e9a222a84b0660b186a4e23d2efda` | MIT / no license on the 34 GB data tarball | generates nothing; truncation-only loader over third-party corpora, includes RULER verbatim | no: truncation to ≤128K with an omission marker | **is an eval**; its `ruler_*` sets are RULER templates | REFERENCE-ONLY |
| Nemotron long-context transduction | design: `NVIDIA-NeMo/Nemotron@3342218a`; data `nvidia/Nemotron-SFT-Long-Context-Transduction-v1` | Apache-2.0 / OpenMDW-1.1 | arithmetic, hex sorting, variable expansion, CSV transforms | ladder to 131,072 and stops; no 256k/1M; no public generator code | none textually; adjacent to LongProc-style tasks | ADAPT-DESIGN |
| Nemotron PG19 translation | `NVIDIA-NeMo/Nemotron@3342218a` (`TranslationStage`) | Apache-2.0 / OpenMDW-1.1 + Apache-2.0 (PG19) | long-context translation | 131k target; answers are unverified LLM output | PG19 also in our pretraining mix | REFERENCE-ONLY |
| LongAlign | `THUDM/LongAlign@450ecc8c9faeafd83a169610fad94d4b7fac1357` | Apache-2.0 / **no data license** | self-instruct long-doc QA | no: truncated at 64k, no length parameter | ships `Needle_test/PaulGrahamEssays` — a haystack we ban | REFERENCE-ONLY |
| LongWriter / AgentWrite | `THUDM/LongWriter@447539b356a8b09760b51eca876e19b6fc1f2dd7` | Apache-2.0 / Apache-2.0 | ultra-long output generation (plan → write) | long axis is the **output**, ceiling ~65–70k tokens | none | REFERENCE-ONLY |
| LongPO | `DAMO-NLP-SG/LongPO@ebc1611fd1d3bb453712d4baa825631ae1889396` | **no LICENSE at all** / none | chunk→ask→resample preference pairs | `--process_length` to 512K but length comes from real corpora | haystacks overlap pretraining, not evals | BAN |
| QwenLong-L1 | `Tongyi-Zhiwen/Qwen-Doc@4e5aee32` (repo renamed from QwenLong-L1) | Apache-2.0 in `QwenLong-L1/` / Apache-2.0 data | no generator code; 600 R1-authored MCQs + DocMath/MuSiQue/MultiHopRAG items | no | **severe**: trains and evaluates on the same benchmarks | REFERENCE-ONLY |
| LongMagpie | `caskcsg/longcontext@49ee3192` | **no LICENSE on code** / inconsistent Apache-2.0 on data repos | single-doc QA, multi-doc QA, p-mix | hardcoded ≤16k per document, middle-splice truncation | reports RULER/LongBench-v2/HELMET; data disjoint | BAN (adapt p-mix idea) |
| Michelangelo (LSQ) | **no public code** (arXiv 2409.12640) | paper CC BY 4.0 only | latent list, MRCR, IDK | yes — length is a free variable (8K→1M filler) | MRCR family **is** our eval | ADAPT-DESIGN |

## 2. What we took, and why

The survey's conclusion is that nothing usable exists off the shelf: of thirteen candidates, two
have mechanical (judge-free) answers, and neither gives us licensed, length-parameterized 128k–1M
instructions. We therefore **reimplemented** rather than vendored, and no third-party code is
copied into `experiments/lce_synth`. The ideas we adapted, with their license and the file they
came from:

| Idea | Source (license) | Where it landed |
| --- | --- | --- |
| Difficulty dial = number of relevant ops; length dial = answer-neutral filler; query a view of a latent structure | Michelangelo §2–3 (paper, CC BY 4.0) | `families/state_tracking.py`, `families/structure_queries.py` |
| Token-exact, boundary-respecting haystack sampling + band-limited insertion | `babilong/babilong_utils.py` (Apache-2.0) | `text.excerpt_chunks`, `families/base.band_positions` |
| Interleave chains so an assignment always precedes its use | `RULER/scripts/data/synthetic/variable_tracking.py` (Apache-2.0) | `families/state_tracking._evaluate` ordering |
| Multi-needle insertion-point arithmetic | `opencompass/datasets/needlebench/multi.py` (Apache-2.0) | `families/base.band_positions` (8 bands, multiset draw) |
| Per-record metadata shape (`task_type`, `target_tokens`, ordinal, seed namespace) | `nvidia/Nemotron-…-Transduction-v1` card (OpenMDW-1.1, design only) | `plan.SamplePlan.manifest` |
| Token-budget paragraph tiling | `LongPO/data_prepare/*` (unlicensed — idea only) | `text.excerpt_chunks` |

Explicitly **not** taken: any haystack from RULER/NeedleBench/LongAlign (Paul Graham essays, SQuAD,
HotpotQA), any template from RULER/NeedleBench/LongProc/HELMET, any data from LongPO, LongMagpie,
LongAlign, LongAlpaca, ChatQA2, or the Nemotron releases.

## 3. What this means for the decontamination story

Three of the candidates are evals we run or will run (RULER, LongProc, HELMET), and a fourth
(Michelangelo's MRCR family) is the eval we care about most. That makes "reuse their generator"
illegal on contamination grounds even where the license is clean. Our generator is therefore
disjoint by construction — our own registers, subjects, question grammar and haystacks — and the
build-time check against frozen eval shingles is a backstop, not the primary defence. See
`contamination-policy.md`.
