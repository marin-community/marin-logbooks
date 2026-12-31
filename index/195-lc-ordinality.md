# Teach long-context ordinal binding with synthetic RL on #162 documents

- Task issue — [#195](https://github.com/marin-community/marin-logbooks/issues/195)
- Status — Dataset & Atlas ingestion complete; ready for RL handoff to Karan Sagar. Step 1 Snowball v0.1/v0.2 December MRCR per-ordinal analysis complete (v0.1 0.2135, v0.2 0.2842); Step 2 `2026.12.28-v2` built & verified (8,000 train + 600 doc-disjoint eval, 0/8,600 grader/integrity failures); Step 2b 4-teacher solvability audit cleared (Mistral 5 Flash 96.8%, DeepSeek V4.1 Flash 95.5%, Muse Spark Open 93.0%, Inkling 2 Small 92.1%; 98.25% strong-teacher union); Step 3 Atlas ingestion confirmed `Available` in live Postgres (`Marin:lc-ordinality/train` 8,000, `Marin:lc-ordinality/eval` 600, `GOOD` QC, 0 contamination)
- Research branch — [codex/195-lc-ordinality](https://github.com/marin-community/marin-logbooks/tree/codex/195-lc-ordinality)
- Notebook at commit — [Notebook](https://github.com/marin-community/marin-logbooks/blob/codex/195-lc-ordinality/logbooks/195-lc-ordinality/notebook.md)
- Dataset artifact (`2026.12.28-v2`, OpenMDW 1.1) — `s3://marin-us-east-02a/marin/rl-data/lc-ordinality/2026.12.28-v2/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Frl-data%2Flc-ordinality%2F2026.12.28-v2%2F))
- Marin contributions — [marin#13970](https://github.com/marin-community/marin/pull/13970) (`Marin:lc-ordinality/train` commit receipt `4ae0b6e3-661f-4e67-a7fb-1f064a27e780`, `Marin:lc-ordinality/eval` commit receipt `29ee8e10-b9b2-42ed-a772-8e6da9ec307e`)
