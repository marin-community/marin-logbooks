# CPU protocol

Run in the research tree at the source commit recorded in [the notebook](notebook.md). The only external inputs are public ArtRL code, a table of aggregate GPQA outcomes from [the original evaluation](https://github.com/marin-community/marin/issues/13731#issuecomment-7924957351) and Python packages. Inspect the five files and check the hashes before running external code.

```bash
D=$(mktemp -d)
T=logbooks/177-adaptive-tasks
set -e
mkdir -p "$D/art/art_rl" "$D/art/tmax"
for path in art_rl/__init__.py art_rl/sdk.py tmax/__init__.py tmax/layout.py tmax/rollout_record.py; do
    curl --fail --silent --show-error --location "https://raw.githubusercontent.com/facebookresearch/ArtRL/3c65dcabdcdcffff224c5289b4354e20254a817d/$path" --output "$D/art/$path"
done
curl --fail --silent --show-error --location "https://raw.githubusercontent.com/marin-community/marin-logbooks/c9baa542c2ebd5be254e5ef616f30ad2fc83c125/logbooks/13731-big-mochi-evals/evidence/gpqa-questions.csv" --output "$D/gpqa.csv"
(cd "$D" && sha256sum --check - <<'SHA'
200b7dcfb9466d2b8abcab18433ba8dc399e1b8418007e3e4a5264a4b2a51571  art/art_rl/__init__.py
f2faa8296dd6e15e693a7aa65025b04f40453c50239cc87bb17ac7dafaca256c  art/art_rl/sdk.py
12ec6f933f02718e5a3eade8755ba4700da5e2c3039949482666f79f59b20e91  art/tmax/__init__.py
7d7060c9a634de4475ad2d45a11e578ca23fe7d6e94923ee90d129eb93d882a1  art/tmax/layout.py
ec11a3306bcf6bd95b130cfbf9c5fcf223f96c5c28794ab7884e338a2d514869  art/tmax/rollout_record.py
309bff8d9a25d27e08814446ad1173f01ca5c00bb539626308b8b9c21502ab32  gpqa.csv
SHA
)
PYTHONPATH="$D/art" uv run --no-project --python 3.12 --with reasoning-gym==0.1.25 --with numpy==2.3.5 "$T/checks.py" "$D/gpqa.csv"
uv run --no-project --python 3.12 --with numpy==2.3.5 "$T/composition.py" "$D/seeds.csv"
sha256sum "$D/seeds.csv"
```

## Three diagnostics in `checks.py`

- Recreate the [two medium chain_sum definitions](https://github.com/marin-community/marin/blob/317abff4e805f5105bffc302760d982fb511d198/experiments/post_training/curriculum_rl/pool.py#L207-L249) and measure exact question and answer matches before the tokenizer length filter. Train seed 102, validation seed 201 and a widely separated control at 1,000,003. Check the offset predicted by [seed plus index](https://github.com/open-thought/reasoning-gym/blob/v0.1.25/reasoning_gym/arithmetic/chain_sum.py#L53-L55). No assumption about whether a particular run used a row.
- Exercise [ArtRL.report](https://github.com/facebookresearch/ArtRL/blob/3c65dcabdcdcffff224c5289b4354e20254a817d/art_rl/sdk.py#L339-L470) at its defaults for nine deliberately chosen groups of eight. Send synthetic traces and finish reasons. A proposed local admission rule requires all eight submitted, valid, binary outcomes and passing controls. Only the raw reports write files, all in a temporary directory. This tests routing, without running an author or measuring the prevalence of failures. The probability calculation assumes independent trials.
- Sum the GPQA table using its `n` multiplicities. Stratify on any SFT cap using `caps` and check sensitivity to `sft_capped_flags`. Count how many SFT 0/3 groups would have triggered a naive rewrite and how they scored later. Three attempts are noisy. This is retrospective selection on an outcome. It cannot identify why a question changed.

## Eight arms in `composition.py`

A deliberately small test of attribution. Each of 24 instruction symbols requires one of four actions. A program combines four different symbols. Eight independent completions receive a binary reward for getting all four right. A table of logits per symbol learns with group-mean-centered REINFORCE, step size 1.6. The scheduler alone can get error rates by position. The policy always gets only a terminal reward. An exercise is one instruction extracted from a program. The space of such exercises is finite, so a complete prebuilt bank is a strong alternative.

Create 512 training and two disjoint 1,024-program test banks per seed. Exclude permutations across programs by sorting their symbols for the uniqueness check. Eight symbols per stratum start at 70%, 40% or 15% accuracy. Draw training programs with relative symbol weights 4, 2 and 1 respectively, before enforcing uniqueness. The primary test samples uniformly. The secondary test uses the training weights. Test analytically by multiplying the four action probabilities. Repeated evaluation generates no feedback.

| Arm | Practice |
| --- | --- |
| Fixed | 240 four-instruction groups drawn uniformly from the bank |
| Rank | Same budget. With 80% probability choose among 16 candidates the one closest to half success by mean historical failure of programs containing each symbol |
| Balanced | 192 four-instruction groups plus one short exercise after each group. Cycle evenly through the entire short bank |
| Replay | Same schedule. Choose the short exercise with highest historical short-task failure rate, with 20% exploration |
| Blind | Choose a random instruction from the current parent |
| Counts | Choose the parent instruction most associated with whole-program failure so far |
| Trace | Choose the parent instruction with most mistakes across the latest eight completions |
| Shuffled | Randomly permute that error vector across the four instructions before choosing |

Share random uniforms, initial policies and parent schedules across short-task arms within a seed. Break ties randomly. Historical rates use one pseudo-observation at 0.5. The 20% short-task allocation matches action choices across all arms at 7,680. The two long-only arms get 1,920 completions, the other six get 3,072. Only contrasts within the latter six hold update and completion counts fixed. No author cost, language, long-range credit dependencies or verifier noise is modeled.

Primary comparisons are trace versus blind and counts on balanced exact success at full budget. Compare against shuffled feedback and both short-bank baselines before recommending extra feedback. Report half-budget results, the skewed bank, rare-symbol accuracy and mixed groups as diagnostics. Use 32 paired seeds (0–31) and 10,000 paired seed bootstrap draws (seed 179). Intervals are pointwise, descriptive of this simulator. No tuning on the test scores.

## Follow-up after the first four checks

**Length filter.** Replay the [training prompt](https://github.com/marin-community/marin/blob/317abff4e805f5105bffc302760d982fb511d198/experiments/post_training/curriculum_rl/pool.py#L277-L303) and [length screen](https://github.com/marin-community/marin/blob/317abff4e805f5105bffc302760d982fb511d198/experiments/post_training/curriculum_rl/pool.py#L556-L577) on the medium bin using the pinned Qwen tokenizer. Read the two prompt strings and token cap directly from the archived source. Test overlap again among admitted questions. This is a reconstruction from code, independent of any historical sampling log.

**What if we lack exercises?** The complete bank did well in the first experiment. On fresh seeds 32–63, with the same worlds and budgets, begin with a random 12 of 24 instructions available for short practice. Compare that fixed bank, a full bank and four policies that can each add exactly one missing instruction after the 24th, 48th, 72nd and 96th parent. Choose randomly, by least frequent appearance, by highest mean failure of parent programs containing the instruction or by highest mean per-position failure. The last two use the original pseudo-observation. All arms replay within the available bank with 20% uniform exploration. Only the introduction of a new short task differs between expansion policies. Count the insertion at zero author cost.

The first simulation makes rare instructions hard by design. Test the frequency heuristic both there and after permuting initial mastery independently of frequency while keeping the same target actions. Compare trace-driven expansion against blind, frequency and outcome alternatives on the full-budget balanced test, with the same paired bootstrap method and seed 182. These are exploratory follow-ups. Check that the original seed table reproduces exactly after adding the scheduler hook.

Reuse the variables and inputs above. Execute from the follow-up source revision.

```bash
set -e
mkdir -p "$D/tokenizer"
for file in config.json tokenizer_config.json tokenizer.json; do
    curl --fail --silent --show-error --location "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/c1899de/$file" --output "$D/tokenizer/$file"
done
(cd "$D/tokenizer" && sha256sum *.json)
# Expected SHA-256 in filename order (config, tokenizer, tokenizer_config)
# 660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd
# aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4
# d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101
PYTHONPATH="$D/art" HF_HUB_OFFLINE=1 uv run --no-project --python 3.12 --with reasoning-gym==0.1.25 --with numpy==2.3.5 --with transformers==5.12.1 --with tokenizers==0.22.2 "$T/length_screen.py" "$D/tokenizer"
uv run --no-project --python 3.12 --with numpy==2.3.5 "$T/composition.py" "$D/repeat.csv"
cmp "$D/seeds.csv" "$D/repeat.csv"
uv run --no-project --python 3.12 --with numpy==2.3.5 "$T/expansion.py" "$D/expansion.csv"
sha256sum "$D/expansion.csv"
```
