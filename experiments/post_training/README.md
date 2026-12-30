# Post-training experiments

## Checkpoint evaluation cohorts

Snowball's `train-long-checkpoint-eval` preset uses three fixed agentic cohorts.
The [task-set definitions and locks](task_sets/) pin the packages and versions.
[`rl_checkpoint_eval.py`](rl_checkpoint_eval.py) binds those packages to the
curated evaluation datasets and verifier settings.

| Cohort | Curated dataset | Pinned tasks | Verifier deadline |
| --- | --- | ---: | --- |
| `bfcl_parity` | BFCL Parity Pi | 30 | 300 seconds |
| `swebench_verified` | SWE-bench Verified Mini SWE | 30 | 3,000 seconds |
| `openthoughts_tblite` | OpenThoughts-TBLite | 30 | Task deadline, capped at 3,600 seconds |

The package list is stratified by BFCL tag, SWE repository, and TBLite category.
Each task has one trial. The checkpoint evaluation uses the same frozen policy
as EvalLite and scores each cohort separately. See the
[RL experiment guide](../../docs/recipes/rl-experiments.md#agentic-checkpoint-evaluation)
for credentials, serving limits, and checkpoint eligibility.

## Office workflows

Open the private Office release in the local [workflow browser](festival/browser.py).

```bash
uv run python -m experiments.post_training.festival.browser --archive outputs/office/office-v1.zip
```

Visit [Office](http://127.0.0.1:8765/). Search by contact, organization or request.
Use **Requires prior edit** to find workflows where one change unlocks another.
Choose the matching case using both the name and the subject. Switching between
application tabs keeps the case selected. Select a tool and fill its arguments from
the linked records or team directory. Check the result after making all requested
changes. Reset restores the original records. Coverage reports CPU checks and split
membership. The unauthenticated browser is for local inspection on a trusted machine.
Never expose it to a policy or a shared network.

Office models travel, retail orders, client projects, procurement and staff onboarding.
The trusted host serves the `office/v1` tools through the Shellbox harness, with no
shell, task machine or solver access to the archive. Each attempt gets a private
copy of all linked records. Only the message, tool definitions and tool responses
go to the model. The grader compares every final record, including unrelated ones.

Only `train.parquet` is eligible for training. The application split withholds
conference registration, employee learning and supplier invoices, including their
tools. The family split withholds entire scenarios such as moving hotel bookings,
transferring account ownership and putting procurement on hold. The both split
requires a withheld app and scenario. See [the split definitions](office/plans.py).

To repeat the CPU checks, extract the private archive, then point the validator
at its teacher file and a fresh destination.

```bash
uv run python -m experiments.post_training.office.validate \
  --sources outputs/office/office-v1/teacher.jsonl --dest outputs/office/recheck
```

[GLM generation](office/language.py) produces one complete request per candidate.
A separate call to the same model reads the message against the domain's full
action catalog. Both calls can share mistakes. The validator checks provenance,
target identity, recipient names, action agreement, unique operation sets and
unique field changes. The scripted reference knows the intended operations and
uses public lookups to resolve records and arguments. These checks establish
executable tasks. Human interpretation and policy transfer need separate assessment.
Keep the teacher rows, controls and complete TaskSpecs private.

## Festival tool workflows

Festival coordinates attendance changes with service orders across independent
in-memory applications. A workflow signature is the unordered set of required
mutations. Changing quantities, fixtures, wording, service order or the rule
for computing demand cannot add a signature. The builder groups equivalent calculations across
apps and admits each combination of calculations and demand rule once across
all splits. For example, cutting badges from sheets and charging headphones by
the case both require rounding up a count divided by a capacity. These groups
are manually defined in [corpus.py](festival/corpus.py).

Most cases share a festival setting and a group update followed by two service
orders. The separate [transfer cases](festival/transfer.py) use unrelated
applications and independently specified final records. They exercise queue
order, graph dependencies and ordered lists. Treat these as a small diagnostic
of broader transfer.

Run the CPU checks with a reviewed DeepSeek language artifact and a fresh
output directory. From the repository root, run

```bash
uv run python -m experiments.post_training.festival.validate \
  outputs/festival/v3/teacher.jsonl outputs/festival/recheck --workers 5
```

The validator reads back each serialized TaskSpec and runs the reference and
negative controls through the [rollout engine](../../docs/references/task-rollouts.md).
It checks final records including unrelated groups, stock and balances. The
controls receive a structured goal and read application data through tools.
They test state transitions and grading. Assess language understanding with
a separate policy evaluation. Keep control trajectories out of training.

Use `validated.json` to verify file hashes and row counts. Only `train.parquet`
is eligible for training. Evaluate the other files separately.

| Split | What the policy encounters |
| --- | --- |
| application | Class enrollment, parking or media services withheld from training, including distractors |
| family | Matching participants across groups or sizing the second order from the capacity delivered by the first |
| both | A held-out application and a held-out workflow rule |
| transfer | Library circulation, project boards and playlist editing, all excluded from training |

The Parquet files contain private grader targets and initial fixtures. Keep them
on the trusted rollout worker. Use SkyRL's Shellbox harness with the registered
`festival/v3` and `workspaces/v1` providers and no shell or task machine. Only the model request
may cross the policy boundary. This assumes a tool-calling model with no
arbitrary code execution on the worker.

### Browse workflows and run tools locally

From the repository root, start the [browser](festival/browser.py) with the private,
validated Festival archive. It checks the release digest before reading any tasks.

```bash
uv run python -m experiments.post_training.festival.browser --archive outputs/festival/festival-v3.zip
```

Open [Festival](http://127.0.0.1:8765/). Use `--port` to choose another local
port. Keep the listener on a trusted workstation. The browser exposes the original
instructions and tool observations to local users. It has no login. Do not proxy
it onto a shared network or give a policy access to it.

- **Workflows** searches instructions, operation names and IDs. Filter by split,
  required environment, rule or evaluation outcome. **View data** shows the public
  task fields and tool schemas. A copied link opens a fresh attempt.
- **Environments** groups tasks by the applications they need. Extra tools may
  appear in a task as distractors. The initial tables come from inspection calls.
  Each action replays the current history on a fresh rollout. Undo removes the
  last action. Reset clears the attempt. Check result reports exact pass or fail.
  Switching workflows discards the current attempt. Nothing writes to the archive.
- **Evaluation** shows the frozen transfer groups. Place the matching
  `matched.json` and `candidate.json` reports from [measure](festival/measure.py)
  beside the archive before startup for score comparisons. The browser verifies
  the settings and every panel ID and digest. Select any group to open its tasks.

### Regenerating wording

The teacher artifact records each generation request and the selected response.
The builder joins response text verbatim. Missing clauses fail validation.
For new candidates, use the pinned DeepSeek-R1-Distill-Qwen-7B Q4_K_M weights
whose SHA-256 is in [language.py](festival/language.py). Verify the weights
before serving. Run a CPU build of llama.cpp in one terminal and replay the
recorded sampling inputs in another.

```bash
llama-server -m "$GGUF" --host 127.0.0.1 --port 18927 -ngl 0 -t 8 -tb 10 \
  -np 4 -c 8192 --alias deepseek-r1-distill-qwen-7b --no-webui
uv run python -m experiments.post_training.festival.language \
  outputs/festival/v3/teacher.jsonl outputs/festival/candidates.jsonl
```

Review each candidate against the action semantics before rebuilding. A new
generation may differ even with the recorded seed. Keep the language artifact
with its validated release outside Git.

### Comparing checkpoints

Freeze a panel before serving a model. This command selects task IDs locally and
does no inference.

```bash
uv run python -m experiments.post_training.festival.panel \
  outputs/festival/v3/parquet --per-group 40 --seed 17
```

On the trusted worker, use [panel](festival/panel.py) with the same release,
sample size and seed. Compare the emitted IDs to the frozen selection. Pass
those groups and a `rolloutengine.chat.ChatModel` to `evaluate` for each
checkpoint within the approved GPU budget. It yields task IDs, content hashes,
rewards and stop reasons. An ungraded attempt interrupts the run.

Pass both sets of observations to `compare(groups, baseline, candidate)`.
It pairs by task ID, checks the full task hash and rejects repeated, missing or
changed cases. Report gains, regressions and the change in pass rate for each
group. The panel samples each festival group equally and includes every
out-of-domain case. A pooled rate overweights rare capacity chains relative
to their frequency in the corpus.
