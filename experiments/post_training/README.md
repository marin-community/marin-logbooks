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

## Studio service desk

The [service desk](festival/web/desk.html) is a separate transfer pilot. A support
ticket links to the customer's invoice through `external_id`. Invoice metadata
links to the charge and studio review. Similar names can refer to different people.
Use both private releases to open the [service desk](http://127.0.0.1:8765/desk.html).

```bash
uv run python -m experiments.post_training.festival.browser \
  --archive outputs/office/office-v1.zip --desk outputs/office/desk-v1.3.parquet
```

Choose a request, select a ticket, then switch among the three services. The API
explorer displays each HTTP method and path. Run locally records the arguments
and response. Check result grades the final records. Undo replays a shorter
history. Reset starts from the original records. Keep this browser on loopback
and the private release outside the solver environment.

- [Stripe credit notes](https://docs.stripe.com/api/credit_notes/create) use
  integer USD cents. Preview the amount or invoice lines before issuing a note.
  Reduce the unpaid invoice first, then allocate the remainder between card
  and customer balance. A [standalone refund](https://docs.stripe.com/api/refunds/create)
  acts on the charge. Omitting its amount refunds the remaining eligible amount.
- [Zendesk tickets](https://developer.zendesk.com/api-reference/ticketing/tickets/tickets/)
  support assignment, status, priority and conditional updates. Updating the tags
  field replaces the list. Adding tags preserves existing ones.
- [Google Calendar](https://developers.google.com/workspace/calendar/api/v3/reference/events/patch)
  supports timed events and [free/busy queries](https://developers.google.com/workspace/calendar/api/v3/reference/freebusy/query).
  Send times with a UTC offset. Patching the attendees array replaces all guests.

These local simulations use original studio records. They flatten path and query
parameters alongside body fields and return selected response fields. Billing
assumes one captured charge per invoice, integral net unit prices and immediate
settlement. The studio caps combined refunds and balance credits at the captured
amount. Calendar covers individual events. There is no external traffic, account
access, email delivery or live provider validation.

To check the request shapes, save the official [Stripe OpenAPI JSON](https://raw.githubusercontent.com/stripe/openapi/master/openapi/spec3.json),
[Zendesk OpenAPI YAML](https://developer.zendesk.com/zendesk/oas.yaml) and
[Calendar Discovery JSON](https://www.googleapis.com/discovery/v1/apis/calendar/v3/rest)
as `stripe.json`, `zendesk.yaml` and `calendar.json` under `$SPEC_DIR`.
The [checker](office/check_contracts.py) pins the reviewed file digests. Review
upstream changes before updating a digest. To rebuild the release, extract the
private `desk-validation-v1.3.zip` at the repository root first. It contains the studio
fixtures, validator and expected outcomes. Keep it on the trusted host. The second
command runs the reference and negative controls through the rollout engine.

```bash
uv run python -m experiments.post_training.office.check_contracts "$SPEC_DIR"
uv run python -m experiments.post_training.office.desk_checks \
  outputs/office/desk-teacher.jsonl outputs/office/desk-v1.3.parquet
```

### Release Snowball on the desk

Run the [pinned release](office/desk_eval.py) on a single four-H100 batch worker
with an unused private output path. Keep the task archive on the trusted host.
Only public messages and tool definitions go to the model. The report contains
private calls, observations, grades and token counts. Keep it outside the
solver environment. Download the report to `$LOCAL_REPORT` for CPU replay.

```bash
uv run python -m experiments.post_training.office.desk_eval \
  --archive "$PRIVATE_DESK" --output "$PRIVATE_REPORT"
```

The [replay](office/desk_replay.py) checks the task digests, release revision,
decoding settings, stops, observations and grades. Use a fresh destination.
Each case file contains the request and the complete records before and after
the attempt. Review both in the order files without looking at scores first.
The adjacent results file lets the browser show the recorded attempt separately
from edits in the interactive workspace.

```bash
uv run python -m experiments.post_training.office.desk_replay \
  outputs/office/desk-v1.3.parquet "$LOCAL_REPORT" outputs/office/review
uv run python -m experiments.post_training.festival.browser \
  --desk outputs/office/desk-v1.3.parquet --desk-results outputs/office/review-results.json
```

To rescore the frozen v1.1 report, append `--original outputs/office/desk-v1.1.parquet`
to the replay command. The replay first reproduces the old verdicts and then
checks that the new grade uses the same request, tool definitions, actions,
responses and stop condition. The browser marks changed grades.

### Compare API guidance

Build the guided release on the trusted host with the private GLM selections.
The [builder](office/desk_guidance.py) attaches one description to each operation
and checks that the parameter schemas match. Copy the resulting file to
`$PRIVATE_GUIDED` in the same private store as the control release. Run both
on the same four-H100 batch worker with fresh private output paths.

```bash
uv run python -m experiments.post_training.office.desk_guidance \
  outputs/office/desk-v1.3.parquet outputs/office/desk-api-glm.jsonl outputs/office/desk-guided-v1.3.parquet
uv run python -m experiments.post_training.office.desk_eval \
  --control "$PRIVATE_DESK" --control-output "$CONTROL_REPORT" \
  --archive "$PRIVATE_GUIDED" --output "$GUIDED_REPORT"
```

Download both reports to the trusted host and replay them against their
respective releases. Open the Snowball comparison under each request to see
the two call histories. The explorer shows the same descriptions the guided
model received. Exploring the records leaves the recorded attempts unchanged.

```bash
uv run python -m experiments.post_training.office.desk_replay \
  outputs/office/desk-v1.3.parquet "$LOCAL_CONTROL" outputs/office/review-control
uv run python -m experiments.post_training.office.desk_replay \
  outputs/office/desk-guided-v1.3.parquet "$LOCAL_GUIDED" outputs/office/review-guided
uv run python -m experiments.post_training.festival.browser \
  --desk outputs/office/desk-guided-v1.3.parquet \
  --desk-results outputs/office/review-guided-results.json \
  --desk-control outputs/office/review-control-results.json
```

For a paired report collected with the earlier grader, append
`--original outputs/office/desk-v1.2.parquet` to the control replay and
`--original outputs/office/desk-guided.parquet` to the guided replay.
Use fresh replay directories. The comparison keeps the original grades and
marks any that changed. The revised grader can combine matching standalone
refunds on the requested charge when only the total matters, accept a
permitted reason on a line credit and ignore a change between spaced dot
and bullet separators in the requested event title. It preserves the
original receipts, notes and titles in the activity view.

### Compare brief and full descriptions

Use the reviewed schema-only and full releases above. Build the brief release
with the separate private GLM selections. The two descriptions for each
operation use the same tool name and parameters. Place the three releases in
the private store and choose three unused output paths.

```bash
uv run python -m experiments.post_training.office.desk_guidance \
  outputs/office/desk-v1.3.parquet outputs/office/desk-brief-glm.jsonl outputs/office/desk-brief-v1.3.parquet
uv run python -m experiments.post_training.office.desk_eval \
  --control "$PRIVATE_DESK" --control-output "$CONTROL_REPORT" \
  --brief "$PRIVATE_BRIEF" "$BRIEF_REPORT" \
  --archive "$PRIVATE_GUIDED" --output "$GUIDED_REPORT"
```

The worker evaluates schemas alone, brief descriptions and full descriptions in
that order. Download all three reports to the trusted host. Follow the paired
replay instructions for the control and full releases with new destinations,
then replay the brief report and supply all three verified results.

```bash
uv run python -m experiments.post_training.office.desk_replay \
  outputs/office/desk-brief-v1.3.parquet "$LOCAL_BRIEF" outputs/office/short-brief
uv run python -m experiments.post_training.festival.browser \
  --desk outputs/office/desk-brief-v1.3.parquet \
  --desk-results outputs/office/short-brief-results.json \
  --desk-control "$CONTROL_RESULTS" --desk-full "$FULL_RESULTS"
```

### Explore separate businesses

The fresh desk release contains independent businesses with their own tickets,
customers, payment histories and calendars. Open it by itself with `--desk`,
or use the command below to keep the earlier studio requests in a separate
group. Each request starts a clean session. Switch tickets to inspect linked
invoices or appointments, and use the arrows to move between requests.

```bash
uv run python -m experiments.post_training.festival.browser \
  --desk outputs/office/desk-brief-v1.3.parquet \
  --desk-fresh outputs/office/desk-fresh-v1.parquet
```

The fresh cases use the same brief descriptions. Follow the
[release evaluation and CPU replay](#release-snowball-on-the-desk) with
`desk-fresh-v1.parquet` and unused output paths. Add
`--desk-fresh-results outputs/office/fresh-results.json` to the combined
browser command if the fresh replay directory is `outputs/office/fresh`.
The original comparison flags still apply only to the earlier requests.
The browser reports each group's scores separately.

The grader compares
itemized credits by the amount per invoice line within each note, so the order
of those lines and splitting a quantity across entries do not affect credit.
Each note and every underlying receipt remains distinct.

For a trusted rebuild, extract the private validation archive at the repository
root. Use the private GLM generations, selection file and tool descriptions.
Keep the generated reference traces with the private inputs.

```bash
uv run python -m experiments.post_training.office.desk_worlds \
  outputs/office/glm-requests.jsonl outputs/office/business-picks.json \
  outputs/office/desk-brief-glm.jsonl outputs/office/desk-fresh-v1.parquet
```

### Grade ticket writes and reschedules

Use the atomic release to check the history of successful edits as well as
the final records. It uses the original GLM requests and tools. The grader
checks which tickets received writes, including updates that only advance a
version stamp. A move that changes both time boundaries must set them in
one calendar patch. A change to just one boundary is valid when the other
stays fixed. You can still change unrelated fields separately on the same
record. A second effective change to the same field fails even if it corrects
a mistake. Failed calls do not count.

Build the release from the frozen private archive and open it in the browser.

```bash
uv run python -m experiments.post_training.office.desk_atomic \
  outputs/office/desk-fresh-v1.parquet outputs/office/desk-fresh-atomic-v1.parquet
uv run python -m experiments.post_training.festival.browser \
  --desk outputs/office/desk-fresh-atomic-v1.parquet
```

For paired replay of a run collected on the original release, use the atomic
archive as the first argument to `desk_replay` and append
`--original outputs/office/desk-fresh-v1.parquet`. The replay checks both
saved attempts before rescoring. Open the resulting comparison with the
same atomic archive. The browser checks that each report matches its release.

### Compare Big Mochi with Snowball

Use the original Big Mochi RL step 200 BF16 policy directory for
`$STEP_200_POLICY`. The runner checks the model configuration, chat template
and weight index before allocating GPUs. Run the first command on an Iris
CPU coordinator with access to the private archive and capacity for four
batch GB200 workers with four GPUs each.

```bash
uv run python -m experiments.post_training.office.desk_mochi \
  --weights "$STEP_200_POLICY" --archive "$PRIVATE_FRESH_DESK" --output "$PRIVATE_MOCHI_REPORT"
```

Download both raw reports to the trusted host. The CPU replay checks the
settings, ordered task IDs and task digests, then replays every call and checks
the observations and grades for both models. Use an unused replay directory.
The request menu shows where only one model passed. Expand the comparison
to inspect the calls side by side.

```bash
uv run python -m experiments.post_training.office.desk_replay \
  outputs/office/desk-fresh-v1.parquet "$MOCHI_REPORT" outputs/office/mochi \
  --snowball "$SNOWBALL_REPORT"
uv run python -m experiments.post_training.festival.browser \
  --desk outputs/office/desk-fresh-v1.parquet --desk-results outputs/office/mochi-results.json
```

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
