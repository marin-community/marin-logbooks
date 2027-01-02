# Where do selective updates occur naturally?

The strongest labels come from the interpreter. The weakest link is usually
the mapping between its inputs and human intent. This [pilot](notebook.md)
separates those two problems.

## What the literature motivates

[Entity Tracking](https://arxiv.org/abs/2305.02363) varies entities and
operation length in text. [Code Pretraining](https://arxiv.org/abs/2405.21068)
compares models before and after additional code exposure and finds gains on
tracking. Neither identifies CSS or rollback examples as the causal ingredient.
[NExT](https://arxiv.org/abs/2404.14662) motivates interleaving execution
information with real code. [IH-Challenge](https://arxiv.org/abs/2603.10521)
highlights confounding by refusal and ordinary instruction failures. Here a
selective response must produce the complete post-edit artifact.
[Who Asks, Who Answers](https://arxiv.org/abs/2611.01909) suggests separating
the distance to a retrieved binding from the work of choosing the active one.
Vary the checkpoint position at fixed length, then length at fixed checkpoint.
The pilot has no evidence for any architecture.

## Candidate inventory

| Source | What could supply targets | Decision and failure mode |
|---|---|---|
| Component libraries | Execute original class bundles in [Bootstrap](https://github.com/twbs/bootstrap/tree/v5.3.3) and [Bulma](https://github.com/jgthms/bulma/tree/1.0.2). | Ran both. Fragments admit dense interventions. Whole stylesheets preserve interactions, but many tags share rules. |
| [Web Platform Tests](https://web-platform-tests.org/) | Assertions, references and expectation changes exercise the cascade. | Keep separate for interpreter calibration. Respect [license exceptions](https://github.com/web-platform-tests/wpt/blob/master/LICENSE.md), exclude test scripts and browser benchmark examples from training. |
| Repository HTML, crawls, component stories | Mine paired markup and CSS by snapshot and dependency graph. [The Stack v2](https://huggingface.co/datasets/bigcode/the-stack-v2) supplies discovery metadata. | Check each license, attribution, opt-outs, vendoring and ancestry. A public crawl gives no blanket reuse grant. Avoid whole-site scripts and imported assets. |
| Lexical scope, closures, exceptions, resource lifetimes | Parse alpha-equivalent bindings. Look for assertions inside and after [mock scopes](https://docs.python.org/3/library/unittest.mock.html), fixtures and environment patches. | Static screen only. Identical names can refer to different objects. Next extract a literal-only subset with a bounded interpreter. Never import test modules. |
| Transactions and stateful APIs | Pair real event histories with [savepoints](https://www.sqlite.org/lang_savepoint.html). Test release, rollback, commit and failure paths. | Ran two versions. The SQL is generated. Actual commit checks show which files changed but cannot establish why. |
| [Git configuration](https://git-scm.com/docs/git-config), [ignore files](https://git-scm.com/docs/gitignore) | Query scoped settings with origin and scope or flip observed path exceptions. | Ran ignore templates. Literal shortcuts dominate. For configuration, isolate home, forbid includes and hooks, distinguish single-valued from accumulated keys. |
| Build settings, [Kustomize](https://kubernetes.io/docs/tasks/manage-kubernetes-objects/kustomization/), Helm, Terraform, Ansible, app configuration | Compare rendered artifacts with and without overlays. Use pinned offline engines and schema-specific merge semantics. | Promising for compound withdrawal. Restrict to pure data patches. Reject plugins, external providers, arbitrary templates, secrets and network lookups. |
| Package resolution, spreadsheets, ACLs | Recompute a locked graph against a fixed registry snapshot, evaluate a nonvolatile formula DAG, or enumerate allow/deny queries in a local policy interpreter. | Strong next targets for dependency depth. Exclude install scripts, macros, volatile functions and real access records. An observed lockfile may admit other solutions. |
| Reviews and patches | [CROP](https://crop-repo.github.io/) links 50,959 reviews and 144,906 revisions across 11 systems. [ARIES](https://aclanthology.org/2024.acl-long.377/) links scientific feedback and edits. | Observed alignments. [ARIES terms](https://github.com/allenai/aries#license) separate database and code licenses. Keep expert test edits out. Feedback can be declined or only partially implemented. |
| Collaborative documents, tracked edits, issues, conversations | Match an edit to a unique span and reapply the patch. [Wikimedia dumps](https://meta.wikimedia.org/wiki/Dump) offer revision data. | A patch verifies text differences. Concurrent authors, implicit intent, privacy, deleted text and attribution make instruction labels uncertain. Require explicit acceptance and blinded human agreement before use. |
| Legislation | [EUR-Lex consolidations](https://eur-lex.europa.eu/collection/eu-law/consleg.html?locale=en) allow dated clause comparisons. | Restrict to mechanical substitutions with a single effective date. Exceptions, delayed commencement and cross-references prevent treating consolidated text as a unique authority label. |
| Games, workflow logs, ledgers and scheduling | Replay events from a specified starting state. [Chess as a Testbed](https://arxiv.org/abs/2102.13249) and [Chess-World-Model](https://arxiv.org/abs/2605.30100) motivate measuring exact state separately from move quality. | Ran public game prefixes. Prefer public event fixtures for money or calendar data. Time zones, corrections, concurrency and private fields complicate audit. |

No benchmark rows or review text entered the exports. Public games and
repositories can recur in other corpora. Keep the pilot out of external
benchmark comparisons until their owners can check overlap by source digest.
For a prose extension, sample independently edited requests, label each clause
as accepted, rejected or unresolved with two readers, and verify resulting
artifacts mechanically. Estimate acceptance and disagreement before scaling.
