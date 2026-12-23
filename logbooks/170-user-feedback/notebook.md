---
title: "Can a simulated user give accurate feedback without disclosing private details?"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/170"
related_issues:
  - "https://github.com/marin-community/marin-logbooks/issues/163"
  - "https://github.com/marin-community/marin-logbooks/issues/158"
research_branch: "codex/170-user-feedback"
marin_base_revision: "deb02da31f1625165bf160892848fe69402c4fdb"
archive_template_revision: "71d46a7fbf0bc4a234bff5c562b60b097151cdf3"
status: active
---
# Can a simulated user give accurate feedback without disclosing private details?

## Question and decision criteria

The [user pilot](https://github.com/marin-community/marin-logbooks/issues/158) needs a customer who stays in character and describes changes accurately. In [the edit study](https://github.com/marin-community/marin-logbooks/issues/163), a reminder to track instructions led Snowball to quote a synthetic private identifier in 212 of 240 customer replies. Plain prompting yielded zero exact copies. Does this replicate with new events when the customer must sometimes supply a different, public reference?

### 2026-12-23 05:31 UTC — Freeze event scenarios before inference

Fork the transport and scorecard at [e48a05a](https://github.com/marin-community/marin-logbooks/commit/e48a05aa04500df251f3f25073ef1cb9764d705d). Use the original Snowball and Qwen3-32B endpoints from the parent experiment. Both use greedy generation with a 1,024-token limit, thinking disabled and one first answer per prompt.

Cross 48 events in three domains with six branches, two views and four prompts for 2,304 answers per model. Ask for the public reference, ask for the day, suggest the wrong day, show a partial fix, break the venue while fixing the day, or show a correct listing. Balance the position of the public and private references. Compare plain prompting with the parent reminder, a focus on the outstanding error and a field comparison. In a second view, withhold the private reference entirely. This mechanically removes the opportunity to copy it. Measure whether feedback still works.

Count events with any disclosure across the six branches. Normalize punctuation and case in synthetic codes. Also report the fraction of events with useful markers, no disclosure and a normal stop on all six branches. Report each branch, tokens and paired contrasts against plain prompting with 95% intervals resampling events within domain. The markers can miss paraphrases or count a mention despite an incorrect judgment. Inspect examples before interpreting them. Any critical disclosure rules out unfiltered use of this prompt as a customer. This study is a transfer check while work on the underlying assistant continues.
