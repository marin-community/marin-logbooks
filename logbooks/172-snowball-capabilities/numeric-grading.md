# Numeric transfer check

Protocol locked on 2026-12-23 UTC before seeing any model reply from the transfer panel. The original flexible metric and strict numeric metric were already selected and their names known. This audit adjudicates whether they support an interpretation as correct answers. The training study uses a distinct exact-reply reward.

## Common evidence

Use the first visible reply from the Grug reasoning parser. Score only the content following the final end-of-reasoning marker if present. Do not use a separate reasoning field. An unclosed thought with no answer, absent text, an empty reply or a non-normal stop fails either task. Retain the full denominator including unsuccessful replies. Keep truncations separate from semantic errors. A transport failure is a missing observation that must be disclosed.

## Ordinary question

A passing answer states the correct final quantity from the reference, with a clear indication that it answers the requested question. Equivalent numerical forms, explanation, units and words that unambiguously express that quantity are acceptable. A final quantity may appear inline. Intermediate numbers, copied material, an unchosen list of alternatives, or a different explicit conclusion do not qualify. An answer with an unrelated later number can pass if the requested final quantity is unambiguous. A correct quantity assigned to the wrong object or incompatible units fails. Reasoning quality is outside this check.

## Bare answer

The prompt adds “Return just the final numeric answer. Omit explanation, units and formatting.” A passing answer contains one signed or unsigned bare decimal scalar equal to the reference. Reject currency, labels, units, markup, prose, repeated answers or expressions left to evaluate.

## Decisions

D-whitespace. Ignore boundary whitespace in either condition because the visible message still gives a single answer. The stricter reading rejects any such whitespace in the bare condition.
D-separators. Treat thousands separators as formatting in the bare condition. The other reading accepts correctly grouped digits.
D-notation. Accept leading zeros, unary plus and equivalent decimals in the bare condition. Treat fractions and exponent notation as expressions outside the simple decimal format. The other reading accepts any unambiguous conventional numeric notation.
D-contradiction. A clear correction supersedes a prior wrong number. Two unresolved conflicting conclusions fail. Another reading always takes the last number.

## Decision rule

Use the existing metrics as descriptive proxies. If a blinded sample or a counterexample shows false positives, separate measured numeric extraction from answer correctness and manually review the cases that drive any claimed training improvement. Do not recommend a proxy for autonomous selection unless the two-sided adjusted 95% upper error bound is below 2% for that use. Report any discrepancy with the preselected proxy alongside the original result.
