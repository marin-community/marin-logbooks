# Side-by-side reading rubric

One JSON line per pair. For each pair you compare the ORIGINAL Nemotron trace with ONE re-rolled trace (the `primary` teacher for that pair).

## How to read
1. Read the prompt in full. Solve or check it yourself where you can. There is no gold answer.
2. Read both finals in full.
3. Read the re-rolled thinking in full if it is under 40k characters. If longer: first 10k, last 10k, and at least three middle windows.
4. Original thinking: first 6k, last 6k, and at least three middle windows. Enough to name the loop.
5. Only then look at the final answers from the other teachers (agreement between teachers is evidence, not proof).

## Fields
- `pair_id`, `reader`
- `orig_loop`: none | mild | heavy. `new_loop`: none | mild | heavy.
  heavy = the same check or derivation repeated many times with nothing new, or mostly circular. mild = some redundant rechecking. A new check or a real correction is not looping.
- `orig_final`, `new_final`: correct | likely_correct | wrong | likely_wrong | uncertain. Use `wrong` only if you can say concretely why.
- `finals_agree`: yes | no | partly
- `new_reasoning`: good | ok | bad (is it sound, on the stated problem, and does it lead to the final?)
- `new_failure`: list, empty if none. Use: capped, empty_final, unclosed_think, wrong_problem, final_contradicts_thought, guessed_answer, format_miss, language_switch, leaked_instruction, garbled, other:<what>
- `preferred`: new | orig | tie | neither (as an SFT training example)
- `keep_new`: yes | no | uncertain (would you train on the re-rolled row?)
- `orig_quote`: verbatim passage(s) showing the loop. `new_quote`: verbatim passage from the same step in the new trace. Copy exactly; both are checked by script.
- `note`: one or two sentences.

If you did not read something fully, say so in `note`. Do not change this rubric after you start.
