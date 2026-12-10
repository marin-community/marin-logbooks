# Fixed-cohort Snowball makespan on H100

The fixed cohort contains 128 trace instances and 2,864 turns. It repeats the
eight root traces 16 times and assigns each instance a unique cache namespace.
The runner preserves recorded turn, spawn, and join dependencies. Each engine
must return exactly 1,531,264 output tokens and match the input and output
token counts for every turn. This is a replay of recorded inputs with no
agent think time. Makespan starts at cohort release and ends at the final
completion. Model load and warmup run before cohort release.

## Dec 9, 2026 paired control

The historical native engine ran two EP4 replicas on one eight-H100 host.
Compiled vLLM ran DP8 with expert parallelism on the same host. Native
completed in 1,323.489 seconds and vLLM in 828.403 seconds. Both arms matched
cohort SHA-256
`a32d56e827cc41c35e1c485eb7ed70f234ceb18417fec5726596455bbe80bb6b`.
Native hash routing assigned 626,521 and 904,743 output tokens to the two
replicas. Their last completions were at 1,007.65 and 1,323.49 seconds.
Parity on this cohort is 828.4 seconds. A 20% shorter makespan is 662.7 seconds.

The launch uses the serving code from [Marin `15bc5e751c`](https://github.com/marin-community/marin/commit/15bc5e751c75f41743b15ec8c99597f077fc9d26),
the [Snowball v0.1 weight and tokenizer snapshot](https://huggingface.co/open-athena/Marin-Snowball-67B-A2B-v0.1/tree/adc0078a19a4383bc998fcdb43867b3360baf5f3),
and the vLLM GPU release `marin-vllm-gpu-20260924-01911be34fac`. vLLM used
compilation and CUDA graphs, 8,192 scheduled tokens per batch, and 16
sequences per data-parallel rank. The frozen archive checksum is
`16b554c33632fe702852ccc2d4382f34733fad3fae394179b3e0932eec0b13f2`.
The [workload receipt](workload.json) documents how it was produced.

## Replica balance control

Run native with the same serving code, requests, concurrency, and hardware
class. Assign even-numbered copies to replica zero and odd-numbered copies
to replica one. This gives each replica 64 root trace instances, 1,432
turns, and 765,632 output tokens. It tests the effect of known balance
on the repeated trace cohort. Production routing has to estimate future
work from the live requests and cache state.

Copy the three runner files in this notebook directory into
`experiments/evaluation/knotmeter/cohort/` in the pinned Marin checkout.
Run the launcher on one Iris host with 8 H100 GPUs, 32 CPUs, 600 GB of RAM,
and 320 GB of disk. Provide the checksum-verified archive as a local job
bundle file. The output is a JSON receipt with a replica index for each
completed request.

```bash
bash experiments/evaluation/knotmeter/cohort/launch_h100_cohort.sh \
    hf://open-athena/Marin-Snowball-67B-A2B-v0.1@adc0078a19a4383bc998fcdb43867b3360baf5f3 \
    path/to/workload.tar.zst 16 128 --arms native --routing striped
```
