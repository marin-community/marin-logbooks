# Mochiko context launch manifest

This index covers 543 of 543 scripted attempts. Monitoring states through 2026-12-23 10:49 UTC include 10 failed, 10 killed, 7 running, 516 succeeded. Each job ID identifies a separate launch, including failed attempts and retries. The machine columns describe requested capacity. A coordinator can fail before its workers start.

## Replay conventions

Use the source commit in the marin-community/marin-logbooks repository and its locked workspace dependencies. The following templates reproduce the worker or coordinator arguments. Substitute the table values and the flags identified by F. A dash omits the corresponding argument.

```text
T  python -m logbooks.169-mochiko-context.train --version 2026.12.23 --size SIZE FLAGS --run
P  python -m logbooks.169-mochiko-context.pool_audit --size SIZE FLAGS --corpus 16k-2ed8f9a0.jsonl.gz 65k-0e41b287.jsonl.gz holdout16k-c9e353ec.jsonl.gz holdout65k-11bd92f4.jsonl.gz agent65k-78e9d7bf.jsonl.gz package16k-0e319815.jsonl.gz package65k-a0a5bc20.jsonl.gz
A  python -m logbooks.169-mochiko-context.train --version 2026.12.23 --size SIZE FLAGS
M  python -m logbooks.169-mochiko-context.measure --corpus PANEL --size SIZE --stage STAGE --out JOB.jsonl FLAGS
C  python -m logbooks.169-mochiko-context.mrcr_choice score --corpus PANEL --size SIZE --stage STAGE --out JOB.jsonl FLAGS
```

For a K/STEP entry, append `--checkpoint ROOT/grug/RUN/2026.12.23/checkpoints/step-STEP`. RUN comes from the artifact table and ROOT is the regional storage root. Other native evaluations resolve the final Mochiko checkpoint at the indicated size and stage using version `2026.12.11`. Qwen uses the pinned base weights below. The output basename always follows the job ID.

Training starts from the final 4K checkpoint for 16K, or the final 16K checkpoint for 65K. The --from-16k flags select the matching 16K pilot. Use the Harrier sample `grug/mochiko/harrier-d2048-sample/2026.12.15` for the sampled pilots. The initial train1 attempt requested the original store. The global batch is 4,194,304 tokens per update. CP is the context-parallel degree. The notebook records the data construction commands and failure diagnoses.

## Source commits

| Snapshot | Commit |
| --- | --- |
| eval1 | `26a2899f32c4c7b06b217f4056f46cd443e7ed39` |
| eval10 | `e1c1d74e8bf089e380a4373d7892fadad3c8ad26` |
| eval11 | `7de7deb3b58882e6193edbb8b53ee640437f7a3e` |
| eval2 | `7667dac847cf1636596de2e5ce24c556af840a65` |
| eval3 | `2183dafe2cf4f0eb1d94ef4ab5c73c40f182be9f` |
| eval4 | `b65aba1f2f71c0690ac25fce95920d12de207146` |
| eval5 | `128da3cdfa342f527e182532ddc2ab3027f60971` |
| eval6 | `d80ba2c012e554eb105ee35795b50d959b9a1d3d` |
| eval7 | `dbc99f8d2748b089843c7b9b9abcfd5602abcf4e` |
| eval8 | `dbd1d61d917243c1170c35d0382cca645bbdd9a6` |
| eval9 | `1835e4e7175870192c85e9b8e84f6b6287feac02` |
| train1 | `7b7248c448244570de05bb706d5f9bd780fdff97` |
| train10 | `7de7deb3b58882e6193edbb8b53ee640437f7a3e` |
| train11 | `5f728a5ee85e3d10e3709a669b4b79e9b3f6d1b6` |
| train12 | `d1241db8ea44f4483d2b20870c82ff5ba93ae58e` |
| train13 | `66b6461ae8eb2c4bf955b2727b8823af58b851cb` |
| train14 | `a0b39c92c7ec7174fa2689702d70b4c0c11bd5f8` |
| train15 | `8c1bc86c6cc225814fa8fcfcc21a16c56dac5bae` |
| train17 | `f0ff6a1cc679e296dae814574cb81439830c70ef` |
| train2 | `372bfb3bfdff6e2691120acafc43bdda9406b327` |
| train4 | `6959018f849c207a1f74498c6dc6a5408fd4b092` |
| train5 | `d6f9d4d1ca1503e44b4d8c2c6886b7ce1879f3e2` |
| train6 | `5df31e1dafc67e189d51e86486a09a2c7798a3eb` |
| train7 | `62630376c2eec7db15e4a82c028027b341fffcae` |
| train8 | `2ead7642e8098ed1fa9eba625b3588d01e48367b` |

## Evaluation inputs

| ID | Panel basename | SHA-256 of decompressed JSONL |
| --- | --- | --- |
| D01 | `16k-2ed8f9a0.jsonl.gz` | `2ed8f9a04f6a055adeafe586a88df5c48ee513e25a4758282f0424a69138bb7e` |
| D02 | `65k-0e41b287.jsonl.gz` | `0e41b287efcad16403609c7b61e8a3c7766617ca598dc330aaedf709d8aa31af` |
| D03 | `agent65k-78e9d7bf.jsonl.gz` | `78e9d7bfcb1352f65120a99e3c2aee2579481965eed490a8198528af7cb5475a` |
| D04 | `choice16-d7aee53c.jsonl.gz` | `d7aee53cc98644be2479dbb43f9e3d7d5f8d7e21f3d89a0223214dc8dd35c0dd` |
| D05 | `choice65-3d35eccb.jsonl.gz` | `3d35eccb8c7f0ae595f51f4024538e3aab213fd095f03a0f97fd9950b7dc17af` |
| D06 | `holdout65k-11bd92f4.jsonl.gz` | `11bd92f413ac9fc6f8c8db24b3ca1971d5c4fcd9ffaf6c979dd960064ccd0909` |
| D07 | `longbooks262-v1-b66d08cb.jsonl.gz` | `b66d08cb50418f47747d99d40fb5782b42547de449bae97a071df47aa71b25f9` |
| D08 | `oracle16k-bdbfd7f8.jsonl.gz` | `bdbfd7f8c38d7dc91a2d15207a93225543c2259db7baf634f67e4c03d1731682` |
| D09 | `oracle262k-2c9f33d5.jsonl.gz` | `2c9f33d52985843faa7e21074193ab43f4ba723f398844c9b79835fdc344115c` |
| D10 | `oracle65k-530ffa48.jsonl.gz` | `530ffa48e5ebaf5d9563eb10df48ba0e3bd38c5ecd4bb93639b7b04330bda02e` |
| D11 | `reverse16-620933b8.jsonl.gz` | `620933b83c10e88ee90278c7c7034836dabf7ecc81e97b187276c5d6b7de43ac` |
| D12 | `reverse65-6919b8e7.jsonl.gz` | `6919b8e76163d4a0433a1b3cd099db2048ba703e24456cb357db8eadf8a25513` |
| D13 | `swap16-marin-2d0c5308.jsonl.gz` | `2d0c53083644ee39f1bba60e36f6c4b4a3e1c33c171ea47fd65a095ce491721f` |
| D14 | `swap16-qwen-81fdb28f.jsonl.gz` | `81fdb28f4b6266fc154f43b2c931d227f0118a58abf942910e2f6c459682890a` |
| D15 | `swap65k-marin-1ca4df03.jsonl.gz` | `1ca4df033f3f2fa7bf8c3cc2c89bb9dec07130dd680b310eab0cca17a9db5501` |
| D16 | `swap65k-qwen-63dfaa2c.jsonl.gz` | `63dfaa2c6c8a5285d0f31cb268285ca2242c4b4ee187300767829299a7f40938` |

| Qwen base checkpoint | Hugging Face revision |
| --- | --- |
| `Qwen/Qwen3.5-0.8B-Base` | `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68` |
| `Qwen/Qwen3.5-2B-Base` | `b1485b2fa6dfa1287294f269f5fb618e03d52d7c` |
| `Qwen/Qwen3.5-35B-A3B-Base` | `0f0813072d2358973511097385626f21fcb6d422` |
| `Qwen/Qwen3.5-9B-Base` | `68c46c4b3498877f3ef123c856ecfde50c39f404` |

## Resource profiles

Iris requests use `--no-wait --enable-extra-resources` and the stated workspace extra. The timeout is in seconds. T profiles describe the CPU coordinator. The training table lists its worker nodes × GPUs per node. M and C profiles describe the scoring process. The scoring batch defaults to 16,384 tokens. Qwen workers prepend `/tmp/cg-fla` to `PYTHONPATH` after installing the listed packages.

| ID | Region | Extra | CPUs | RAM | Disk | GPUs | Timeout | Runtime additions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R01 | us-east-02a | cpu | 14 | 80GB | 40GB | none | 5400 | `JAX_PLATFORMS=cpu`<br>`TOKENIZERS_PARALLELISM=false` |
| R02 | us-east-02a | cpu | 2 | 8GB | 32GB | none | 10800 | – |
| R03 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 14400 | – |
| R04 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 14400 | `XLA_FLAGS='--xla_gpu_shard_autotuning=false --xla_gpu_enable_latency_hiding_scheduler=false --xla_gpu_disable_async_collectives=ALLCOLLECTIVES'` |
| R05 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 14400 | `XLA_FLAGS=--xla_gpu_shard_autotuning=false` |
| R06 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 14400 | `XLA_FLAGS=--xla_gpu_shard_autotuning=false`<br>`CUDA_LAUNCH_BLOCKING=1` |
| R07 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 28800 | – |
| R08 | us-east-02a | cpu | 8 | 40GB | 40GB | none | 1800 | `JAX_PLATFORMS=cpu` |
| R09 | us-east-02a | gpu | 18 | 230GB | 210GB | H100x2 | 10800 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`TRITON_CACHE_DIR=/tmp/marin-triton-cache`<br>`TRITON_HOME=/tmp/cg-triton`<br>`uv pip install --target /tmp/cg-fla --no-deps accelerate==1.12.0 fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R10 | us-east-02a | gpu | 24 | 340GB | 128GB | H100x4 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R11 | us-east-02a | gpu | 8 | 154GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`TRITON_CACHE_DIR=/tmp/marin-triton-cache`<br>`TRITON_HOME=/tmp/cg-triton`<br>`uv pip install --target /tmp/cg-fla --no-deps fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R12 | us-east-02a | gpu | 8 | 180GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R13 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R14 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`TRITON_CACHE_DIR=/tmp/marin-triton-cache`<br>`TRITON_HOME=/tmp/cg-triton`<br>`uv pip install --target /tmp/cg-fla --no-deps fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R15 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`uv pip install --target /tmp/cg-fla --no-deps fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R16 | us-east-08a | cpu | 4 | 14GB | 40GB | none | 14400 | `XLA_FLAGS='--xla_gpu_shard_autotuning=false --xla_gpu_disable_async_collectives=ALLCOLLECTIVES --xla_gpu_experimental_parallel_collective_overlap_limit=1'` |
| R17 | us-east-08a | cpu | 4 | 14GB | 40GB | none | 14400 | `XLA_FLAGS=--xla_gpu_shard_autotuning=false` |
| R18 | us-east-08a | cpu | 4 | 14GB | 40GB | none | 28800 | `XLA_FLAGS=--xla_gpu_shard_autotuning=false` |

## Argument sets

| ID | FLAGS |
| --- | --- |
| F01 | `--batch-tokens 16384` |
| F02 | `--batch-tokens 16384 --sources book code lookup mrcr` |
| F03 | `--batch-tokens 16384 --token-losses --conditions 4k full --sources book code agent` |
| F04 | `--batch-tokens 32768` |
| F05 | `--batch-tokens 32768 --log-scale 8192 0.14 1` |
| F06 | `--batch-tokens 32768 --qk 1.30 --log-scale 4608 .20 1` |
| F07 | `--conditions 4k full --sources book code agent --context-scales 0 .25 .5 .75 .875 1 1.125 1.25 1.5 2` |
| F08 | `--conditions 4k full --sources book code agent --context-scales 0 .875 1` |
| F09 | `--conditions swapped` |
| F10 | `--conditions swapped --batch-tokens 32768` |
| F11 | `--conditions swapped --qk 1.48` |
| F12 | `--conditions swapped --qk 1.48 --batch-tokens 32768` |
| F13 | `--conditions swapped --sources book code` |
| F14 | `--log-scale 16384 .20 1 --sources book code lookup mrcr` |
| F15 | `--log-scale 16384 0.05 1 --sources book code lookup mrcr` |
| F16 | `--log-scale 16384 0.1 1 --sources book code lookup mrcr` |
| F17 | `--log-scale 16384 0.15 1 --sources book code lookup mrcr` |
| F18 | `--log-scale 16384 0.2 1` |
| F19 | `--log-scale 16384 0.2 1 --conditions swapped --sources book code` |
| F20 | `--log-scale 16384 0.2 1 --sources agent` |
| F21 | `--log-scale 16384 0.2 1 --sources book code lookup mrcr` |
| F22 | `--log-scale 16384 0.20 1` |
| F23 | `--log-scale 4608 0.05 1` |
| F24 | `--log-scale 4608 0.1 1` |
| F25 | `--log-scale 4608 0.10 1 --batch-tokens 32768` |
| F26 | `--log-scale 4608 0.2 1` |
| F27 | `--log-scale 4608 0.2 1 --batch-tokens 32768` |
| F28 | `--log-scale 4608 0.3 1` |
| F29 | `--log-scale 4608 0.3 1 --batch-tokens 32768` |
| F30 | `--log-scale 4608 0.40 1` |
| F31 | `--log-scale 65536 0.20 1` |
| F32 | `--log-scale 8192 0.14 1` |
| F33 | `--log-scale 8192 0.14 1 --batch-tokens 32768` |
| F34 | `--phase 16k --updates 1153 --at-update 8 --at-update 32 --at-update 128 --at-update 512 --at-update 1024 --long-weight 4 --wandb-mode offline --continue-after 256` |
| F35 | `--phase 16k --updates 2048 --at-update 8 --at-update 32 --at-update 128 --at-update 256 --at-update 512 --at-update 1024 --long-weight 16 --wandb-mode offline --accelerator GB200 --attention growing` |
| F36 | `--phase 16k --updates 2048 --at-update 8 --at-update 32 --at-update 128 --at-update 256 --at-update 512 --at-update 1024 --long-weight 4 --wandb-mode offline --accelerator GB200` |
| F37 | `--phase 16k --updates 256 --at-update 8 --at-update 16 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --mesh 4 1` |
| F38 | `--phase 16k --updates 256 --at-update 8 --at-update 16 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --mesh 4 1` |
| F39 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline` |
| F40 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --accelerator GB200` |
| F41 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --accelerator GB200 --mesh 4 1` |
| F42 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --mesh 4 1` |
| F43 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --mesh 4 4` |
| F44 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline` |
| F45 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --accelerator GB200` |
| F46 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 4 1` |
| F47 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --attention growing` |
| F48 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --attention growing --agent-weight 3 --code-weight 1.17` |
| F49 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --distant-factor 16` |
| F50 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --distant-factor 4` |
| F51 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --lr-multiplier 2` |
| F52 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --replay-fraction 0.02` |
| F53 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 4 --wandb-mode offline` |
| F54 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 64 --wandb-mode offline` |
| F55 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline` |
| F56 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --attention early --continue-after 128` |
| F57 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --attention growing` |
| F58 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 1 --wandb-mode offline --continue-after 128` |
| F59 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --continue-after 128 --attention growing` |
| F60 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --continue-after 128` |
| F61 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 96 --long-weight 16 --wandb-mode offline --mesh 4 1 --attention growing` |
| F62 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --mesh 4 1 --attention growing` |
| F63 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --mesh 4 1` |
| F64 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 1 --wandb-mode offline` |
| F65 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline` |
| F66 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --attention growing` |
| F67 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline` |
| F68 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention early` |
| F69 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing` |
| F70 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --tail-factor 3` |
| F71 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --tail-factor 3 --audit-tail-rows 128` |
| F72 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --mesh 4 1` |
| F73 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 64 --wandb-mode offline` |
| F74 | `--phase 65k --updates 184 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 4 --wandb-mode offline --from-16k 4 1153 --from-16k-continue-after 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 512 --from-16k-at-update 1024` |
| F75 | `--phase 65k --updates 184 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 4 --wandb-mode offline --from-16k 4 1153 --from-16k-continue-after 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 512 --from-16k-at-update 1024 --attention growing` |
| F76 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline` |
| F77 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --data-seed 169` |
| F78 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --data-seed 169 --attention growing` |
| F79 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 1 --wandb-mode offline --continue-after 128` |
| F80 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 16 --wandb-mode offline --continue-after 128 --attention growing` |
| F81 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 4 --wandb-mode offline --continue-after 128` |
| F82 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 4 --wandb-mode offline --continue-after 128 --attention growing` |
| F83 | `--qk 1.3 --log-scale 4608 .2 1` |
| F84 | `--qk 1.3 --log-scale 4608 .20 1` |
| F85 | `--qk 1.3 --log-scale 4608 .20 1 --token-losses` |
| F86 | `--qk 1.30 --log-scale 4608 .20 1` |
| F87 | `--qk 1.48` |
| F88 | `--qk 1.48 --batch-tokens 32768` |
| F89 | `--qk 1.48 --log-scale 16384 .2 1 --sources book code lookup mrcr` |
| F90 | `--qk 1.48 --log-scale 16384 .20 1 --conditions swapped --sources book code` |
| F91 | `--qk 1.48 --log-scale 5632 .113 1 --conditions swapped --sources book code` |
| F92 | `--qk 1.48 --log-scale 5632 .113 1 --sources agent` |
| F93 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr` |
| F94 | `--qk 1.66 --log-scale 32768 0.2025 1 --sources book code lookup mrcr` |
| F95 | `--sources agent` |
| F96 | `--sources book code lookup mrcr` |
| F97 | `--sources book code lookup mrcr --log-scale 16384 0.2 1` |
| F98 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .2 1` |
| F99 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1` |
| F100 | `--sources book code lookup mrcr --qk 1.48 --log-scale 5632 .113 1` |
| F101 | `--token-losses` |
| F102 | `--token-losses --conditions 4k full --sources book code agent` |
| F103 | `--token-losses --conditions 4k full --sources book code agent --batch-tokens 32768` |
| F104 | `--updates 128 --long-weight 4 --long-pool-min 262144` |
| F105 | `--updates 256 --at-update 32 --at-update 128` |

## Training artifacts

| ID | RUN |
| --- | --- |
| K01 | `cg169-d1024-16k-x1-256-f6559370` |
| K02 | `cg169-d1024-16k-x16-256-f49dfb37` |
| K03 | `cg169-d1024-16k-x16-256-growing-20bde503` |
| K04 | `cg169-d1024-16k-x4-256-951ae02a` |
| K05 | `cg169-d1024-65k-x1-1024-from128-dd50aa45` |
| K06 | `cg169-d1024-65k-x1-128-de778bdb` |
| K07 | `cg169-d1024-65k-x16-1024-bda4cc68` |
| K08 | `cg169-d1024-65k-x16-1024-growing-from128-0c8289fc` |
| K09 | `cg169-d1024-65k-x16-128-growing-98f75f67` |
| K10 | `cg169-d1024-65k-x4-1024-from128-024c8e0d` |
| K11 | `cg169-d1024-65k-x4-1024-growing-5c6482fa` |
| K12 | `cg169-d1024-65k-x4-128-54fd1d59` |
| K13 | `cg169-d1024-65k-x4-128-early-8e15024e` |
| K14 | `cg169-d1536-16k-x1-256-n4cp1-186af3c0` |
| K15 | `cg169-d1536-16k-x16-256-n4cp1-25f40583` |
| K16 | `cg169-d1536-65k-x4-128-n4cp1-4cd795a8` |
| K17 | `cg169-d2048-16k-x1-256-gb200-4b5203ca` |
| K18 | `cg169-d2048-16k-x16-2048-growing-gb200-990270aa` |
| K19 | `cg169-d2048-16k-x16-256-gb200-e20d4b0d` |
| K20 | `cg169-d2048-16k-x4-2048-gb200-486cb765` |
| K21 | `cg169-d512-16k-x1-256-f6559370` |
| K22 | `cg169-d512-16k-x16-256-distant16-3da4ce0c` |
| K23 | `cg169-d512-16k-x16-256-distant4-81f5ab19` |
| K24 | `cg169-d512-16k-x16-256-f49dfb37` |
| K25 | `cg169-d512-16k-x16-256-growing-20bde503` |
| K26 | `cg169-d512-16k-x16-256-growing-54b8d883` |
| K27 | `cg169-d512-16k-x16-256-lr2-31bbe88a` |
| K28 | `cg169-d512-16k-x16-256-replay0p02-3697b212` |
| K29 | `cg169-d512-16k-x4-1153-from256-4824810c` |
| K30 | `cg169-d512-16k-x4-256-951ae02a` |
| K31 | `cg169-d512-16k-x64-256-9bdbc3d5` |
| K32 | `cg169-d512-65k-x1-128-de778bdb` |
| K33 | `cg169-d512-65k-x16-128-0f9db6a4` |
| K34 | `cg169-d512-65k-x16-128-growing-98f75f67` |
| K35 | `cg169-d512-65k-x4-128-54fd1d59` |
| K36 | `cg169-d512-65k-x4-184-p1153-a5c2447e` |
| K37 | `cg169-d512-65k-x4-184-p1153-growing-ed0cdeae` |
| K38 | `cg169-d512-65k-x64-128-98bff48f` |
| K39 | `cg169-d768-16k-x1-256-f6559370` |
| K40 | `cg169-d768-16k-x16-256-f49dfb37` |
| K41 | `cg169-d768-16k-x16-256-growing-20bde503` |
| K42 | `cg169-d768-16k-x4-256-951ae02a` |
| K43 | `cg169-d768-65k-x1-128-de778bdb` |
| K44 | `cg169-d768-65k-x1-384-from128-77837f35` |
| K45 | `cg169-d768-65k-x16-128-growing-98f75f67` |
| K46 | `cg169-d768-65k-x16-384-76c8b9cb` |
| K47 | `cg169-d768-65k-x16-384-growing-from128-adf862dd` |
| K48 | `cg169-d768-65k-x4-128-54fd1d59` |
| K49 | `cg169-d768-65k-x4-128-early-8e15024e` |
| K50 | `cg169-d768-65k-x4-128-growing-d1f511ff` |
| K51 | `cg169-d768-65k-x4-128-growing-tail3-f2831894` |
| K52 | `cg169-d768-65k-x4-384-bd2fc568` |
| K53 | `cg169-d768-65k-x4-384-from128-82189c0f` |
| K54 | `cg169-d768-65k-x4-384-growing-7e3fe02f` |
| K55 | `cg169-d768-65k-x4-384-growing-from128-5e1ee3ab` |

## Training attempts

| Job | Snapshot | Profile | Workers | Size | Flags | Artifact | State |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cg169-tr1024-16-x1-a | train2 | R03 | 4×8 H100, CP1 | d1024 | F39 | K01 | succeeded |
| cg169-tr1024-16-x16-a | train2 | R03 | 4×8 H100, CP1 | d1024 | F44 | K02 | succeeded |
| cg169-tr1024-16-x16-grow-a | train7 | R03 | 4×8 H100, CP1 | d1024 | F47 | K03 | succeeded |
| cg169-tr1024-16-x4-a | train7 | R03 | 4×8 H100, CP1 | d1024 | F53 | K04 | succeeded |
| cg169-tr1024-65-x1-a | train4 | R03 | 1×8 H100, CP1 | d1024 | F64 | K06 | succeeded |
| cg169-tr1024-65-x1-to1024-a | train8 | R07 | 1×8 H100, CP1 | d1024 | F58 | K05 | succeeded |
| cg169-tr1024-65-x16-grow-a | train4 | R03 | 1×8 H100, CP1 | d1024 | F66 | K09 | succeeded |
| cg169-tr1024-65-x16-grow-to1024-a | train8 | R07 | 1×8 H100, CP1 | d1024 | F59 | K08 | succeeded |
| cg169-tr1024-65-x16-std-to1024-a | train10 | R03 | 1×8 H100, CP1 | d1024 | F55 | – | running |
| cg169-tr1024-65-x4-a | train7 | R03 | 1×8 H100, CP1 | d1024 | F67 | K12 | succeeded |
| cg169-tr1024-65-x4-early-a | train13 | R03 | 1×8 H100, CP1 | d1024 | F68 | K13 | succeeded |
| cg169-tr1024-65-x4-early-to1024-a | train14 | R03 | 1×8 H100, CP1 | d1024 | F56 | – | running |
| cg169-tr1024-65-x4-grow-to1024-a | train10 | R03 | 1×8 H100, CP1 | d1024 | F57 | – | running |
| cg169-tr1024-65-x4-to1024-a | train8 | R07 | 1×8 H100, CP1 | d1024 | F60 | K10 | succeeded |
| cg169-tr1536-16-x1-a | train2 | R03 | 8×8 H100, CP1 | d1536 | F39 | – | killed |
| cg169-tr1536-16-x1-b | train2 | R05 | 8×8 H100, CP1 | d1536 | F39 | – | killed |
| cg169-tr1536-16-x1-block-a | train7 | R06 | 4×8 H100, CP1 | d1536 | F37 | K14 | succeeded |
| cg169-tr1536-16-x1-c | train6 | R05 | 4×8 H100, CP1 | d1536 | F42 | – | killed |
| cg169-tr1536-16-x1-cp4-a | train7 | R05 | 4×8 H100, CP4 | d1536 | F43 | – | killed |
| cg169-tr1536-16-x1-d | train6 | R04 | 4×8 H100, CP1 | d1536 | F42 | – | killed |
| cg169-tr1536-16-x1-gb-a | train7 | R17 | 8×4 GB200, CP1 | d1536 | F41 | – | killed |
| cg169-tr1536-16-x16-block-a | train7 | R06 | 4×8 H100, CP1 | d1536 | F38 | K15 | succeeded |
| cg169-tr1536-16-x16-gb-a | train7 | R17 | 8×4 GB200, CP1 | d1536 | F46 | – | killed |
| cg169-tr1536-65-x16-grow-serial-cp1-b | train15 | R16 | 4×8 H100, CP1 | d1536 | F61 | – | running |
| cg169-tr1536-65-x16-grow-sync-cp1-a | train15 | R06 | 4×8 H100, CP1 | d1536 | F62 | – | killed |
| cg169-tr1536-65-x4-block-a | train7 | R06 | 4×8 H100, CP4 | d1536 | F67 | – | killed |
| cg169-tr1536-65-x4-cp1-a | train13 | R06 | 4×8 H100, CP1 | d1536 | F72 | – | killed |
| cg169-tr1536-65-x4-sync-cp1-a | train15 | R06 | 4×8 H100, CP1 | d1536 | F63 | K16 | succeeded |
| cg169-tr2048-16-x1-gb-a | train7 | R17 | 16×4 GB200, CP1 | d2048 | F40 | K17 | succeeded |
| cg169-tr2048-16-x16-gb-a | train7 | R17 | 16×4 GB200, CP1 | d2048 | F45 | K19 | succeeded |
| cg169-tr2048-16-x16-grow-to2048-gb-a | train8 | R18 | 16×4 GB200, CP1 | d2048 | F35 | – | running |
| cg169-tr2048-16-x4-to2048-gb-a | train8 | R18 | 16×4 GB200, CP1 | d2048 | F36 | K20 | succeeded |
| cg169-tr512-16-x1-a | train2 | R03 | 1×8 H100, CP1 | d512 | F39 | K21 | succeeded |
| cg169-tr512-16-x16-a | train2 | R03 | 1×8 H100, CP1 | d512 | F44 | K24 | succeeded |
| cg169-tr512-16-x16-agent-a | train7 | R03 | 1×8 H100, CP1 | d512 | F48 | K26 | succeeded |
| cg169-tr512-16-x16-dist16-a | train5 | R03 | 1×8 H100, CP1 | d512 | F49 | K22 | succeeded |
| cg169-tr512-16-x16-dist4-a | train5 | R03 | 1×8 H100, CP1 | d512 | F50 | K23 | succeeded |
| cg169-tr512-16-x16-grow-a | train4 | R03 | 1×8 H100, CP1 | d512 | F47 | K25 | succeeded |
| cg169-tr512-16-x16-lr2-a | train10 | R03 | 1×8 H100, CP1 | d512 | F51 | K27 | succeeded |
| cg169-tr512-16-x16-replay-a | train11 | R03 | 1×8 H100, CP1 | d512 | F52 | K28 | succeeded |
| cg169-tr512-16-x4-a | train4 | R03 | 1×8 H100, CP1 | d512 | F53 | K30 | succeeded |
| cg169-tr512-16-x4-to1153-a | train13 | R03 | 1×8 H100, CP1 | d512 | F34 | K29 | succeeded |
| cg169-tr512-16-x64-a | train4 | R03 | 1×8 H100, CP1 | d512 | F54 | K31 | succeeded |
| cg169-tr512-65-x1-a | train2 | R03 | 1×8 H100, CP1 | d512 | F64 | K32 | succeeded |
| cg169-tr512-65-x16-a | train2 | R03 | 1×8 H100, CP1 | d512 | F65 | K33 | succeeded |
| cg169-tr512-65-x16-grow-a | train4 | R03 | 1×8 H100, CP1 | d512 | F66 | K34 | succeeded |
| cg169-tr512-65-x4-a | train4 | R03 | 1×8 H100, CP1 | d512 | F67 | K35 | succeeded |
| cg169-tr512-65-x4-full-a | train14 | R03 | 1×8 H100, CP1 | d512 | F74 | K36 | succeeded |
| cg169-tr512-65-x4-grow-full-a | train14 | R03 | 1×8 H100, CP1 | d512 | F75 | K37 | succeeded |
| cg169-tr512-65-x64-a | train4 | R03 | 1×8 H100, CP1 | d512 | F73 | K38 | succeeded |
| cg169-tr512-base-a | train1 | R02 | 1×8 H100, CP1 | d512 | F105 | – | failed |
| cg169-tr768-16-x1-a | train2 | R03 | 2×8 H100, CP1 | d768 | F39 | K39 | succeeded |
| cg169-tr768-16-x16-a | train2 | R03 | 2×8 H100, CP1 | d768 | F44 | K40 | succeeded |
| cg169-tr768-16-x16-grow-a | train7 | R03 | 2×8 H100, CP1 | d768 | F47 | K41 | succeeded |
| cg169-tr768-16-x4-a | train7 | R03 | 2×8 H100, CP1 | d768 | F53 | K42 | succeeded |
| cg169-tr768-65-x1-a | train4 | R03 | 1×8 H100, CP1 | d768 | F64 | K43 | succeeded |
| cg169-tr768-65-x1-to384-a | train8 | R03 | 1×8 H100, CP1 | d768 | F79 | K44 | succeeded |
| cg169-tr768-65-x16-grow-a | train4 | R03 | 1×8 H100, CP1 | d768 | F66 | K45 | succeeded |
| cg169-tr768-65-x16-grow-to384-a | train8 | R03 | 1×8 H100, CP1 | d768 | F80 | K47 | succeeded |
| cg169-tr768-65-x16-to384-a | train10 | R03 | 1×8 H100, CP1 | d768 | F76 | K46 | succeeded |
| cg169-tr768-65-x4-a | train7 | R03 | 1×8 H100, CP1 | d768 | F67 | K48 | succeeded |
| cg169-tr768-65-x4-early-a | train13 | R03 | 1×8 H100, CP1 | d768 | F68 | K49 | succeeded |
| cg169-tr768-65-x4-grow-a | train7 | R03 | 1×8 H100, CP1 | d768 | F69 | K50 | succeeded |
| cg169-tr768-65-x4-grow-seed169-a | train12 | R03 | 1×8 H100, CP1 | d768 | F78 | K54 | succeeded |
| cg169-tr768-65-x4-grow-tail3-a | train12 | R03 | 1×8 H100, CP1 | d768 | F70 | K51 | succeeded |
| cg169-tr768-65-x4-grow-to384-a | train10 | R03 | 1×8 H100, CP1 | d768 | F82 | K55 | succeeded |
| cg169-tr768-65-x4-seed169-a | train12 | R03 | 1×8 H100, CP1 | d768 | F77 | K52 | succeeded |
| cg169-tr768-65-x4-to384-a | train8 | R03 | 1×8 H100, CP1 | d768 | F81 | K53 | succeeded |

## CPU checks

| Job | Snapshot | Profile | Cmd | Size | Flags | State |
| --- | --- | --- | --- | --- | --- | --- |
| cg169-audit-pool-d768-a | train17 | R01 | P | d768 | F104 | running |
| cg169-audit-tail-d768-a | train12 | R08 | A | d768 | F71 | succeeded |

## Evaluation attempts

| Job | Snapshot | Profile | Cmd | Panel | Size | Stage | Flags | K/STEP | State |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cg169-b262-d1536-262-a | eval8 | R12 | M | D07 | d1536 | ctx262k | – | – | succeeded |
| cg169-b262-d1536-65-a | eval8 | R12 | M | D07 | d1536 | ctx65k | – | – | succeeded |
| cg169-b262-d1536-65l200-a | eval8 | R12 | M | D07 | d1536 | ctx65k | F31 | – | succeeded |
| cg169-c16-d1536-16-a | eval8 | R12 | C | D04 | d1536 | ctx16k | – | – | succeeded |
| cg169-c16-d1536-262-a | eval8 | R12 | C | D04 | d1536 | ctx262k | – | – | succeeded |
| cg169-c16-d1536-4-a | eval8 | R12 | C | D04 | d1536 | ctx4k | – | – | succeeded |
| cg169-c16-d1536-65-a | eval8 | R12 | C | D04 | d1536 | ctx65k | – | – | succeeded |
| cg169-c16-q08-a | eval8 | R14 | C | D04 | 0.8B | qwen | – | – | succeeded |
| cg169-c16-q2b-a | eval8 | R14 | C | D04 | 2B | qwen | – | – | succeeded |
| cg169-c65-d1536-16-a | eval8 | R12 | C | D05 | d1536 | ctx16k | – | – | succeeded |
| cg169-c65-d1536-16l200-a | eval8 | R12 | C | D05 | d1536 | ctx16k | F22 | – | succeeded |
| cg169-c65-d1536-262-a | eval8 | R12 | C | D05 | d1536 | ctx262k | – | – | succeeded |
| cg169-c65-d1536-65-a | eval8 | R12 | C | D05 | d1536 | ctx65k | – | – | succeeded |
| cg169-c65-q08-a | eval8 | R14 | C | D05 | 0.8B | qwen | – | – | succeeded |
| cg169-c65-q2b-a | eval8 | R14 | C | D05 | 2B | qwen | – | – | succeeded |
| cg169-e16-d1024-16-a | eval1 | R13 | M | D01 | d1024 | ctx16k | – | – | failed |
| cg169-e16-d1024-16-b | eval2 | R13 | M | D01 | d1024 | ctx16k | F04 | – | succeeded |
| cg169-e16-d1024-262-a | eval1 | R13 | M | D01 | d1024 | ctx262k | – | – | failed |
| cg169-e16-d1024-262-b | eval2 | R13 | M | D01 | d1024 | ctx262k | F04 | – | succeeded |
| cg169-e16-d1024-4-a | eval1 | R13 | M | D01 | d1024 | ctx4k | – | – | failed |
| cg169-e16-d1024-4-b | eval2 | R13 | M | D01 | d1024 | ctx4k | F04 | – | succeeded |
| cg169-e16-d1024-4q148-a | eval1 | R13 | M | D01 | d1024 | ctx4k | F87 | – | failed |
| cg169-e16-d1024-4q148-b | eval2 | R13 | M | D01 | d1024 | ctx4k | F88 | – | succeeded |
| cg169-e16-d1024-65-a | eval1 | R13 | M | D01 | d1024 | ctx65k | – | – | failed |
| cg169-e16-d1024-65-b | eval2 | R13 | M | D01 | d1024 | ctx65k | F04 | – | succeeded |
| cg169-e16-d1536-16-a | eval5 | R12 | M | D01 | d1536 | ctx16k | F04 | – | succeeded |
| cg169-e16-d1536-262-a | eval5 | R12 | M | D01 | d1536 | ctx262k | F04 | – | succeeded |
| cg169-e16-d1536-4-a | eval3 | R12 | M | D01 | d1536 | ctx4k | F04 | – | succeeded |
| cg169-e16-d1536-4q148-a | eval3 | R12 | M | D01 | d1536 | ctx4k | F88 | – | succeeded |
| cg169-e16-d1536-65-a | eval5 | R12 | M | D01 | d1536 | ctx65k | F04 | – | succeeded |
| cg169-e16-d2048-4-a | eval3 | R10 | M | D01 | d2048 | ctx4k | – | – | succeeded |
| cg169-e16-d2048-4q148-a | eval6 | R10 | M | D01 | d2048 | ctx4k | F87 | – | succeeded |
| cg169-e16-d512-16-a | eval1 | R13 | M | D01 | d512 | ctx16k | – | – | succeeded |
| cg169-e16-d512-262-a | eval1 | R13 | M | D01 | d512 | ctx262k | – | – | succeeded |
| cg169-e16-d512-4-a | eval1 | R13 | M | D01 | d512 | ctx4k | – | – | succeeded |
| cg169-e16-d512-4q148-a | eval1 | R13 | M | D01 | d512 | ctx4k | F87 | – | succeeded |
| cg169-e16-d512-65-a | eval1 | R13 | M | D01 | d512 | ctx65k | – | – | succeeded |
| cg169-e16-d768-16-a | eval1 | R13 | M | D01 | d768 | ctx16k | – | – | succeeded |
| cg169-e16-d768-262-a | eval1 | R13 | M | D01 | d768 | ctx262k | – | – | succeeded |
| cg169-e16-d768-4-a | eval1 | R13 | M | D01 | d768 | ctx4k | – | – | succeeded |
| cg169-e16-d768-4q148-a | eval1 | R13 | M | D01 | d768 | ctx4k | F87 | – | succeeded |
| cg169-e16-d768-65-a | eval1 | R13 | M | D01 | d768 | ctx65k | – | – | succeeded |
| cg169-e16-q08-a | eval1 | R15 | M | D01 | 0.8B | qwen | – | – | failed |
| cg169-e16-q08-b | eval1 | R14 | M | D01 | 0.8B | qwen | – | – | failed |
| cg169-e16-q08-c | eval2 | R14 | M | D01 | 0.8B | qwen | – | – | succeeded |
| cg169-e16-q2b-a | eval2 | R11 | M | D01 | 2B | qwen | – | – | succeeded |
| cg169-e16-q35-a | eval7 | R09 | M | D01 | 35B-A3B | qwen | F01 | – | succeeded |
| cg169-e16-q9b-a | eval2 | R11 | M | D01 | 9B | qwen | – | – | succeeded |
| cg169-e65-d1024-16-a | eval4 | R13 | M | D02 | d1024 | ctx16k | F96 | – | succeeded |
| cg169-e65-d1024-262-a | eval4 | R13 | M | D02 | d1024 | ctx262k | F96 | – | succeeded |
| cg169-e65-d1024-4-a | eval4 | R13 | M | D02 | d1024 | ctx4k | F96 | – | succeeded |
| cg169-e65-d1024-65-a | eval4 | R13 | M | D02 | d1024 | ctx65k | F96 | – | succeeded |
| cg169-e65-d1536-16-a | eval5 | R12 | M | D02 | d1536 | ctx16k | F96 | – | succeeded |
| cg169-e65-d1536-262-a | eval5 | R12 | M | D02 | d1536 | ctx262k | F96 | – | succeeded |
| cg169-e65-d1536-4-a | eval4 | R12 | M | D02 | d1536 | ctx4k | F96 | – | succeeded |
| cg169-e65-d1536-65-a | eval5 | R12 | M | D02 | d1536 | ctx65k | F96 | – | succeeded |
| cg169-e65-d2048-4-a | eval4 | R10 | M | D02 | d2048 | ctx4k | F96 | – | succeeded |
| cg169-e65-d512-16-a | eval2 | R13 | M | D02 | d512 | ctx16k | F96 | – | succeeded |
| cg169-e65-d512-262-a | eval2 | R13 | M | D02 | d512 | ctx262k | F96 | – | succeeded |
| cg169-e65-d512-4-a | eval2 | R13 | M | D02 | d512 | ctx4k | F96 | – | succeeded |
| cg169-e65-d512-65-a | eval2 | R13 | M | D02 | d512 | ctx65k | F96 | – | succeeded |
| cg169-e65-d768-16-a | eval2 | R13 | M | D02 | d768 | ctx16k | F96 | – | succeeded |
| cg169-e65-d768-262-a | eval2 | R13 | M | D02 | d768 | ctx262k | F96 | – | succeeded |
| cg169-e65-d768-4-a | eval2 | R13 | M | D02 | d768 | ctx4k | F96 | – | succeeded |
| cg169-e65-d768-65-a | eval2 | R13 | M | D02 | d768 | ctx65k | F96 | – | succeeded |
| cg169-e65-q08-a | eval2 | R14 | M | D02 | 0.8B | qwen | F96 | – | failed |
| cg169-e65-q08-b | eval5 | R14 | M | D02 | 0.8B | qwen | F96 | – | succeeded |
| cg169-e65-q2b-a | eval2 | R14 | M | D02 | 2B | qwen | F96 | – | failed |
| cg169-e65-q2b-b | eval5 | R14 | M | D02 | 2B | qwen | F96 | – | succeeded |
| cg169-e65-q35-a | eval11 | R09 | M | D02 | 35B-A3B | qwen | F02 | – | succeeded |
| cg169-eB262-q2b-a | eval8 | R14 | M | D07 | 2B | qwen | – | – | succeeded |
| cg169-eH65-q08-a | eval6 | R14 | M | D06 | 0.8B | qwen | – | – | succeeded |
| cg169-eH65-q2b-a | eval6 | R14 | M | D06 | 2B | qwen | – | – | succeeded |
| cg169-ea65-d1024-16-a | eval5 | R13 | M | D03 | d1024 | ctx16k | – | – | succeeded |
| cg169-ea65-d1024-262-a | eval5 | R13 | M | D03 | d1024 | ctx262k | – | – | succeeded |
| cg169-ea65-d1024-4-a | eval5 | R13 | M | D03 | d1024 | ctx4k | – | – | succeeded |
| cg169-ea65-d1024-65-a | eval5 | R13 | M | D03 | d1024 | ctx65k | – | – | succeeded |
| cg169-ea65-d1536-16-a | eval5 | R12 | M | D03 | d1536 | ctx16k | – | – | succeeded |
| cg169-ea65-d1536-262-a | eval5 | R12 | M | D03 | d1536 | ctx262k | – | – | succeeded |
| cg169-ea65-d1536-4-a | eval5 | R12 | M | D03 | d1536 | ctx4k | – | – | succeeded |
| cg169-ea65-d1536-65-a | eval5 | R12 | M | D03 | d1536 | ctx65k | – | – | succeeded |
| cg169-ea65-d512-16-a | eval5 | R13 | M | D03 | d512 | ctx16k | – | – | succeeded |
| cg169-ea65-d512-262-a | eval5 | R13 | M | D03 | d512 | ctx262k | – | – | succeeded |
| cg169-ea65-d512-4-a | eval5 | R13 | M | D03 | d512 | ctx4k | – | – | succeeded |
| cg169-ea65-d512-65-a | eval5 | R13 | M | D03 | d512 | ctx65k | – | – | succeeded |
| cg169-ea65-d768-16-a | eval5 | R13 | M | D03 | d768 | ctx16k | – | – | succeeded |
| cg169-ea65-d768-262-a | eval5 | R13 | M | D03 | d768 | ctx262k | – | – | succeeded |
| cg169-ea65-d768-4-a | eval5 | R13 | M | D03 | d768 | ctx4k | – | – | succeeded |
| cg169-ea65-d768-65-a | eval5 | R13 | M | D03 | d768 | ctx65k | – | – | succeeded |
| cg169-ea65-q08-a | eval5 | R14 | M | D03 | 0.8B | qwen | – | – | succeeded |
| cg169-ea65-q2b-a | eval5 | R14 | M | D03 | 2B | qwen | – | – | succeeded |
| cg169-h65-d1536-16-a | eval6 | R12 | M | D06 | d1536 | ctx16k | – | – | succeeded |
| cg169-h65-d1536-16l200-a | eval6 | R12 | M | D06 | d1536 | ctx16k | F18 | – | succeeded |
| cg169-h65-d1536-65-a | eval6 | R12 | M | D06 | d1536 | ctx65k | – | – | succeeded |
| cg169-l16-d1024-16f4608a100-a | eval6 | R12 | M | D01 | d1024 | ctx16k | F25 | – | succeeded |
| cg169-l16-d1024-16x16-u256-a | eval11 | R13 | M | D01 | d1024 | ctx16k | F07 | K02/30808 | succeeded |
| cg169-l16-d1024-4f4608a200-a | eval6 | R13 | M | D01 | d1024 | ctx4k | F27 | – | succeeded |
| cg169-l16-d1024-4f4608a300-a | eval6 | R13 | M | D01 | d1024 | ctx4k | F29 | – | succeeded |
| cg169-l16-d1536-16f4608a100-a | eval6 | R12 | M | D01 | d1536 | ctx16k | F25 | – | succeeded |
| cg169-l16-d1536-16f8192a140-a | eval8 | R12 | M | D01 | d1536 | ctx16k | F05 | – | succeeded |
| cg169-l16-d1536-4f4608a200-a | eval6 | R12 | M | D01 | d1536 | ctx4k | F27 | – | succeeded |
| cg169-l16-d1536-4f4608a300-a | eval6 | R12 | M | D01 | d1536 | ctx4k | F29 | – | succeeded |
| cg169-l16-d2048-16x16-u256-a | eval11 | R10 | M | D01 | d2048 | ctx16k | F08 | K19/221044 | succeeded |
| cg169-l16-d2048-4f4608a200-a | eval6 | R10 | M | D01 | d2048 | ctx4k | F26 | – | succeeded |
| cg169-l16-d2048-4f4608a300-a | eval6 | R10 | M | D01 | d2048 | ctx4k | F28 | – | succeeded |
| cg169-l16-d2048-4f4608a400-a | eval8 | R10 | M | D01 | d2048 | ctx4k | F30 | – | succeeded |
| cg169-l16-d512-16f4608a100-a | eval6 | R13 | M | D01 | d512 | ctx16k | F24 | – | succeeded |
| cg169-l16-d512-16f4608a200-a | eval6 | R13 | M | D01 | d512 | ctx16k | F26 | – | succeeded |
| cg169-l16-d512-16f4608a50-a | eval6 | R13 | M | D01 | d512 | ctx16k | F23 | – | succeeded |
| cg169-l16-d512-16x16-u256-a | eval11 | R13 | M | D01 | d512 | ctx16k | F07 | K24/4186 | succeeded |
| cg169-l16-d512-4f4608a100-a | eval6 | R13 | M | D01 | d512 | ctx4k | F24 | – | succeeded |
| cg169-l16-d512-4f4608a200-a | eval6 | R13 | M | D01 | d512 | ctx4k | F26 | – | succeeded |
| cg169-l16-d512-4f4608a50-a | eval6 | R13 | M | D01 | d512 | ctx4k | F23 | – | succeeded |
| cg169-l16-d768-16f4608a100-a | eval6 | R13 | M | D01 | d768 | ctx16k | F24 | – | succeeded |
| cg169-l16-d768-16f4608a200-a | eval6 | R13 | M | D01 | d768 | ctx16k | F26 | – | succeeded |
| cg169-l16-d768-4f4608a100-a | eval6 | R13 | M | D01 | d768 | ctx4k | F24 | – | succeeded |
| cg169-l16-d768-4f4608a200-a | eval6 | R13 | M | D01 | d768 | ctx4k | F26 | – | succeeded |
| cg169-l65-d1024-16f16384a200-a | eval6 | R13 | M | D02 | d1024 | ctx16k | F14 | – | succeeded |
| cg169-l65-d1536-16f16384a100-a | eval6 | R12 | M | D02 | d1536 | ctx16k | F16 | – | succeeded |
| cg169-l65-d1536-16f16384a150-a | eval6 | R12 | M | D02 | d1536 | ctx16k | F17 | – | succeeded |
| cg169-l65-d1536-16f16384a200-a | eval6 | R12 | M | D02 | d1536 | ctx16k | F21 | – | succeeded |
| cg169-l65-d1536-16f16384a50-a | eval6 | R12 | M | D02 | d1536 | ctx16k | F15 | – | succeeded |
| cg169-l65-d2048-16x4-u2048-a0-a | eval11 | R10 | M | D02 | d2048 | ctx16k | F96 | K20/222836 | succeeded |
| cg169-l65-d2048-16x4-u2048-a20-a | eval11 | R10 | M | D02 | d2048 | ctx16k | F97 | K20/222836 | succeeded |
| cg169-l65-d2048-16x4-u256-a0-a | eval11 | R10 | M | D02 | d2048 | ctx16k | F96 | K20/221044 | succeeded |
| cg169-l65-d2048-16x4-u256-a20-a | eval11 | R10 | M | D02 | d2048 | ctx16k | F97 | K20/221044 | succeeded |
| cg169-l65-d512-16f16384a200-a | eval6 | R13 | M | D02 | d512 | ctx16k | F14 | – | succeeded |
| cg169-l65-d768-16f16384a200-a | eval6 | R13 | M | D02 | d768 | ctx16k | F14 | – | succeeded |
| cg169-la65-d1536-16f16384a200-a | eval6 | R12 | M | D03 | d1536 | ctx16k | F22 | – | succeeded |
| cg169-o16-d1536-16-a | eval6 | R12 | M | D08 | d1536 | ctx16k | F04 | – | succeeded |
| cg169-o16-d1536-4-a | eval6 | R12 | M | D08 | d1536 | ctx4k | F04 | – | succeeded |
| cg169-o16-d2048-16x4-u2048-a | eval11 | R10 | M | D08 | d2048 | ctx16k | – | K20/222836 | succeeded |
| cg169-o16-q08-a | eval6 | R14 | M | D08 | 0.8B | qwen | – | – | succeeded |
| cg169-o16-q2b-a | eval6 | R14 | M | D08 | 2B | qwen | – | – | succeeded |
| cg169-o262-d1536-262-a | eval6 | R12 | M | D09 | d1536 | ctx262k | – | – | succeeded |
| cg169-o262-d1536-65-a | eval6 | R12 | M | D09 | d1536 | ctx65k | – | – | succeeded |
| cg169-o262-d1536-65l200-a | eval6 | R12 | M | D09 | d1536 | ctx65k | F31 | – | succeeded |
| cg169-o65-d1536-16-a | eval6 | R12 | M | D10 | d1536 | ctx16k | – | – | succeeded |
| cg169-o65-d1536-16l200-a | eval6 | R12 | M | D10 | d1536 | ctx16k | F18 | – | succeeded |
| cg169-o65-d1536-262-a | eval6 | R12 | M | D10 | d1536 | ctx262k | – | – | succeeded |
| cg169-o65-d1536-4-a | eval6 | R12 | M | D10 | d1536 | ctx4k | – | – | succeeded |
| cg169-o65-d1536-65-a | eval6 | R12 | M | D10 | d1536 | ctx65k | – | – | succeeded |
| cg169-o65-q08-a | eval6 | R14 | M | D10 | 0.8B | qwen | – | – | succeeded |
| cg169-o65-q2b-a | eval6 | R14 | M | D10 | 2B | qwen | – | – | succeeded |
| cg169-p16-d1024-16x1-u128-a | eval4 | R13 | M | D01 | d1024 | ctx16k | F04 | K01/30680 | succeeded |
| cg169-p16-d1024-16x1-u256-a | eval4 | R13 | M | D01 | d1024 | ctx16k | F04 | K01/30808 | succeeded |
| cg169-p16-d1024-16x1-u32-a | eval4 | R13 | M | D01 | d1024 | ctx16k | F04 | K01/30584 | succeeded |
| cg169-p16-d1024-16x1-u8-a | eval4 | R13 | M | D01 | d1024 | ctx16k | F04 | K01/30560 | succeeded |
| cg169-p16-d1024-16x16-u128-a | eval4 | R13 | M | D01 | d1024 | ctx16k | F04 | K02/30680 | succeeded |
| cg169-p16-d1024-16x16-u256-a | eval4 | R13 | M | D01 | d1024 | ctx16k | F04 | K02/30808 | succeeded |
| cg169-p16-d1024-16x16-u32-a | eval4 | R13 | M | D01 | d1024 | ctx16k | F04 | K02/30584 | succeeded |
| cg169-p16-d1024-16x16-u8-a | eval4 | R13 | M | D01 | d1024 | ctx16k | F04 | K02/30560 | succeeded |
| cg169-p16-d1024-16x16g-u128-a | eval8 | R13 | M | D01 | d1024 | ctx16k | F06 | K03/30680 | succeeded |
| cg169-p16-d1024-16x16g-u256-a | eval8 | R13 | M | D01 | d1024 | ctx16k | F06 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16g-u32-a | eval8 | R13 | M | D01 | d1024 | ctx16k | F06 | K03/30584 | succeeded |
| cg169-p16-d1024-16x16g-u8-a | eval8 | R13 | M | D01 | d1024 | ctx16k | F06 | K03/30560 | succeeded |
| cg169-p16-d1024-16x16tail-u256-a | eval8 | R13 | M | D01 | d1024 | ctx16k | F33 | K02/30808 | succeeded |
| cg169-p16-d1024-16x4-u128-a | eval8 | R13 | M | D01 | d1024 | ctx16k | F04 | K04/30680 | succeeded |
| cg169-p16-d1024-16x4-u256-a | eval8 | R13 | M | D01 | d1024 | ctx16k | F04 | K04/30808 | succeeded |
| cg169-p16-d1024-16x4-u32-a | eval8 | R13 | M | D01 | d1024 | ctx16k | F04 | K04/30584 | succeeded |
| cg169-p16-d1024-16x4-u8-a | eval8 | R13 | M | D01 | d1024 | ctx16k | F04 | K04/30560 | succeeded |
| cg169-p16-d1536-16x1-u128-a | eval8 | R12 | M | D01 | d1536 | ctx16k | F04 | K14/90895 | succeeded |
| cg169-p16-d1536-16x1-u256-a | eval8 | R12 | M | D01 | d1536 | ctx16k | F04 | K14/91023 | succeeded |
| cg169-p16-d1536-16x1-u32-a | eval8 | R12 | M | D01 | d1536 | ctx16k | F04 | K14/90799 | succeeded |
| cg169-p16-d1536-16x1-u8-a | eval8 | R12 | M | D01 | d1536 | ctx16k | F04 | K14/90775 | succeeded |
| cg169-p16-d1536-16x16-u128-a | eval8 | R12 | M | D01 | d1536 | ctx16k | F04 | K15/90895 | succeeded |
| cg169-p16-d1536-16x16-u256-a | eval8 | R12 | M | D01 | d1536 | ctx16k | F04 | K15/91023 | succeeded |
| cg169-p16-d1536-16x16-u32-a | eval8 | R12 | M | D01 | d1536 | ctx16k | F04 | K15/90799 | succeeded |
| cg169-p16-d1536-16x16-u8-a | eval8 | R12 | M | D01 | d1536 | ctx16k | F04 | K15/90775 | succeeded |
| cg169-p16-d2048-16x1-u128-a | eval8 | R10 | M | D01 | d2048 | ctx16k | – | K17/220916 | succeeded |
| cg169-p16-d2048-16x1-u256-a | eval8 | R10 | M | D01 | d2048 | ctx16k | – | K17/221044 | succeeded |
| cg169-p16-d2048-16x1-u32-a | eval8 | R10 | M | D01 | d2048 | ctx16k | – | K17/220820 | succeeded |
| cg169-p16-d2048-16x1-u8-a | eval8 | R10 | M | D01 | d2048 | ctx16k | – | K17/220796 | succeeded |
| cg169-p16-d2048-16x16-u128-a | eval8 | R10 | M | D01 | d2048 | ctx16k | – | K19/220916 | succeeded |
| cg169-p16-d2048-16x16-u256-a | eval8 | R10 | M | D01 | d2048 | ctx16k | – | K19/221044 | succeeded |
| cg169-p16-d2048-16x16-u32-a | eval8 | R10 | M | D01 | d2048 | ctx16k | – | K19/220820 | succeeded |
| cg169-p16-d2048-16x16-u8-a | eval8 | R10 | M | D01 | d2048 | ctx16k | – | K19/220796 | succeeded |
| cg169-p16-d2048-16x16g-u128-a | eval11 | R10 | M | D01 | d2048 | ctx16k | F85 | K18/220916 | succeeded |
| cg169-p16-d2048-16x16g-u256-a | eval11 | R10 | M | D01 | d2048 | ctx16k | F85 | K18/221044 | succeeded |
| cg169-p16-d2048-16x16g-u32-a | eval11 | R10 | M | D01 | d2048 | ctx16k | F85 | K18/220820 | succeeded |
| cg169-p16-d2048-16x16g-u512-a | eval11 | R10 | M | D01 | d2048 | ctx16k | F85 | K18/221300 | succeeded |
| cg169-p16-d2048-16x16g-u8-a | eval11 | R10 | M | D01 | d2048 | ctx16k | F85 | K18/220796 | succeeded |
| cg169-p16-d2048-16x4-u1024-a | eval11 | R10 | M | D01 | d2048 | ctx16k | F101 | K20/221812 | succeeded |
| cg169-p16-d2048-16x4-u128-a | eval11 | R10 | M | D01 | d2048 | ctx16k | F101 | K20/220916 | succeeded |
| cg169-p16-d2048-16x4-u2048-a | eval11 | R10 | M | D01 | d2048 | ctx16k | F101 | K20/222836 | succeeded |
| cg169-p16-d2048-16x4-u256-a | eval11 | R10 | M | D01 | d2048 | ctx16k | F101 | K20/221044 | succeeded |
| cg169-p16-d2048-16x4-u32-a | eval8 | R10 | M | D01 | d2048 | ctx16k | – | K20/220820 | succeeded |
| cg169-p16-d2048-16x4-u512-a | eval11 | R10 | M | D01 | d2048 | ctx16k | F101 | K20/221300 | succeeded |
| cg169-p16-d2048-16x4-u8-a | eval8 | R10 | M | D01 | d2048 | ctx16k | – | K20/220796 | succeeded |
| cg169-p16-d512-16x1-u128-a | eval4 | R13 | M | D01 | d512 | ctx16k | F01 | K21/4058 | succeeded |
| cg169-p16-d512-16x1-u256-a | eval4 | R13 | M | D01 | d512 | ctx16k | F01 | K21/4186 | succeeded |
| cg169-p16-d512-16x1-u32-a | eval4 | R13 | M | D01 | d512 | ctx16k | F01 | K21/3962 | succeeded |
| cg169-p16-d512-16x1-u8-a | eval4 | R13 | M | D01 | d512 | ctx16k | F01 | K21/3938 | succeeded |
| cg169-p16-d512-16x16-u128-a | eval4 | R13 | M | D01 | d512 | ctx16k | F01 | K24/4058 | succeeded |
| cg169-p16-d512-16x16-u256-a | eval4 | R13 | M | D01 | d512 | ctx16k | F01 | K24/4186 | succeeded |
| cg169-p16-d512-16x16-u32-a | eval4 | R13 | M | D01 | d512 | ctx16k | F01 | K24/3962 | succeeded |
| cg169-p16-d512-16x16-u8-a | eval4 | R13 | M | D01 | d512 | ctx16k | F01 | K24/3938 | succeeded |
| cg169-p16-d512-16x16d16-u128-a | eval8 | R13 | M | D01 | d512 | ctx16k | – | K22/4058 | succeeded |
| cg169-p16-d512-16x16d16-u256-a | eval8 | R13 | M | D01 | d512 | ctx16k | – | K22/4186 | succeeded |
| cg169-p16-d512-16x16d16-u32-a | eval8 | R13 | M | D01 | d512 | ctx16k | – | K22/3962 | succeeded |
| cg169-p16-d512-16x16d16-u8-a | eval8 | R13 | M | D01 | d512 | ctx16k | – | K22/3938 | succeeded |
| cg169-p16-d512-16x16d4-u128-a | eval8 | R13 | M | D01 | d512 | ctx16k | – | K23/4058 | succeeded |
| cg169-p16-d512-16x16d4-u256-a | eval8 | R13 | M | D01 | d512 | ctx16k | – | K23/4186 | succeeded |
| cg169-p16-d512-16x16d4-u32-a | eval8 | R13 | M | D01 | d512 | ctx16k | – | K23/3962 | succeeded |
| cg169-p16-d512-16x16d4-u8-a | eval8 | R13 | M | D01 | d512 | ctx16k | – | K23/3938 | succeeded |
| cg169-p16-d512-16x16g-u128-a | eval6 | R13 | M | D01 | d512 | ctx16k | F83 | K25/4058 | succeeded |
| cg169-p16-d512-16x16g-u256-a | eval6 | R13 | M | D01 | d512 | ctx16k | F83 | K25/4186 | succeeded |
| cg169-p16-d512-16x16g-u32-a | eval6 | R13 | M | D01 | d512 | ctx16k | F83 | K25/3962 | succeeded |
| cg169-p16-d512-16x16g-u8-a | eval6 | R13 | M | D01 | d512 | ctx16k | F83 | K25/3938 | succeeded |
| cg169-p16-d512-16x16ga-u128-a | eval8 | R13 | M | D01 | d512 | ctx16k | F86 | K26/4058 | succeeded |
| cg169-p16-d512-16x16ga-u256-a | eval8 | R13 | M | D01 | d512 | ctx16k | F86 | K26/4186 | succeeded |
| cg169-p16-d512-16x16ga-u32-a | eval8 | R13 | M | D01 | d512 | ctx16k | F86 | K26/3962 | succeeded |
| cg169-p16-d512-16x16ga-u8-a | eval8 | R13 | M | D01 | d512 | ctx16k | F86 | K26/3938 | succeeded |
| cg169-p16-d512-16x16gs-u256-a | eval6 | R13 | M | D01 | d512 | ctx16k | – | K25/4186 | succeeded |
| cg169-p16-d512-16x16lr-u128-a | eval11 | R13 | M | D01 | d512 | ctx16k | – | K27/4058 | succeeded |
| cg169-p16-d512-16x16lr-u256-a | eval11 | R13 | M | D01 | d512 | ctx16k | – | K27/4186 | succeeded |
| cg169-p16-d512-16x16lr-u32-a | eval11 | R13 | M | D01 | d512 | ctx16k | – | K27/3962 | succeeded |
| cg169-p16-d512-16x16lr-u8-a | eval11 | R13 | M | D01 | d512 | ctx16k | – | K27/3938 | succeeded |
| cg169-p16-d512-16x16replay-u128-a | eval11 | R13 | M | D01 | d512 | ctx16k | – | K28/4058 | succeeded |
| cg169-p16-d512-16x16replay-u256-a | eval11 | R13 | M | D01 | d512 | ctx16k | – | K28/4186 | succeeded |
| cg169-p16-d512-16x16replay-u32-a | eval11 | R13 | M | D01 | d512 | ctx16k | – | K28/3962 | succeeded |
| cg169-p16-d512-16x16replay-u8-a | eval11 | R13 | M | D01 | d512 | ctx16k | – | K28/3938 | succeeded |
| cg169-p16-d512-16x16sg-u256-a | eval6 | R13 | M | D01 | d512 | ctx16k | F83 | K24/4186 | succeeded |
| cg169-p16-d512-16x16tail-u256-a | eval8 | R13 | M | D01 | d512 | ctx16k | F32 | K24/4186 | succeeded |
| cg169-p16-d512-16x4-u1024-a | eval11 | R13 | M | D01 | d512 | ctx16k | – | K29/4954 | succeeded |
| cg169-p16-d512-16x4-u1153-a | eval11 | R13 | M | D01 | d512 | ctx16k | – | K29/5083 | succeeded |
| cg169-p16-d512-16x4-u128-a | eval11 | R13 | M | D01 | d512 | ctx16k | – | K30/4058 | succeeded |
| cg169-p16-d512-16x4-u256-a | eval8 | R13 | M | D01 | d512 | ctx16k | – | K30/4186 | succeeded |
| cg169-p16-d512-16x4-u32-a | eval11 | R13 | M | D01 | d512 | ctx16k | – | K30/3962 | succeeded |
| cg169-p16-d512-16x4-u512-a | eval11 | R13 | M | D01 | d512 | ctx16k | – | K29/4442 | succeeded |
| cg169-p16-d512-16x4-u8-a | eval11 | R13 | M | D01 | d512 | ctx16k | – | K30/3938 | succeeded |
| cg169-p16-d512-16x4tail-u256-a | eval8 | R13 | M | D01 | d512 | ctx16k | F32 | K30/4186 | succeeded |
| cg169-p16-d512-16x64-u256-a | eval8 | R13 | M | D01 | d512 | ctx16k | – | K31/4186 | succeeded |
| cg169-p16-d768-16x1-u128-a | eval4 | R13 | M | D01 | d768 | ctx16k | F01 | K39/11548 | succeeded |
| cg169-p16-d768-16x1-u256-a | eval4 | R13 | M | D01 | d768 | ctx16k | – | K39/11676 | succeeded |
| cg169-p16-d768-16x1-u32-a | eval4 | R13 | M | D01 | d768 | ctx16k | F01 | K39/11452 | succeeded |
| cg169-p16-d768-16x1-u8-a | eval4 | R13 | M | D01 | d768 | ctx16k | F01 | K39/11428 | succeeded |
| cg169-p16-d768-16x16-u128-a | eval4 | R13 | M | D01 | d768 | ctx16k | F01 | K40/11548 | succeeded |
| cg169-p16-d768-16x16-u256-a | eval4 | R13 | M | D01 | d768 | ctx16k | – | K40/11676 | succeeded |
| cg169-p16-d768-16x16-u32-a | eval4 | R13 | M | D01 | d768 | ctx16k | F01 | K40/11452 | succeeded |
| cg169-p16-d768-16x16-u8-a | eval4 | R13 | M | D01 | d768 | ctx16k | F01 | K40/11428 | succeeded |
| cg169-p16-d768-16x16g-u128-a | eval8 | R13 | M | D01 | d768 | ctx16k | F84 | K41/11548 | succeeded |
| cg169-p16-d768-16x16g-u256-a | eval8 | R13 | M | D01 | d768 | ctx16k | F84 | K41/11676 | succeeded |
| cg169-p16-d768-16x16g-u32-a | eval8 | R13 | M | D01 | d768 | ctx16k | F84 | K41/11452 | succeeded |
| cg169-p16-d768-16x16g-u8-a | eval8 | R13 | M | D01 | d768 | ctx16k | F84 | K41/11428 | succeeded |
| cg169-p16-d768-16x16tail-u256-a | eval8 | R13 | M | D01 | d768 | ctx16k | F32 | K40/11676 | succeeded |
| cg169-p16-d768-16x4-u128-a | eval8 | R13 | M | D01 | d768 | ctx16k | – | K42/11548 | succeeded |
| cg169-p16-d768-16x4-u256-a | eval8 | R13 | M | D01 | d768 | ctx16k | – | K42/11676 | succeeded |
| cg169-p16-d768-16x4-u32-a | eval8 | R13 | M | D01 | d768 | ctx16k | – | K42/11452 | succeeded |
| cg169-p16-d768-16x4-u8-a | eval8 | R13 | M | D01 | d768 | ctx16k | – | K42/11428 | succeeded |
| cg169-p65-d1024-65x1-u1024-a | eval8 | R13 | M | D02 | d1024 | ctx65k | F96 | K05/40536 | succeeded |
| cg169-p65-d1024-65x1-u128-a | eval8 | R13 | M | D02 | d1024 | ctx65k | F96 | K06/39640 | succeeded |
| cg169-p65-d1024-65x1-u256-a | eval8 | R13 | M | D02 | d1024 | ctx65k | F96 | K05/39768 | succeeded |
| cg169-p65-d1024-65x1-u32-a | eval8 | R13 | M | D02 | d1024 | ctx65k | F96 | K06/39544 | succeeded |
| cg169-p65-d1024-65x1-u512-a | eval8 | R13 | M | D02 | d1024 | ctx65k | F96 | K05/40024 | succeeded |
| cg169-p65-d1024-65x1-u64-a | eval8 | R13 | M | D02 | d1024 | ctx65k | F96 | K06/39576 | succeeded |
| cg169-p65-d1024-65x1-u8-a | eval8 | R13 | M | D02 | d1024 | ctx65k | F96 | K06/39520 | succeeded |
| cg169-p65-d1024-65x16-u128-a | eval8 | R13 | M | D02 | d1024 | ctx65k | F96 | K07/39640 | succeeded |
| cg169-p65-d1024-65x16-u256-a | eval8 | R13 | M | D02 | d1024 | ctx65k | F96 | K07/39768 | succeeded |
| cg169-p65-d1024-65x16-u32-a | eval8 | R13 | M | D02 | d1024 | ctx65k | F96 | K07/39544 | succeeded |
| cg169-p65-d1024-65x16-u512-a | eval8 | R13 | M | D02 | d1024 | ctx65k | F96 | K07/40024 | succeeded |
| cg169-p65-d1024-65x16-u64-a | eval8 | R13 | M | D02 | d1024 | ctx65k | F96 | K07/39576 | succeeded |
| cg169-p65-d1024-65x16-u8-a | eval8 | R13 | M | D02 | d1024 | ctx65k | F96 | K07/39520 | succeeded |
| cg169-p65-d1024-65x16g-u1024-a | eval8 | R13 | M | D02 | d1024 | ctx65k | F99 | K08/40536 | succeeded |
| cg169-p65-d1024-65x16g-u128-a | eval8 | R13 | M | D02 | d1024 | ctx65k | F99 | K09/39640 | succeeded |
| cg169-p65-d1024-65x16g-u256-a | eval8 | R13 | M | D02 | d1024 | ctx65k | F99 | K08/39768 | succeeded |
| cg169-p65-d1024-65x16g-u32-a | eval8 | R13 | M | D02 | d1024 | ctx65k | F99 | K09/39544 | succeeded |
| cg169-p65-d1024-65x16g-u512-a | eval8 | R13 | M | D02 | d1024 | ctx65k | F99 | K08/40024 | succeeded |
| cg169-p65-d1024-65x16g-u64-a | eval8 | R13 | M | D02 | d1024 | ctx65k | F99 | K09/39576 | succeeded |
| cg169-p65-d1024-65x16g-u8-a | eval8 | R13 | M | D02 | d1024 | ctx65k | F99 | K09/39520 | succeeded |
| cg169-p65-d1024-65x16gr-u1024-a | eval11 | R13 | M | D02 | d1024 | ctx65k | F93 | K08/40536 | succeeded |
| cg169-p65-d1024-65x16gr-u256-a | eval11 | R13 | M | D02 | d1024 | ctx65k | F93 | K08/39768 | succeeded |
| cg169-p65-d1024-65x16gr-u512-a | eval11 | R13 | M | D02 | d1024 | ctx65k | F93 | K08/40024 | succeeded |
| cg169-p65-d1024-65x4-u1024-a | eval8 | R13 | M | D02 | d1024 | ctx65k | F96 | K10/40536 | succeeded |
| cg169-p65-d1024-65x4-u128-a | eval8 | R13 | M | D02 | d1024 | ctx65k | F96 | K12/39640 | succeeded |
| cg169-p65-d1024-65x4-u256-a | eval8 | R13 | M | D02 | d1024 | ctx65k | F96 | K10/39768 | succeeded |
| cg169-p65-d1024-65x4-u32-a | eval8 | R13 | M | D02 | d1024 | ctx65k | F96 | K12/39544 | succeeded |
| cg169-p65-d1024-65x4-u512-a | eval8 | R13 | M | D02 | d1024 | ctx65k | F96 | K10/40024 | succeeded |
| cg169-p65-d1024-65x4-u64-a | eval8 | R13 | M | D02 | d1024 | ctx65k | F96 | K12/39576 | succeeded |
| cg169-p65-d1024-65x4-u8-a | eval8 | R13 | M | D02 | d1024 | ctx65k | F96 | K12/39520 | succeeded |
| cg169-p65-d1024-65x4a10-u128-a | eval11 | R13 | M | D02 | d1024 | ctx65k | F16 | K12/39640 | succeeded |
| cg169-p65-d1024-65x4e-u128-a | eval11 | R13 | M | D02 | d1024 | ctx65k | F100 | K13/39640 | succeeded |
| cg169-p65-d1024-65x4e-u32-a | eval11 | R13 | M | D02 | d1024 | ctx65k | F100 | K13/39544 | succeeded |
| cg169-p65-d1024-65x4e-u64-a | eval11 | R13 | M | D02 | d1024 | ctx65k | F100 | K13/39576 | succeeded |
| cg169-p65-d1024-65x4e-u8-a | eval11 | R13 | M | D02 | d1024 | ctx65k | F100 | K13/39520 | succeeded |
| cg169-p65-d1024-65x4g-u128-a | eval8 | R13 | M | D02 | d1024 | ctx65k | F99 | K11/39640 | succeeded |
| cg169-p65-d1024-65x4g-u256-a | eval8 | R13 | M | D02 | d1024 | ctx65k | F99 | K11/39768 | succeeded |
| cg169-p65-d1024-65x4g-u32-a | eval8 | R13 | M | D02 | d1024 | ctx65k | F99 | K11/39544 | succeeded |
| cg169-p65-d1024-65x4g-u512-a | eval8 | R13 | M | D02 | d1024 | ctx65k | F99 | K11/40024 | succeeded |
| cg169-p65-d1024-65x4g-u64-a | eval8 | R13 | M | D02 | d1024 | ctx65k | F99 | K11/39576 | succeeded |
| cg169-p65-d1024-65x4g-u8-a | eval8 | R13 | M | D02 | d1024 | ctx65k | F99 | K11/39520 | succeeded |
| cg169-p65-d1024-65x4gr-u128-a | eval11 | R13 | M | D02 | d1024 | ctx65k | F93 | K11/39640 | succeeded |
| cg169-p65-d1024-65x4gr-u256-a | eval11 | R13 | M | D02 | d1024 | ctx65k | F93 | K11/39768 | succeeded |
| cg169-p65-d1024-65x4l2025-u128-a | eval11 | R13 | M | D02 | d1024 | ctx65k | F94 | K12/39640 | succeeded |
| cg169-p65-d1536-65x4-u128-a | eval11 | R12 | M | D02 | d1536 | ctx65k | F96 | K16/117514 | succeeded |
| cg169-p65-d1536-65x4-u32-a | eval11 | R12 | M | D02 | d1536 | ctx65k | F96 | K16/117418 | succeeded |
| cg169-p65-d1536-65x4-u64-a | eval11 | R12 | M | D02 | d1536 | ctx65k | F96 | K16/117450 | succeeded |
| cg169-p65-d1536-65x4-u8-a | eval11 | R12 | M | D02 | d1536 | ctx65k | F96 | K16/117394 | succeeded |
| cg169-p65-d1536-65x4a10-u128-a | eval11 | R12 | M | D02 | d1536 | ctx65k | F16 | K16/117514 | running |
| cg169-p65-d512-65x1-u128-a | eval4 | R13 | M | D02 | d512 | ctx65k | F96 | K32/5211 | succeeded |
| cg169-p65-d512-65x1-u32-a | eval4 | R13 | M | D02 | d512 | ctx65k | F96 | K32/5115 | succeeded |
| cg169-p65-d512-65x1-u64-a | eval4 | R13 | M | D02 | d512 | ctx65k | F96 | K32/5147 | succeeded |
| cg169-p65-d512-65x1-u8-a | eval4 | R13 | M | D02 | d512 | ctx65k | F96 | K32/5091 | succeeded |
| cg169-p65-d512-65x16-u128-a | eval4 | R13 | M | D02 | d512 | ctx65k | F96 | K33/5211 | succeeded |
| cg169-p65-d512-65x16-u32-a | eval4 | R13 | M | D02 | d512 | ctx65k | F96 | K33/5115 | succeeded |
| cg169-p65-d512-65x16-u64-a | eval4 | R13 | M | D02 | d512 | ctx65k | F96 | K33/5147 | succeeded |
| cg169-p65-d512-65x16-u8-a | eval4 | R13 | M | D02 | d512 | ctx65k | F96 | K33/5091 | succeeded |
| cg169-p65-d512-65x16g-u128-a | eval6 | R13 | M | D02 | d512 | ctx65k | F89 | K34/5211 | succeeded |
| cg169-p65-d512-65x16g-u32-a | eval6 | R13 | M | D02 | d512 | ctx65k | F89 | K34/5115 | succeeded |
| cg169-p65-d512-65x16g-u64-a | eval6 | R13 | M | D02 | d512 | ctx65k | F89 | K34/5147 | succeeded |
| cg169-p65-d512-65x16g-u8-a | eval6 | R13 | M | D02 | d512 | ctx65k | F89 | K34/5091 | succeeded |
| cg169-p65-d512-65x16gs-u128-a | eval6 | R13 | M | D02 | d512 | ctx65k | F96 | K34/5211 | succeeded |
| cg169-p65-d512-65x16sg-u128-a | eval6 | R13 | M | D02 | d512 | ctx65k | F98 | K33/5211 | succeeded |
| cg169-p65-d512-65x4-u128-a | eval8 | R13 | M | D02 | d512 | ctx65k | F96 | K35/5211 | succeeded |
| cg169-p65-d512-65x4f-u128-a | eval11 | R13 | M | D02 | d512 | ctx65k | F96 | K36/5211 | succeeded |
| cg169-p65-d512-65x4f-u184-a | eval11 | R13 | M | D02 | d512 | ctx65k | F96 | K36/5267 | succeeded |
| cg169-p65-d512-65x4f-u32-a | eval11 | R13 | M | D02 | d512 | ctx65k | F96 | K36/5115 | succeeded |
| cg169-p65-d512-65x4f-u64-a | eval11 | R13 | M | D02 | d512 | ctx65k | F96 | K36/5147 | succeeded |
| cg169-p65-d512-65x4f-u8-a | eval11 | R13 | M | D02 | d512 | ctx65k | F96 | K36/5091 | succeeded |
| cg169-p65-d512-65x4fg-u128-a | eval11 | R13 | M | D02 | d512 | ctx65k | F99 | K37/5211 | succeeded |
| cg169-p65-d512-65x4fg-u184-a | eval11 | R13 | M | D02 | d512 | ctx65k | F99 | K37/5267 | succeeded |
| cg169-p65-d512-65x4fg-u32-a | eval11 | R13 | M | D02 | d512 | ctx65k | F99 | K37/5115 | succeeded |
| cg169-p65-d512-65x4fg-u64-a | eval11 | R13 | M | D02 | d512 | ctx65k | F99 | K37/5147 | succeeded |
| cg169-p65-d512-65x4fg-u8-a | eval11 | R13 | M | D02 | d512 | ctx65k | F99 | K37/5091 | succeeded |
| cg169-p65-d512-65x4fgr-u128-a | eval11 | R13 | M | D02 | d512 | ctx65k | F93 | K37/5211 | succeeded |
| cg169-p65-d512-65x4fgr-u184-a | eval11 | R13 | M | D02 | d512 | ctx65k | F93 | K37/5267 | succeeded |
| cg169-p65-d512-65x64-u128-a | eval8 | R13 | M | D02 | d512 | ctx65k | F96 | K38/5211 | succeeded |
| cg169-p65-d768-65x1-u128-a | eval8 | R13 | M | D02 | d768 | ctx65k | F96 | K43/14897 | succeeded |
| cg169-p65-d768-65x1-u256-a | eval8 | R13 | M | D02 | d768 | ctx65k | F96 | K44/15025 | succeeded |
| cg169-p65-d768-65x1-u32-a | eval8 | R13 | M | D02 | d768 | ctx65k | F96 | K43/14801 | succeeded |
| cg169-p65-d768-65x1-u384-a | eval8 | R13 | M | D02 | d768 | ctx65k | F96 | K44/15153 | succeeded |
| cg169-p65-d768-65x1-u64-a | eval8 | R13 | M | D02 | d768 | ctx65k | F96 | K43/14833 | succeeded |
| cg169-p65-d768-65x1-u8-a | eval8 | R13 | M | D02 | d768 | ctx65k | F96 | K43/14777 | succeeded |
| cg169-p65-d768-65x16-u128-a | eval8 | R13 | M | D02 | d768 | ctx65k | F96 | K46/14897 | succeeded |
| cg169-p65-d768-65x16-u256-a | eval8 | R13 | M | D02 | d768 | ctx65k | F96 | K46/15025 | succeeded |
| cg169-p65-d768-65x16-u32-a | eval8 | R13 | M | D02 | d768 | ctx65k | F96 | K46/14801 | succeeded |
| cg169-p65-d768-65x16-u384-a | eval8 | R13 | M | D02 | d768 | ctx65k | F96 | K46/15153 | succeeded |
| cg169-p65-d768-65x16-u64-a | eval8 | R13 | M | D02 | d768 | ctx65k | F96 | K46/14833 | succeeded |
| cg169-p65-d768-65x16-u8-a | eval8 | R13 | M | D02 | d768 | ctx65k | F96 | K46/14777 | succeeded |
| cg169-p65-d768-65x16g-u128-a | eval8 | R13 | M | D02 | d768 | ctx65k | F99 | K45/14897 | succeeded |
| cg169-p65-d768-65x16g-u256-a | eval8 | R13 | M | D02 | d768 | ctx65k | F99 | K47/15025 | succeeded |
| cg169-p65-d768-65x16g-u32-a | eval8 | R13 | M | D02 | d768 | ctx65k | F99 | K45/14801 | succeeded |
| cg169-p65-d768-65x16g-u384-a | eval8 | R13 | M | D02 | d768 | ctx65k | F99 | K47/15153 | succeeded |
| cg169-p65-d768-65x16g-u64-a | eval8 | R13 | M | D02 | d768 | ctx65k | F99 | K45/14833 | succeeded |
| cg169-p65-d768-65x16g-u8-a | eval8 | R13 | M | D02 | d768 | ctx65k | F99 | K45/14777 | succeeded |
| cg169-p65-d768-65x4-u128-a | eval8 | R13 | M | D02 | d768 | ctx65k | F96 | K48/14897 | succeeded |
| cg169-p65-d768-65x4-u256-a | eval8 | R13 | M | D02 | d768 | ctx65k | F96 | K53/15025 | succeeded |
| cg169-p65-d768-65x4-u32-a | eval8 | R13 | M | D02 | d768 | ctx65k | F96 | K48/14801 | succeeded |
| cg169-p65-d768-65x4-u384-a | eval8 | R13 | M | D02 | d768 | ctx65k | F96 | K53/15153 | succeeded |
| cg169-p65-d768-65x4-u64-a | eval8 | R13 | M | D02 | d768 | ctx65k | F96 | K48/14833 | succeeded |
| cg169-p65-d768-65x4-u8-a | eval8 | R13 | M | D02 | d768 | ctx65k | F96 | K48/14777 | succeeded |
| cg169-p65-d768-65x4a10-u256-a | eval11 | R13 | M | D02 | d768 | ctx65k | F16 | K53/15025 | succeeded |
| cg169-p65-d768-65x4a5-u256-a | eval11 | R13 | M | D02 | d768 | ctx65k | F15 | K53/15025 | succeeded |
| cg169-p65-d768-65x4e-u128-a | eval11 | R13 | M | D02 | d768 | ctx65k | F100 | K49/14897 | succeeded |
| cg169-p65-d768-65x4e-u32-a | eval11 | R13 | M | D02 | d768 | ctx65k | F100 | K49/14801 | succeeded |
| cg169-p65-d768-65x4e-u64-a | eval11 | R13 | M | D02 | d768 | ctx65k | F100 | K49/14833 | succeeded |
| cg169-p65-d768-65x4e-u8-a | eval11 | R13 | M | D02 | d768 | ctx65k | F100 | K49/14777 | succeeded |
| cg169-p65-d768-65x4g-u128-a | eval8 | R13 | M | D02 | d768 | ctx65k | F99 | K50/14897 | succeeded |
| cg169-p65-d768-65x4g-u256-a | eval8 | R13 | M | D02 | d768 | ctx65k | F99 | K55/15025 | succeeded |
| cg169-p65-d768-65x4g-u32-a | eval8 | R13 | M | D02 | d768 | ctx65k | F99 | K50/14801 | succeeded |
| cg169-p65-d768-65x4g-u384-a | eval8 | R13 | M | D02 | d768 | ctx65k | F99 | K55/15153 | succeeded |
| cg169-p65-d768-65x4g-u64-a | eval8 | R13 | M | D02 | d768 | ctx65k | F99 | K50/14833 | succeeded |
| cg169-p65-d768-65x4g-u8-a | eval8 | R13 | M | D02 | d768 | ctx65k | F99 | K50/14777 | succeeded |
| cg169-p65-d768-65x4gr-u128-a | eval11 | R13 | M | D02 | d768 | ctx65k | F93 | K50/14897 | succeeded |
| cg169-p65-d768-65x4gr-u256-a | eval11 | R13 | M | D02 | d768 | ctx65k | F93 | K55/15025 | succeeded |
| cg169-p65-d768-65x4gr-u384-a | eval11 | R13 | M | D02 | d768 | ctx65k | F93 | K55/15153 | succeeded |
| cg169-p65-d768-65x4gs-u128-a | eval11 | R13 | M | D02 | d768 | ctx65k | F99 | K54/14897 | succeeded |
| cg169-p65-d768-65x4gs-u384-a | eval11 | R13 | M | D02 | d768 | ctx65k | F99 | K54/15153 | succeeded |
| cg169-p65-d768-65x4gsr-u128-a | eval11 | R13 | M | D02 | d768 | ctx65k | F93 | K54/14897 | succeeded |
| cg169-p65-d768-65x4gsr-u384-a | eval11 | R13 | M | D02 | d768 | ctx65k | F93 | K54/15153 | succeeded |
| cg169-p65-d768-65x4gt-u128-a | eval11 | R13 | M | D02 | d768 | ctx65k | F99 | K51/14897 | succeeded |
| cg169-p65-d768-65x4gt-u32-a | eval11 | R13 | M | D02 | d768 | ctx65k | F99 | K51/14801 | succeeded |
| cg169-p65-d768-65x4gt-u64-a | eval11 | R13 | M | D02 | d768 | ctx65k | F99 | K51/14833 | succeeded |
| cg169-p65-d768-65x4gt-u8-a | eval11 | R13 | M | D02 | d768 | ctx65k | F99 | K51/14777 | succeeded |
| cg169-p65-d768-65x4l2025-u256-a | eval11 | R13 | M | D02 | d768 | ctx65k | F94 | K53/15025 | succeeded |
| cg169-p65-d768-65x4r-u256-a | eval11 | R13 | M | D02 | d768 | ctx65k | F93 | K53/15025 | succeeded |
| cg169-p65-d768-65x4s-u128-a | eval11 | R13 | M | D02 | d768 | ctx65k | F96 | K52/14897 | succeeded |
| cg169-p65-d768-65x4s-u384-a | eval11 | R13 | M | D02 | d768 | ctx65k | F96 | K52/15153 | succeeded |
| cg169-pa65-d1024-65x16gr-u1024-a | eval11 | R13 | M | D03 | d1024 | ctx65k | F92 | K08/40536 | succeeded |
| cg169-pa65-d1024-65x16gr-u256-a | eval11 | R13 | M | D03 | d1024 | ctx65k | F92 | K08/39768 | succeeded |
| cg169-pa65-d1024-65x4-u1024-a | eval11 | R13 | M | D03 | d1024 | ctx65k | F95 | K10/40536 | succeeded |
| cg169-pa65-d1024-65x4-u256-a | eval11 | R13 | M | D03 | d1024 | ctx65k | F95 | K10/39768 | succeeded |
| cg169-pa65-d1024-65x4gr-u256-a | eval11 | R13 | M | D03 | d1024 | ctx65k | F92 | K11/39768 | succeeded |
| cg169-pa65-d2048-16x4-u2048-a0-a | eval11 | R10 | M | D03 | d2048 | ctx16k | F95 | K20/222836 | succeeded |
| cg169-pa65-d2048-16x4-u2048-a20-a | eval11 | R10 | M | D03 | d2048 | ctx16k | F20 | K20/222836 | succeeded |
| cg169-pa65-d768-65x4-u128-a | eval11 | R13 | M | D03 | d768 | ctx65k | F95 | K48/14897 | succeeded |
| cg169-pa65-d768-65x4e-u128-a | eval11 | R13 | M | D03 | d768 | ctx65k | F92 | K49/14897 | succeeded |
| cg169-pa65-d768-65x4gr-u128-a | eval11 | R13 | M | D03 | d768 | ctx65k | F92 | K50/14897 | succeeded |
| cg169-r16-d1536-16-a | eval9 | R12 | C | D11 | d1536 | ctx16k | – | – | succeeded |
| cg169-r16-d1536-262-a | eval9 | R12 | C | D11 | d1536 | ctx262k | – | – | succeeded |
| cg169-r16-d1536-4-a | eval9 | R12 | C | D11 | d1536 | ctx4k | – | – | succeeded |
| cg169-r16-d1536-65-a | eval9 | R12 | C | D11 | d1536 | ctx65k | – | – | succeeded |
| cg169-r16-q08-a | eval9 | R14 | C | D11 | 0.8B | qwen | – | – | succeeded |
| cg169-r16-q2b-a | eval9 | R14 | C | D11 | 2B | qwen | – | – | succeeded |
| cg169-r65-d1536-16-a | eval9 | R12 | C | D12 | d1536 | ctx16k | – | – | succeeded |
| cg169-r65-d1536-16l200-a | eval9 | R12 | C | D12 | d1536 | ctx16k | F22 | – | succeeded |
| cg169-r65-d1536-262-a | eval9 | R12 | C | D12 | d1536 | ctx262k | – | – | succeeded |
| cg169-r65-d1536-65-a | eval9 | R12 | C | D12 | d1536 | ctx65k | – | – | succeeded |
| cg169-r65-q08-a | eval9 | R14 | C | D12 | 0.8B | qwen | – | – | succeeded |
| cg169-r65-q2b-a | eval9 | R14 | C | D12 | 2B | qwen | – | – | succeeded |
| cg169-s16-d1024-16x1-u128-a | eval8 | R13 | M | D13 | d1024 | ctx16k | F10 | K01/30680 | succeeded |
| cg169-s16-d1024-16x1-u256-a | eval8 | R13 | M | D13 | d1024 | ctx16k | F10 | K01/30808 | succeeded |
| cg169-s16-d1024-16x1-u32-a | eval8 | R13 | M | D13 | d1024 | ctx16k | F10 | K01/30584 | succeeded |
| cg169-s16-d1024-16x1-u8-a | eval8 | R13 | M | D13 | d1024 | ctx16k | F10 | K01/30560 | succeeded |
| cg169-s16-d1024-16x16-u128-a | eval8 | R13 | M | D13 | d1024 | ctx16k | F10 | K02/30680 | succeeded |
| cg169-s16-d1024-16x16-u256-a | eval8 | R13 | M | D13 | d1024 | ctx16k | F10 | K02/30808 | succeeded |
| cg169-s16-d1024-16x16-u32-a | eval8 | R13 | M | D13 | d1024 | ctx16k | F10 | K02/30584 | succeeded |
| cg169-s16-d1024-16x16-u8-a | eval8 | R13 | M | D13 | d1024 | ctx16k | F10 | K02/30560 | succeeded |
| cg169-s16-d1024-4q148-a | eval8 | R12 | M | D13 | d1024 | ctx4k | F12 | – | succeeded |
| cg169-s16-d1536-16-a | eval8 | R12 | M | D13 | d1536 | ctx16k | F09 | – | succeeded |
| cg169-s16-d1536-16x1-u128-a | eval8 | R12 | M | D13 | d1536 | ctx16k | F10 | K14/90895 | succeeded |
| cg169-s16-d1536-16x1-u256-a | eval8 | R12 | M | D13 | d1536 | ctx16k | F10 | K14/91023 | succeeded |
| cg169-s16-d1536-16x1-u32-a | eval8 | R12 | M | D13 | d1536 | ctx16k | F10 | K14/90799 | succeeded |
| cg169-s16-d1536-16x1-u8-a | eval8 | R12 | M | D13 | d1536 | ctx16k | F10 | K14/90775 | succeeded |
| cg169-s16-d1536-16x16-u128-a | eval8 | R12 | M | D13 | d1536 | ctx16k | F10 | K15/90895 | succeeded |
| cg169-s16-d1536-16x16-u256-a | eval8 | R12 | M | D13 | d1536 | ctx16k | F10 | K15/91023 | succeeded |
| cg169-s16-d1536-16x16-u32-a | eval8 | R12 | M | D13 | d1536 | ctx16k | F10 | K15/90799 | succeeded |
| cg169-s16-d1536-16x16-u8-a | eval8 | R12 | M | D13 | d1536 | ctx16k | F10 | K15/90775 | succeeded |
| cg169-s16-d1536-4-a | eval8 | R12 | M | D13 | d1536 | ctx4k | F09 | – | succeeded |
| cg169-s16-d1536-4q148-a | eval8 | R12 | M | D13 | d1536 | ctx4k | F12 | – | succeeded |
| cg169-s16-d1536-65-a | eval8 | R12 | M | D13 | d1536 | ctx65k | F09 | – | succeeded |
| cg169-s16-d2048-16x1-u128-a | eval8 | R10 | M | D13 | d2048 | ctx16k | F09 | K17/220916 | succeeded |
| cg169-s16-d2048-16x1-u256-a | eval8 | R10 | M | D13 | d2048 | ctx16k | F09 | K17/221044 | succeeded |
| cg169-s16-d2048-16x1-u32-a | eval8 | R10 | M | D13 | d2048 | ctx16k | F09 | K17/220820 | succeeded |
| cg169-s16-d2048-16x1-u8-a | eval8 | R10 | M | D13 | d2048 | ctx16k | F09 | K17/220796 | succeeded |
| cg169-s16-d2048-16x16-u128-a | eval8 | R10 | M | D13 | d2048 | ctx16k | F09 | K19/220916 | succeeded |
| cg169-s16-d2048-16x16-u256-a | eval8 | R10 | M | D13 | d2048 | ctx16k | F09 | K19/221044 | succeeded |
| cg169-s16-d2048-16x16-u32-a | eval8 | R10 | M | D13 | d2048 | ctx16k | F09 | K19/220820 | succeeded |
| cg169-s16-d2048-16x16-u8-a | eval8 | R10 | M | D13 | d2048 | ctx16k | F09 | K19/220796 | succeeded |
| cg169-s16-d2048-16x4-u2048-a | eval8 | R10 | M | D13 | d2048 | ctx16k | F09 | K20/222836 | succeeded |
| cg169-s16-d2048-16x4-u256-a | eval8 | R10 | M | D13 | d2048 | ctx16k | F09 | K20/221044 | succeeded |
| cg169-s16-d2048-16x4-u32-a | eval8 | R10 | M | D13 | d2048 | ctx16k | F09 | K20/220820 | succeeded |
| cg169-s16-d2048-4q148-a | eval8 | R10 | M | D13 | d2048 | ctx4k | F11 | – | succeeded |
| cg169-s16-d512-16x1-u128-a | eval8 | R13 | M | D13 | d512 | ctx16k | F09 | K21/4058 | succeeded |
| cg169-s16-d512-16x1-u256-a | eval8 | R13 | M | D13 | d512 | ctx16k | F09 | K21/4186 | succeeded |
| cg169-s16-d512-16x1-u32-a | eval8 | R13 | M | D13 | d512 | ctx16k | F09 | K21/3962 | succeeded |
| cg169-s16-d512-16x1-u8-a | eval8 | R13 | M | D13 | d512 | ctx16k | F09 | K21/3938 | succeeded |
| cg169-s16-d512-16x16-u128-a | eval8 | R13 | M | D13 | d512 | ctx16k | F09 | K24/4058 | succeeded |
| cg169-s16-d512-16x16-u256-a | eval8 | R13 | M | D13 | d512 | ctx16k | F09 | K24/4186 | succeeded |
| cg169-s16-d512-16x16-u32-a | eval8 | R13 | M | D13 | d512 | ctx16k | F09 | K24/3962 | succeeded |
| cg169-s16-d512-16x16-u8-a | eval8 | R13 | M | D13 | d512 | ctx16k | F09 | K24/3938 | succeeded |
| cg169-s16-d512-4q148-a | eval8 | R12 | M | D13 | d512 | ctx4k | F11 | – | succeeded |
| cg169-s16-d768-16x1-u128-a | eval8 | R13 | M | D13 | d768 | ctx16k | F09 | K39/11548 | succeeded |
| cg169-s16-d768-16x1-u256-a | eval8 | R13 | M | D13 | d768 | ctx16k | F09 | K39/11676 | succeeded |
| cg169-s16-d768-16x1-u32-a | eval8 | R13 | M | D13 | d768 | ctx16k | F09 | K39/11452 | succeeded |
| cg169-s16-d768-16x1-u8-a | eval8 | R13 | M | D13 | d768 | ctx16k | F09 | K39/11428 | succeeded |
| cg169-s16-d768-16x16-u128-a | eval8 | R13 | M | D13 | d768 | ctx16k | F09 | K40/11548 | succeeded |
| cg169-s16-d768-16x16-u256-a | eval8 | R13 | M | D13 | d768 | ctx16k | F09 | K40/11676 | succeeded |
| cg169-s16-d768-16x16-u32-a | eval8 | R13 | M | D13 | d768 | ctx16k | F09 | K40/11452 | succeeded |
| cg169-s16-d768-16x16-u8-a | eval8 | R13 | M | D13 | d768 | ctx16k | F09 | K40/11428 | succeeded |
| cg169-s16-d768-4q148-a | eval8 | R12 | M | D13 | d768 | ctx4k | F11 | – | succeeded |
| cg169-s16-q08-a | eval8 | R14 | M | D14 | 0.8B | qwen | F09 | – | succeeded |
| cg169-s16-q2b-a | eval8 | R14 | M | D14 | 2B | qwen | F09 | – | succeeded |
| cg169-s65-d1024-65x16gr-u1024-a | eval11 | R13 | M | D15 | d1024 | ctx65k | F91 | K08/40536 | succeeded |
| cg169-s65-d1024-65x16gr-u256-a | eval11 | R13 | M | D15 | d1024 | ctx65k | F91 | K08/39768 | succeeded |
| cg169-s65-d1024-65x4-u1024-a | eval11 | R13 | M | D15 | d1024 | ctx65k | F13 | K10/40536 | succeeded |
| cg169-s65-d1024-65x4-u256-a | eval11 | R13 | M | D15 | d1024 | ctx65k | F13 | K10/39768 | succeeded |
| cg169-s65-d1024-65x4gr-u256-a | eval11 | R13 | M | D15 | d1024 | ctx65k | F91 | K11/39768 | succeeded |
| cg169-s65-d1536-16-a | eval11 | R12 | M | D15 | d1536 | ctx16k | F13 | – | succeeded |
| cg169-s65-d1536-16f16384a200-a | eval11 | R12 | M | D15 | d1536 | ctx16k | F19 | – | succeeded |
| cg169-s65-d1536-65-a | eval11 | R12 | M | D15 | d1536 | ctx65k | F13 | – | succeeded |
| cg169-s65-d2048-16x4-u2048-a0-a | eval11 | R10 | M | D15 | d2048 | ctx16k | F13 | K20/222836 | succeeded |
| cg169-s65-d2048-16x4-u2048-a20-a | eval11 | R10 | M | D15 | d2048 | ctx16k | F19 | K20/222836 | succeeded |
| cg169-s65-d768-65x4-u128-a | eval11 | R13 | M | D15 | d768 | ctx65k | F13 | K48/14897 | succeeded |
| cg169-s65-d768-65x4e-u128-a | eval11 | R13 | M | D15 | d768 | ctx65k | F91 | K49/14897 | succeeded |
| cg169-s65-d768-65x4g-u128-a | eval11 | R13 | M | D15 | d768 | ctx65k | F90 | K50/14897 | succeeded |
| cg169-s65-d768-65x4gr-u128-a | eval11 | R13 | M | D15 | d768 | ctx65k | F91 | K50/14897 | succeeded |
| cg169-s65-q2b-a | eval11 | R14 | M | D16 | 2B | qwen | F13 | – | succeeded |
| cg169-t16-d1024-16x16-u256-a | eval10 | R13 | M | D01 | d1024 | ctx16k | F103 | K02/30808 | succeeded |
| cg169-t16-d2048-16x1-u256-a | eval10 | R10 | M | D01 | d2048 | ctx16k | F102 | K17/221044 | succeeded |
| cg169-t16-d512-16x16-u256-a | eval10 | R13 | M | D01 | d512 | ctx16k | F102 | K24/4186 | succeeded |
| cg169-t16-q2b-a | eval10 | R14 | M | D01 | 2B | qwen | F102 | – | succeeded |
| cg169-t16-q35-a | eval10 | R09 | M | D01 | 35B-A3B | qwen | F03 | – | succeeded |
