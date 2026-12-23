# Mochiko context launch manifest

This index covers 607 of 607 scripted attempts. Monitoring states through 2026-12-23 11:51 UTC include 10 failed, 15 killed, 11 running, 571 succeeded. Each job ID identifies a separate launch, including failed attempts and retries. The machine columns describe requested capacity. A coordinator can fail before its workers start.

## Replay conventions

Use the source commit in the marin-community/marin-logbooks repository and its locked workspace dependencies. The following templates reproduce the worker or coordinator arguments. Substitute the table values and the flags identified by F. A dash omits the corresponding argument.

```text
T  python -m logbooks.169-mochiko-context.train --version 2026.12.23 --size SIZE FLAGS --run
P  python -m logbooks.169-mochiko-context.pool_audit --size SIZE FLAGS --corpus 16k-2ed8f9a0.jsonl.gz 65k-0e41b287.jsonl.gz holdout16k-c9e353ec.jsonl.gz holdout65k-11bd92f4.jsonl.gz agent65k-78e9d7bf.jsonl.gz package16k-0e319815.jsonl.gz package65k-a0a5bc20.jsonl.gz
A  python -m logbooks.169-mochiko-context.train --version 2026.12.23 --size SIZE FLAGS
G  python -m logbooks.169-mochiko-context.agent_score --corpus PANEL --size SIZE --stage STAGE --out JOB.jsonl FLAGS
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
| eval12 | `00bf5efa13b64db00ad2e25036c9da85e2ce2094` |
| eval13 | `d5a4f089a7f22303ee8550e0d1b5d41182a1e2fb` |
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
| train16 | `b7faf2937dcc0976d02c328d58060f2d3909eace` |
| train17 | `f0ff6a1cc679e296dae814574cb81439830c70ef` |
| train2 | `372bfb3bfdff6e2691120acafc43bdda9406b327` |
| train4 | `6959018f849c207a1f74498c6dc6a5408fd4b092` |
| train5 | `d6f9d4d1ca1503e44b4d8c2c6886b7ce1879f3e2` |
| train6 | `5df31e1dafc67e189d51e86486a09a2c7798a3eb` |
| train7 | `62630376c2eec7db15e4a82c028027b341fffcae` |
| train8 | `2ead7642e8098ed1fa9eba625b3588d01e48367b` |

## Evaluation inputs

| ID | Panel basename | SHA-256 of decompressed JSONL or exact Parquet file |
| --- | --- | --- |
| D01 | `16k-2ed8f9a0.jsonl.gz` | `2ed8f9a04f6a055adeafe586a88df5c48ee513e25a4758282f0424a69138bb7e` |
| D02 | `65k-0e41b287.jsonl.gz` | `0e41b287efcad16403609c7b61e8a3c7766617ca598dc330aaedf709d8aa31af` |
| D03 | `agent65k-78e9d7bf.jsonl.gz` | `78e9d7bfcb1352f65120a99e3c2aee2579481965eed490a8198528af7cb5475a` |
| D04 | `agentic-ece785ef.parquet` | `ece785ef260dd601df336c9a7b20ea2eb19841eaa174d2565b3aade0900bf51d` |
| D05 | `choice16-d7aee53c.jsonl.gz` | `d7aee53cc98644be2479dbb43f9e3d7d5f8d7e21f3d89a0223214dc8dd35c0dd` |
| D06 | `choice65-3d35eccb.jsonl.gz` | `3d35eccb8c7f0ae595f51f4024538e3aab213fd095f03a0f97fd9950b7dc17af` |
| D07 | `holdout16k-c9e353ec.jsonl.gz` | `c9e353ecf6557bd25e39620e082fbbd6eb08a1cecacbdb6fe41036ade3a8fc6d` |
| D08 | `holdout65k-11bd92f4.jsonl.gz` | `11bd92f413ac9fc6f8c8db24b3ca1971d5c4fcd9ffaf6c979dd960064ccd0909` |
| D09 | `longbooks262-v1-b66d08cb.jsonl.gz` | `b66d08cb50418f47747d99d40fb5782b42547de449bae97a071df47aa71b25f9` |
| D10 | `oracle16k-bdbfd7f8.jsonl.gz` | `bdbfd7f8c38d7dc91a2d15207a93225543c2259db7baf634f67e4c03d1731682` |
| D11 | `oracle262k-2c9f33d5.jsonl.gz` | `2c9f33d52985843faa7e21074193ab43f4ba723f398844c9b79835fdc344115c` |
| D12 | `oracle65k-530ffa48.jsonl.gz` | `530ffa48e5ebaf5d9563eb10df48ba0e3bd38c5ecd4bb93639b7b04330bda02e` |
| D13 | `reverse16-620933b8.jsonl.gz` | `620933b83c10e88ee90278c7c7034836dabf7ecc81e97b187276c5d6b7de43ac` |
| D14 | `reverse65-6919b8e7.jsonl.gz` | `6919b8e76163d4a0433a1b3cd099db2048ba703e24456cb357db8eadf8a25513` |
| D15 | `swap16-marin-2d0c5308.jsonl.gz` | `2d0c53083644ee39f1bba60e36f6c4b4a3e1c33c171ea47fd65a095ce491721f` |
| D16 | `swap16-qwen-81fdb28f.jsonl.gz` | `81fdb28f4b6266fc154f43b2c931d227f0118a58abf942910e2f6c459682890a` |
| D17 | `swap65k-marin-1ca4df03.jsonl.gz` | `1ca4df033f3f2fa7bf8c3cc2c89bb9dec07130dd680b310eab0cca17a9db5501` |
| D18 | `swap65k-qwen-63dfaa2c.jsonl.gz` | `63dfaa2c6c8a5285d0f31cb268285ca2242c4b4ee187300767829299a7f40938` |

| Qwen base checkpoint | Hugging Face revision |
| --- | --- |
| `Qwen/Qwen3.5-0.8B-Base` | `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68` |
| `Qwen/Qwen3.5-2B-Base` | `b1485b2fa6dfa1287294f269f5fb618e03d52d7c` |
| `Qwen/Qwen3.5-35B-A3B-Base` | `0f0813072d2358973511097385626f21fcb6d422` |
| `Qwen/Qwen3.5-9B-Base` | `68c46c4b3498877f3ef123c856ecfde50c39f404` |

## Resource profiles

Iris requests use `--no-wait --enable-extra-resources` and the stated workspace extra. The timeout is in seconds. T profiles describe the CPU coordinator. The training table lists its worker nodes × GPUs per node. M, G and C profiles describe the scoring process. The scoring batch defaults to 16,384 tokens. Qwen workers prepend `/tmp/cg-fla` to `PYTHONPATH` after installing the listed packages.

| ID | Region | Extra | CPUs | RAM | Disk | GPUs | Timeout | Runtime additions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R01 | us-east-02a | cpu | 14 | 80GB | 40GB | none | 5400 | `JAX_PLATFORMS=cpu`<br>`TOKENIZERS_PARALLELISM=false` |
| R02 | us-east-02a | cpu | 2 | 8GB | 32GB | none | 10800 | – |
| R03 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 14400 | – |
| R04 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 14400 | `XLA_FLAGS='--xla_gpu_shard_autotuning=false --xla_gpu_disable_async_collectives=ALLCOLLECTIVES --xla_gpu_experimental_parallel_collective_overlap_limit=1'` |
| R05 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 14400 | `XLA_FLAGS='--xla_gpu_shard_autotuning=false --xla_gpu_enable_cublaslt=false'`<br>`CUDA_LAUNCH_BLOCKING=1` |
| R06 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 14400 | `XLA_FLAGS='--xla_gpu_shard_autotuning=false --xla_gpu_enable_latency_hiding_scheduler=false --xla_gpu_disable_async_collectives=ALLCOLLECTIVES'` |
| R07 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 14400 | `XLA_FLAGS=--xla_gpu_shard_autotuning=false` |
| R08 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 14400 | `XLA_FLAGS=--xla_gpu_shard_autotuning=false`<br>`CUDA_LAUNCH_BLOCKING=1` |
| R09 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 28800 | – |
| R10 | us-east-02a | cpu | 8 | 40GB | 40GB | none | 1800 | `JAX_PLATFORMS=cpu` |
| R11 | us-east-02a | gpu | 18 | 230GB | 210GB | H100x2 | 10800 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`TRITON_CACHE_DIR=/tmp/marin-triton-cache`<br>`TRITON_HOME=/tmp/cg-triton`<br>`uv pip install --target /tmp/cg-fla --no-deps accelerate==1.12.0 fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R12 | us-east-02a | gpu | 24 | 340GB | 128GB | H100x4 | 12600 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R13 | us-east-02a | gpu | 24 | 340GB | 128GB | H100x4 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R14 | us-east-02a | gpu | 8 | 154GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`TRITON_CACHE_DIR=/tmp/marin-triton-cache`<br>`TRITON_HOME=/tmp/cg-triton`<br>`uv pip install --target /tmp/cg-fla --no-deps fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R15 | us-east-02a | gpu | 8 | 180GB | 128GB | H100x1 | 12600 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R16 | us-east-02a | gpu | 8 | 180GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R17 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 18000 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`TRITON_CACHE_DIR=/tmp/marin-triton-cache`<br>`TRITON_HOME=/tmp/cg-triton`<br>`uv pip install --target /tmp/cg-fla --no-deps fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R18 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R19 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`TRITON_CACHE_DIR=/tmp/marin-triton-cache`<br>`TRITON_HOME=/tmp/cg-triton`<br>`uv pip install --target /tmp/cg-fla --no-deps fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R20 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`uv pip install --target /tmp/cg-fla --no-deps fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R21 | us-east-08a | cpu | 4 | 14GB | 40GB | none | 14400 | `XLA_FLAGS='--xla_gpu_shard_autotuning=false --xla_gpu_disable_async_collectives=ALLCOLLECTIVES --xla_gpu_experimental_parallel_collective_overlap_limit=1'` |
| R22 | us-east-08a | cpu | 4 | 14GB | 40GB | none | 14400 | `XLA_FLAGS=--xla_gpu_shard_autotuning=false` |
| R23 | us-east-08a | cpu | 4 | 14GB | 40GB | none | 28800 | `XLA_FLAGS=--xla_gpu_shard_autotuning=false` |

## Argument sets

| ID | FLAGS |
| --- | --- |
| F01 | `--batch-tokens 16384` |
| F02 | `--batch-tokens 16384 --sources book code lookup mrcr` |
| F03 | `--batch-tokens 16384 --token-losses --conditions 4k full --sources book code agent` |
| F04 | `--batch-tokens 32768` |
| F05 | `--batch-tokens 32768 --log-scale 8192 0.14 1` |
| F06 | `--batch-tokens 32768 --qk 1.30 --log-scale 4608 .20 1` |
| F07 | `--conditions 4k 16k --batch-tokens 32768` |
| F08 | `--conditions 4k 16k 65k --batch-tokens 32768` |
| F09 | `--conditions 4k full --sources book code agent --context-scales 0 .25 .5 .75 .875 1 1.125 1.25 1.5 2` |
| F10 | `--conditions 4k full --sources book code agent --context-scales 0 .875 1` |
| F11 | `--conditions swapped` |
| F12 | `--conditions swapped --batch-tokens 32768` |
| F13 | `--conditions swapped --qk 1.48` |
| F14 | `--conditions swapped --qk 1.48 --batch-tokens 32768` |
| F15 | `--conditions swapped --sources book code` |
| F16 | `--log-scale 16384 .20 1 --sources book code lookup mrcr` |
| F17 | `--log-scale 16384 0.05 1 --sources book code lookup mrcr` |
| F18 | `--log-scale 16384 0.1 1 --sources book code lookup mrcr` |
| F19 | `--log-scale 16384 0.15 1 --sources book code lookup mrcr` |
| F20 | `--log-scale 16384 0.2 1` |
| F21 | `--log-scale 16384 0.2 1 --conditions swapped --sources book code` |
| F22 | `--log-scale 16384 0.2 1 --sources agent` |
| F23 | `--log-scale 16384 0.2 1 --sources book code lookup mrcr` |
| F24 | `--log-scale 16384 0.20 1` |
| F25 | `--log-scale 4608 0.05 1` |
| F26 | `--log-scale 4608 0.1 1` |
| F27 | `--log-scale 4608 0.10 1 --batch-tokens 32768` |
| F28 | `--log-scale 4608 0.2 1` |
| F29 | `--log-scale 4608 0.2 1 --batch-tokens 32768` |
| F30 | `--log-scale 4608 0.3 1` |
| F31 | `--log-scale 4608 0.3 1 --batch-tokens 32768` |
| F32 | `--log-scale 4608 0.40 1` |
| F33 | `--log-scale 65536 0.20 1` |
| F34 | `--log-scale 8192 0.14 1` |
| F35 | `--log-scale 8192 0.14 1 --batch-tokens 32768` |
| F36 | `--phase 16k --updates 1153 --at-update 8 --at-update 32 --at-update 128 --at-update 512 --at-update 1024 --long-weight 4 --wandb-mode offline --continue-after 256` |
| F37 | `--phase 16k --updates 2048 --at-update 8 --at-update 32 --at-update 128 --at-update 256 --at-update 512 --at-update 1024 --long-weight 16 --wandb-mode offline --accelerator GB200 --attention growing` |
| F38 | `--phase 16k --updates 2048 --at-update 8 --at-update 32 --at-update 128 --at-update 256 --at-update 512 --at-update 1024 --long-weight 4 --wandb-mode offline --accelerator GB200` |
| F39 | `--phase 16k --updates 256 --at-update 8 --at-update 16 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --mesh 4 1` |
| F40 | `--phase 16k --updates 256 --at-update 8 --at-update 16 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --mesh 4 1` |
| F41 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline` |
| F42 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --accelerator GB200` |
| F43 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --accelerator GB200 --mesh 4 1` |
| F44 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --mesh 4 1` |
| F45 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --mesh 4 4` |
| F46 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline` |
| F47 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --accelerator GB200` |
| F48 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 4 1` |
| F49 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --attention growing` |
| F50 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --attention growing --agent-weight 3 --code-weight 1.17` |
| F51 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --distant-factor 16` |
| F52 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --distant-factor 4` |
| F53 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --lr-multiplier 2` |
| F54 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --replay-fraction 0.02` |
| F55 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 4 --wandb-mode offline` |
| F56 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 4 --wandb-mode offline --attention growing` |
| F57 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 4 --wandb-mode offline --data-seed 169` |
| F58 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 4 --wandb-mode offline --data-seed 169 --attention growing` |
| F59 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 64 --wandb-mode offline` |
| F60 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline` |
| F61 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --data-seed 169 --attention growing` |
| F62 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --attention early --continue-after 128` |
| F63 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --attention growing` |
| F64 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --data-seed 169` |
| F65 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 1 --wandb-mode offline --continue-after 128` |
| F66 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --continue-after 128 --attention growing` |
| F67 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --continue-after 128` |
| F68 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 112 --long-weight 16 --wandb-mode offline --mesh 4 1 --attention growing` |
| F69 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 80 --at-update 96 --long-weight 16 --wandb-mode offline --mesh 4 1 --attention growing` |
| F70 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 96 --long-weight 16 --wandb-mode offline --mesh 4 1 --attention growing` |
| F71 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --mesh 1 1 --attention growing` |
| F72 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --mesh 4 1 --attention growing` |
| F73 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --mesh 4 1` |
| F74 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 1 --wandb-mode offline` |
| F75 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline` |
| F76 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --attention growing` |
| F77 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline` |
| F78 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention early` |
| F79 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing` |
| F80 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --long-pool-min 262144` |
| F81 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --tail-factor 3` |
| F82 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --tail-factor 3 --audit-tail-rows 128` |
| F83 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --mesh 4 1` |
| F84 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 64 --wandb-mode offline` |
| F85 | `--phase 65k --updates 184 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 4 --wandb-mode offline --from-16k 4 1153 --from-16k-continue-after 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 512 --from-16k-at-update 1024` |
| F86 | `--phase 65k --updates 184 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 4 --wandb-mode offline --from-16k 4 1153 --from-16k-continue-after 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 512 --from-16k-at-update 1024 --attention growing` |
| F87 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline` |
| F88 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --data-seed 169` |
| F89 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --data-seed 169 --attention growing` |
| F90 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 1 --wandb-mode offline --continue-after 128` |
| F91 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 16 --wandb-mode offline --continue-after 128 --attention growing` |
| F92 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 4 --wandb-mode offline --continue-after 128` |
| F93 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 4 --wandb-mode offline --continue-after 128 --attention growing` |
| F94 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 1 1 --attention growing` |
| F95 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 2 1 --attention growing` |
| F96 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024` |
| F97 | `--qk 1.3 --log-scale 4608 .2 1` |
| F98 | `--qk 1.3 --log-scale 4608 .20 1` |
| F99 | `--qk 1.3 --log-scale 4608 .20 1 --conditions 4k 16k --batch-tokens 32768` |
| F100 | `--qk 1.3 --log-scale 4608 .20 1 --sources book code agent` |
| F101 | `--qk 1.3 --log-scale 4608 .20 1 --token-losses` |
| F102 | `--qk 1.30 --log-scale 1536 0.105 1 --batch-tokens 32768` |
| F103 | `--qk 1.30 --log-scale 4608 .20 1` |
| F104 | `--qk 1.38 --log-scale 4608 0.14 1 --batch-tokens 32768` |
| F105 | `--qk 1.48` |
| F106 | `--qk 1.48 --batch-tokens 32768` |
| F107 | `--qk 1.48 --log-scale 16384 .2 1 --sources book code lookup mrcr` |
| F108 | `--qk 1.48 --log-scale 16384 .20 1 --conditions swapped --sources book code` |
| F109 | `--qk 1.48 --log-scale 5632 .113 1 --conditions 4k 16k 65k --batch-tokens 32768` |
| F110 | `--qk 1.48 --log-scale 5632 .113 1 --conditions swapped --sources book code` |
| F111 | `--qk 1.48 --log-scale 5632 .113 1 --sources agent` |
| F112 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr` |
| F113 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --depth-ramp -.08` |
| F114 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --depth-ramp .08` |
| F115 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --uniform-ramp -.08` |
| F116 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --uniform-ramp .08` |
| F117 | `--qk 1.48 --log-scale 8192 0.14 1 --batch-tokens 32768` |
| F118 | `--qk 1.66 --log-scale 32768 0.2025 1 --sources book code lookup mrcr` |
| F119 | `--sources agent` |
| F120 | `--sources book code agent` |
| F121 | `--sources book code lookup mrcr` |
| F122 | `--sources book code lookup mrcr --log-scale 16384 0.2 1` |
| F123 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .2 1` |
| F124 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1` |
| F125 | `--sources book code lookup mrcr --qk 1.48 --log-scale 5632 .113 1` |
| F126 | `--sources book code lookup mrcr --token-losses` |
| F127 | `--token-losses` |
| F128 | `--token-losses --conditions 4k full --sources book code agent` |
| F129 | `--token-losses --conditions 4k full --sources book code agent --batch-tokens 32768` |
| F130 | `--updates 128 --long-weight 4 --long-pool-min 262144` |
| F131 | `--updates 256 --at-update 32 --at-update 128` |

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
| K08 | `cg169-d1024-65k-x16-1024-growing-5abc5475` |
| K09 | `cg169-d1024-65k-x16-1024-growing-from128-0c8289fc` |
| K10 | `cg169-d1024-65k-x16-128-growing-98f75f67` |
| K11 | `cg169-d1024-65k-x4-1024-4c4963ec` |
| K12 | `cg169-d1024-65k-x4-1024-early-from128-0e73abfd` |
| K13 | `cg169-d1024-65k-x4-1024-from128-024c8e0d` |
| K14 | `cg169-d1024-65k-x4-1024-growing-5c6482fa` |
| K15 | `cg169-d1024-65k-x4-128-54fd1d59` |
| K16 | `cg169-d1024-65k-x4-128-early-8e15024e` |
| K17 | `cg169-d1536-16k-x1-256-n4cp1-186af3c0` |
| K18 | `cg169-d1536-16k-x16-256-n4cp1-25f40583` |
| K19 | `cg169-d1536-65k-x4-128-n4cp1-4cd795a8` |
| K20 | `cg169-d2048-16k-x1-256-gb200-4b5203ca` |
| K21 | `cg169-d2048-16k-x16-2048-growing-gb200-990270aa` |
| K22 | `cg169-d2048-16k-x16-256-gb200-e20d4b0d` |
| K23 | `cg169-d2048-16k-x4-2048-gb200-486cb765` |
| K24 | `cg169-d2048-65k-x4-512-p2048-gb200-3a5e25c1` |
| K25 | `cg169-d512-16k-x1-256-f6559370` |
| K26 | `cg169-d512-16k-x16-256-distant16-3da4ce0c` |
| K27 | `cg169-d512-16k-x16-256-distant4-81f5ab19` |
| K28 | `cg169-d512-16k-x16-256-f49dfb37` |
| K29 | `cg169-d512-16k-x16-256-growing-20bde503` |
| K30 | `cg169-d512-16k-x16-256-growing-54b8d883` |
| K31 | `cg169-d512-16k-x16-256-lr2-31bbe88a` |
| K32 | `cg169-d512-16k-x16-256-replay0p02-3697b212` |
| K33 | `cg169-d512-16k-x4-1153-from256-4824810c` |
| K34 | `cg169-d512-16k-x4-256-951ae02a` |
| K35 | `cg169-d512-16k-x4-256-growing-e47430a8` |
| K36 | `cg169-d512-16k-x64-256-9bdbc3d5` |
| K37 | `cg169-d512-65k-x1-128-de778bdb` |
| K38 | `cg169-d512-65k-x16-128-0f9db6a4` |
| K39 | `cg169-d512-65k-x16-128-growing-98f75f67` |
| K40 | `cg169-d512-65k-x4-128-54fd1d59` |
| K41 | `cg169-d512-65k-x4-184-p1153-a5c2447e` |
| K42 | `cg169-d512-65k-x4-184-p1153-growing-ed0cdeae` |
| K43 | `cg169-d512-65k-x64-128-98bff48f` |
| K44 | `cg169-d768-16k-x1-256-f6559370` |
| K45 | `cg169-d768-16k-x16-256-f49dfb37` |
| K46 | `cg169-d768-16k-x16-256-growing-20bde503` |
| K47 | `cg169-d768-16k-x4-256-951ae02a` |
| K48 | `cg169-d768-65k-x1-128-de778bdb` |
| K49 | `cg169-d768-65k-x1-384-from128-77837f35` |
| K50 | `cg169-d768-65k-x16-128-growing-98f75f67` |
| K51 | `cg169-d768-65k-x16-384-76c8b9cb` |
| K52 | `cg169-d768-65k-x16-384-growing-from128-adf862dd` |
| K53 | `cg169-d768-65k-x4-128-54fd1d59` |
| K54 | `cg169-d768-65k-x4-128-early-8e15024e` |
| K55 | `cg169-d768-65k-x4-128-growing-d1f511ff` |
| K56 | `cg169-d768-65k-x4-128-growing-pool262144-16679cbc` |
| K57 | `cg169-d768-65k-x4-128-growing-tail3-f2831894` |
| K58 | `cg169-d768-65k-x4-384-bd2fc568` |
| K59 | `cg169-d768-65k-x4-384-from128-82189c0f` |
| K60 | `cg169-d768-65k-x4-384-growing-7e3fe02f` |
| K61 | `cg169-d768-65k-x4-384-growing-from128-5e1ee3ab` |

## Training attempts

| Job | Snapshot | Profile | Workers | Size | Flags | Artifact | State |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cg169-tr1024-16-x1-a | train2 | R03 | 4×8 H100, CP1 | d1024 | F41 | K01 | succeeded |
| cg169-tr1024-16-x16-a | train2 | R03 | 4×8 H100, CP1 | d1024 | F46 | K02 | succeeded |
| cg169-tr1024-16-x16-grow-a | train7 | R03 | 4×8 H100, CP1 | d1024 | F49 | K03 | succeeded |
| cg169-tr1024-16-x4-a | train7 | R03 | 4×8 H100, CP1 | d1024 | F55 | K04 | succeeded |
| cg169-tr1024-65-x1-a | train4 | R03 | 1×8 H100, CP1 | d1024 | F74 | K06 | succeeded |
| cg169-tr1024-65-x1-to1024-a | train8 | R09 | 1×8 H100, CP1 | d1024 | F65 | K05 | succeeded |
| cg169-tr1024-65-x16-grow-a | train4 | R03 | 1×8 H100, CP1 | d1024 | F76 | K10 | succeeded |
| cg169-tr1024-65-x16-grow-seed169-to1024-a | train17 | R03 | 1×8 H100, CP1 | d1024 | F61 | – | running |
| cg169-tr1024-65-x16-grow-to1024-a | train8 | R09 | 1×8 H100, CP1 | d1024 | F66 | K09 | succeeded |
| cg169-tr1024-65-x16-std-to1024-a | train10 | R03 | 1×8 H100, CP1 | d1024 | F60 | – | running |
| cg169-tr1024-65-x4-a | train7 | R03 | 1×8 H100, CP1 | d1024 | F77 | K15 | succeeded |
| cg169-tr1024-65-x4-early-a | train13 | R03 | 1×8 H100, CP1 | d1024 | F78 | K16 | succeeded |
| cg169-tr1024-65-x4-early-to1024-a | train14 | R03 | 1×8 H100, CP1 | d1024 | F62 | – | running |
| cg169-tr1024-65-x4-grow-to1024-a | train10 | R03 | 1×8 H100, CP1 | d1024 | F63 | K14 | succeeded |
| cg169-tr1024-65-x4-seed169-to1024-a | train17 | R03 | 1×8 H100, CP1 | d1024 | F64 | – | running |
| cg169-tr1024-65-x4-to1024-a | train8 | R09 | 1×8 H100, CP1 | d1024 | F67 | K13 | succeeded |
| cg169-tr1536-16-x1-a | train2 | R03 | 8×8 H100, CP1 | d1536 | F41 | – | killed |
| cg169-tr1536-16-x1-b | train2 | R07 | 8×8 H100, CP1 | d1536 | F41 | – | killed |
| cg169-tr1536-16-x1-block-a | train7 | R08 | 4×8 H100, CP1 | d1536 | F39 | K17 | succeeded |
| cg169-tr1536-16-x1-c | train6 | R07 | 4×8 H100, CP1 | d1536 | F44 | – | killed |
| cg169-tr1536-16-x1-cp4-a | train7 | R07 | 4×8 H100, CP4 | d1536 | F45 | – | killed |
| cg169-tr1536-16-x1-d | train6 | R06 | 4×8 H100, CP1 | d1536 | F44 | – | killed |
| cg169-tr1536-16-x1-gb-a | train7 | R22 | 8×4 GB200, CP1 | d1536 | F43 | – | killed |
| cg169-tr1536-16-x16-block-a | train7 | R08 | 4×8 H100, CP1 | d1536 | F40 | K18 | succeeded |
| cg169-tr1536-16-x16-gb-a | train7 | R22 | 8×4 GB200, CP1 | d1536 | F48 | – | killed |
| cg169-tr1536-65-x16-grow-n1-gb-a | train15 | R22 | 2×4 GB200, CP1 | d1536 | F94 | – | running |
| cg169-tr1536-65-x16-grow-n2-gb-a | train15 | R22 | 4×4 GB200, CP1 | d1536 | F95 | – | killed |
| cg169-tr1536-65-x16-grow-nolt-cp1-a | train15 | R05 | 4×8 H100, CP1 | d1536 | F68 | – | killed |
| cg169-tr1536-65-x16-grow-serial-cp1-b | train15 | R21 | 4×8 H100, CP1 | d1536 | F70 | – | killed |
| cg169-tr1536-65-x16-grow-serial-cp1-c | train15 | R04 | 4×8 H100, CP1 | d1536 | F69 | – | killed |
| cg169-tr1536-65-x16-grow-serial-cp1-n1-a | train15 | R04 | 1×8 H100, CP1 | d1536 | F71 | – | killed |
| cg169-tr1536-65-x16-grow-sync-cp1-a | train15 | R08 | 4×8 H100, CP1 | d1536 | F72 | – | killed |
| cg169-tr1536-65-x4-block-a | train7 | R08 | 4×8 H100, CP4 | d1536 | F77 | – | killed |
| cg169-tr1536-65-x4-cp1-a | train13 | R08 | 4×8 H100, CP1 | d1536 | F83 | – | killed |
| cg169-tr1536-65-x4-sync-cp1-a | train15 | R08 | 4×8 H100, CP1 | d1536 | F73 | K19 | succeeded |
| cg169-tr2048-16-x1-gb-a | train7 | R22 | 16×4 GB200, CP1 | d2048 | F42 | K20 | succeeded |
| cg169-tr2048-16-x16-gb-a | train7 | R22 | 16×4 GB200, CP1 | d2048 | F47 | K22 | succeeded |
| cg169-tr2048-16-x16-grow-to2048-gb-a | train8 | R23 | 16×4 GB200, CP1 | d2048 | F37 | K21 | succeeded |
| cg169-tr2048-16-x4-to2048-gb-a | train8 | R23 | 16×4 GB200, CP1 | d2048 | F38 | K23 | succeeded |
| cg169-tr2048-65-x4-to512-gb-a | train10 | R22 | 16×4 GB200, CP1 | d2048 | F96 | – | running |
| cg169-tr512-16-x1-a | train2 | R03 | 1×8 H100, CP1 | d512 | F41 | K25 | succeeded |
| cg169-tr512-16-x16-a | train2 | R03 | 1×8 H100, CP1 | d512 | F46 | K28 | succeeded |
| cg169-tr512-16-x16-agent-a | train7 | R03 | 1×8 H100, CP1 | d512 | F50 | K30 | succeeded |
| cg169-tr512-16-x16-dist16-a | train5 | R03 | 1×8 H100, CP1 | d512 | F51 | K26 | succeeded |
| cg169-tr512-16-x16-dist4-a | train5 | R03 | 1×8 H100, CP1 | d512 | F52 | K27 | succeeded |
| cg169-tr512-16-x16-grow-a | train4 | R03 | 1×8 H100, CP1 | d512 | F49 | K29 | succeeded |
| cg169-tr512-16-x16-lr2-a | train10 | R03 | 1×8 H100, CP1 | d512 | F53 | K31 | succeeded |
| cg169-tr512-16-x16-replay-a | train11 | R03 | 1×8 H100, CP1 | d512 | F54 | K32 | succeeded |
| cg169-tr512-16-x4-a | train4 | R03 | 1×8 H100, CP1 | d512 | F55 | K34 | succeeded |
| cg169-tr512-16-x4-grow-a | train17 | R03 | 1×8 H100, CP1 | d512 | F56 | K35 | succeeded |
| cg169-tr512-16-x4-grow-s169-a | train17 | R03 | 1×8 H100, CP1 | d512 | F58 | – | running |
| cg169-tr512-16-x4-std-s169-a | train17 | R03 | 1×8 H100, CP1 | d512 | F57 | – | running |
| cg169-tr512-16-x4-to1153-a | train13 | R03 | 1×8 H100, CP1 | d512 | F36 | K33 | succeeded |
| cg169-tr512-16-x64-a | train4 | R03 | 1×8 H100, CP1 | d512 | F59 | K36 | succeeded |
| cg169-tr512-65-x1-a | train2 | R03 | 1×8 H100, CP1 | d512 | F74 | K37 | succeeded |
| cg169-tr512-65-x16-a | train2 | R03 | 1×8 H100, CP1 | d512 | F75 | K38 | succeeded |
| cg169-tr512-65-x16-grow-a | train4 | R03 | 1×8 H100, CP1 | d512 | F76 | K39 | succeeded |
| cg169-tr512-65-x4-a | train4 | R03 | 1×8 H100, CP1 | d512 | F77 | K40 | succeeded |
| cg169-tr512-65-x4-full-a | train14 | R03 | 1×8 H100, CP1 | d512 | F85 | K41 | succeeded |
| cg169-tr512-65-x4-grow-full-a | train14 | R03 | 1×8 H100, CP1 | d512 | F86 | K42 | succeeded |
| cg169-tr512-65-x64-a | train4 | R03 | 1×8 H100, CP1 | d512 | F84 | K43 | succeeded |
| cg169-tr512-base-a | train1 | R02 | 1×8 H100, CP1 | d512 | F131 | – | failed |
| cg169-tr768-16-x1-a | train2 | R03 | 2×8 H100, CP1 | d768 | F41 | K44 | succeeded |
| cg169-tr768-16-x16-a | train2 | R03 | 2×8 H100, CP1 | d768 | F46 | K45 | succeeded |
| cg169-tr768-16-x16-grow-a | train7 | R03 | 2×8 H100, CP1 | d768 | F49 | K46 | succeeded |
| cg169-tr768-16-x4-a | train7 | R03 | 2×8 H100, CP1 | d768 | F55 | K47 | succeeded |
| cg169-tr768-65-x1-a | train4 | R03 | 1×8 H100, CP1 | d768 | F74 | K48 | succeeded |
| cg169-tr768-65-x1-to384-a | train8 | R03 | 1×8 H100, CP1 | d768 | F90 | K49 | succeeded |
| cg169-tr768-65-x16-grow-a | train4 | R03 | 1×8 H100, CP1 | d768 | F76 | K50 | succeeded |
| cg169-tr768-65-x16-grow-to384-a | train8 | R03 | 1×8 H100, CP1 | d768 | F91 | K52 | succeeded |
| cg169-tr768-65-x16-to384-a | train10 | R03 | 1×8 H100, CP1 | d768 | F87 | K51 | succeeded |
| cg169-tr768-65-x4-a | train7 | R03 | 1×8 H100, CP1 | d768 | F77 | K53 | succeeded |
| cg169-tr768-65-x4-early-a | train13 | R03 | 1×8 H100, CP1 | d768 | F78 | K54 | succeeded |
| cg169-tr768-65-x4-grow-a | train7 | R03 | 1×8 H100, CP1 | d768 | F79 | K55 | succeeded |
| cg169-tr768-65-x4-grow-pool262144-a | train16 | R03 | 1×8 H100, CP1 | d768 | F80 | K56 | succeeded |
| cg169-tr768-65-x4-grow-seed169-a | train12 | R03 | 1×8 H100, CP1 | d768 | F89 | K60 | succeeded |
| cg169-tr768-65-x4-grow-tail3-a | train12 | R03 | 1×8 H100, CP1 | d768 | F81 | K57 | succeeded |
| cg169-tr768-65-x4-grow-to384-a | train10 | R03 | 1×8 H100, CP1 | d768 | F93 | K61 | succeeded |
| cg169-tr768-65-x4-seed169-a | train12 | R03 | 1×8 H100, CP1 | d768 | F88 | K58 | succeeded |
| cg169-tr768-65-x4-to384-a | train8 | R03 | 1×8 H100, CP1 | d768 | F92 | K59 | succeeded |

## CPU checks

| Job | Snapshot | Profile | Cmd | Size | Flags | State |
| --- | --- | --- | --- | --- | --- | --- |
| cg169-audit-pool-d768-a | train17 | R01 | P | d768 | F130 | succeeded |
| cg169-audit-tail-d768-a | train12 | R10 | A | d768 | F82 | succeeded |

## Evaluation attempts

| Job | Snapshot | Profile | Cmd | Panel | Size | Stage | Flags | K/STEP | State |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cg169-agdev-d1024-65x16gr-u1024-a | eval12 | R15 | G | D04 | d1024 | ctx65k | F109 | K09/40536 | succeeded |
| cg169-agdev-d1024-65x4-u1024-a | eval12 | R15 | G | D04 | d1024 | ctx65k | F08 | K13/40536 | succeeded |
| cg169-agdev-d2048-16x16g-u2048-a | eval12 | R12 | G | D04 | d2048 | ctx16k | F99 | K21/222836 | succeeded |
| cg169-agdev-d2048-16x4-u2048-a | eval12 | R12 | G | D04 | d2048 | ctx16k | F07 | K23/222836 | succeeded |
| cg169-agdev-q2b-a | eval12 | R17 | G | D04 | 2B | qwen | F08 | – | succeeded |
| cg169-agdev-q35-a | eval12 | R11 | G | D04 | 35B-A3B | qwen | F08 | – | running |
| cg169-b262-d1536-262-a | eval8 | R16 | M | D09 | d1536 | ctx262k | – | – | succeeded |
| cg169-b262-d1536-65-a | eval8 | R16 | M | D09 | d1536 | ctx65k | – | – | succeeded |
| cg169-b262-d1536-65l200-a | eval8 | R16 | M | D09 | d1536 | ctx65k | F33 | – | succeeded |
| cg169-c16-d1536-16-a | eval8 | R16 | C | D05 | d1536 | ctx16k | – | – | succeeded |
| cg169-c16-d1536-262-a | eval8 | R16 | C | D05 | d1536 | ctx262k | – | – | succeeded |
| cg169-c16-d1536-4-a | eval8 | R16 | C | D05 | d1536 | ctx4k | – | – | succeeded |
| cg169-c16-d1536-65-a | eval8 | R16 | C | D05 | d1536 | ctx65k | – | – | succeeded |
| cg169-c16-q08-a | eval8 | R19 | C | D05 | 0.8B | qwen | – | – | succeeded |
| cg169-c16-q2b-a | eval8 | R19 | C | D05 | 2B | qwen | – | – | succeeded |
| cg169-c65-d1536-16-a | eval8 | R16 | C | D06 | d1536 | ctx16k | – | – | succeeded |
| cg169-c65-d1536-16l200-a | eval8 | R16 | C | D06 | d1536 | ctx16k | F24 | – | succeeded |
| cg169-c65-d1536-262-a | eval8 | R16 | C | D06 | d1536 | ctx262k | – | – | succeeded |
| cg169-c65-d1536-65-a | eval8 | R16 | C | D06 | d1536 | ctx65k | – | – | succeeded |
| cg169-c65-q08-a | eval8 | R19 | C | D06 | 0.8B | qwen | – | – | succeeded |
| cg169-c65-q2b-a | eval8 | R19 | C | D06 | 2B | qwen | – | – | succeeded |
| cg169-e16-d1024-16-a | eval1 | R18 | M | D01 | d1024 | ctx16k | – | – | failed |
| cg169-e16-d1024-16-b | eval2 | R18 | M | D01 | d1024 | ctx16k | F04 | – | succeeded |
| cg169-e16-d1024-262-a | eval1 | R18 | M | D01 | d1024 | ctx262k | – | – | failed |
| cg169-e16-d1024-262-b | eval2 | R18 | M | D01 | d1024 | ctx262k | F04 | – | succeeded |
| cg169-e16-d1024-4-a | eval1 | R18 | M | D01 | d1024 | ctx4k | – | – | failed |
| cg169-e16-d1024-4-b | eval2 | R18 | M | D01 | d1024 | ctx4k | F04 | – | succeeded |
| cg169-e16-d1024-4q148-a | eval1 | R18 | M | D01 | d1024 | ctx4k | F105 | – | failed |
| cg169-e16-d1024-4q148-b | eval2 | R18 | M | D01 | d1024 | ctx4k | F106 | – | succeeded |
| cg169-e16-d1024-65-a | eval1 | R18 | M | D01 | d1024 | ctx65k | – | – | failed |
| cg169-e16-d1024-65-b | eval2 | R18 | M | D01 | d1024 | ctx65k | F04 | – | succeeded |
| cg169-e16-d1536-16-a | eval5 | R16 | M | D01 | d1536 | ctx16k | F04 | – | succeeded |
| cg169-e16-d1536-262-a | eval5 | R16 | M | D01 | d1536 | ctx262k | F04 | – | succeeded |
| cg169-e16-d1536-4-a | eval3 | R16 | M | D01 | d1536 | ctx4k | F04 | – | succeeded |
| cg169-e16-d1536-4q148-a | eval3 | R16 | M | D01 | d1536 | ctx4k | F106 | – | succeeded |
| cg169-e16-d1536-65-a | eval5 | R16 | M | D01 | d1536 | ctx65k | F04 | – | succeeded |
| cg169-e16-d2048-4-a | eval3 | R13 | M | D01 | d2048 | ctx4k | – | – | succeeded |
| cg169-e16-d2048-4q148-a | eval6 | R13 | M | D01 | d2048 | ctx4k | F105 | – | succeeded |
| cg169-e16-d512-16-a | eval1 | R18 | M | D01 | d512 | ctx16k | – | – | succeeded |
| cg169-e16-d512-262-a | eval1 | R18 | M | D01 | d512 | ctx262k | – | – | succeeded |
| cg169-e16-d512-4-a | eval1 | R18 | M | D01 | d512 | ctx4k | – | – | succeeded |
| cg169-e16-d512-4q148-a | eval1 | R18 | M | D01 | d512 | ctx4k | F105 | – | succeeded |
| cg169-e16-d512-65-a | eval1 | R18 | M | D01 | d512 | ctx65k | – | – | succeeded |
| cg169-e16-d768-16-a | eval1 | R18 | M | D01 | d768 | ctx16k | – | – | succeeded |
| cg169-e16-d768-262-a | eval1 | R18 | M | D01 | d768 | ctx262k | – | – | succeeded |
| cg169-e16-d768-4-a | eval1 | R18 | M | D01 | d768 | ctx4k | – | – | succeeded |
| cg169-e16-d768-4q148-a | eval1 | R18 | M | D01 | d768 | ctx4k | F105 | – | succeeded |
| cg169-e16-d768-65-a | eval1 | R18 | M | D01 | d768 | ctx65k | – | – | succeeded |
| cg169-e16-q08-a | eval1 | R20 | M | D01 | 0.8B | qwen | – | – | failed |
| cg169-e16-q08-b | eval1 | R19 | M | D01 | 0.8B | qwen | – | – | failed |
| cg169-e16-q08-c | eval2 | R19 | M | D01 | 0.8B | qwen | – | – | succeeded |
| cg169-e16-q2b-a | eval2 | R14 | M | D01 | 2B | qwen | – | – | succeeded |
| cg169-e16-q35-a | eval7 | R11 | M | D01 | 35B-A3B | qwen | F01 | – | succeeded |
| cg169-e16-q9b-a | eval2 | R14 | M | D01 | 9B | qwen | – | – | succeeded |
| cg169-e65-d1024-16-a | eval4 | R18 | M | D02 | d1024 | ctx16k | F121 | – | succeeded |
| cg169-e65-d1024-262-a | eval4 | R18 | M | D02 | d1024 | ctx262k | F121 | – | succeeded |
| cg169-e65-d1024-4-a | eval4 | R18 | M | D02 | d1024 | ctx4k | F121 | – | succeeded |
| cg169-e65-d1024-65-a | eval4 | R18 | M | D02 | d1024 | ctx65k | F121 | – | succeeded |
| cg169-e65-d1536-16-a | eval5 | R16 | M | D02 | d1536 | ctx16k | F121 | – | succeeded |
| cg169-e65-d1536-262-a | eval5 | R16 | M | D02 | d1536 | ctx262k | F121 | – | succeeded |
| cg169-e65-d1536-4-a | eval4 | R16 | M | D02 | d1536 | ctx4k | F121 | – | succeeded |
| cg169-e65-d1536-65-a | eval5 | R16 | M | D02 | d1536 | ctx65k | F121 | – | succeeded |
| cg169-e65-d2048-4-a | eval4 | R13 | M | D02 | d2048 | ctx4k | F121 | – | succeeded |
| cg169-e65-d512-16-a | eval2 | R18 | M | D02 | d512 | ctx16k | F121 | – | succeeded |
| cg169-e65-d512-262-a | eval2 | R18 | M | D02 | d512 | ctx262k | F121 | – | succeeded |
| cg169-e65-d512-4-a | eval2 | R18 | M | D02 | d512 | ctx4k | F121 | – | succeeded |
| cg169-e65-d512-65-a | eval2 | R18 | M | D02 | d512 | ctx65k | F121 | – | succeeded |
| cg169-e65-d768-16-a | eval2 | R18 | M | D02 | d768 | ctx16k | F121 | – | succeeded |
| cg169-e65-d768-262-a | eval2 | R18 | M | D02 | d768 | ctx262k | F121 | – | succeeded |
| cg169-e65-d768-4-a | eval2 | R18 | M | D02 | d768 | ctx4k | F121 | – | succeeded |
| cg169-e65-d768-65-a | eval2 | R18 | M | D02 | d768 | ctx65k | F121 | – | succeeded |
| cg169-e65-q08-a | eval2 | R19 | M | D02 | 0.8B | qwen | F121 | – | failed |
| cg169-e65-q08-b | eval5 | R19 | M | D02 | 0.8B | qwen | F121 | – | succeeded |
| cg169-e65-q2b-a | eval2 | R19 | M | D02 | 2B | qwen | F121 | – | failed |
| cg169-e65-q2b-b | eval5 | R19 | M | D02 | 2B | qwen | F121 | – | succeeded |
| cg169-e65-q35-a | eval11 | R11 | M | D02 | 35B-A3B | qwen | F02 | – | succeeded |
| cg169-eB262-q2b-a | eval8 | R19 | M | D09 | 2B | qwen | – | – | succeeded |
| cg169-eH16-d2048-16x16g-u2048-a | eval11 | R13 | M | D07 | d2048 | ctx16k | F100 | K21/222836 | succeeded |
| cg169-eH16-d2048-16x16g-u256-a | eval11 | R13 | M | D07 | d2048 | ctx16k | F100 | K21/221044 | succeeded |
| cg169-eH16-d2048-16x4-u2048-a | eval11 | R13 | M | D07 | d2048 | ctx16k | F120 | K23/222836 | succeeded |
| cg169-eH16-d2048-16x4-u256-a | eval11 | R13 | M | D07 | d2048 | ctx16k | F120 | K23/221044 | succeeded |
| cg169-eH16-q2b-a | eval11 | R19 | M | D07 | 2B | qwen | F120 | – | succeeded |
| cg169-eH16-q35-a | eval11 | R11 | M | D07 | 35B-A3B | qwen | F120 | – | succeeded |
| cg169-eH65-q08-a | eval6 | R19 | M | D08 | 0.8B | qwen | – | – | succeeded |
| cg169-eH65-q2b-a | eval6 | R19 | M | D08 | 2B | qwen | – | – | succeeded |
| cg169-ea65-d1024-16-a | eval5 | R18 | M | D03 | d1024 | ctx16k | – | – | succeeded |
| cg169-ea65-d1024-262-a | eval5 | R18 | M | D03 | d1024 | ctx262k | – | – | succeeded |
| cg169-ea65-d1024-4-a | eval5 | R18 | M | D03 | d1024 | ctx4k | – | – | succeeded |
| cg169-ea65-d1024-65-a | eval5 | R18 | M | D03 | d1024 | ctx65k | – | – | succeeded |
| cg169-ea65-d1536-16-a | eval5 | R16 | M | D03 | d1536 | ctx16k | – | – | succeeded |
| cg169-ea65-d1536-262-a | eval5 | R16 | M | D03 | d1536 | ctx262k | – | – | succeeded |
| cg169-ea65-d1536-4-a | eval5 | R16 | M | D03 | d1536 | ctx4k | – | – | succeeded |
| cg169-ea65-d1536-65-a | eval5 | R16 | M | D03 | d1536 | ctx65k | – | – | succeeded |
| cg169-ea65-d512-16-a | eval5 | R18 | M | D03 | d512 | ctx16k | – | – | succeeded |
| cg169-ea65-d512-262-a | eval5 | R18 | M | D03 | d512 | ctx262k | – | – | succeeded |
| cg169-ea65-d512-4-a | eval5 | R18 | M | D03 | d512 | ctx4k | – | – | succeeded |
| cg169-ea65-d512-65-a | eval5 | R18 | M | D03 | d512 | ctx65k | – | – | succeeded |
| cg169-ea65-d768-16-a | eval5 | R18 | M | D03 | d768 | ctx16k | – | – | succeeded |
| cg169-ea65-d768-262-a | eval5 | R18 | M | D03 | d768 | ctx262k | – | – | succeeded |
| cg169-ea65-d768-4-a | eval5 | R18 | M | D03 | d768 | ctx4k | – | – | succeeded |
| cg169-ea65-d768-65-a | eval5 | R18 | M | D03 | d768 | ctx65k | – | – | succeeded |
| cg169-ea65-q08-a | eval5 | R19 | M | D03 | 0.8B | qwen | – | – | succeeded |
| cg169-ea65-q2b-a | eval5 | R19 | M | D03 | 2B | qwen | – | – | succeeded |
| cg169-h65-d1536-16-a | eval6 | R16 | M | D08 | d1536 | ctx16k | – | – | succeeded |
| cg169-h65-d1536-16l200-a | eval6 | R16 | M | D08 | d1536 | ctx16k | F20 | – | succeeded |
| cg169-h65-d1536-65-a | eval6 | R16 | M | D08 | d1536 | ctx65k | – | – | succeeded |
| cg169-l16-d1024-16f4608a100-a | eval6 | R16 | M | D01 | d1024 | ctx16k | F27 | – | succeeded |
| cg169-l16-d1024-16x16-u256-a | eval11 | R18 | M | D01 | d1024 | ctx16k | F09 | K02/30808 | succeeded |
| cg169-l16-d1024-4f4608a200-a | eval6 | R18 | M | D01 | d1024 | ctx4k | F29 | – | succeeded |
| cg169-l16-d1024-4f4608a300-a | eval6 | R18 | M | D01 | d1024 | ctx4k | F31 | – | succeeded |
| cg169-l16-d1536-16f4608a100-a | eval6 | R16 | M | D01 | d1536 | ctx16k | F27 | – | succeeded |
| cg169-l16-d1536-16f8192a140-a | eval8 | R16 | M | D01 | d1536 | ctx16k | F05 | – | succeeded |
| cg169-l16-d1536-4f4608a200-a | eval6 | R16 | M | D01 | d1536 | ctx4k | F29 | – | succeeded |
| cg169-l16-d1536-4f4608a300-a | eval6 | R16 | M | D01 | d1536 | ctx4k | F31 | – | succeeded |
| cg169-l16-d2048-16x16-u256-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F10 | K22/221044 | succeeded |
| cg169-l16-d2048-4f4608a200-a | eval6 | R13 | M | D01 | d2048 | ctx4k | F28 | – | succeeded |
| cg169-l16-d2048-4f4608a300-a | eval6 | R13 | M | D01 | d2048 | ctx4k | F30 | – | succeeded |
| cg169-l16-d2048-4f4608a400-a | eval8 | R13 | M | D01 | d2048 | ctx4k | F32 | – | succeeded |
| cg169-l16-d512-16f4608a100-a | eval6 | R18 | M | D01 | d512 | ctx16k | F26 | – | succeeded |
| cg169-l16-d512-16f4608a200-a | eval6 | R18 | M | D01 | d512 | ctx16k | F28 | – | succeeded |
| cg169-l16-d512-16f4608a50-a | eval6 | R18 | M | D01 | d512 | ctx16k | F25 | – | succeeded |
| cg169-l16-d512-16x16-u256-a | eval11 | R18 | M | D01 | d512 | ctx16k | F09 | K28/4186 | succeeded |
| cg169-l16-d512-4f4608a100-a | eval6 | R18 | M | D01 | d512 | ctx4k | F26 | – | succeeded |
| cg169-l16-d512-4f4608a200-a | eval6 | R18 | M | D01 | d512 | ctx4k | F28 | – | succeeded |
| cg169-l16-d512-4f4608a50-a | eval6 | R18 | M | D01 | d512 | ctx4k | F25 | – | succeeded |
| cg169-l16-d768-16f4608a100-a | eval6 | R18 | M | D01 | d768 | ctx16k | F26 | – | succeeded |
| cg169-l16-d768-16f4608a200-a | eval6 | R18 | M | D01 | d768 | ctx16k | F28 | – | succeeded |
| cg169-l16-d768-4f4608a100-a | eval6 | R18 | M | D01 | d768 | ctx4k | F26 | – | succeeded |
| cg169-l16-d768-4f4608a200-a | eval6 | R18 | M | D01 | d768 | ctx4k | F28 | – | succeeded |
| cg169-l65-d1024-16f16384a200-a | eval6 | R18 | M | D02 | d1024 | ctx16k | F16 | – | succeeded |
| cg169-l65-d1536-16f16384a100-a | eval6 | R16 | M | D02 | d1536 | ctx16k | F18 | – | succeeded |
| cg169-l65-d1536-16f16384a150-a | eval6 | R16 | M | D02 | d1536 | ctx16k | F19 | – | succeeded |
| cg169-l65-d1536-16f16384a200-a | eval6 | R16 | M | D02 | d1536 | ctx16k | F23 | – | succeeded |
| cg169-l65-d1536-16f16384a50-a | eval6 | R16 | M | D02 | d1536 | ctx16k | F17 | – | succeeded |
| cg169-l65-d2048-16x4-u2048-a0-a | eval11 | R13 | M | D02 | d2048 | ctx16k | F121 | K23/222836 | succeeded |
| cg169-l65-d2048-16x4-u2048-a20-a | eval11 | R13 | M | D02 | d2048 | ctx16k | F122 | K23/222836 | succeeded |
| cg169-l65-d2048-16x4-u256-a0-a | eval11 | R13 | M | D02 | d2048 | ctx16k | F121 | K23/221044 | succeeded |
| cg169-l65-d2048-16x4-u256-a20-a | eval11 | R13 | M | D02 | d2048 | ctx16k | F122 | K23/221044 | succeeded |
| cg169-l65-d512-16f16384a200-a | eval6 | R18 | M | D02 | d512 | ctx16k | F16 | – | succeeded |
| cg169-l65-d768-16f16384a200-a | eval6 | R18 | M | D02 | d768 | ctx16k | F16 | – | succeeded |
| cg169-la65-d1536-16f16384a200-a | eval6 | R16 | M | D03 | d1536 | ctx16k | F24 | – | succeeded |
| cg169-o16-d1536-16-a | eval6 | R16 | M | D10 | d1536 | ctx16k | F04 | – | succeeded |
| cg169-o16-d1536-4-a | eval6 | R16 | M | D10 | d1536 | ctx4k | F04 | – | succeeded |
| cg169-o16-d2048-16x16g-u2048-a | eval11 | R13 | M | D10 | d2048 | ctx16k | F98 | K21/222836 | succeeded |
| cg169-o16-d2048-16x4-u2048-a | eval11 | R13 | M | D10 | d2048 | ctx16k | – | K23/222836 | succeeded |
| cg169-o16-q08-a | eval6 | R19 | M | D10 | 0.8B | qwen | – | – | succeeded |
| cg169-o16-q2b-a | eval6 | R19 | M | D10 | 2B | qwen | – | – | succeeded |
| cg169-o262-d1536-262-a | eval6 | R16 | M | D11 | d1536 | ctx262k | – | – | succeeded |
| cg169-o262-d1536-65-a | eval6 | R16 | M | D11 | d1536 | ctx65k | – | – | succeeded |
| cg169-o262-d1536-65l200-a | eval6 | R16 | M | D11 | d1536 | ctx65k | F33 | – | succeeded |
| cg169-o65-d1536-16-a | eval6 | R16 | M | D12 | d1536 | ctx16k | – | – | succeeded |
| cg169-o65-d1536-16l200-a | eval6 | R16 | M | D12 | d1536 | ctx16k | F20 | – | succeeded |
| cg169-o65-d1536-262-a | eval6 | R16 | M | D12 | d1536 | ctx262k | – | – | succeeded |
| cg169-o65-d1536-4-a | eval6 | R16 | M | D12 | d1536 | ctx4k | – | – | succeeded |
| cg169-o65-d1536-65-a | eval6 | R16 | M | D12 | d1536 | ctx65k | – | – | succeeded |
| cg169-o65-q08-a | eval6 | R19 | M | D12 | 0.8B | qwen | – | – | succeeded |
| cg169-o65-q2b-a | eval6 | R19 | M | D12 | 2B | qwen | – | – | succeeded |
| cg169-p16-d1024-16x1-u128-a | eval4 | R18 | M | D01 | d1024 | ctx16k | F04 | K01/30680 | succeeded |
| cg169-p16-d1024-16x1-u256-a | eval4 | R18 | M | D01 | d1024 | ctx16k | F04 | K01/30808 | succeeded |
| cg169-p16-d1024-16x1-u32-a | eval4 | R18 | M | D01 | d1024 | ctx16k | F04 | K01/30584 | succeeded |
| cg169-p16-d1024-16x1-u8-a | eval4 | R18 | M | D01 | d1024 | ctx16k | F04 | K01/30560 | succeeded |
| cg169-p16-d1024-16x16-u128-a | eval4 | R18 | M | D01 | d1024 | ctx16k | F04 | K02/30680 | succeeded |
| cg169-p16-d1024-16x16-u256-a | eval4 | R18 | M | D01 | d1024 | ctx16k | F04 | K02/30808 | succeeded |
| cg169-p16-d1024-16x16-u32-a | eval4 | R18 | M | D01 | d1024 | ctx16k | F04 | K02/30584 | succeeded |
| cg169-p16-d1024-16x16-u8-a | eval4 | R18 | M | D01 | d1024 | ctx16k | F04 | K02/30560 | succeeded |
| cg169-p16-d1024-16x16g-u128-a | eval8 | R18 | M | D01 | d1024 | ctx16k | F06 | K03/30680 | succeeded |
| cg169-p16-d1024-16x16g-u256-a | eval8 | R18 | M | D01 | d1024 | ctx16k | F06 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16g-u32-a | eval8 | R18 | M | D01 | d1024 | ctx16k | F06 | K03/30584 | succeeded |
| cg169-p16-d1024-16x16g-u8-a | eval8 | R18 | M | D01 | d1024 | ctx16k | F06 | K03/30560 | succeeded |
| cg169-p16-d1024-16x16ge-u256-a | eval11 | R18 | M | D01 | d1024 | ctx16k | F102 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16gf-u256-a | eval11 | R18 | M | D01 | d1024 | ctx16k | F117 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16gm-u256-a | eval11 | R18 | M | D01 | d1024 | ctx16k | F104 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16gx-u256-a | eval11 | R18 | M | D01 | d1024 | ctx16k | F106 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16tail-u256-a | eval8 | R18 | M | D01 | d1024 | ctx16k | F35 | K02/30808 | succeeded |
| cg169-p16-d1024-16x4-u128-a | eval8 | R18 | M | D01 | d1024 | ctx16k | F04 | K04/30680 | succeeded |
| cg169-p16-d1024-16x4-u256-a | eval8 | R18 | M | D01 | d1024 | ctx16k | F04 | K04/30808 | succeeded |
| cg169-p16-d1024-16x4-u32-a | eval8 | R18 | M | D01 | d1024 | ctx16k | F04 | K04/30584 | succeeded |
| cg169-p16-d1024-16x4-u8-a | eval8 | R18 | M | D01 | d1024 | ctx16k | F04 | K04/30560 | succeeded |
| cg169-p16-d1536-16x1-u128-a | eval8 | R16 | M | D01 | d1536 | ctx16k | F04 | K17/90895 | succeeded |
| cg169-p16-d1536-16x1-u256-a | eval8 | R16 | M | D01 | d1536 | ctx16k | F04 | K17/91023 | succeeded |
| cg169-p16-d1536-16x1-u32-a | eval8 | R16 | M | D01 | d1536 | ctx16k | F04 | K17/90799 | succeeded |
| cg169-p16-d1536-16x1-u8-a | eval8 | R16 | M | D01 | d1536 | ctx16k | F04 | K17/90775 | succeeded |
| cg169-p16-d1536-16x16-u128-a | eval8 | R16 | M | D01 | d1536 | ctx16k | F04 | K18/90895 | succeeded |
| cg169-p16-d1536-16x16-u256-a | eval8 | R16 | M | D01 | d1536 | ctx16k | F04 | K18/91023 | succeeded |
| cg169-p16-d1536-16x16-u32-a | eval8 | R16 | M | D01 | d1536 | ctx16k | F04 | K18/90799 | succeeded |
| cg169-p16-d1536-16x16-u8-a | eval8 | R16 | M | D01 | d1536 | ctx16k | F04 | K18/90775 | succeeded |
| cg169-p16-d2048-16x1-u128-a | eval8 | R13 | M | D01 | d2048 | ctx16k | – | K20/220916 | succeeded |
| cg169-p16-d2048-16x1-u256-a | eval8 | R13 | M | D01 | d2048 | ctx16k | – | K20/221044 | succeeded |
| cg169-p16-d2048-16x1-u32-a | eval8 | R13 | M | D01 | d2048 | ctx16k | – | K20/220820 | succeeded |
| cg169-p16-d2048-16x1-u8-a | eval8 | R13 | M | D01 | d2048 | ctx16k | – | K20/220796 | succeeded |
| cg169-p16-d2048-16x16-u128-a | eval8 | R13 | M | D01 | d2048 | ctx16k | – | K22/220916 | succeeded |
| cg169-p16-d2048-16x16-u256-a | eval8 | R13 | M | D01 | d2048 | ctx16k | – | K22/221044 | succeeded |
| cg169-p16-d2048-16x16-u32-a | eval8 | R13 | M | D01 | d2048 | ctx16k | – | K22/220820 | succeeded |
| cg169-p16-d2048-16x16-u8-a | eval8 | R13 | M | D01 | d2048 | ctx16k | – | K22/220796 | succeeded |
| cg169-p16-d2048-16x16g-u1024-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F101 | K21/221812 | succeeded |
| cg169-p16-d2048-16x16g-u128-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F101 | K21/220916 | succeeded |
| cg169-p16-d2048-16x16g-u2048-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F101 | K21/222836 | succeeded |
| cg169-p16-d2048-16x16g-u256-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F101 | K21/221044 | succeeded |
| cg169-p16-d2048-16x16g-u32-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F101 | K21/220820 | succeeded |
| cg169-p16-d2048-16x16g-u512-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F101 | K21/221300 | succeeded |
| cg169-p16-d2048-16x16g-u8-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F101 | K21/220796 | succeeded |
| cg169-p16-d2048-16x4-u1024-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F127 | K23/221812 | succeeded |
| cg169-p16-d2048-16x4-u128-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F127 | K23/220916 | succeeded |
| cg169-p16-d2048-16x4-u2048-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F127 | K23/222836 | succeeded |
| cg169-p16-d2048-16x4-u256-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F127 | K23/221044 | succeeded |
| cg169-p16-d2048-16x4-u32-a | eval8 | R13 | M | D01 | d2048 | ctx16k | – | K23/220820 | succeeded |
| cg169-p16-d2048-16x4-u512-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F127 | K23/221300 | succeeded |
| cg169-p16-d2048-16x4-u8-a | eval8 | R13 | M | D01 | d2048 | ctx16k | – | K23/220796 | succeeded |
| cg169-p16-d512-16x1-u128-a | eval4 | R18 | M | D01 | d512 | ctx16k | F01 | K25/4058 | succeeded |
| cg169-p16-d512-16x1-u256-a | eval4 | R18 | M | D01 | d512 | ctx16k | F01 | K25/4186 | succeeded |
| cg169-p16-d512-16x1-u32-a | eval4 | R18 | M | D01 | d512 | ctx16k | F01 | K25/3962 | succeeded |
| cg169-p16-d512-16x1-u8-a | eval4 | R18 | M | D01 | d512 | ctx16k | F01 | K25/3938 | succeeded |
| cg169-p16-d512-16x16-u128-a | eval4 | R18 | M | D01 | d512 | ctx16k | F01 | K28/4058 | succeeded |
| cg169-p16-d512-16x16-u256-a | eval4 | R18 | M | D01 | d512 | ctx16k | F01 | K28/4186 | succeeded |
| cg169-p16-d512-16x16-u32-a | eval4 | R18 | M | D01 | d512 | ctx16k | F01 | K28/3962 | succeeded |
| cg169-p16-d512-16x16-u8-a | eval4 | R18 | M | D01 | d512 | ctx16k | F01 | K28/3938 | succeeded |
| cg169-p16-d512-16x16d16-u128-a | eval8 | R18 | M | D01 | d512 | ctx16k | – | K26/4058 | succeeded |
| cg169-p16-d512-16x16d16-u256-a | eval8 | R18 | M | D01 | d512 | ctx16k | – | K26/4186 | succeeded |
| cg169-p16-d512-16x16d16-u32-a | eval8 | R18 | M | D01 | d512 | ctx16k | – | K26/3962 | succeeded |
| cg169-p16-d512-16x16d16-u8-a | eval8 | R18 | M | D01 | d512 | ctx16k | – | K26/3938 | succeeded |
| cg169-p16-d512-16x16d4-u128-a | eval8 | R18 | M | D01 | d512 | ctx16k | – | K27/4058 | succeeded |
| cg169-p16-d512-16x16d4-u256-a | eval8 | R18 | M | D01 | d512 | ctx16k | – | K27/4186 | succeeded |
| cg169-p16-d512-16x16d4-u32-a | eval8 | R18 | M | D01 | d512 | ctx16k | – | K27/3962 | succeeded |
| cg169-p16-d512-16x16d4-u8-a | eval8 | R18 | M | D01 | d512 | ctx16k | – | K27/3938 | succeeded |
| cg169-p16-d512-16x16g-u128-a | eval6 | R18 | M | D01 | d512 | ctx16k | F97 | K29/4058 | succeeded |
| cg169-p16-d512-16x16g-u256-a | eval6 | R18 | M | D01 | d512 | ctx16k | F97 | K29/4186 | succeeded |
| cg169-p16-d512-16x16g-u32-a | eval6 | R18 | M | D01 | d512 | ctx16k | F97 | K29/3962 | succeeded |
| cg169-p16-d512-16x16g-u8-a | eval6 | R18 | M | D01 | d512 | ctx16k | F97 | K29/3938 | succeeded |
| cg169-p16-d512-16x16ga-u128-a | eval8 | R18 | M | D01 | d512 | ctx16k | F103 | K30/4058 | succeeded |
| cg169-p16-d512-16x16ga-u256-a | eval8 | R18 | M | D01 | d512 | ctx16k | F103 | K30/4186 | succeeded |
| cg169-p16-d512-16x16ga-u32-a | eval8 | R18 | M | D01 | d512 | ctx16k | F103 | K30/3962 | succeeded |
| cg169-p16-d512-16x16ga-u8-a | eval8 | R18 | M | D01 | d512 | ctx16k | F103 | K30/3938 | succeeded |
| cg169-p16-d512-16x16gs-u256-a | eval6 | R18 | M | D01 | d512 | ctx16k | – | K29/4186 | succeeded |
| cg169-p16-d512-16x16lr-u128-a | eval11 | R18 | M | D01 | d512 | ctx16k | – | K31/4058 | succeeded |
| cg169-p16-d512-16x16lr-u256-a | eval11 | R18 | M | D01 | d512 | ctx16k | – | K31/4186 | succeeded |
| cg169-p16-d512-16x16lr-u32-a | eval11 | R18 | M | D01 | d512 | ctx16k | – | K31/3962 | succeeded |
| cg169-p16-d512-16x16lr-u8-a | eval11 | R18 | M | D01 | d512 | ctx16k | – | K31/3938 | succeeded |
| cg169-p16-d512-16x16replay-u128-a | eval11 | R18 | M | D01 | d512 | ctx16k | – | K32/4058 | succeeded |
| cg169-p16-d512-16x16replay-u256-a | eval11 | R18 | M | D01 | d512 | ctx16k | – | K32/4186 | succeeded |
| cg169-p16-d512-16x16replay-u32-a | eval11 | R18 | M | D01 | d512 | ctx16k | – | K32/3962 | succeeded |
| cg169-p16-d512-16x16replay-u8-a | eval11 | R18 | M | D01 | d512 | ctx16k | – | K32/3938 | succeeded |
| cg169-p16-d512-16x16sg-u256-a | eval6 | R18 | M | D01 | d512 | ctx16k | F97 | K28/4186 | succeeded |
| cg169-p16-d512-16x16tail-u256-a | eval8 | R18 | M | D01 | d512 | ctx16k | F34 | K28/4186 | succeeded |
| cg169-p16-d512-16x4-u1024-a | eval11 | R18 | M | D01 | d512 | ctx16k | – | K33/4954 | succeeded |
| cg169-p16-d512-16x4-u1153-a | eval11 | R18 | M | D01 | d512 | ctx16k | – | K33/5083 | succeeded |
| cg169-p16-d512-16x4-u128-a | eval11 | R18 | M | D01 | d512 | ctx16k | – | K34/4058 | succeeded |
| cg169-p16-d512-16x4-u256-a | eval8 | R18 | M | D01 | d512 | ctx16k | – | K34/4186 | succeeded |
| cg169-p16-d512-16x4-u32-a | eval11 | R18 | M | D01 | d512 | ctx16k | – | K34/3962 | succeeded |
| cg169-p16-d512-16x4-u512-a | eval11 | R18 | M | D01 | d512 | ctx16k | – | K33/4442 | succeeded |
| cg169-p16-d512-16x4-u8-a | eval11 | R18 | M | D01 | d512 | ctx16k | – | K34/3938 | succeeded |
| cg169-p16-d512-16x4g-u128-a | eval11 | R18 | M | D01 | d512 | ctx16k | F103 | K35/4058 | succeeded |
| cg169-p16-d512-16x4g-u256-a | eval11 | R18 | M | D01 | d512 | ctx16k | F103 | K35/4186 | succeeded |
| cg169-p16-d512-16x4g-u32-a | eval11 | R18 | M | D01 | d512 | ctx16k | F103 | K35/3962 | succeeded |
| cg169-p16-d512-16x4g-u8-a | eval11 | R18 | M | D01 | d512 | ctx16k | F103 | K35/3938 | succeeded |
| cg169-p16-d512-16x4tail-u256-a | eval8 | R18 | M | D01 | d512 | ctx16k | F34 | K34/4186 | succeeded |
| cg169-p16-d512-16x64-u256-a | eval8 | R18 | M | D01 | d512 | ctx16k | – | K36/4186 | succeeded |
| cg169-p16-d768-16x1-u128-a | eval4 | R18 | M | D01 | d768 | ctx16k | F01 | K44/11548 | succeeded |
| cg169-p16-d768-16x1-u256-a | eval4 | R18 | M | D01 | d768 | ctx16k | – | K44/11676 | succeeded |
| cg169-p16-d768-16x1-u32-a | eval4 | R18 | M | D01 | d768 | ctx16k | F01 | K44/11452 | succeeded |
| cg169-p16-d768-16x1-u8-a | eval4 | R18 | M | D01 | d768 | ctx16k | F01 | K44/11428 | succeeded |
| cg169-p16-d768-16x16-u128-a | eval4 | R18 | M | D01 | d768 | ctx16k | F01 | K45/11548 | succeeded |
| cg169-p16-d768-16x16-u256-a | eval4 | R18 | M | D01 | d768 | ctx16k | – | K45/11676 | succeeded |
| cg169-p16-d768-16x16-u32-a | eval4 | R18 | M | D01 | d768 | ctx16k | F01 | K45/11452 | succeeded |
| cg169-p16-d768-16x16-u8-a | eval4 | R18 | M | D01 | d768 | ctx16k | F01 | K45/11428 | succeeded |
| cg169-p16-d768-16x16g-u128-a | eval8 | R18 | M | D01 | d768 | ctx16k | F98 | K46/11548 | succeeded |
| cg169-p16-d768-16x16g-u256-a | eval8 | R18 | M | D01 | d768 | ctx16k | F98 | K46/11676 | succeeded |
| cg169-p16-d768-16x16g-u32-a | eval8 | R18 | M | D01 | d768 | ctx16k | F98 | K46/11452 | succeeded |
| cg169-p16-d768-16x16g-u8-a | eval8 | R18 | M | D01 | d768 | ctx16k | F98 | K46/11428 | succeeded |
| cg169-p16-d768-16x16tail-u256-a | eval8 | R18 | M | D01 | d768 | ctx16k | F34 | K45/11676 | succeeded |
| cg169-p16-d768-16x4-u128-a | eval8 | R18 | M | D01 | d768 | ctx16k | – | K47/11548 | succeeded |
| cg169-p16-d768-16x4-u256-a | eval8 | R18 | M | D01 | d768 | ctx16k | – | K47/11676 | succeeded |
| cg169-p16-d768-16x4-u32-a | eval8 | R18 | M | D01 | d768 | ctx16k | – | K47/11452 | succeeded |
| cg169-p16-d768-16x4-u8-a | eval8 | R18 | M | D01 | d768 | ctx16k | – | K47/11428 | succeeded |
| cg169-p65-d1024-65x1-u1024-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F121 | K05/40536 | succeeded |
| cg169-p65-d1024-65x1-u128-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F121 | K06/39640 | succeeded |
| cg169-p65-d1024-65x1-u256-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F121 | K05/39768 | succeeded |
| cg169-p65-d1024-65x1-u32-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F121 | K06/39544 | succeeded |
| cg169-p65-d1024-65x1-u512-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F121 | K05/40024 | succeeded |
| cg169-p65-d1024-65x1-u64-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F121 | K06/39576 | succeeded |
| cg169-p65-d1024-65x1-u8-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F121 | K06/39520 | succeeded |
| cg169-p65-d1024-65x16-u128-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F121 | K07/39640 | succeeded |
| cg169-p65-d1024-65x16-u256-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F121 | K07/39768 | succeeded |
| cg169-p65-d1024-65x16-u32-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F121 | K07/39544 | succeeded |
| cg169-p65-d1024-65x16-u512-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F121 | K07/40024 | succeeded |
| cg169-p65-d1024-65x16-u64-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F121 | K07/39576 | succeeded |
| cg169-p65-d1024-65x16-u8-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F121 | K07/39520 | succeeded |
| cg169-p65-d1024-65x16g-u1024-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F124 | K09/40536 | succeeded |
| cg169-p65-d1024-65x16g-u128-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F124 | K10/39640 | succeeded |
| cg169-p65-d1024-65x16g-u256-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F124 | K09/39768 | succeeded |
| cg169-p65-d1024-65x16g-u32-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F124 | K10/39544 | succeeded |
| cg169-p65-d1024-65x16g-u512-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F124 | K09/40024 | succeeded |
| cg169-p65-d1024-65x16g-u64-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F124 | K10/39576 | succeeded |
| cg169-p65-d1024-65x16g-u8-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F124 | K10/39520 | succeeded |
| cg169-p65-d1024-65x16gr-u1024-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F112 | K09/40536 | succeeded |
| cg169-p65-d1024-65x16gr-u256-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F112 | K09/39768 | succeeded |
| cg169-p65-d1024-65x16gr-u512-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F112 | K09/40024 | succeeded |
| cg169-p65-d1024-65x16grdm-u1024-a | eval13 | R18 | M | D02 | d1024 | ctx65k | F113 | K09/40536 | succeeded |
| cg169-p65-d1024-65x16grdp-u1024-a | eval13 | R18 | M | D02 | d1024 | ctx65k | F114 | K09/40536 | succeeded |
| cg169-p65-d1024-65x16grum-u1024-a | eval13 | R18 | M | D02 | d1024 | ctx65k | F115 | K09/40536 | succeeded |
| cg169-p65-d1024-65x16grup-u1024-a | eval13 | R18 | M | D02 | d1024 | ctx65k | F116 | K09/40536 | succeeded |
| cg169-p65-d1024-65x16gs-u128-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F124 | K08/39640 | succeeded |
| cg169-p65-d1024-65x16gs-u256-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F124 | K08/39768 | succeeded |
| cg169-p65-d1024-65x16gs-u32-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F124 | K08/39544 | succeeded |
| cg169-p65-d1024-65x16gs-u64-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F124 | K08/39576 | succeeded |
| cg169-p65-d1024-65x16gs-u8-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F124 | K08/39520 | succeeded |
| cg169-p65-d1024-65x4-u1024-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F121 | K13/40536 | succeeded |
| cg169-p65-d1024-65x4-u128-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F121 | K15/39640 | succeeded |
| cg169-p65-d1024-65x4-u256-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F121 | K13/39768 | succeeded |
| cg169-p65-d1024-65x4-u32-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F121 | K15/39544 | succeeded |
| cg169-p65-d1024-65x4-u512-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F121 | K13/40024 | succeeded |
| cg169-p65-d1024-65x4-u64-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F121 | K15/39576 | succeeded |
| cg169-p65-d1024-65x4-u8-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F121 | K15/39520 | succeeded |
| cg169-p65-d1024-65x4a10-u128-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F18 | K15/39640 | succeeded |
| cg169-p65-d1024-65x4e-u128-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F125 | K16/39640 | succeeded |
| cg169-p65-d1024-65x4e-u256-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F125 | K12/39768 | succeeded |
| cg169-p65-d1024-65x4e-u32-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F125 | K16/39544 | succeeded |
| cg169-p65-d1024-65x4e-u512-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F125 | K12/40024 | succeeded |
| cg169-p65-d1024-65x4e-u64-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F125 | K16/39576 | succeeded |
| cg169-p65-d1024-65x4e-u8-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F125 | K16/39520 | succeeded |
| cg169-p65-d1024-65x4g-u1024-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F124 | K14/40536 | succeeded |
| cg169-p65-d1024-65x4g-u128-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F124 | K14/39640 | succeeded |
| cg169-p65-d1024-65x4g-u256-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F124 | K14/39768 | succeeded |
| cg169-p65-d1024-65x4g-u32-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F124 | K14/39544 | succeeded |
| cg169-p65-d1024-65x4g-u512-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F124 | K14/40024 | succeeded |
| cg169-p65-d1024-65x4g-u64-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F124 | K14/39576 | succeeded |
| cg169-p65-d1024-65x4g-u8-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F124 | K14/39520 | succeeded |
| cg169-p65-d1024-65x4gr-u1024-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F112 | K14/40536 | succeeded |
| cg169-p65-d1024-65x4gr-u128-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F112 | K14/39640 | succeeded |
| cg169-p65-d1024-65x4gr-u256-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F112 | K14/39768 | succeeded |
| cg169-p65-d1024-65x4l2025-u128-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F118 | K15/39640 | succeeded |
| cg169-p65-d1024-65x4s-u128-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F121 | K11/39640 | succeeded |
| cg169-p65-d1024-65x4s-u256-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F121 | K11/39768 | succeeded |
| cg169-p65-d1024-65x4s-u32-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F121 | K11/39544 | succeeded |
| cg169-p65-d1024-65x4s-u64-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F121 | K11/39576 | succeeded |
| cg169-p65-d1024-65x4s-u8-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F121 | K11/39520 | succeeded |
| cg169-p65-d1536-65x4-u128-a | eval11 | R16 | M | D02 | d1536 | ctx65k | F121 | K19/117514 | succeeded |
| cg169-p65-d1536-65x4-u32-a | eval11 | R16 | M | D02 | d1536 | ctx65k | F121 | K19/117418 | succeeded |
| cg169-p65-d1536-65x4-u64-a | eval11 | R16 | M | D02 | d1536 | ctx65k | F121 | K19/117450 | succeeded |
| cg169-p65-d1536-65x4-u8-a | eval11 | R16 | M | D02 | d1536 | ctx65k | F121 | K19/117394 | succeeded |
| cg169-p65-d1536-65x4a10-u128-a | eval11 | R16 | M | D02 | d1536 | ctx65k | F18 | K19/117514 | succeeded |
| cg169-p65-d2048-65x4-u32-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F126 | K24/222868 | running |
| cg169-p65-d2048-65x4-u8-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F126 | K24/222844 | running |
| cg169-p65-d512-65x1-u128-a | eval4 | R18 | M | D02 | d512 | ctx65k | F121 | K37/5211 | succeeded |
| cg169-p65-d512-65x1-u32-a | eval4 | R18 | M | D02 | d512 | ctx65k | F121 | K37/5115 | succeeded |
| cg169-p65-d512-65x1-u64-a | eval4 | R18 | M | D02 | d512 | ctx65k | F121 | K37/5147 | succeeded |
| cg169-p65-d512-65x1-u8-a | eval4 | R18 | M | D02 | d512 | ctx65k | F121 | K37/5091 | succeeded |
| cg169-p65-d512-65x16-u128-a | eval4 | R18 | M | D02 | d512 | ctx65k | F121 | K38/5211 | succeeded |
| cg169-p65-d512-65x16-u32-a | eval4 | R18 | M | D02 | d512 | ctx65k | F121 | K38/5115 | succeeded |
| cg169-p65-d512-65x16-u64-a | eval4 | R18 | M | D02 | d512 | ctx65k | F121 | K38/5147 | succeeded |
| cg169-p65-d512-65x16-u8-a | eval4 | R18 | M | D02 | d512 | ctx65k | F121 | K38/5091 | succeeded |
| cg169-p65-d512-65x16g-u128-a | eval6 | R18 | M | D02 | d512 | ctx65k | F107 | K39/5211 | succeeded |
| cg169-p65-d512-65x16g-u32-a | eval6 | R18 | M | D02 | d512 | ctx65k | F107 | K39/5115 | succeeded |
| cg169-p65-d512-65x16g-u64-a | eval6 | R18 | M | D02 | d512 | ctx65k | F107 | K39/5147 | succeeded |
| cg169-p65-d512-65x16g-u8-a | eval6 | R18 | M | D02 | d512 | ctx65k | F107 | K39/5091 | succeeded |
| cg169-p65-d512-65x16gs-u128-a | eval6 | R18 | M | D02 | d512 | ctx65k | F121 | K39/5211 | succeeded |
| cg169-p65-d512-65x16sg-u128-a | eval6 | R18 | M | D02 | d512 | ctx65k | F123 | K38/5211 | succeeded |
| cg169-p65-d512-65x4-u128-a | eval8 | R18 | M | D02 | d512 | ctx65k | F121 | K40/5211 | succeeded |
| cg169-p65-d512-65x4f-u128-a | eval11 | R18 | M | D02 | d512 | ctx65k | F121 | K41/5211 | succeeded |
| cg169-p65-d512-65x4f-u184-a | eval11 | R18 | M | D02 | d512 | ctx65k | F121 | K41/5267 | succeeded |
| cg169-p65-d512-65x4f-u32-a | eval11 | R18 | M | D02 | d512 | ctx65k | F121 | K41/5115 | succeeded |
| cg169-p65-d512-65x4f-u64-a | eval11 | R18 | M | D02 | d512 | ctx65k | F121 | K41/5147 | succeeded |
| cg169-p65-d512-65x4f-u8-a | eval11 | R18 | M | D02 | d512 | ctx65k | F121 | K41/5091 | succeeded |
| cg169-p65-d512-65x4fg-u128-a | eval11 | R18 | M | D02 | d512 | ctx65k | F124 | K42/5211 | succeeded |
| cg169-p65-d512-65x4fg-u184-a | eval11 | R18 | M | D02 | d512 | ctx65k | F124 | K42/5267 | succeeded |
| cg169-p65-d512-65x4fg-u32-a | eval11 | R18 | M | D02 | d512 | ctx65k | F124 | K42/5115 | succeeded |
| cg169-p65-d512-65x4fg-u64-a | eval11 | R18 | M | D02 | d512 | ctx65k | F124 | K42/5147 | succeeded |
| cg169-p65-d512-65x4fg-u8-a | eval11 | R18 | M | D02 | d512 | ctx65k | F124 | K42/5091 | succeeded |
| cg169-p65-d512-65x4fgr-u128-a | eval11 | R18 | M | D02 | d512 | ctx65k | F112 | K42/5211 | succeeded |
| cg169-p65-d512-65x4fgr-u184-a | eval11 | R18 | M | D02 | d512 | ctx65k | F112 | K42/5267 | succeeded |
| cg169-p65-d512-65x64-u128-a | eval8 | R18 | M | D02 | d512 | ctx65k | F121 | K43/5211 | succeeded |
| cg169-p65-d768-65x1-u128-a | eval8 | R18 | M | D02 | d768 | ctx65k | F121 | K48/14897 | succeeded |
| cg169-p65-d768-65x1-u256-a | eval8 | R18 | M | D02 | d768 | ctx65k | F121 | K49/15025 | succeeded |
| cg169-p65-d768-65x1-u32-a | eval8 | R18 | M | D02 | d768 | ctx65k | F121 | K48/14801 | succeeded |
| cg169-p65-d768-65x1-u384-a | eval8 | R18 | M | D02 | d768 | ctx65k | F121 | K49/15153 | succeeded |
| cg169-p65-d768-65x1-u64-a | eval8 | R18 | M | D02 | d768 | ctx65k | F121 | K48/14833 | succeeded |
| cg169-p65-d768-65x1-u8-a | eval8 | R18 | M | D02 | d768 | ctx65k | F121 | K48/14777 | succeeded |
| cg169-p65-d768-65x16-u128-a | eval8 | R18 | M | D02 | d768 | ctx65k | F121 | K51/14897 | succeeded |
| cg169-p65-d768-65x16-u256-a | eval8 | R18 | M | D02 | d768 | ctx65k | F121 | K51/15025 | succeeded |
| cg169-p65-d768-65x16-u32-a | eval8 | R18 | M | D02 | d768 | ctx65k | F121 | K51/14801 | succeeded |
| cg169-p65-d768-65x16-u384-a | eval8 | R18 | M | D02 | d768 | ctx65k | F121 | K51/15153 | succeeded |
| cg169-p65-d768-65x16-u64-a | eval8 | R18 | M | D02 | d768 | ctx65k | F121 | K51/14833 | succeeded |
| cg169-p65-d768-65x16-u8-a | eval8 | R18 | M | D02 | d768 | ctx65k | F121 | K51/14777 | succeeded |
| cg169-p65-d768-65x16g-u128-a | eval8 | R18 | M | D02 | d768 | ctx65k | F124 | K50/14897 | succeeded |
| cg169-p65-d768-65x16g-u256-a | eval8 | R18 | M | D02 | d768 | ctx65k | F124 | K52/15025 | succeeded |
| cg169-p65-d768-65x16g-u32-a | eval8 | R18 | M | D02 | d768 | ctx65k | F124 | K50/14801 | succeeded |
| cg169-p65-d768-65x16g-u384-a | eval8 | R18 | M | D02 | d768 | ctx65k | F124 | K52/15153 | succeeded |
| cg169-p65-d768-65x16g-u64-a | eval8 | R18 | M | D02 | d768 | ctx65k | F124 | K50/14833 | succeeded |
| cg169-p65-d768-65x16g-u8-a | eval8 | R18 | M | D02 | d768 | ctx65k | F124 | K50/14777 | succeeded |
| cg169-p65-d768-65x4-u128-a | eval8 | R18 | M | D02 | d768 | ctx65k | F121 | K53/14897 | succeeded |
| cg169-p65-d768-65x4-u256-a | eval8 | R18 | M | D02 | d768 | ctx65k | F121 | K59/15025 | succeeded |
| cg169-p65-d768-65x4-u32-a | eval8 | R18 | M | D02 | d768 | ctx65k | F121 | K53/14801 | succeeded |
| cg169-p65-d768-65x4-u384-a | eval8 | R18 | M | D02 | d768 | ctx65k | F121 | K59/15153 | succeeded |
| cg169-p65-d768-65x4-u64-a | eval8 | R18 | M | D02 | d768 | ctx65k | F121 | K53/14833 | succeeded |
| cg169-p65-d768-65x4-u8-a | eval8 | R18 | M | D02 | d768 | ctx65k | F121 | K53/14777 | succeeded |
| cg169-p65-d768-65x4a10-u256-a | eval11 | R18 | M | D02 | d768 | ctx65k | F18 | K59/15025 | succeeded |
| cg169-p65-d768-65x4a5-u256-a | eval11 | R18 | M | D02 | d768 | ctx65k | F17 | K59/15025 | succeeded |
| cg169-p65-d768-65x4e-u128-a | eval11 | R18 | M | D02 | d768 | ctx65k | F125 | K54/14897 | succeeded |
| cg169-p65-d768-65x4e-u32-a | eval11 | R18 | M | D02 | d768 | ctx65k | F125 | K54/14801 | succeeded |
| cg169-p65-d768-65x4e-u64-a | eval11 | R18 | M | D02 | d768 | ctx65k | F125 | K54/14833 | succeeded |
| cg169-p65-d768-65x4e-u8-a | eval11 | R18 | M | D02 | d768 | ctx65k | F125 | K54/14777 | succeeded |
| cg169-p65-d768-65x4g-u128-a | eval8 | R18 | M | D02 | d768 | ctx65k | F124 | K55/14897 | succeeded |
| cg169-p65-d768-65x4g-u256-a | eval8 | R18 | M | D02 | d768 | ctx65k | F124 | K61/15025 | succeeded |
| cg169-p65-d768-65x4g-u32-a | eval8 | R18 | M | D02 | d768 | ctx65k | F124 | K55/14801 | succeeded |
| cg169-p65-d768-65x4g-u384-a | eval8 | R18 | M | D02 | d768 | ctx65k | F124 | K61/15153 | succeeded |
| cg169-p65-d768-65x4g-u64-a | eval8 | R18 | M | D02 | d768 | ctx65k | F124 | K55/14833 | succeeded |
| cg169-p65-d768-65x4g-u8-a | eval8 | R18 | M | D02 | d768 | ctx65k | F124 | K55/14777 | succeeded |
| cg169-p65-d768-65x4gp-u128-a | eval11 | R18 | M | D02 | d768 | ctx65k | F124 | K56/14897 | succeeded |
| cg169-p65-d768-65x4gp-u32-a | eval11 | R18 | M | D02 | d768 | ctx65k | F124 | K56/14801 | succeeded |
| cg169-p65-d768-65x4gp-u64-a | eval11 | R18 | M | D02 | d768 | ctx65k | F124 | K56/14833 | succeeded |
| cg169-p65-d768-65x4gp-u8-a | eval11 | R18 | M | D02 | d768 | ctx65k | F124 | K56/14777 | succeeded |
| cg169-p65-d768-65x4gpr-u128-a | eval11 | R18 | M | D02 | d768 | ctx65k | F112 | K56/14897 | succeeded |
| cg169-p65-d768-65x4gr-u128-a | eval11 | R18 | M | D02 | d768 | ctx65k | F112 | K55/14897 | succeeded |
| cg169-p65-d768-65x4gr-u256-a | eval11 | R18 | M | D02 | d768 | ctx65k | F112 | K61/15025 | succeeded |
| cg169-p65-d768-65x4gr-u384-a | eval11 | R18 | M | D02 | d768 | ctx65k | F112 | K61/15153 | succeeded |
| cg169-p65-d768-65x4grdm-u128-a | eval13 | R18 | M | D02 | d768 | ctx65k | F113 | K55/14897 | succeeded |
| cg169-p65-d768-65x4grdp-u128-a | eval13 | R18 | M | D02 | d768 | ctx65k | F114 | K55/14897 | succeeded |
| cg169-p65-d768-65x4grum-u128-a | eval13 | R18 | M | D02 | d768 | ctx65k | F115 | K55/14897 | succeeded |
| cg169-p65-d768-65x4grup-u128-a | eval13 | R18 | M | D02 | d768 | ctx65k | F116 | K55/14897 | succeeded |
| cg169-p65-d768-65x4gs-u128-a | eval11 | R18 | M | D02 | d768 | ctx65k | F124 | K60/14897 | succeeded |
| cg169-p65-d768-65x4gs-u384-a | eval11 | R18 | M | D02 | d768 | ctx65k | F124 | K60/15153 | succeeded |
| cg169-p65-d768-65x4gsr-u128-a | eval11 | R18 | M | D02 | d768 | ctx65k | F112 | K60/14897 | succeeded |
| cg169-p65-d768-65x4gsr-u384-a | eval11 | R18 | M | D02 | d768 | ctx65k | F112 | K60/15153 | succeeded |
| cg169-p65-d768-65x4gt-u128-a | eval11 | R18 | M | D02 | d768 | ctx65k | F124 | K57/14897 | succeeded |
| cg169-p65-d768-65x4gt-u32-a | eval11 | R18 | M | D02 | d768 | ctx65k | F124 | K57/14801 | succeeded |
| cg169-p65-d768-65x4gt-u64-a | eval11 | R18 | M | D02 | d768 | ctx65k | F124 | K57/14833 | succeeded |
| cg169-p65-d768-65x4gt-u8-a | eval11 | R18 | M | D02 | d768 | ctx65k | F124 | K57/14777 | succeeded |
| cg169-p65-d768-65x4l2025-u256-a | eval11 | R18 | M | D02 | d768 | ctx65k | F118 | K59/15025 | succeeded |
| cg169-p65-d768-65x4r-u256-a | eval11 | R18 | M | D02 | d768 | ctx65k | F112 | K59/15025 | succeeded |
| cg169-p65-d768-65x4s-u128-a | eval11 | R18 | M | D02 | d768 | ctx65k | F121 | K58/14897 | succeeded |
| cg169-p65-d768-65x4s-u384-a | eval11 | R18 | M | D02 | d768 | ctx65k | F121 | K58/15153 | succeeded |
| cg169-pa65-d1024-65x16gr-u1024-a | eval11 | R18 | M | D03 | d1024 | ctx65k | F111 | K09/40536 | succeeded |
| cg169-pa65-d1024-65x16gr-u256-a | eval11 | R18 | M | D03 | d1024 | ctx65k | F111 | K09/39768 | succeeded |
| cg169-pa65-d1024-65x4-u1024-a | eval11 | R18 | M | D03 | d1024 | ctx65k | F119 | K13/40536 | succeeded |
| cg169-pa65-d1024-65x4-u256-a | eval11 | R18 | M | D03 | d1024 | ctx65k | F119 | K13/39768 | succeeded |
| cg169-pa65-d1024-65x4gr-u256-a | eval11 | R18 | M | D03 | d1024 | ctx65k | F111 | K14/39768 | succeeded |
| cg169-pa65-d2048-16x4-u2048-a0-a | eval11 | R13 | M | D03 | d2048 | ctx16k | F119 | K23/222836 | succeeded |
| cg169-pa65-d2048-16x4-u2048-a20-a | eval11 | R13 | M | D03 | d2048 | ctx16k | F22 | K23/222836 | succeeded |
| cg169-pa65-d768-65x4-u128-a | eval11 | R18 | M | D03 | d768 | ctx65k | F119 | K53/14897 | succeeded |
| cg169-pa65-d768-65x4e-u128-a | eval11 | R18 | M | D03 | d768 | ctx65k | F111 | K54/14897 | succeeded |
| cg169-pa65-d768-65x4gr-u128-a | eval11 | R18 | M | D03 | d768 | ctx65k | F111 | K55/14897 | succeeded |
| cg169-r16-d1536-16-a | eval9 | R16 | C | D13 | d1536 | ctx16k | – | – | succeeded |
| cg169-r16-d1536-262-a | eval9 | R16 | C | D13 | d1536 | ctx262k | – | – | succeeded |
| cg169-r16-d1536-4-a | eval9 | R16 | C | D13 | d1536 | ctx4k | – | – | succeeded |
| cg169-r16-d1536-65-a | eval9 | R16 | C | D13 | d1536 | ctx65k | – | – | succeeded |
| cg169-r16-q08-a | eval9 | R19 | C | D13 | 0.8B | qwen | – | – | succeeded |
| cg169-r16-q2b-a | eval9 | R19 | C | D13 | 2B | qwen | – | – | succeeded |
| cg169-r65-d1536-16-a | eval9 | R16 | C | D14 | d1536 | ctx16k | – | – | succeeded |
| cg169-r65-d1536-16l200-a | eval9 | R16 | C | D14 | d1536 | ctx16k | F24 | – | succeeded |
| cg169-r65-d1536-262-a | eval9 | R16 | C | D14 | d1536 | ctx262k | – | – | succeeded |
| cg169-r65-d1536-65-a | eval9 | R16 | C | D14 | d1536 | ctx65k | – | – | succeeded |
| cg169-r65-q08-a | eval9 | R19 | C | D14 | 0.8B | qwen | – | – | succeeded |
| cg169-r65-q2b-a | eval9 | R19 | C | D14 | 2B | qwen | – | – | succeeded |
| cg169-s16-d1024-16x1-u128-a | eval8 | R18 | M | D15 | d1024 | ctx16k | F12 | K01/30680 | succeeded |
| cg169-s16-d1024-16x1-u256-a | eval8 | R18 | M | D15 | d1024 | ctx16k | F12 | K01/30808 | succeeded |
| cg169-s16-d1024-16x1-u32-a | eval8 | R18 | M | D15 | d1024 | ctx16k | F12 | K01/30584 | succeeded |
| cg169-s16-d1024-16x1-u8-a | eval8 | R18 | M | D15 | d1024 | ctx16k | F12 | K01/30560 | succeeded |
| cg169-s16-d1024-16x16-u128-a | eval8 | R18 | M | D15 | d1024 | ctx16k | F12 | K02/30680 | succeeded |
| cg169-s16-d1024-16x16-u256-a | eval8 | R18 | M | D15 | d1024 | ctx16k | F12 | K02/30808 | succeeded |
| cg169-s16-d1024-16x16-u32-a | eval8 | R18 | M | D15 | d1024 | ctx16k | F12 | K02/30584 | succeeded |
| cg169-s16-d1024-16x16-u8-a | eval8 | R18 | M | D15 | d1024 | ctx16k | F12 | K02/30560 | succeeded |
| cg169-s16-d1024-4q148-a | eval8 | R16 | M | D15 | d1024 | ctx4k | F14 | – | succeeded |
| cg169-s16-d1536-16-a | eval8 | R16 | M | D15 | d1536 | ctx16k | F11 | – | succeeded |
| cg169-s16-d1536-16x1-u128-a | eval8 | R16 | M | D15 | d1536 | ctx16k | F12 | K17/90895 | succeeded |
| cg169-s16-d1536-16x1-u256-a | eval8 | R16 | M | D15 | d1536 | ctx16k | F12 | K17/91023 | succeeded |
| cg169-s16-d1536-16x1-u32-a | eval8 | R16 | M | D15 | d1536 | ctx16k | F12 | K17/90799 | succeeded |
| cg169-s16-d1536-16x1-u8-a | eval8 | R16 | M | D15 | d1536 | ctx16k | F12 | K17/90775 | succeeded |
| cg169-s16-d1536-16x16-u128-a | eval8 | R16 | M | D15 | d1536 | ctx16k | F12 | K18/90895 | succeeded |
| cg169-s16-d1536-16x16-u256-a | eval8 | R16 | M | D15 | d1536 | ctx16k | F12 | K18/91023 | succeeded |
| cg169-s16-d1536-16x16-u32-a | eval8 | R16 | M | D15 | d1536 | ctx16k | F12 | K18/90799 | succeeded |
| cg169-s16-d1536-16x16-u8-a | eval8 | R16 | M | D15 | d1536 | ctx16k | F12 | K18/90775 | succeeded |
| cg169-s16-d1536-4-a | eval8 | R16 | M | D15 | d1536 | ctx4k | F11 | – | succeeded |
| cg169-s16-d1536-4q148-a | eval8 | R16 | M | D15 | d1536 | ctx4k | F14 | – | succeeded |
| cg169-s16-d1536-65-a | eval8 | R16 | M | D15 | d1536 | ctx65k | F11 | – | succeeded |
| cg169-s16-d2048-16x1-u128-a | eval8 | R13 | M | D15 | d2048 | ctx16k | F11 | K20/220916 | succeeded |
| cg169-s16-d2048-16x1-u256-a | eval8 | R13 | M | D15 | d2048 | ctx16k | F11 | K20/221044 | succeeded |
| cg169-s16-d2048-16x1-u32-a | eval8 | R13 | M | D15 | d2048 | ctx16k | F11 | K20/220820 | succeeded |
| cg169-s16-d2048-16x1-u8-a | eval8 | R13 | M | D15 | d2048 | ctx16k | F11 | K20/220796 | succeeded |
| cg169-s16-d2048-16x16-u128-a | eval8 | R13 | M | D15 | d2048 | ctx16k | F11 | K22/220916 | succeeded |
| cg169-s16-d2048-16x16-u256-a | eval8 | R13 | M | D15 | d2048 | ctx16k | F11 | K22/221044 | succeeded |
| cg169-s16-d2048-16x16-u32-a | eval8 | R13 | M | D15 | d2048 | ctx16k | F11 | K22/220820 | succeeded |
| cg169-s16-d2048-16x16-u8-a | eval8 | R13 | M | D15 | d2048 | ctx16k | F11 | K22/220796 | succeeded |
| cg169-s16-d2048-16x4-u2048-a | eval8 | R13 | M | D15 | d2048 | ctx16k | F11 | K23/222836 | succeeded |
| cg169-s16-d2048-16x4-u256-a | eval8 | R13 | M | D15 | d2048 | ctx16k | F11 | K23/221044 | succeeded |
| cg169-s16-d2048-16x4-u32-a | eval8 | R13 | M | D15 | d2048 | ctx16k | F11 | K23/220820 | succeeded |
| cg169-s16-d2048-4q148-a | eval8 | R13 | M | D15 | d2048 | ctx4k | F13 | – | succeeded |
| cg169-s16-d512-16x1-u128-a | eval8 | R18 | M | D15 | d512 | ctx16k | F11 | K25/4058 | succeeded |
| cg169-s16-d512-16x1-u256-a | eval8 | R18 | M | D15 | d512 | ctx16k | F11 | K25/4186 | succeeded |
| cg169-s16-d512-16x1-u32-a | eval8 | R18 | M | D15 | d512 | ctx16k | F11 | K25/3962 | succeeded |
| cg169-s16-d512-16x1-u8-a | eval8 | R18 | M | D15 | d512 | ctx16k | F11 | K25/3938 | succeeded |
| cg169-s16-d512-16x16-u128-a | eval8 | R18 | M | D15 | d512 | ctx16k | F11 | K28/4058 | succeeded |
| cg169-s16-d512-16x16-u256-a | eval8 | R18 | M | D15 | d512 | ctx16k | F11 | K28/4186 | succeeded |
| cg169-s16-d512-16x16-u32-a | eval8 | R18 | M | D15 | d512 | ctx16k | F11 | K28/3962 | succeeded |
| cg169-s16-d512-16x16-u8-a | eval8 | R18 | M | D15 | d512 | ctx16k | F11 | K28/3938 | succeeded |
| cg169-s16-d512-4q148-a | eval8 | R16 | M | D15 | d512 | ctx4k | F13 | – | succeeded |
| cg169-s16-d768-16x1-u128-a | eval8 | R18 | M | D15 | d768 | ctx16k | F11 | K44/11548 | succeeded |
| cg169-s16-d768-16x1-u256-a | eval8 | R18 | M | D15 | d768 | ctx16k | F11 | K44/11676 | succeeded |
| cg169-s16-d768-16x1-u32-a | eval8 | R18 | M | D15 | d768 | ctx16k | F11 | K44/11452 | succeeded |
| cg169-s16-d768-16x1-u8-a | eval8 | R18 | M | D15 | d768 | ctx16k | F11 | K44/11428 | succeeded |
| cg169-s16-d768-16x16-u128-a | eval8 | R18 | M | D15 | d768 | ctx16k | F11 | K45/11548 | succeeded |
| cg169-s16-d768-16x16-u256-a | eval8 | R18 | M | D15 | d768 | ctx16k | F11 | K45/11676 | succeeded |
| cg169-s16-d768-16x16-u32-a | eval8 | R18 | M | D15 | d768 | ctx16k | F11 | K45/11452 | succeeded |
| cg169-s16-d768-16x16-u8-a | eval8 | R18 | M | D15 | d768 | ctx16k | F11 | K45/11428 | succeeded |
| cg169-s16-d768-4q148-a | eval8 | R16 | M | D15 | d768 | ctx4k | F13 | – | succeeded |
| cg169-s16-q08-a | eval8 | R19 | M | D16 | 0.8B | qwen | F11 | – | succeeded |
| cg169-s16-q2b-a | eval8 | R19 | M | D16 | 2B | qwen | F11 | – | succeeded |
| cg169-s65-d1024-65x16gr-u1024-a | eval11 | R18 | M | D17 | d1024 | ctx65k | F110 | K09/40536 | succeeded |
| cg169-s65-d1024-65x16gr-u256-a | eval11 | R18 | M | D17 | d1024 | ctx65k | F110 | K09/39768 | succeeded |
| cg169-s65-d1024-65x4-u1024-a | eval11 | R18 | M | D17 | d1024 | ctx65k | F15 | K13/40536 | succeeded |
| cg169-s65-d1024-65x4-u256-a | eval11 | R18 | M | D17 | d1024 | ctx65k | F15 | K13/39768 | succeeded |
| cg169-s65-d1024-65x4gr-u256-a | eval11 | R18 | M | D17 | d1024 | ctx65k | F110 | K14/39768 | succeeded |
| cg169-s65-d1536-16-a | eval11 | R16 | M | D17 | d1536 | ctx16k | F15 | – | succeeded |
| cg169-s65-d1536-16f16384a200-a | eval11 | R16 | M | D17 | d1536 | ctx16k | F21 | – | succeeded |
| cg169-s65-d1536-65-a | eval11 | R16 | M | D17 | d1536 | ctx65k | F15 | – | succeeded |
| cg169-s65-d2048-16x4-u2048-a0-a | eval11 | R13 | M | D17 | d2048 | ctx16k | F15 | K23/222836 | succeeded |
| cg169-s65-d2048-16x4-u2048-a20-a | eval11 | R13 | M | D17 | d2048 | ctx16k | F21 | K23/222836 | succeeded |
| cg169-s65-d768-65x4-u128-a | eval11 | R18 | M | D17 | d768 | ctx65k | F15 | K53/14897 | succeeded |
| cg169-s65-d768-65x4e-u128-a | eval11 | R18 | M | D17 | d768 | ctx65k | F110 | K54/14897 | succeeded |
| cg169-s65-d768-65x4g-u128-a | eval11 | R18 | M | D17 | d768 | ctx65k | F108 | K55/14897 | succeeded |
| cg169-s65-d768-65x4gr-u128-a | eval11 | R18 | M | D17 | d768 | ctx65k | F110 | K55/14897 | succeeded |
| cg169-s65-q2b-a | eval11 | R19 | M | D18 | 2B | qwen | F15 | – | succeeded |
| cg169-t16-d1024-16x16-u256-a | eval10 | R18 | M | D01 | d1024 | ctx16k | F129 | K02/30808 | succeeded |
| cg169-t16-d2048-16x1-u256-a | eval10 | R13 | M | D01 | d2048 | ctx16k | F128 | K20/221044 | succeeded |
| cg169-t16-d512-16x16-u256-a | eval10 | R18 | M | D01 | d512 | ctx16k | F128 | K28/4186 | succeeded |
| cg169-t16-q2b-a | eval10 | R19 | M | D01 | 2B | qwen | F128 | – | succeeded |
| cg169-t16-q35-a | eval10 | R11 | M | D01 | 35B-A3B | qwen | F03 | – | succeeded |
