# Mochiko context launch manifest

This index covers 341 of 341 scripted attempts. Monitoring states through 2026-12-23 08:11 UTC include 10 failed, 4 killed, 13 running, 314 succeeded. Each job ID identifies a separate launch, including failed attempts and retries. The machine columns describe requested capacity. A coordinator can fail before its workers start.

## Replay conventions

Use the source commit in the marin-community/marin-logbooks repository and its locked workspace dependencies. The following templates reproduce the worker or coordinator arguments. Substitute the table values and the flags identified by F. A dash omits the corresponding argument.

```text
T  python -m logbooks.169-mochiko-context.train --version 2026.12.23 --size SIZE FLAGS --run
M  python -m logbooks.169-mochiko-context.measure --corpus PANEL --size SIZE --stage STAGE --out JOB.jsonl FLAGS
C  python -m logbooks.169-mochiko-context.mrcr_choice score --corpus PANEL --size SIZE --stage STAGE --out JOB.jsonl FLAGS
```

For a K/STEP entry, append `--checkpoint ROOT/grug/RUN/2026.12.23/checkpoints/step-STEP`. RUN comes from the artifact table and ROOT is the regional storage root. Other native evaluations resolve the final Mochiko checkpoint at the indicated size and stage using version `2026.12.11`. Qwen uses the pinned base weights below. The output basename always follows the job ID.

Training starts from the final 4K checkpoint for 16K, or the final 16K checkpoint for 65K. Use the Harrier sample `grug/mochiko/harrier-d2048-sample/2026.12.15` for the sampled pilots. The initial train1 attempt requested the original store. The global batch is 4,194,304 tokens per update. CP is the context-parallel degree. The notebook records the data construction commands and failure diagnoses.

## Source commits

| Snapshot | Commit |
| --- | --- |
| eval1 | `26a2899f32c4c7b06b217f4056f46cd443e7ed39` |
| eval10 | `e1c1d74e8bf089e380a4373d7892fadad3c8ad26` |
| eval2 | `7667dac847cf1636596de2e5ce24c556af840a65` |
| eval3 | `2183dafe2cf4f0eb1d94ef4ab5c73c40f182be9f` |
| eval4 | `b65aba1f2f71c0690ac25fce95920d12de207146` |
| eval5 | `128da3cdfa342f527e182532ddc2ab3027f60971` |
| eval6 | `d80ba2c012e554eb105ee35795b50d959b9a1d3d` |
| eval7 | `dbc99f8d2748b089843c7b9b9abcfd5602abcf4e` |
| eval8 | `dbd1d61d917243c1170c35d0382cca645bbdd9a6` |
| eval9 | `1835e4e7175870192c85e9b8e84f6b6287feac02` |
| train1 | `7b7248c448244570de05bb706d5f9bd780fdff97` |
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
| R01 | us-east-02a | cpu | 2 | 8GB | 32GB | none | 10800 | – |
| R02 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 14400 | – |
| R03 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 14400 | `XLA_FLAGS='--xla_gpu_shard_autotuning=false --xla_gpu_enable_latency_hiding_scheduler=false --xla_gpu_disable_async_collectives=ALLCOLLECTIVES'` |
| R04 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 14400 | `XLA_FLAGS=--xla_gpu_shard_autotuning=false` |
| R05 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 28800 | – |
| R06 | us-east-02a | gpu | 18 | 230GB | 210GB | H100x2 | 10800 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`TRITON_CACHE_DIR=/tmp/marin-triton-cache`<br>`TRITON_HOME=/tmp/cg-triton`<br>`uv pip install --target /tmp/cg-fla --no-deps accelerate==1.12.0 fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R07 | us-east-02a | gpu | 24 | 340GB | 128GB | H100x4 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R08 | us-east-02a | gpu | 8 | 154GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`TRITON_CACHE_DIR=/tmp/marin-triton-cache`<br>`TRITON_HOME=/tmp/cg-triton`<br>`uv pip install --target /tmp/cg-fla --no-deps fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R09 | us-east-02a | gpu | 8 | 180GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R10 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R11 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`TRITON_CACHE_DIR=/tmp/marin-triton-cache`<br>`TRITON_HOME=/tmp/cg-triton`<br>`uv pip install --target /tmp/cg-fla --no-deps fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R12 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`uv pip install --target /tmp/cg-fla --no-deps fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R13 | us-east-08a | cpu | 4 | 14GB | 40GB | none | 14400 | `XLA_FLAGS=--xla_gpu_shard_autotuning=false` |

## Argument sets

| ID | FLAGS |
| --- | --- |
| F01 | `--batch-tokens 16384` |
| F02 | `--batch-tokens 32768` |
| F03 | `--batch-tokens 32768 --log-scale 8192 0.14 1` |
| F04 | `--conditions swapped` |
| F05 | `--conditions swapped --batch-tokens 32768` |
| F06 | `--conditions swapped --qk 1.48` |
| F07 | `--conditions swapped --qk 1.48 --batch-tokens 32768` |
| F08 | `--log-scale 16384 .20 1 --sources book code lookup mrcr` |
| F09 | `--log-scale 16384 0.05 1 --sources book code lookup mrcr` |
| F10 | `--log-scale 16384 0.1 1 --sources book code lookup mrcr` |
| F11 | `--log-scale 16384 0.15 1 --sources book code lookup mrcr` |
| F12 | `--log-scale 16384 0.2 1` |
| F13 | `--log-scale 16384 0.2 1 --sources book code lookup mrcr` |
| F14 | `--log-scale 16384 0.20 1` |
| F15 | `--log-scale 4608 0.05 1` |
| F16 | `--log-scale 4608 0.1 1` |
| F17 | `--log-scale 4608 0.10 1 --batch-tokens 32768` |
| F18 | `--log-scale 4608 0.2 1` |
| F19 | `--log-scale 4608 0.2 1 --batch-tokens 32768` |
| F20 | `--log-scale 4608 0.3 1` |
| F21 | `--log-scale 4608 0.3 1 --batch-tokens 32768` |
| F22 | `--log-scale 4608 0.40 1` |
| F23 | `--log-scale 65536 0.20 1` |
| F24 | `--log-scale 8192 0.14 1` |
| F25 | `--log-scale 8192 0.14 1 --batch-tokens 32768` |
| F26 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline` |
| F27 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --accelerator GB200` |
| F28 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --accelerator GB200 --mesh 4 1` |
| F29 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --mesh 4 1` |
| F30 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline` |
| F31 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --accelerator GB200` |
| F32 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 4 1` |
| F33 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --attention growing` |
| F34 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --attention growing --agent-weight 3 --code-weight 1.17` |
| F35 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --distant-factor 16` |
| F36 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --distant-factor 4` |
| F37 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 4 --wandb-mode offline` |
| F38 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 64 --wandb-mode offline` |
| F39 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 1 --wandb-mode offline --continue-after 128` |
| F40 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --continue-after 128 --attention growing` |
| F41 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --continue-after 128` |
| F42 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 1 --wandb-mode offline` |
| F43 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline` |
| F44 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --attention growing` |
| F45 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline` |
| F46 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 64 --wandb-mode offline` |
| F47 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 1 --wandb-mode offline --continue-after 128` |
| F48 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 16 --wandb-mode offline --continue-after 128 --attention growing` |
| F49 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 4 --wandb-mode offline --continue-after 128` |
| F50 | `--qk 1.3 --log-scale 4608 .2 1` |
| F51 | `--qk 1.3 --log-scale 4608 .20 1` |
| F52 | `--qk 1.30 --log-scale 4608 .20 1` |
| F53 | `--qk 1.48` |
| F54 | `--qk 1.48 --batch-tokens 32768` |
| F55 | `--qk 1.48 --log-scale 16384 .2 1 --sources book code lookup mrcr` |
| F56 | `--sources book code lookup mrcr` |
| F57 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .2 1` |
| F58 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1` |
| F59 | `--token-losses --conditions 4k full --sources book code agent` |
| F60 | `--token-losses --conditions 4k full --sources book code agent --batch-tokens 32768` |
| F61 | `--updates 256 --at-update 32 --at-update 128` |

## Training artifacts

| ID | RUN |
| --- | --- |
| K01 | `cg169-d1024-16k-x1-256-f6559370` |
| K02 | `cg169-d1024-16k-x16-256-f49dfb37` |
| K03 | `cg169-d1024-65k-x1-128-de778bdb` |
| K04 | `cg169-d1024-65k-x16-128-growing-98f75f67` |
| K05 | `cg169-d1024-65k-x4-128-54fd1d59` |
| K06 | `cg169-d2048-16k-x1-256-gb200-4b5203ca` |
| K07 | `cg169-d2048-16k-x16-256-gb200-e20d4b0d` |
| K08 | `cg169-d512-16k-x1-256-f6559370` |
| K09 | `cg169-d512-16k-x16-256-distant16-3da4ce0c` |
| K10 | `cg169-d512-16k-x16-256-distant4-81f5ab19` |
| K11 | `cg169-d512-16k-x16-256-f49dfb37` |
| K12 | `cg169-d512-16k-x16-256-growing-20bde503` |
| K13 | `cg169-d512-16k-x16-256-growing-54b8d883` |
| K14 | `cg169-d512-16k-x4-256-951ae02a` |
| K15 | `cg169-d512-16k-x64-256-9bdbc3d5` |
| K16 | `cg169-d512-65k-x1-128-de778bdb` |
| K17 | `cg169-d512-65k-x16-128-0f9db6a4` |
| K18 | `cg169-d512-65k-x16-128-growing-98f75f67` |
| K19 | `cg169-d512-65k-x4-128-54fd1d59` |
| K20 | `cg169-d512-65k-x64-128-98bff48f` |
| K21 | `cg169-d768-16k-x1-256-f6559370` |
| K22 | `cg169-d768-16k-x16-256-f49dfb37` |
| K23 | `cg169-d768-16k-x16-256-growing-20bde503` |
| K24 | `cg169-d768-16k-x4-256-951ae02a` |
| K25 | `cg169-d768-65k-x1-128-de778bdb` |
| K26 | `cg169-d768-65k-x1-384-from128-77837f35` |
| K27 | `cg169-d768-65k-x16-128-growing-98f75f67` |
| K28 | `cg169-d768-65k-x16-384-growing-from128-adf862dd` |
| K29 | `cg169-d768-65k-x4-128-54fd1d59` |
| K30 | `cg169-d768-65k-x4-384-from128-82189c0f` |

## Training attempts

| Job | Snapshot | Profile | Workers | Size | Flags | Artifact | State |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cg169-tr1024-16-x1-a | train2 | R02 | 4×8 H100, CP1 | d1024 | F26 | K01 | succeeded |
| cg169-tr1024-16-x16-a | train2 | R02 | 4×8 H100, CP1 | d1024 | F30 | K02 | succeeded |
| cg169-tr1024-16-x16-grow-a | train7 | R02 | 4×8 H100, CP1 | d1024 | F33 | – | running |
| cg169-tr1024-65-x1-a | train4 | R02 | 1×8 H100, CP1 | d1024 | F42 | K03 | succeeded |
| cg169-tr1024-65-x1-to1024-a | train8 | R05 | 1×8 H100, CP1 | d1024 | F39 | – | running |
| cg169-tr1024-65-x16-grow-a | train4 | R02 | 1×8 H100, CP1 | d1024 | F44 | K04 | succeeded |
| cg169-tr1024-65-x16-grow-to1024-a | train8 | R05 | 1×8 H100, CP1 | d1024 | F40 | – | running |
| cg169-tr1024-65-x4-a | train7 | R02 | 1×8 H100, CP1 | d1024 | F45 | K05 | succeeded |
| cg169-tr1024-65-x4-to1024-a | train8 | R05 | 1×8 H100, CP1 | d1024 | F41 | – | running |
| cg169-tr1536-16-x1-a | train2 | R02 | 8×8 H100, CP1 | d1536 | F26 | – | killed |
| cg169-tr1536-16-x1-b | train2 | R04 | 8×8 H100, CP1 | d1536 | F26 | – | killed |
| cg169-tr1536-16-x1-c | train6 | R04 | 4×8 H100, CP1 | d1536 | F29 | – | killed |
| cg169-tr1536-16-x1-d | train6 | R03 | 4×8 H100, CP1 | d1536 | F29 | – | killed |
| cg169-tr1536-16-x1-gb-a | train7 | R13 | 8×4 GB200, CP1 | d1536 | F28 | – | running |
| cg169-tr1536-16-x16-gb-a | train7 | R13 | 8×4 GB200, CP1 | d1536 | F32 | – | running |
| cg169-tr2048-16-x1-gb-a | train7 | R13 | 16×4 GB200, CP1 | d2048 | F27 | K06 | succeeded |
| cg169-tr2048-16-x16-gb-a | train7 | R13 | 16×4 GB200, CP1 | d2048 | F31 | K07 | succeeded |
| cg169-tr512-16-x1-a | train2 | R02 | 1×8 H100, CP1 | d512 | F26 | K08 | succeeded |
| cg169-tr512-16-x16-a | train2 | R02 | 1×8 H100, CP1 | d512 | F30 | K11 | succeeded |
| cg169-tr512-16-x16-agent-a | train7 | R02 | 1×8 H100, CP1 | d512 | F34 | K13 | succeeded |
| cg169-tr512-16-x16-dist16-a | train5 | R02 | 1×8 H100, CP1 | d512 | F35 | K09 | succeeded |
| cg169-tr512-16-x16-dist4-a | train5 | R02 | 1×8 H100, CP1 | d512 | F36 | K10 | succeeded |
| cg169-tr512-16-x16-grow-a | train4 | R02 | 1×8 H100, CP1 | d512 | F33 | K12 | succeeded |
| cg169-tr512-16-x4-a | train4 | R02 | 1×8 H100, CP1 | d512 | F37 | K14 | succeeded |
| cg169-tr512-16-x64-a | train4 | R02 | 1×8 H100, CP1 | d512 | F38 | K15 | succeeded |
| cg169-tr512-65-x1-a | train2 | R02 | 1×8 H100, CP1 | d512 | F42 | K16 | succeeded |
| cg169-tr512-65-x16-a | train2 | R02 | 1×8 H100, CP1 | d512 | F43 | K17 | succeeded |
| cg169-tr512-65-x16-grow-a | train4 | R02 | 1×8 H100, CP1 | d512 | F44 | K18 | succeeded |
| cg169-tr512-65-x4-a | train4 | R02 | 1×8 H100, CP1 | d512 | F45 | K19 | succeeded |
| cg169-tr512-65-x64-a | train4 | R02 | 1×8 H100, CP1 | d512 | F46 | K20 | succeeded |
| cg169-tr512-base-a | train1 | R01 | 1×8 H100, CP1 | d512 | F61 | – | failed |
| cg169-tr768-16-x1-a | train2 | R02 | 2×8 H100, CP1 | d768 | F26 | K21 | succeeded |
| cg169-tr768-16-x16-a | train2 | R02 | 2×8 H100, CP1 | d768 | F30 | K22 | succeeded |
| cg169-tr768-16-x16-grow-a | train7 | R02 | 2×8 H100, CP1 | d768 | F33 | K23 | succeeded |
| cg169-tr768-16-x4-a | train7 | R02 | 2×8 H100, CP1 | d768 | F37 | K24 | succeeded |
| cg169-tr768-65-x1-a | train4 | R02 | 1×8 H100, CP1 | d768 | F42 | K25 | succeeded |
| cg169-tr768-65-x1-to384-a | train8 | R02 | 1×8 H100, CP1 | d768 | F47 | – | running |
| cg169-tr768-65-x16-grow-a | train4 | R02 | 1×8 H100, CP1 | d768 | F44 | K27 | succeeded |
| cg169-tr768-65-x16-grow-to384-a | train8 | R02 | 1×8 H100, CP1 | d768 | F48 | – | running |
| cg169-tr768-65-x4-a | train7 | R02 | 1×8 H100, CP1 | d768 | F45 | K29 | succeeded |
| cg169-tr768-65-x4-to384-a | train8 | R02 | 1×8 H100, CP1 | d768 | F49 | – | running |

## Evaluation attempts

| Job | Snapshot | Profile | Cmd | Panel | Size | Stage | Flags | K/STEP | State |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cg169-b262-d1536-262-a | eval8 | R09 | M | D07 | d1536 | ctx262k | – | – | succeeded |
| cg169-b262-d1536-65-a | eval8 | R09 | M | D07 | d1536 | ctx65k | – | – | succeeded |
| cg169-b262-d1536-65l200-a | eval8 | R09 | M | D07 | d1536 | ctx65k | F23 | – | succeeded |
| cg169-c16-d1536-16-a | eval8 | R09 | C | D04 | d1536 | ctx16k | – | – | succeeded |
| cg169-c16-d1536-262-a | eval8 | R09 | C | D04 | d1536 | ctx262k | – | – | succeeded |
| cg169-c16-d1536-4-a | eval8 | R09 | C | D04 | d1536 | ctx4k | – | – | succeeded |
| cg169-c16-d1536-65-a | eval8 | R09 | C | D04 | d1536 | ctx65k | – | – | succeeded |
| cg169-c16-q08-a | eval8 | R11 | C | D04 | 0.8B | qwen | – | – | succeeded |
| cg169-c16-q2b-a | eval8 | R11 | C | D04 | 2B | qwen | – | – | succeeded |
| cg169-c65-d1536-16-a | eval8 | R09 | C | D05 | d1536 | ctx16k | – | – | succeeded |
| cg169-c65-d1536-16l200-a | eval8 | R09 | C | D05 | d1536 | ctx16k | F14 | – | succeeded |
| cg169-c65-d1536-262-a | eval8 | R09 | C | D05 | d1536 | ctx262k | – | – | succeeded |
| cg169-c65-d1536-65-a | eval8 | R09 | C | D05 | d1536 | ctx65k | – | – | succeeded |
| cg169-c65-q08-a | eval8 | R11 | C | D05 | 0.8B | qwen | – | – | succeeded |
| cg169-c65-q2b-a | eval8 | R11 | C | D05 | 2B | qwen | – | – | succeeded |
| cg169-e16-d1024-16-a | eval1 | R10 | M | D01 | d1024 | ctx16k | – | – | failed |
| cg169-e16-d1024-16-b | eval2 | R10 | M | D01 | d1024 | ctx16k | F02 | – | succeeded |
| cg169-e16-d1024-262-a | eval1 | R10 | M | D01 | d1024 | ctx262k | – | – | failed |
| cg169-e16-d1024-262-b | eval2 | R10 | M | D01 | d1024 | ctx262k | F02 | – | succeeded |
| cg169-e16-d1024-4-a | eval1 | R10 | M | D01 | d1024 | ctx4k | – | – | failed |
| cg169-e16-d1024-4-b | eval2 | R10 | M | D01 | d1024 | ctx4k | F02 | – | succeeded |
| cg169-e16-d1024-4q148-a | eval1 | R10 | M | D01 | d1024 | ctx4k | F53 | – | failed |
| cg169-e16-d1024-4q148-b | eval2 | R10 | M | D01 | d1024 | ctx4k | F54 | – | succeeded |
| cg169-e16-d1024-65-a | eval1 | R10 | M | D01 | d1024 | ctx65k | – | – | failed |
| cg169-e16-d1024-65-b | eval2 | R10 | M | D01 | d1024 | ctx65k | F02 | – | succeeded |
| cg169-e16-d1536-16-a | eval5 | R09 | M | D01 | d1536 | ctx16k | F02 | – | succeeded |
| cg169-e16-d1536-262-a | eval5 | R09 | M | D01 | d1536 | ctx262k | F02 | – | succeeded |
| cg169-e16-d1536-4-a | eval3 | R09 | M | D01 | d1536 | ctx4k | F02 | – | succeeded |
| cg169-e16-d1536-4q148-a | eval3 | R09 | M | D01 | d1536 | ctx4k | F54 | – | succeeded |
| cg169-e16-d1536-65-a | eval5 | R09 | M | D01 | d1536 | ctx65k | F02 | – | succeeded |
| cg169-e16-d2048-4-a | eval3 | R07 | M | D01 | d2048 | ctx4k | – | – | succeeded |
| cg169-e16-d2048-4q148-a | eval6 | R07 | M | D01 | d2048 | ctx4k | F53 | – | succeeded |
| cg169-e16-d512-16-a | eval1 | R10 | M | D01 | d512 | ctx16k | – | – | succeeded |
| cg169-e16-d512-262-a | eval1 | R10 | M | D01 | d512 | ctx262k | – | – | succeeded |
| cg169-e16-d512-4-a | eval1 | R10 | M | D01 | d512 | ctx4k | – | – | succeeded |
| cg169-e16-d512-4q148-a | eval1 | R10 | M | D01 | d512 | ctx4k | F53 | – | succeeded |
| cg169-e16-d512-65-a | eval1 | R10 | M | D01 | d512 | ctx65k | – | – | succeeded |
| cg169-e16-d768-16-a | eval1 | R10 | M | D01 | d768 | ctx16k | – | – | succeeded |
| cg169-e16-d768-262-a | eval1 | R10 | M | D01 | d768 | ctx262k | – | – | succeeded |
| cg169-e16-d768-4-a | eval1 | R10 | M | D01 | d768 | ctx4k | – | – | succeeded |
| cg169-e16-d768-4q148-a | eval1 | R10 | M | D01 | d768 | ctx4k | F53 | – | succeeded |
| cg169-e16-d768-65-a | eval1 | R10 | M | D01 | d768 | ctx65k | – | – | succeeded |
| cg169-e16-q08-a | eval1 | R12 | M | D01 | 0.8B | qwen | – | – | failed |
| cg169-e16-q08-b | eval1 | R11 | M | D01 | 0.8B | qwen | – | – | failed |
| cg169-e16-q08-c | eval2 | R11 | M | D01 | 0.8B | qwen | – | – | succeeded |
| cg169-e16-q2b-a | eval2 | R08 | M | D01 | 2B | qwen | – | – | succeeded |
| cg169-e16-q35-a | eval7 | R06 | M | D01 | 35B-A3B | qwen | F01 | – | succeeded |
| cg169-e16-q9b-a | eval2 | R08 | M | D01 | 9B | qwen | – | – | succeeded |
| cg169-e65-d1024-16-a | eval4 | R10 | M | D02 | d1024 | ctx16k | F56 | – | succeeded |
| cg169-e65-d1024-262-a | eval4 | R10 | M | D02 | d1024 | ctx262k | F56 | – | succeeded |
| cg169-e65-d1024-4-a | eval4 | R10 | M | D02 | d1024 | ctx4k | F56 | – | succeeded |
| cg169-e65-d1024-65-a | eval4 | R10 | M | D02 | d1024 | ctx65k | F56 | – | succeeded |
| cg169-e65-d1536-16-a | eval5 | R09 | M | D02 | d1536 | ctx16k | F56 | – | succeeded |
| cg169-e65-d1536-262-a | eval5 | R09 | M | D02 | d1536 | ctx262k | F56 | – | succeeded |
| cg169-e65-d1536-4-a | eval4 | R09 | M | D02 | d1536 | ctx4k | F56 | – | succeeded |
| cg169-e65-d1536-65-a | eval5 | R09 | M | D02 | d1536 | ctx65k | F56 | – | succeeded |
| cg169-e65-d2048-4-a | eval4 | R07 | M | D02 | d2048 | ctx4k | F56 | – | succeeded |
| cg169-e65-d512-16-a | eval2 | R10 | M | D02 | d512 | ctx16k | F56 | – | succeeded |
| cg169-e65-d512-262-a | eval2 | R10 | M | D02 | d512 | ctx262k | F56 | – | succeeded |
| cg169-e65-d512-4-a | eval2 | R10 | M | D02 | d512 | ctx4k | F56 | – | succeeded |
| cg169-e65-d512-65-a | eval2 | R10 | M | D02 | d512 | ctx65k | F56 | – | succeeded |
| cg169-e65-d768-16-a | eval2 | R10 | M | D02 | d768 | ctx16k | F56 | – | succeeded |
| cg169-e65-d768-262-a | eval2 | R10 | M | D02 | d768 | ctx262k | F56 | – | succeeded |
| cg169-e65-d768-4-a | eval2 | R10 | M | D02 | d768 | ctx4k | F56 | – | succeeded |
| cg169-e65-d768-65-a | eval2 | R10 | M | D02 | d768 | ctx65k | F56 | – | succeeded |
| cg169-e65-q08-a | eval2 | R11 | M | D02 | 0.8B | qwen | F56 | – | failed |
| cg169-e65-q08-b | eval5 | R11 | M | D02 | 0.8B | qwen | F56 | – | succeeded |
| cg169-e65-q2b-a | eval2 | R11 | M | D02 | 2B | qwen | F56 | – | failed |
| cg169-e65-q2b-b | eval5 | R11 | M | D02 | 2B | qwen | F56 | – | succeeded |
| cg169-eB262-q2b-a | eval8 | R11 | M | D07 | 2B | qwen | – | – | succeeded |
| cg169-eH65-q08-a | eval6 | R11 | M | D06 | 0.8B | qwen | – | – | succeeded |
| cg169-eH65-q2b-a | eval6 | R11 | M | D06 | 2B | qwen | – | – | succeeded |
| cg169-ea65-d1024-16-a | eval5 | R10 | M | D03 | d1024 | ctx16k | – | – | succeeded |
| cg169-ea65-d1024-262-a | eval5 | R10 | M | D03 | d1024 | ctx262k | – | – | succeeded |
| cg169-ea65-d1024-4-a | eval5 | R10 | M | D03 | d1024 | ctx4k | – | – | succeeded |
| cg169-ea65-d1024-65-a | eval5 | R10 | M | D03 | d1024 | ctx65k | – | – | succeeded |
| cg169-ea65-d1536-16-a | eval5 | R09 | M | D03 | d1536 | ctx16k | – | – | succeeded |
| cg169-ea65-d1536-262-a | eval5 | R09 | M | D03 | d1536 | ctx262k | – | – | succeeded |
| cg169-ea65-d1536-4-a | eval5 | R09 | M | D03 | d1536 | ctx4k | – | – | succeeded |
| cg169-ea65-d1536-65-a | eval5 | R09 | M | D03 | d1536 | ctx65k | – | – | succeeded |
| cg169-ea65-d512-16-a | eval5 | R10 | M | D03 | d512 | ctx16k | – | – | succeeded |
| cg169-ea65-d512-262-a | eval5 | R10 | M | D03 | d512 | ctx262k | – | – | succeeded |
| cg169-ea65-d512-4-a | eval5 | R10 | M | D03 | d512 | ctx4k | – | – | succeeded |
| cg169-ea65-d512-65-a | eval5 | R10 | M | D03 | d512 | ctx65k | – | – | succeeded |
| cg169-ea65-d768-16-a | eval5 | R10 | M | D03 | d768 | ctx16k | – | – | succeeded |
| cg169-ea65-d768-262-a | eval5 | R10 | M | D03 | d768 | ctx262k | – | – | succeeded |
| cg169-ea65-d768-4-a | eval5 | R10 | M | D03 | d768 | ctx4k | – | – | succeeded |
| cg169-ea65-d768-65-a | eval5 | R10 | M | D03 | d768 | ctx65k | – | – | succeeded |
| cg169-ea65-q08-a | eval5 | R11 | M | D03 | 0.8B | qwen | – | – | succeeded |
| cg169-ea65-q2b-a | eval5 | R11 | M | D03 | 2B | qwen | – | – | succeeded |
| cg169-h65-d1536-16-a | eval6 | R09 | M | D06 | d1536 | ctx16k | – | – | succeeded |
| cg169-h65-d1536-16l200-a | eval6 | R09 | M | D06 | d1536 | ctx16k | F12 | – | succeeded |
| cg169-h65-d1536-65-a | eval6 | R09 | M | D06 | d1536 | ctx65k | – | – | succeeded |
| cg169-l16-d1024-16f4608a100-a | eval6 | R09 | M | D01 | d1024 | ctx16k | F17 | – | succeeded |
| cg169-l16-d1024-4f4608a200-a | eval6 | R10 | M | D01 | d1024 | ctx4k | F19 | – | succeeded |
| cg169-l16-d1024-4f4608a300-a | eval6 | R10 | M | D01 | d1024 | ctx4k | F21 | – | succeeded |
| cg169-l16-d1536-16f4608a100-a | eval6 | R09 | M | D01 | d1536 | ctx16k | F17 | – | succeeded |
| cg169-l16-d1536-16f8192a140-a | eval8 | R09 | M | D01 | d1536 | ctx16k | F03 | – | succeeded |
| cg169-l16-d1536-4f4608a200-a | eval6 | R09 | M | D01 | d1536 | ctx4k | F19 | – | succeeded |
| cg169-l16-d1536-4f4608a300-a | eval6 | R09 | M | D01 | d1536 | ctx4k | F21 | – | succeeded |
| cg169-l16-d2048-4f4608a200-a | eval6 | R07 | M | D01 | d2048 | ctx4k | F18 | – | succeeded |
| cg169-l16-d2048-4f4608a300-a | eval6 | R07 | M | D01 | d2048 | ctx4k | F20 | – | succeeded |
| cg169-l16-d2048-4f4608a400-a | eval8 | R07 | M | D01 | d2048 | ctx4k | F22 | – | succeeded |
| cg169-l16-d512-16f4608a100-a | eval6 | R10 | M | D01 | d512 | ctx16k | F16 | – | succeeded |
| cg169-l16-d512-16f4608a200-a | eval6 | R10 | M | D01 | d512 | ctx16k | F18 | – | succeeded |
| cg169-l16-d512-16f4608a50-a | eval6 | R10 | M | D01 | d512 | ctx16k | F15 | – | succeeded |
| cg169-l16-d512-4f4608a100-a | eval6 | R10 | M | D01 | d512 | ctx4k | F16 | – | succeeded |
| cg169-l16-d512-4f4608a200-a | eval6 | R10 | M | D01 | d512 | ctx4k | F18 | – | succeeded |
| cg169-l16-d512-4f4608a50-a | eval6 | R10 | M | D01 | d512 | ctx4k | F15 | – | succeeded |
| cg169-l16-d768-16f4608a100-a | eval6 | R10 | M | D01 | d768 | ctx16k | F16 | – | succeeded |
| cg169-l16-d768-16f4608a200-a | eval6 | R10 | M | D01 | d768 | ctx16k | F18 | – | succeeded |
| cg169-l16-d768-4f4608a100-a | eval6 | R10 | M | D01 | d768 | ctx4k | F16 | – | succeeded |
| cg169-l16-d768-4f4608a200-a | eval6 | R10 | M | D01 | d768 | ctx4k | F18 | – | succeeded |
| cg169-l65-d1024-16f16384a200-a | eval6 | R10 | M | D02 | d1024 | ctx16k | F08 | – | succeeded |
| cg169-l65-d1536-16f16384a100-a | eval6 | R09 | M | D02 | d1536 | ctx16k | F10 | – | succeeded |
| cg169-l65-d1536-16f16384a150-a | eval6 | R09 | M | D02 | d1536 | ctx16k | F11 | – | succeeded |
| cg169-l65-d1536-16f16384a200-a | eval6 | R09 | M | D02 | d1536 | ctx16k | F13 | – | succeeded |
| cg169-l65-d1536-16f16384a50-a | eval6 | R09 | M | D02 | d1536 | ctx16k | F09 | – | succeeded |
| cg169-l65-d512-16f16384a200-a | eval6 | R10 | M | D02 | d512 | ctx16k | F08 | – | succeeded |
| cg169-l65-d768-16f16384a200-a | eval6 | R10 | M | D02 | d768 | ctx16k | F08 | – | succeeded |
| cg169-la65-d1536-16f16384a200-a | eval6 | R09 | M | D03 | d1536 | ctx16k | F14 | – | succeeded |
| cg169-o16-d1536-16-a | eval6 | R09 | M | D08 | d1536 | ctx16k | F02 | – | succeeded |
| cg169-o16-d1536-4-a | eval6 | R09 | M | D08 | d1536 | ctx4k | F02 | – | succeeded |
| cg169-o16-q08-a | eval6 | R11 | M | D08 | 0.8B | qwen | – | – | succeeded |
| cg169-o16-q2b-a | eval6 | R11 | M | D08 | 2B | qwen | – | – | succeeded |
| cg169-o262-d1536-262-a | eval6 | R09 | M | D09 | d1536 | ctx262k | – | – | succeeded |
| cg169-o262-d1536-65-a | eval6 | R09 | M | D09 | d1536 | ctx65k | – | – | succeeded |
| cg169-o262-d1536-65l200-a | eval6 | R09 | M | D09 | d1536 | ctx65k | F23 | – | succeeded |
| cg169-o65-d1536-16-a | eval6 | R09 | M | D10 | d1536 | ctx16k | – | – | succeeded |
| cg169-o65-d1536-16l200-a | eval6 | R09 | M | D10 | d1536 | ctx16k | F12 | – | succeeded |
| cg169-o65-d1536-262-a | eval6 | R09 | M | D10 | d1536 | ctx262k | – | – | succeeded |
| cg169-o65-d1536-4-a | eval6 | R09 | M | D10 | d1536 | ctx4k | – | – | succeeded |
| cg169-o65-d1536-65-a | eval6 | R09 | M | D10 | d1536 | ctx65k | – | – | succeeded |
| cg169-o65-q08-a | eval6 | R11 | M | D10 | 0.8B | qwen | – | – | succeeded |
| cg169-o65-q2b-a | eval6 | R11 | M | D10 | 2B | qwen | – | – | succeeded |
| cg169-p16-d1024-16x1-u128-a | eval4 | R10 | M | D01 | d1024 | ctx16k | F02 | K01/30680 | succeeded |
| cg169-p16-d1024-16x1-u256-a | eval4 | R10 | M | D01 | d1024 | ctx16k | F02 | K01/30808 | succeeded |
| cg169-p16-d1024-16x1-u32-a | eval4 | R10 | M | D01 | d1024 | ctx16k | F02 | K01/30584 | succeeded |
| cg169-p16-d1024-16x1-u8-a | eval4 | R10 | M | D01 | d1024 | ctx16k | F02 | K01/30560 | succeeded |
| cg169-p16-d1024-16x16-u128-a | eval4 | R10 | M | D01 | d1024 | ctx16k | F02 | K02/30680 | succeeded |
| cg169-p16-d1024-16x16-u256-a | eval4 | R10 | M | D01 | d1024 | ctx16k | F02 | K02/30808 | succeeded |
| cg169-p16-d1024-16x16-u32-a | eval4 | R10 | M | D01 | d1024 | ctx16k | F02 | K02/30584 | succeeded |
| cg169-p16-d1024-16x16-u8-a | eval4 | R10 | M | D01 | d1024 | ctx16k | F02 | K02/30560 | succeeded |
| cg169-p16-d1024-16x16tail-u256-a | eval8 | R10 | M | D01 | d1024 | ctx16k | F25 | K02/30808 | succeeded |
| cg169-p16-d2048-16x1-u128-a | eval8 | R07 | M | D01 | d2048 | ctx16k | – | K06/220916 | succeeded |
| cg169-p16-d2048-16x1-u256-a | eval8 | R07 | M | D01 | d2048 | ctx16k | – | K06/221044 | succeeded |
| cg169-p16-d2048-16x1-u32-a | eval8 | R07 | M | D01 | d2048 | ctx16k | – | K06/220820 | succeeded |
| cg169-p16-d2048-16x1-u8-a | eval8 | R07 | M | D01 | d2048 | ctx16k | – | K06/220796 | succeeded |
| cg169-p16-d2048-16x16-u128-a | eval8 | R07 | M | D01 | d2048 | ctx16k | – | K07/220916 | succeeded |
| cg169-p16-d2048-16x16-u256-a | eval8 | R07 | M | D01 | d2048 | ctx16k | – | K07/221044 | running |
| cg169-p16-d2048-16x16-u32-a | eval8 | R07 | M | D01 | d2048 | ctx16k | – | K07/220820 | succeeded |
| cg169-p16-d2048-16x16-u8-a | eval8 | R07 | M | D01 | d2048 | ctx16k | – | K07/220796 | succeeded |
| cg169-p16-d512-16x1-u128-a | eval4 | R10 | M | D01 | d512 | ctx16k | F01 | K08/4058 | succeeded |
| cg169-p16-d512-16x1-u256-a | eval4 | R10 | M | D01 | d512 | ctx16k | F01 | K08/4186 | succeeded |
| cg169-p16-d512-16x1-u32-a | eval4 | R10 | M | D01 | d512 | ctx16k | F01 | K08/3962 | succeeded |
| cg169-p16-d512-16x1-u8-a | eval4 | R10 | M | D01 | d512 | ctx16k | F01 | K08/3938 | succeeded |
| cg169-p16-d512-16x16-u128-a | eval4 | R10 | M | D01 | d512 | ctx16k | F01 | K11/4058 | succeeded |
| cg169-p16-d512-16x16-u256-a | eval4 | R10 | M | D01 | d512 | ctx16k | F01 | K11/4186 | succeeded |
| cg169-p16-d512-16x16-u32-a | eval4 | R10 | M | D01 | d512 | ctx16k | F01 | K11/3962 | succeeded |
| cg169-p16-d512-16x16-u8-a | eval4 | R10 | M | D01 | d512 | ctx16k | F01 | K11/3938 | succeeded |
| cg169-p16-d512-16x16d16-u128-a | eval8 | R10 | M | D01 | d512 | ctx16k | – | K09/4058 | succeeded |
| cg169-p16-d512-16x16d16-u256-a | eval8 | R10 | M | D01 | d512 | ctx16k | – | K09/4186 | succeeded |
| cg169-p16-d512-16x16d16-u32-a | eval8 | R10 | M | D01 | d512 | ctx16k | – | K09/3962 | succeeded |
| cg169-p16-d512-16x16d16-u8-a | eval8 | R10 | M | D01 | d512 | ctx16k | – | K09/3938 | succeeded |
| cg169-p16-d512-16x16d4-u128-a | eval8 | R10 | M | D01 | d512 | ctx16k | – | K10/4058 | succeeded |
| cg169-p16-d512-16x16d4-u256-a | eval8 | R10 | M | D01 | d512 | ctx16k | – | K10/4186 | succeeded |
| cg169-p16-d512-16x16d4-u32-a | eval8 | R10 | M | D01 | d512 | ctx16k | – | K10/3962 | succeeded |
| cg169-p16-d512-16x16d4-u8-a | eval8 | R10 | M | D01 | d512 | ctx16k | – | K10/3938 | succeeded |
| cg169-p16-d512-16x16g-u128-a | eval6 | R10 | M | D01 | d512 | ctx16k | F50 | K12/4058 | succeeded |
| cg169-p16-d512-16x16g-u256-a | eval6 | R10 | M | D01 | d512 | ctx16k | F50 | K12/4186 | succeeded |
| cg169-p16-d512-16x16g-u32-a | eval6 | R10 | M | D01 | d512 | ctx16k | F50 | K12/3962 | succeeded |
| cg169-p16-d512-16x16g-u8-a | eval6 | R10 | M | D01 | d512 | ctx16k | F50 | K12/3938 | succeeded |
| cg169-p16-d512-16x16ga-u128-a | eval8 | R10 | M | D01 | d512 | ctx16k | F52 | K13/4058 | succeeded |
| cg169-p16-d512-16x16ga-u256-a | eval8 | R10 | M | D01 | d512 | ctx16k | F52 | K13/4186 | succeeded |
| cg169-p16-d512-16x16ga-u32-a | eval8 | R10 | M | D01 | d512 | ctx16k | F52 | K13/3962 | succeeded |
| cg169-p16-d512-16x16ga-u8-a | eval8 | R10 | M | D01 | d512 | ctx16k | F52 | K13/3938 | succeeded |
| cg169-p16-d512-16x16gs-u256-a | eval6 | R10 | M | D01 | d512 | ctx16k | – | K12/4186 | succeeded |
| cg169-p16-d512-16x16sg-u256-a | eval6 | R10 | M | D01 | d512 | ctx16k | F50 | K11/4186 | succeeded |
| cg169-p16-d512-16x16tail-u256-a | eval8 | R10 | M | D01 | d512 | ctx16k | F24 | K11/4186 | succeeded |
| cg169-p16-d512-16x4-u256-a | eval8 | R10 | M | D01 | d512 | ctx16k | – | K14/4186 | succeeded |
| cg169-p16-d512-16x4tail-u256-a | eval8 | R10 | M | D01 | d512 | ctx16k | F24 | K14/4186 | succeeded |
| cg169-p16-d512-16x64-u256-a | eval8 | R10 | M | D01 | d512 | ctx16k | – | K15/4186 | succeeded |
| cg169-p16-d768-16x1-u128-a | eval4 | R10 | M | D01 | d768 | ctx16k | F01 | K21/11548 | succeeded |
| cg169-p16-d768-16x1-u256-a | eval4 | R10 | M | D01 | d768 | ctx16k | – | K21/11676 | succeeded |
| cg169-p16-d768-16x1-u32-a | eval4 | R10 | M | D01 | d768 | ctx16k | F01 | K21/11452 | succeeded |
| cg169-p16-d768-16x1-u8-a | eval4 | R10 | M | D01 | d768 | ctx16k | F01 | K21/11428 | succeeded |
| cg169-p16-d768-16x16-u128-a | eval4 | R10 | M | D01 | d768 | ctx16k | F01 | K22/11548 | succeeded |
| cg169-p16-d768-16x16-u256-a | eval4 | R10 | M | D01 | d768 | ctx16k | – | K22/11676 | succeeded |
| cg169-p16-d768-16x16-u32-a | eval4 | R10 | M | D01 | d768 | ctx16k | F01 | K22/11452 | succeeded |
| cg169-p16-d768-16x16-u8-a | eval4 | R10 | M | D01 | d768 | ctx16k | F01 | K22/11428 | succeeded |
| cg169-p16-d768-16x16g-u128-a | eval8 | R10 | M | D01 | d768 | ctx16k | F51 | K23/11548 | succeeded |
| cg169-p16-d768-16x16g-u256-a | eval8 | R10 | M | D01 | d768 | ctx16k | F51 | K23/11676 | succeeded |
| cg169-p16-d768-16x16g-u32-a | eval8 | R10 | M | D01 | d768 | ctx16k | F51 | K23/11452 | succeeded |
| cg169-p16-d768-16x16g-u8-a | eval8 | R10 | M | D01 | d768 | ctx16k | F51 | K23/11428 | succeeded |
| cg169-p16-d768-16x16tail-u256-a | eval8 | R10 | M | D01 | d768 | ctx16k | F24 | K22/11676 | succeeded |
| cg169-p16-d768-16x4-u128-a | eval8 | R10 | M | D01 | d768 | ctx16k | – | K24/11548 | succeeded |
| cg169-p16-d768-16x4-u256-a | eval8 | R10 | M | D01 | d768 | ctx16k | – | K24/11676 | succeeded |
| cg169-p16-d768-16x4-u32-a | eval8 | R10 | M | D01 | d768 | ctx16k | – | K24/11452 | succeeded |
| cg169-p16-d768-16x4-u8-a | eval8 | R10 | M | D01 | d768 | ctx16k | – | K24/11428 | succeeded |
| cg169-p65-d1024-65x1-u128-a | eval8 | R10 | M | D02 | d1024 | ctx65k | F56 | K03/39640 | succeeded |
| cg169-p65-d1024-65x1-u32-a | eval8 | R10 | M | D02 | d1024 | ctx65k | F56 | K03/39544 | succeeded |
| cg169-p65-d1024-65x1-u64-a | eval8 | R10 | M | D02 | d1024 | ctx65k | F56 | K03/39576 | succeeded |
| cg169-p65-d1024-65x1-u8-a | eval8 | R10 | M | D02 | d1024 | ctx65k | F56 | K03/39520 | succeeded |
| cg169-p65-d1024-65x16g-u128-a | eval8 | R10 | M | D02 | d1024 | ctx65k | F58 | K04/39640 | succeeded |
| cg169-p65-d1024-65x16g-u32-a | eval8 | R10 | M | D02 | d1024 | ctx65k | F58 | K04/39544 | succeeded |
| cg169-p65-d1024-65x16g-u64-a | eval8 | R10 | M | D02 | d1024 | ctx65k | F58 | K04/39576 | succeeded |
| cg169-p65-d1024-65x16g-u8-a | eval8 | R10 | M | D02 | d1024 | ctx65k | F58 | K04/39520 | succeeded |
| cg169-p65-d1024-65x4-u128-a | eval8 | R10 | M | D02 | d1024 | ctx65k | F56 | K05/39640 | succeeded |
| cg169-p65-d1024-65x4-u32-a | eval8 | R10 | M | D02 | d1024 | ctx65k | F56 | K05/39544 | succeeded |
| cg169-p65-d1024-65x4-u64-a | eval8 | R10 | M | D02 | d1024 | ctx65k | F56 | K05/39576 | succeeded |
| cg169-p65-d1024-65x4-u8-a | eval8 | R10 | M | D02 | d1024 | ctx65k | F56 | K05/39520 | succeeded |
| cg169-p65-d512-65x1-u128-a | eval4 | R10 | M | D02 | d512 | ctx65k | F56 | K16/5211 | succeeded |
| cg169-p65-d512-65x1-u32-a | eval4 | R10 | M | D02 | d512 | ctx65k | F56 | K16/5115 | succeeded |
| cg169-p65-d512-65x1-u64-a | eval4 | R10 | M | D02 | d512 | ctx65k | F56 | K16/5147 | succeeded |
| cg169-p65-d512-65x1-u8-a | eval4 | R10 | M | D02 | d512 | ctx65k | F56 | K16/5091 | succeeded |
| cg169-p65-d512-65x16-u128-a | eval4 | R10 | M | D02 | d512 | ctx65k | F56 | K17/5211 | succeeded |
| cg169-p65-d512-65x16-u32-a | eval4 | R10 | M | D02 | d512 | ctx65k | F56 | K17/5115 | succeeded |
| cg169-p65-d512-65x16-u64-a | eval4 | R10 | M | D02 | d512 | ctx65k | F56 | K17/5147 | succeeded |
| cg169-p65-d512-65x16-u8-a | eval4 | R10 | M | D02 | d512 | ctx65k | F56 | K17/5091 | succeeded |
| cg169-p65-d512-65x16g-u128-a | eval6 | R10 | M | D02 | d512 | ctx65k | F55 | K18/5211 | succeeded |
| cg169-p65-d512-65x16g-u32-a | eval6 | R10 | M | D02 | d512 | ctx65k | F55 | K18/5115 | succeeded |
| cg169-p65-d512-65x16g-u64-a | eval6 | R10 | M | D02 | d512 | ctx65k | F55 | K18/5147 | succeeded |
| cg169-p65-d512-65x16g-u8-a | eval6 | R10 | M | D02 | d512 | ctx65k | F55 | K18/5091 | succeeded |
| cg169-p65-d512-65x16gs-u128-a | eval6 | R10 | M | D02 | d512 | ctx65k | F56 | K18/5211 | succeeded |
| cg169-p65-d512-65x16sg-u128-a | eval6 | R10 | M | D02 | d512 | ctx65k | F57 | K17/5211 | succeeded |
| cg169-p65-d512-65x4-u128-a | eval8 | R10 | M | D02 | d512 | ctx65k | F56 | K19/5211 | succeeded |
| cg169-p65-d512-65x64-u128-a | eval8 | R10 | M | D02 | d512 | ctx65k | F56 | K20/5211 | succeeded |
| cg169-p65-d768-65x1-u128-a | eval8 | R10 | M | D02 | d768 | ctx65k | F56 | K25/14897 | succeeded |
| cg169-p65-d768-65x1-u256-a | eval8 | R10 | M | D02 | d768 | ctx65k | F56 | K26/15025 | running |
| cg169-p65-d768-65x1-u32-a | eval8 | R10 | M | D02 | d768 | ctx65k | F56 | K25/14801 | succeeded |
| cg169-p65-d768-65x1-u64-a | eval8 | R10 | M | D02 | d768 | ctx65k | F56 | K25/14833 | succeeded |
| cg169-p65-d768-65x1-u8-a | eval8 | R10 | M | D02 | d768 | ctx65k | F56 | K25/14777 | succeeded |
| cg169-p65-d768-65x16g-u128-a | eval8 | R10 | M | D02 | d768 | ctx65k | F58 | K27/14897 | succeeded |
| cg169-p65-d768-65x16g-u256-a | eval8 | R10 | M | D02 | d768 | ctx65k | F58 | K28/15025 | running |
| cg169-p65-d768-65x16g-u32-a | eval8 | R10 | M | D02 | d768 | ctx65k | F58 | K27/14801 | succeeded |
| cg169-p65-d768-65x16g-u64-a | eval8 | R10 | M | D02 | d768 | ctx65k | F58 | K27/14833 | succeeded |
| cg169-p65-d768-65x16g-u8-a | eval8 | R10 | M | D02 | d768 | ctx65k | F58 | K27/14777 | succeeded |
| cg169-p65-d768-65x4-u128-a | eval8 | R10 | M | D02 | d768 | ctx65k | F56 | K29/14897 | succeeded |
| cg169-p65-d768-65x4-u256-a | eval8 | R10 | M | D02 | d768 | ctx65k | F56 | K30/15025 | running |
| cg169-p65-d768-65x4-u32-a | eval8 | R10 | M | D02 | d768 | ctx65k | F56 | K29/14801 | succeeded |
| cg169-p65-d768-65x4-u64-a | eval8 | R10 | M | D02 | d768 | ctx65k | F56 | K29/14833 | succeeded |
| cg169-p65-d768-65x4-u8-a | eval8 | R10 | M | D02 | d768 | ctx65k | F56 | K29/14777 | succeeded |
| cg169-r16-d1536-16-a | eval9 | R09 | C | D11 | d1536 | ctx16k | – | – | succeeded |
| cg169-r16-d1536-262-a | eval9 | R09 | C | D11 | d1536 | ctx262k | – | – | succeeded |
| cg169-r16-d1536-4-a | eval9 | R09 | C | D11 | d1536 | ctx4k | – | – | succeeded |
| cg169-r16-d1536-65-a | eval9 | R09 | C | D11 | d1536 | ctx65k | – | – | succeeded |
| cg169-r16-q08-a | eval9 | R11 | C | D11 | 0.8B | qwen | – | – | succeeded |
| cg169-r16-q2b-a | eval9 | R11 | C | D11 | 2B | qwen | – | – | succeeded |
| cg169-r65-d1536-16-a | eval9 | R09 | C | D12 | d1536 | ctx16k | – | – | succeeded |
| cg169-r65-d1536-16l200-a | eval9 | R09 | C | D12 | d1536 | ctx16k | F14 | – | succeeded |
| cg169-r65-d1536-262-a | eval9 | R09 | C | D12 | d1536 | ctx262k | – | – | succeeded |
| cg169-r65-d1536-65-a | eval9 | R09 | C | D12 | d1536 | ctx65k | – | – | succeeded |
| cg169-r65-q08-a | eval9 | R11 | C | D12 | 0.8B | qwen | – | – | succeeded |
| cg169-r65-q2b-a | eval9 | R11 | C | D12 | 2B | qwen | – | – | succeeded |
| cg169-s16-d1024-16x1-u128-a | eval8 | R10 | M | D13 | d1024 | ctx16k | F05 | K01/30680 | succeeded |
| cg169-s16-d1024-16x1-u256-a | eval8 | R10 | M | D13 | d1024 | ctx16k | F05 | K01/30808 | succeeded |
| cg169-s16-d1024-16x1-u32-a | eval8 | R10 | M | D13 | d1024 | ctx16k | F05 | K01/30584 | succeeded |
| cg169-s16-d1024-16x1-u8-a | eval8 | R10 | M | D13 | d1024 | ctx16k | F05 | K01/30560 | succeeded |
| cg169-s16-d1024-16x16-u128-a | eval8 | R10 | M | D13 | d1024 | ctx16k | F05 | K02/30680 | succeeded |
| cg169-s16-d1024-16x16-u256-a | eval8 | R10 | M | D13 | d1024 | ctx16k | F05 | K02/30808 | succeeded |
| cg169-s16-d1024-16x16-u32-a | eval8 | R10 | M | D13 | d1024 | ctx16k | F05 | K02/30584 | succeeded |
| cg169-s16-d1024-16x16-u8-a | eval8 | R10 | M | D13 | d1024 | ctx16k | F05 | K02/30560 | succeeded |
| cg169-s16-d1024-4q148-a | eval8 | R09 | M | D13 | d1024 | ctx4k | F07 | – | succeeded |
| cg169-s16-d1536-16-a | eval8 | R09 | M | D13 | d1536 | ctx16k | F04 | – | succeeded |
| cg169-s16-d1536-4-a | eval8 | R09 | M | D13 | d1536 | ctx4k | F04 | – | succeeded |
| cg169-s16-d1536-4q148-a | eval8 | R09 | M | D13 | d1536 | ctx4k | F07 | – | succeeded |
| cg169-s16-d1536-65-a | eval8 | R09 | M | D13 | d1536 | ctx65k | F04 | – | succeeded |
| cg169-s16-d2048-16x1-u128-a | eval8 | R07 | M | D13 | d2048 | ctx16k | F04 | K06/220916 | succeeded |
| cg169-s16-d2048-16x1-u256-a | eval8 | R07 | M | D13 | d2048 | ctx16k | F04 | K06/221044 | succeeded |
| cg169-s16-d2048-16x1-u32-a | eval8 | R07 | M | D13 | d2048 | ctx16k | F04 | K06/220820 | succeeded |
| cg169-s16-d2048-16x1-u8-a | eval8 | R07 | M | D13 | d2048 | ctx16k | F04 | K06/220796 | succeeded |
| cg169-s16-d2048-16x16-u128-a | eval8 | R07 | M | D13 | d2048 | ctx16k | F04 | K07/220916 | succeeded |
| cg169-s16-d2048-16x16-u256-a | eval8 | R07 | M | D13 | d2048 | ctx16k | F04 | K07/221044 | succeeded |
| cg169-s16-d2048-16x16-u32-a | eval8 | R07 | M | D13 | d2048 | ctx16k | F04 | K07/220820 | succeeded |
| cg169-s16-d2048-16x16-u8-a | eval8 | R07 | M | D13 | d2048 | ctx16k | F04 | K07/220796 | succeeded |
| cg169-s16-d2048-4q148-a | eval8 | R07 | M | D13 | d2048 | ctx4k | F06 | – | succeeded |
| cg169-s16-d512-16x1-u128-a | eval8 | R10 | M | D13 | d512 | ctx16k | F04 | K08/4058 | succeeded |
| cg169-s16-d512-16x1-u256-a | eval8 | R10 | M | D13 | d512 | ctx16k | F04 | K08/4186 | succeeded |
| cg169-s16-d512-16x1-u32-a | eval8 | R10 | M | D13 | d512 | ctx16k | F04 | K08/3962 | succeeded |
| cg169-s16-d512-16x1-u8-a | eval8 | R10 | M | D13 | d512 | ctx16k | F04 | K08/3938 | succeeded |
| cg169-s16-d512-16x16-u128-a | eval8 | R10 | M | D13 | d512 | ctx16k | F04 | K11/4058 | succeeded |
| cg169-s16-d512-16x16-u256-a | eval8 | R10 | M | D13 | d512 | ctx16k | F04 | K11/4186 | succeeded |
| cg169-s16-d512-16x16-u32-a | eval8 | R10 | M | D13 | d512 | ctx16k | F04 | K11/3962 | succeeded |
| cg169-s16-d512-16x16-u8-a | eval8 | R10 | M | D13 | d512 | ctx16k | F04 | K11/3938 | succeeded |
| cg169-s16-d512-4q148-a | eval8 | R09 | M | D13 | d512 | ctx4k | F06 | – | succeeded |
| cg169-s16-d768-16x1-u128-a | eval8 | R10 | M | D13 | d768 | ctx16k | F04 | K21/11548 | succeeded |
| cg169-s16-d768-16x1-u256-a | eval8 | R10 | M | D13 | d768 | ctx16k | F04 | K21/11676 | succeeded |
| cg169-s16-d768-16x1-u32-a | eval8 | R10 | M | D13 | d768 | ctx16k | F04 | K21/11452 | succeeded |
| cg169-s16-d768-16x1-u8-a | eval8 | R10 | M | D13 | d768 | ctx16k | F04 | K21/11428 | succeeded |
| cg169-s16-d768-16x16-u128-a | eval8 | R10 | M | D13 | d768 | ctx16k | F04 | K22/11548 | succeeded |
| cg169-s16-d768-16x16-u256-a | eval8 | R10 | M | D13 | d768 | ctx16k | F04 | K22/11676 | succeeded |
| cg169-s16-d768-16x16-u32-a | eval8 | R10 | M | D13 | d768 | ctx16k | F04 | K22/11452 | succeeded |
| cg169-s16-d768-16x16-u8-a | eval8 | R10 | M | D13 | d768 | ctx16k | F04 | K22/11428 | succeeded |
| cg169-s16-d768-4q148-a | eval8 | R09 | M | D13 | d768 | ctx4k | F06 | – | succeeded |
| cg169-s16-q08-a | eval8 | R11 | M | D14 | 0.8B | qwen | F04 | – | succeeded |
| cg169-s16-q2b-a | eval8 | R11 | M | D14 | 2B | qwen | F04 | – | succeeded |
| cg169-t16-d1024-16x16-u256-a | eval10 | R10 | M | D01 | d1024 | ctx16k | F60 | K02/30808 | succeeded |
| cg169-t16-d2048-16x1-u256-a | eval10 | R07 | M | D01 | d2048 | ctx16k | F59 | K06/221044 | succeeded |
| cg169-t16-d512-16x16-u256-a | eval10 | R10 | M | D01 | d512 | ctx16k | F59 | K11/4186 | succeeded |
| cg169-t16-q2b-a | eval10 | R11 | M | D01 | 2B | qwen | F59 | – | succeeded |
