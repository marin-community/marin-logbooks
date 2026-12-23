# Mochiko context launch manifest

This index covers 845 of 845 scripted attempts. Monitoring states through 2026-12-23 15:28 UTC include 15 failed, 19 killed, 10 running, 801 succeeded. Each job ID identifies a separate launch, including failed attempts and retries. The machine columns describe requested capacity. A coordinator can fail before its workers start.

## Replay conventions

Use the source commit in the marin-community/marin-logbooks repository and its locked workspace dependencies. The following templates reproduce the worker or coordinator arguments. Substitute the table values and the flags identified by F. A dash omits the corresponding argument.

```text
N  python -m logbooks.169-mochiko-context.natural_rows --out A/ID.npz FLAGS --corpus (the seven P panels)
H  python -m logbooks.169-mochiko-context.slot_plan --size SIZE --out A/ID.npz FLAGS --corpus (the seven P panels)
I  python -m logbooks.169-mochiko-context.intact_audit --size SIZE FLAGS --corpus (the seven P panels)
B  python -m logbooks.169-mochiko-context.residual_bias (use M arguments, paired frequency corrections)
V  python -m logbooks.169-mochiko-context.residual_audit (use M arguments, projection and causal checks)
D  python -m logbooks.169-mochiko-context.conditional_bias (use M arguments, conditional corrections)
Y  python -m logbooks.169-mochiko-context.conditional_audit (use M arguments, conditional causal checks)
J  python -m logbooks.169-mochiko-context.head_step (use M arguments, one head or intercept update)
K  python -m logbooks.169-mochiko-context.cache_audit (use M arguments, JSON audit report)
ID is JOB without the leading cg169-. Resolve --intact-plan and --intact-source filenames under A/.
R  python -m logbooks.169-mochiko-context.adapter_rows --out A/rows-s170-512-a.npz FLAGS --corpus (same seven panels as P)
F  python -m logbooks.169-mochiko-context.fit_adapter --size SIZE --checkpoint K/STEP --rows A/rows-s170-512-a.npz --sha256 b90923354d7b793bf12d8612bf41c593a73b369c7d996c7da2c5fe062dfd9502 --out A/JOB FLAGS
T  python -m logbooks.169-mochiko-context.train --version 2026.12.23 --size SIZE FLAGS --run
P  python -m logbooks.169-mochiko-context.pool_audit --size SIZE FLAGS --corpus 16k-2ed8f9a0.jsonl.gz 65k-0e41b287.jsonl.gz holdout16k-c9e353ec.jsonl.gz holdout65k-11bd92f4.jsonl.gz agent65k-78e9d7bf.jsonl.gz package16k-0e319815.jsonl.gz package65k-a0a5bc20.jsonl.gz
A  python -m logbooks.169-mochiko-context.train --version 2026.12.23 --size SIZE FLAGS
G  python -m logbooks.169-mochiko-context.agent_score --corpus PANEL --size SIZE --stage STAGE --out JOB.jsonl FLAGS
M  python -m logbooks.169-mochiko-context.measure --corpus PANEL --size SIZE --stage STAGE --out JOB.jsonl FLAGS
C  python -m logbooks.169-mochiko-context.mrcr_choice score --corpus PANEL --size SIZE --stage STAGE --out JOB.jsonl FLAGS
```

For a K/STEP entry, append `--checkpoint ROOT/grug/RUN/2026.12.23/checkpoints/step-STEP`. RUN comes from the artifact table and ROOT is the regional storage root. Other native evaluations resolve the final Mochiko checkpoint at the indicated size and stage using version `2026.12.11`. Qwen uses the pinned base weights below. The output basename always follows the job ID.

A is the adapters directory of this experiment. Resolve adapter basenames under A. A step zero probe has the step 32 down projection and a zero up projection or a zero log scale. F trains only the small adapter at one row per step.

Training starts from the final 4K checkpoint for 16K, or the final 16K checkpoint for 65K. The --from-16k flags select the matching 16K pilot. Use the Harrier sample `grug/mochiko/harrier-d2048-sample/2026.12.15` for the sampled pilots. The initial train1 attempt requested the original store. The global batch is 4,194,304 tokens per update. CP is the context-parallel degree. The notebook records the data construction commands and failure diagnoses.

## Source commits

| Snapshot | Commit |
| --- | --- |
| adapter1 | `afacd595107041712b08b103e004594309157f7f` |
| adapter2 | `8ea4421b30d706b1fe356015b0ce615fbc995e82` |
| adapter3 | `fc5664e7dfd73ae6efa455beb6c9d78659c38466` |
| bias1 | `9ee5cbd86f503d13e133bc3b2e48b3b52ab30133` |
| bias2 | `4dd47a85a997e9d149c9918e50fd75922e699210` |
| bias3 | `7464b206a3f12056673207f5b476517051132777` |
| bias4 | `22127d7bac36abd73b3b0878035a0dad76998f91` |
| bias5 | `5312739efa4b582943f5711f7550dd9e7824fba2` |
| bias6 | `97cd9f270e029c3133db4ed5c24419c6a9133d19` |
| cache1 | `49ed31d1fd15e0cd6f9d60d0c3b7581c4bfd6674` |
| cache2 | `6365f91d7d0a94c30313e4747c48f1cb3ac57edb` |
| cache3 | `8c167cca24c215090a2c2172492ea1ed6c2d1c3b` |
| cache4 | `e9e99000fdbbae12dd128a92fcb6bd057239e3d9` |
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
| head1 | `726444088b0f8bb0d3b9b2ce253efa7c46c35c68` |
| intact1 | `9522169072fb8a18c3cc0c5d2f958bc24ca4854c` |
| intact2 | `5dd828008aad430c38e7caf539e6994beb2c8278` |
| intact3 | `900a552fb806e9526439e4a9958d9c7eff4ce5bd` |
| intact4 | `fa882f95b1ccc43368166370c076bc5100c92a90` |
| train1 | `7b7248c448244570de05bb706d5f9bd780fdff97` |
| train10 | `7de7deb3b58882e6193edbb8b53ee640437f7a3e` |
| train11 | `5f728a5ee85e3d10e3709a669b4b79e9b3f6d1b6` |
| train12 | `d1241db8ea44f4483d2b20870c82ff5ba93ae58e` |
| train13 | `66b6461ae8eb2c4bf955b2727b8823af58b851cb` |
| train14 | `a0b39c92c7ec7174fa2689702d70b4c0c11bd5f8` |
| train15 | `8c1bc86c6cc225814fa8fcfcc21a16c56dac5bae` |
| train16 | `b7faf2937dcc0976d02c328d58060f2d3909eace` |
| train17 | `f0ff6a1cc679e296dae814574cb81439830c70ef` |
| train18 | `f6d1127ef85f09d79f47192c0e455c844edff86d` |
| train2 | `372bfb3bfdff6e2691120acafc43bdda9406b327` |
| train20 | `f8fc4ff87cba018ccf34ee09ef6b4eed63dfc440` |
| train21 | `1ce1b64f91f9fb3f9d0aa01c7943aff6786d67fb` |
| train22 | `fa63989324d263332cfe64f73f3e34869ca03247` |
| train23 | `ca1a53f7efc59aca8850c44c5d100ca587025a19` |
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
| F16 | `--continuous-cache --sources book code --conditions 4k 16k full` |
| F17 | `--kind rank8 --rate 0.0005 --seed 169 --save 32 128 512` |
| F18 | `--kind rank8 --rate 0.002 --seed 169 --save 32 128 512` |
| F19 | `--kind scale --rate 0.01 --seed 169 --save 32 128 512` |
| F20 | `--log-scale 16384 .20 1 --sources book code lookup mrcr` |
| F21 | `--log-scale 16384 0.05 1 --sources book code lookup mrcr` |
| F22 | `--log-scale 16384 0.1 1 --sources book code lookup mrcr` |
| F23 | `--log-scale 16384 0.15 1 --sources book code lookup mrcr` |
| F24 | `--log-scale 16384 0.2 1` |
| F25 | `--log-scale 16384 0.2 1 --conditions swapped --sources book code` |
| F26 | `--log-scale 16384 0.2 1 --sources agent` |
| F27 | `--log-scale 16384 0.2 1 --sources book code lookup mrcr` |
| F28 | `--log-scale 16384 0.20 1` |
| F29 | `--log-scale 4608 0.05 1` |
| F30 | `--log-scale 4608 0.1 1` |
| F31 | `--log-scale 4608 0.10 1 --batch-tokens 32768` |
| F32 | `--log-scale 4608 0.2 1` |
| F33 | `--log-scale 4608 0.2 1 --batch-tokens 32768` |
| F34 | `--log-scale 4608 0.3 1` |
| F35 | `--log-scale 4608 0.3 1 --batch-tokens 32768` |
| F36 | `--log-scale 4608 0.40 1` |
| F37 | `--log-scale 65536 0.20 1` |
| F38 | `--log-scale 8192 0.14 1` |
| F39 | `--log-scale 8192 0.14 1 --batch-tokens 32768` |
| F40 | `--phase 16k --updates 1153 --at-update 8 --at-update 32 --at-update 128 --at-update 512 --at-update 1024 --long-weight 4 --wandb-mode offline --continue-after 256` |
| F41 | `--phase 16k --updates 2048 --at-update 8 --at-update 32 --at-update 128 --at-update 256 --at-update 512 --at-update 1024 --long-weight 16 --wandb-mode offline --accelerator GB200 --attention growing` |
| F42 | `--phase 16k --updates 2048 --at-update 8 --at-update 32 --at-update 128 --at-update 256 --at-update 512 --at-update 1024 --long-weight 4 --wandb-mode offline --accelerator GB200` |
| F43 | `--phase 16k --updates 256 --at-update 8 --at-update 16 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --mesh 4 1` |
| F44 | `--phase 16k --updates 256 --at-update 8 --at-update 16 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --mesh 4 1` |
| F45 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline` |
| F46 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --accelerator GB200` |
| F47 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --accelerator GB200 --mesh 4 1` |
| F48 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --mesh 4 1` |
| F49 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --mesh 4 4` |
| F50 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline` |
| F51 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --accelerator GB200` |
| F52 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 4 1` |
| F53 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --attention growing` |
| F54 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --attention growing --agent-weight 3 --code-weight 1.17` |
| F55 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --distant-factor 16` |
| F56 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --distant-factor 4` |
| F57 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --lr-multiplier 2` |
| F58 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --replay-fraction 0.02` |
| F59 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 4 --wandb-mode offline` |
| F60 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 4 --wandb-mode offline --attention growing` |
| F61 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 4 --wandb-mode offline --attention growing --data-seed 169 --lr-multiplier .75` |
| F62 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 4 --wandb-mode offline --data-seed 169` |
| F63 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 4 --wandb-mode offline --data-seed 169 --attention growing` |
| F64 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 64 --wandb-mode offline` |
| F65 | `--phase 65k --updates 1024 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --mesh 4 1 --continue-after 128` |
| F66 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline` |
| F67 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --data-seed 169 --attention growing` |
| F68 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --attention early --continue-after 128` |
| F69 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --attention growing` |
| F70 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --data-seed 169` |
| F71 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 1 --wandb-mode offline --continue-after 128` |
| F72 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --continue-after 128 --attention growing` |
| F73 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --continue-after 128` |
| F74 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 112 --long-weight 16 --wandb-mode offline --mesh 4 1 --attention growing` |
| F75 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 80 --at-update 96 --long-weight 16 --wandb-mode offline --mesh 4 1 --attention growing` |
| F76 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 96 --long-weight 16 --wandb-mode offline --mesh 4 1 --attention growing` |
| F77 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --mesh 1 1 --attention growing` |
| F78 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --mesh 4 1 --attention growing` |
| F79 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --mesh 4 1` |
| F80 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 1 --wandb-mode offline` |
| F81 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline` |
| F82 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --attention growing` |
| F83 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --attention growing --history row` |
| F84 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --attention growing --intact-plan slots-d768-u128-a.npz e865366848e0521e2c86aa969a37344c69c9d38b0006a47cd81f3c7242c36b53` |
| F85 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --attention growing --intact-plan slots-d768-u128-a.npz e865366848e0521e2c86aa969a37344c69c9d38b0006a47cd81f3c7242c36b53 --intact-source natural-s171-2048-b.npz b75b3a286f41ff743b01eb3da84944a8ade431617c70041fa41fccb8761b9834` |
| F86 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --mesh 4 1` |
| F87 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline` |
| F88 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention early` |
| F89 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing` |
| F90 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --history row` |
| F91 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --long-pool-min 262144` |
| F92 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --tail-factor 3` |
| F93 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --tail-factor 3 --audit-tail-rows 128` |
| F94 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --mesh 4 1` |
| F95 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 64 --wandb-mode offline` |
| F96 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --continue-after 1024` |
| F97 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --data-seed 169 --attention growing --continue-after 1024` |
| F98 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --attention growing --continue-after 1024` |
| F99 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --data-seed 169 --continue-after 1024` |
| F100 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --attention growing --continue-after 128 --continue-after 1024` |
| F101 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --continue-after 128 --continue-after 1024` |
| F102 | `--phase 65k --updates 184 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 4 --wandb-mode offline --from-16k 4 1153 --from-16k-continue-after 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 512 --from-16k-at-update 1024` |
| F103 | `--phase 65k --updates 184 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 4 --wandb-mode offline --from-16k 4 1153 --from-16k-continue-after 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 512 --from-16k-at-update 1024 --attention growing` |
| F104 | `--phase 65k --updates 2048 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --at-update 1024 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024 --attention growing --continue-after 512` |
| F105 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline` |
| F106 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --data-seed 169` |
| F107 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --data-seed 169 --attention growing` |
| F108 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 1 --wandb-mode offline --continue-after 128` |
| F109 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 16 --wandb-mode offline --continue-after 128 --attention growing` |
| F110 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 4 --wandb-mode offline --continue-after 128` |
| F111 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 4 --wandb-mode offline --continue-after 128 --attention growing` |
| F112 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024` |
| F113 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024 --attention growing` |
| F114 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 1 1 --attention growing` |
| F115 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 2 1 --attention growing` |
| F116 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 2 1 --step-diagnostic --attention growing` |
| F117 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 2 1 --step-diagnostic --attention growing --gram-product dense` |
| F118 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --from-16k 4 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --attention growing` |
| F119 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --mesh 4 2 --attention growing` |
| F120 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024` |
| F121 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024 --attention growing` |
| F122 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --from-16k 4 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128` |
| F123 | `--phase 65k --updates 534 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --continue-after 384` |
| F124 | `--phase 65k --updates 534 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --attention growing --continue-after 128 --continue-after 384` |
| F125 | `--phase 65k --updates 534 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --attention growing --continue-after 128 --continue-after 384` |
| F126 | `--phase 65k --updates 534 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --continue-after 128 --continue-after 384` |
| F127 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing` |
| F128 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 4 --wandb-mode offline --direct-from-4k` |
| F129 | `--qk 1.3 --log-scale 4608 .2 1` |
| F130 | `--qk 1.3 --log-scale 4608 .20 1` |
| F131 | `--qk 1.3 --log-scale 4608 .20 1 --conditions 4k 16k --batch-tokens 32768` |
| F132 | `--qk 1.3 --log-scale 4608 .20 1 --sources book code agent` |
| F133 | `--qk 1.3 --log-scale 4608 .20 1 --token-losses` |
| F134 | `--qk 1.30 --log-scale 1536 0.105 1 --batch-tokens 32768` |
| F135 | `--qk 1.30 --log-scale 4608 .20 1` |
| F136 | `--qk 1.38 --log-scale 4608 0.14 1 --batch-tokens 32768` |
| F137 | `--qk 1.48` |
| F138 | `--qk 1.48 --batch-tokens 32768` |
| F139 | `--qk 1.48 --log-scale 16384 .2 1 --sources book code lookup mrcr` |
| F140 | `--qk 1.48 --log-scale 16384 .20 1 --conditions swapped --sources book code` |
| F141 | `--qk 1.48 --log-scale 5632 .113 1` |
| F142 | `--qk 1.48 --log-scale 5632 .113 1 --conditions 4k 16k 65k --batch-tokens 32768` |
| F143 | `--qk 1.48 --log-scale 5632 .113 1 --conditions swapped --sources book code` |
| F144 | `--qk 1.48 --log-scale 5632 .113 1 --continuous-cache --sources book code --conditions 4k 16k full` |
| F145 | `--qk 1.48 --log-scale 5632 .113 1 --sources agent` |
| F146 | `--qk 1.48 --log-scale 5632 .113 1 --sources agent --conditions 4k 16k 32k full` |
| F147 | `--qk 1.48 --log-scale 5632 .113 1 --sources book agent` |
| F148 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code` |
| F149 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full` |
| F150 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0` |
| F151 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 16384` |
| F152 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 4096` |
| F153 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --similarity-scale 32` |
| F154 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --similarity-scale 8` |
| F155 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions full --history-guard 0` |
| F156 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr` |
| F157 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --depth-ramp -.08` |
| F158 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --depth-ramp .08` |
| F159 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-h-a-0.npz` |
| F160 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-h-a-128.npz` |
| F161 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-h-a-32.npz` |
| F162 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-h-a-512.npz` |
| F163 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-l-a-128.npz` |
| F164 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-l-a-32.npz` |
| F165 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-l-a-512.npz` |
| F166 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-s-a-0.npz` |
| F167 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-s-a-128.npz` |
| F168 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-s-a-32.npz` |
| F169 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-s-a-512.npz` |
| F170 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --uniform-ramp -.08` |
| F171 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --uniform-ramp .08` |
| F172 | `--qk 1.48 --log-scale 8192 0.14 1 --batch-tokens 32768` |
| F173 | `--qk 1.66 --log-scale 32768 0.2025 1 --sources book code lookup mrcr` |
| F174 | `--seed 170 --rows 512` |
| F175 | `--seed 171 --rows 2048` |
| F176 | `--sources agent` |
| F177 | `--sources agent --conditions 4k 16k 32k full` |
| F178 | `--sources book agent` |
| F179 | `--sources book code --conditions 4k 16k 32k full` |
| F180 | `--sources book code --conditions 4k 16k 32k full --history-guard 0` |
| F181 | `--sources book code agent` |
| F182 | `--sources book code lookup mrcr` |
| F183 | `--sources book code lookup mrcr --log-scale 16384 0.2 1` |
| F184 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .2 1` |
| F185 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1` |
| F186 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1 --token-losses` |
| F187 | `--sources book code lookup mrcr --qk 1.48 --log-scale 5632 .113 1` |
| F188 | `--sources book code lookup mrcr --qk 1.48 --log-scale 5632 .113 1 --token-losses` |
| F189 | `--sources book code lookup mrcr --token-losses` |
| F190 | `--token-losses` |
| F191 | `--token-losses --conditions 4k full --sources book code agent` |
| F192 | `--token-losses --conditions 4k full --sources book code agent --batch-tokens 32768` |
| F193 | `--updates 128 --intact-plan slots-d768-u128-a.npz e865366848e0521e2c86aa969a37344c69c9d38b0006a47cd81f3c7242c36b53 --intact-source natural-s171-2048-b.npz b75b3a286f41ff743b01eb3da84944a8ade431617c70041fa41fccb8761b9834` |
| F194 | `--updates 128 --long-weight 4 --long-pool-min 262144` |
| F195 | `--updates 128 --max-pairs 1024` |
| F196 | `--updates 256 --at-update 32 --at-update 128` |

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
| K11 | `cg169-d1024-65k-x16-1429-from1024-9b5263c5` |
| K12 | `cg169-d1024-65k-x16-1429-growing-from1024-444c3823` |
| K13 | `cg169-d1024-65k-x16-1429-growing-from1024-79fa758e` |
| K14 | `cg169-d1024-65k-x16-512-p256-growing-319fb8f5` |
| K15 | `cg169-d1024-65k-x4-1024-4c4963ec` |
| K16 | `cg169-d1024-65k-x4-1024-early-from128-0e73abfd` |
| K17 | `cg169-d1024-65k-x4-1024-from128-024c8e0d` |
| K18 | `cg169-d1024-65k-x4-1024-growing-5c6482fa` |
| K19 | `cg169-d1024-65k-x4-128-54fd1d59` |
| K20 | `cg169-d1024-65k-x4-128-early-8e15024e` |
| K21 | `cg169-d1024-65k-x4-1429-from1024-07280659` |
| K22 | `cg169-d1024-65k-x4-1429-from1024-84038fb2` |
| K23 | `cg169-d1024-65k-x4-1429-growing-from1024-618e7204` |
| K24 | `cg169-d1024-65k-x4-512-p256-202ed4a0` |
| K25 | `cg169-d1536-16k-x1-256-n4cp1-186af3c0` |
| K26 | `cg169-d1536-16k-x16-256-n4cp1-25f40583` |
| K27 | `cg169-d1536-65k-x16-128-n4cp1-bf01be3f` |
| K28 | `cg169-d1536-65k-x4-1024-n4cp1-from128-21875b89` |
| K29 | `cg169-d1536-65k-x4-128-n4cp1-4cd795a8` |
| K30 | `cg169-d2048-16k-x1-256-gb200-4b5203ca` |
| K31 | `cg169-d2048-16k-x16-2048-growing-gb200-990270aa` |
| K32 | `cg169-d2048-16k-x16-256-gb200-e20d4b0d` |
| K33 | `cg169-d2048-16k-x4-2048-gb200-486cb765` |
| K34 | `cg169-d2048-65k-x16-512-p2048-gb200-13e81c70` |
| K35 | `cg169-d2048-65k-x16-512-p2048-growing-gb200-629d81bb` |
| K36 | `cg169-d2048-65k-x4-512-p2048-gb200-3a5e25c1` |
| K37 | `cg169-d2048-65k-x4-512-p2048-growing-gb200-bfcdf408` |
| K38 | `cg169-d512-16k-x1-256-f6559370` |
| K39 | `cg169-d512-16k-x16-256-distant16-3da4ce0c` |
| K40 | `cg169-d512-16k-x16-256-distant4-81f5ab19` |
| K41 | `cg169-d512-16k-x16-256-f49dfb37` |
| K42 | `cg169-d512-16k-x16-256-growing-20bde503` |
| K43 | `cg169-d512-16k-x16-256-growing-54b8d883` |
| K44 | `cg169-d512-16k-x16-256-lr2-31bbe88a` |
| K45 | `cg169-d512-16k-x16-256-replay0p02-3697b212` |
| K46 | `cg169-d512-16k-x4-1153-from256-4824810c` |
| K47 | `cg169-d512-16k-x4-256-50ec29f7` |
| K48 | `cg169-d512-16k-x4-256-951ae02a` |
| K49 | `cg169-d512-16k-x4-256-growing-e2ea021b` |
| K50 | `cg169-d512-16k-x4-256-growing-e47430a8` |
| K51 | `cg169-d512-16k-x4-256-growing-lr0p75-aa6905db` |
| K52 | `cg169-d512-16k-x64-256-9bdbc3d5` |
| K53 | `cg169-d512-65k-x1-128-de778bdb` |
| K54 | `cg169-d512-65k-x16-128-0f9db6a4` |
| K55 | `cg169-d512-65k-x16-128-growing-98f75f67` |
| K56 | `cg169-d512-65k-x4-128-54fd1d59` |
| K57 | `cg169-d512-65k-x4-184-p1153-a5c2447e` |
| K58 | `cg169-d512-65k-x4-184-p1153-growing-ed0cdeae` |
| K59 | `cg169-d512-65k-x64-128-98bff48f` |
| K60 | `cg169-d768-16k-x1-256-f6559370` |
| K61 | `cg169-d768-16k-x16-256-f49dfb37` |
| K62 | `cg169-d768-16k-x16-256-growing-20bde503` |
| K63 | `cg169-d768-16k-x4-256-951ae02a` |
| K64 | `cg169-d768-16k-x4-256-growing-e47430a8` |
| K65 | `cg169-d768-65k-x1-128-de778bdb` |
| K66 | `cg169-d768-65k-x1-384-from128-77837f35` |
| K67 | `cg169-d768-65k-x16-128-growing-98f75f67` |
| K68 | `cg169-d768-65k-x16-128-growing-intact-08130c98` |
| K69 | `cg169-d768-65k-x16-128-growing-natural-3f0d7bcc` |
| K70 | `cg169-d768-65k-x16-128-growing-row-9012cd0f` |
| K71 | `cg169-d768-65k-x16-384-76c8b9cb` |
| K72 | `cg169-d768-65k-x16-384-growing-from128-adf862dd` |
| K73 | `cg169-d768-65k-x16-512-p256-growing-069beaa2` |
| K74 | `cg169-d768-65k-x16-534-from384-6a03547f` |
| K75 | `cg169-d768-65k-x16-534-growing-from384-4186e0ed` |
| K76 | `cg169-d768-65k-x16-768-direct4k-growing-f72c2318` |
| K77 | `cg169-d768-65k-x4-128-54fd1d59` |
| K78 | `cg169-d768-65k-x4-128-early-8e15024e` |
| K79 | `cg169-d768-65k-x4-128-growing-d1f511ff` |
| K80 | `cg169-d768-65k-x4-128-growing-pool262144-16679cbc` |
| K81 | `cg169-d768-65k-x4-128-growing-row-6c5eb72b` |
| K82 | `cg169-d768-65k-x4-128-growing-tail3-f2831894` |
| K83 | `cg169-d768-65k-x4-384-bd2fc568` |
| K84 | `cg169-d768-65k-x4-384-from128-82189c0f` |
| K85 | `cg169-d768-65k-x4-384-growing-7e3fe02f` |
| K86 | `cg169-d768-65k-x4-384-growing-from128-5e1ee3ab` |
| K87 | `cg169-d768-65k-x4-512-p256-3971053a` |
| K88 | `cg169-d768-65k-x4-534-from384-91165031` |
| K89 | `cg169-d768-65k-x4-534-growing-from384-59d2cffa` |
| K90 | `cg169-d768-65k-x4-768-direct4k-ea09aa31` |

## Training attempts

| Job | Snapshot | Profile | Workers | Size | Flags | Artifact | State |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cg169-tr1024-16-x1-a | train2 | R03 | 4×8 H100, CP1 | d1024 | F45 | K01 | succeeded |
| cg169-tr1024-16-x16-a | train2 | R03 | 4×8 H100, CP1 | d1024 | F50 | K02 | succeeded |
| cg169-tr1024-16-x16-grow-a | train7 | R03 | 4×8 H100, CP1 | d1024 | F53 | K03 | succeeded |
| cg169-tr1024-16-x4-a | train7 | R03 | 4×8 H100, CP1 | d1024 | F59 | K04 | succeeded |
| cg169-tr1024-65-x1-a | train4 | R03 | 1×8 H100, CP1 | d1024 | F80 | K06 | succeeded |
| cg169-tr1024-65-x1-to1024-a | train8 | R09 | 1×8 H100, CP1 | d1024 | F71 | K05 | succeeded |
| cg169-tr1024-65-x16-grow-a | train4 | R03 | 1×8 H100, CP1 | d1024 | F82 | K10 | succeeded |
| cg169-tr1024-65-x16-grow-p256-to512-a | train22 | R03 | 1×8 H100, CP1 | d1024 | F118 | – | running |
| cg169-tr1024-65-x16-grow-seed169-to1024-a | train17 | R03 | 1×8 H100, CP1 | d1024 | F67 | K08 | succeeded |
| cg169-tr1024-65-x16-grow-seed169-to1429-a | train22 | R03 | 1×8 H100, CP1 | d1024 | F97 | K13 | succeeded |
| cg169-tr1024-65-x16-grow-to1024-a | train8 | R09 | 1×8 H100, CP1 | d1024 | F72 | K09 | succeeded |
| cg169-tr1024-65-x16-grow-to1429-a | train22 | R03 | 1×8 H100, CP1 | d1024 | F100 | K12 | succeeded |
| cg169-tr1024-65-x16-std-to1024-a | train10 | R03 | 1×8 H100, CP1 | d1024 | F66 | K07 | succeeded |
| cg169-tr1024-65-x16-to1429-a | train22 | R03 | 1×8 H100, CP1 | d1024 | F96 | K11 | succeeded |
| cg169-tr1024-65-x4-a | train7 | R03 | 1×8 H100, CP1 | d1024 | F87 | K19 | succeeded |
| cg169-tr1024-65-x4-early-a | train13 | R03 | 1×8 H100, CP1 | d1024 | F88 | K20 | succeeded |
| cg169-tr1024-65-x4-early-to1024-a | train14 | R03 | 1×8 H100, CP1 | d1024 | F68 | K16 | succeeded |
| cg169-tr1024-65-x4-grow-to1024-a | train10 | R03 | 1×8 H100, CP1 | d1024 | F69 | K18 | succeeded |
| cg169-tr1024-65-x4-grow-to1429-a | train22 | R03 | 1×8 H100, CP1 | d1024 | F98 | K23 | succeeded |
| cg169-tr1024-65-x4-p256-to512-a | train22 | R03 | 1×8 H100, CP1 | d1024 | F122 | – | running |
| cg169-tr1024-65-x4-seed169-to1024-a | train17 | R03 | 1×8 H100, CP1 | d1024 | F70 | K15 | succeeded |
| cg169-tr1024-65-x4-seed169-to1429-a | train22 | R03 | 1×8 H100, CP1 | d1024 | F99 | K22 | succeeded |
| cg169-tr1024-65-x4-to1024-a | train8 | R09 | 1×8 H100, CP1 | d1024 | F73 | K17 | succeeded |
| cg169-tr1024-65-x4-to1429-a | train22 | R03 | 1×8 H100, CP1 | d1024 | F101 | K21 | succeeded |
| cg169-tr1536-16-x1-a | train2 | R03 | 8×8 H100, CP1 | d1536 | F45 | – | killed |
| cg169-tr1536-16-x1-b | train2 | R07 | 8×8 H100, CP1 | d1536 | F45 | – | killed |
| cg169-tr1536-16-x1-block-a | train7 | R08 | 4×8 H100, CP1 | d1536 | F43 | K25 | succeeded |
| cg169-tr1536-16-x1-c | train6 | R07 | 4×8 H100, CP1 | d1536 | F48 | – | killed |
| cg169-tr1536-16-x1-cp4-a | train7 | R07 | 4×8 H100, CP4 | d1536 | F49 | – | killed |
| cg169-tr1536-16-x1-d | train6 | R06 | 4×8 H100, CP1 | d1536 | F48 | – | killed |
| cg169-tr1536-16-x1-gb-a | train7 | R22 | 8×4 GB200, CP1 | d1536 | F47 | – | killed |
| cg169-tr1536-16-x16-block-a | train7 | R08 | 4×8 H100, CP1 | d1536 | F44 | K26 | succeeded |
| cg169-tr1536-16-x16-gb-a | train7 | R22 | 8×4 GB200, CP1 | d1536 | F52 | – | killed |
| cg169-tr1536-65-x16-grow-cp2-a | train17 | R08 | 4×8 H100, CP2 | d1536 | F119 | – | killed |
| cg169-tr1536-65-x16-grow-dense-gb-a | train20 | R22 | 4×4 GB200, CP1 | d1536 | F117 | – | killed |
| cg169-tr1536-65-x16-grow-diag-gb-a | train18 | R22 | 4×4 GB200, CP1 | d1536 | F116 | – | killed |
| cg169-tr1536-65-x16-grow-n1-gb-a | train15 | R22 | 2×4 GB200, CP1 | d1536 | F114 | – | killed |
| cg169-tr1536-65-x16-grow-n2-gb-a | train15 | R22 | 4×4 GB200, CP1 | d1536 | F115 | – | killed |
| cg169-tr1536-65-x16-grow-nolt-cp1-a | train15 | R05 | 4×8 H100, CP1 | d1536 | F74 | – | killed |
| cg169-tr1536-65-x16-grow-serial-cp1-b | train15 | R21 | 4×8 H100, CP1 | d1536 | F76 | – | killed |
| cg169-tr1536-65-x16-grow-serial-cp1-c | train15 | R04 | 4×8 H100, CP1 | d1536 | F75 | – | killed |
| cg169-tr1536-65-x16-grow-serial-cp1-n1-a | train15 | R04 | 1×8 H100, CP1 | d1536 | F77 | – | killed |
| cg169-tr1536-65-x16-grow-sync-cp1-a | train15 | R08 | 4×8 H100, CP1 | d1536 | F78 | – | killed |
| cg169-tr1536-65-x16-std-cp1-a | train15 | R08 | 4×8 H100, CP1 | d1536 | F86 | K27 | succeeded |
| cg169-tr1536-65-x4-block-a | train7 | R08 | 4×8 H100, CP4 | d1536 | F87 | – | killed |
| cg169-tr1536-65-x4-cp1-a | train13 | R08 | 4×8 H100, CP1 | d1536 | F94 | – | killed |
| cg169-tr1536-65-x4-sync-cp1-a | train15 | R08 | 4×8 H100, CP1 | d1536 | F79 | K29 | succeeded |
| cg169-tr1536-65-x4-to1024-sync-cp1-a | train15 | R08 | 4×8 H100, CP1 | d1536 | F65 | – | running |
| cg169-tr2048-16-x1-gb-a | train7 | R22 | 16×4 GB200, CP1 | d2048 | F46 | K30 | succeeded |
| cg169-tr2048-16-x16-gb-a | train7 | R22 | 16×4 GB200, CP1 | d2048 | F51 | K32 | succeeded |
| cg169-tr2048-16-x16-grow-to2048-gb-a | train8 | R23 | 16×4 GB200, CP1 | d2048 | F41 | K31 | succeeded |
| cg169-tr2048-16-x4-to2048-gb-a | train8 | R23 | 16×4 GB200, CP1 | d2048 | F42 | K33 | succeeded |
| cg169-tr2048-65-x16-grow-to2048-gb-a | train10 | R22 | 16×4 GB200, CP1 | d2048 | F104 | – | running |
| cg169-tr2048-65-x16-grow-to512-gb-a | train10 | R22 | 16×4 GB200, CP1 | d2048 | F113 | K35 | succeeded |
| cg169-tr2048-65-x16-to512-gb-a | train10 | R22 | 16×4 GB200, CP1 | d2048 | F112 | K34 | succeeded |
| cg169-tr2048-65-x4-grow-to512-gb-a | train10 | R22 | 16×4 GB200, CP1 | d2048 | F121 | K37 | succeeded |
| cg169-tr2048-65-x4-to512-gb-a | train10 | R22 | 16×4 GB200, CP1 | d2048 | F120 | K36 | succeeded |
| cg169-tr512-16-x1-a | train2 | R03 | 1×8 H100, CP1 | d512 | F45 | K38 | succeeded |
| cg169-tr512-16-x16-a | train2 | R03 | 1×8 H100, CP1 | d512 | F50 | K41 | succeeded |
| cg169-tr512-16-x16-agent-a | train7 | R03 | 1×8 H100, CP1 | d512 | F54 | K43 | succeeded |
| cg169-tr512-16-x16-dist16-a | train5 | R03 | 1×8 H100, CP1 | d512 | F55 | K39 | succeeded |
| cg169-tr512-16-x16-dist4-a | train5 | R03 | 1×8 H100, CP1 | d512 | F56 | K40 | succeeded |
| cg169-tr512-16-x16-grow-a | train4 | R03 | 1×8 H100, CP1 | d512 | F53 | K42 | succeeded |
| cg169-tr512-16-x16-lr2-a | train10 | R03 | 1×8 H100, CP1 | d512 | F57 | K44 | succeeded |
| cg169-tr512-16-x16-replay-a | train11 | R03 | 1×8 H100, CP1 | d512 | F58 | K45 | succeeded |
| cg169-tr512-16-x4-a | train4 | R03 | 1×8 H100, CP1 | d512 | F59 | K48 | succeeded |
| cg169-tr512-16-x4-grow-a | train17 | R03 | 1×8 H100, CP1 | d512 | F60 | K50 | succeeded |
| cg169-tr512-16-x4-grow-lr75-s169-a | train17 | R03 | 1×8 H100, CP1 | d512 | F61 | – | failed |
| cg169-tr512-16-x4-grow-s169-a | train17 | R03 | 1×8 H100, CP1 | d512 | F63 | K49 | succeeded |
| cg169-tr512-16-x4-std-s169-a | train17 | R03 | 1×8 H100, CP1 | d512 | F62 | K47 | succeeded |
| cg169-tr512-16-x4-to1153-a | train13 | R03 | 1×8 H100, CP1 | d512 | F40 | K46 | succeeded |
| cg169-tr512-16-x64-a | train4 | R03 | 1×8 H100, CP1 | d512 | F64 | K52 | succeeded |
| cg169-tr512-65-x1-a | train2 | R03 | 1×8 H100, CP1 | d512 | F80 | K53 | succeeded |
| cg169-tr512-65-x16-a | train2 | R03 | 1×8 H100, CP1 | d512 | F81 | K54 | succeeded |
| cg169-tr512-65-x16-grow-a | train4 | R03 | 1×8 H100, CP1 | d512 | F82 | K55 | succeeded |
| cg169-tr512-65-x4-a | train4 | R03 | 1×8 H100, CP1 | d512 | F87 | K56 | succeeded |
| cg169-tr512-65-x4-full-a | train14 | R03 | 1×8 H100, CP1 | d512 | F102 | K57 | succeeded |
| cg169-tr512-65-x4-grow-full-a | train14 | R03 | 1×8 H100, CP1 | d512 | F103 | K58 | succeeded |
| cg169-tr512-65-x64-a | train4 | R03 | 1×8 H100, CP1 | d512 | F95 | K59 | succeeded |
| cg169-tr512-base-a | train1 | R02 | 1×8 H100, CP1 | d512 | F196 | – | failed |
| cg169-tr768-16-x1-a | train2 | R03 | 2×8 H100, CP1 | d768 | F45 | K60 | succeeded |
| cg169-tr768-16-x16-a | train2 | R03 | 2×8 H100, CP1 | d768 | F50 | K61 | succeeded |
| cg169-tr768-16-x16-grow-a | train7 | R03 | 2×8 H100, CP1 | d768 | F53 | K62 | succeeded |
| cg169-tr768-16-x4-a | train7 | R03 | 2×8 H100, CP1 | d768 | F59 | K63 | succeeded |
| cg169-tr768-16-x4-grow-a | train17 | R03 | 2×8 H100, CP1 | d768 | F60 | K64 | succeeded |
| cg169-tr768-65-x1-a | train4 | R03 | 1×8 H100, CP1 | d768 | F80 | K65 | succeeded |
| cg169-tr768-65-x1-to384-a | train8 | R03 | 1×8 H100, CP1 | d768 | F108 | K66 | succeeded |
| cg169-tr768-65-x16-grow-a | train4 | R03 | 1×8 H100, CP1 | d768 | F82 | K67 | succeeded |
| cg169-tr768-65-x16-grow-direct-to768-a | train23 | R03 | 1×8 H100, CP1 | d768 | F127 | – | running |
| cg169-tr768-65-x16-grow-intact-u128-a | intact4 | R03 | 1×8 H100, CP1 | d768 | F84 | K68 | succeeded |
| cg169-tr768-65-x16-grow-natural-u128-a | intact4 | R03 | 1×8 H100, CP1 | d768 | F85 | K69 | succeeded |
| cg169-tr768-65-x16-grow-p256-to512-a | train22 | R03 | 1×8 H100, CP1 | d768 | F118 | K73 | succeeded |
| cg169-tr768-65-x16-grow-row-a | train21 | R03 | 1×8 H100, CP1 | d768 | F83 | K70 | succeeded |
| cg169-tr768-65-x16-grow-to384-a | train8 | R03 | 1×8 H100, CP1 | d768 | F109 | K72 | succeeded |
| cg169-tr768-65-x16-grow-to534-a | train22 | R03 | 1×8 H100, CP1 | d768 | F124 | K75 | succeeded |
| cg169-tr768-65-x16-to384-a | train10 | R03 | 1×8 H100, CP1 | d768 | F105 | K71 | succeeded |
| cg169-tr768-65-x16-to534-a | train22 | R03 | 1×8 H100, CP1 | d768 | F123 | K74 | succeeded |
| cg169-tr768-65-x4-a | train7 | R03 | 1×8 H100, CP1 | d768 | F87 | K77 | succeeded |
| cg169-tr768-65-x4-direct-to768-a | train23 | R03 | 1×8 H100, CP1 | d768 | F128 | – | running |
| cg169-tr768-65-x4-early-a | train13 | R03 | 1×8 H100, CP1 | d768 | F88 | K78 | succeeded |
| cg169-tr768-65-x4-grow-a | train7 | R03 | 1×8 H100, CP1 | d768 | F89 | K79 | succeeded |
| cg169-tr768-65-x4-grow-pool262144-a | train16 | R03 | 1×8 H100, CP1 | d768 | F91 | K80 | succeeded |
| cg169-tr768-65-x4-grow-row-a | train21 | R03 | 1×8 H100, CP1 | d768 | F90 | K81 | succeeded |
| cg169-tr768-65-x4-grow-seed169-a | train12 | R03 | 1×8 H100, CP1 | d768 | F107 | K85 | succeeded |
| cg169-tr768-65-x4-grow-tail3-a | train12 | R03 | 1×8 H100, CP1 | d768 | F92 | K82 | succeeded |
| cg169-tr768-65-x4-grow-to384-a | train10 | R03 | 1×8 H100, CP1 | d768 | F111 | K86 | succeeded |
| cg169-tr768-65-x4-grow-to534-a | train22 | R03 | 1×8 H100, CP1 | d768 | F125 | K89 | succeeded |
| cg169-tr768-65-x4-p256-to512-a | train22 | R03 | 1×8 H100, CP1 | d768 | F122 | K87 | succeeded |
| cg169-tr768-65-x4-seed169-a | train12 | R03 | 1×8 H100, CP1 | d768 | F106 | K83 | succeeded |
| cg169-tr768-65-x4-to384-a | train8 | R03 | 1×8 H100, CP1 | d768 | F110 | K84 | succeeded |
| cg169-tr768-65-x4-to534-a | train22 | R03 | 1×8 H100, CP1 | d768 | F126 | K88 | succeeded |

## Query fits

| Job | Snapshot | Profile | Size | Flags | K/STEP | State |
| --- | --- | --- | --- | --- | --- | --- |
| cg169-qa-fit-d768-h-a | adapter2 | R18 | d768 | F18 | K79/14897 | succeeded |
| cg169-qa-fit-d768-l-a | adapter2 | R18 | d768 | F17 | K79/14897 | succeeded |
| cg169-qa-fit-d768-s-a | adapter2 | R18 | d768 | F19 | K79/14897 | succeeded |

## CPU checks

| Job | Snapshot | Profile | Cmd | Size | Flags | State |
| --- | --- | --- | --- | --- | --- | --- |
| cg169-audit-pool-d768-a | train17 | R01 | P | d768 | F194 | succeeded |
| cg169-audit-tail-d768-a | train12 | R10 | A | d768 | F93 | succeeded |
| cg169-icheck-d768-u128-a | intact4 | R01 | I | d768 | F193 | succeeded |
| cg169-natural-s171-2048-a | intact1 | R01 | N | - | F175 | failed |
| cg169-natural-s171-2048-b | intact2 | R01 | N | - | F175 | succeeded |
| cg169-qa-rows-s170-a | adapter1 | R01 | R | d768 | F174 | succeeded |
| cg169-slots-d768-u128-a | intact3 | R01 | H | d768 | F195 | succeeded |

## Evaluation attempts

| Job | Snapshot | Profile | Cmd | Panel | Size | Stage | Flags | K/STEP | State |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cg169-agdev-d1024-65x16gr-u1024-a | eval12 | R15 | G | D04 | d1024 | ctx65k | F142 | K09/40536 | succeeded |
| cg169-agdev-d1024-65x16gsr-u1024-a | eval12 | R15 | G | D04 | d1024 | ctx65k | F142 | K08/40536 | succeeded |
| cg169-agdev-d1024-65x16gsr-u1429-a | eval12 | R15 | G | D04 | d1024 | ctx65k | F142 | K13/40941 | succeeded |
| cg169-agdev-d1024-65x4-u1024-a | eval12 | R15 | G | D04 | d1024 | ctx65k | F08 | K17/40536 | succeeded |
| cg169-agdev-d1024-65x4s-u1024-a | eval12 | R15 | G | D04 | d1024 | ctx65k | F08 | K15/40536 | succeeded |
| cg169-agdev-d1024-65x4s-u1429-a | eval12 | R15 | G | D04 | d1024 | ctx65k | F08 | K22/40941 | succeeded |
| cg169-agdev-d2048-16x16g-u2048-a | eval12 | R12 | G | D04 | d2048 | ctx16k | F131 | K31/222836 | succeeded |
| cg169-agdev-d2048-16x4-u2048-a | eval12 | R12 | G | D04 | d2048 | ctx16k | F07 | K33/222836 | succeeded |
| cg169-agdev-d2048-65x16gr-u512-a | eval12 | R12 | G | D04 | d2048 | ctx65k | F142 | K35/223348 | succeeded |
| cg169-agdev-d2048-65x4-u128-a | eval12 | R12 | G | D04 | d2048 | ctx65k | F08 | K36/222964 | succeeded |
| cg169-agdev-d2048-65x4-u512-a | eval12 | R12 | G | D04 | d2048 | ctx65k | F08 | K36/223348 | succeeded |
| cg169-agdev-q2b-a | eval12 | R17 | G | D04 | 2B | qwen | F08 | – | succeeded |
| cg169-agdev-q35-a | eval12 | R11 | G | D04 | 35B-A3B | qwen | F08 | – | succeeded |
| cg169-b262-d1536-262-a | eval8 | R16 | M | D09 | d1536 | ctx262k | – | – | succeeded |
| cg169-b262-d1536-65-a | eval8 | R16 | M | D09 | d1536 | ctx65k | – | – | succeeded |
| cg169-b262-d1536-65l200-a | eval8 | R16 | M | D09 | d1536 | ctx65k | F37 | – | succeeded |
| cg169-bias65-d1024-65x16gr-u1024-a | bias1 | R18 | B | D02 | d1024 | ctx65k | F149 | K09/40536 | succeeded |
| cg169-bias65-d2048-65x16gr-u512-a | bias1 | R13 | B | D02 | d2048 | ctx65k | F149 | K35/223348 | succeeded |
| cg169-bias65-d2048-65x4-u512-a | bias1 | R13 | B | D02 | d2048 | ctx65k | F179 | K36/223348 | succeeded |
| cg169-bias65-d768-65x4gr-u128-a | bias1 | R18 | B | D02 | d768 | ctx65k | F149 | K79/14897 | succeeded |
| cg169-biasa65-d2048-65x16gr-u512-a | bias1 | R13 | B | D03 | d2048 | ctx65k | F146 | K35/223348 | succeeded |
| cg169-biasa65-d2048-65x4-u512-a | bias1 | R13 | B | D03 | d2048 | ctx65k | F177 | K36/223348 | succeeded |
| cg169-c16-d1536-16-a | eval8 | R16 | C | D05 | d1536 | ctx16k | – | – | succeeded |
| cg169-c16-d1536-262-a | eval8 | R16 | C | D05 | d1536 | ctx262k | – | – | succeeded |
| cg169-c16-d1536-4-a | eval8 | R16 | C | D05 | d1536 | ctx4k | – | – | succeeded |
| cg169-c16-d1536-65-a | eval8 | R16 | C | D05 | d1536 | ctx65k | – | – | succeeded |
| cg169-c16-q08-a | eval8 | R19 | C | D05 | 0.8B | qwen | – | – | succeeded |
| cg169-c16-q2b-a | eval8 | R19 | C | D05 | 2B | qwen | – | – | succeeded |
| cg169-c65-d1536-16-a | eval8 | R16 | C | D06 | d1536 | ctx16k | – | – | succeeded |
| cg169-c65-d1536-16l200-a | eval8 | R16 | C | D06 | d1536 | ctx16k | F28 | – | succeeded |
| cg169-c65-d1536-262-a | eval8 | R16 | C | D06 | d1536 | ctx262k | – | – | succeeded |
| cg169-c65-d1536-65-a | eval8 | R16 | C | D06 | d1536 | ctx65k | – | – | succeeded |
| cg169-c65-q08-a | eval8 | R19 | C | D06 | 0.8B | qwen | – | – | succeeded |
| cg169-c65-q2b-a | eval8 | R19 | C | D06 | 2B | qwen | – | – | succeeded |
| cg169-cache65-d1024-65x16gr-u1024-a | cache3 | R18 | M | D02 | d1024 | ctx65k | F144 | K09/40536 | succeeded |
| cg169-cache65-d1024-65x4-u1024-a | cache3 | R18 | M | D02 | d1024 | ctx65k | F16 | K17/40536 | succeeded |
| cg169-cache65-d2048-65x16gr-u512-a | cache3 | R13 | M | D02 | d2048 | ctx65k | F144 | K35/223348 | succeeded |
| cg169-cache65-d2048-65x4-u512-a | cache3 | R13 | M | D02 | d2048 | ctx65k | F16 | K36/223348 | succeeded |
| cg169-cache65-d768-65x4gr-u128-a | cache1 | R18 | M | D02 | d768 | ctx65k | F144 | K79/14897 | failed |
| cg169-cache65-d768-65x4gr-u128-b | cache2 | R18 | M | D02 | d768 | ctx65k | F144 | K79/14897 | failed |
| cg169-cache65-d768-65x4gr-u128-c | cache3 | R18 | M | D02 | d768 | ctx65k | F144 | K79/14897 | succeeded |
| cg169-checkbias65-d1024-65x16gr-u1024-a | bias2 | R18 | V | D02 | d1024 | ctx65k | F148 | K09/40536 | succeeded |
| cg169-checkbias65-d2048-65x16gr-u512-a | bias2 | R13 | V | D02 | d2048 | ctx65k | F148 | K35/223348 | succeeded |
| cg169-checkbias65-d768-65x4gr-u128-a | bias2 | R18 | V | D02 | d768 | ctx65k | F148 | K79/14897 | succeeded |
| cg169-checkbiasc65-d1024-65x16gr-u1024-fg0 | bias6 | R18 | Y | D02 | d1024 | ctx65k | F155 | K09/40536 | succeeded |
| cg169-checkbiasc65-d2048-65x16gr-u512-fg0 | bias6 | R13 | Y | D02 | d2048 | ctx65k | F155 | K35/223348 | succeeded |
| cg169-checkbiasc65-d2048-65x16gr-u512-g0 | bias5 | R13 | Y | D02 | d2048 | ctx65k | F155 | K35/223348 | succeeded |
| cg169-checkbiasc65-d768-65x4gr-u128-fg0 | bias6 | R18 | Y | D02 | d768 | ctx65k | F155 | K79/14897 | succeeded |
| cg169-checkbiasc65-d768-65x4gr-u128-g0 | bias5 | R18 | Y | D02 | d768 | ctx65k | F155 | K79/14897 | failed |
| cg169-checkcache-d2048-16gr-u512-a | cache4 | R13 | K | D02 | d2048 | ctx65k | F148 | K35/223348 | succeeded |
| cg169-checkcache-d768-4gr-u128-a | cache4 | R18 | K | D02 | d768 | ctx65k | F148 | K79/14897 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-a | bias3 | R18 | D | D02 | d1024 | ctx65k | F149 | K09/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-fg0 | bias6 | R18 | D | D02 | d1024 | ctx65k | F150 | K09/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-g0 | bias4 | R18 | D | D02 | d1024 | ctx65k | F150 | K09/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-g4 | bias4 | R18 | D | D02 | d1024 | ctx65k | F152 | K09/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-t32 | bias4 | R18 | D | D02 | d1024 | ctx65k | F153 | K09/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-t8 | bias4 | R18 | D | D02 | d1024 | ctx65k | F154 | K09/40536 | succeeded |
| cg169-cond65-d2048-65x16gr-u512-a | bias4 | R13 | D | D02 | d2048 | ctx65k | F149 | K35/223348 | succeeded |
| cg169-cond65-d2048-65x16gr-u512-fg0 | bias6 | R13 | D | D02 | d2048 | ctx65k | F150 | K35/223348 | succeeded |
| cg169-cond65-d2048-65x16gr-u512-g0 | bias4 | R13 | D | D02 | d2048 | ctx65k | F150 | K35/223348 | succeeded |
| cg169-cond65-d2048-65x4-u512-a | bias4 | R13 | D | D02 | d2048 | ctx65k | F179 | K36/223348 | succeeded |
| cg169-cond65-d2048-65x4-u512-fg0 | bias6 | R13 | D | D02 | d2048 | ctx65k | F180 | K36/223348 | succeeded |
| cg169-cond65-d2048-65x4-u512-g0 | bias4 | R13 | D | D02 | d2048 | ctx65k | F180 | K36/223348 | succeeded |
| cg169-cond65-d768-65x4gr-u128-a | bias3 | R18 | D | D02 | d768 | ctx65k | F149 | K79/14897 | succeeded |
| cg169-cond65-d768-65x4gr-u128-fg0 | bias6 | R18 | D | D02 | d768 | ctx65k | F150 | K79/14897 | succeeded |
| cg169-cond65-d768-65x4gr-u128-g0 | bias4 | R18 | D | D02 | d768 | ctx65k | F150 | K79/14897 | succeeded |
| cg169-cond65-d768-65x4gr-u128-g4 | bias4 | R18 | D | D02 | d768 | ctx65k | F152 | K79/14897 | succeeded |
| cg169-cond65-d768-65x4gr-u128-t32 | bias4 | R18 | D | D02 | d768 | ctx65k | F153 | K79/14897 | succeeded |
| cg169-cond65-d768-65x4gr-u128-t8 | bias4 | R18 | D | D02 | d768 | ctx65k | F154 | K79/14897 | succeeded |
| cg169-e16-d1024-16-a | eval1 | R18 | M | D01 | d1024 | ctx16k | – | – | failed |
| cg169-e16-d1024-16-b | eval2 | R18 | M | D01 | d1024 | ctx16k | F04 | – | succeeded |
| cg169-e16-d1024-262-a | eval1 | R18 | M | D01 | d1024 | ctx262k | – | – | failed |
| cg169-e16-d1024-262-b | eval2 | R18 | M | D01 | d1024 | ctx262k | F04 | – | succeeded |
| cg169-e16-d1024-4-a | eval1 | R18 | M | D01 | d1024 | ctx4k | – | – | failed |
| cg169-e16-d1024-4-b | eval2 | R18 | M | D01 | d1024 | ctx4k | F04 | – | succeeded |
| cg169-e16-d1024-4q148-a | eval1 | R18 | M | D01 | d1024 | ctx4k | F137 | – | failed |
| cg169-e16-d1024-4q148-b | eval2 | R18 | M | D01 | d1024 | ctx4k | F138 | – | succeeded |
| cg169-e16-d1024-65-a | eval1 | R18 | M | D01 | d1024 | ctx65k | – | – | failed |
| cg169-e16-d1024-65-b | eval2 | R18 | M | D01 | d1024 | ctx65k | F04 | – | succeeded |
| cg169-e16-d1536-16-a | eval5 | R16 | M | D01 | d1536 | ctx16k | F04 | – | succeeded |
| cg169-e16-d1536-262-a | eval5 | R16 | M | D01 | d1536 | ctx262k | F04 | – | succeeded |
| cg169-e16-d1536-4-a | eval3 | R16 | M | D01 | d1536 | ctx4k | F04 | – | succeeded |
| cg169-e16-d1536-4q148-a | eval3 | R16 | M | D01 | d1536 | ctx4k | F138 | – | succeeded |
| cg169-e16-d1536-65-a | eval5 | R16 | M | D01 | d1536 | ctx65k | F04 | – | succeeded |
| cg169-e16-d2048-4-a | eval3 | R13 | M | D01 | d2048 | ctx4k | – | – | succeeded |
| cg169-e16-d2048-4q148-a | eval6 | R13 | M | D01 | d2048 | ctx4k | F137 | – | succeeded |
| cg169-e16-d512-16-a | eval1 | R18 | M | D01 | d512 | ctx16k | – | – | succeeded |
| cg169-e16-d512-262-a | eval1 | R18 | M | D01 | d512 | ctx262k | – | – | succeeded |
| cg169-e16-d512-4-a | eval1 | R18 | M | D01 | d512 | ctx4k | – | – | succeeded |
| cg169-e16-d512-4q148-a | eval1 | R18 | M | D01 | d512 | ctx4k | F137 | – | succeeded |
| cg169-e16-d512-65-a | eval1 | R18 | M | D01 | d512 | ctx65k | – | – | succeeded |
| cg169-e16-d768-16-a | eval1 | R18 | M | D01 | d768 | ctx16k | – | – | succeeded |
| cg169-e16-d768-262-a | eval1 | R18 | M | D01 | d768 | ctx262k | – | – | succeeded |
| cg169-e16-d768-4-a | eval1 | R18 | M | D01 | d768 | ctx4k | – | – | succeeded |
| cg169-e16-d768-4q148-a | eval1 | R18 | M | D01 | d768 | ctx4k | F137 | – | succeeded |
| cg169-e16-d768-65-a | eval1 | R18 | M | D01 | d768 | ctx65k | – | – | succeeded |
| cg169-e16-q08-a | eval1 | R20 | M | D01 | 0.8B | qwen | – | – | failed |
| cg169-e16-q08-b | eval1 | R19 | M | D01 | 0.8B | qwen | – | – | failed |
| cg169-e16-q08-c | eval2 | R19 | M | D01 | 0.8B | qwen | – | – | succeeded |
| cg169-e16-q2b-a | eval2 | R14 | M | D01 | 2B | qwen | – | – | succeeded |
| cg169-e16-q35-a | eval7 | R11 | M | D01 | 35B-A3B | qwen | F01 | – | succeeded |
| cg169-e16-q9b-a | eval2 | R14 | M | D01 | 9B | qwen | – | – | succeeded |
| cg169-e65-d1024-16-a | eval4 | R18 | M | D02 | d1024 | ctx16k | F182 | – | succeeded |
| cg169-e65-d1024-262-a | eval4 | R18 | M | D02 | d1024 | ctx262k | F182 | – | succeeded |
| cg169-e65-d1024-4-a | eval4 | R18 | M | D02 | d1024 | ctx4k | F182 | – | succeeded |
| cg169-e65-d1024-65-a | eval4 | R18 | M | D02 | d1024 | ctx65k | F182 | – | succeeded |
| cg169-e65-d1536-16-a | eval5 | R16 | M | D02 | d1536 | ctx16k | F182 | – | succeeded |
| cg169-e65-d1536-262-a | eval5 | R16 | M | D02 | d1536 | ctx262k | F182 | – | succeeded |
| cg169-e65-d1536-4-a | eval4 | R16 | M | D02 | d1536 | ctx4k | F182 | – | succeeded |
| cg169-e65-d1536-65-a | eval5 | R16 | M | D02 | d1536 | ctx65k | F182 | – | succeeded |
| cg169-e65-d2048-4-a | eval4 | R13 | M | D02 | d2048 | ctx4k | F182 | – | succeeded |
| cg169-e65-d512-16-a | eval2 | R18 | M | D02 | d512 | ctx16k | F182 | – | succeeded |
| cg169-e65-d512-262-a | eval2 | R18 | M | D02 | d512 | ctx262k | F182 | – | succeeded |
| cg169-e65-d512-4-a | eval2 | R18 | M | D02 | d512 | ctx4k | F182 | – | succeeded |
| cg169-e65-d512-65-a | eval2 | R18 | M | D02 | d512 | ctx65k | F182 | – | succeeded |
| cg169-e65-d768-16-a | eval2 | R18 | M | D02 | d768 | ctx16k | F182 | – | succeeded |
| cg169-e65-d768-262-a | eval2 | R18 | M | D02 | d768 | ctx262k | F182 | – | succeeded |
| cg169-e65-d768-4-a | eval2 | R18 | M | D02 | d768 | ctx4k | F182 | – | succeeded |
| cg169-e65-d768-65-a | eval2 | R18 | M | D02 | d768 | ctx65k | F182 | – | succeeded |
| cg169-e65-q08-a | eval2 | R19 | M | D02 | 0.8B | qwen | F182 | – | failed |
| cg169-e65-q08-b | eval5 | R19 | M | D02 | 0.8B | qwen | F182 | – | succeeded |
| cg169-e65-q2b-a | eval2 | R19 | M | D02 | 2B | qwen | F182 | – | failed |
| cg169-e65-q2b-b | eval5 | R19 | M | D02 | 2B | qwen | F182 | – | succeeded |
| cg169-e65-q35-a | eval11 | R11 | M | D02 | 35B-A3B | qwen | F02 | – | succeeded |
| cg169-eB262-q2b-a | eval8 | R19 | M | D09 | 2B | qwen | – | – | succeeded |
| cg169-eH16-d2048-16x16g-u2048-a | eval11 | R13 | M | D07 | d2048 | ctx16k | F132 | K31/222836 | succeeded |
| cg169-eH16-d2048-16x16g-u256-a | eval11 | R13 | M | D07 | d2048 | ctx16k | F132 | K31/221044 | succeeded |
| cg169-eH16-d2048-16x4-u2048-a | eval11 | R13 | M | D07 | d2048 | ctx16k | F181 | K33/222836 | succeeded |
| cg169-eH16-d2048-16x4-u256-a | eval11 | R13 | M | D07 | d2048 | ctx16k | F181 | K33/221044 | succeeded |
| cg169-eH16-q2b-a | eval11 | R19 | M | D07 | 2B | qwen | F181 | – | succeeded |
| cg169-eH16-q35-a | eval11 | R11 | M | D07 | 35B-A3B | qwen | F181 | – | succeeded |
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
| cg169-h65-d1536-16l200-a | eval6 | R16 | M | D08 | d1536 | ctx16k | F24 | – | succeeded |
| cg169-h65-d1536-65-a | eval6 | R16 | M | D08 | d1536 | ctx65k | – | – | succeeded |
| cg169-head65-d1024-65x16gr-u1024-a | head1 | R18 | J | D02 | d1024 | ctx65k | F151 | K09/40536 | succeeded |
| cg169-head65-d2048-65x16gr-u512-a | head1 | R13 | J | D02 | d2048 | ctx65k | F151 | K35/223348 | succeeded |
| cg169-head65-d768-65x4gr-u128-a | head1 | R18 | J | D02 | d768 | ctx65k | F151 | K79/14897 | succeeded |
| cg169-l16-d1024-16f4608a100-a | eval6 | R16 | M | D01 | d1024 | ctx16k | F31 | – | succeeded |
| cg169-l16-d1024-16x16-u256-a | eval11 | R18 | M | D01 | d1024 | ctx16k | F09 | K02/30808 | succeeded |
| cg169-l16-d1024-4f4608a200-a | eval6 | R18 | M | D01 | d1024 | ctx4k | F33 | – | succeeded |
| cg169-l16-d1024-4f4608a300-a | eval6 | R18 | M | D01 | d1024 | ctx4k | F35 | – | succeeded |
| cg169-l16-d1536-16f4608a100-a | eval6 | R16 | M | D01 | d1536 | ctx16k | F31 | – | succeeded |
| cg169-l16-d1536-16f8192a140-a | eval8 | R16 | M | D01 | d1536 | ctx16k | F05 | – | succeeded |
| cg169-l16-d1536-4f4608a200-a | eval6 | R16 | M | D01 | d1536 | ctx4k | F33 | – | succeeded |
| cg169-l16-d1536-4f4608a300-a | eval6 | R16 | M | D01 | d1536 | ctx4k | F35 | – | succeeded |
| cg169-l16-d2048-16x16-u256-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F10 | K32/221044 | succeeded |
| cg169-l16-d2048-4f4608a200-a | eval6 | R13 | M | D01 | d2048 | ctx4k | F32 | – | succeeded |
| cg169-l16-d2048-4f4608a300-a | eval6 | R13 | M | D01 | d2048 | ctx4k | F34 | – | succeeded |
| cg169-l16-d2048-4f4608a400-a | eval8 | R13 | M | D01 | d2048 | ctx4k | F36 | – | succeeded |
| cg169-l16-d512-16f4608a100-a | eval6 | R18 | M | D01 | d512 | ctx16k | F30 | – | succeeded |
| cg169-l16-d512-16f4608a200-a | eval6 | R18 | M | D01 | d512 | ctx16k | F32 | – | succeeded |
| cg169-l16-d512-16f4608a50-a | eval6 | R18 | M | D01 | d512 | ctx16k | F29 | – | succeeded |
| cg169-l16-d512-16x16-u256-a | eval11 | R18 | M | D01 | d512 | ctx16k | F09 | K41/4186 | succeeded |
| cg169-l16-d512-4f4608a100-a | eval6 | R18 | M | D01 | d512 | ctx4k | F30 | – | succeeded |
| cg169-l16-d512-4f4608a200-a | eval6 | R18 | M | D01 | d512 | ctx4k | F32 | – | succeeded |
| cg169-l16-d512-4f4608a50-a | eval6 | R18 | M | D01 | d512 | ctx4k | F29 | – | succeeded |
| cg169-l16-d768-16f4608a100-a | eval6 | R18 | M | D01 | d768 | ctx16k | F30 | – | succeeded |
| cg169-l16-d768-16f4608a200-a | eval6 | R18 | M | D01 | d768 | ctx16k | F32 | – | succeeded |
| cg169-l16-d768-4f4608a100-a | eval6 | R18 | M | D01 | d768 | ctx4k | F30 | – | succeeded |
| cg169-l16-d768-4f4608a200-a | eval6 | R18 | M | D01 | d768 | ctx4k | F32 | – | succeeded |
| cg169-l65-d1024-16f16384a200-a | eval6 | R18 | M | D02 | d1024 | ctx16k | F20 | – | succeeded |
| cg169-l65-d1536-16f16384a100-a | eval6 | R16 | M | D02 | d1536 | ctx16k | F22 | – | succeeded |
| cg169-l65-d1536-16f16384a150-a | eval6 | R16 | M | D02 | d1536 | ctx16k | F23 | – | succeeded |
| cg169-l65-d1536-16f16384a200-a | eval6 | R16 | M | D02 | d1536 | ctx16k | F27 | – | succeeded |
| cg169-l65-d1536-16f16384a50-a | eval6 | R16 | M | D02 | d1536 | ctx16k | F21 | – | succeeded |
| cg169-l65-d2048-16x4-u2048-a0-a | eval11 | R13 | M | D02 | d2048 | ctx16k | F182 | K33/222836 | succeeded |
| cg169-l65-d2048-16x4-u2048-a20-a | eval11 | R13 | M | D02 | d2048 | ctx16k | F183 | K33/222836 | succeeded |
| cg169-l65-d2048-16x4-u256-a0-a | eval11 | R13 | M | D02 | d2048 | ctx16k | F182 | K33/221044 | succeeded |
| cg169-l65-d2048-16x4-u256-a20-a | eval11 | R13 | M | D02 | d2048 | ctx16k | F183 | K33/221044 | succeeded |
| cg169-l65-d512-16f16384a200-a | eval6 | R18 | M | D02 | d512 | ctx16k | F20 | – | succeeded |
| cg169-l65-d768-16f16384a200-a | eval6 | R18 | M | D02 | d768 | ctx16k | F20 | – | succeeded |
| cg169-la65-d1536-16f16384a200-a | eval6 | R16 | M | D03 | d1536 | ctx16k | F28 | – | succeeded |
| cg169-o16-d1536-16-a | eval6 | R16 | M | D10 | d1536 | ctx16k | F04 | – | succeeded |
| cg169-o16-d1536-4-a | eval6 | R16 | M | D10 | d1536 | ctx4k | F04 | – | succeeded |
| cg169-o16-d2048-16x16g-u2048-a | eval11 | R13 | M | D10 | d2048 | ctx16k | F130 | K31/222836 | succeeded |
| cg169-o16-d2048-16x4-u2048-a | eval11 | R13 | M | D10 | d2048 | ctx16k | – | K33/222836 | succeeded |
| cg169-o16-q08-a | eval6 | R19 | M | D10 | 0.8B | qwen | – | – | succeeded |
| cg169-o16-q2b-a | eval6 | R19 | M | D10 | 2B | qwen | – | – | succeeded |
| cg169-o262-d1536-262-a | eval6 | R16 | M | D11 | d1536 | ctx262k | – | – | succeeded |
| cg169-o262-d1536-65-a | eval6 | R16 | M | D11 | d1536 | ctx65k | – | – | succeeded |
| cg169-o262-d1536-65l200-a | eval6 | R16 | M | D11 | d1536 | ctx65k | F37 | – | succeeded |
| cg169-o65-d1024-65x16gsr-u1024-a | eval11 | R18 | M | D12 | d1024 | ctx65k | F141 | K08/40536 | succeeded |
| cg169-o65-d1024-65x16gsr-u1429-a | eval11 | R18 | M | D12 | d1024 | ctx65k | F141 | K13/40941 | succeeded |
| cg169-o65-d1024-65x4s-u1024-a | eval11 | R18 | M | D12 | d1024 | ctx65k | – | K15/40536 | succeeded |
| cg169-o65-d1024-65x4s-u1429-a | eval11 | R18 | M | D12 | d1024 | ctx65k | – | K22/40941 | succeeded |
| cg169-o65-d1536-16-a | eval6 | R16 | M | D12 | d1536 | ctx16k | – | – | succeeded |
| cg169-o65-d1536-16l200-a | eval6 | R16 | M | D12 | d1536 | ctx16k | F24 | – | succeeded |
| cg169-o65-d1536-262-a | eval6 | R16 | M | D12 | d1536 | ctx262k | – | – | succeeded |
| cg169-o65-d1536-4-a | eval6 | R16 | M | D12 | d1536 | ctx4k | – | – | succeeded |
| cg169-o65-d1536-65-a | eval6 | R16 | M | D12 | d1536 | ctx65k | – | – | succeeded |
| cg169-o65-d2048-65x16gr-u512-a | eval11 | R13 | M | D12 | d2048 | ctx65k | F141 | K35/223348 | succeeded |
| cg169-o65-d2048-65x4-u512-a | eval11 | R13 | M | D12 | d2048 | ctx65k | – | K36/223348 | succeeded |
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
| cg169-p16-d1024-16x16ge-u256-a | eval11 | R18 | M | D01 | d1024 | ctx16k | F134 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16gf-u256-a | eval11 | R18 | M | D01 | d1024 | ctx16k | F172 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16gm-u256-a | eval11 | R18 | M | D01 | d1024 | ctx16k | F136 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16gx-u256-a | eval11 | R18 | M | D01 | d1024 | ctx16k | F138 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16tail-u256-a | eval8 | R18 | M | D01 | d1024 | ctx16k | F39 | K02/30808 | succeeded |
| cg169-p16-d1024-16x4-u128-a | eval8 | R18 | M | D01 | d1024 | ctx16k | F04 | K04/30680 | succeeded |
| cg169-p16-d1024-16x4-u256-a | eval8 | R18 | M | D01 | d1024 | ctx16k | F04 | K04/30808 | succeeded |
| cg169-p16-d1024-16x4-u32-a | eval8 | R18 | M | D01 | d1024 | ctx16k | F04 | K04/30584 | succeeded |
| cg169-p16-d1024-16x4-u8-a | eval8 | R18 | M | D01 | d1024 | ctx16k | F04 | K04/30560 | succeeded |
| cg169-p16-d1536-16x1-u128-a | eval8 | R16 | M | D01 | d1536 | ctx16k | F04 | K25/90895 | succeeded |
| cg169-p16-d1536-16x1-u256-a | eval8 | R16 | M | D01 | d1536 | ctx16k | F04 | K25/91023 | succeeded |
| cg169-p16-d1536-16x1-u32-a | eval8 | R16 | M | D01 | d1536 | ctx16k | F04 | K25/90799 | succeeded |
| cg169-p16-d1536-16x1-u8-a | eval8 | R16 | M | D01 | d1536 | ctx16k | F04 | K25/90775 | succeeded |
| cg169-p16-d1536-16x16-u128-a | eval8 | R16 | M | D01 | d1536 | ctx16k | F04 | K26/90895 | succeeded |
| cg169-p16-d1536-16x16-u256-a | eval8 | R16 | M | D01 | d1536 | ctx16k | F04 | K26/91023 | succeeded |
| cg169-p16-d1536-16x16-u32-a | eval8 | R16 | M | D01 | d1536 | ctx16k | F04 | K26/90799 | succeeded |
| cg169-p16-d1536-16x16-u8-a | eval8 | R16 | M | D01 | d1536 | ctx16k | F04 | K26/90775 | succeeded |
| cg169-p16-d2048-16x1-u128-a | eval8 | R13 | M | D01 | d2048 | ctx16k | – | K30/220916 | succeeded |
| cg169-p16-d2048-16x1-u256-a | eval8 | R13 | M | D01 | d2048 | ctx16k | – | K30/221044 | succeeded |
| cg169-p16-d2048-16x1-u32-a | eval8 | R13 | M | D01 | d2048 | ctx16k | – | K30/220820 | succeeded |
| cg169-p16-d2048-16x1-u8-a | eval8 | R13 | M | D01 | d2048 | ctx16k | – | K30/220796 | succeeded |
| cg169-p16-d2048-16x16-u128-a | eval8 | R13 | M | D01 | d2048 | ctx16k | – | K32/220916 | succeeded |
| cg169-p16-d2048-16x16-u256-a | eval8 | R13 | M | D01 | d2048 | ctx16k | – | K32/221044 | succeeded |
| cg169-p16-d2048-16x16-u32-a | eval8 | R13 | M | D01 | d2048 | ctx16k | – | K32/220820 | succeeded |
| cg169-p16-d2048-16x16-u8-a | eval8 | R13 | M | D01 | d2048 | ctx16k | – | K32/220796 | succeeded |
| cg169-p16-d2048-16x16g-u1024-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F133 | K31/221812 | succeeded |
| cg169-p16-d2048-16x16g-u128-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F133 | K31/220916 | succeeded |
| cg169-p16-d2048-16x16g-u2048-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F133 | K31/222836 | succeeded |
| cg169-p16-d2048-16x16g-u256-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F133 | K31/221044 | succeeded |
| cg169-p16-d2048-16x16g-u32-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F133 | K31/220820 | succeeded |
| cg169-p16-d2048-16x16g-u512-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F133 | K31/221300 | succeeded |
| cg169-p16-d2048-16x16g-u8-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F133 | K31/220796 | succeeded |
| cg169-p16-d2048-16x4-u1024-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F190 | K33/221812 | succeeded |
| cg169-p16-d2048-16x4-u128-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F190 | K33/220916 | succeeded |
| cg169-p16-d2048-16x4-u2048-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F190 | K33/222836 | succeeded |
| cg169-p16-d2048-16x4-u256-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F190 | K33/221044 | succeeded |
| cg169-p16-d2048-16x4-u32-a | eval8 | R13 | M | D01 | d2048 | ctx16k | – | K33/220820 | succeeded |
| cg169-p16-d2048-16x4-u512-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F190 | K33/221300 | succeeded |
| cg169-p16-d2048-16x4-u8-a | eval8 | R13 | M | D01 | d2048 | ctx16k | – | K33/220796 | succeeded |
| cg169-p16-d512-16x1-u128-a | eval4 | R18 | M | D01 | d512 | ctx16k | F01 | K38/4058 | succeeded |
| cg169-p16-d512-16x1-u256-a | eval4 | R18 | M | D01 | d512 | ctx16k | F01 | K38/4186 | succeeded |
| cg169-p16-d512-16x1-u32-a | eval4 | R18 | M | D01 | d512 | ctx16k | F01 | K38/3962 | succeeded |
| cg169-p16-d512-16x1-u8-a | eval4 | R18 | M | D01 | d512 | ctx16k | F01 | K38/3938 | succeeded |
| cg169-p16-d512-16x16-u128-a | eval4 | R18 | M | D01 | d512 | ctx16k | F01 | K41/4058 | succeeded |
| cg169-p16-d512-16x16-u256-a | eval4 | R18 | M | D01 | d512 | ctx16k | F01 | K41/4186 | succeeded |
| cg169-p16-d512-16x16-u32-a | eval4 | R18 | M | D01 | d512 | ctx16k | F01 | K41/3962 | succeeded |
| cg169-p16-d512-16x16-u8-a | eval4 | R18 | M | D01 | d512 | ctx16k | F01 | K41/3938 | succeeded |
| cg169-p16-d512-16x16d16-u128-a | eval8 | R18 | M | D01 | d512 | ctx16k | – | K39/4058 | succeeded |
| cg169-p16-d512-16x16d16-u256-a | eval8 | R18 | M | D01 | d512 | ctx16k | – | K39/4186 | succeeded |
| cg169-p16-d512-16x16d16-u32-a | eval8 | R18 | M | D01 | d512 | ctx16k | – | K39/3962 | succeeded |
| cg169-p16-d512-16x16d16-u8-a | eval8 | R18 | M | D01 | d512 | ctx16k | – | K39/3938 | succeeded |
| cg169-p16-d512-16x16d4-u128-a | eval8 | R18 | M | D01 | d512 | ctx16k | – | K40/4058 | succeeded |
| cg169-p16-d512-16x16d4-u256-a | eval8 | R18 | M | D01 | d512 | ctx16k | – | K40/4186 | succeeded |
| cg169-p16-d512-16x16d4-u32-a | eval8 | R18 | M | D01 | d512 | ctx16k | – | K40/3962 | succeeded |
| cg169-p16-d512-16x16d4-u8-a | eval8 | R18 | M | D01 | d512 | ctx16k | – | K40/3938 | succeeded |
| cg169-p16-d512-16x16g-u128-a | eval6 | R18 | M | D01 | d512 | ctx16k | F129 | K42/4058 | succeeded |
| cg169-p16-d512-16x16g-u256-a | eval6 | R18 | M | D01 | d512 | ctx16k | F129 | K42/4186 | succeeded |
| cg169-p16-d512-16x16g-u32-a | eval6 | R18 | M | D01 | d512 | ctx16k | F129 | K42/3962 | succeeded |
| cg169-p16-d512-16x16g-u8-a | eval6 | R18 | M | D01 | d512 | ctx16k | F129 | K42/3938 | succeeded |
| cg169-p16-d512-16x16ga-u128-a | eval8 | R18 | M | D01 | d512 | ctx16k | F135 | K43/4058 | succeeded |
| cg169-p16-d512-16x16ga-u256-a | eval8 | R18 | M | D01 | d512 | ctx16k | F135 | K43/4186 | succeeded |
| cg169-p16-d512-16x16ga-u32-a | eval8 | R18 | M | D01 | d512 | ctx16k | F135 | K43/3962 | succeeded |
| cg169-p16-d512-16x16ga-u8-a | eval8 | R18 | M | D01 | d512 | ctx16k | F135 | K43/3938 | succeeded |
| cg169-p16-d512-16x16gs-u256-a | eval6 | R18 | M | D01 | d512 | ctx16k | – | K42/4186 | succeeded |
| cg169-p16-d512-16x16lr-u128-a | eval11 | R18 | M | D01 | d512 | ctx16k | – | K44/4058 | succeeded |
| cg169-p16-d512-16x16lr-u256-a | eval11 | R18 | M | D01 | d512 | ctx16k | – | K44/4186 | succeeded |
| cg169-p16-d512-16x16lr-u32-a | eval11 | R18 | M | D01 | d512 | ctx16k | – | K44/3962 | succeeded |
| cg169-p16-d512-16x16lr-u8-a | eval11 | R18 | M | D01 | d512 | ctx16k | – | K44/3938 | succeeded |
| cg169-p16-d512-16x16replay-u128-a | eval11 | R18 | M | D01 | d512 | ctx16k | – | K45/4058 | succeeded |
| cg169-p16-d512-16x16replay-u256-a | eval11 | R18 | M | D01 | d512 | ctx16k | – | K45/4186 | succeeded |
| cg169-p16-d512-16x16replay-u32-a | eval11 | R18 | M | D01 | d512 | ctx16k | – | K45/3962 | succeeded |
| cg169-p16-d512-16x16replay-u8-a | eval11 | R18 | M | D01 | d512 | ctx16k | – | K45/3938 | succeeded |
| cg169-p16-d512-16x16sg-u256-a | eval6 | R18 | M | D01 | d512 | ctx16k | F129 | K41/4186 | succeeded |
| cg169-p16-d512-16x16tail-u256-a | eval8 | R18 | M | D01 | d512 | ctx16k | F38 | K41/4186 | succeeded |
| cg169-p16-d512-16x4-u1024-a | eval11 | R18 | M | D01 | d512 | ctx16k | – | K46/4954 | succeeded |
| cg169-p16-d512-16x4-u1153-a | eval11 | R18 | M | D01 | d512 | ctx16k | – | K46/5083 | succeeded |
| cg169-p16-d512-16x4-u128-a | eval11 | R18 | M | D01 | d512 | ctx16k | – | K48/4058 | succeeded |
| cg169-p16-d512-16x4-u256-a | eval8 | R18 | M | D01 | d512 | ctx16k | – | K48/4186 | succeeded |
| cg169-p16-d512-16x4-u32-a | eval11 | R18 | M | D01 | d512 | ctx16k | – | K48/3962 | succeeded |
| cg169-p16-d512-16x4-u512-a | eval11 | R18 | M | D01 | d512 | ctx16k | – | K46/4442 | succeeded |
| cg169-p16-d512-16x4-u8-a | eval11 | R18 | M | D01 | d512 | ctx16k | – | K48/3938 | succeeded |
| cg169-p16-d512-16x4g-u128-a | eval11 | R18 | M | D01 | d512 | ctx16k | F135 | K50/4058 | succeeded |
| cg169-p16-d512-16x4g-u256-a | eval11 | R18 | M | D01 | d512 | ctx16k | F135 | K50/4186 | succeeded |
| cg169-p16-d512-16x4g-u32-a | eval11 | R18 | M | D01 | d512 | ctx16k | F135 | K50/3962 | succeeded |
| cg169-p16-d512-16x4g-u8-a | eval11 | R18 | M | D01 | d512 | ctx16k | F135 | K50/3938 | succeeded |
| cg169-p16-d512-16x4gs-u128-a | eval11 | R18 | M | D01 | d512 | ctx16k | F135 | K49/4058 | succeeded |
| cg169-p16-d512-16x4gs-u256-a | eval11 | R18 | M | D01 | d512 | ctx16k | F135 | K49/4186 | succeeded |
| cg169-p16-d512-16x4gs-u32-a | eval11 | R18 | M | D01 | d512 | ctx16k | F135 | K49/3962 | succeeded |
| cg169-p16-d512-16x4gs-u8-a | eval11 | R18 | M | D01 | d512 | ctx16k | F135 | K49/3938 | succeeded |
| cg169-p16-d512-16x4gs75-u32-a | eval11 | R18 | M | D01 | d512 | ctx16k | F135 | K51/3962 | succeeded |
| cg169-p16-d512-16x4gs75-u8-a | eval11 | R18 | M | D01 | d512 | ctx16k | F135 | K51/3938 | succeeded |
| cg169-p16-d512-16x4s-u128-a | eval11 | R18 | M | D01 | d512 | ctx16k | – | K47/4058 | succeeded |
| cg169-p16-d512-16x4s-u256-a | eval11 | R18 | M | D01 | d512 | ctx16k | – | K47/4186 | succeeded |
| cg169-p16-d512-16x4s-u32-a | eval11 | R18 | M | D01 | d512 | ctx16k | – | K47/3962 | succeeded |
| cg169-p16-d512-16x4s-u8-a | eval11 | R18 | M | D01 | d512 | ctx16k | – | K47/3938 | succeeded |
| cg169-p16-d512-16x4tail-u256-a | eval8 | R18 | M | D01 | d512 | ctx16k | F38 | K48/4186 | succeeded |
| cg169-p16-d512-16x64-u256-a | eval8 | R18 | M | D01 | d512 | ctx16k | – | K52/4186 | succeeded |
| cg169-p16-d768-16x1-u128-a | eval4 | R18 | M | D01 | d768 | ctx16k | F01 | K60/11548 | succeeded |
| cg169-p16-d768-16x1-u256-a | eval4 | R18 | M | D01 | d768 | ctx16k | – | K60/11676 | succeeded |
| cg169-p16-d768-16x1-u32-a | eval4 | R18 | M | D01 | d768 | ctx16k | F01 | K60/11452 | succeeded |
| cg169-p16-d768-16x1-u8-a | eval4 | R18 | M | D01 | d768 | ctx16k | F01 | K60/11428 | succeeded |
| cg169-p16-d768-16x16-u128-a | eval4 | R18 | M | D01 | d768 | ctx16k | F01 | K61/11548 | succeeded |
| cg169-p16-d768-16x16-u256-a | eval4 | R18 | M | D01 | d768 | ctx16k | – | K61/11676 | succeeded |
| cg169-p16-d768-16x16-u32-a | eval4 | R18 | M | D01 | d768 | ctx16k | F01 | K61/11452 | succeeded |
| cg169-p16-d768-16x16-u8-a | eval4 | R18 | M | D01 | d768 | ctx16k | F01 | K61/11428 | succeeded |
| cg169-p16-d768-16x16g-u128-a | eval8 | R18 | M | D01 | d768 | ctx16k | F130 | K62/11548 | succeeded |
| cg169-p16-d768-16x16g-u256-a | eval8 | R18 | M | D01 | d768 | ctx16k | F130 | K62/11676 | succeeded |
| cg169-p16-d768-16x16g-u32-a | eval8 | R18 | M | D01 | d768 | ctx16k | F130 | K62/11452 | succeeded |
| cg169-p16-d768-16x16g-u8-a | eval8 | R18 | M | D01 | d768 | ctx16k | F130 | K62/11428 | succeeded |
| cg169-p16-d768-16x16tail-u256-a | eval8 | R18 | M | D01 | d768 | ctx16k | F38 | K61/11676 | succeeded |
| cg169-p16-d768-16x4-u128-a | eval8 | R18 | M | D01 | d768 | ctx16k | – | K63/11548 | succeeded |
| cg169-p16-d768-16x4-u256-a | eval8 | R18 | M | D01 | d768 | ctx16k | – | K63/11676 | succeeded |
| cg169-p16-d768-16x4-u32-a | eval8 | R18 | M | D01 | d768 | ctx16k | – | K63/11452 | succeeded |
| cg169-p16-d768-16x4-u8-a | eval8 | R18 | M | D01 | d768 | ctx16k | – | K63/11428 | succeeded |
| cg169-p16-d768-16x4g-u128-a | eval11 | R18 | M | D01 | d768 | ctx16k | F135 | K64/11548 | succeeded |
| cg169-p16-d768-16x4g-u256-a | eval11 | R18 | M | D01 | d768 | ctx16k | F135 | K64/11676 | succeeded |
| cg169-p16-d768-16x4g-u32-a | eval11 | R18 | M | D01 | d768 | ctx16k | F135 | K64/11452 | succeeded |
| cg169-p16-d768-16x4g-u8-a | eval11 | R18 | M | D01 | d768 | ctx16k | F135 | K64/11428 | succeeded |
| cg169-p65-d1024-65x1-u1024-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F182 | K05/40536 | succeeded |
| cg169-p65-d1024-65x1-u128-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F182 | K06/39640 | succeeded |
| cg169-p65-d1024-65x1-u256-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F182 | K05/39768 | succeeded |
| cg169-p65-d1024-65x1-u32-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F182 | K06/39544 | succeeded |
| cg169-p65-d1024-65x1-u512-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F182 | K05/40024 | succeeded |
| cg169-p65-d1024-65x1-u64-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F182 | K06/39576 | succeeded |
| cg169-p65-d1024-65x1-u8-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F182 | K06/39520 | succeeded |
| cg169-p65-d1024-65x16-u1024-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F182 | K07/40536 | succeeded |
| cg169-p65-d1024-65x16-u128-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F182 | K07/39640 | succeeded |
| cg169-p65-d1024-65x16-u1429-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F189 | K11/40941 | succeeded |
| cg169-p65-d1024-65x16-u256-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F182 | K07/39768 | succeeded |
| cg169-p65-d1024-65x16-u32-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F182 | K07/39544 | succeeded |
| cg169-p65-d1024-65x16-u512-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F182 | K07/40024 | succeeded |
| cg169-p65-d1024-65x16-u64-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F182 | K07/39576 | succeeded |
| cg169-p65-d1024-65x16-u8-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F182 | K07/39520 | succeeded |
| cg169-p65-d1024-65x16g-u1024-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F185 | K09/40536 | succeeded |
| cg169-p65-d1024-65x16g-u128-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F185 | K10/39640 | succeeded |
| cg169-p65-d1024-65x16g-u256-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F185 | K09/39768 | succeeded |
| cg169-p65-d1024-65x16g-u32-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F185 | K10/39544 | succeeded |
| cg169-p65-d1024-65x16g-u512-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F185 | K09/40024 | succeeded |
| cg169-p65-d1024-65x16g-u64-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F185 | K10/39576 | succeeded |
| cg169-p65-d1024-65x16g-u8-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F185 | K10/39520 | succeeded |
| cg169-p65-d1024-65x16gp256-u32-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F186 | K14/30840 | succeeded |
| cg169-p65-d1024-65x16gp256-u64-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F186 | K14/30872 | succeeded |
| cg169-p65-d1024-65x16gp256-u8-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F186 | K14/30816 | succeeded |
| cg169-p65-d1024-65x16gr-u1024-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F156 | K09/40536 | succeeded |
| cg169-p65-d1024-65x16gr-u256-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F156 | K09/39768 | succeeded |
| cg169-p65-d1024-65x16gr-u512-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F156 | K09/40024 | succeeded |
| cg169-p65-d1024-65x16grdm-u1024-a | eval13 | R18 | M | D02 | d1024 | ctx65k | F157 | K09/40536 | succeeded |
| cg169-p65-d1024-65x16grdp-u1024-a | eval13 | R18 | M | D02 | d1024 | ctx65k | F158 | K09/40536 | succeeded |
| cg169-p65-d1024-65x16grum-u1024-a | eval13 | R18 | M | D02 | d1024 | ctx65k | F170 | K09/40536 | succeeded |
| cg169-p65-d1024-65x16grup-u1024-a | eval13 | R18 | M | D02 | d1024 | ctx65k | F171 | K09/40536 | succeeded |
| cg169-p65-d1024-65x16gs-u1024-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F185 | K08/40536 | succeeded |
| cg169-p65-d1024-65x16gs-u128-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F185 | K08/39640 | succeeded |
| cg169-p65-d1024-65x16gs-u1429-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F186 | K13/40941 | succeeded |
| cg169-p65-d1024-65x16gs-u256-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F185 | K08/39768 | succeeded |
| cg169-p65-d1024-65x16gs-u32-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F185 | K08/39544 | succeeded |
| cg169-p65-d1024-65x16gs-u512-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F185 | K08/40024 | succeeded |
| cg169-p65-d1024-65x16gs-u64-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F185 | K08/39576 | succeeded |
| cg169-p65-d1024-65x16gs-u8-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F185 | K08/39520 | succeeded |
| cg169-p65-d1024-65x16gsr-u1024-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F156 | K08/40536 | succeeded |
| cg169-p65-d1024-65x16gsr-u1429-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F188 | K13/40941 | succeeded |
| cg169-p65-d1024-65x4-u1024-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F182 | K17/40536 | succeeded |
| cg169-p65-d1024-65x4-u128-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F182 | K19/39640 | succeeded |
| cg169-p65-d1024-65x4-u256-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F182 | K17/39768 | succeeded |
| cg169-p65-d1024-65x4-u32-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F182 | K19/39544 | succeeded |
| cg169-p65-d1024-65x4-u512-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F182 | K17/40024 | succeeded |
| cg169-p65-d1024-65x4-u64-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F182 | K19/39576 | succeeded |
| cg169-p65-d1024-65x4-u8-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F182 | K19/39520 | succeeded |
| cg169-p65-d1024-65x4a10-u128-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F22 | K19/39640 | succeeded |
| cg169-p65-d1024-65x4e-u1024-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F187 | K16/40536 | succeeded |
| cg169-p65-d1024-65x4e-u128-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F187 | K20/39640 | succeeded |
| cg169-p65-d1024-65x4e-u256-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F187 | K16/39768 | succeeded |
| cg169-p65-d1024-65x4e-u32-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F187 | K20/39544 | succeeded |
| cg169-p65-d1024-65x4e-u512-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F187 | K16/40024 | succeeded |
| cg169-p65-d1024-65x4e-u64-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F187 | K20/39576 | succeeded |
| cg169-p65-d1024-65x4e-u8-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F187 | K20/39520 | succeeded |
| cg169-p65-d1024-65x4g-u1024-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F185 | K18/40536 | succeeded |
| cg169-p65-d1024-65x4g-u128-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F185 | K18/39640 | succeeded |
| cg169-p65-d1024-65x4g-u256-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F185 | K18/39768 | succeeded |
| cg169-p65-d1024-65x4g-u32-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F185 | K18/39544 | succeeded |
| cg169-p65-d1024-65x4g-u512-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F185 | K18/40024 | succeeded |
| cg169-p65-d1024-65x4g-u64-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F185 | K18/39576 | succeeded |
| cg169-p65-d1024-65x4g-u8-a | eval8 | R18 | M | D02 | d1024 | ctx65k | F185 | K18/39520 | succeeded |
| cg169-p65-d1024-65x4gr-u1024-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F156 | K18/40536 | succeeded |
| cg169-p65-d1024-65x4gr-u128-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F156 | K18/39640 | succeeded |
| cg169-p65-d1024-65x4gr-u256-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F156 | K18/39768 | succeeded |
| cg169-p65-d1024-65x4h-u32-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F189 | K24/30840 | succeeded |
| cg169-p65-d1024-65x4h-u64-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F189 | K24/30872 | succeeded |
| cg169-p65-d1024-65x4h-u8-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F189 | K24/30816 | succeeded |
| cg169-p65-d1024-65x4l2025-u128-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F173 | K19/39640 | succeeded |
| cg169-p65-d1024-65x4s-u1024-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F182 | K15/40536 | succeeded |
| cg169-p65-d1024-65x4s-u128-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F182 | K15/39640 | succeeded |
| cg169-p65-d1024-65x4s-u1429-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F189 | K22/40941 | succeeded |
| cg169-p65-d1024-65x4s-u256-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F182 | K15/39768 | succeeded |
| cg169-p65-d1024-65x4s-u32-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F182 | K15/39544 | succeeded |
| cg169-p65-d1024-65x4s-u512-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F182 | K15/40024 | succeeded |
| cg169-p65-d1024-65x4s-u64-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F182 | K15/39576 | succeeded |
| cg169-p65-d1024-65x4s-u8-a | eval11 | R18 | M | D02 | d1024 | ctx65k | F182 | K15/39520 | succeeded |
| cg169-p65-d1536-65x16-u128-a | eval11 | R16 | M | D02 | d1536 | ctx65k | F182 | K27/117514 | succeeded |
| cg169-p65-d1536-65x16-u32-a | eval11 | R16 | M | D02 | d1536 | ctx65k | F182 | K27/117418 | succeeded |
| cg169-p65-d1536-65x16-u64-a | eval11 | R16 | M | D02 | d1536 | ctx65k | F182 | K27/117450 | succeeded |
| cg169-p65-d1536-65x16-u8-a | eval11 | R16 | M | D02 | d1536 | ctx65k | F182 | K27/117394 | succeeded |
| cg169-p65-d1536-65x4-u128-a | eval11 | R16 | M | D02 | d1536 | ctx65k | F182 | K29/117514 | succeeded |
| cg169-p65-d1536-65x4-u256-a | eval11 | R16 | M | D02 | d1536 | ctx65k | F189 | K28/117642 | succeeded |
| cg169-p65-d1536-65x4-u32-a | eval11 | R16 | M | D02 | d1536 | ctx65k | F182 | K29/117418 | succeeded |
| cg169-p65-d1536-65x4-u64-a | eval11 | R16 | M | D02 | d1536 | ctx65k | F182 | K29/117450 | succeeded |
| cg169-p65-d1536-65x4-u8-a | eval11 | R16 | M | D02 | d1536 | ctx65k | F182 | K29/117394 | succeeded |
| cg169-p65-d1536-65x4a10-u128-a | eval11 | R16 | M | D02 | d1536 | ctx65k | F22 | K29/117514 | succeeded |
| cg169-p65-d2048-65x16-u128-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F189 | K34/222964 | succeeded |
| cg169-p65-d2048-65x16-u256-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F189 | K34/223092 | succeeded |
| cg169-p65-d2048-65x16-u32-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F182 | K34/222868 | succeeded |
| cg169-p65-d2048-65x16-u512-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F189 | K34/223348 | succeeded |
| cg169-p65-d2048-65x16-u64-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F182 | K34/222900 | succeeded |
| cg169-p65-d2048-65x16-u8-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F182 | K34/222844 | succeeded |
| cg169-p65-d2048-65x16g-u128-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F186 | K35/222964 | succeeded |
| cg169-p65-d2048-65x16g-u256-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F186 | K35/223092 | succeeded |
| cg169-p65-d2048-65x16g-u32-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F186 | K35/222868 | succeeded |
| cg169-p65-d2048-65x16g-u512-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F186 | K35/223348 | succeeded |
| cg169-p65-d2048-65x16g-u64-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F186 | K35/222900 | succeeded |
| cg169-p65-d2048-65x16g-u8-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F186 | K35/222844 | succeeded |
| cg169-p65-d2048-65x16gr-u128-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F156 | K35/222964 | succeeded |
| cg169-p65-d2048-65x16gr-u256-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F156 | K35/223092 | succeeded |
| cg169-p65-d2048-65x16gr-u512-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F188 | K35/223348 | succeeded |
| cg169-p65-d2048-65x4-u128-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F189 | K36/222964 | succeeded |
| cg169-p65-d2048-65x4-u256-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F189 | K36/223092 | succeeded |
| cg169-p65-d2048-65x4-u32-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F189 | K36/222868 | succeeded |
| cg169-p65-d2048-65x4-u512-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F189 | K36/223348 | succeeded |
| cg169-p65-d2048-65x4-u64-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F189 | K36/222900 | succeeded |
| cg169-p65-d2048-65x4-u8-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F189 | K36/222844 | succeeded |
| cg169-p65-d2048-65x4a10-u512-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F22 | K36/223348 | succeeded |
| cg169-p65-d2048-65x4g-u128-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F186 | K37/222964 | succeeded |
| cg169-p65-d2048-65x4g-u256-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F186 | K37/223092 | succeeded |
| cg169-p65-d2048-65x4g-u32-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F185 | K37/222868 | succeeded |
| cg169-p65-d2048-65x4g-u512-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F186 | K37/223348 | succeeded |
| cg169-p65-d2048-65x4g-u64-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F185 | K37/222900 | succeeded |
| cg169-p65-d2048-65x4g-u8-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F185 | K37/222844 | succeeded |
| cg169-p65-d2048-65x4gr-u128-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F156 | K37/222964 | succeeded |
| cg169-p65-d2048-65x4gr-u256-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F156 | K37/223092 | succeeded |
| cg169-p65-d2048-65x4gr-u512-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F156 | K37/223348 | succeeded |
| cg169-p65-d512-65x1-u128-a | eval4 | R18 | M | D02 | d512 | ctx65k | F182 | K53/5211 | succeeded |
| cg169-p65-d512-65x1-u32-a | eval4 | R18 | M | D02 | d512 | ctx65k | F182 | K53/5115 | succeeded |
| cg169-p65-d512-65x1-u64-a | eval4 | R18 | M | D02 | d512 | ctx65k | F182 | K53/5147 | succeeded |
| cg169-p65-d512-65x1-u8-a | eval4 | R18 | M | D02 | d512 | ctx65k | F182 | K53/5091 | succeeded |
| cg169-p65-d512-65x16-u128-a | eval4 | R18 | M | D02 | d512 | ctx65k | F182 | K54/5211 | succeeded |
| cg169-p65-d512-65x16-u32-a | eval4 | R18 | M | D02 | d512 | ctx65k | F182 | K54/5115 | succeeded |
| cg169-p65-d512-65x16-u64-a | eval4 | R18 | M | D02 | d512 | ctx65k | F182 | K54/5147 | succeeded |
| cg169-p65-d512-65x16-u8-a | eval4 | R18 | M | D02 | d512 | ctx65k | F182 | K54/5091 | succeeded |
| cg169-p65-d512-65x16g-u128-a | eval6 | R18 | M | D02 | d512 | ctx65k | F139 | K55/5211 | succeeded |
| cg169-p65-d512-65x16g-u32-a | eval6 | R18 | M | D02 | d512 | ctx65k | F139 | K55/5115 | succeeded |
| cg169-p65-d512-65x16g-u64-a | eval6 | R18 | M | D02 | d512 | ctx65k | F139 | K55/5147 | succeeded |
| cg169-p65-d512-65x16g-u8-a | eval6 | R18 | M | D02 | d512 | ctx65k | F139 | K55/5091 | succeeded |
| cg169-p65-d512-65x16gs-u128-a | eval6 | R18 | M | D02 | d512 | ctx65k | F182 | K55/5211 | succeeded |
| cg169-p65-d512-65x16sg-u128-a | eval6 | R18 | M | D02 | d512 | ctx65k | F184 | K54/5211 | succeeded |
| cg169-p65-d512-65x4-u128-a | eval8 | R18 | M | D02 | d512 | ctx65k | F182 | K56/5211 | succeeded |
| cg169-p65-d512-65x4f-u128-a | eval11 | R18 | M | D02 | d512 | ctx65k | F182 | K57/5211 | succeeded |
| cg169-p65-d512-65x4f-u184-a | eval11 | R18 | M | D02 | d512 | ctx65k | F182 | K57/5267 | succeeded |
| cg169-p65-d512-65x4f-u32-a | eval11 | R18 | M | D02 | d512 | ctx65k | F182 | K57/5115 | succeeded |
| cg169-p65-d512-65x4f-u64-a | eval11 | R18 | M | D02 | d512 | ctx65k | F182 | K57/5147 | succeeded |
| cg169-p65-d512-65x4f-u8-a | eval11 | R18 | M | D02 | d512 | ctx65k | F182 | K57/5091 | succeeded |
| cg169-p65-d512-65x4fg-u128-a | eval11 | R18 | M | D02 | d512 | ctx65k | F185 | K58/5211 | succeeded |
| cg169-p65-d512-65x4fg-u184-a | eval11 | R18 | M | D02 | d512 | ctx65k | F185 | K58/5267 | succeeded |
| cg169-p65-d512-65x4fg-u32-a | eval11 | R18 | M | D02 | d512 | ctx65k | F185 | K58/5115 | succeeded |
| cg169-p65-d512-65x4fg-u64-a | eval11 | R18 | M | D02 | d512 | ctx65k | F185 | K58/5147 | succeeded |
| cg169-p65-d512-65x4fg-u8-a | eval11 | R18 | M | D02 | d512 | ctx65k | F185 | K58/5091 | succeeded |
| cg169-p65-d512-65x4fgr-u128-a | eval11 | R18 | M | D02 | d512 | ctx65k | F156 | K58/5211 | succeeded |
| cg169-p65-d512-65x4fgr-u184-a | eval11 | R18 | M | D02 | d512 | ctx65k | F156 | K58/5267 | succeeded |
| cg169-p65-d512-65x64-u128-a | eval8 | R18 | M | D02 | d512 | ctx65k | F182 | K59/5211 | succeeded |
| cg169-p65-d768-65x1-u128-a | eval8 | R18 | M | D02 | d768 | ctx65k | F182 | K65/14897 | succeeded |
| cg169-p65-d768-65x1-u256-a | eval8 | R18 | M | D02 | d768 | ctx65k | F182 | K66/15025 | succeeded |
| cg169-p65-d768-65x1-u32-a | eval8 | R18 | M | D02 | d768 | ctx65k | F182 | K65/14801 | succeeded |
| cg169-p65-d768-65x1-u384-a | eval8 | R18 | M | D02 | d768 | ctx65k | F182 | K66/15153 | succeeded |
| cg169-p65-d768-65x1-u64-a | eval8 | R18 | M | D02 | d768 | ctx65k | F182 | K65/14833 | succeeded |
| cg169-p65-d768-65x1-u8-a | eval8 | R18 | M | D02 | d768 | ctx65k | F182 | K65/14777 | succeeded |
| cg169-p65-d768-65x16-u128-a | eval8 | R18 | M | D02 | d768 | ctx65k | F182 | K71/14897 | succeeded |
| cg169-p65-d768-65x16-u256-a | eval8 | R18 | M | D02 | d768 | ctx65k | F182 | K71/15025 | succeeded |
| cg169-p65-d768-65x16-u32-a | eval8 | R18 | M | D02 | d768 | ctx65k | F182 | K71/14801 | succeeded |
| cg169-p65-d768-65x16-u384-a | eval8 | R18 | M | D02 | d768 | ctx65k | F182 | K71/15153 | succeeded |
| cg169-p65-d768-65x16-u512-a | eval11 | R18 | M | D02 | d768 | ctx65k | F189 | K74/15281 | succeeded |
| cg169-p65-d768-65x16-u534-a | eval11 | R18 | M | D02 | d768 | ctx65k | F189 | K74/15303 | succeeded |
| cg169-p65-d768-65x16-u64-a | eval8 | R18 | M | D02 | d768 | ctx65k | F182 | K71/14833 | succeeded |
| cg169-p65-d768-65x16-u8-a | eval8 | R18 | M | D02 | d768 | ctx65k | F182 | K71/14777 | succeeded |
| cg169-p65-d768-65x16g-u128-a | eval8 | R18 | M | D02 | d768 | ctx65k | F185 | K67/14897 | succeeded |
| cg169-p65-d768-65x16g-u256-a | eval8 | R18 | M | D02 | d768 | ctx65k | F185 | K72/15025 | succeeded |
| cg169-p65-d768-65x16g-u32-a | eval8 | R18 | M | D02 | d768 | ctx65k | F185 | K67/14801 | succeeded |
| cg169-p65-d768-65x16g-u384-a | eval8 | R18 | M | D02 | d768 | ctx65k | F185 | K72/15153 | succeeded |
| cg169-p65-d768-65x16g-u512-a | eval11 | R18 | M | D02 | d768 | ctx65k | F186 | K75/15281 | succeeded |
| cg169-p65-d768-65x16g-u534-a | eval11 | R18 | M | D02 | d768 | ctx65k | F186 | K75/15303 | succeeded |
| cg169-p65-d768-65x16g-u64-a | eval8 | R18 | M | D02 | d768 | ctx65k | F185 | K67/14833 | succeeded |
| cg169-p65-d768-65x16g-u8-a | eval8 | R18 | M | D02 | d768 | ctx65k | F185 | K67/14777 | succeeded |
| cg169-p65-d768-65x16gd4k-u32-a | eval11 | R18 | M | D02 | d768 | ctx65k | F186 | K76/11452 | running |
| cg169-p65-d768-65x16gd4k-u64-a | eval11 | R18 | M | D02 | d768 | ctx65k | F186 | K76/11484 | running |
| cg169-p65-d768-65x16gd4k-u8-a | eval11 | R18 | M | D02 | d768 | ctx65k | F186 | K76/11428 | succeeded |
| cg169-p65-d768-65x16gh-u128-a | eval11 | R18 | M | D02 | d768 | ctx65k | F185 | K68/14897 | succeeded |
| cg169-p65-d768-65x16gh-u32-a | eval11 | R18 | M | D02 | d768 | ctx65k | F185 | K68/14801 | succeeded |
| cg169-p65-d768-65x16gh-u64-a | eval11 | R18 | M | D02 | d768 | ctx65k | F185 | K68/14833 | succeeded |
| cg169-p65-d768-65x16gh-u8-a | eval11 | R18 | M | D02 | d768 | ctx65k | F185 | K68/14777 | succeeded |
| cg169-p65-d768-65x16ghr-u128-a | eval11 | R18 | M | D02 | d768 | ctx65k | F187 | K68/14897 | succeeded |
| cg169-p65-d768-65x16gn-u128-a | eval11 | R18 | M | D02 | d768 | ctx65k | F185 | K69/14897 | succeeded |
| cg169-p65-d768-65x16gn-u32-a | eval11 | R18 | M | D02 | d768 | ctx65k | F185 | K69/14801 | succeeded |
| cg169-p65-d768-65x16gn-u64-a | eval11 | R18 | M | D02 | d768 | ctx65k | F185 | K69/14833 | succeeded |
| cg169-p65-d768-65x16gn-u8-a | eval11 | R18 | M | D02 | d768 | ctx65k | F185 | K69/14777 | succeeded |
| cg169-p65-d768-65x16gnr-u128-a | eval11 | R18 | M | D02 | d768 | ctx65k | F187 | K69/14897 | succeeded |
| cg169-p65-d768-65x16gr-u128-a | eval11 | R18 | M | D02 | d768 | ctx65k | F156 | K67/14897 | succeeded |
| cg169-p65-d768-65x16gr-u534-a | eval11 | R18 | M | D02 | d768 | ctx65k | F188 | K75/15303 | succeeded |
| cg169-p65-d768-65x16gw-u128-a | eval11 | R18 | M | D02 | d768 | ctx65k | F185 | K70/14897 | succeeded |
| cg169-p65-d768-65x16gw-u32-a | eval11 | R18 | M | D02 | d768 | ctx65k | F185 | K70/14801 | succeeded |
| cg169-p65-d768-65x16gw-u64-a | eval11 | R18 | M | D02 | d768 | ctx65k | F185 | K70/14833 | succeeded |
| cg169-p65-d768-65x16gw-u8-a | eval11 | R18 | M | D02 | d768 | ctx65k | F185 | K70/14777 | succeeded |
| cg169-p65-d768-65x16gwr-u128-a | eval11 | R18 | M | D02 | d768 | ctx65k | F187 | K70/14897 | succeeded |
| cg169-p65-d768-65x4-u128-a | eval8 | R18 | M | D02 | d768 | ctx65k | F182 | K77/14897 | succeeded |
| cg169-p65-d768-65x4-u256-a | eval8 | R18 | M | D02 | d768 | ctx65k | F182 | K84/15025 | succeeded |
| cg169-p65-d768-65x4-u32-a | eval8 | R18 | M | D02 | d768 | ctx65k | F182 | K77/14801 | succeeded |
| cg169-p65-d768-65x4-u384-a | eval8 | R18 | M | D02 | d768 | ctx65k | F182 | K84/15153 | succeeded |
| cg169-p65-d768-65x4-u512-a | eval11 | R18 | M | D02 | d768 | ctx65k | F189 | K88/15281 | succeeded |
| cg169-p65-d768-65x4-u534-a | eval11 | R18 | M | D02 | d768 | ctx65k | F189 | K88/15303 | succeeded |
| cg169-p65-d768-65x4-u64-a | eval8 | R18 | M | D02 | d768 | ctx65k | F182 | K77/14833 | succeeded |
| cg169-p65-d768-65x4-u8-a | eval8 | R18 | M | D02 | d768 | ctx65k | F182 | K77/14777 | succeeded |
| cg169-p65-d768-65x4a10-u256-a | eval11 | R18 | M | D02 | d768 | ctx65k | F22 | K84/15025 | succeeded |
| cg169-p65-d768-65x4a5-u256-a | eval11 | R18 | M | D02 | d768 | ctx65k | F21 | K84/15025 | succeeded |
| cg169-p65-d768-65x4d4k-u32-a | eval11 | R18 | M | D02 | d768 | ctx65k | F189 | K90/11452 | running |
| cg169-p65-d768-65x4d4k-u64-a | eval11 | R18 | M | D02 | d768 | ctx65k | F189 | K90/11484 | running |
| cg169-p65-d768-65x4d4k-u8-a | eval11 | R18 | M | D02 | d768 | ctx65k | F189 | K90/11428 | succeeded |
| cg169-p65-d768-65x4e-u128-a | eval11 | R18 | M | D02 | d768 | ctx65k | F187 | K78/14897 | succeeded |
| cg169-p65-d768-65x4e-u32-a | eval11 | R18 | M | D02 | d768 | ctx65k | F187 | K78/14801 | succeeded |
| cg169-p65-d768-65x4e-u64-a | eval11 | R18 | M | D02 | d768 | ctx65k | F187 | K78/14833 | succeeded |
| cg169-p65-d768-65x4e-u8-a | eval11 | R18 | M | D02 | d768 | ctx65k | F187 | K78/14777 | succeeded |
| cg169-p65-d768-65x4g-u128-a | eval8 | R18 | M | D02 | d768 | ctx65k | F185 | K79/14897 | succeeded |
| cg169-p65-d768-65x4g-u256-a | eval8 | R18 | M | D02 | d768 | ctx65k | F185 | K86/15025 | succeeded |
| cg169-p65-d768-65x4g-u32-a | eval8 | R18 | M | D02 | d768 | ctx65k | F185 | K79/14801 | succeeded |
| cg169-p65-d768-65x4g-u384-a | eval8 | R18 | M | D02 | d768 | ctx65k | F185 | K86/15153 | succeeded |
| cg169-p65-d768-65x4g-u512-a | eval11 | R18 | M | D02 | d768 | ctx65k | F186 | K89/15281 | succeeded |
| cg169-p65-d768-65x4g-u534-a | eval11 | R18 | M | D02 | d768 | ctx65k | F186 | K89/15303 | succeeded |
| cg169-p65-d768-65x4g-u64-a | eval8 | R18 | M | D02 | d768 | ctx65k | F185 | K79/14833 | succeeded |
| cg169-p65-d768-65x4g-u8-a | eval8 | R18 | M | D02 | d768 | ctx65k | F185 | K79/14777 | succeeded |
| cg169-p65-d768-65x4gp-u128-a | eval11 | R18 | M | D02 | d768 | ctx65k | F185 | K80/14897 | succeeded |
| cg169-p65-d768-65x4gp-u32-a | eval11 | R18 | M | D02 | d768 | ctx65k | F185 | K80/14801 | succeeded |
| cg169-p65-d768-65x4gp-u64-a | eval11 | R18 | M | D02 | d768 | ctx65k | F185 | K80/14833 | succeeded |
| cg169-p65-d768-65x4gp-u8-a | eval11 | R18 | M | D02 | d768 | ctx65k | F185 | K80/14777 | succeeded |
| cg169-p65-d768-65x4gpr-u128-a | eval11 | R18 | M | D02 | d768 | ctx65k | F156 | K80/14897 | succeeded |
| cg169-p65-d768-65x4gr-u128-a | eval11 | R18 | M | D02 | d768 | ctx65k | F156 | K79/14897 | succeeded |
| cg169-p65-d768-65x4gr-u256-a | eval11 | R18 | M | D02 | d768 | ctx65k | F156 | K86/15025 | succeeded |
| cg169-p65-d768-65x4gr-u384-a | eval11 | R18 | M | D02 | d768 | ctx65k | F156 | K86/15153 | succeeded |
| cg169-p65-d768-65x4gr-u534-a | eval11 | R18 | M | D02 | d768 | ctx65k | F188 | K89/15303 | succeeded |
| cg169-p65-d768-65x4grdm-u128-a | eval13 | R18 | M | D02 | d768 | ctx65k | F157 | K79/14897 | succeeded |
| cg169-p65-d768-65x4grdp-u128-a | eval13 | R18 | M | D02 | d768 | ctx65k | F158 | K79/14897 | succeeded |
| cg169-p65-d768-65x4grqh0-u128-a | adapter2 | R18 | M | D02 | d768 | ctx65k | F159 | K79/14897 | succeeded |
| cg169-p65-d768-65x4grqh128-u128-a | adapter2 | R18 | M | D02 | d768 | ctx65k | F160 | K79/14897 | succeeded |
| cg169-p65-d768-65x4grqh32-u128-a | adapter2 | R18 | M | D02 | d768 | ctx65k | F161 | K79/14897 | succeeded |
| cg169-p65-d768-65x4grqh512-u128-a | adapter2 | R18 | M | D02 | d768 | ctx65k | F162 | K79/14897 | succeeded |
| cg169-p65-d768-65x4grql128-u128-a | adapter2 | R18 | M | D02 | d768 | ctx65k | F163 | K79/14897 | succeeded |
| cg169-p65-d768-65x4grql32-u128-a | adapter2 | R18 | M | D02 | d768 | ctx65k | F164 | K79/14897 | succeeded |
| cg169-p65-d768-65x4grql512-u128-a | adapter2 | R18 | M | D02 | d768 | ctx65k | F165 | K79/14897 | succeeded |
| cg169-p65-d768-65x4grqs0-u128-a | adapter2 | R18 | M | D02 | d768 | ctx65k | F166 | K79/14897 | succeeded |
| cg169-p65-d768-65x4grqs128-u128-a | adapter2 | R18 | M | D02 | d768 | ctx65k | F167 | K79/14897 | succeeded |
| cg169-p65-d768-65x4grqs32-u128-a | adapter2 | R18 | M | D02 | d768 | ctx65k | F168 | K79/14897 | succeeded |
| cg169-p65-d768-65x4grqs512-u128-a | adapter2 | R18 | M | D02 | d768 | ctx65k | F169 | K79/14897 | succeeded |
| cg169-p65-d768-65x4grum-u128-a | eval13 | R18 | M | D02 | d768 | ctx65k | F170 | K79/14897 | succeeded |
| cg169-p65-d768-65x4grup-u128-a | eval13 | R18 | M | D02 | d768 | ctx65k | F171 | K79/14897 | succeeded |
| cg169-p65-d768-65x4grzh0-u128-a | adapter3 | R18 | M | D02 | d768 | ctx65k | F159 | K79/14897 | succeeded |
| cg169-p65-d768-65x4grzh128-u128-a | adapter3 | R18 | M | D02 | d768 | ctx65k | F160 | K79/14897 | succeeded |
| cg169-p65-d768-65x4grzh32-u128-a | adapter3 | R18 | M | D02 | d768 | ctx65k | F161 | K79/14897 | succeeded |
| cg169-p65-d768-65x4grzh512-u128-a | adapter3 | R18 | M | D02 | d768 | ctx65k | F162 | K79/14897 | succeeded |
| cg169-p65-d768-65x4grzl128-u128-a | adapter3 | R18 | M | D02 | d768 | ctx65k | F163 | K79/14897 | succeeded |
| cg169-p65-d768-65x4grzl32-u128-a | adapter3 | R18 | M | D02 | d768 | ctx65k | F164 | K79/14897 | succeeded |
| cg169-p65-d768-65x4grzl512-u128-a | adapter3 | R18 | M | D02 | d768 | ctx65k | F165 | K79/14897 | succeeded |
| cg169-p65-d768-65x4grzs0-u128-a | adapter3 | R18 | M | D02 | d768 | ctx65k | F166 | K79/14897 | succeeded |
| cg169-p65-d768-65x4grzs128-u128-a | adapter3 | R18 | M | D02 | d768 | ctx65k | F167 | K79/14897 | succeeded |
| cg169-p65-d768-65x4grzs32-u128-a | adapter3 | R18 | M | D02 | d768 | ctx65k | F168 | K79/14897 | succeeded |
| cg169-p65-d768-65x4grzs512-u128-a | adapter3 | R18 | M | D02 | d768 | ctx65k | F169 | K79/14897 | succeeded |
| cg169-p65-d768-65x4gs-u128-a | eval11 | R18 | M | D02 | d768 | ctx65k | F185 | K85/14897 | succeeded |
| cg169-p65-d768-65x4gs-u384-a | eval11 | R18 | M | D02 | d768 | ctx65k | F185 | K85/15153 | succeeded |
| cg169-p65-d768-65x4gsr-u128-a | eval11 | R18 | M | D02 | d768 | ctx65k | F156 | K85/14897 | succeeded |
| cg169-p65-d768-65x4gsr-u384-a | eval11 | R18 | M | D02 | d768 | ctx65k | F156 | K85/15153 | succeeded |
| cg169-p65-d768-65x4gt-u128-a | eval11 | R18 | M | D02 | d768 | ctx65k | F185 | K82/14897 | succeeded |
| cg169-p65-d768-65x4gt-u32-a | eval11 | R18 | M | D02 | d768 | ctx65k | F185 | K82/14801 | succeeded |
| cg169-p65-d768-65x4gt-u64-a | eval11 | R18 | M | D02 | d768 | ctx65k | F185 | K82/14833 | succeeded |
| cg169-p65-d768-65x4gt-u8-a | eval11 | R18 | M | D02 | d768 | ctx65k | F185 | K82/14777 | succeeded |
| cg169-p65-d768-65x4gw-u128-a | eval11 | R18 | M | D02 | d768 | ctx65k | F185 | K81/14897 | succeeded |
| cg169-p65-d768-65x4gw-u32-a | eval11 | R18 | M | D02 | d768 | ctx65k | F185 | K81/14801 | succeeded |
| cg169-p65-d768-65x4gw-u64-a | eval11 | R18 | M | D02 | d768 | ctx65k | F185 | K81/14833 | succeeded |
| cg169-p65-d768-65x4gw-u8-a | eval11 | R18 | M | D02 | d768 | ctx65k | F185 | K81/14777 | succeeded |
| cg169-p65-d768-65x4gwr-u128-a | eval11 | R18 | M | D02 | d768 | ctx65k | F187 | K81/14897 | succeeded |
| cg169-p65-d768-65x4l2025-u256-a | eval11 | R18 | M | D02 | d768 | ctx65k | F173 | K84/15025 | succeeded |
| cg169-p65-d768-65x4r-u256-a | eval11 | R18 | M | D02 | d768 | ctx65k | F156 | K84/15025 | succeeded |
| cg169-p65-d768-65x4s-u128-a | eval11 | R18 | M | D02 | d768 | ctx65k | F182 | K83/14897 | succeeded |
| cg169-p65-d768-65x4s-u384-a | eval11 | R18 | M | D02 | d768 | ctx65k | F182 | K83/15153 | succeeded |
| cg169-pa65-d1024-65x16gr-u1024-a | eval11 | R18 | M | D03 | d1024 | ctx65k | F145 | K09/40536 | succeeded |
| cg169-pa65-d1024-65x16gr-u256-a | eval11 | R18 | M | D03 | d1024 | ctx65k | F145 | K09/39768 | succeeded |
| cg169-pa65-d1024-65x16gsr-u1024-a | eval11 | R18 | M | D03 | d1024 | ctx65k | F145 | K08/40536 | succeeded |
| cg169-pa65-d1024-65x16gsr-u1429-a | eval11 | R18 | M | D03 | d1024 | ctx65k | F145 | K13/40941 | succeeded |
| cg169-pa65-d1024-65x4-u1024-a | eval11 | R18 | M | D03 | d1024 | ctx65k | F176 | K17/40536 | succeeded |
| cg169-pa65-d1024-65x4-u256-a | eval11 | R18 | M | D03 | d1024 | ctx65k | F176 | K17/39768 | succeeded |
| cg169-pa65-d1024-65x4gr-u256-a | eval11 | R18 | M | D03 | d1024 | ctx65k | F145 | K18/39768 | succeeded |
| cg169-pa65-d1024-65x4s-u1024-a | eval11 | R18 | M | D03 | d1024 | ctx65k | F176 | K15/40536 | succeeded |
| cg169-pa65-d1024-65x4s-u1429-a | eval11 | R18 | M | D03 | d1024 | ctx65k | F176 | K22/40941 | succeeded |
| cg169-pa65-d2048-16x4-u2048-a0-a | eval11 | R13 | M | D03 | d2048 | ctx16k | F176 | K33/222836 | succeeded |
| cg169-pa65-d2048-16x4-u2048-a20-a | eval11 | R13 | M | D03 | d2048 | ctx16k | F26 | K33/222836 | succeeded |
| cg169-pa65-d2048-65x16gr-u512-a | eval11 | R13 | M | D03 | d2048 | ctx65k | F145 | K35/223348 | succeeded |
| cg169-pa65-d2048-65x4-u128-a | eval11 | R13 | M | D03 | d2048 | ctx65k | F176 | K36/222964 | succeeded |
| cg169-pa65-d2048-65x4-u512-a | eval11 | R13 | M | D03 | d2048 | ctx65k | F176 | K36/223348 | succeeded |
| cg169-pa65-d768-65x4-u128-a | eval11 | R18 | M | D03 | d768 | ctx65k | F176 | K77/14897 | succeeded |
| cg169-pa65-d768-65x4e-u128-a | eval11 | R18 | M | D03 | d768 | ctx65k | F145 | K78/14897 | succeeded |
| cg169-pa65-d768-65x4gr-u128-a | eval11 | R18 | M | D03 | d768 | ctx65k | F145 | K79/14897 | succeeded |
| cg169-r16-d1536-16-a | eval9 | R16 | C | D13 | d1536 | ctx16k | – | – | succeeded |
| cg169-r16-d1536-262-a | eval9 | R16 | C | D13 | d1536 | ctx262k | – | – | succeeded |
| cg169-r16-d1536-4-a | eval9 | R16 | C | D13 | d1536 | ctx4k | – | – | succeeded |
| cg169-r16-d1536-65-a | eval9 | R16 | C | D13 | d1536 | ctx65k | – | – | succeeded |
| cg169-r16-q08-a | eval9 | R19 | C | D13 | 0.8B | qwen | – | – | succeeded |
| cg169-r16-q2b-a | eval9 | R19 | C | D13 | 2B | qwen | – | – | succeeded |
| cg169-r65-d1536-16-a | eval9 | R16 | C | D14 | d1536 | ctx16k | – | – | succeeded |
| cg169-r65-d1536-16l200-a | eval9 | R16 | C | D14 | d1536 | ctx16k | F28 | – | succeeded |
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
| cg169-s16-d1536-16x1-u128-a | eval8 | R16 | M | D15 | d1536 | ctx16k | F12 | K25/90895 | succeeded |
| cg169-s16-d1536-16x1-u256-a | eval8 | R16 | M | D15 | d1536 | ctx16k | F12 | K25/91023 | succeeded |
| cg169-s16-d1536-16x1-u32-a | eval8 | R16 | M | D15 | d1536 | ctx16k | F12 | K25/90799 | succeeded |
| cg169-s16-d1536-16x1-u8-a | eval8 | R16 | M | D15 | d1536 | ctx16k | F12 | K25/90775 | succeeded |
| cg169-s16-d1536-16x16-u128-a | eval8 | R16 | M | D15 | d1536 | ctx16k | F12 | K26/90895 | succeeded |
| cg169-s16-d1536-16x16-u256-a | eval8 | R16 | M | D15 | d1536 | ctx16k | F12 | K26/91023 | succeeded |
| cg169-s16-d1536-16x16-u32-a | eval8 | R16 | M | D15 | d1536 | ctx16k | F12 | K26/90799 | succeeded |
| cg169-s16-d1536-16x16-u8-a | eval8 | R16 | M | D15 | d1536 | ctx16k | F12 | K26/90775 | succeeded |
| cg169-s16-d1536-4-a | eval8 | R16 | M | D15 | d1536 | ctx4k | F11 | – | succeeded |
| cg169-s16-d1536-4q148-a | eval8 | R16 | M | D15 | d1536 | ctx4k | F14 | – | succeeded |
| cg169-s16-d1536-65-a | eval8 | R16 | M | D15 | d1536 | ctx65k | F11 | – | succeeded |
| cg169-s16-d2048-16x1-u128-a | eval8 | R13 | M | D15 | d2048 | ctx16k | F11 | K30/220916 | succeeded |
| cg169-s16-d2048-16x1-u256-a | eval8 | R13 | M | D15 | d2048 | ctx16k | F11 | K30/221044 | succeeded |
| cg169-s16-d2048-16x1-u32-a | eval8 | R13 | M | D15 | d2048 | ctx16k | F11 | K30/220820 | succeeded |
| cg169-s16-d2048-16x1-u8-a | eval8 | R13 | M | D15 | d2048 | ctx16k | F11 | K30/220796 | succeeded |
| cg169-s16-d2048-16x16-u128-a | eval8 | R13 | M | D15 | d2048 | ctx16k | F11 | K32/220916 | succeeded |
| cg169-s16-d2048-16x16-u256-a | eval8 | R13 | M | D15 | d2048 | ctx16k | F11 | K32/221044 | succeeded |
| cg169-s16-d2048-16x16-u32-a | eval8 | R13 | M | D15 | d2048 | ctx16k | F11 | K32/220820 | succeeded |
| cg169-s16-d2048-16x16-u8-a | eval8 | R13 | M | D15 | d2048 | ctx16k | F11 | K32/220796 | succeeded |
| cg169-s16-d2048-16x4-u2048-a | eval8 | R13 | M | D15 | d2048 | ctx16k | F11 | K33/222836 | succeeded |
| cg169-s16-d2048-16x4-u256-a | eval8 | R13 | M | D15 | d2048 | ctx16k | F11 | K33/221044 | succeeded |
| cg169-s16-d2048-16x4-u32-a | eval8 | R13 | M | D15 | d2048 | ctx16k | F11 | K33/220820 | succeeded |
| cg169-s16-d2048-4q148-a | eval8 | R13 | M | D15 | d2048 | ctx4k | F13 | – | succeeded |
| cg169-s16-d512-16x1-u128-a | eval8 | R18 | M | D15 | d512 | ctx16k | F11 | K38/4058 | succeeded |
| cg169-s16-d512-16x1-u256-a | eval8 | R18 | M | D15 | d512 | ctx16k | F11 | K38/4186 | succeeded |
| cg169-s16-d512-16x1-u32-a | eval8 | R18 | M | D15 | d512 | ctx16k | F11 | K38/3962 | succeeded |
| cg169-s16-d512-16x1-u8-a | eval8 | R18 | M | D15 | d512 | ctx16k | F11 | K38/3938 | succeeded |
| cg169-s16-d512-16x16-u128-a | eval8 | R18 | M | D15 | d512 | ctx16k | F11 | K41/4058 | succeeded |
| cg169-s16-d512-16x16-u256-a | eval8 | R18 | M | D15 | d512 | ctx16k | F11 | K41/4186 | succeeded |
| cg169-s16-d512-16x16-u32-a | eval8 | R18 | M | D15 | d512 | ctx16k | F11 | K41/3962 | succeeded |
| cg169-s16-d512-16x16-u8-a | eval8 | R18 | M | D15 | d512 | ctx16k | F11 | K41/3938 | succeeded |
| cg169-s16-d512-4q148-a | eval8 | R16 | M | D15 | d512 | ctx4k | F13 | – | succeeded |
| cg169-s16-d768-16x1-u128-a | eval8 | R18 | M | D15 | d768 | ctx16k | F11 | K60/11548 | succeeded |
| cg169-s16-d768-16x1-u256-a | eval8 | R18 | M | D15 | d768 | ctx16k | F11 | K60/11676 | succeeded |
| cg169-s16-d768-16x1-u32-a | eval8 | R18 | M | D15 | d768 | ctx16k | F11 | K60/11452 | succeeded |
| cg169-s16-d768-16x1-u8-a | eval8 | R18 | M | D15 | d768 | ctx16k | F11 | K60/11428 | succeeded |
| cg169-s16-d768-16x16-u128-a | eval8 | R18 | M | D15 | d768 | ctx16k | F11 | K61/11548 | succeeded |
| cg169-s16-d768-16x16-u256-a | eval8 | R18 | M | D15 | d768 | ctx16k | F11 | K61/11676 | succeeded |
| cg169-s16-d768-16x16-u32-a | eval8 | R18 | M | D15 | d768 | ctx16k | F11 | K61/11452 | succeeded |
| cg169-s16-d768-16x16-u8-a | eval8 | R18 | M | D15 | d768 | ctx16k | F11 | K61/11428 | succeeded |
| cg169-s16-d768-4q148-a | eval8 | R16 | M | D15 | d768 | ctx4k | F13 | – | succeeded |
| cg169-s16-q08-a | eval8 | R19 | M | D16 | 0.8B | qwen | F11 | – | succeeded |
| cg169-s16-q2b-a | eval8 | R19 | M | D16 | 2B | qwen | F11 | – | succeeded |
| cg169-s65-d1024-65x16gr-u1024-a | eval11 | R18 | M | D17 | d1024 | ctx65k | F143 | K09/40536 | succeeded |
| cg169-s65-d1024-65x16gr-u256-a | eval11 | R18 | M | D17 | d1024 | ctx65k | F143 | K09/39768 | succeeded |
| cg169-s65-d1024-65x16gsr-u1024-a | eval11 | R18 | M | D17 | d1024 | ctx65k | F143 | K08/40536 | succeeded |
| cg169-s65-d1024-65x16gsr-u1429-a | eval11 | R18 | M | D17 | d1024 | ctx65k | F143 | K13/40941 | succeeded |
| cg169-s65-d1024-65x4-u1024-a | eval11 | R18 | M | D17 | d1024 | ctx65k | F15 | K17/40536 | succeeded |
| cg169-s65-d1024-65x4-u256-a | eval11 | R18 | M | D17 | d1024 | ctx65k | F15 | K17/39768 | succeeded |
| cg169-s65-d1024-65x4gr-u256-a | eval11 | R18 | M | D17 | d1024 | ctx65k | F143 | K18/39768 | succeeded |
| cg169-s65-d1024-65x4s-u1024-a | eval11 | R18 | M | D17 | d1024 | ctx65k | F15 | K15/40536 | succeeded |
| cg169-s65-d1024-65x4s-u1429-a | eval11 | R18 | M | D17 | d1024 | ctx65k | F15 | K22/40941 | succeeded |
| cg169-s65-d1536-16-a | eval11 | R16 | M | D17 | d1536 | ctx16k | F15 | – | succeeded |
| cg169-s65-d1536-16f16384a200-a | eval11 | R16 | M | D17 | d1536 | ctx16k | F25 | – | succeeded |
| cg169-s65-d1536-65-a | eval11 | R16 | M | D17 | d1536 | ctx65k | F15 | – | succeeded |
| cg169-s65-d2048-16x4-u2048-a0-a | eval11 | R13 | M | D17 | d2048 | ctx16k | F15 | K33/222836 | succeeded |
| cg169-s65-d2048-16x4-u2048-a20-a | eval11 | R13 | M | D17 | d2048 | ctx16k | F25 | K33/222836 | succeeded |
| cg169-s65-d2048-65x16gr-u512-a | eval11 | R13 | M | D17 | d2048 | ctx65k | F143 | K35/223348 | succeeded |
| cg169-s65-d2048-65x4-u128-a | eval11 | R13 | M | D17 | d2048 | ctx65k | F15 | K36/222964 | succeeded |
| cg169-s65-d2048-65x4-u512-a | eval11 | R13 | M | D17 | d2048 | ctx65k | F15 | K36/223348 | succeeded |
| cg169-s65-d768-65x4-u128-a | eval11 | R18 | M | D17 | d768 | ctx65k | F15 | K77/14897 | succeeded |
| cg169-s65-d768-65x4e-u128-a | eval11 | R18 | M | D17 | d768 | ctx65k | F143 | K78/14897 | succeeded |
| cg169-s65-d768-65x4g-u128-a | eval11 | R18 | M | D17 | d768 | ctx65k | F140 | K79/14897 | succeeded |
| cg169-s65-d768-65x4gr-u128-a | eval11 | R18 | M | D17 | d768 | ctx65k | F143 | K79/14897 | succeeded |
| cg169-s65-q2b-a | eval11 | R19 | M | D18 | 2B | qwen | F15 | – | succeeded |
| cg169-t16-d1024-16x16-u256-a | eval10 | R18 | M | D01 | d1024 | ctx16k | F192 | K02/30808 | succeeded |
| cg169-t16-d2048-16x1-u256-a | eval10 | R13 | M | D01 | d2048 | ctx16k | F191 | K30/221044 | succeeded |
| cg169-t16-d512-16x16-u256-a | eval10 | R18 | M | D01 | d512 | ctx16k | F191 | K41/4186 | succeeded |
| cg169-t16-q2b-a | eval10 | R19 | M | D01 | 2B | qwen | F191 | – | succeeded |
| cg169-t16-q35-a | eval10 | R11 | M | D01 | 35B-A3B | qwen | F03 | – | succeeded |
| cg169-th65-d1024-65x16gr-u1024-a | eval11 | R18 | M | D08 | d1024 | ctx65k | F147 | K09/40536 | succeeded |
| cg169-th65-d1024-65x16gsr-u1024-a | eval11 | R18 | M | D08 | d1024 | ctx65k | F147 | K08/40536 | succeeded |
| cg169-th65-d1024-65x4-u1024-a | eval11 | R18 | M | D08 | d1024 | ctx65k | F178 | K17/40536 | succeeded |
| cg169-th65-d1024-65x4s-u1024-a | eval11 | R18 | M | D08 | d1024 | ctx65k | F178 | K15/40536 | succeeded |
