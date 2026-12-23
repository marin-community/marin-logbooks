# Mochiko context launch manifest

This index covers 1205 of 1205 scripted attempts. Monitoring states through 2026-12-23 18:30 UTC include 15 failed, 19 killed, 18 running, 1153 succeeded. Each job ID identifies a separate launch, including failed attempts and retries. The machine columns describe requested capacity. A coordinator can fail before its workers start.

## Replay conventions

Use the source commit in the marin-community/marin-logbooks repository and its locked workspace dependencies. The following templates reproduce the worker or coordinator arguments. Substitute the table values and the flags identified by F. A dash omits the corresponding argument.

```text
N  python -m logbooks.169-mochiko-context.natural_rows --out A/ID.npz FLAGS --corpus (the seven P panels)
H  python -m logbooks.169-mochiko-context.slot_plan --size SIZE --out A/ID.npz FLAGS --corpus (the seven P panels)
I  python -m logbooks.169-mochiko-context.intact_audit --size SIZE FLAGS --corpus (the seven P panels)
B  python -m logbooks.169-mochiko-context.residual_bias (use M arguments, paired frequency corrections)
V  python -m logbooks.169-mochiko-context.residual_audit (use M arguments, projection and causal checks)
D  python -m logbooks.169-mochiko-context.conditional_bias (use M arguments, conditional corrections)
L  python -m logbooks.169-mochiko-context.retrieval_view (use M arguments, append --native-scores with the M score URI replacing rv65- by p65- in JOB)
U  python -m logbooks.169-mochiko-context.retrieval_view (use M arguments, score native controls in this run)
W  python -m logbooks.169-mochiko-context.conditional_timing (use M arguments, scoring benchmark)
Y  python -m logbooks.169-mochiko-context.conditional_audit (use M arguments, conditional causal checks)
J  python -m logbooks.169-mochiko-context.head_step (use M arguments, one head or intercept update)
K  python -m logbooks.169-mochiko-context.cache_audit (use M arguments, JSON audit report)
ID is JOB without the leading cg169-. Resolve --intact-plan and --intact-source filenames under A/.
R  python -m logbooks.169-mochiko-context.adapter_rows --out A/rows-s170-512-a.npz FLAGS --corpus (same seven panels as P)
GT python -m logbooks.169-mochiko-context.fit_global train --size SIZE --checkpoint K/STEP --rows A/rows-s170-512-a.npz --out A/JOB FLAGS
GS python -m logbooks.169-mochiko-context.fit_global score (use M arguments with --adapter under A for a learned correction)
F  python -m logbooks.169-mochiko-context.fit_adapter --size SIZE --checkpoint K/STEP --rows A/rows-s170-512-a.npz --sha256 b90923354d7b793bf12d8612bf41c593a73b369c7d996c7da2c5fe062dfd9502 --out A/JOB FLAGS
T  python -m logbooks.169-mochiko-context.train --version 2026.12.23 --size SIZE FLAGS --run
P  python -m logbooks.169-mochiko-context.pool_audit --size SIZE FLAGS --corpus 16k-2ed8f9a0.jsonl.gz 65k-0e41b287.jsonl.gz holdout16k-c9e353ec.jsonl.gz holdout65k-11bd92f4.jsonl.gz agent65k-78e9d7bf.jsonl.gz package16k-0e319815.jsonl.gz package65k-a0a5bc20.jsonl.gz
A  python -m logbooks.169-mochiko-context.train --version 2026.12.23 --size SIZE FLAGS
G  python -m logbooks.169-mochiko-context.agent_score --corpus PANEL --size SIZE --stage STAGE --out JOB.jsonl FLAGS
M  python -m logbooks.169-mochiko-context.measure --corpus PANEL --size SIZE --stage STAGE --out JOB.jsonl FLAGS
Z  python -m logbooks.169-mochiko-context.interpolate (use M arguments, interpolate from the 65K parent)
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
| adapter4 | `bf504ca724b7ad0e8bbff6b1d619436e97c26263` |
| bias1 | `9ee5cbd86f503d13e133bc3b2e48b3b52ab30133` |
| bias2 | `4dd47a85a997e9d149c9918e50fd75922e699210` |
| bias3 | `7464b206a3f12056673207f5b476517051132777` |
| bias4 | `22127d7bac36abd73b3b0878035a0dad76998f91` |
| bias5 | `5312739efa4b582943f5711f7550dd9e7824fba2` |
| bias6 | `97cd9f270e029c3133db4ed5c24419c6a9133d19` |
| bias7 | `547b117f9d2d7748a2cc8c9704d1bbc51bc719d4` |
| bias9 | `f838dbf5b99df219135fe1cfbc3d19b67b1b3588` |
| cache1 | `49ed31d1fd15e0cd6f9d60d0c3b7581c4bfd6674` |
| cache2 | `6365f91d7d0a94c30313e4747c48f1cb3ac57edb` |
| cache3 | `8c167cca24c215090a2c2172492ea1ed6c2d1c3b` |
| cache4 | `e9e99000fdbbae12dd128a92fcb6bd057239e3d9` |
| eval1 | `26a2899f32c4c7b06b217f4056f46cd443e7ed39` |
| eval10 | `e1c1d74e8bf089e380a4373d7892fadad3c8ad26` |
| eval11 | `7de7deb3b58882e6193edbb8b53ee640437f7a3e` |
| eval12 | `00bf5efa13b64db00ad2e25036c9da85e2ce2094` |
| eval13 | `d5a4f089a7f22303ee8550e0d1b5d41182a1e2fb` |
| eval15 | `f0e9eaac89dc69036d3a648a42db8c0437c9580b` |
| eval16 | `744a950cc21286b6c8466f59773f4cd5e6846489` |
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
| train24 | `d39409cdc94b0c593a49eb348e0481aa37285839` |
| train25 | `577db64f9fcbc91ac5d83c1cb5bc79f0ebd87045` |
| train26 | `7fc6d0879e4a73bb8712b5467095d7f0bd5c9db7` |
| train27 | `fc1301bb184c2c426c55b1effd993cb070cab43a` |
| train29 | `f3deac1856a401d6a80afd7c15ea7bfe01624dcc` |
| train30 | `90a3d19514bf85a39eb32d6c8b4e52eac8f19d7a` |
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
| D13 | `package65k-a0a5bc20.jsonl.gz` | `a0a5bc20e79281e3c035e0031176cd7118ad54a3acb6ccf17e8fafedae05541b` |
| D14 | `repbooks262-312582f6.jsonl.gz` | `312582f6add594ae03b30fde4545f164001fa0381647de5f8fbfbc0db6c59e4c` |
| D15 | `replication65k-16998f77.jsonl.gz` | `16998f778c3f64e0565c21bcf77c3e4e3f40d19e67de43c7d08902d9056fc198` |
| D16 | `reverse16-620933b8.jsonl.gz` | `620933b83c10e88ee90278c7c7034836dabf7ecc81e97b187276c5d6b7de43ac` |
| D17 | `reverse65-6919b8e7.jsonl.gz` | `6919b8e76163d4a0433a1b3cd099db2048ba703e24456cb357db8eadf8a25513` |
| D18 | `swap16-marin-2d0c5308.jsonl.gz` | `2d0c53083644ee39f1bba60e36f6c4b4a3e1c33c171ea47fd65a095ce491721f` |
| D19 | `swap16-qwen-81fdb28f.jsonl.gz` | `81fdb28f4b6266fc154f43b2c931d227f0118a58abf942910e2f6c459682890a` |
| D20 | `swap65k-marin-1ca4df03.jsonl.gz` | `1ca4df033f3f2fa7bf8c3cc2c89bb9dec07130dd680b310eab0cca17a9db5501` |
| D21 | `swap65k-qwen-63dfaa2c.jsonl.gz` | `63dfaa2c6c8a5285d0f31cb268285ca2242c4b4ee187300767829299a7f40938` |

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
| R17 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 12600 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R18 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 18000 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`TRITON_CACHE_DIR=/tmp/marin-triton-cache`<br>`TRITON_HOME=/tmp/cg-triton`<br>`uv pip install --target /tmp/cg-fla --no-deps fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R19 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R20 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`TRITON_CACHE_DIR=/tmp/marin-triton-cache`<br>`TRITON_HOME=/tmp/cg-triton`<br>`uv pip install --target /tmp/cg-fla --no-deps fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R21 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`uv pip install --target /tmp/cg-fla --no-deps fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R22 | us-east-08a | cpu | 4 | 14GB | 40GB | none | 14400 | `XLA_FLAGS='--xla_gpu_shard_autotuning=false --xla_gpu_disable_async_collectives=ALLCOLLECTIVES --xla_gpu_experimental_parallel_collective_overlap_limit=1'` |
| R23 | us-east-08a | cpu | 4 | 14GB | 40GB | none | 14400 | `XLA_FLAGS=--xla_gpu_shard_autotuning=false` |
| R24 | us-east-08a | cpu | 4 | 14GB | 40GB | none | 28800 | `XLA_FLAGS=--xla_gpu_shard_autotuning=false` |

## Argument sets

| ID | FLAGS |
| --- | --- |
| F01 | `--adapter cg169-ga-fit-d768-high-a-128.npz --adapter-sha256 4467e9fac383b394adeffc7f394d5994a4645010675e1cf2b5c5db4e865320da --token-losses --sources book code --conditions 4k 16k 32k full` |
| F02 | `--adapter cg169-ga-fit-d768-high-a-32.npz --adapter-sha256 239ec982c93ea6b3abdf6be021a516f326bed41fc49876f5b7e8641dd25ada98 --token-losses --sources book code --conditions 4k 16k 32k full` |
| F03 | `--adapter cg169-ga-fit-d768-high-a-512.npz --adapter-sha256 2a4fc7120978d8192d43a291c1899ebc9d56d91ff4723a0d403e227ffe79806e --token-losses --sources book code --conditions 4k 16k 32k full` |
| F04 | `--adapter cg169-ga-fit-d768-low-a-0.npz --adapter-sha256 6bf13b14fa8d5e78e5b653a49df9430470f7f987ffb731e940cd3623e1720742 --token-losses --sources book code --conditions 4k 16k 32k full` |
| F05 | `--adapter cg169-ga-fit-d768-low-a-128.npz --adapter-sha256 a12df32001d795de73839a758183b1a3f09be9a5919a1079a55a6ceb3c5475c4 --token-losses --sources book code --conditions 4k 16k 32k full` |
| F06 | `--adapter cg169-ga-fit-d768-low-a-32.npz --adapter-sha256 6374ce4438fe7553678e343b66c5b55e5d5da885fe807f374360c625d9bcc556 --token-losses --sources book code --conditions 4k 16k 32k full` |
| F07 | `--adapter cg169-ga-fit-d768-low-a-512.npz --adapter-sha256 8ec5e4365808d5301186ecb384026a6a46507d412a99d641a76edca2eb0fa85c --token-losses --sources book code --conditions 4k 16k 32k full` |
| F08 | `--batch-tokens 16384` |
| F09 | `--batch-tokens 16384 --sources book code lookup mrcr` |
| F10 | `--batch-tokens 16384 --token-losses --conditions 4k full --sources book code agent` |
| F11 | `--batch-tokens 32768` |
| F12 | `--batch-tokens 32768 --log-scale 8192 0.14 1` |
| F13 | `--batch-tokens 32768 --qk 1.30 --log-scale 4608 .20 1` |
| F14 | `--conditions 4k 16k --batch-tokens 32768` |
| F15 | `--conditions 4k 16k 65k --batch-tokens 32768` |
| F16 | `--conditions 4k full --sources book code agent --context-scales 0 .25 .5 .75 .875 1 1.125 1.25 1.5 2` |
| F17 | `--conditions 4k full --sources book code agent --context-scales 0 .875 1` |
| F18 | `--conditions swapped` |
| F19 | `--conditions swapped --batch-tokens 32768` |
| F20 | `--conditions swapped --qk 1.48` |
| F21 | `--conditions swapped --qk 1.48 --batch-tokens 32768` |
| F22 | `--conditions swapped --sources book code` |
| F23 | `--continuous-cache --sources book code --conditions 4k 16k full` |
| F24 | `--fraction 0.25 --scope all` |
| F25 | `--fraction 0.5 --scope all` |
| F26 | `--fraction 0.75 --scope all` |
| F27 | `--fraction 1 --scope attention` |
| F28 | `--kind rank8 --rate 0.0005 --seed 169 --save 32 128 512` |
| F29 | `--kind rank8 --rate 0.002 --seed 169 --save 32 128 512` |
| F30 | `--kind scale --rate 0.01 --seed 169 --save 32 128 512` |
| F31 | `--log-scale 16384 .20 1 --sources book code lookup mrcr` |
| F32 | `--log-scale 16384 0.05 1 --sources book code lookup mrcr` |
| F33 | `--log-scale 16384 0.1 1 --sources book code lookup mrcr` |
| F34 | `--log-scale 16384 0.15 1 --sources book code lookup mrcr` |
| F35 | `--log-scale 16384 0.2 1` |
| F36 | `--log-scale 16384 0.2 1 --conditions swapped --sources book code` |
| F37 | `--log-scale 16384 0.2 1 --sources agent` |
| F38 | `--log-scale 16384 0.2 1 --sources book code lookup mrcr` |
| F39 | `--log-scale 16384 0.20 1` |
| F40 | `--log-scale 4608 0.05 1` |
| F41 | `--log-scale 4608 0.1 1` |
| F42 | `--log-scale 4608 0.10 1 --batch-tokens 32768` |
| F43 | `--log-scale 4608 0.2 1` |
| F44 | `--log-scale 4608 0.2 1 --batch-tokens 32768` |
| F45 | `--log-scale 4608 0.3 1` |
| F46 | `--log-scale 4608 0.3 1 --batch-tokens 32768` |
| F47 | `--log-scale 4608 0.40 1` |
| F48 | `--log-scale 65536 0.20 1` |
| F49 | `--log-scale 8192 0.14 1` |
| F50 | `--log-scale 8192 0.14 1 --batch-tokens 32768` |
| F51 | `--phase 16k --updates 1153 --at-update 8 --at-update 32 --at-update 128 --at-update 512 --at-update 1024 --long-weight 4 --wandb-mode offline --continue-after 256` |
| F52 | `--phase 16k --updates 2048 --at-update 8 --at-update 32 --at-update 128 --at-update 256 --at-update 512 --at-update 1024 --long-weight 16 --wandb-mode offline --accelerator GB200 --attention growing` |
| F53 | `--phase 16k --updates 2048 --at-update 8 --at-update 32 --at-update 128 --at-update 256 --at-update 512 --at-update 1024 --long-weight 4 --wandb-mode offline --accelerator GB200` |
| F54 | `--phase 16k --updates 256 --at-update 8 --at-update 16 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --mesh 4 1` |
| F55 | `--phase 16k --updates 256 --at-update 8 --at-update 16 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --mesh 4 1` |
| F56 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline` |
| F57 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --accelerator GB200` |
| F58 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --accelerator GB200 --mesh 4 1` |
| F59 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --mesh 4 1` |
| F60 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --mesh 4 4` |
| F61 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline` |
| F62 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --accelerator GB200` |
| F63 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 4 1` |
| F64 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --attention growing` |
| F65 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --attention growing --agent-weight 3 --code-weight 1.17` |
| F66 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --distant-factor 16` |
| F67 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --distant-factor 4` |
| F68 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --lr-multiplier 2` |
| F69 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --replay-fraction 0.02` |
| F70 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 4 --wandb-mode offline` |
| F71 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 4 --wandb-mode offline --attention growing` |
| F72 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 4 --wandb-mode offline --attention growing --data-seed 169 --lr-multiplier .75` |
| F73 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 4 --wandb-mode offline --data-seed 169` |
| F74 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 4 --wandb-mode offline --data-seed 169 --attention growing` |
| F75 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 64 --wandb-mode offline` |
| F76 | `--phase 262k --updates 254 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --attention growing` |
| F77 | `--phase 262k --updates 254 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 128 --long-weight 4 --wandb-mode offline` |
| F78 | `--phase 262k --updates 33 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --long-weight 16 --wandb-mode offline --attention growing` |
| F79 | `--phase 262k --updates 33 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --long-weight 4 --wandb-mode offline` |
| F80 | `--phase 262k --updates 754 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline` |
| F81 | `--phase 262k --updates 95 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --attention growing` |
| F82 | `--phase 262k --updates 95 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline` |
| F83 | `--phase 65k --updates 1024 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --mesh 4 1 --continue-after 128` |
| F84 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline` |
| F85 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --data-seed 169 --attention growing` |
| F86 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --attention early --continue-after 128` |
| F87 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --attention growing` |
| F88 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --data-seed 169` |
| F89 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 1 --wandb-mode offline --continue-after 128` |
| F90 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --continue-after 128 --attention growing` |
| F91 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --mesh 4 1 --continue-after 128` |
| F92 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --continue-after 128` |
| F93 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 112 --long-weight 16 --wandb-mode offline --mesh 4 1 --attention growing` |
| F94 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 80 --at-update 96 --long-weight 16 --wandb-mode offline --mesh 4 1 --attention growing` |
| F95 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 96 --long-weight 16 --wandb-mode offline --mesh 4 1 --attention growing` |
| F96 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --mesh 1 1 --attention growing` |
| F97 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --mesh 4 1 --attention growing` |
| F98 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --mesh 4 1` |
| F99 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 1 --wandb-mode offline` |
| F100 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline` |
| F101 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --attention growing` |
| F102 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --attention growing --history row` |
| F103 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --attention growing --intact-plan slots-d768-u128-a.npz e865366848e0521e2c86aa969a37344c69c9d38b0006a47cd81f3c7242c36b53` |
| F104 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --attention growing --intact-plan slots-d768-u128-a.npz e865366848e0521e2c86aa969a37344c69c9d38b0006a47cd81f3c7242c36b53 --intact-source natural-s171-2048-b.npz b75b3a286f41ff743b01eb3da84944a8ade431617c70041fa41fccb8761b9834` |
| F105 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --distill adaptive` |
| F106 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --distill ce` |
| F107 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --router-bias frozen` |
| F108 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --mesh 4 1` |
| F109 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline` |
| F110 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention early` |
| F111 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing` |
| F112 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --history row` |
| F113 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --long-pool-min 262144` |
| F114 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --prefix-factor 4` |
| F115 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --prefix-factor 4 --audit-tail-rows 128` |
| F116 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --tail-factor 3` |
| F117 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --tail-factor 3 --audit-tail-rows 128` |
| F118 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --mesh 4 1` |
| F119 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 64 --wandb-mode offline` |
| F120 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --continue-after 1024` |
| F121 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --data-seed 169 --attention growing --continue-after 1024` |
| F122 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --attention growing --continue-after 1024` |
| F123 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --data-seed 169 --continue-after 1024` |
| F124 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --attention growing --continue-after 128 --continue-after 1024` |
| F125 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --continue-after 128 --continue-after 1024` |
| F126 | `--phase 65k --updates 184 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 4 --wandb-mode offline --from-16k 4 1153 --from-16k-continue-after 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 512 --from-16k-at-update 1024` |
| F127 | `--phase 65k --updates 184 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 4 --wandb-mode offline --from-16k 4 1153 --from-16k-continue-after 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 512 --from-16k-at-update 1024 --attention growing` |
| F128 | `--phase 65k --updates 2048 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --at-update 768 --at-update 1024 --at-update 1466 --at-update 1536 --at-update 1594 --at-update 1850 --long-weight 16 --wandb-mode offline --accelerator GB200 --direct-from-4k --attention growing` |
| F129 | `--phase 65k --updates 2048 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --at-update 1024 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024 --attention growing --continue-after 512` |
| F130 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --adam-lr-multiplier .25` |
| F131 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expert-bank-lr-multiplier .25` |
| F132 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expert-bank-lr-multiplier .25 --adam-lr-multiplier .25` |
| F133 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --lr-multiplier .25` |
| F134 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline` |
| F135 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --data-seed 169` |
| F136 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --data-seed 169 --attention growing` |
| F137 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 1 --wandb-mode offline --continue-after 128` |
| F138 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 16 --wandb-mode offline --continue-after 128 --attention growing` |
| F139 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 4 --wandb-mode offline --continue-after 128` |
| F140 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 4 --wandb-mode offline --continue-after 128 --attention growing` |
| F141 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024` |
| F142 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024 --attention growing` |
| F143 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 1 1 --attention growing` |
| F144 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 2 1 --attention growing` |
| F145 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 2 1 --step-diagnostic --attention growing` |
| F146 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 2 1 --step-diagnostic --attention growing --gram-product dense` |
| F147 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --from-16k 4 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --attention growing` |
| F148 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --mesh 4 2 --attention growing` |
| F149 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024` |
| F150 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024 --attention growing` |
| F151 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --from-16k 4 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128` |
| F152 | `--phase 65k --updates 534 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --continue-after 384` |
| F153 | `--phase 65k --updates 534 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --attention growing --continue-after 128 --continue-after 384` |
| F154 | `--phase 65k --updates 534 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --attention growing --continue-after 128 --continue-after 384` |
| F155 | `--phase 65k --updates 534 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --continue-after 128 --continue-after 384` |
| F156 | `--phase 65k --updates 640 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --from-16k 4 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-restore-update 128 --attention growing` |
| F157 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing` |
| F158 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 4 --wandb-mode offline --direct-from-4k` |
| F159 | `--qk 1.3 --log-scale 4608 .2 1` |
| F160 | `--qk 1.3 --log-scale 4608 .20 1` |
| F161 | `--qk 1.3 --log-scale 4608 .20 1 --conditions 4k 16k --batch-tokens 32768` |
| F162 | `--qk 1.3 --log-scale 4608 .20 1 --sources book code agent` |
| F163 | `--qk 1.3 --log-scale 4608 .20 1 --token-losses` |
| F164 | `--qk 1.30 --log-scale 1536 0.105 1 --batch-tokens 32768` |
| F165 | `--qk 1.30 --log-scale 4608 .20 1` |
| F166 | `--qk 1.38 --log-scale 4608 0.14 1 --batch-tokens 32768` |
| F167 | `--qk 1.48` |
| F168 | `--qk 1.48 --batch-tokens 32768` |
| F169 | `--qk 1.48 --log-scale 16384 .2 1 --sources book code lookup mrcr` |
| F170 | `--qk 1.48 --log-scale 16384 .20 1` |
| F171 | `--qk 1.48 --log-scale 16384 .20 1 --conditions 4k 16k 65k --batch-tokens 32768` |
| F172 | `--qk 1.48 --log-scale 16384 .20 1 --conditions swapped --sources book code` |
| F173 | `--qk 1.48 --log-scale 5632 .113 1` |
| F174 | `--qk 1.48 --log-scale 5632 .113 1 --conditions 4k 16k 65k --batch-tokens 32768` |
| F175 | `--qk 1.48 --log-scale 5632 .113 1 --conditions 4k full --sources book code --per-source 8 --batch-tokens 16384 --history-guard 0 --similarity-scale 16 --arm blend_0125 --repeats 3` |
| F176 | `--qk 1.48 --log-scale 5632 .113 1 --conditions swapped --sources book code` |
| F177 | `--qk 1.48 --log-scale 5632 .113 1 --continuous-cache --sources book code --conditions 4k 16k full` |
| F178 | `--qk 1.48 --log-scale 5632 .113 1 --sources agent` |
| F179 | `--qk 1.48 --log-scale 5632 .113 1 --sources agent --conditions 4k 16k 32k full` |
| F180 | `--qk 1.48 --log-scale 5632 .113 1 --sources book` |
| F181 | `--qk 1.48 --log-scale 5632 .113 1 --sources book agent` |
| F182 | `--qk 1.48 --log-scale 5632 .113 1 --sources book agent --conditions 4k 16k 32k full --history-guard 0 --token-losses` |
| F183 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code` |
| F184 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full` |
| F185 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0` |
| F186 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --similarity-scale 16 --token-losses --entropy-coefficient .25` |
| F187 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses` |
| F188 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 16384` |
| F189 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 4096` |
| F190 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --similarity-scale 32` |
| F191 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --similarity-scale 8` |
| F192 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions full --history-guard 0` |
| F193 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr` |
| F194 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --depth-ramp -.08` |
| F195 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --depth-ramp .08` |
| F196 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-h-a-0.npz` |
| F197 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-h-a-128.npz` |
| F198 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-h-a-32.npz` |
| F199 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-h-a-512.npz` |
| F200 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-l-a-128.npz` |
| F201 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-l-a-32.npz` |
| F202 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-l-a-512.npz` |
| F203 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-s-a-0.npz` |
| F204 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-s-a-128.npz` |
| F205 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-s-a-32.npz` |
| F206 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-s-a-512.npz` |
| F207 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --uniform-ramp -.08` |
| F208 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --uniform-ramp .08` |
| F209 | `--qk 1.48 --log-scale 5632 .113 1 --sources code` |
| F210 | `--qk 1.48 --log-scale 5632 .113 1 --sources code --conditions 4k 16k 32k full --history-guard 0 --token-losses` |
| F211 | `--qk 1.48 --log-scale 5632 .113 1 --token-losses --sources book code lookup mrcr` |
| F212 | `--qk 1.48 --log-scale 8192 0.14 1 --batch-tokens 32768` |
| F213 | `--qk 1.66 --log-scale 32768 0.2025 1 --sources book code lookup mrcr` |
| F214 | `--qk 1.66 --log-scale 65536 .1 2` |
| F215 | `--qk 1.66 --log-scale 65536 .20 1` |
| F216 | `--rate .003 --save 0 1 --smoke` |
| F217 | `--rate .003 --save 0 32 128 512` |
| F218 | `--rate .01 --save 0 32 128 512` |
| F219 | `--seed 170 --rows 512` |
| F220 | `--seed 171 --rows 2048` |
| F221 | `--sources agent` |
| F222 | `--sources agent --conditions 4k 16k 32k full` |
| F223 | `--sources book agent` |
| F224 | `--sources book agent --conditions 4k 16k 32k full --history-guard 0 --token-losses` |
| F225 | `--sources book agent --conditions 4k 16k 32k full --token-losses` |
| F226 | `--sources book code --conditions 4k 16k 32k full` |
| F227 | `--sources book code --conditions 4k 16k 32k full --history-guard 0` |
| F228 | `--sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses` |
| F229 | `--sources book code --token-losses` |
| F230 | `--sources book code agent` |
| F231 | `--sources book code lookup mrcr` |
| F232 | `--sources book code lookup mrcr --log-scale 16384 0.2 1` |
| F233 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .2 1` |
| F234 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1` |
| F235 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1 --token-losses` |
| F236 | `--sources book code lookup mrcr --qk 1.48 --log-scale 5632 .113 1` |
| F237 | `--sources book code lookup mrcr --qk 1.48 --log-scale 5632 .113 1 --token-losses` |
| F238 | `--sources book code lookup mrcr --token-losses` |
| F239 | `--sources code --conditions 4k 16k 32k full --history-guard 0 --token-losses` |
| F240 | `--sources code --conditions 4k 16k 32k full --token-losses` |
| F241 | `--token-losses` |
| F242 | `--token-losses --conditions 4k full --sources book code agent` |
| F243 | `--token-losses --conditions 4k full --sources book code agent --batch-tokens 32768` |
| F244 | `--updates 128 --intact-plan slots-d768-u128-a.npz e865366848e0521e2c86aa969a37344c69c9d38b0006a47cd81f3c7242c36b53 --intact-source natural-s171-2048-b.npz b75b3a286f41ff743b01eb3da84944a8ade431617c70041fa41fccb8761b9834` |
| F245 | `--updates 128 --long-weight 4 --long-pool-min 262144` |
| F246 | `--updates 128 --max-pairs 1024` |
| F247 | `--updates 256 --at-update 32 --at-update 128` |

## Training artifacts

| ID | RUN |
| --- | --- |
| K01 | `cg169-d1024-16k-x1-256-f6559370` |
| K02 | `cg169-d1024-16k-x16-256-f49dfb37` |
| K03 | `cg169-d1024-16k-x16-256-growing-20bde503` |
| K04 | `cg169-d1024-16k-x4-256-951ae02a` |
| K05 | `cg169-d1024-262k-x16-254-growing-a6a97892` |
| K06 | `cg169-d1024-262k-x4-254-7e088017` |
| K07 | `cg169-d1024-65k-x1-1024-from128-dd50aa45` |
| K08 | `cg169-d1024-65k-x1-128-de778bdb` |
| K09 | `cg169-d1024-65k-x16-1024-bda4cc68` |
| K10 | `cg169-d1024-65k-x16-1024-growing-5abc5475` |
| K11 | `cg169-d1024-65k-x16-1024-growing-from128-0c8289fc` |
| K12 | `cg169-d1024-65k-x16-128-growing-98f75f67` |
| K13 | `cg169-d1024-65k-x16-1429-from1024-9b5263c5` |
| K14 | `cg169-d1024-65k-x16-1429-growing-from1024-444c3823` |
| K15 | `cg169-d1024-65k-x16-1429-growing-from1024-79fa758e` |
| K16 | `cg169-d1024-65k-x16-512-p256-growing-319fb8f5` |
| K17 | `cg169-d1024-65k-x16-640-p128-growing-693ae728` |
| K18 | `cg169-d1024-65k-x16-768-direct4k-growing-c986e1cf` |
| K19 | `cg169-d1024-65k-x4-1024-4c4963ec` |
| K20 | `cg169-d1024-65k-x4-1024-early-from128-0e73abfd` |
| K21 | `cg169-d1024-65k-x4-1024-from128-024c8e0d` |
| K22 | `cg169-d1024-65k-x4-1024-growing-5c6482fa` |
| K23 | `cg169-d1024-65k-x4-128-54fd1d59` |
| K24 | `cg169-d1024-65k-x4-128-early-8e15024e` |
| K25 | `cg169-d1024-65k-x4-1429-from1024-07280659` |
| K26 | `cg169-d1024-65k-x4-1429-from1024-84038fb2` |
| K27 | `cg169-d1024-65k-x4-1429-growing-from1024-618e7204` |
| K28 | `cg169-d1024-65k-x4-512-p256-202ed4a0` |
| K29 | `cg169-d1024-65k-x4-768-direct4k-a6b153fd` |
| K30 | `cg169-d1536-16k-x1-256-n4cp1-186af3c0` |
| K31 | `cg169-d1536-16k-x16-256-n4cp1-25f40583` |
| K32 | `cg169-d1536-262k-x4-754-6d8e74c6` |
| K33 | `cg169-d1536-65k-x16-1024-n4cp1-from128-4e41a03b` |
| K34 | `cg169-d1536-65k-x16-128-n4cp1-bf01be3f` |
| K35 | `cg169-d1536-65k-x4-1024-n4cp1-from128-21875b89` |
| K36 | `cg169-d1536-65k-x4-128-n4cp1-4cd795a8` |
| K37 | `cg169-d2048-16k-x1-256-gb200-4b5203ca` |
| K38 | `cg169-d2048-16k-x16-2048-growing-gb200-990270aa` |
| K39 | `cg169-d2048-16k-x16-256-gb200-e20d4b0d` |
| K40 | `cg169-d2048-16k-x4-2048-gb200-486cb765` |
| K41 | `cg169-d2048-65k-x16-2048-direct4k-growing-gb200-b696bd7f` |
| K42 | `cg169-d2048-65k-x16-2048-p2048-growing-gb200-from512-6cf90148` |
| K43 | `cg169-d2048-65k-x16-512-p2048-gb200-13e81c70` |
| K44 | `cg169-d2048-65k-x16-512-p2048-growing-gb200-629d81bb` |
| K45 | `cg169-d2048-65k-x4-512-p2048-gb200-3a5e25c1` |
| K46 | `cg169-d2048-65k-x4-512-p2048-growing-gb200-bfcdf408` |
| K47 | `cg169-d512-16k-x1-256-f6559370` |
| K48 | `cg169-d512-16k-x16-256-distant16-3da4ce0c` |
| K49 | `cg169-d512-16k-x16-256-distant4-81f5ab19` |
| K50 | `cg169-d512-16k-x16-256-f49dfb37` |
| K51 | `cg169-d512-16k-x16-256-growing-20bde503` |
| K52 | `cg169-d512-16k-x16-256-growing-54b8d883` |
| K53 | `cg169-d512-16k-x16-256-lr2-31bbe88a` |
| K54 | `cg169-d512-16k-x16-256-replay0p02-3697b212` |
| K55 | `cg169-d512-16k-x4-1153-from256-4824810c` |
| K56 | `cg169-d512-16k-x4-256-50ec29f7` |
| K57 | `cg169-d512-16k-x4-256-951ae02a` |
| K58 | `cg169-d512-16k-x4-256-growing-e2ea021b` |
| K59 | `cg169-d512-16k-x4-256-growing-e47430a8` |
| K60 | `cg169-d512-16k-x4-256-growing-lr0p75-aa6905db` |
| K61 | `cg169-d512-16k-x64-256-9bdbc3d5` |
| K62 | `cg169-d512-262k-x16-33-growing-73bb272f` |
| K63 | `cg169-d512-262k-x4-33-2ebd5969` |
| K64 | `cg169-d512-65k-x1-128-de778bdb` |
| K65 | `cg169-d512-65k-x16-128-0f9db6a4` |
| K66 | `cg169-d512-65k-x16-128-growing-98f75f67` |
| K67 | `cg169-d512-65k-x4-128-54fd1d59` |
| K68 | `cg169-d512-65k-x4-184-p1153-a5c2447e` |
| K69 | `cg169-d512-65k-x4-184-p1153-growing-ed0cdeae` |
| K70 | `cg169-d512-65k-x64-128-98bff48f` |
| K71 | `cg169-d768-16k-x1-256-f6559370` |
| K72 | `cg169-d768-16k-x16-256-f49dfb37` |
| K73 | `cg169-d768-16k-x16-256-growing-20bde503` |
| K74 | `cg169-d768-16k-x4-256-951ae02a` |
| K75 | `cg169-d768-16k-x4-256-growing-e47430a8` |
| K76 | `cg169-d768-262k-x16-95-growing-0beff900` |
| K77 | `cg169-d768-262k-x4-95-73a1bcf6` |
| K78 | `cg169-d768-65k-x1-128-de778bdb` |
| K79 | `cg169-d768-65k-x1-384-from128-77837f35` |
| K80 | `cg169-d768-65k-x16-128-direct4k-growing-distilladaptive-20e2160e` |
| K81 | `cg169-d768-65k-x16-128-direct4k-growing-frozenqb-9a2b82ff` |
| K82 | `cg169-d768-65k-x16-128-growing-98f75f67` |
| K83 | `cg169-d768-65k-x16-128-growing-intact-08130c98` |
| K84 | `cg169-d768-65k-x16-128-growing-natural-3f0d7bcc` |
| K85 | `cg169-d768-65k-x16-128-growing-row-9012cd0f` |
| K86 | `cg169-d768-65k-x16-256-direct4k-growing-adam0p25-1a63a3ba` |
| K87 | `cg169-d768-65k-x16-256-direct4k-growing-bank0p25-8091303d` |
| K88 | `cg169-d768-65k-x16-256-direct4k-growing-bank0p25-adam0p25-9bca3e0c` |
| K89 | `cg169-d768-65k-x16-256-direct4k-growing-lr0p25-28c3d59c` |
| K90 | `cg169-d768-65k-x16-384-76c8b9cb` |
| K91 | `cg169-d768-65k-x16-384-growing-from128-adf862dd` |
| K92 | `cg169-d768-65k-x16-512-p256-growing-069beaa2` |
| K93 | `cg169-d768-65k-x16-534-from384-6a03547f` |
| K94 | `cg169-d768-65k-x16-534-growing-from384-4186e0ed` |
| K95 | `cg169-d768-65k-x16-640-p128-growing-f819934c` |
| K96 | `cg169-d768-65k-x16-768-direct4k-growing-f72c2318` |
| K97 | `cg169-d768-65k-x4-128-54fd1d59` |
| K98 | `cg169-d768-65k-x4-128-early-8e15024e` |
| K99 | `cg169-d768-65k-x4-128-growing-d1f511ff` |
| K100 | `cg169-d768-65k-x4-128-growing-pool262144-16679cbc` |
| K101 | `cg169-d768-65k-x4-128-growing-prefix4-86555cc4` |
| K102 | `cg169-d768-65k-x4-128-growing-row-6c5eb72b` |
| K103 | `cg169-d768-65k-x4-128-growing-tail3-f2831894` |
| K104 | `cg169-d768-65k-x4-384-bd2fc568` |
| K105 | `cg169-d768-65k-x4-384-from128-82189c0f` |
| K106 | `cg169-d768-65k-x4-384-growing-7e3fe02f` |
| K107 | `cg169-d768-65k-x4-384-growing-from128-5e1ee3ab` |
| K108 | `cg169-d768-65k-x4-512-p256-3971053a` |
| K109 | `cg169-d768-65k-x4-534-from384-91165031` |
| K110 | `cg169-d768-65k-x4-534-growing-from384-59d2cffa` |
| K111 | `cg169-d768-65k-x4-768-direct4k-ea09aa31` |

## Training attempts

| Job | Snapshot | Profile | Workers | Size | Flags | Artifact | State |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cg169-tr1024-16-x1-a | train2 | R03 | 4×8 H100, CP1 | d1024 | F56 | K01 | succeeded |
| cg169-tr1024-16-x16-a | train2 | R03 | 4×8 H100, CP1 | d1024 | F61 | K02 | succeeded |
| cg169-tr1024-16-x16-grow-a | train7 | R03 | 4×8 H100, CP1 | d1024 | F64 | K03 | succeeded |
| cg169-tr1024-16-x4-a | train7 | R03 | 4×8 H100, CP1 | d1024 | F70 | K04 | succeeded |
| cg169-tr1024-262-x16-grow-to254-a | train27 | R03 | 2×8 H100, CP8 | d1024 | F76 | K05 | succeeded |
| cg169-tr1024-262-x4-to254-a | train27 | R03 | 2×8 H100, CP8 | d1024 | F77 | K06 | succeeded |
| cg169-tr1024-65-x1-a | train4 | R03 | 1×8 H100, CP1 | d1024 | F99 | K08 | succeeded |
| cg169-tr1024-65-x1-to1024-a | train8 | R09 | 1×8 H100, CP1 | d1024 | F89 | K07 | succeeded |
| cg169-tr1024-65-x16-grow-a | train4 | R03 | 1×8 H100, CP1 | d1024 | F101 | K12 | succeeded |
| cg169-tr1024-65-x16-grow-direct-frozenqb-to128-a | train29 | R03 | 1×8 H100, CP1 | d1024 | F107 | – | running |
| cg169-tr1024-65-x16-grow-direct-to768-a | train23 | R03 | 1×8 H100, CP1 | d1024 | F157 | K18 | succeeded |
| cg169-tr1024-65-x16-grow-p256-to512-a | train22 | R03 | 1×8 H100, CP1 | d1024 | F147 | K16 | succeeded |
| cg169-tr1024-65-x16-grow-parent128-to640-a | train26 | R03 | 1×8 H100, CP1 | d1024 | F156 | K17 | succeeded |
| cg169-tr1024-65-x16-grow-seed169-to1024-a | train17 | R03 | 1×8 H100, CP1 | d1024 | F85 | K10 | succeeded |
| cg169-tr1024-65-x16-grow-seed169-to1429-a | train22 | R03 | 1×8 H100, CP1 | d1024 | F121 | K15 | succeeded |
| cg169-tr1024-65-x16-grow-to1024-a | train8 | R09 | 1×8 H100, CP1 | d1024 | F90 | K11 | succeeded |
| cg169-tr1024-65-x16-grow-to1429-a | train22 | R03 | 1×8 H100, CP1 | d1024 | F124 | K14 | succeeded |
| cg169-tr1024-65-x16-std-to1024-a | train10 | R03 | 1×8 H100, CP1 | d1024 | F84 | K09 | succeeded |
| cg169-tr1024-65-x16-to1429-a | train22 | R03 | 1×8 H100, CP1 | d1024 | F120 | K13 | succeeded |
| cg169-tr1024-65-x4-a | train7 | R03 | 1×8 H100, CP1 | d1024 | F109 | K23 | succeeded |
| cg169-tr1024-65-x4-direct-to768-a | train23 | R03 | 1×8 H100, CP1 | d1024 | F158 | K29 | succeeded |
| cg169-tr1024-65-x4-early-a | train13 | R03 | 1×8 H100, CP1 | d1024 | F110 | K24 | succeeded |
| cg169-tr1024-65-x4-early-to1024-a | train14 | R03 | 1×8 H100, CP1 | d1024 | F86 | K20 | succeeded |
| cg169-tr1024-65-x4-grow-to1024-a | train10 | R03 | 1×8 H100, CP1 | d1024 | F87 | K22 | succeeded |
| cg169-tr1024-65-x4-grow-to1429-a | train22 | R03 | 1×8 H100, CP1 | d1024 | F122 | K27 | succeeded |
| cg169-tr1024-65-x4-p256-to512-a | train22 | R03 | 1×8 H100, CP1 | d1024 | F151 | K28 | succeeded |
| cg169-tr1024-65-x4-seed169-to1024-a | train17 | R03 | 1×8 H100, CP1 | d1024 | F88 | K19 | succeeded |
| cg169-tr1024-65-x4-seed169-to1429-a | train22 | R03 | 1×8 H100, CP1 | d1024 | F123 | K26 | succeeded |
| cg169-tr1024-65-x4-to1024-a | train8 | R09 | 1×8 H100, CP1 | d1024 | F92 | K21 | succeeded |
| cg169-tr1024-65-x4-to1429-a | train22 | R03 | 1×8 H100, CP1 | d1024 | F125 | K25 | succeeded |
| cg169-tr1536-16-x1-a | train2 | R03 | 8×8 H100, CP1 | d1536 | F56 | – | killed |
| cg169-tr1536-16-x1-b | train2 | R07 | 8×8 H100, CP1 | d1536 | F56 | – | killed |
| cg169-tr1536-16-x1-block-a | train7 | R08 | 4×8 H100, CP1 | d1536 | F54 | K30 | succeeded |
| cg169-tr1536-16-x1-c | train6 | R07 | 4×8 H100, CP1 | d1536 | F59 | – | killed |
| cg169-tr1536-16-x1-cp4-a | train7 | R07 | 4×8 H100, CP4 | d1536 | F60 | – | killed |
| cg169-tr1536-16-x1-d | train6 | R06 | 4×8 H100, CP1 | d1536 | F59 | – | killed |
| cg169-tr1536-16-x1-gb-a | train7 | R23 | 8×4 GB200, CP1 | d1536 | F58 | – | killed |
| cg169-tr1536-16-x16-block-a | train7 | R08 | 4×8 H100, CP1 | d1536 | F55 | K31 | succeeded |
| cg169-tr1536-16-x16-gb-a | train7 | R23 | 8×4 GB200, CP1 | d1536 | F63 | – | killed |
| cg169-tr1536-262-x4-to754-a | train27 | R03 | 4×8 H100, CP4 | d1536 | F80 | – | running |
| cg169-tr1536-65-x16-grow-cp2-a | train17 | R08 | 4×8 H100, CP2 | d1536 | F148 | – | killed |
| cg169-tr1536-65-x16-grow-dense-gb-a | train20 | R23 | 4×4 GB200, CP1 | d1536 | F146 | – | killed |
| cg169-tr1536-65-x16-grow-diag-gb-a | train18 | R23 | 4×4 GB200, CP1 | d1536 | F145 | – | killed |
| cg169-tr1536-65-x16-grow-n1-gb-a | train15 | R23 | 2×4 GB200, CP1 | d1536 | F143 | – | killed |
| cg169-tr1536-65-x16-grow-n2-gb-a | train15 | R23 | 4×4 GB200, CP1 | d1536 | F144 | – | killed |
| cg169-tr1536-65-x16-grow-nolt-cp1-a | train15 | R05 | 4×8 H100, CP1 | d1536 | F93 | – | killed |
| cg169-tr1536-65-x16-grow-serial-cp1-b | train15 | R22 | 4×8 H100, CP1 | d1536 | F95 | – | killed |
| cg169-tr1536-65-x16-grow-serial-cp1-c | train15 | R04 | 4×8 H100, CP1 | d1536 | F94 | – | killed |
| cg169-tr1536-65-x16-grow-serial-cp1-n1-a | train15 | R04 | 1×8 H100, CP1 | d1536 | F96 | – | killed |
| cg169-tr1536-65-x16-grow-sync-cp1-a | train15 | R08 | 4×8 H100, CP1 | d1536 | F97 | – | killed |
| cg169-tr1536-65-x16-std-cp1-a | train15 | R08 | 4×8 H100, CP1 | d1536 | F108 | K34 | succeeded |
| cg169-tr1536-65-x16-to1024-sync-cp1-a | train15 | R08 | 4×8 H100, CP1 | d1536 | F91 | – | running |
| cg169-tr1536-65-x4-block-a | train7 | R08 | 4×8 H100, CP4 | d1536 | F109 | – | killed |
| cg169-tr1536-65-x4-cp1-a | train13 | R08 | 4×8 H100, CP1 | d1536 | F118 | – | killed |
| cg169-tr1536-65-x4-sync-cp1-a | train15 | R08 | 4×8 H100, CP1 | d1536 | F98 | K36 | succeeded |
| cg169-tr1536-65-x4-to1024-sync-cp1-a | train15 | R08 | 4×8 H100, CP1 | d1536 | F83 | K35 | succeeded |
| cg169-tr2048-16-x1-gb-a | train7 | R23 | 16×4 GB200, CP1 | d2048 | F57 | K37 | succeeded |
| cg169-tr2048-16-x16-gb-a | train7 | R23 | 16×4 GB200, CP1 | d2048 | F62 | K39 | succeeded |
| cg169-tr2048-16-x16-grow-to2048-gb-a | train8 | R24 | 16×4 GB200, CP1 | d2048 | F52 | K38 | succeeded |
| cg169-tr2048-16-x4-to2048-gb-a | train8 | R24 | 16×4 GB200, CP1 | d2048 | F53 | K40 | succeeded |
| cg169-tr2048-65-x16-grow-direct-to2048-gb-a | train26 | R23 | 16×4 GB200, CP1 | d2048 | F128 | – | running |
| cg169-tr2048-65-x16-grow-to2048-gb-a | train10 | R23 | 16×4 GB200, CP1 | d2048 | F129 | K42 | succeeded |
| cg169-tr2048-65-x16-grow-to512-gb-a | train10 | R23 | 16×4 GB200, CP1 | d2048 | F142 | K44 | succeeded |
| cg169-tr2048-65-x16-to512-gb-a | train10 | R23 | 16×4 GB200, CP1 | d2048 | F141 | K43 | succeeded |
| cg169-tr2048-65-x4-grow-to512-gb-a | train10 | R23 | 16×4 GB200, CP1 | d2048 | F150 | K46 | succeeded |
| cg169-tr2048-65-x4-to512-gb-a | train10 | R23 | 16×4 GB200, CP1 | d2048 | F149 | K45 | succeeded |
| cg169-tr512-16-x1-a | train2 | R03 | 1×8 H100, CP1 | d512 | F56 | K47 | succeeded |
| cg169-tr512-16-x16-a | train2 | R03 | 1×8 H100, CP1 | d512 | F61 | K50 | succeeded |
| cg169-tr512-16-x16-agent-a | train7 | R03 | 1×8 H100, CP1 | d512 | F65 | K52 | succeeded |
| cg169-tr512-16-x16-dist16-a | train5 | R03 | 1×8 H100, CP1 | d512 | F66 | K48 | succeeded |
| cg169-tr512-16-x16-dist4-a | train5 | R03 | 1×8 H100, CP1 | d512 | F67 | K49 | succeeded |
| cg169-tr512-16-x16-grow-a | train4 | R03 | 1×8 H100, CP1 | d512 | F64 | K51 | succeeded |
| cg169-tr512-16-x16-lr2-a | train10 | R03 | 1×8 H100, CP1 | d512 | F68 | K53 | succeeded |
| cg169-tr512-16-x16-replay-a | train11 | R03 | 1×8 H100, CP1 | d512 | F69 | K54 | succeeded |
| cg169-tr512-16-x4-a | train4 | R03 | 1×8 H100, CP1 | d512 | F70 | K57 | succeeded |
| cg169-tr512-16-x4-grow-a | train17 | R03 | 1×8 H100, CP1 | d512 | F71 | K59 | succeeded |
| cg169-tr512-16-x4-grow-lr75-s169-a | train17 | R03 | 1×8 H100, CP1 | d512 | F72 | – | failed |
| cg169-tr512-16-x4-grow-s169-a | train17 | R03 | 1×8 H100, CP1 | d512 | F74 | K58 | succeeded |
| cg169-tr512-16-x4-std-s169-a | train17 | R03 | 1×8 H100, CP1 | d512 | F73 | K56 | succeeded |
| cg169-tr512-16-x4-to1153-a | train13 | R03 | 1×8 H100, CP1 | d512 | F51 | K55 | succeeded |
| cg169-tr512-16-x64-a | train4 | R03 | 1×8 H100, CP1 | d512 | F75 | K61 | succeeded |
| cg169-tr512-262-x16-grow-to33-a | train27 | R03 | 1×8 H100, CP4 | d512 | F78 | K62 | succeeded |
| cg169-tr512-262-x4-to33-a | train27 | R03 | 1×8 H100, CP4 | d512 | F79 | K63 | succeeded |
| cg169-tr512-65-x1-a | train2 | R03 | 1×8 H100, CP1 | d512 | F99 | K64 | succeeded |
| cg169-tr512-65-x16-a | train2 | R03 | 1×8 H100, CP1 | d512 | F100 | K65 | succeeded |
| cg169-tr512-65-x16-grow-a | train4 | R03 | 1×8 H100, CP1 | d512 | F101 | K66 | succeeded |
| cg169-tr512-65-x4-a | train4 | R03 | 1×8 H100, CP1 | d512 | F109 | K67 | succeeded |
| cg169-tr512-65-x4-full-a | train14 | R03 | 1×8 H100, CP1 | d512 | F126 | K68 | succeeded |
| cg169-tr512-65-x4-grow-full-a | train14 | R03 | 1×8 H100, CP1 | d512 | F127 | K69 | succeeded |
| cg169-tr512-65-x64-a | train4 | R03 | 1×8 H100, CP1 | d512 | F119 | K70 | succeeded |
| cg169-tr512-base-a | train1 | R02 | 1×8 H100, CP1 | d512 | F247 | – | failed |
| cg169-tr768-16-x1-a | train2 | R03 | 2×8 H100, CP1 | d768 | F56 | K71 | succeeded |
| cg169-tr768-16-x16-a | train2 | R03 | 2×8 H100, CP1 | d768 | F61 | K72 | succeeded |
| cg169-tr768-16-x16-grow-a | train7 | R03 | 2×8 H100, CP1 | d768 | F64 | K73 | succeeded |
| cg169-tr768-16-x4-a | train7 | R03 | 2×8 H100, CP1 | d768 | F70 | K74 | succeeded |
| cg169-tr768-16-x4-grow-a | train17 | R03 | 2×8 H100, CP1 | d768 | F71 | K75 | succeeded |
| cg169-tr768-262-x16-grow-to95-a | train27 | R03 | 2×8 H100, CP8 | d768 | F81 | K76 | succeeded |
| cg169-tr768-262-x4-to95-a | train27 | R03 | 2×8 H100, CP8 | d768 | F82 | K77 | succeeded |
| cg169-tr768-65-x1-a | train4 | R03 | 1×8 H100, CP1 | d768 | F99 | K78 | succeeded |
| cg169-tr768-65-x1-to384-a | train8 | R03 | 1×8 H100, CP1 | d768 | F137 | K79 | succeeded |
| cg169-tr768-65-x16-grow-a | train4 | R03 | 1×8 H100, CP1 | d768 | F101 | K82 | succeeded |
| cg169-tr768-65-x16-grow-direct-adam-to256-a | train25 | R03 | 1×8 H100, CP1 | d768 | F130 | K86 | succeeded |
| cg169-tr768-65-x16-grow-direct-all-to256-a | train25 | R03 | 1×8 H100, CP1 | d768 | F133 | K89 | succeeded |
| cg169-tr768-65-x16-grow-direct-bank-to256-a | train25 | R03 | 1×8 H100, CP1 | d768 | F131 | K87 | succeeded |
| cg169-tr768-65-x16-grow-direct-both-to256-a | train25 | R03 | 1×8 H100, CP1 | d768 | F132 | K88 | succeeded |
| cg169-tr768-65-x16-grow-direct-dadaptive-to128-a | train30 | R03 | 1×8 H100, CP1 | d768 | F105 | – | running |
| cg169-tr768-65-x16-grow-direct-dce-to128-a | train30 | R03 | 1×8 H100, CP1 | d768 | F106 | – | running |
| cg169-tr768-65-x16-grow-direct-frozenqb-to128-a | train29 | R03 | 1×8 H100, CP1 | d768 | F107 | K81 | succeeded |
| cg169-tr768-65-x16-grow-direct-to768-a | train23 | R03 | 1×8 H100, CP1 | d768 | F157 | K96 | succeeded |
| cg169-tr768-65-x16-grow-intact-u128-a | intact4 | R03 | 1×8 H100, CP1 | d768 | F103 | K83 | succeeded |
| cg169-tr768-65-x16-grow-natural-u128-a | intact4 | R03 | 1×8 H100, CP1 | d768 | F104 | K84 | succeeded |
| cg169-tr768-65-x16-grow-p256-to512-a | train22 | R03 | 1×8 H100, CP1 | d768 | F147 | K92 | succeeded |
| cg169-tr768-65-x16-grow-parent128-to640-a | train26 | R03 | 1×8 H100, CP1 | d768 | F156 | K95 | succeeded |
| cg169-tr768-65-x16-grow-row-a | train21 | R03 | 1×8 H100, CP1 | d768 | F102 | K85 | succeeded |
| cg169-tr768-65-x16-grow-to384-a | train8 | R03 | 1×8 H100, CP1 | d768 | F138 | K91 | succeeded |
| cg169-tr768-65-x16-grow-to534-a | train22 | R03 | 1×8 H100, CP1 | d768 | F153 | K94 | succeeded |
| cg169-tr768-65-x16-to384-a | train10 | R03 | 1×8 H100, CP1 | d768 | F134 | K90 | succeeded |
| cg169-tr768-65-x16-to534-a | train22 | R03 | 1×8 H100, CP1 | d768 | F152 | K93 | succeeded |
| cg169-tr768-65-x4-a | train7 | R03 | 1×8 H100, CP1 | d768 | F109 | K97 | succeeded |
| cg169-tr768-65-x4-direct-to768-a | train23 | R03 | 1×8 H100, CP1 | d768 | F158 | K111 | succeeded |
| cg169-tr768-65-x4-early-a | train13 | R03 | 1×8 H100, CP1 | d768 | F110 | K98 | succeeded |
| cg169-tr768-65-x4-grow-a | train7 | R03 | 1×8 H100, CP1 | d768 | F111 | K99 | succeeded |
| cg169-tr768-65-x4-grow-pool262144-a | train16 | R03 | 1×8 H100, CP1 | d768 | F113 | K100 | succeeded |
| cg169-tr768-65-x4-grow-prefix4-a | train24 | R03 | 1×8 H100, CP1 | d768 | F114 | K101 | succeeded |
| cg169-tr768-65-x4-grow-row-a | train21 | R03 | 1×8 H100, CP1 | d768 | F112 | K102 | succeeded |
| cg169-tr768-65-x4-grow-seed169-a | train12 | R03 | 1×8 H100, CP1 | d768 | F136 | K106 | succeeded |
| cg169-tr768-65-x4-grow-tail3-a | train12 | R03 | 1×8 H100, CP1 | d768 | F116 | K103 | succeeded |
| cg169-tr768-65-x4-grow-to384-a | train10 | R03 | 1×8 H100, CP1 | d768 | F140 | K107 | succeeded |
| cg169-tr768-65-x4-grow-to534-a | train22 | R03 | 1×8 H100, CP1 | d768 | F154 | K110 | succeeded |
| cg169-tr768-65-x4-p256-to512-a | train22 | R03 | 1×8 H100, CP1 | d768 | F151 | K108 | succeeded |
| cg169-tr768-65-x4-seed169-a | train12 | R03 | 1×8 H100, CP1 | d768 | F135 | K104 | succeeded |
| cg169-tr768-65-x4-to384-a | train8 | R03 | 1×8 H100, CP1 | d768 | F139 | K105 | succeeded |
| cg169-tr768-65-x4-to534-a | train22 | R03 | 1×8 H100, CP1 | d768 | F155 | K109 | succeeded |

## Attention fits

| Job | Snapshot | Profile | Cmd | Size | Flags | K/STEP | State |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cg169-ga-fit-d768-high-a | adapter4 | R16 | GT | d768 | F218 | K96/11548 | succeeded |
| cg169-ga-fit-d768-low-a | adapter4 | R16 | GT | d768 | F217 | K96/11548 | succeeded |
| cg169-ga-fit-d768-smoke-a | adapter4 | R16 | GT | d768 | F216 | K96/11548 | succeeded |
| cg169-qa-fit-d768-h-a | adapter2 | R19 | F | d768 | F29 | K99/14897 | succeeded |
| cg169-qa-fit-d768-l-a | adapter2 | R19 | F | d768 | F28 | K99/14897 | succeeded |
| cg169-qa-fit-d768-s-a | adapter2 | R19 | F | d768 | F30 | K99/14897 | succeeded |

## CPU checks

| Job | Snapshot | Profile | Cmd | Size | Flags | State |
| --- | --- | --- | --- | --- | --- | --- |
| cg169-audit-pool-d768-a | train17 | R01 | P | d768 | F245 | succeeded |
| cg169-audit-prefix-d768-f4-a | train24 | R10 | A | d768 | F115 | succeeded |
| cg169-audit-tail-d768-a | train12 | R10 | A | d768 | F117 | succeeded |
| cg169-icheck-d768-u128-a | intact4 | R01 | I | d768 | F244 | succeeded |
| cg169-natural-s171-2048-a | intact1 | R01 | N | - | F220 | failed |
| cg169-natural-s171-2048-b | intact2 | R01 | N | - | F220 | succeeded |
| cg169-qa-rows-s170-a | adapter1 | R01 | R | d768 | F219 | succeeded |
| cg169-slots-d768-u128-a | intact3 | R01 | H | d768 | F246 | succeeded |

## Evaluation attempts

| Job | Snapshot | Profile | Cmd | Panel | Size | Stage | Flags | K/STEP | State |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cg169-agdev-d1024-65x16gr-u1024-a | eval12 | R15 | G | D04 | d1024 | ctx65k | F174 | K11/40536 | succeeded |
| cg169-agdev-d1024-65x16gr-u128-a | eval12 | R15 | G | D04 | d1024 | ctx65k | F174 | K12/39640 | succeeded |
| cg169-agdev-d1024-65x16gr-u256-a | eval12 | R15 | G | D04 | d1024 | ctx65k | F174 | K11/39768 | succeeded |
| cg169-agdev-d1024-65x16gr-u512-a | eval12 | R15 | G | D04 | d1024 | ctx65k | F174 | K11/40024 | succeeded |
| cg169-agdev-d1024-65x16gsr-u1024-a | eval12 | R15 | G | D04 | d1024 | ctx65k | F174 | K10/40536 | succeeded |
| cg169-agdev-d1024-65x16gsr-u1429-a | eval12 | R15 | G | D04 | d1024 | ctx65k | F174 | K15/40941 | succeeded |
| cg169-agdev-d1024-65x4-u1024-a | eval12 | R15 | G | D04 | d1024 | ctx65k | F15 | K21/40536 | succeeded |
| cg169-agdev-d1024-65x4-u128-a | eval12 | R15 | G | D04 | d1024 | ctx65k | F15 | K23/39640 | succeeded |
| cg169-agdev-d1024-65x4-u256-a | eval12 | R15 | G | D04 | d1024 | ctx65k | F15 | K21/39768 | succeeded |
| cg169-agdev-d1024-65x4-u512-a | eval12 | R15 | G | D04 | d1024 | ctx65k | F15 | K21/40024 | succeeded |
| cg169-agdev-d1024-65x4s-u1024-a | eval12 | R15 | G | D04 | d1024 | ctx65k | F15 | K19/40536 | succeeded |
| cg169-agdev-d1024-65x4s-u1429-a | eval12 | R15 | G | D04 | d1024 | ctx65k | F15 | K26/40941 | succeeded |
| cg169-agdev-d2048-16x16g-u2048-a | eval12 | R12 | G | D04 | d2048 | ctx16k | F161 | K38/222836 | succeeded |
| cg169-agdev-d2048-16x4-u2048-a | eval12 | R12 | G | D04 | d2048 | ctx16k | F14 | K40/222836 | succeeded |
| cg169-agdev-d2048-65x16gd4k-u1024-a | eval12 | R12 | G | D04 | d2048 | ctx65k | F171 | K41/221812 | succeeded |
| cg169-agdev-d2048-65x16gd4k-u128-a | eval12 | R12 | G | D04 | d2048 | ctx65k | F171 | K41/220916 | succeeded |
| cg169-agdev-d2048-65x16gd4k-u256-a | eval12 | R12 | G | D04 | d2048 | ctx65k | F171 | K41/221044 | succeeded |
| cg169-agdev-d2048-65x16gd4k-u512-a | eval12 | R12 | G | D04 | d2048 | ctx65k | F171 | K41/221300 | succeeded |
| cg169-agdev-d2048-65x16gr-u1024-a | eval12 | R12 | G | D04 | d2048 | ctx65k | F174 | K42/223860 | succeeded |
| cg169-agdev-d2048-65x16gr-u128-a | eval12 | R12 | G | D04 | d2048 | ctx65k | F174 | K44/222964 | succeeded |
| cg169-agdev-d2048-65x16gr-u2048-a | eval12 | R12 | G | D04 | d2048 | ctx65k | F174 | K42/224884 | succeeded |
| cg169-agdev-d2048-65x16gr-u256-a | eval12 | R12 | G | D04 | d2048 | ctx65k | F174 | K44/223092 | succeeded |
| cg169-agdev-d2048-65x16gr-u512-a | eval12 | R12 | G | D04 | d2048 | ctx65k | F174 | K44/223348 | succeeded |
| cg169-agdev-d2048-65x4-u128-a | eval12 | R12 | G | D04 | d2048 | ctx65k | F15 | K45/222964 | succeeded |
| cg169-agdev-d2048-65x4-u256-a | eval12 | R12 | G | D04 | d2048 | ctx65k | F15 | K45/223092 | succeeded |
| cg169-agdev-d2048-65x4-u512-a | eval12 | R12 | G | D04 | d2048 | ctx65k | F15 | K45/223348 | succeeded |
| cg169-agdev-d768-65x16gr-u128-a | eval12 | R17 | G | D04 | d768 | ctx65k | F174 | K82/14897 | succeeded |
| cg169-agdev-d768-65x16gr-u256-a | eval12 | R17 | G | D04 | d768 | ctx65k | F174 | K91/15025 | succeeded |
| cg169-agdev-d768-65x16gr-u512-a | eval12 | R17 | G | D04 | d768 | ctx65k | F174 | K94/15281 | succeeded |
| cg169-agdev-d768-65x4-u128-a | eval12 | R17 | G | D04 | d768 | ctx65k | F15 | K97/14897 | succeeded |
| cg169-agdev-d768-65x4-u256-a | eval12 | R17 | G | D04 | d768 | ctx65k | F15 | K105/15025 | succeeded |
| cg169-agdev-d768-65x4-u512-a | eval12 | R17 | G | D04 | d768 | ctx65k | F15 | K109/15281 | succeeded |
| cg169-agdev-q2b-a | eval12 | R18 | G | D04 | 2B | qwen | F15 | – | succeeded |
| cg169-agdev-q35-a | eval12 | R11 | G | D04 | 35B-A3B | qwen | F15 | – | succeeded |
| cg169-b262-d1024-262-a | eval11 | R19 | M | D09 | d1024 | ctx262k | – | – | succeeded |
| cg169-b262-d1024-262x16g-u128-a | eval11 | R19 | M | D09 | d1024 | ctx262k | F215 | K05/41069 | succeeded |
| cg169-b262-d1024-262x16g-u16-a | eval11 | R19 | M | D09 | d1024 | ctx262k | F215 | K05/40957 | succeeded |
| cg169-b262-d1024-262x16g-u254-a | eval11 | R19 | M | D09 | d1024 | ctx262k | F215 | K05/41195 | succeeded |
| cg169-b262-d1024-262x16g-u32-a | eval11 | R19 | M | D09 | d1024 | ctx262k | F215 | K05/40973 | succeeded |
| cg169-b262-d1024-262x16g-u4-a | eval11 | R19 | M | D09 | d1024 | ctx262k | F215 | K05/40945 | succeeded |
| cg169-b262-d1024-262x16g-u64-a | eval11 | R19 | M | D09 | d1024 | ctx262k | F215 | K05/41005 | succeeded |
| cg169-b262-d1024-262x16g-u8-a | eval11 | R19 | M | D09 | d1024 | ctx262k | F215 | K05/40949 | succeeded |
| cg169-b262-d1024-262x4-u128-a | eval11 | R19 | M | D09 | d1024 | ctx262k | – | K06/41069 | succeeded |
| cg169-b262-d1024-262x4-u16-a | eval11 | R19 | M | D09 | d1024 | ctx262k | – | K06/40957 | succeeded |
| cg169-b262-d1024-262x4-u254-a | eval11 | R19 | M | D09 | d1024 | ctx262k | – | K06/41195 | succeeded |
| cg169-b262-d1024-262x4-u32-a | eval11 | R19 | M | D09 | d1024 | ctx262k | – | K06/40973 | succeeded |
| cg169-b262-d1024-262x4-u4-a | eval11 | R19 | M | D09 | d1024 | ctx262k | – | K06/40945 | succeeded |
| cg169-b262-d1024-262x4-u64-a | eval11 | R19 | M | D09 | d1024 | ctx262k | – | K06/41005 | succeeded |
| cg169-b262-d1024-262x4-u8-a | eval11 | R19 | M | D09 | d1024 | ctx262k | – | K06/40949 | succeeded |
| cg169-b262-d1024-65-a | eval11 | R19 | M | D09 | d1024 | ctx65k | – | – | succeeded |
| cg169-b262-d1024-65l200-a | eval11 | R19 | M | D09 | d1024 | ctx65k | F215 | – | succeeded |
| cg169-b262-d1024-65pub-a | eval11 | R19 | M | D09 | d1024 | ctx65k | F214 | – | succeeded |
| cg169-b262-d1024-65x16g-u1429-a | eval11 | R16 | M | D09 | d1024 | ctx65k | F170 | K15/40941 | succeeded |
| cg169-b262-d1024-65x4-u1429-a | eval11 | R16 | M | D09 | d1024 | ctx65k | – | K26/40941 | succeeded |
| cg169-b262-d1024-65x4l-u1429-a | eval11 | R16 | M | D09 | d1024 | ctx65k | F48 | K26/40941 | succeeded |
| cg169-b262-d1536-262-a | eval8 | R16 | M | D09 | d1536 | ctx262k | – | – | succeeded |
| cg169-b262-d1536-262x4-u128-a | eval11 | R16 | M | D09 | d1536 | ctx262k | – | K32/121759 | succeeded |
| cg169-b262-d1536-262x4-u16-a | eval11 | R16 | M | D09 | d1536 | ctx262k | – | K32/121647 | succeeded |
| cg169-b262-d1536-262x4-u256-a | eval11 | R16 | M | D09 | d1536 | ctx262k | – | K32/121887 | running |
| cg169-b262-d1536-262x4-u32-a | eval11 | R16 | M | D09 | d1536 | ctx262k | – | K32/121663 | succeeded |
| cg169-b262-d1536-262x4-u4-a | eval11 | R16 | M | D09 | d1536 | ctx262k | – | K32/121635 | succeeded |
| cg169-b262-d1536-262x4-u64-a | eval11 | R16 | M | D09 | d1536 | ctx262k | – | K32/121695 | succeeded |
| cg169-b262-d1536-262x4-u8-a | eval11 | R16 | M | D09 | d1536 | ctx262k | – | K32/121639 | succeeded |
| cg169-b262-d1536-65-a | eval8 | R16 | M | D09 | d1536 | ctx65k | – | – | succeeded |
| cg169-b262-d1536-65l200-a | eval8 | R16 | M | D09 | d1536 | ctx65k | F48 | – | succeeded |
| cg169-b262-d1536-65pub-a | eval11 | R16 | M | D09 | d1536 | ctx65k | F214 | – | succeeded |
| cg169-b262-d2048-65ih-a | eval11 | R13 | M | D09 | d2048 | ctx262k | F170 | K42/224884 | succeeded |
| cg169-b262-d2048-65l200-a | eval11 | R13 | M | D09 | d2048 | ctx262k | F215 | K42/224884 | succeeded |
| cg169-b262-d2048-65pub-a | eval11 | R13 | M | D09 | d2048 | ctx262k | F214 | K42/224884 | succeeded |
| cg169-b262-d2048-65x16g-u512-a | eval11 | R13 | M | D09 | d2048 | ctx65k | F170 | K44/223348 | succeeded |
| cg169-b262-d2048-65x4-u512-a | eval11 | R13 | M | D09 | d2048 | ctx65k | – | K45/223348 | succeeded |
| cg169-b262-d2048-65x4l-u512-a | eval11 | R13 | M | D09 | d2048 | ctx65k | F48 | K45/223348 | succeeded |
| cg169-b262-d512-262-a | eval11 | R19 | M | D09 | d512 | ctx262k | – | – | succeeded |
| cg169-b262-d512-262x16g-u16-a | eval11 | R19 | M | D09 | d512 | ctx262k | F215 | K62/5283 | succeeded |
| cg169-b262-d512-262x16g-u32-a | eval11 | R19 | M | D09 | d512 | ctx262k | F215 | K62/5299 | succeeded |
| cg169-b262-d512-262x16g-u33-a | eval11 | R19 | M | D09 | d512 | ctx262k | F215 | K62/5300 | succeeded |
| cg169-b262-d512-262x16g-u4-a | eval11 | R19 | M | D09 | d512 | ctx262k | F215 | K62/5271 | succeeded |
| cg169-b262-d512-262x16g-u8-a | eval11 | R19 | M | D09 | d512 | ctx262k | F215 | K62/5275 | succeeded |
| cg169-b262-d512-262x4-u16-a | eval11 | R19 | M | D09 | d512 | ctx262k | – | K63/5283 | succeeded |
| cg169-b262-d512-262x4-u32-a | eval11 | R19 | M | D09 | d512 | ctx262k | – | K63/5299 | succeeded |
| cg169-b262-d512-262x4-u33-a | eval11 | R19 | M | D09 | d512 | ctx262k | – | K63/5300 | succeeded |
| cg169-b262-d512-262x4-u4-a | eval11 | R19 | M | D09 | d512 | ctx262k | – | K63/5271 | succeeded |
| cg169-b262-d512-262x4-u8-a | eval11 | R19 | M | D09 | d512 | ctx262k | – | K63/5275 | succeeded |
| cg169-b262-d512-65-a | eval11 | R19 | M | D09 | d512 | ctx65k | – | – | succeeded |
| cg169-b262-d512-65l200-a | eval11 | R19 | M | D09 | d512 | ctx65k | F215 | – | succeeded |
| cg169-b262-d512-65pub-a | eval11 | R19 | M | D09 | d512 | ctx65k | F214 | – | succeeded |
| cg169-b262-d768-262-a | eval11 | R19 | M | D09 | d768 | ctx262k | – | – | succeeded |
| cg169-b262-d768-262x16g-u16-a | eval11 | R19 | M | D09 | d768 | ctx262k | F215 | K76/15319 | succeeded |
| cg169-b262-d768-262x16g-u32-a | eval11 | R19 | M | D09 | d768 | ctx262k | F215 | K76/15335 | succeeded |
| cg169-b262-d768-262x16g-u4-a | eval11 | R19 | M | D09 | d768 | ctx262k | F215 | K76/15307 | succeeded |
| cg169-b262-d768-262x16g-u64-a | eval11 | R19 | M | D09 | d768 | ctx262k | F215 | K76/15367 | succeeded |
| cg169-b262-d768-262x16g-u8-a | eval11 | R19 | M | D09 | d768 | ctx262k | F215 | K76/15311 | succeeded |
| cg169-b262-d768-262x16g-u95-a | eval11 | R19 | M | D09 | d768 | ctx262k | F215 | K76/15398 | succeeded |
| cg169-b262-d768-262x4-u16-a | eval11 | R19 | M | D09 | d768 | ctx262k | – | K77/15319 | succeeded |
| cg169-b262-d768-262x4-u32-a | eval11 | R19 | M | D09 | d768 | ctx262k | – | K77/15335 | succeeded |
| cg169-b262-d768-262x4-u4-a | eval11 | R19 | M | D09 | d768 | ctx262k | – | K77/15307 | succeeded |
| cg169-b262-d768-262x4-u64-a | eval11 | R19 | M | D09 | d768 | ctx262k | – | K77/15367 | succeeded |
| cg169-b262-d768-262x4-u8-a | eval11 | R19 | M | D09 | d768 | ctx262k | – | K77/15311 | succeeded |
| cg169-b262-d768-262x4-u95-a | eval11 | R19 | M | D09 | d768 | ctx262k | – | K77/15398 | succeeded |
| cg169-b262-d768-65-a | eval11 | R19 | M | D09 | d768 | ctx65k | – | – | succeeded |
| cg169-b262-d768-65l200-a | eval11 | R19 | M | D09 | d768 | ctx65k | F215 | – | succeeded |
| cg169-b262-d768-65pub-a | eval11 | R19 | M | D09 | d768 | ctx65k | F214 | – | succeeded |
| cg169-bias65-d1024-65x16gr-u1024-a | bias1 | R19 | B | D02 | d1024 | ctx65k | F184 | K11/40536 | succeeded |
| cg169-bias65-d2048-65x16gr-u512-a | bias1 | R13 | B | D02 | d2048 | ctx65k | F184 | K44/223348 | succeeded |
| cg169-bias65-d2048-65x4-u512-a | bias1 | R13 | B | D02 | d2048 | ctx65k | F226 | K45/223348 | succeeded |
| cg169-bias65-d768-65x4gr-u128-a | bias1 | R19 | B | D02 | d768 | ctx65k | F184 | K99/14897 | succeeded |
| cg169-biasa65-d2048-65x16gr-u512-a | bias1 | R13 | B | D03 | d2048 | ctx65k | F179 | K44/223348 | succeeded |
| cg169-biasa65-d2048-65x4-u512-a | bias1 | R13 | B | D03 | d2048 | ctx65k | F222 | K45/223348 | succeeded |
| cg169-c16-d1536-16-a | eval8 | R16 | C | D05 | d1536 | ctx16k | – | – | succeeded |
| cg169-c16-d1536-262-a | eval8 | R16 | C | D05 | d1536 | ctx262k | – | – | succeeded |
| cg169-c16-d1536-4-a | eval8 | R16 | C | D05 | d1536 | ctx4k | – | – | succeeded |
| cg169-c16-d1536-65-a | eval8 | R16 | C | D05 | d1536 | ctx65k | – | – | succeeded |
| cg169-c16-q08-a | eval8 | R20 | C | D05 | 0.8B | qwen | – | – | succeeded |
| cg169-c16-q2b-a | eval8 | R20 | C | D05 | 2B | qwen | – | – | succeeded |
| cg169-c65-d1536-16-a | eval8 | R16 | C | D06 | d1536 | ctx16k | – | – | succeeded |
| cg169-c65-d1536-16l200-a | eval8 | R16 | C | D06 | d1536 | ctx16k | F39 | – | succeeded |
| cg169-c65-d1536-262-a | eval8 | R16 | C | D06 | d1536 | ctx262k | – | – | succeeded |
| cg169-c65-d1536-65-a | eval8 | R16 | C | D06 | d1536 | ctx65k | – | – | succeeded |
| cg169-c65-q08-a | eval8 | R20 | C | D06 | 0.8B | qwen | – | – | succeeded |
| cg169-c65-q2b-a | eval8 | R20 | C | D06 | 2B | qwen | – | – | succeeded |
| cg169-cache65-d1024-65x16gr-u1024-a | cache3 | R19 | M | D02 | d1024 | ctx65k | F177 | K11/40536 | succeeded |
| cg169-cache65-d1024-65x4-u1024-a | cache3 | R19 | M | D02 | d1024 | ctx65k | F23 | K21/40536 | succeeded |
| cg169-cache65-d2048-65x16gr-u512-a | cache3 | R13 | M | D02 | d2048 | ctx65k | F177 | K44/223348 | succeeded |
| cg169-cache65-d2048-65x4-u512-a | cache3 | R13 | M | D02 | d2048 | ctx65k | F23 | K45/223348 | succeeded |
| cg169-cache65-d768-65x4gr-u128-a | cache1 | R19 | M | D02 | d768 | ctx65k | F177 | K99/14897 | failed |
| cg169-cache65-d768-65x4gr-u128-b | cache2 | R19 | M | D02 | d768 | ctx65k | F177 | K99/14897 | failed |
| cg169-cache65-d768-65x4gr-u128-c | cache3 | R19 | M | D02 | d768 | ctx65k | F177 | K99/14897 | succeeded |
| cg169-checkbias65-d1024-65x16gr-u1024-a | bias2 | R19 | V | D02 | d1024 | ctx65k | F183 | K11/40536 | succeeded |
| cg169-checkbias65-d2048-65x16gr-u512-a | bias2 | R13 | V | D02 | d2048 | ctx65k | F183 | K44/223348 | succeeded |
| cg169-checkbias65-d768-65x4gr-u128-a | bias2 | R19 | V | D02 | d768 | ctx65k | F183 | K99/14897 | succeeded |
| cg169-checkbiasc65-d1024-65x16gr-u1024-fg0 | bias6 | R19 | Y | D02 | d1024 | ctx65k | F192 | K11/40536 | succeeded |
| cg169-checkbiasc65-d2048-65x16gr-u512-fg0 | bias6 | R13 | Y | D02 | d2048 | ctx65k | F192 | K44/223348 | succeeded |
| cg169-checkbiasc65-d2048-65x16gr-u512-g0 | bias5 | R13 | Y | D02 | d2048 | ctx65k | F192 | K44/223348 | succeeded |
| cg169-checkbiasc65-d768-65x4gr-u128-fg0 | bias6 | R19 | Y | D02 | d768 | ctx65k | F192 | K99/14897 | succeeded |
| cg169-checkbiasc65-d768-65x4gr-u128-g0 | bias5 | R19 | Y | D02 | d768 | ctx65k | F192 | K99/14897 | failed |
| cg169-checkcache-d2048-16gr-u512-a | cache4 | R13 | K | D02 | d2048 | ctx65k | F183 | K44/223348 | succeeded |
| cg169-checkcache-d768-4gr-u128-a | cache4 | R19 | K | D02 | d768 | ctx65k | F183 | K99/14897 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-a | bias3 | R19 | D | D02 | d1024 | ctx65k | F184 | K11/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-fg0 | bias6 | R19 | D | D02 | d1024 | ctx65k | F185 | K11/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-g0 | bias4 | R19 | D | D02 | d1024 | ctx65k | F185 | K11/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-g4 | bias4 | R19 | D | D02 | d1024 | ctx65k | F189 | K11/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-t32 | bias4 | R19 | D | D02 | d1024 | ctx65k | F190 | K11/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-t8 | bias4 | R19 | D | D02 | d1024 | ctx65k | F191 | K11/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-tok | bias7 | R19 | D | D02 | d1024 | ctx65k | F187 | K11/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u128-tok | bias7 | R19 | D | D02 | d1024 | ctx65k | F187 | K12/39640 | succeeded |
| cg169-cond65-d1024-65x16gr-u256-tok | bias7 | R19 | D | D02 | d1024 | ctx65k | F187 | K11/39768 | succeeded |
| cg169-cond65-d1024-65x16gr-u512-tok | bias7 | R19 | D | D02 | d1024 | ctx65k | F187 | K11/40024 | succeeded |
| cg169-cond65-d1024-65x16gsr-u1429-tok | bias6 | R19 | D | D02 | d1024 | ctx65k | F187 | K15/40941 | succeeded |
| cg169-cond65-d1024-65x4s-u1429-tok | bias7 | R19 | D | D02 | d1024 | ctx65k | F228 | K26/40941 | succeeded |
| cg169-cond65-d2048-65x16gr-u1024-tok | bias7 | R13 | D | D02 | d2048 | ctx65k | F187 | K42/223860 | succeeded |
| cg169-cond65-d2048-65x16gr-u128-tok | bias7 | R13 | D | D02 | d2048 | ctx65k | F187 | K44/222964 | succeeded |
| cg169-cond65-d2048-65x16gr-u2048-tok | bias7 | R13 | D | D02 | d2048 | ctx65k | F187 | K42/224884 | succeeded |
| cg169-cond65-d2048-65x16gr-u256-tok | bias7 | R13 | D | D02 | d2048 | ctx65k | F187 | K44/223092 | succeeded |
| cg169-cond65-d2048-65x16gr-u512-a | bias4 | R13 | D | D02 | d2048 | ctx65k | F184 | K44/223348 | succeeded |
| cg169-cond65-d2048-65x16gr-u512-fg0 | bias6 | R13 | D | D02 | d2048 | ctx65k | F185 | K44/223348 | succeeded |
| cg169-cond65-d2048-65x16gr-u512-g0 | bias4 | R13 | D | D02 | d2048 | ctx65k | F185 | K44/223348 | succeeded |
| cg169-cond65-d2048-65x16gr-u512-tok | bias6 | R13 | D | D02 | d2048 | ctx65k | F187 | K44/223348 | succeeded |
| cg169-cond65-d2048-65x4-u512-a | bias4 | R13 | D | D02 | d2048 | ctx65k | F226 | K45/223348 | succeeded |
| cg169-cond65-d2048-65x4-u512-fg0 | bias6 | R13 | D | D02 | d2048 | ctx65k | F227 | K45/223348 | succeeded |
| cg169-cond65-d2048-65x4-u512-g0 | bias4 | R13 | D | D02 | d2048 | ctx65k | F227 | K45/223348 | succeeded |
| cg169-cond65-d2048-65x4-u512-tok | bias6 | R13 | D | D02 | d2048 | ctx65k | F228 | K45/223348 | succeeded |
| cg169-cond65-d768-65x16gr-u128-tok | bias7 | R19 | D | D02 | d768 | ctx65k | F187 | K82/14897 | succeeded |
| cg169-cond65-d768-65x16gr-u256-tok | bias7 | R19 | D | D02 | d768 | ctx65k | F187 | K91/15025 | succeeded |
| cg169-cond65-d768-65x16gr-u512-ent25 | bias9 | R19 | D | D02 | d768 | ctx65k | F186 | K94/15281 | succeeded |
| cg169-cond65-d768-65x16gr-u512-tok | bias7 | R19 | D | D02 | d768 | ctx65k | F187 | K94/15281 | succeeded |
| cg169-cond65-d768-65x16gr-u534-tok | bias6 | R19 | D | D02 | d768 | ctx65k | F187 | K94/15303 | succeeded |
| cg169-cond65-d768-65x4-u534-tok | bias7 | R19 | D | D02 | d768 | ctx65k | F228 | K109/15303 | succeeded |
| cg169-cond65-d768-65x4gr-u128-a | bias3 | R19 | D | D02 | d768 | ctx65k | F184 | K99/14897 | succeeded |
| cg169-cond65-d768-65x4gr-u128-fg0 | bias6 | R19 | D | D02 | d768 | ctx65k | F185 | K99/14897 | succeeded |
| cg169-cond65-d768-65x4gr-u128-g0 | bias4 | R19 | D | D02 | d768 | ctx65k | F185 | K99/14897 | succeeded |
| cg169-cond65-d768-65x4gr-u128-g4 | bias4 | R19 | D | D02 | d768 | ctx65k | F189 | K99/14897 | succeeded |
| cg169-cond65-d768-65x4gr-u128-t32 | bias4 | R19 | D | D02 | d768 | ctx65k | F190 | K99/14897 | succeeded |
| cg169-cond65-d768-65x4gr-u128-t8 | bias4 | R19 | D | D02 | d768 | ctx65k | F191 | K99/14897 | succeeded |
| cg169-condh65-d1024-65x16gsr-u1429-tok | bias7 | R19 | D | D08 | d1024 | ctx65k | F182 | K15/40941 | succeeded |
| cg169-condh65-d1024-65x4s-u1429-tok | bias7 | R19 | D | D08 | d1024 | ctx65k | F224 | K26/40941 | succeeded |
| cg169-condh65-d2048-65x16gr-u1024-tok | bias7 | R13 | D | D08 | d2048 | ctx65k | F182 | K42/223860 | succeeded |
| cg169-condh65-d2048-65x16gr-u128-tok | bias7 | R13 | D | D08 | d2048 | ctx65k | F182 | K44/222964 | succeeded |
| cg169-condh65-d2048-65x16gr-u2048-tok | bias7 | R13 | D | D08 | d2048 | ctx65k | F182 | K42/224884 | succeeded |
| cg169-condh65-d2048-65x16gr-u512-tok | bias7 | R13 | D | D08 | d2048 | ctx65k | F182 | K44/223348 | succeeded |
| cg169-condh65-d2048-65x4-u512-tok | bias7 | R13 | D | D08 | d2048 | ctx65k | F224 | K45/223348 | succeeded |
| cg169-condh65-d768-65x16gr-u534-tok | bias7 | R19 | D | D08 | d768 | ctx65k | F182 | K94/15303 | succeeded |
| cg169-condh65-d768-65x4-u534-tok | bias7 | R19 | D | D08 | d768 | ctx65k | F224 | K109/15303 | succeeded |
| cg169-condp65-d1024-65x16gsr-u1429-tok | bias7 | R19 | D | D13 | d1024 | ctx65k | F210 | K15/40941 | succeeded |
| cg169-condp65-d1024-65x4s-u1429-tok | bias7 | R19 | D | D13 | d1024 | ctx65k | F239 | K26/40941 | succeeded |
| cg169-condp65-d2048-65x16gr-u1024-tok | bias7 | R13 | D | D13 | d2048 | ctx65k | F210 | K42/223860 | succeeded |
| cg169-condp65-d2048-65x16gr-u128-tok | bias7 | R13 | D | D13 | d2048 | ctx65k | F210 | K44/222964 | succeeded |
| cg169-condp65-d2048-65x16gr-u2048-tok | bias7 | R13 | D | D13 | d2048 | ctx65k | F210 | K42/224884 | succeeded |
| cg169-condp65-d2048-65x16gr-u512-tok | bias7 | R13 | D | D13 | d2048 | ctx65k | F210 | K44/223348 | succeeded |
| cg169-condp65-d2048-65x4-u512-tok | bias7 | R13 | D | D13 | d2048 | ctx65k | F239 | K45/223348 | succeeded |
| cg169-condp65-d768-65x16gr-u534-tok | bias7 | R19 | D | D13 | d768 | ctx65k | F210 | K94/15303 | succeeded |
| cg169-condp65-d768-65x4-u534-tok | bias7 | R19 | D | D13 | d768 | ctx65k | F239 | K109/15303 | succeeded |
| cg169-cost-d2048-65x16gr-u512-a | train25 | R13 | W | D02 | d2048 | ctx65k | F175 | K44/223348 | succeeded |
| cg169-e16-d1024-16-a | eval1 | R19 | M | D01 | d1024 | ctx16k | – | – | failed |
| cg169-e16-d1024-16-b | eval2 | R19 | M | D01 | d1024 | ctx16k | F11 | – | succeeded |
| cg169-e16-d1024-262-a | eval1 | R19 | M | D01 | d1024 | ctx262k | – | – | failed |
| cg169-e16-d1024-262-b | eval2 | R19 | M | D01 | d1024 | ctx262k | F11 | – | succeeded |
| cg169-e16-d1024-4-a | eval1 | R19 | M | D01 | d1024 | ctx4k | – | – | failed |
| cg169-e16-d1024-4-b | eval2 | R19 | M | D01 | d1024 | ctx4k | F11 | – | succeeded |
| cg169-e16-d1024-4q148-a | eval1 | R19 | M | D01 | d1024 | ctx4k | F167 | – | failed |
| cg169-e16-d1024-4q148-b | eval2 | R19 | M | D01 | d1024 | ctx4k | F168 | – | succeeded |
| cg169-e16-d1024-65-a | eval1 | R19 | M | D01 | d1024 | ctx65k | – | – | failed |
| cg169-e16-d1024-65-b | eval2 | R19 | M | D01 | d1024 | ctx65k | F11 | – | succeeded |
| cg169-e16-d1536-16-a | eval5 | R16 | M | D01 | d1536 | ctx16k | F11 | – | succeeded |
| cg169-e16-d1536-262-a | eval5 | R16 | M | D01 | d1536 | ctx262k | F11 | – | succeeded |
| cg169-e16-d1536-4-a | eval3 | R16 | M | D01 | d1536 | ctx4k | F11 | – | succeeded |
| cg169-e16-d1536-4q148-a | eval3 | R16 | M | D01 | d1536 | ctx4k | F168 | – | succeeded |
| cg169-e16-d1536-65-a | eval5 | R16 | M | D01 | d1536 | ctx65k | F11 | – | succeeded |
| cg169-e16-d2048-4-a | eval3 | R13 | M | D01 | d2048 | ctx4k | – | – | succeeded |
| cg169-e16-d2048-4q148-a | eval6 | R13 | M | D01 | d2048 | ctx4k | F167 | – | succeeded |
| cg169-e16-d512-16-a | eval1 | R19 | M | D01 | d512 | ctx16k | – | – | succeeded |
| cg169-e16-d512-262-a | eval1 | R19 | M | D01 | d512 | ctx262k | – | – | succeeded |
| cg169-e16-d512-4-a | eval1 | R19 | M | D01 | d512 | ctx4k | – | – | succeeded |
| cg169-e16-d512-4q148-a | eval1 | R19 | M | D01 | d512 | ctx4k | F167 | – | succeeded |
| cg169-e16-d512-65-a | eval1 | R19 | M | D01 | d512 | ctx65k | – | – | succeeded |
| cg169-e16-d768-16-a | eval1 | R19 | M | D01 | d768 | ctx16k | – | – | succeeded |
| cg169-e16-d768-262-a | eval1 | R19 | M | D01 | d768 | ctx262k | – | – | succeeded |
| cg169-e16-d768-4-a | eval1 | R19 | M | D01 | d768 | ctx4k | – | – | succeeded |
| cg169-e16-d768-4q148-a | eval1 | R19 | M | D01 | d768 | ctx4k | F167 | – | succeeded |
| cg169-e16-d768-65-a | eval1 | R19 | M | D01 | d768 | ctx65k | – | – | succeeded |
| cg169-e16-q08-a | eval1 | R21 | M | D01 | 0.8B | qwen | – | – | failed |
| cg169-e16-q08-b | eval1 | R20 | M | D01 | 0.8B | qwen | – | – | failed |
| cg169-e16-q08-c | eval2 | R20 | M | D01 | 0.8B | qwen | – | – | succeeded |
| cg169-e16-q2b-a | eval2 | R14 | M | D01 | 2B | qwen | – | – | succeeded |
| cg169-e16-q35-a | eval7 | R11 | M | D01 | 35B-A3B | qwen | F08 | – | succeeded |
| cg169-e16-q9b-a | eval2 | R14 | M | D01 | 9B | qwen | – | – | succeeded |
| cg169-e65-d1024-16-a | eval4 | R19 | M | D02 | d1024 | ctx16k | F231 | – | succeeded |
| cg169-e65-d1024-262-a | eval4 | R19 | M | D02 | d1024 | ctx262k | F231 | – | succeeded |
| cg169-e65-d1024-4-a | eval4 | R19 | M | D02 | d1024 | ctx4k | F231 | – | succeeded |
| cg169-e65-d1024-65-a | eval4 | R19 | M | D02 | d1024 | ctx65k | F231 | – | succeeded |
| cg169-e65-d1536-16-a | eval5 | R16 | M | D02 | d1536 | ctx16k | F231 | – | succeeded |
| cg169-e65-d1536-262-a | eval5 | R16 | M | D02 | d1536 | ctx262k | F231 | – | succeeded |
| cg169-e65-d1536-4-a | eval4 | R16 | M | D02 | d1536 | ctx4k | F231 | – | succeeded |
| cg169-e65-d1536-65-a | eval5 | R16 | M | D02 | d1536 | ctx65k | F231 | – | succeeded |
| cg169-e65-d2048-4-a | eval4 | R13 | M | D02 | d2048 | ctx4k | F231 | – | succeeded |
| cg169-e65-d512-16-a | eval2 | R19 | M | D02 | d512 | ctx16k | F231 | – | succeeded |
| cg169-e65-d512-262-a | eval2 | R19 | M | D02 | d512 | ctx262k | F231 | – | succeeded |
| cg169-e65-d512-4-a | eval2 | R19 | M | D02 | d512 | ctx4k | F231 | – | succeeded |
| cg169-e65-d512-65-a | eval2 | R19 | M | D02 | d512 | ctx65k | F231 | – | succeeded |
| cg169-e65-d768-16-a | eval2 | R19 | M | D02 | d768 | ctx16k | F231 | – | succeeded |
| cg169-e65-d768-262-a | eval2 | R19 | M | D02 | d768 | ctx262k | F231 | – | succeeded |
| cg169-e65-d768-4-a | eval2 | R19 | M | D02 | d768 | ctx4k | F231 | – | succeeded |
| cg169-e65-d768-65-a | eval2 | R19 | M | D02 | d768 | ctx65k | F231 | – | succeeded |
| cg169-e65-q08-a | eval2 | R20 | M | D02 | 0.8B | qwen | F231 | – | failed |
| cg169-e65-q08-b | eval5 | R20 | M | D02 | 0.8B | qwen | F231 | – | succeeded |
| cg169-e65-q2b-a | eval2 | R20 | M | D02 | 2B | qwen | F231 | – | failed |
| cg169-e65-q2b-b | eval5 | R20 | M | D02 | 2B | qwen | F231 | – | succeeded |
| cg169-e65-q2b-tok | eval11 | R20 | M | D02 | 2B | qwen | F229 | – | succeeded |
| cg169-e65-q35-a | eval11 | R11 | M | D02 | 35B-A3B | qwen | F09 | – | succeeded |
| cg169-e65-q35-tok | eval11 | R11 | M | D02 | 35B-A3B | qwen | F229 | – | succeeded |
| cg169-eB262-q2b-a | eval8 | R20 | M | D09 | 2B | qwen | – | – | succeeded |
| cg169-eH16-d2048-16x16g-u2048-a | eval11 | R13 | M | D07 | d2048 | ctx16k | F162 | K38/222836 | succeeded |
| cg169-eH16-d2048-16x16g-u256-a | eval11 | R13 | M | D07 | d2048 | ctx16k | F162 | K38/221044 | succeeded |
| cg169-eH16-d2048-16x4-u2048-a | eval11 | R13 | M | D07 | d2048 | ctx16k | F230 | K40/222836 | succeeded |
| cg169-eH16-d2048-16x4-u256-a | eval11 | R13 | M | D07 | d2048 | ctx16k | F230 | K40/221044 | succeeded |
| cg169-eH16-q2b-a | eval11 | R20 | M | D07 | 2B | qwen | F230 | – | succeeded |
| cg169-eH16-q35-a | eval11 | R11 | M | D07 | 35B-A3B | qwen | F230 | – | succeeded |
| cg169-eH65-q08-a | eval6 | R20 | M | D08 | 0.8B | qwen | – | – | succeeded |
| cg169-eH65-q2b-a | eval6 | R20 | M | D08 | 2B | qwen | – | – | succeeded |
| cg169-ea65-d1024-16-a | eval5 | R19 | M | D03 | d1024 | ctx16k | – | – | succeeded |
| cg169-ea65-d1024-262-a | eval5 | R19 | M | D03 | d1024 | ctx262k | – | – | succeeded |
| cg169-ea65-d1024-4-a | eval5 | R19 | M | D03 | d1024 | ctx4k | – | – | succeeded |
| cg169-ea65-d1024-65-a | eval5 | R19 | M | D03 | d1024 | ctx65k | – | – | succeeded |
| cg169-ea65-d1536-16-a | eval5 | R16 | M | D03 | d1536 | ctx16k | – | – | succeeded |
| cg169-ea65-d1536-262-a | eval5 | R16 | M | D03 | d1536 | ctx262k | – | – | succeeded |
| cg169-ea65-d1536-4-a | eval5 | R16 | M | D03 | d1536 | ctx4k | – | – | succeeded |
| cg169-ea65-d1536-65-a | eval5 | R16 | M | D03 | d1536 | ctx65k | – | – | succeeded |
| cg169-ea65-d512-16-a | eval5 | R19 | M | D03 | d512 | ctx16k | – | – | succeeded |
| cg169-ea65-d512-262-a | eval5 | R19 | M | D03 | d512 | ctx262k | – | – | succeeded |
| cg169-ea65-d512-4-a | eval5 | R19 | M | D03 | d512 | ctx4k | – | – | succeeded |
| cg169-ea65-d512-65-a | eval5 | R19 | M | D03 | d512 | ctx65k | – | – | succeeded |
| cg169-ea65-d768-16-a | eval5 | R19 | M | D03 | d768 | ctx16k | – | – | succeeded |
| cg169-ea65-d768-262-a | eval5 | R19 | M | D03 | d768 | ctx262k | – | – | succeeded |
| cg169-ea65-d768-4-a | eval5 | R19 | M | D03 | d768 | ctx4k | – | – | succeeded |
| cg169-ea65-d768-65-a | eval5 | R19 | M | D03 | d768 | ctx65k | – | – | succeeded |
| cg169-ea65-q08-a | eval5 | R20 | M | D03 | 0.8B | qwen | – | – | succeeded |
| cg169-ea65-q2b-a | eval5 | R20 | M | D03 | 2B | qwen | – | – | succeeded |
| cg169-eh65-q2b-tok | eval11 | R20 | M | D08 | 2B | qwen | F225 | – | succeeded |
| cg169-eh65-q35-tok | eval11 | R11 | M | D08 | 35B-A3B | qwen | F225 | – | succeeded |
| cg169-ep65-q2b-tok | eval11 | R20 | M | D13 | 2B | qwen | F240 | – | succeeded |
| cg169-ep65-q35-tok | eval11 | R11 | M | D13 | 35B-A3B | qwen | F240 | – | succeeded |
| cg169-ga65-d768-high-u128-a | adapter4 | R16 | GS | D02 | d768 | ctx65k | F01 | K96/11548 | succeeded |
| cg169-ga65-d768-high-u32-a | adapter4 | R16 | GS | D02 | d768 | ctx65k | F02 | K96/11548 | succeeded |
| cg169-ga65-d768-high-u512-a | adapter4 | R16 | GS | D02 | d768 | ctx65k | F03 | K96/11548 | succeeded |
| cg169-ga65-d768-low-u0-a | adapter4 | R16 | GS | D02 | d768 | ctx65k | F04 | K96/11548 | succeeded |
| cg169-ga65-d768-low-u128-a | adapter4 | R16 | GS | D02 | d768 | ctx65k | F05 | K96/11548 | succeeded |
| cg169-ga65-d768-low-u32-a | adapter4 | R16 | GS | D02 | d768 | ctx65k | F06 | K96/11548 | succeeded |
| cg169-ga65-d768-low-u512-a | adapter4 | R16 | GS | D02 | d768 | ctx65k | F07 | K96/11548 | succeeded |
| cg169-h65-d1536-16-a | eval6 | R16 | M | D08 | d1536 | ctx16k | – | – | succeeded |
| cg169-h65-d1536-16l200-a | eval6 | R16 | M | D08 | d1536 | ctx16k | F35 | – | succeeded |
| cg169-h65-d1536-65-a | eval6 | R16 | M | D08 | d1536 | ctx65k | – | – | succeeded |
| cg169-head65-d1024-65x16gr-u1024-a | head1 | R19 | J | D02 | d1024 | ctx65k | F188 | K11/40536 | succeeded |
| cg169-head65-d2048-65x16gr-u512-a | head1 | R13 | J | D02 | d2048 | ctx65k | F188 | K44/223348 | succeeded |
| cg169-head65-d768-65x4gr-u128-a | head1 | R19 | J | D02 | d768 | ctx65k | F188 | K99/14897 | succeeded |
| cg169-ib262-d1024-262x4-u254-all25-a | eval16 | R16 | Z | D09 | d1024 | ctx262k | F24 | K06/41195 | succeeded |
| cg169-ib262-d1024-262x4-u254-all50-a | eval16 | R16 | Z | D09 | d1024 | ctx262k | F25 | K06/41195 | succeeded |
| cg169-ib262-d1024-262x4-u254-all75-a | eval16 | R16 | Z | D09 | d1024 | ctx262k | F26 | K06/41195 | succeeded |
| cg169-ib262-d1536-262x4-u128-all75-a | eval16 | R16 | Z | D09 | d1536 | ctx262k | F26 | K32/121759 | running |
| cg169-ib262-d1536-262x4-u256-all75-a | eval16 | R16 | Z | D09 | d1536 | ctx262k | F26 | K32/121887 | running |
| cg169-ib262-d768-262x4-u95-all50-a | eval16 | R19 | Z | D09 | d768 | ctx262k | F25 | K77/15398 | succeeded |
| cg169-ib262-d768-262x4-u95-all75-a | eval16 | R19 | Z | D09 | d768 | ctx262k | F26 | K77/15398 | succeeded |
| cg169-ib262-d768-262x4-u95-attention100-a | eval16 | R19 | Z | D09 | d768 | ctx262k | F27 | K77/15398 | succeeded |
| cg169-irb262-d1024-262x4-u254-all25-a | eval16 | R16 | Z | D14 | d1024 | ctx262k | F24 | K06/41195 | succeeded |
| cg169-irb262-d1024-262x4-u254-all75-a | eval16 | R16 | Z | D14 | d1024 | ctx262k | F26 | K06/41195 | succeeded |
| cg169-irb262-d1536-262x4-u128-all75-a | eval16 | R16 | Z | D14 | d1536 | ctx262k | F26 | K32/121759 | running |
| cg169-irb262-d768-262x4-u95-all75-a | eval16 | R19 | Z | D14 | d768 | ctx262k | F26 | K77/15398 | succeeded |
| cg169-l16-d1024-16f4608a100-a | eval6 | R16 | M | D01 | d1024 | ctx16k | F42 | – | succeeded |
| cg169-l16-d1024-16x16-u256-a | eval11 | R19 | M | D01 | d1024 | ctx16k | F16 | K02/30808 | succeeded |
| cg169-l16-d1024-4f4608a200-a | eval6 | R19 | M | D01 | d1024 | ctx4k | F44 | – | succeeded |
| cg169-l16-d1024-4f4608a300-a | eval6 | R19 | M | D01 | d1024 | ctx4k | F46 | – | succeeded |
| cg169-l16-d1536-16f4608a100-a | eval6 | R16 | M | D01 | d1536 | ctx16k | F42 | – | succeeded |
| cg169-l16-d1536-16f8192a140-a | eval8 | R16 | M | D01 | d1536 | ctx16k | F12 | – | succeeded |
| cg169-l16-d1536-4f4608a200-a | eval6 | R16 | M | D01 | d1536 | ctx4k | F44 | – | succeeded |
| cg169-l16-d1536-4f4608a300-a | eval6 | R16 | M | D01 | d1536 | ctx4k | F46 | – | succeeded |
| cg169-l16-d2048-16x16-u256-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F17 | K39/221044 | succeeded |
| cg169-l16-d2048-4f4608a200-a | eval6 | R13 | M | D01 | d2048 | ctx4k | F43 | – | succeeded |
| cg169-l16-d2048-4f4608a300-a | eval6 | R13 | M | D01 | d2048 | ctx4k | F45 | – | succeeded |
| cg169-l16-d2048-4f4608a400-a | eval8 | R13 | M | D01 | d2048 | ctx4k | F47 | – | succeeded |
| cg169-l16-d512-16f4608a100-a | eval6 | R19 | M | D01 | d512 | ctx16k | F41 | – | succeeded |
| cg169-l16-d512-16f4608a200-a | eval6 | R19 | M | D01 | d512 | ctx16k | F43 | – | succeeded |
| cg169-l16-d512-16f4608a50-a | eval6 | R19 | M | D01 | d512 | ctx16k | F40 | – | succeeded |
| cg169-l16-d512-16x16-u256-a | eval11 | R19 | M | D01 | d512 | ctx16k | F16 | K50/4186 | succeeded |
| cg169-l16-d512-4f4608a100-a | eval6 | R19 | M | D01 | d512 | ctx4k | F41 | – | succeeded |
| cg169-l16-d512-4f4608a200-a | eval6 | R19 | M | D01 | d512 | ctx4k | F43 | – | succeeded |
| cg169-l16-d512-4f4608a50-a | eval6 | R19 | M | D01 | d512 | ctx4k | F40 | – | succeeded |
| cg169-l16-d768-16f4608a100-a | eval6 | R19 | M | D01 | d768 | ctx16k | F41 | – | succeeded |
| cg169-l16-d768-16f4608a200-a | eval6 | R19 | M | D01 | d768 | ctx16k | F43 | – | succeeded |
| cg169-l16-d768-4f4608a100-a | eval6 | R19 | M | D01 | d768 | ctx4k | F41 | – | succeeded |
| cg169-l16-d768-4f4608a200-a | eval6 | R19 | M | D01 | d768 | ctx4k | F43 | – | succeeded |
| cg169-l65-d1024-16f16384a200-a | eval6 | R19 | M | D02 | d1024 | ctx16k | F31 | – | succeeded |
| cg169-l65-d1536-16f16384a100-a | eval6 | R16 | M | D02 | d1536 | ctx16k | F33 | – | succeeded |
| cg169-l65-d1536-16f16384a150-a | eval6 | R16 | M | D02 | d1536 | ctx16k | F34 | – | succeeded |
| cg169-l65-d1536-16f16384a200-a | eval6 | R16 | M | D02 | d1536 | ctx16k | F38 | – | succeeded |
| cg169-l65-d1536-16f16384a50-a | eval6 | R16 | M | D02 | d1536 | ctx16k | F32 | – | succeeded |
| cg169-l65-d2048-16x4-u2048-a0-a | eval11 | R13 | M | D02 | d2048 | ctx16k | F231 | K40/222836 | succeeded |
| cg169-l65-d2048-16x4-u2048-a20-a | eval11 | R13 | M | D02 | d2048 | ctx16k | F232 | K40/222836 | succeeded |
| cg169-l65-d2048-16x4-u256-a0-a | eval11 | R13 | M | D02 | d2048 | ctx16k | F231 | K40/221044 | succeeded |
| cg169-l65-d2048-16x4-u256-a20-a | eval11 | R13 | M | D02 | d2048 | ctx16k | F232 | K40/221044 | succeeded |
| cg169-l65-d512-16f16384a200-a | eval6 | R19 | M | D02 | d512 | ctx16k | F31 | – | succeeded |
| cg169-l65-d768-16f16384a200-a | eval6 | R19 | M | D02 | d768 | ctx16k | F31 | – | succeeded |
| cg169-la65-d1536-16f16384a200-a | eval6 | R16 | M | D03 | d1536 | ctx16k | F39 | – | succeeded |
| cg169-o16-d1536-16-a | eval6 | R16 | M | D10 | d1536 | ctx16k | F11 | – | succeeded |
| cg169-o16-d1536-4-a | eval6 | R16 | M | D10 | d1536 | ctx4k | F11 | – | succeeded |
| cg169-o16-d2048-16x16g-u2048-a | eval11 | R13 | M | D10 | d2048 | ctx16k | F160 | K38/222836 | succeeded |
| cg169-o16-d2048-16x4-u2048-a | eval11 | R13 | M | D10 | d2048 | ctx16k | – | K40/222836 | succeeded |
| cg169-o16-q08-a | eval6 | R20 | M | D10 | 0.8B | qwen | – | – | succeeded |
| cg169-o16-q2b-a | eval6 | R20 | M | D10 | 2B | qwen | – | – | succeeded |
| cg169-o262-d1024-65x16g-u1429-a | eval11 | R16 | M | D11 | d1024 | ctx65k | F170 | K15/40941 | succeeded |
| cg169-o262-d1024-65x4-u1429-a | eval11 | R16 | M | D11 | d1024 | ctx65k | – | K26/40941 | succeeded |
| cg169-o262-d1024-65x4l-u1429-a | eval11 | R16 | M | D11 | d1024 | ctx65k | F48 | K26/40941 | succeeded |
| cg169-o262-d1536-262-a | eval6 | R16 | M | D11 | d1536 | ctx262k | – | – | succeeded |
| cg169-o262-d1536-65-a | eval6 | R16 | M | D11 | d1536 | ctx65k | – | – | succeeded |
| cg169-o262-d1536-65l200-a | eval6 | R16 | M | D11 | d1536 | ctx65k | F48 | – | succeeded |
| cg169-o262-d2048-65x16g-u512-a | eval11 | R13 | M | D11 | d2048 | ctx65k | F170 | K44/223348 | succeeded |
| cg169-o262-d2048-65x4-u512-a | eval11 | R13 | M | D11 | d2048 | ctx65k | – | K45/223348 | succeeded |
| cg169-o262-d2048-65x4l-u512-a | eval11 | R13 | M | D11 | d2048 | ctx65k | F48 | K45/223348 | succeeded |
| cg169-o262-q2b-a | eval11 | R20 | M | D11 | 2B | qwen | – | – | succeeded |
| cg169-o65-d1024-65x16gsr-u1024-a | eval11 | R19 | M | D12 | d1024 | ctx65k | F173 | K10/40536 | succeeded |
| cg169-o65-d1024-65x16gsr-u1429-a | eval11 | R19 | M | D12 | d1024 | ctx65k | F173 | K15/40941 | succeeded |
| cg169-o65-d1024-65x4s-u1024-a | eval11 | R19 | M | D12 | d1024 | ctx65k | – | K19/40536 | succeeded |
| cg169-o65-d1024-65x4s-u1429-a | eval11 | R19 | M | D12 | d1024 | ctx65k | – | K26/40941 | succeeded |
| cg169-o65-d1536-16-a | eval6 | R16 | M | D12 | d1536 | ctx16k | – | – | succeeded |
| cg169-o65-d1536-16l200-a | eval6 | R16 | M | D12 | d1536 | ctx16k | F35 | – | succeeded |
| cg169-o65-d1536-262-a | eval6 | R16 | M | D12 | d1536 | ctx262k | – | – | succeeded |
| cg169-o65-d1536-4-a | eval6 | R16 | M | D12 | d1536 | ctx4k | – | – | succeeded |
| cg169-o65-d1536-65-a | eval6 | R16 | M | D12 | d1536 | ctx65k | – | – | succeeded |
| cg169-o65-d2048-65x16gr-u1024-a | eval11 | R13 | M | D12 | d2048 | ctx65k | F173 | K42/223860 | succeeded |
| cg169-o65-d2048-65x16gr-u2048-a | eval11 | R13 | M | D12 | d2048 | ctx65k | F173 | K42/224884 | succeeded |
| cg169-o65-d2048-65x16gr-u512-a | eval11 | R13 | M | D12 | d2048 | ctx65k | F173 | K44/223348 | succeeded |
| cg169-o65-d2048-65x4-u512-a | eval11 | R13 | M | D12 | d2048 | ctx65k | – | K45/223348 | succeeded |
| cg169-o65-q08-a | eval6 | R20 | M | D12 | 0.8B | qwen | – | – | succeeded |
| cg169-o65-q2b-a | eval6 | R20 | M | D12 | 2B | qwen | – | – | succeeded |
| cg169-p16-d1024-16x1-u128-a | eval4 | R19 | M | D01 | d1024 | ctx16k | F11 | K01/30680 | succeeded |
| cg169-p16-d1024-16x1-u256-a | eval4 | R19 | M | D01 | d1024 | ctx16k | F11 | K01/30808 | succeeded |
| cg169-p16-d1024-16x1-u32-a | eval4 | R19 | M | D01 | d1024 | ctx16k | F11 | K01/30584 | succeeded |
| cg169-p16-d1024-16x1-u8-a | eval4 | R19 | M | D01 | d1024 | ctx16k | F11 | K01/30560 | succeeded |
| cg169-p16-d1024-16x16-u128-a | eval4 | R19 | M | D01 | d1024 | ctx16k | F11 | K02/30680 | succeeded |
| cg169-p16-d1024-16x16-u256-a | eval4 | R19 | M | D01 | d1024 | ctx16k | F11 | K02/30808 | succeeded |
| cg169-p16-d1024-16x16-u32-a | eval4 | R19 | M | D01 | d1024 | ctx16k | F11 | K02/30584 | succeeded |
| cg169-p16-d1024-16x16-u8-a | eval4 | R19 | M | D01 | d1024 | ctx16k | F11 | K02/30560 | succeeded |
| cg169-p16-d1024-16x16g-u128-a | eval8 | R19 | M | D01 | d1024 | ctx16k | F13 | K03/30680 | succeeded |
| cg169-p16-d1024-16x16g-u256-a | eval8 | R19 | M | D01 | d1024 | ctx16k | F13 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16g-u32-a | eval8 | R19 | M | D01 | d1024 | ctx16k | F13 | K03/30584 | succeeded |
| cg169-p16-d1024-16x16g-u8-a | eval8 | R19 | M | D01 | d1024 | ctx16k | F13 | K03/30560 | succeeded |
| cg169-p16-d1024-16x16ge-u256-a | eval11 | R19 | M | D01 | d1024 | ctx16k | F164 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16gf-u256-a | eval11 | R19 | M | D01 | d1024 | ctx16k | F212 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16gm-u256-a | eval11 | R19 | M | D01 | d1024 | ctx16k | F166 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16gx-u256-a | eval11 | R19 | M | D01 | d1024 | ctx16k | F168 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16tail-u256-a | eval8 | R19 | M | D01 | d1024 | ctx16k | F50 | K02/30808 | succeeded |
| cg169-p16-d1024-16x4-u128-a | eval8 | R19 | M | D01 | d1024 | ctx16k | F11 | K04/30680 | succeeded |
| cg169-p16-d1024-16x4-u256-a | eval8 | R19 | M | D01 | d1024 | ctx16k | F11 | K04/30808 | succeeded |
| cg169-p16-d1024-16x4-u32-a | eval8 | R19 | M | D01 | d1024 | ctx16k | F11 | K04/30584 | succeeded |
| cg169-p16-d1024-16x4-u8-a | eval8 | R19 | M | D01 | d1024 | ctx16k | F11 | K04/30560 | succeeded |
| cg169-p16-d1536-16x1-u128-a | eval8 | R16 | M | D01 | d1536 | ctx16k | F11 | K30/90895 | succeeded |
| cg169-p16-d1536-16x1-u256-a | eval8 | R16 | M | D01 | d1536 | ctx16k | F11 | K30/91023 | succeeded |
| cg169-p16-d1536-16x1-u32-a | eval8 | R16 | M | D01 | d1536 | ctx16k | F11 | K30/90799 | succeeded |
| cg169-p16-d1536-16x1-u8-a | eval8 | R16 | M | D01 | d1536 | ctx16k | F11 | K30/90775 | succeeded |
| cg169-p16-d1536-16x16-u128-a | eval8 | R16 | M | D01 | d1536 | ctx16k | F11 | K31/90895 | succeeded |
| cg169-p16-d1536-16x16-u256-a | eval8 | R16 | M | D01 | d1536 | ctx16k | F11 | K31/91023 | succeeded |
| cg169-p16-d1536-16x16-u32-a | eval8 | R16 | M | D01 | d1536 | ctx16k | F11 | K31/90799 | succeeded |
| cg169-p16-d1536-16x16-u8-a | eval8 | R16 | M | D01 | d1536 | ctx16k | F11 | K31/90775 | succeeded |
| cg169-p16-d2048-16x1-u128-a | eval8 | R13 | M | D01 | d2048 | ctx16k | – | K37/220916 | succeeded |
| cg169-p16-d2048-16x1-u256-a | eval8 | R13 | M | D01 | d2048 | ctx16k | – | K37/221044 | succeeded |
| cg169-p16-d2048-16x1-u32-a | eval8 | R13 | M | D01 | d2048 | ctx16k | – | K37/220820 | succeeded |
| cg169-p16-d2048-16x1-u8-a | eval8 | R13 | M | D01 | d2048 | ctx16k | – | K37/220796 | succeeded |
| cg169-p16-d2048-16x16-u128-a | eval8 | R13 | M | D01 | d2048 | ctx16k | – | K39/220916 | succeeded |
| cg169-p16-d2048-16x16-u256-a | eval8 | R13 | M | D01 | d2048 | ctx16k | – | K39/221044 | succeeded |
| cg169-p16-d2048-16x16-u32-a | eval8 | R13 | M | D01 | d2048 | ctx16k | – | K39/220820 | succeeded |
| cg169-p16-d2048-16x16-u8-a | eval8 | R13 | M | D01 | d2048 | ctx16k | – | K39/220796 | succeeded |
| cg169-p16-d2048-16x16g-u1024-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F163 | K38/221812 | succeeded |
| cg169-p16-d2048-16x16g-u128-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F163 | K38/220916 | succeeded |
| cg169-p16-d2048-16x16g-u2048-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F163 | K38/222836 | succeeded |
| cg169-p16-d2048-16x16g-u256-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F163 | K38/221044 | succeeded |
| cg169-p16-d2048-16x16g-u32-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F163 | K38/220820 | succeeded |
| cg169-p16-d2048-16x16g-u512-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F163 | K38/221300 | succeeded |
| cg169-p16-d2048-16x16g-u8-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F163 | K38/220796 | succeeded |
| cg169-p16-d2048-16x4-u1024-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F241 | K40/221812 | succeeded |
| cg169-p16-d2048-16x4-u128-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F241 | K40/220916 | succeeded |
| cg169-p16-d2048-16x4-u2048-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F241 | K40/222836 | succeeded |
| cg169-p16-d2048-16x4-u256-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F241 | K40/221044 | succeeded |
| cg169-p16-d2048-16x4-u32-a | eval8 | R13 | M | D01 | d2048 | ctx16k | – | K40/220820 | succeeded |
| cg169-p16-d2048-16x4-u512-a | eval11 | R13 | M | D01 | d2048 | ctx16k | F241 | K40/221300 | succeeded |
| cg169-p16-d2048-16x4-u8-a | eval8 | R13 | M | D01 | d2048 | ctx16k | – | K40/220796 | succeeded |
| cg169-p16-d512-16x1-u128-a | eval4 | R19 | M | D01 | d512 | ctx16k | F08 | K47/4058 | succeeded |
| cg169-p16-d512-16x1-u256-a | eval4 | R19 | M | D01 | d512 | ctx16k | F08 | K47/4186 | succeeded |
| cg169-p16-d512-16x1-u32-a | eval4 | R19 | M | D01 | d512 | ctx16k | F08 | K47/3962 | succeeded |
| cg169-p16-d512-16x1-u8-a | eval4 | R19 | M | D01 | d512 | ctx16k | F08 | K47/3938 | succeeded |
| cg169-p16-d512-16x16-u128-a | eval4 | R19 | M | D01 | d512 | ctx16k | F08 | K50/4058 | succeeded |
| cg169-p16-d512-16x16-u256-a | eval4 | R19 | M | D01 | d512 | ctx16k | F08 | K50/4186 | succeeded |
| cg169-p16-d512-16x16-u32-a | eval4 | R19 | M | D01 | d512 | ctx16k | F08 | K50/3962 | succeeded |
| cg169-p16-d512-16x16-u8-a | eval4 | R19 | M | D01 | d512 | ctx16k | F08 | K50/3938 | succeeded |
| cg169-p16-d512-16x16d16-u128-a | eval8 | R19 | M | D01 | d512 | ctx16k | – | K48/4058 | succeeded |
| cg169-p16-d512-16x16d16-u256-a | eval8 | R19 | M | D01 | d512 | ctx16k | – | K48/4186 | succeeded |
| cg169-p16-d512-16x16d16-u32-a | eval8 | R19 | M | D01 | d512 | ctx16k | – | K48/3962 | succeeded |
| cg169-p16-d512-16x16d16-u8-a | eval8 | R19 | M | D01 | d512 | ctx16k | – | K48/3938 | succeeded |
| cg169-p16-d512-16x16d4-u128-a | eval8 | R19 | M | D01 | d512 | ctx16k | – | K49/4058 | succeeded |
| cg169-p16-d512-16x16d4-u256-a | eval8 | R19 | M | D01 | d512 | ctx16k | – | K49/4186 | succeeded |
| cg169-p16-d512-16x16d4-u32-a | eval8 | R19 | M | D01 | d512 | ctx16k | – | K49/3962 | succeeded |
| cg169-p16-d512-16x16d4-u8-a | eval8 | R19 | M | D01 | d512 | ctx16k | – | K49/3938 | succeeded |
| cg169-p16-d512-16x16g-u128-a | eval6 | R19 | M | D01 | d512 | ctx16k | F159 | K51/4058 | succeeded |
| cg169-p16-d512-16x16g-u256-a | eval6 | R19 | M | D01 | d512 | ctx16k | F159 | K51/4186 | succeeded |
| cg169-p16-d512-16x16g-u32-a | eval6 | R19 | M | D01 | d512 | ctx16k | F159 | K51/3962 | succeeded |
| cg169-p16-d512-16x16g-u8-a | eval6 | R19 | M | D01 | d512 | ctx16k | F159 | K51/3938 | succeeded |
| cg169-p16-d512-16x16ga-u128-a | eval8 | R19 | M | D01 | d512 | ctx16k | F165 | K52/4058 | succeeded |
| cg169-p16-d512-16x16ga-u256-a | eval8 | R19 | M | D01 | d512 | ctx16k | F165 | K52/4186 | succeeded |
| cg169-p16-d512-16x16ga-u32-a | eval8 | R19 | M | D01 | d512 | ctx16k | F165 | K52/3962 | succeeded |
| cg169-p16-d512-16x16ga-u8-a | eval8 | R19 | M | D01 | d512 | ctx16k | F165 | K52/3938 | succeeded |
| cg169-p16-d512-16x16gs-u256-a | eval6 | R19 | M | D01 | d512 | ctx16k | – | K51/4186 | succeeded |
| cg169-p16-d512-16x16lr-u128-a | eval11 | R19 | M | D01 | d512 | ctx16k | – | K53/4058 | succeeded |
| cg169-p16-d512-16x16lr-u256-a | eval11 | R19 | M | D01 | d512 | ctx16k | – | K53/4186 | succeeded |
| cg169-p16-d512-16x16lr-u32-a | eval11 | R19 | M | D01 | d512 | ctx16k | – | K53/3962 | succeeded |
| cg169-p16-d512-16x16lr-u8-a | eval11 | R19 | M | D01 | d512 | ctx16k | – | K53/3938 | succeeded |
| cg169-p16-d512-16x16replay-u128-a | eval11 | R19 | M | D01 | d512 | ctx16k | – | K54/4058 | succeeded |
| cg169-p16-d512-16x16replay-u256-a | eval11 | R19 | M | D01 | d512 | ctx16k | – | K54/4186 | succeeded |
| cg169-p16-d512-16x16replay-u32-a | eval11 | R19 | M | D01 | d512 | ctx16k | – | K54/3962 | succeeded |
| cg169-p16-d512-16x16replay-u8-a | eval11 | R19 | M | D01 | d512 | ctx16k | – | K54/3938 | succeeded |
| cg169-p16-d512-16x16sg-u256-a | eval6 | R19 | M | D01 | d512 | ctx16k | F159 | K50/4186 | succeeded |
| cg169-p16-d512-16x16tail-u256-a | eval8 | R19 | M | D01 | d512 | ctx16k | F49 | K50/4186 | succeeded |
| cg169-p16-d512-16x4-u1024-a | eval11 | R19 | M | D01 | d512 | ctx16k | – | K55/4954 | succeeded |
| cg169-p16-d512-16x4-u1153-a | eval11 | R19 | M | D01 | d512 | ctx16k | – | K55/5083 | succeeded |
| cg169-p16-d512-16x4-u128-a | eval11 | R19 | M | D01 | d512 | ctx16k | – | K57/4058 | succeeded |
| cg169-p16-d512-16x4-u256-a | eval8 | R19 | M | D01 | d512 | ctx16k | – | K57/4186 | succeeded |
| cg169-p16-d512-16x4-u32-a | eval11 | R19 | M | D01 | d512 | ctx16k | – | K57/3962 | succeeded |
| cg169-p16-d512-16x4-u512-a | eval11 | R19 | M | D01 | d512 | ctx16k | – | K55/4442 | succeeded |
| cg169-p16-d512-16x4-u8-a | eval11 | R19 | M | D01 | d512 | ctx16k | – | K57/3938 | succeeded |
| cg169-p16-d512-16x4g-u128-a | eval11 | R19 | M | D01 | d512 | ctx16k | F165 | K59/4058 | succeeded |
| cg169-p16-d512-16x4g-u256-a | eval11 | R19 | M | D01 | d512 | ctx16k | F165 | K59/4186 | succeeded |
| cg169-p16-d512-16x4g-u32-a | eval11 | R19 | M | D01 | d512 | ctx16k | F165 | K59/3962 | succeeded |
| cg169-p16-d512-16x4g-u8-a | eval11 | R19 | M | D01 | d512 | ctx16k | F165 | K59/3938 | succeeded |
| cg169-p16-d512-16x4gs-u128-a | eval11 | R19 | M | D01 | d512 | ctx16k | F165 | K58/4058 | succeeded |
| cg169-p16-d512-16x4gs-u256-a | eval11 | R19 | M | D01 | d512 | ctx16k | F165 | K58/4186 | succeeded |
| cg169-p16-d512-16x4gs-u32-a | eval11 | R19 | M | D01 | d512 | ctx16k | F165 | K58/3962 | succeeded |
| cg169-p16-d512-16x4gs-u8-a | eval11 | R19 | M | D01 | d512 | ctx16k | F165 | K58/3938 | succeeded |
| cg169-p16-d512-16x4gs75-u32-a | eval11 | R19 | M | D01 | d512 | ctx16k | F165 | K60/3962 | succeeded |
| cg169-p16-d512-16x4gs75-u8-a | eval11 | R19 | M | D01 | d512 | ctx16k | F165 | K60/3938 | succeeded |
| cg169-p16-d512-16x4s-u128-a | eval11 | R19 | M | D01 | d512 | ctx16k | – | K56/4058 | succeeded |
| cg169-p16-d512-16x4s-u256-a | eval11 | R19 | M | D01 | d512 | ctx16k | – | K56/4186 | succeeded |
| cg169-p16-d512-16x4s-u32-a | eval11 | R19 | M | D01 | d512 | ctx16k | – | K56/3962 | succeeded |
| cg169-p16-d512-16x4s-u8-a | eval11 | R19 | M | D01 | d512 | ctx16k | – | K56/3938 | succeeded |
| cg169-p16-d512-16x4tail-u256-a | eval8 | R19 | M | D01 | d512 | ctx16k | F49 | K57/4186 | succeeded |
| cg169-p16-d512-16x64-u256-a | eval8 | R19 | M | D01 | d512 | ctx16k | – | K61/4186 | succeeded |
| cg169-p16-d768-16x1-u128-a | eval4 | R19 | M | D01 | d768 | ctx16k | F08 | K71/11548 | succeeded |
| cg169-p16-d768-16x1-u256-a | eval4 | R19 | M | D01 | d768 | ctx16k | – | K71/11676 | succeeded |
| cg169-p16-d768-16x1-u32-a | eval4 | R19 | M | D01 | d768 | ctx16k | F08 | K71/11452 | succeeded |
| cg169-p16-d768-16x1-u8-a | eval4 | R19 | M | D01 | d768 | ctx16k | F08 | K71/11428 | succeeded |
| cg169-p16-d768-16x16-u128-a | eval4 | R19 | M | D01 | d768 | ctx16k | F08 | K72/11548 | succeeded |
| cg169-p16-d768-16x16-u256-a | eval4 | R19 | M | D01 | d768 | ctx16k | – | K72/11676 | succeeded |
| cg169-p16-d768-16x16-u32-a | eval4 | R19 | M | D01 | d768 | ctx16k | F08 | K72/11452 | succeeded |
| cg169-p16-d768-16x16-u8-a | eval4 | R19 | M | D01 | d768 | ctx16k | F08 | K72/11428 | succeeded |
| cg169-p16-d768-16x16g-u128-a | eval8 | R19 | M | D01 | d768 | ctx16k | F160 | K73/11548 | succeeded |
| cg169-p16-d768-16x16g-u256-a | eval8 | R19 | M | D01 | d768 | ctx16k | F160 | K73/11676 | succeeded |
| cg169-p16-d768-16x16g-u32-a | eval8 | R19 | M | D01 | d768 | ctx16k | F160 | K73/11452 | succeeded |
| cg169-p16-d768-16x16g-u8-a | eval8 | R19 | M | D01 | d768 | ctx16k | F160 | K73/11428 | succeeded |
| cg169-p16-d768-16x16tail-u256-a | eval8 | R19 | M | D01 | d768 | ctx16k | F49 | K72/11676 | succeeded |
| cg169-p16-d768-16x4-u128-a | eval8 | R19 | M | D01 | d768 | ctx16k | – | K74/11548 | succeeded |
| cg169-p16-d768-16x4-u256-a | eval8 | R19 | M | D01 | d768 | ctx16k | – | K74/11676 | succeeded |
| cg169-p16-d768-16x4-u32-a | eval8 | R19 | M | D01 | d768 | ctx16k | – | K74/11452 | succeeded |
| cg169-p16-d768-16x4-u8-a | eval8 | R19 | M | D01 | d768 | ctx16k | – | K74/11428 | succeeded |
| cg169-p16-d768-16x4g-u128-a | eval11 | R19 | M | D01 | d768 | ctx16k | F165 | K75/11548 | succeeded |
| cg169-p16-d768-16x4g-u256-a | eval11 | R19 | M | D01 | d768 | ctx16k | F165 | K75/11676 | succeeded |
| cg169-p16-d768-16x4g-u32-a | eval11 | R19 | M | D01 | d768 | ctx16k | F165 | K75/11452 | succeeded |
| cg169-p16-d768-16x4g-u8-a | eval11 | R19 | M | D01 | d768 | ctx16k | F165 | K75/11428 | succeeded |
| cg169-p65-d1024-65x1-u1024-a | eval8 | R19 | M | D02 | d1024 | ctx65k | F231 | K07/40536 | succeeded |
| cg169-p65-d1024-65x1-u128-a | eval8 | R19 | M | D02 | d1024 | ctx65k | F231 | K08/39640 | succeeded |
| cg169-p65-d1024-65x1-u256-a | eval8 | R19 | M | D02 | d1024 | ctx65k | F231 | K07/39768 | succeeded |
| cg169-p65-d1024-65x1-u32-a | eval8 | R19 | M | D02 | d1024 | ctx65k | F231 | K08/39544 | succeeded |
| cg169-p65-d1024-65x1-u512-a | eval8 | R19 | M | D02 | d1024 | ctx65k | F231 | K07/40024 | succeeded |
| cg169-p65-d1024-65x1-u64-a | eval8 | R19 | M | D02 | d1024 | ctx65k | F231 | K08/39576 | succeeded |
| cg169-p65-d1024-65x1-u8-a | eval8 | R19 | M | D02 | d1024 | ctx65k | F231 | K08/39520 | succeeded |
| cg169-p65-d1024-65x16-u1024-a | eval8 | R19 | M | D02 | d1024 | ctx65k | F231 | K09/40536 | succeeded |
| cg169-p65-d1024-65x16-u128-a | eval8 | R19 | M | D02 | d1024 | ctx65k | F231 | K09/39640 | succeeded |
| cg169-p65-d1024-65x16-u1429-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F238 | K13/40941 | succeeded |
| cg169-p65-d1024-65x16-u256-a | eval8 | R19 | M | D02 | d1024 | ctx65k | F231 | K09/39768 | succeeded |
| cg169-p65-d1024-65x16-u32-a | eval8 | R19 | M | D02 | d1024 | ctx65k | F231 | K09/39544 | succeeded |
| cg169-p65-d1024-65x16-u512-a | eval8 | R19 | M | D02 | d1024 | ctx65k | F231 | K09/40024 | succeeded |
| cg169-p65-d1024-65x16-u64-a | eval8 | R19 | M | D02 | d1024 | ctx65k | F231 | K09/39576 | succeeded |
| cg169-p65-d1024-65x16-u8-a | eval8 | R19 | M | D02 | d1024 | ctx65k | F231 | K09/39520 | succeeded |
| cg169-p65-d1024-65x16g-u1024-a | eval8 | R19 | M | D02 | d1024 | ctx65k | F234 | K11/40536 | succeeded |
| cg169-p65-d1024-65x16g-u128-a | eval8 | R19 | M | D02 | d1024 | ctx65k | F234 | K12/39640 | succeeded |
| cg169-p65-d1024-65x16g-u1429-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F235 | K14/40941 | succeeded |
| cg169-p65-d1024-65x16g-u256-a | eval8 | R19 | M | D02 | d1024 | ctx65k | F234 | K11/39768 | succeeded |
| cg169-p65-d1024-65x16g-u32-a | eval8 | R19 | M | D02 | d1024 | ctx65k | F234 | K12/39544 | succeeded |
| cg169-p65-d1024-65x16g-u512-a | eval8 | R19 | M | D02 | d1024 | ctx65k | F234 | K11/40024 | succeeded |
| cg169-p65-d1024-65x16g-u64-a | eval8 | R19 | M | D02 | d1024 | ctx65k | F234 | K12/39576 | succeeded |
| cg169-p65-d1024-65x16g-u8-a | eval8 | R19 | M | D02 | d1024 | ctx65k | F234 | K12/39520 | succeeded |
| cg169-p65-d1024-65x16gd4k-u128-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F235 | K18/30680 | succeeded |
| cg169-p65-d1024-65x16gd4k-u256-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F235 | K18/30808 | succeeded |
| cg169-p65-d1024-65x16gd4k-u32-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F235 | K18/30584 | succeeded |
| cg169-p65-d1024-65x16gd4k-u384-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F235 | K18/30936 | succeeded |
| cg169-p65-d1024-65x16gd4k-u512-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F235 | K18/31064 | succeeded |
| cg169-p65-d1024-65x16gd4k-u64-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F235 | K18/30616 | succeeded |
| cg169-p65-d1024-65x16gd4k-u768-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F235 | K18/31320 | succeeded |
| cg169-p65-d1024-65x16gd4k-u8-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F235 | K18/30560 | succeeded |
| cg169-p65-d1024-65x16gd4kr-u128-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F211 | K18/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kr-u256-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F211 | K18/30808 | succeeded |
| cg169-p65-d1024-65x16gd4kr-u384-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F211 | K18/30936 | succeeded |
| cg169-p65-d1024-65x16gd4kr-u512-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F211 | K18/31064 | succeeded |
| cg169-p65-d1024-65x16gd4kr-u768-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F211 | K18/31320 | succeeded |
| cg169-p65-d1024-65x16gp128-u128-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F235 | K17/30808 | succeeded |
| cg169-p65-d1024-65x16gp128-u256-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F235 | K17/30936 | succeeded |
| cg169-p65-d1024-65x16gp128-u32-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F235 | K17/30712 | succeeded |
| cg169-p65-d1024-65x16gp128-u384-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F235 | K17/31064 | succeeded |
| cg169-p65-d1024-65x16gp128-u512-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F235 | K17/31192 | succeeded |
| cg169-p65-d1024-65x16gp128-u64-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F235 | K17/30744 | succeeded |
| cg169-p65-d1024-65x16gp128-u640-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F235 | K17/31320 | succeeded |
| cg169-p65-d1024-65x16gp128-u8-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F235 | K17/30688 | succeeded |
| cg169-p65-d1024-65x16gp128r-u256-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F211 | K17/30936 | succeeded |
| cg169-p65-d1024-65x16gp128r-u384-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F211 | K17/31064 | succeeded |
| cg169-p65-d1024-65x16gp128r-u512-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F211 | K17/31192 | running |
| cg169-p65-d1024-65x16gp128r-u640-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F211 | K17/31320 | running |
| cg169-p65-d1024-65x16gp256-u128-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F235 | K16/30936 | succeeded |
| cg169-p65-d1024-65x16gp256-u256-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F235 | K16/31064 | succeeded |
| cg169-p65-d1024-65x16gp256-u32-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F235 | K16/30840 | succeeded |
| cg169-p65-d1024-65x16gp256-u512-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F235 | K16/31320 | succeeded |
| cg169-p65-d1024-65x16gp256-u64-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F235 | K16/30872 | succeeded |
| cg169-p65-d1024-65x16gp256-u8-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F235 | K16/30816 | succeeded |
| cg169-p65-d1024-65x16gp256r-u128-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F211 | K16/30936 | succeeded |
| cg169-p65-d1024-65x16gp256r-u256-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F211 | K16/31064 | succeeded |
| cg169-p65-d1024-65x16gp256r-u512-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F211 | K16/31320 | succeeded |
| cg169-p65-d1024-65x16gr-u1024-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F193 | K11/40536 | succeeded |
| cg169-p65-d1024-65x16gr-u128-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F211 | K12/39640 | succeeded |
| cg169-p65-d1024-65x16gr-u1429-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F237 | K14/40941 | succeeded |
| cg169-p65-d1024-65x16gr-u256-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F193 | K11/39768 | succeeded |
| cg169-p65-d1024-65x16gr-u512-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F193 | K11/40024 | succeeded |
| cg169-p65-d1024-65x16grdm-u1024-a | eval13 | R19 | M | D02 | d1024 | ctx65k | F194 | K11/40536 | succeeded |
| cg169-p65-d1024-65x16grdp-u1024-a | eval13 | R19 | M | D02 | d1024 | ctx65k | F195 | K11/40536 | succeeded |
| cg169-p65-d1024-65x16grum-u1024-a | eval13 | R19 | M | D02 | d1024 | ctx65k | F207 | K11/40536 | succeeded |
| cg169-p65-d1024-65x16grup-u1024-a | eval13 | R19 | M | D02 | d1024 | ctx65k | F208 | K11/40536 | succeeded |
| cg169-p65-d1024-65x16gs-u1024-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F234 | K10/40536 | succeeded |
| cg169-p65-d1024-65x16gs-u128-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F234 | K10/39640 | succeeded |
| cg169-p65-d1024-65x16gs-u1429-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F235 | K15/40941 | succeeded |
| cg169-p65-d1024-65x16gs-u256-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F234 | K10/39768 | succeeded |
| cg169-p65-d1024-65x16gs-u32-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F234 | K10/39544 | succeeded |
| cg169-p65-d1024-65x16gs-u512-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F234 | K10/40024 | succeeded |
| cg169-p65-d1024-65x16gs-u64-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F234 | K10/39576 | succeeded |
| cg169-p65-d1024-65x16gs-u8-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F234 | K10/39520 | succeeded |
| cg169-p65-d1024-65x16gsr-u1024-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F193 | K10/40536 | succeeded |
| cg169-p65-d1024-65x16gsr-u1429-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F237 | K15/40941 | succeeded |
| cg169-p65-d1024-65x4-u1024-a | eval8 | R19 | M | D02 | d1024 | ctx65k | F231 | K21/40536 | succeeded |
| cg169-p65-d1024-65x4-u128-a | eval8 | R19 | M | D02 | d1024 | ctx65k | F231 | K23/39640 | succeeded |
| cg169-p65-d1024-65x4-u1429-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F238 | K25/40941 | succeeded |
| cg169-p65-d1024-65x4-u256-a | eval8 | R19 | M | D02 | d1024 | ctx65k | F231 | K21/39768 | succeeded |
| cg169-p65-d1024-65x4-u32-a | eval8 | R19 | M | D02 | d1024 | ctx65k | F231 | K23/39544 | succeeded |
| cg169-p65-d1024-65x4-u512-a | eval8 | R19 | M | D02 | d1024 | ctx65k | F231 | K21/40024 | succeeded |
| cg169-p65-d1024-65x4-u64-a | eval8 | R19 | M | D02 | d1024 | ctx65k | F231 | K23/39576 | succeeded |
| cg169-p65-d1024-65x4-u8-a | eval8 | R19 | M | D02 | d1024 | ctx65k | F231 | K23/39520 | succeeded |
| cg169-p65-d1024-65x4a10-u128-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F33 | K23/39640 | succeeded |
| cg169-p65-d1024-65x4d4k-u128-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F238 | K29/30680 | succeeded |
| cg169-p65-d1024-65x4d4k-u256-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F238 | K29/30808 | succeeded |
| cg169-p65-d1024-65x4d4k-u32-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F238 | K29/30584 | succeeded |
| cg169-p65-d1024-65x4d4k-u384-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F238 | K29/30936 | succeeded |
| cg169-p65-d1024-65x4d4k-u512-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F238 | K29/31064 | succeeded |
| cg169-p65-d1024-65x4d4k-u64-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F238 | K29/30616 | succeeded |
| cg169-p65-d1024-65x4d4k-u768-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F238 | K29/31320 | succeeded |
| cg169-p65-d1024-65x4d4k-u8-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F238 | K29/30560 | succeeded |
| cg169-p65-d1024-65x4e-u1024-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F236 | K20/40536 | succeeded |
| cg169-p65-d1024-65x4e-u128-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F236 | K24/39640 | succeeded |
| cg169-p65-d1024-65x4e-u256-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F236 | K20/39768 | succeeded |
| cg169-p65-d1024-65x4e-u32-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F236 | K24/39544 | succeeded |
| cg169-p65-d1024-65x4e-u512-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F236 | K20/40024 | succeeded |
| cg169-p65-d1024-65x4e-u64-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F236 | K24/39576 | succeeded |
| cg169-p65-d1024-65x4e-u8-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F236 | K24/39520 | succeeded |
| cg169-p65-d1024-65x4g-u1024-a | eval8 | R19 | M | D02 | d1024 | ctx65k | F234 | K22/40536 | succeeded |
| cg169-p65-d1024-65x4g-u128-a | eval8 | R19 | M | D02 | d1024 | ctx65k | F234 | K22/39640 | succeeded |
| cg169-p65-d1024-65x4g-u1429-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F235 | K27/40941 | succeeded |
| cg169-p65-d1024-65x4g-u256-a | eval8 | R19 | M | D02 | d1024 | ctx65k | F234 | K22/39768 | succeeded |
| cg169-p65-d1024-65x4g-u32-a | eval8 | R19 | M | D02 | d1024 | ctx65k | F234 | K22/39544 | succeeded |
| cg169-p65-d1024-65x4g-u512-a | eval8 | R19 | M | D02 | d1024 | ctx65k | F234 | K22/40024 | succeeded |
| cg169-p65-d1024-65x4g-u64-a | eval8 | R19 | M | D02 | d1024 | ctx65k | F234 | K22/39576 | succeeded |
| cg169-p65-d1024-65x4g-u8-a | eval8 | R19 | M | D02 | d1024 | ctx65k | F234 | K22/39520 | succeeded |
| cg169-p65-d1024-65x4gr-u1024-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F193 | K22/40536 | succeeded |
| cg169-p65-d1024-65x4gr-u128-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F193 | K22/39640 | succeeded |
| cg169-p65-d1024-65x4gr-u1429-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F237 | K27/40941 | succeeded |
| cg169-p65-d1024-65x4gr-u256-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F193 | K22/39768 | succeeded |
| cg169-p65-d1024-65x4h-u128-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F238 | K28/30936 | succeeded |
| cg169-p65-d1024-65x4h-u256-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F238 | K28/31064 | succeeded |
| cg169-p65-d1024-65x4h-u32-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F238 | K28/30840 | succeeded |
| cg169-p65-d1024-65x4h-u512-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F238 | K28/31320 | succeeded |
| cg169-p65-d1024-65x4h-u64-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F238 | K28/30872 | succeeded |
| cg169-p65-d1024-65x4h-u8-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F238 | K28/30816 | succeeded |
| cg169-p65-d1024-65x4l2025-u128-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F213 | K23/39640 | succeeded |
| cg169-p65-d1024-65x4s-u1024-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F231 | K19/40536 | succeeded |
| cg169-p65-d1024-65x4s-u128-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F231 | K19/39640 | succeeded |
| cg169-p65-d1024-65x4s-u1429-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F238 | K26/40941 | succeeded |
| cg169-p65-d1024-65x4s-u256-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F231 | K19/39768 | succeeded |
| cg169-p65-d1024-65x4s-u32-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F231 | K19/39544 | succeeded |
| cg169-p65-d1024-65x4s-u512-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F231 | K19/40024 | succeeded |
| cg169-p65-d1024-65x4s-u64-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F231 | K19/39576 | succeeded |
| cg169-p65-d1024-65x4s-u8-a | eval11 | R19 | M | D02 | d1024 | ctx65k | F231 | K19/39520 | succeeded |
| cg169-p65-d1536-65x16-u128-a | eval11 | R16 | M | D02 | d1536 | ctx65k | F231 | K34/117514 | succeeded |
| cg169-p65-d1536-65x16-u256-a | eval11 | R16 | M | D02 | d1536 | ctx65k | F238 | K33/117642 | succeeded |
| cg169-p65-d1536-65x16-u32-a | eval11 | R16 | M | D02 | d1536 | ctx65k | F231 | K34/117418 | succeeded |
| cg169-p65-d1536-65x16-u64-a | eval11 | R16 | M | D02 | d1536 | ctx65k | F231 | K34/117450 | succeeded |
| cg169-p65-d1536-65x16-u8-a | eval11 | R16 | M | D02 | d1536 | ctx65k | F231 | K34/117394 | succeeded |
| cg169-p65-d1536-65x4-u1024-a | eval11 | R16 | M | D02 | d1536 | ctx65k | F238 | K35/118410 | succeeded |
| cg169-p65-d1536-65x4-u128-a | eval11 | R16 | M | D02 | d1536 | ctx65k | F231 | K36/117514 | succeeded |
| cg169-p65-d1536-65x4-u256-a | eval11 | R16 | M | D02 | d1536 | ctx65k | F238 | K35/117642 | succeeded |
| cg169-p65-d1536-65x4-u32-a | eval11 | R16 | M | D02 | d1536 | ctx65k | F231 | K36/117418 | succeeded |
| cg169-p65-d1536-65x4-u512-a | eval11 | R16 | M | D02 | d1536 | ctx65k | F238 | K35/117898 | succeeded |
| cg169-p65-d1536-65x4-u64-a | eval11 | R16 | M | D02 | d1536 | ctx65k | F231 | K36/117450 | succeeded |
| cg169-p65-d1536-65x4-u8-a | eval11 | R16 | M | D02 | d1536 | ctx65k | F231 | K36/117394 | succeeded |
| cg169-p65-d1536-65x4a10-u128-a | eval11 | R16 | M | D02 | d1536 | ctx65k | F33 | K36/117514 | succeeded |
| cg169-p65-d2048-65x16-u128-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F238 | K43/222964 | succeeded |
| cg169-p65-d2048-65x16-u256-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F238 | K43/223092 | succeeded |
| cg169-p65-d2048-65x16-u32-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F231 | K43/222868 | succeeded |
| cg169-p65-d2048-65x16-u512-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F238 | K43/223348 | succeeded |
| cg169-p65-d2048-65x16-u64-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F231 | K43/222900 | succeeded |
| cg169-p65-d2048-65x16-u8-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F231 | K43/222844 | succeeded |
| cg169-p65-d2048-65x16g-u1024-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F235 | K42/223860 | succeeded |
| cg169-p65-d2048-65x16g-u128-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F235 | K44/222964 | succeeded |
| cg169-p65-d2048-65x16g-u2048-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F235 | K42/224884 | succeeded |
| cg169-p65-d2048-65x16g-u256-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F235 | K44/223092 | succeeded |
| cg169-p65-d2048-65x16g-u32-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F235 | K44/222868 | succeeded |
| cg169-p65-d2048-65x16g-u512-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F235 | K44/223348 | succeeded |
| cg169-p65-d2048-65x16g-u64-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F235 | K44/222900 | succeeded |
| cg169-p65-d2048-65x16g-u8-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F235 | K44/222844 | succeeded |
| cg169-p65-d2048-65x16gd4k-u1024-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F235 | K41/221812 | succeeded |
| cg169-p65-d2048-65x16gd4k-u128-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F235 | K41/220916 | succeeded |
| cg169-p65-d2048-65x16gd4k-u256-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F235 | K41/221044 | succeeded |
| cg169-p65-d2048-65x16gd4k-u32-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F235 | K41/220820 | succeeded |
| cg169-p65-d2048-65x16gd4k-u384-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F235 | K41/221172 | succeeded |
| cg169-p65-d2048-65x16gd4k-u512-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F235 | K41/221300 | succeeded |
| cg169-p65-d2048-65x16gd4k-u64-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F235 | K41/220852 | succeeded |
| cg169-p65-d2048-65x16gd4k-u768-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F235 | K41/221556 | succeeded |
| cg169-p65-d2048-65x16gd4k-u8-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F235 | K41/220796 | succeeded |
| cg169-p65-d2048-65x16gr-u1024-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F211 | K42/223860 | succeeded |
| cg169-p65-d2048-65x16gr-u128-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F193 | K44/222964 | succeeded |
| cg169-p65-d2048-65x16gr-u2048-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F211 | K42/224884 | succeeded |
| cg169-p65-d2048-65x16gr-u256-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F193 | K44/223092 | succeeded |
| cg169-p65-d2048-65x16gr-u512-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F237 | K44/223348 | succeeded |
| cg169-p65-d2048-65x4-u128-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F238 | K45/222964 | succeeded |
| cg169-p65-d2048-65x4-u256-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F238 | K45/223092 | succeeded |
| cg169-p65-d2048-65x4-u32-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F238 | K45/222868 | succeeded |
| cg169-p65-d2048-65x4-u512-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F238 | K45/223348 | succeeded |
| cg169-p65-d2048-65x4-u64-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F238 | K45/222900 | succeeded |
| cg169-p65-d2048-65x4-u8-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F238 | K45/222844 | succeeded |
| cg169-p65-d2048-65x4a10-u512-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F33 | K45/223348 | succeeded |
| cg169-p65-d2048-65x4g-u128-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F235 | K46/222964 | succeeded |
| cg169-p65-d2048-65x4g-u256-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F235 | K46/223092 | succeeded |
| cg169-p65-d2048-65x4g-u32-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F234 | K46/222868 | succeeded |
| cg169-p65-d2048-65x4g-u512-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F235 | K46/223348 | succeeded |
| cg169-p65-d2048-65x4g-u64-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F234 | K46/222900 | succeeded |
| cg169-p65-d2048-65x4g-u8-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F234 | K46/222844 | succeeded |
| cg169-p65-d2048-65x4gr-u128-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F193 | K46/222964 | succeeded |
| cg169-p65-d2048-65x4gr-u256-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F193 | K46/223092 | succeeded |
| cg169-p65-d2048-65x4gr-u512-a | eval11 | R13 | M | D02 | d2048 | ctx65k | F193 | K46/223348 | succeeded |
| cg169-p65-d512-65x1-u128-a | eval4 | R19 | M | D02 | d512 | ctx65k | F231 | K64/5211 | succeeded |
| cg169-p65-d512-65x1-u32-a | eval4 | R19 | M | D02 | d512 | ctx65k | F231 | K64/5115 | succeeded |
| cg169-p65-d512-65x1-u64-a | eval4 | R19 | M | D02 | d512 | ctx65k | F231 | K64/5147 | succeeded |
| cg169-p65-d512-65x1-u8-a | eval4 | R19 | M | D02 | d512 | ctx65k | F231 | K64/5091 | succeeded |
| cg169-p65-d512-65x16-u128-a | eval4 | R19 | M | D02 | d512 | ctx65k | F231 | K65/5211 | succeeded |
| cg169-p65-d512-65x16-u32-a | eval4 | R19 | M | D02 | d512 | ctx65k | F231 | K65/5115 | succeeded |
| cg169-p65-d512-65x16-u64-a | eval4 | R19 | M | D02 | d512 | ctx65k | F231 | K65/5147 | succeeded |
| cg169-p65-d512-65x16-u8-a | eval4 | R19 | M | D02 | d512 | ctx65k | F231 | K65/5091 | succeeded |
| cg169-p65-d512-65x16g-u128-a | eval6 | R19 | M | D02 | d512 | ctx65k | F169 | K66/5211 | succeeded |
| cg169-p65-d512-65x16g-u32-a | eval6 | R19 | M | D02 | d512 | ctx65k | F169 | K66/5115 | succeeded |
| cg169-p65-d512-65x16g-u64-a | eval6 | R19 | M | D02 | d512 | ctx65k | F169 | K66/5147 | succeeded |
| cg169-p65-d512-65x16g-u8-a | eval6 | R19 | M | D02 | d512 | ctx65k | F169 | K66/5091 | succeeded |
| cg169-p65-d512-65x16gs-u128-a | eval6 | R19 | M | D02 | d512 | ctx65k | F231 | K66/5211 | succeeded |
| cg169-p65-d512-65x16sg-u128-a | eval6 | R19 | M | D02 | d512 | ctx65k | F233 | K65/5211 | succeeded |
| cg169-p65-d512-65x4-u128-a | eval8 | R19 | M | D02 | d512 | ctx65k | F231 | K67/5211 | succeeded |
| cg169-p65-d512-65x4f-u128-a | eval11 | R19 | M | D02 | d512 | ctx65k | F231 | K68/5211 | succeeded |
| cg169-p65-d512-65x4f-u184-a | eval11 | R19 | M | D02 | d512 | ctx65k | F231 | K68/5267 | succeeded |
| cg169-p65-d512-65x4f-u32-a | eval11 | R19 | M | D02 | d512 | ctx65k | F231 | K68/5115 | succeeded |
| cg169-p65-d512-65x4f-u64-a | eval11 | R19 | M | D02 | d512 | ctx65k | F231 | K68/5147 | succeeded |
| cg169-p65-d512-65x4f-u8-a | eval11 | R19 | M | D02 | d512 | ctx65k | F231 | K68/5091 | succeeded |
| cg169-p65-d512-65x4fg-u128-a | eval11 | R19 | M | D02 | d512 | ctx65k | F234 | K69/5211 | succeeded |
| cg169-p65-d512-65x4fg-u184-a | eval11 | R19 | M | D02 | d512 | ctx65k | F234 | K69/5267 | succeeded |
| cg169-p65-d512-65x4fg-u32-a | eval11 | R19 | M | D02 | d512 | ctx65k | F234 | K69/5115 | succeeded |
| cg169-p65-d512-65x4fg-u64-a | eval11 | R19 | M | D02 | d512 | ctx65k | F234 | K69/5147 | succeeded |
| cg169-p65-d512-65x4fg-u8-a | eval11 | R19 | M | D02 | d512 | ctx65k | F234 | K69/5091 | succeeded |
| cg169-p65-d512-65x4fgr-u128-a | eval11 | R19 | M | D02 | d512 | ctx65k | F193 | K69/5211 | succeeded |
| cg169-p65-d512-65x4fgr-u184-a | eval11 | R19 | M | D02 | d512 | ctx65k | F193 | K69/5267 | succeeded |
| cg169-p65-d512-65x64-u128-a | eval8 | R19 | M | D02 | d512 | ctx65k | F231 | K70/5211 | succeeded |
| cg169-p65-d768-65x1-u128-a | eval8 | R19 | M | D02 | d768 | ctx65k | F231 | K78/14897 | succeeded |
| cg169-p65-d768-65x1-u256-a | eval8 | R19 | M | D02 | d768 | ctx65k | F231 | K79/15025 | succeeded |
| cg169-p65-d768-65x1-u32-a | eval8 | R19 | M | D02 | d768 | ctx65k | F231 | K78/14801 | succeeded |
| cg169-p65-d768-65x1-u384-a | eval8 | R19 | M | D02 | d768 | ctx65k | F231 | K79/15153 | succeeded |
| cg169-p65-d768-65x1-u64-a | eval8 | R19 | M | D02 | d768 | ctx65k | F231 | K78/14833 | succeeded |
| cg169-p65-d768-65x1-u8-a | eval8 | R19 | M | D02 | d768 | ctx65k | F231 | K78/14777 | succeeded |
| cg169-p65-d768-65x16-u128-a | eval8 | R19 | M | D02 | d768 | ctx65k | F231 | K90/14897 | succeeded |
| cg169-p65-d768-65x16-u256-a | eval8 | R19 | M | D02 | d768 | ctx65k | F231 | K90/15025 | succeeded |
| cg169-p65-d768-65x16-u32-a | eval8 | R19 | M | D02 | d768 | ctx65k | F231 | K90/14801 | succeeded |
| cg169-p65-d768-65x16-u384-a | eval8 | R19 | M | D02 | d768 | ctx65k | F231 | K90/15153 | succeeded |
| cg169-p65-d768-65x16-u512-a | eval11 | R19 | M | D02 | d768 | ctx65k | F238 | K93/15281 | succeeded |
| cg169-p65-d768-65x16-u534-a | eval11 | R19 | M | D02 | d768 | ctx65k | F238 | K93/15303 | succeeded |
| cg169-p65-d768-65x16-u64-a | eval8 | R19 | M | D02 | d768 | ctx65k | F231 | K90/14833 | succeeded |
| cg169-p65-d768-65x16-u8-a | eval8 | R19 | M | D02 | d768 | ctx65k | F231 | K90/14777 | succeeded |
| cg169-p65-d768-65x16g-u128-a | eval8 | R19 | M | D02 | d768 | ctx65k | F234 | K82/14897 | succeeded |
| cg169-p65-d768-65x16g-u256-a | eval8 | R19 | M | D02 | d768 | ctx65k | F234 | K91/15025 | succeeded |
| cg169-p65-d768-65x16g-u32-a | eval8 | R19 | M | D02 | d768 | ctx65k | F234 | K82/14801 | succeeded |
| cg169-p65-d768-65x16g-u384-a | eval8 | R19 | M | D02 | d768 | ctx65k | F234 | K91/15153 | succeeded |
| cg169-p65-d768-65x16g-u512-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K94/15281 | succeeded |
| cg169-p65-d768-65x16g-u534-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K94/15303 | succeeded |
| cg169-p65-d768-65x16g-u64-a | eval8 | R19 | M | D02 | d768 | ctx65k | F234 | K82/14833 | succeeded |
| cg169-p65-d768-65x16g-u8-a | eval8 | R19 | M | D02 | d768 | ctx65k | F234 | K82/14777 | succeeded |
| cg169-p65-d768-65x16gd4k-u128-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K96/11548 | succeeded |
| cg169-p65-d768-65x16gd4k-u256-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K96/11676 | succeeded |
| cg169-p65-d768-65x16gd4k-u32-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K96/11452 | succeeded |
| cg169-p65-d768-65x16gd4k-u384-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K96/11804 | succeeded |
| cg169-p65-d768-65x16gd4k-u512-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K96/11932 | succeeded |
| cg169-p65-d768-65x16gd4k-u64-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K96/11484 | succeeded |
| cg169-p65-d768-65x16gd4k-u768-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K96/12188 | succeeded |
| cg169-p65-d768-65x16gd4k-u8-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K96/11428 | succeeded |
| cg169-p65-d768-65x16gd4kadam-u128-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K86/11548 | succeeded |
| cg169-p65-d768-65x16gd4kadam-u256-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K86/11676 | succeeded |
| cg169-p65-d768-65x16gd4kadam-u32-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K86/11452 | succeeded |
| cg169-p65-d768-65x16gd4kadam-u64-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K86/11484 | succeeded |
| cg169-p65-d768-65x16gd4kadam-u8-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K86/11428 | succeeded |
| cg169-p65-d768-65x16gd4kadamr-u256-a | eval11 | R19 | M | D02 | d768 | ctx65k | F211 | K86/11676 | succeeded |
| cg169-p65-d768-65x16gd4kall-u128-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K89/11548 | succeeded |
| cg169-p65-d768-65x16gd4kall-u256-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K89/11676 | succeeded |
| cg169-p65-d768-65x16gd4kall-u32-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K89/11452 | succeeded |
| cg169-p65-d768-65x16gd4kall-u64-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K89/11484 | succeeded |
| cg169-p65-d768-65x16gd4kall-u8-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K89/11428 | succeeded |
| cg169-p65-d768-65x16gd4kallr-u256-a | eval11 | R19 | M | D02 | d768 | ctx65k | F211 | K89/11676 | succeeded |
| cg169-p65-d768-65x16gd4kbank-u128-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K87/11548 | succeeded |
| cg169-p65-d768-65x16gd4kbank-u256-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K87/11676 | succeeded |
| cg169-p65-d768-65x16gd4kbank-u32-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K87/11452 | succeeded |
| cg169-p65-d768-65x16gd4kbank-u64-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K87/11484 | succeeded |
| cg169-p65-d768-65x16gd4kbank-u8-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K87/11428 | succeeded |
| cg169-p65-d768-65x16gd4kbankr-u256-a | eval11 | R19 | M | D02 | d768 | ctx65k | F211 | K87/11676 | succeeded |
| cg169-p65-d768-65x16gd4kboth-u128-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K88/11548 | succeeded |
| cg169-p65-d768-65x16gd4kboth-u256-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K88/11676 | succeeded |
| cg169-p65-d768-65x16gd4kboth-u32-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K88/11452 | succeeded |
| cg169-p65-d768-65x16gd4kboth-u64-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K88/11484 | succeeded |
| cg169-p65-d768-65x16gd4kboth-u8-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K88/11428 | succeeded |
| cg169-p65-d768-65x16gd4kbothr-u256-a | eval11 | R19 | M | D02 | d768 | ctx65k | F211 | K88/11676 | succeeded |
| cg169-p65-d768-65x16gd4kdstadaptive-u32-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K80/11452 | running |
| cg169-p65-d768-65x16gd4kdstadaptive-u8-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K80/11428 | running |
| cg169-p65-d768-65x16gd4kqb-u128-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K81/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqb-u32-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K81/11452 | succeeded |
| cg169-p65-d768-65x16gd4kqb-u64-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K81/11484 | succeeded |
| cg169-p65-d768-65x16gd4kqb-u8-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K81/11428 | succeeded |
| cg169-p65-d768-65x16gd4kr-u256-a | eval11 | R19 | M | D02 | d768 | ctx65k | F211 | K96/11676 | succeeded |
| cg169-p65-d768-65x16gd4kr-u384-a | eval11 | R19 | M | D02 | d768 | ctx65k | F211 | K96/11804 | succeeded |
| cg169-p65-d768-65x16gd4kr-u512-a | eval11 | R19 | M | D02 | d768 | ctx65k | F211 | K96/11932 | succeeded |
| cg169-p65-d768-65x16gd4kr-u768-a | eval11 | R19 | M | D02 | d768 | ctx65k | F211 | K96/12188 | succeeded |
| cg169-p65-d768-65x16gh-u128-a | eval11 | R19 | M | D02 | d768 | ctx65k | F234 | K83/14897 | succeeded |
| cg169-p65-d768-65x16gh-u32-a | eval11 | R19 | M | D02 | d768 | ctx65k | F234 | K83/14801 | succeeded |
| cg169-p65-d768-65x16gh-u64-a | eval11 | R19 | M | D02 | d768 | ctx65k | F234 | K83/14833 | succeeded |
| cg169-p65-d768-65x16gh-u8-a | eval11 | R19 | M | D02 | d768 | ctx65k | F234 | K83/14777 | succeeded |
| cg169-p65-d768-65x16ghr-u128-a | eval11 | R19 | M | D02 | d768 | ctx65k | F236 | K83/14897 | succeeded |
| cg169-p65-d768-65x16gn-u128-a | eval11 | R19 | M | D02 | d768 | ctx65k | F234 | K84/14897 | succeeded |
| cg169-p65-d768-65x16gn-u32-a | eval11 | R19 | M | D02 | d768 | ctx65k | F234 | K84/14801 | succeeded |
| cg169-p65-d768-65x16gn-u64-a | eval11 | R19 | M | D02 | d768 | ctx65k | F234 | K84/14833 | succeeded |
| cg169-p65-d768-65x16gn-u8-a | eval11 | R19 | M | D02 | d768 | ctx65k | F234 | K84/14777 | succeeded |
| cg169-p65-d768-65x16gnr-u128-a | eval11 | R19 | M | D02 | d768 | ctx65k | F236 | K84/14897 | succeeded |
| cg169-p65-d768-65x16gp128-u128-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K95/11676 | succeeded |
| cg169-p65-d768-65x16gp128-u256-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K95/11804 | succeeded |
| cg169-p65-d768-65x16gp128-u32-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K95/11580 | succeeded |
| cg169-p65-d768-65x16gp128-u384-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K95/11932 | succeeded |
| cg169-p65-d768-65x16gp128-u512-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K95/12060 | succeeded |
| cg169-p65-d768-65x16gp128-u64-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K95/11612 | succeeded |
| cg169-p65-d768-65x16gp128-u640-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K95/12188 | succeeded |
| cg169-p65-d768-65x16gp128-u8-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K95/11556 | succeeded |
| cg169-p65-d768-65x16gp128r-u256-a | eval11 | R19 | M | D02 | d768 | ctx65k | F211 | K95/11804 | succeeded |
| cg169-p65-d768-65x16gp128r-u384-a | eval11 | R19 | M | D02 | d768 | ctx65k | F211 | K95/11932 | succeeded |
| cg169-p65-d768-65x16gp256-u128-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K92/11804 | succeeded |
| cg169-p65-d768-65x16gp256-u256-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K92/11932 | succeeded |
| cg169-p65-d768-65x16gp256-u32-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K92/11708 | succeeded |
| cg169-p65-d768-65x16gp256-u512-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K92/12188 | succeeded |
| cg169-p65-d768-65x16gp256-u64-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K92/11740 | succeeded |
| cg169-p65-d768-65x16gp256-u8-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K92/11684 | succeeded |
| cg169-p65-d768-65x16gr-u128-a | eval11 | R19 | M | D02 | d768 | ctx65k | F193 | K82/14897 | succeeded |
| cg169-p65-d768-65x16gr-u256-a | eval11 | R19 | M | D02 | d768 | ctx65k | F211 | K91/15025 | succeeded |
| cg169-p65-d768-65x16gr-u512-a | eval11 | R19 | M | D02 | d768 | ctx65k | F211 | K94/15281 | succeeded |
| cg169-p65-d768-65x16gr-u534-a | eval11 | R19 | M | D02 | d768 | ctx65k | F237 | K94/15303 | succeeded |
| cg169-p65-d768-65x16gw-u128-a | eval11 | R19 | M | D02 | d768 | ctx65k | F234 | K85/14897 | succeeded |
| cg169-p65-d768-65x16gw-u32-a | eval11 | R19 | M | D02 | d768 | ctx65k | F234 | K85/14801 | succeeded |
| cg169-p65-d768-65x16gw-u64-a | eval11 | R19 | M | D02 | d768 | ctx65k | F234 | K85/14833 | succeeded |
| cg169-p65-d768-65x16gw-u8-a | eval11 | R19 | M | D02 | d768 | ctx65k | F234 | K85/14777 | succeeded |
| cg169-p65-d768-65x16gwr-u128-a | eval11 | R19 | M | D02 | d768 | ctx65k | F236 | K85/14897 | succeeded |
| cg169-p65-d768-65x4-u128-a | eval8 | R19 | M | D02 | d768 | ctx65k | F231 | K97/14897 | succeeded |
| cg169-p65-d768-65x4-u256-a | eval8 | R19 | M | D02 | d768 | ctx65k | F231 | K105/15025 | succeeded |
| cg169-p65-d768-65x4-u32-a | eval8 | R19 | M | D02 | d768 | ctx65k | F231 | K97/14801 | succeeded |
| cg169-p65-d768-65x4-u384-a | eval8 | R19 | M | D02 | d768 | ctx65k | F231 | K105/15153 | succeeded |
| cg169-p65-d768-65x4-u512-a | eval11 | R19 | M | D02 | d768 | ctx65k | F238 | K109/15281 | succeeded |
| cg169-p65-d768-65x4-u534-a | eval11 | R19 | M | D02 | d768 | ctx65k | F238 | K109/15303 | succeeded |
| cg169-p65-d768-65x4-u64-a | eval8 | R19 | M | D02 | d768 | ctx65k | F231 | K97/14833 | succeeded |
| cg169-p65-d768-65x4-u8-a | eval8 | R19 | M | D02 | d768 | ctx65k | F231 | K97/14777 | succeeded |
| cg169-p65-d768-65x4a10-u256-a | eval11 | R19 | M | D02 | d768 | ctx65k | F33 | K105/15025 | succeeded |
| cg169-p65-d768-65x4a5-u256-a | eval11 | R19 | M | D02 | d768 | ctx65k | F32 | K105/15025 | succeeded |
| cg169-p65-d768-65x4d4k-u128-a | eval11 | R19 | M | D02 | d768 | ctx65k | F238 | K111/11548 | succeeded |
| cg169-p65-d768-65x4d4k-u256-a | eval11 | R19 | M | D02 | d768 | ctx65k | F238 | K111/11676 | succeeded |
| cg169-p65-d768-65x4d4k-u32-a | eval11 | R19 | M | D02 | d768 | ctx65k | F238 | K111/11452 | succeeded |
| cg169-p65-d768-65x4d4k-u384-a | eval11 | R19 | M | D02 | d768 | ctx65k | F238 | K111/11804 | succeeded |
| cg169-p65-d768-65x4d4k-u512-a | eval11 | R19 | M | D02 | d768 | ctx65k | F238 | K111/11932 | succeeded |
| cg169-p65-d768-65x4d4k-u64-a | eval11 | R19 | M | D02 | d768 | ctx65k | F238 | K111/11484 | succeeded |
| cg169-p65-d768-65x4d4k-u768-a | eval11 | R19 | M | D02 | d768 | ctx65k | F238 | K111/12188 | succeeded |
| cg169-p65-d768-65x4d4k-u8-a | eval11 | R19 | M | D02 | d768 | ctx65k | F238 | K111/11428 | succeeded |
| cg169-p65-d768-65x4e-u128-a | eval11 | R19 | M | D02 | d768 | ctx65k | F236 | K98/14897 | succeeded |
| cg169-p65-d768-65x4e-u32-a | eval11 | R19 | M | D02 | d768 | ctx65k | F236 | K98/14801 | succeeded |
| cg169-p65-d768-65x4e-u64-a | eval11 | R19 | M | D02 | d768 | ctx65k | F236 | K98/14833 | succeeded |
| cg169-p65-d768-65x4e-u8-a | eval11 | R19 | M | D02 | d768 | ctx65k | F236 | K98/14777 | succeeded |
| cg169-p65-d768-65x4g-u128-a | eval8 | R19 | M | D02 | d768 | ctx65k | F234 | K99/14897 | succeeded |
| cg169-p65-d768-65x4g-u256-a | eval8 | R19 | M | D02 | d768 | ctx65k | F234 | K107/15025 | succeeded |
| cg169-p65-d768-65x4g-u32-a | eval8 | R19 | M | D02 | d768 | ctx65k | F234 | K99/14801 | succeeded |
| cg169-p65-d768-65x4g-u384-a | eval8 | R19 | M | D02 | d768 | ctx65k | F234 | K107/15153 | succeeded |
| cg169-p65-d768-65x4g-u512-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K110/15281 | succeeded |
| cg169-p65-d768-65x4g-u534-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K110/15303 | succeeded |
| cg169-p65-d768-65x4g-u64-a | eval8 | R19 | M | D02 | d768 | ctx65k | F234 | K99/14833 | succeeded |
| cg169-p65-d768-65x4g-u8-a | eval8 | R19 | M | D02 | d768 | ctx65k | F234 | K99/14777 | succeeded |
| cg169-p65-d768-65x4gp-u128-a | eval11 | R19 | M | D02 | d768 | ctx65k | F234 | K100/14897 | succeeded |
| cg169-p65-d768-65x4gp-u32-a | eval11 | R19 | M | D02 | d768 | ctx65k | F234 | K100/14801 | succeeded |
| cg169-p65-d768-65x4gp-u64-a | eval11 | R19 | M | D02 | d768 | ctx65k | F234 | K100/14833 | succeeded |
| cg169-p65-d768-65x4gp-u8-a | eval11 | R19 | M | D02 | d768 | ctx65k | F234 | K100/14777 | succeeded |
| cg169-p65-d768-65x4gpr-u128-a | eval11 | R19 | M | D02 | d768 | ctx65k | F193 | K100/14897 | succeeded |
| cg169-p65-d768-65x4gpre4-u128-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K101/14897 | succeeded |
| cg169-p65-d768-65x4gpre4-u32-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K101/14801 | succeeded |
| cg169-p65-d768-65x4gpre4-u64-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K101/14833 | succeeded |
| cg169-p65-d768-65x4gpre4-u8-a | eval11 | R19 | M | D02 | d768 | ctx65k | F235 | K101/14777 | succeeded |
| cg169-p65-d768-65x4gpre4r-u128-a | eval11 | R19 | M | D02 | d768 | ctx65k | F237 | K101/14897 | succeeded |
| cg169-p65-d768-65x4gr-u128-a | eval11 | R19 | M | D02 | d768 | ctx65k | F193 | K99/14897 | succeeded |
| cg169-p65-d768-65x4gr-u256-a | eval11 | R19 | M | D02 | d768 | ctx65k | F193 | K107/15025 | succeeded |
| cg169-p65-d768-65x4gr-u384-a | eval11 | R19 | M | D02 | d768 | ctx65k | F193 | K107/15153 | succeeded |
| cg169-p65-d768-65x4gr-u534-a | eval11 | R19 | M | D02 | d768 | ctx65k | F237 | K110/15303 | succeeded |
| cg169-p65-d768-65x4grdm-u128-a | eval13 | R19 | M | D02 | d768 | ctx65k | F194 | K99/14897 | succeeded |
| cg169-p65-d768-65x4grdp-u128-a | eval13 | R19 | M | D02 | d768 | ctx65k | F195 | K99/14897 | succeeded |
| cg169-p65-d768-65x4grqh0-u128-a | adapter2 | R19 | M | D02 | d768 | ctx65k | F196 | K99/14897 | succeeded |
| cg169-p65-d768-65x4grqh128-u128-a | adapter2 | R19 | M | D02 | d768 | ctx65k | F197 | K99/14897 | succeeded |
| cg169-p65-d768-65x4grqh32-u128-a | adapter2 | R19 | M | D02 | d768 | ctx65k | F198 | K99/14897 | succeeded |
| cg169-p65-d768-65x4grqh512-u128-a | adapter2 | R19 | M | D02 | d768 | ctx65k | F199 | K99/14897 | succeeded |
| cg169-p65-d768-65x4grql128-u128-a | adapter2 | R19 | M | D02 | d768 | ctx65k | F200 | K99/14897 | succeeded |
| cg169-p65-d768-65x4grql32-u128-a | adapter2 | R19 | M | D02 | d768 | ctx65k | F201 | K99/14897 | succeeded |
| cg169-p65-d768-65x4grql512-u128-a | adapter2 | R19 | M | D02 | d768 | ctx65k | F202 | K99/14897 | succeeded |
| cg169-p65-d768-65x4grqs0-u128-a | adapter2 | R19 | M | D02 | d768 | ctx65k | F203 | K99/14897 | succeeded |
| cg169-p65-d768-65x4grqs128-u128-a | adapter2 | R19 | M | D02 | d768 | ctx65k | F204 | K99/14897 | succeeded |
| cg169-p65-d768-65x4grqs32-u128-a | adapter2 | R19 | M | D02 | d768 | ctx65k | F205 | K99/14897 | succeeded |
| cg169-p65-d768-65x4grqs512-u128-a | adapter2 | R19 | M | D02 | d768 | ctx65k | F206 | K99/14897 | succeeded |
| cg169-p65-d768-65x4grum-u128-a | eval13 | R19 | M | D02 | d768 | ctx65k | F207 | K99/14897 | succeeded |
| cg169-p65-d768-65x4grup-u128-a | eval13 | R19 | M | D02 | d768 | ctx65k | F208 | K99/14897 | succeeded |
| cg169-p65-d768-65x4grzh0-u128-a | adapter3 | R19 | M | D02 | d768 | ctx65k | F196 | K99/14897 | succeeded |
| cg169-p65-d768-65x4grzh128-u128-a | adapter3 | R19 | M | D02 | d768 | ctx65k | F197 | K99/14897 | succeeded |
| cg169-p65-d768-65x4grzh32-u128-a | adapter3 | R19 | M | D02 | d768 | ctx65k | F198 | K99/14897 | succeeded |
| cg169-p65-d768-65x4grzh512-u128-a | adapter3 | R19 | M | D02 | d768 | ctx65k | F199 | K99/14897 | succeeded |
| cg169-p65-d768-65x4grzl128-u128-a | adapter3 | R19 | M | D02 | d768 | ctx65k | F200 | K99/14897 | succeeded |
| cg169-p65-d768-65x4grzl32-u128-a | adapter3 | R19 | M | D02 | d768 | ctx65k | F201 | K99/14897 | succeeded |
| cg169-p65-d768-65x4grzl512-u128-a | adapter3 | R19 | M | D02 | d768 | ctx65k | F202 | K99/14897 | succeeded |
| cg169-p65-d768-65x4grzs0-u128-a | adapter3 | R19 | M | D02 | d768 | ctx65k | F203 | K99/14897 | succeeded |
| cg169-p65-d768-65x4grzs128-u128-a | adapter3 | R19 | M | D02 | d768 | ctx65k | F204 | K99/14897 | succeeded |
| cg169-p65-d768-65x4grzs32-u128-a | adapter3 | R19 | M | D02 | d768 | ctx65k | F205 | K99/14897 | succeeded |
| cg169-p65-d768-65x4grzs512-u128-a | adapter3 | R19 | M | D02 | d768 | ctx65k | F206 | K99/14897 | succeeded |
| cg169-p65-d768-65x4gs-u128-a | eval11 | R19 | M | D02 | d768 | ctx65k | F234 | K106/14897 | succeeded |
| cg169-p65-d768-65x4gs-u384-a | eval11 | R19 | M | D02 | d768 | ctx65k | F234 | K106/15153 | succeeded |
| cg169-p65-d768-65x4gsr-u128-a | eval11 | R19 | M | D02 | d768 | ctx65k | F193 | K106/14897 | succeeded |
| cg169-p65-d768-65x4gsr-u384-a | eval11 | R19 | M | D02 | d768 | ctx65k | F193 | K106/15153 | succeeded |
| cg169-p65-d768-65x4gt-u128-a | eval11 | R19 | M | D02 | d768 | ctx65k | F234 | K103/14897 | succeeded |
| cg169-p65-d768-65x4gt-u32-a | eval11 | R19 | M | D02 | d768 | ctx65k | F234 | K103/14801 | succeeded |
| cg169-p65-d768-65x4gt-u64-a | eval11 | R19 | M | D02 | d768 | ctx65k | F234 | K103/14833 | succeeded |
| cg169-p65-d768-65x4gt-u8-a | eval11 | R19 | M | D02 | d768 | ctx65k | F234 | K103/14777 | succeeded |
| cg169-p65-d768-65x4gw-u128-a | eval11 | R19 | M | D02 | d768 | ctx65k | F234 | K102/14897 | succeeded |
| cg169-p65-d768-65x4gw-u32-a | eval11 | R19 | M | D02 | d768 | ctx65k | F234 | K102/14801 | succeeded |
| cg169-p65-d768-65x4gw-u64-a | eval11 | R19 | M | D02 | d768 | ctx65k | F234 | K102/14833 | succeeded |
| cg169-p65-d768-65x4gw-u8-a | eval11 | R19 | M | D02 | d768 | ctx65k | F234 | K102/14777 | succeeded |
| cg169-p65-d768-65x4gwr-u128-a | eval11 | R19 | M | D02 | d768 | ctx65k | F236 | K102/14897 | succeeded |
| cg169-p65-d768-65x4h-u128-a | eval11 | R19 | M | D02 | d768 | ctx65k | F238 | K108/11804 | succeeded |
| cg169-p65-d768-65x4h-u256-a | eval11 | R19 | M | D02 | d768 | ctx65k | F238 | K108/11932 | succeeded |
| cg169-p65-d768-65x4h-u32-a | eval11 | R19 | M | D02 | d768 | ctx65k | F238 | K108/11708 | succeeded |
| cg169-p65-d768-65x4h-u512-a | eval11 | R19 | M | D02 | d768 | ctx65k | F238 | K108/12188 | succeeded |
| cg169-p65-d768-65x4h-u64-a | eval11 | R19 | M | D02 | d768 | ctx65k | F238 | K108/11740 | succeeded |
| cg169-p65-d768-65x4h-u8-a | eval11 | R19 | M | D02 | d768 | ctx65k | F238 | K108/11684 | succeeded |
| cg169-p65-d768-65x4l2025-u256-a | eval11 | R19 | M | D02 | d768 | ctx65k | F213 | K105/15025 | succeeded |
| cg169-p65-d768-65x4r-u256-a | eval11 | R19 | M | D02 | d768 | ctx65k | F193 | K105/15025 | succeeded |
| cg169-p65-d768-65x4s-u128-a | eval11 | R19 | M | D02 | d768 | ctx65k | F231 | K104/14897 | succeeded |
| cg169-p65-d768-65x4s-u384-a | eval11 | R19 | M | D02 | d768 | ctx65k | F231 | K104/15153 | succeeded |
| cg169-pa65-d1024-65x16gr-u1024-a | eval11 | R19 | M | D03 | d1024 | ctx65k | F178 | K11/40536 | succeeded |
| cg169-pa65-d1024-65x16gr-u256-a | eval11 | R19 | M | D03 | d1024 | ctx65k | F178 | K11/39768 | succeeded |
| cg169-pa65-d1024-65x16gsr-u1024-a | eval11 | R19 | M | D03 | d1024 | ctx65k | F178 | K10/40536 | succeeded |
| cg169-pa65-d1024-65x16gsr-u1429-a | eval11 | R19 | M | D03 | d1024 | ctx65k | F178 | K15/40941 | succeeded |
| cg169-pa65-d1024-65x4-u1024-a | eval11 | R19 | M | D03 | d1024 | ctx65k | F221 | K21/40536 | succeeded |
| cg169-pa65-d1024-65x4-u256-a | eval11 | R19 | M | D03 | d1024 | ctx65k | F221 | K21/39768 | succeeded |
| cg169-pa65-d1024-65x4gr-u256-a | eval11 | R19 | M | D03 | d1024 | ctx65k | F178 | K22/39768 | succeeded |
| cg169-pa65-d1024-65x4s-u1024-a | eval11 | R19 | M | D03 | d1024 | ctx65k | F221 | K19/40536 | succeeded |
| cg169-pa65-d1024-65x4s-u1429-a | eval11 | R19 | M | D03 | d1024 | ctx65k | F221 | K26/40941 | succeeded |
| cg169-pa65-d2048-16x4-u2048-a0-a | eval11 | R13 | M | D03 | d2048 | ctx16k | F221 | K40/222836 | succeeded |
| cg169-pa65-d2048-16x4-u2048-a20-a | eval11 | R13 | M | D03 | d2048 | ctx16k | F37 | K40/222836 | succeeded |
| cg169-pa65-d2048-65x16-u512-a | eval11 | R13 | M | D03 | d2048 | ctx65k | F221 | K43/223348 | succeeded |
| cg169-pa65-d2048-65x16gr-u1024-a | eval11 | R13 | M | D03 | d2048 | ctx65k | F178 | K42/223860 | succeeded |
| cg169-pa65-d2048-65x16gr-u2048-a | eval11 | R13 | M | D03 | d2048 | ctx65k | F178 | K42/224884 | succeeded |
| cg169-pa65-d2048-65x16gr-u512-a | eval11 | R13 | M | D03 | d2048 | ctx65k | F178 | K44/223348 | succeeded |
| cg169-pa65-d2048-65x4-u128-a | eval11 | R13 | M | D03 | d2048 | ctx65k | F221 | K45/222964 | succeeded |
| cg169-pa65-d2048-65x4-u512-a | eval11 | R13 | M | D03 | d2048 | ctx65k | F221 | K45/223348 | succeeded |
| cg169-pa65-d2048-65x4gr-u512-a | eval11 | R13 | M | D03 | d2048 | ctx65k | F178 | K46/223348 | succeeded |
| cg169-pa65-d768-65x4-u128-a | eval11 | R19 | M | D03 | d768 | ctx65k | F221 | K97/14897 | succeeded |
| cg169-pa65-d768-65x4e-u128-a | eval11 | R19 | M | D03 | d768 | ctx65k | F178 | K98/14897 | succeeded |
| cg169-pa65-d768-65x4gr-u128-a | eval11 | R19 | M | D03 | d768 | ctx65k | F178 | K99/14897 | succeeded |
| cg169-r16-d1536-16-a | eval9 | R16 | C | D16 | d1536 | ctx16k | – | – | succeeded |
| cg169-r16-d1536-262-a | eval9 | R16 | C | D16 | d1536 | ctx262k | – | – | succeeded |
| cg169-r16-d1536-4-a | eval9 | R16 | C | D16 | d1536 | ctx4k | – | – | succeeded |
| cg169-r16-d1536-65-a | eval9 | R16 | C | D16 | d1536 | ctx65k | – | – | succeeded |
| cg169-r16-q08-a | eval9 | R20 | C | D16 | 0.8B | qwen | – | – | succeeded |
| cg169-r16-q2b-a | eval9 | R20 | C | D16 | 2B | qwen | – | – | succeeded |
| cg169-r65-d1024-65x16gr-u1024-a | eval11 | R19 | M | D15 | d1024 | ctx65k | F173 | K11/40536 | succeeded |
| cg169-r65-d1024-65x16gr-u128-a | eval11 | R19 | M | D15 | d1024 | ctx65k | F173 | K12/39640 | succeeded |
| cg169-r65-d1024-65x16gr-u256-a | eval11 | R19 | M | D15 | d1024 | ctx65k | F173 | K11/39768 | succeeded |
| cg169-r65-d1024-65x16gr-u512-a | eval11 | R19 | M | D15 | d1024 | ctx65k | F173 | K11/40024 | succeeded |
| cg169-r65-d1536-16-a | eval9 | R16 | C | D17 | d1536 | ctx16k | – | – | succeeded |
| cg169-r65-d1536-16l200-a | eval9 | R16 | C | D17 | d1536 | ctx16k | F39 | – | succeeded |
| cg169-r65-d1536-262-a | eval9 | R16 | C | D17 | d1536 | ctx262k | – | – | succeeded |
| cg169-r65-d1536-65-a | eval9 | R16 | C | D17 | d1536 | ctx65k | – | – | succeeded |
| cg169-r65-d2048-65x16gr-u1024-a | eval11 | R13 | M | D15 | d2048 | ctx65k | F173 | K42/223860 | succeeded |
| cg169-r65-d2048-65x16gr-u128-a | eval11 | R13 | M | D15 | d2048 | ctx65k | F173 | K44/222964 | succeeded |
| cg169-r65-d2048-65x16gr-u2048-a | eval11 | R13 | M | D15 | d2048 | ctx65k | F173 | K42/224884 | succeeded |
| cg169-r65-d2048-65x16gr-u256-a | eval11 | R13 | M | D15 | d2048 | ctx65k | F173 | K44/223092 | succeeded |
| cg169-r65-d2048-65x16gr-u512-a | eval11 | R13 | M | D15 | d2048 | ctx65k | F173 | K44/223348 | succeeded |
| cg169-r65-d2048-65x4-u512-a | eval11 | R13 | M | D15 | d2048 | ctx65k | – | K45/223348 | succeeded |
| cg169-r65-d768-65x16gr-u128-a | eval11 | R19 | M | D15 | d768 | ctx65k | F173 | K82/14897 | succeeded |
| cg169-r65-d768-65x16gr-u256-a | eval11 | R19 | M | D15 | d768 | ctx65k | F173 | K91/15025 | succeeded |
| cg169-r65-d768-65x16gr-u512-a | eval11 | R19 | M | D15 | d768 | ctx65k | F173 | K94/15281 | succeeded |
| cg169-r65-q08-a | eval9 | R20 | C | D17 | 0.8B | qwen | – | – | succeeded |
| cg169-r65-q2b-a | eval9 | R20 | C | D17 | 2B | qwen | – | – | succeeded |
| cg169-r65-q2b-repl | eval11 | R20 | M | D15 | 2B | qwen | – | – | succeeded |
| cg169-rb262-d1024-262-a | eval11 | R19 | M | D14 | d1024 | ctx262k | – | – | succeeded |
| cg169-rb262-d1024-262x4-u254-a | eval11 | R19 | M | D14 | d1024 | ctx262k | – | K06/41195 | succeeded |
| cg169-rb262-d1024-65-a | eval11 | R16 | M | D14 | d1024 | ctx65k | – | – | succeeded |
| cg169-rb262-d1024-65pub-a | eval11 | R19 | M | D14 | d1024 | ctx65k | F214 | – | succeeded |
| cg169-rb262-d1536-262-a | eval11 | R16 | M | D14 | d1536 | ctx262k | – | – | running |
| cg169-rb262-d1536-262x4-u128-a | eval11 | R16 | M | D14 | d1536 | ctx262k | – | K32/121759 | running |
| cg169-rb262-d1536-65-a | eval11 | R16 | M | D14 | d1536 | ctx65k | – | – | running |
| cg169-rb262-d1536-65pub-a | eval11 | R16 | M | D14 | d1536 | ctx65k | F214 | – | running |
| cg169-rb262-d2048-65ih-a | eval11 | R13 | M | D14 | d2048 | ctx262k | F170 | K42/224884 | succeeded |
| cg169-rb262-d2048-65pub-a | eval11 | R13 | M | D14 | d2048 | ctx262k | F214 | K42/224884 | succeeded |
| cg169-rb262-d768-262-a | eval11 | R19 | M | D14 | d768 | ctx262k | – | – | succeeded |
| cg169-rb262-d768-262x4-u95-a | eval11 | R19 | M | D14 | d768 | ctx262k | – | K77/15398 | succeeded |
| cg169-rb262-d768-65-a | eval11 | R16 | M | D14 | d768 | ctx65k | – | – | succeeded |
| cg169-rb262-d768-65pub-a | eval11 | R19 | M | D14 | d768 | ctx65k | F214 | – | succeeded |
| cg169-rb262-q2b-a | eval11 | R20 | M | D14 | 2B | qwen | – | – | succeeded |
| cg169-rv65-d1024-65x16gr-u512-a | eval15 | R19 | U | D02 | d1024 | ctx65k | F183 | K11/40024 | succeeded |
| cg169-rv65-d2048-65x16gr-u512-a | eval15 | R13 | L | D02 | d2048 | ctx65k | F183 | K44/223348 | succeeded |
| cg169-rv65-d768-65x16gr-u512-a | eval15 | R19 | L | D02 | d768 | ctx65k | F183 | K94/15281 | succeeded |
| cg169-rvh65-d2048-65x16gr-u512-a | eval15 | R13 | U | D08 | d2048 | ctx65k | F180 | K44/223348 | succeeded |
| cg169-rvp65-d2048-65x16gr-u512-a | eval15 | R13 | U | D13 | d2048 | ctx65k | F209 | K44/223348 | succeeded |
| cg169-s16-d1024-16x1-u128-a | eval8 | R19 | M | D18 | d1024 | ctx16k | F19 | K01/30680 | succeeded |
| cg169-s16-d1024-16x1-u256-a | eval8 | R19 | M | D18 | d1024 | ctx16k | F19 | K01/30808 | succeeded |
| cg169-s16-d1024-16x1-u32-a | eval8 | R19 | M | D18 | d1024 | ctx16k | F19 | K01/30584 | succeeded |
| cg169-s16-d1024-16x1-u8-a | eval8 | R19 | M | D18 | d1024 | ctx16k | F19 | K01/30560 | succeeded |
| cg169-s16-d1024-16x16-u128-a | eval8 | R19 | M | D18 | d1024 | ctx16k | F19 | K02/30680 | succeeded |
| cg169-s16-d1024-16x16-u256-a | eval8 | R19 | M | D18 | d1024 | ctx16k | F19 | K02/30808 | succeeded |
| cg169-s16-d1024-16x16-u32-a | eval8 | R19 | M | D18 | d1024 | ctx16k | F19 | K02/30584 | succeeded |
| cg169-s16-d1024-16x16-u8-a | eval8 | R19 | M | D18 | d1024 | ctx16k | F19 | K02/30560 | succeeded |
| cg169-s16-d1024-4q148-a | eval8 | R16 | M | D18 | d1024 | ctx4k | F21 | – | succeeded |
| cg169-s16-d1536-16-a | eval8 | R16 | M | D18 | d1536 | ctx16k | F18 | – | succeeded |
| cg169-s16-d1536-16x1-u128-a | eval8 | R16 | M | D18 | d1536 | ctx16k | F19 | K30/90895 | succeeded |
| cg169-s16-d1536-16x1-u256-a | eval8 | R16 | M | D18 | d1536 | ctx16k | F19 | K30/91023 | succeeded |
| cg169-s16-d1536-16x1-u32-a | eval8 | R16 | M | D18 | d1536 | ctx16k | F19 | K30/90799 | succeeded |
| cg169-s16-d1536-16x1-u8-a | eval8 | R16 | M | D18 | d1536 | ctx16k | F19 | K30/90775 | succeeded |
| cg169-s16-d1536-16x16-u128-a | eval8 | R16 | M | D18 | d1536 | ctx16k | F19 | K31/90895 | succeeded |
| cg169-s16-d1536-16x16-u256-a | eval8 | R16 | M | D18 | d1536 | ctx16k | F19 | K31/91023 | succeeded |
| cg169-s16-d1536-16x16-u32-a | eval8 | R16 | M | D18 | d1536 | ctx16k | F19 | K31/90799 | succeeded |
| cg169-s16-d1536-16x16-u8-a | eval8 | R16 | M | D18 | d1536 | ctx16k | F19 | K31/90775 | succeeded |
| cg169-s16-d1536-4-a | eval8 | R16 | M | D18 | d1536 | ctx4k | F18 | – | succeeded |
| cg169-s16-d1536-4q148-a | eval8 | R16 | M | D18 | d1536 | ctx4k | F21 | – | succeeded |
| cg169-s16-d1536-65-a | eval8 | R16 | M | D18 | d1536 | ctx65k | F18 | – | succeeded |
| cg169-s16-d2048-16x1-u128-a | eval8 | R13 | M | D18 | d2048 | ctx16k | F18 | K37/220916 | succeeded |
| cg169-s16-d2048-16x1-u256-a | eval8 | R13 | M | D18 | d2048 | ctx16k | F18 | K37/221044 | succeeded |
| cg169-s16-d2048-16x1-u32-a | eval8 | R13 | M | D18 | d2048 | ctx16k | F18 | K37/220820 | succeeded |
| cg169-s16-d2048-16x1-u8-a | eval8 | R13 | M | D18 | d2048 | ctx16k | F18 | K37/220796 | succeeded |
| cg169-s16-d2048-16x16-u128-a | eval8 | R13 | M | D18 | d2048 | ctx16k | F18 | K39/220916 | succeeded |
| cg169-s16-d2048-16x16-u256-a | eval8 | R13 | M | D18 | d2048 | ctx16k | F18 | K39/221044 | succeeded |
| cg169-s16-d2048-16x16-u32-a | eval8 | R13 | M | D18 | d2048 | ctx16k | F18 | K39/220820 | succeeded |
| cg169-s16-d2048-16x16-u8-a | eval8 | R13 | M | D18 | d2048 | ctx16k | F18 | K39/220796 | succeeded |
| cg169-s16-d2048-16x4-u2048-a | eval8 | R13 | M | D18 | d2048 | ctx16k | F18 | K40/222836 | succeeded |
| cg169-s16-d2048-16x4-u256-a | eval8 | R13 | M | D18 | d2048 | ctx16k | F18 | K40/221044 | succeeded |
| cg169-s16-d2048-16x4-u32-a | eval8 | R13 | M | D18 | d2048 | ctx16k | F18 | K40/220820 | succeeded |
| cg169-s16-d2048-4q148-a | eval8 | R13 | M | D18 | d2048 | ctx4k | F20 | – | succeeded |
| cg169-s16-d512-16x1-u128-a | eval8 | R19 | M | D18 | d512 | ctx16k | F18 | K47/4058 | succeeded |
| cg169-s16-d512-16x1-u256-a | eval8 | R19 | M | D18 | d512 | ctx16k | F18 | K47/4186 | succeeded |
| cg169-s16-d512-16x1-u32-a | eval8 | R19 | M | D18 | d512 | ctx16k | F18 | K47/3962 | succeeded |
| cg169-s16-d512-16x1-u8-a | eval8 | R19 | M | D18 | d512 | ctx16k | F18 | K47/3938 | succeeded |
| cg169-s16-d512-16x16-u128-a | eval8 | R19 | M | D18 | d512 | ctx16k | F18 | K50/4058 | succeeded |
| cg169-s16-d512-16x16-u256-a | eval8 | R19 | M | D18 | d512 | ctx16k | F18 | K50/4186 | succeeded |
| cg169-s16-d512-16x16-u32-a | eval8 | R19 | M | D18 | d512 | ctx16k | F18 | K50/3962 | succeeded |
| cg169-s16-d512-16x16-u8-a | eval8 | R19 | M | D18 | d512 | ctx16k | F18 | K50/3938 | succeeded |
| cg169-s16-d512-4q148-a | eval8 | R16 | M | D18 | d512 | ctx4k | F20 | – | succeeded |
| cg169-s16-d768-16x1-u128-a | eval8 | R19 | M | D18 | d768 | ctx16k | F18 | K71/11548 | succeeded |
| cg169-s16-d768-16x1-u256-a | eval8 | R19 | M | D18 | d768 | ctx16k | F18 | K71/11676 | succeeded |
| cg169-s16-d768-16x1-u32-a | eval8 | R19 | M | D18 | d768 | ctx16k | F18 | K71/11452 | succeeded |
| cg169-s16-d768-16x1-u8-a | eval8 | R19 | M | D18 | d768 | ctx16k | F18 | K71/11428 | succeeded |
| cg169-s16-d768-16x16-u128-a | eval8 | R19 | M | D18 | d768 | ctx16k | F18 | K72/11548 | succeeded |
| cg169-s16-d768-16x16-u256-a | eval8 | R19 | M | D18 | d768 | ctx16k | F18 | K72/11676 | succeeded |
| cg169-s16-d768-16x16-u32-a | eval8 | R19 | M | D18 | d768 | ctx16k | F18 | K72/11452 | succeeded |
| cg169-s16-d768-16x16-u8-a | eval8 | R19 | M | D18 | d768 | ctx16k | F18 | K72/11428 | succeeded |
| cg169-s16-d768-4q148-a | eval8 | R16 | M | D18 | d768 | ctx4k | F20 | – | succeeded |
| cg169-s16-q08-a | eval8 | R20 | M | D19 | 0.8B | qwen | F18 | – | succeeded |
| cg169-s16-q2b-a | eval8 | R20 | M | D19 | 2B | qwen | F18 | – | succeeded |
| cg169-s65-d1024-65x16gr-u1024-a | eval11 | R19 | M | D20 | d1024 | ctx65k | F176 | K11/40536 | succeeded |
| cg169-s65-d1024-65x16gr-u256-a | eval11 | R19 | M | D20 | d1024 | ctx65k | F176 | K11/39768 | succeeded |
| cg169-s65-d1024-65x16gsr-u1024-a | eval11 | R19 | M | D20 | d1024 | ctx65k | F176 | K10/40536 | succeeded |
| cg169-s65-d1024-65x16gsr-u1429-a | eval11 | R19 | M | D20 | d1024 | ctx65k | F176 | K15/40941 | succeeded |
| cg169-s65-d1024-65x4-u1024-a | eval11 | R19 | M | D20 | d1024 | ctx65k | F22 | K21/40536 | succeeded |
| cg169-s65-d1024-65x4-u256-a | eval11 | R19 | M | D20 | d1024 | ctx65k | F22 | K21/39768 | succeeded |
| cg169-s65-d1024-65x4gr-u256-a | eval11 | R19 | M | D20 | d1024 | ctx65k | F176 | K22/39768 | succeeded |
| cg169-s65-d1024-65x4s-u1024-a | eval11 | R19 | M | D20 | d1024 | ctx65k | F22 | K19/40536 | succeeded |
| cg169-s65-d1024-65x4s-u1429-a | eval11 | R19 | M | D20 | d1024 | ctx65k | F22 | K26/40941 | succeeded |
| cg169-s65-d1536-16-a | eval11 | R16 | M | D20 | d1536 | ctx16k | F22 | – | succeeded |
| cg169-s65-d1536-16f16384a200-a | eval11 | R16 | M | D20 | d1536 | ctx16k | F36 | – | succeeded |
| cg169-s65-d1536-65-a | eval11 | R16 | M | D20 | d1536 | ctx65k | F22 | – | succeeded |
| cg169-s65-d2048-16x4-u2048-a0-a | eval11 | R13 | M | D20 | d2048 | ctx16k | F22 | K40/222836 | succeeded |
| cg169-s65-d2048-16x4-u2048-a20-a | eval11 | R13 | M | D20 | d2048 | ctx16k | F36 | K40/222836 | succeeded |
| cg169-s65-d2048-65x16gr-u1024-a | eval11 | R13 | M | D20 | d2048 | ctx65k | F176 | K42/223860 | succeeded |
| cg169-s65-d2048-65x16gr-u2048-a | eval11 | R13 | M | D20 | d2048 | ctx65k | F176 | K42/224884 | succeeded |
| cg169-s65-d2048-65x16gr-u512-a | eval11 | R13 | M | D20 | d2048 | ctx65k | F176 | K44/223348 | succeeded |
| cg169-s65-d2048-65x4-u128-a | eval11 | R13 | M | D20 | d2048 | ctx65k | F22 | K45/222964 | succeeded |
| cg169-s65-d2048-65x4-u512-a | eval11 | R13 | M | D20 | d2048 | ctx65k | F22 | K45/223348 | succeeded |
| cg169-s65-d768-65x4-u128-a | eval11 | R19 | M | D20 | d768 | ctx65k | F22 | K97/14897 | succeeded |
| cg169-s65-d768-65x4e-u128-a | eval11 | R19 | M | D20 | d768 | ctx65k | F176 | K98/14897 | succeeded |
| cg169-s65-d768-65x4g-u128-a | eval11 | R19 | M | D20 | d768 | ctx65k | F172 | K99/14897 | succeeded |
| cg169-s65-d768-65x4gr-u128-a | eval11 | R19 | M | D20 | d768 | ctx65k | F176 | K99/14897 | succeeded |
| cg169-s65-q2b-a | eval11 | R20 | M | D21 | 2B | qwen | F22 | – | succeeded |
| cg169-t16-d1024-16x16-u256-a | eval10 | R19 | M | D01 | d1024 | ctx16k | F243 | K02/30808 | succeeded |
| cg169-t16-d2048-16x1-u256-a | eval10 | R13 | M | D01 | d2048 | ctx16k | F242 | K37/221044 | succeeded |
| cg169-t16-d512-16x16-u256-a | eval10 | R19 | M | D01 | d512 | ctx16k | F242 | K50/4186 | succeeded |
| cg169-t16-q2b-a | eval10 | R20 | M | D01 | 2B | qwen | F242 | – | succeeded |
| cg169-t16-q35-a | eval10 | R11 | M | D01 | 35B-A3B | qwen | F10 | – | succeeded |
| cg169-th65-d1024-65x16gr-u1024-a | eval11 | R19 | M | D08 | d1024 | ctx65k | F181 | K11/40536 | succeeded |
| cg169-th65-d1024-65x16gsr-u1024-a | eval11 | R19 | M | D08 | d1024 | ctx65k | F181 | K10/40536 | succeeded |
| cg169-th65-d1024-65x4-u1024-a | eval11 | R19 | M | D08 | d1024 | ctx65k | F223 | K21/40536 | succeeded |
| cg169-th65-d1024-65x4s-u1024-a | eval11 | R19 | M | D08 | d1024 | ctx65k | F223 | K19/40536 | succeeded |
