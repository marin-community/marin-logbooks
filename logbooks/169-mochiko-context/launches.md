# Mochiko context launch manifest

This index covers 1346 of 1346 scripted attempts. Monitoring states through 2026-12-23 20:19 UTC include 18 failed, 20 killed, 15 running, 1293 succeeded. Each job ID identifies a separate launch, including failed attempts and retries. The machine columns describe requested capacity. A coordinator can fail before its workers start.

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
NW python -m logbooks.169-mochiko-context.prompt_newton (use M arguments with --coefficient)
GT python -m logbooks.169-mochiko-context.fit_global train --size SIZE --checkpoint K/STEP --rows A/rows-s170-512-a.npz --out A/JOB FLAGS
GS python -m logbooks.169-mochiko-context.fit_global score (use M arguments with --adapter under A for a learned correction)
F  python -m logbooks.169-mochiko-context.fit_adapter --size SIZE --checkpoint K/STEP --rows A/rows-s170-512-a.npz --sha256 b90923354d7b793bf12d8612bf41c593a73b369c7d996c7da2c5fe062dfd9502 --out A/JOB FLAGS
T  python -m logbooks.169-mochiko-context.train --version 2026.12.23 --size SIZE FLAGS --run
P  python -m logbooks.169-mochiko-context.pool_audit --size SIZE FLAGS --corpus 16k-2ed8f9a0.jsonl.gz 65k-0e41b287.jsonl.gz holdout16k-c9e353ec.jsonl.gz holdout65k-11bd92f4.jsonl.gz agent65k-78e9d7bf.jsonl.gz package16k-0e319815.jsonl.gz package65k-a0a5bc20.jsonl.gz
A  python -m logbooks.169-mochiko-context.train --version 2026.12.23 --size SIZE FLAGS
G  python -m logbooks.169-mochiko-context.agent_score --corpus PANEL --size SIZE --stage STAGE --out JOB.jsonl FLAGS
M  python -m logbooks.169-mochiko-context.measure --corpus PANEL --size SIZE --stage STAGE --out JOB.jsonl FLAGS
QB python -m logbooks.169-mochiko-context.bias_transplant (use M arguments with --donor-checkpoint)
Z  python -m logbooks.169-mochiko-context.interpolate (use M arguments, interpolate from the 65K parent)
C  python -m logbooks.169-mochiko-context.mrcr_choice score --corpus PANEL --size SIZE --stage STAGE --out JOB.jsonl FLAGS
```

For a K/STEP entry, append `--checkpoint ROOT/grug/RUN/2026.12.23/checkpoints/step-STEP`. RUN comes from the artifact table and ROOT is the regional storage root. Use version `2026.12.11` for the published mochiko-d1024-ctx4k checkpoint at step 30552. Other native evaluations resolve the final Mochiko checkpoint at the indicated size and stage using version `2026.12.11`. Qwen uses the pinned base weights below. The output basename always follows the job ID.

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
| eval17 | `4d66a1b38fec224aac55436efc82743c767653b3` |
| eval18 | `a120be4d12b3ff907205c99ac15dfd102c640199` |
| eval19 | `1267d900da18f76c5385f48936b6e1d183c3b93d` |
| eval2 | `7667dac847cf1636596de2e5ce24c556af840a65` |
| eval20 | `3725c56138129abde7324c6fa21d117144eb0664` |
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
| train31 | `ad9aad9abbe33e8f079c4bbef069c0d75ab26788` |
| train32 | `064e5921879436e6b3ad66dc5f15bc58c88e9bd7` |
| train33 | `59eb12ccd707019ee7c68a6dc3c0a4722f9c32ac` |
| train34 | `c932ff3d473ce789bce31151ab098e2e2cd14625` |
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
| D07 | `crossbooks262-3158ebe1.jsonl.gz` | `3158ebe194af4ba16790dc09a3c496bd8083c817577f1e3131183657278eb6a3` |
| D08 | `crossbooks65-fd4e86c8.jsonl.gz` | `fd4e86c88bd785837860b9f48c93040ba5678811936416348dd6514c793f9248` |
| D09 | `holdout16k-c9e353ec.jsonl.gz` | `c9e353ecf6557bd25e39620e082fbbd6eb08a1cecacbdb6fe41036ade3a8fc6d` |
| D10 | `holdout65k-11bd92f4.jsonl.gz` | `11bd92f413ac9fc6f8c8db24b3ca1971d5c4fcd9ffaf6c979dd960064ccd0909` |
| D11 | `longbooks262-v1-b66d08cb.jsonl.gz` | `b66d08cb50418f47747d99d40fb5782b42547de449bae97a071df47aa71b25f9` |
| D12 | `oracle16k-bdbfd7f8.jsonl.gz` | `bdbfd7f8c38d7dc91a2d15207a93225543c2259db7baf634f67e4c03d1731682` |
| D13 | `oracle262k-2c9f33d5.jsonl.gz` | `2c9f33d52985843faa7e21074193ab43f4ba723f398844c9b79835fdc344115c` |
| D14 | `oracle65k-530ffa48.jsonl.gz` | `530ffa48e5ebaf5d9563eb10df48ba0e3bd38c5ecd4bb93639b7b04330bda02e` |
| D15 | `package65k-a0a5bc20.jsonl.gz` | `a0a5bc20e79281e3c035e0031176cd7118ad54a3acb6ccf17e8fafedae05541b` |
| D16 | `project262-43940ef8.jsonl.gz` | `43940ef867d12111cdefff8bac6781171254e9968eef6b5b298a6e5aed375b25` |
| D17 | `project65-e8f4b56a.jsonl.gz` | `e8f4b56a7cd94fbb42e7a6c117afdcce4b59efbde898eca828dbc1a923314c01` |
| D18 | `repbooks262-312582f6.jsonl.gz` | `312582f6add594ae03b30fde4545f164001fa0381647de5f8fbfbc0db6c59e4c` |
| D19 | `replication65k-16998f77.jsonl.gz` | `16998f778c3f64e0565c21bcf77c3e4e3f40d19e67de43c7d08902d9056fc198` |
| D20 | `reverse16-620933b8.jsonl.gz` | `620933b83c10e88ee90278c7c7034836dabf7ecc81e97b187276c5d6b7de43ac` |
| D21 | `reverse65-6919b8e7.jsonl.gz` | `6919b8e76163d4a0433a1b3cd099db2048ba703e24456cb357db8eadf8a25513` |
| D22 | `swap16-marin-2d0c5308.jsonl.gz` | `2d0c53083644ee39f1bba60e36f6c4b4a3e1c33c171ea47fd65a095ce491721f` |
| D23 | `swap16-qwen-81fdb28f.jsonl.gz` | `81fdb28f4b6266fc154f43b2c931d227f0118a58abf942910e2f6c459682890a` |
| D24 | `swap65k-marin-1ca4df03.jsonl.gz` | `1ca4df033f3f2fa7bf8c3cc2c89bb9dec07130dd680b310eab0cca17a9db5501` |
| D25 | `swap65k-qwen-63dfaa2c.jsonl.gz` | `63dfaa2c6c8a5285d0f31cb268285ca2242c4b4ee187300767829299a7f40938` |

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
| R12 | us-east-02a | gpu | 18 | 340GB | 210GB | H100x4 | 10800 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`TRITON_CACHE_DIR=/tmp/marin-triton-cache`<br>`TRITON_HOME=/tmp/cg-triton`<br>`uv pip install --target /tmp/cg-fla --no-deps accelerate==1.12.0 fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R13 | us-east-02a | gpu | 24 | 340GB | 128GB | H100x4 | 12600 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R14 | us-east-02a | gpu | 24 | 340GB | 128GB | H100x4 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R15 | us-east-02a | gpu | 24 | 340GB | 128GB | H100x4 | 9600 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R16 | us-east-02a | gpu | 8 | 154GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`TRITON_CACHE_DIR=/tmp/marin-triton-cache`<br>`TRITON_HOME=/tmp/cg-triton`<br>`uv pip install --target /tmp/cg-fla --no-deps fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R17 | us-east-02a | gpu | 8 | 180GB | 128GB | H100x1 | 12600 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R18 | us-east-02a | gpu | 8 | 180GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R19 | us-east-02a | gpu | 8 | 180GB | 128GB | H100x1 | 9600 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R20 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 12600 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R21 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 18000 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`TRITON_CACHE_DIR=/tmp/marin-triton-cache`<br>`TRITON_HOME=/tmp/cg-triton`<br>`uv pip install --target /tmp/cg-fla --no-deps fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R22 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R23 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`TRITON_CACHE_DIR=/tmp/marin-triton-cache`<br>`TRITON_HOME=/tmp/cg-triton`<br>`uv pip install --target /tmp/cg-fla --no-deps fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R24 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`uv pip install --target /tmp/cg-fla --no-deps fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R25 | us-east-08a | cpu | 4 | 14GB | 40GB | none | 14400 | `XLA_FLAGS='--xla_gpu_shard_autotuning=false --xla_gpu_disable_async_collectives=ALLCOLLECTIVES --xla_gpu_experimental_parallel_collective_overlap_limit=1'` |
| R26 | us-east-08a | cpu | 4 | 14GB | 40GB | none | 14400 | `XLA_FLAGS=--xla_gpu_shard_autotuning=false` |
| R27 | us-east-08a | cpu | 4 | 14GB | 40GB | none | 28800 | `XLA_FLAGS=--xla_gpu_shard_autotuning=false` |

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
| F09 | `--batch-tokens 16384 --sources book` |
| F10 | `--batch-tokens 16384 --sources book code lookup mrcr` |
| F11 | `--batch-tokens 16384 --token-losses --conditions 4k full --sources book code agent` |
| F12 | `--batch-tokens 32768` |
| F13 | `--batch-tokens 32768 --log-scale 8192 0.14 1` |
| F14 | `--batch-tokens 32768 --qk 1.30 --log-scale 4608 .20 1` |
| F15 | `--conditions 4k 16k --batch-tokens 32768` |
| F16 | `--conditions 4k 16k 65k --batch-tokens 32768` |
| F17 | `--conditions 4k full --sources book code agent --context-scales 0 .25 .5 .75 .875 1 1.125 1.25 1.5 2` |
| F18 | `--conditions 4k full --sources book code agent --context-scales 0 .875 1` |
| F19 | `--conditions swapped` |
| F20 | `--conditions swapped --batch-tokens 32768` |
| F21 | `--conditions swapped --qk 1.48` |
| F22 | `--conditions swapped --qk 1.48 --batch-tokens 32768` |
| F23 | `--conditions swapped --sources book code` |
| F24 | `--continuous-cache --sources book code --conditions 4k 16k full` |
| F25 | `--donor-checkpoint ROOT/grug/cg169-d1024-65k-x16-128-direct4k-growing-frozenqb-d1c8cc99/2026.12.23/checkpoints/step-30680 --qk 1.48 --log-scale 16384 .20 1 --sources book code --conditions 4k 8k 16k 32k full --token-losses` |
| F26 | `--donor-checkpoint ROOT/grug/cg169-d1024-65k-x16-768-direct4k-growing-c986e1cf/2026.12.23/checkpoints/step-30680 --qk 1.48 --log-scale 16384 .20 1 --sources book code --conditions 4k 8k 16k 32k full --token-losses` |
| F27 | `--donor-checkpoint ROOT/grug/cg169-d768-65k-x16-128-direct4k-growing-frozenqb-9a2b82ff/2026.12.23/checkpoints/step-11548 --qk 1.48 --log-scale 16384 .20 1 --sources book code --conditions 4k 8k 16k 32k full --token-losses` |
| F28 | `--donor-checkpoint ROOT/grug/cg169-d768-65k-x16-768-direct4k-growing-f72c2318/2026.12.23/checkpoints/step-11548 --qk 1.48 --log-scale 16384 .20 1 --sources book code --conditions 4k 8k 16k 32k full --token-losses` |
| F29 | `--fraction 0.25 --scope all` |
| F30 | `--fraction 0.5 --scope all` |
| F31 | `--fraction 0.75 --scope all` |
| F32 | `--fraction 0.75 --scope all --qk 1.66 --log-scale 32768 0.10 1` |
| F33 | `--fraction 0.75 --scope all --qk 1.66 --log-scale 65536 0.10 1` |
| F34 | `--fraction 0.75 --scope all --qk 1.66 --log-scale 65536 0.15 1` |
| F35 | `--fraction 0.75 --scope all --qk 1.66 --log-scale 65536 0.20 1` |
| F36 | `--fraction 1 --scope attention` |
| F37 | `--kind rank8 --rate 0.0005 --seed 169 --save 32 128 512` |
| F38 | `--kind rank8 --rate 0.002 --seed 169 --save 32 128 512` |
| F39 | `--kind scale --rate 0.01 --seed 169 --save 32 128 512` |
| F40 | `--log-scale 16384 .20 1 --sources book code lookup mrcr` |
| F41 | `--log-scale 16384 0.05 1 --sources book code lookup mrcr` |
| F42 | `--log-scale 16384 0.1 1 --sources book code lookup mrcr` |
| F43 | `--log-scale 16384 0.15 1 --sources book code lookup mrcr` |
| F44 | `--log-scale 16384 0.2 1` |
| F45 | `--log-scale 16384 0.2 1 --conditions swapped --sources book code` |
| F46 | `--log-scale 16384 0.2 1 --sources agent` |
| F47 | `--log-scale 16384 0.2 1 --sources book code lookup mrcr` |
| F48 | `--log-scale 16384 0.20 1` |
| F49 | `--log-scale 4608 0.05 1` |
| F50 | `--log-scale 4608 0.1 1` |
| F51 | `--log-scale 4608 0.10 1 --batch-tokens 32768` |
| F52 | `--log-scale 4608 0.2 1` |
| F53 | `--log-scale 4608 0.2 1 --batch-tokens 32768` |
| F54 | `--log-scale 4608 0.3 1` |
| F55 | `--log-scale 4608 0.3 1 --batch-tokens 32768` |
| F56 | `--log-scale 4608 0.40 1` |
| F57 | `--log-scale 65536 0.20 1` |
| F58 | `--log-scale 8192 0.14 1` |
| F59 | `--log-scale 8192 0.14 1 --batch-tokens 32768` |
| F60 | `--phase 16k --updates 1153 --at-update 8 --at-update 32 --at-update 128 --at-update 512 --at-update 1024 --long-weight 4 --wandb-mode offline --continue-after 256` |
| F61 | `--phase 16k --updates 2048 --at-update 8 --at-update 32 --at-update 128 --at-update 256 --at-update 512 --at-update 1024 --long-weight 16 --wandb-mode offline --accelerator GB200 --attention growing` |
| F62 | `--phase 16k --updates 2048 --at-update 8 --at-update 32 --at-update 128 --at-update 256 --at-update 512 --at-update 1024 --long-weight 4 --wandb-mode offline --accelerator GB200` |
| F63 | `--phase 16k --updates 256 --at-update 8 --at-update 16 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --mesh 4 1` |
| F64 | `--phase 16k --updates 256 --at-update 8 --at-update 16 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --mesh 4 1` |
| F65 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline` |
| F66 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --accelerator GB200` |
| F67 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --accelerator GB200 --mesh 4 1` |
| F68 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --mesh 4 1` |
| F69 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --mesh 4 4` |
| F70 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline` |
| F71 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --accelerator GB200` |
| F72 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 4 1` |
| F73 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --attention growing` |
| F74 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --attention growing --agent-weight 3 --code-weight 1.17` |
| F75 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --distant-factor 16` |
| F76 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --distant-factor 4` |
| F77 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --lr-multiplier 2` |
| F78 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --replay-fraction 0.02` |
| F79 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 4 --wandb-mode offline` |
| F80 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 4 --wandb-mode offline --attention growing` |
| F81 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 4 --wandb-mode offline --attention growing --data-seed 169 --lr-multiplier .75` |
| F82 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 4 --wandb-mode offline --data-seed 169` |
| F83 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 4 --wandb-mode offline --data-seed 169 --attention growing` |
| F84 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 64 --wandb-mode offline` |
| F85 | `--phase 262k --updates 254 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --attention growing` |
| F86 | `--phase 262k --updates 254 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 128 --long-weight 4 --wandb-mode offline` |
| F87 | `--phase 262k --updates 33 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --long-weight 16 --wandb-mode offline --attention growing` |
| F88 | `--phase 262k --updates 33 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --long-weight 4 --wandb-mode offline` |
| F89 | `--phase 262k --updates 754 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --attention growing` |
| F90 | `--phase 262k --updates 754 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline` |
| F91 | `--phase 262k --updates 95 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --attention growing` |
| F92 | `--phase 262k --updates 95 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline` |
| F93 | `--phase 65k --updates 1024 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --mesh 4 1 --continue-after 128` |
| F94 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline` |
| F95 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --data-seed 169 --attention growing` |
| F96 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --attention early --continue-after 128` |
| F97 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --attention growing` |
| F98 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --data-seed 169` |
| F99 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 1 --wandb-mode offline --continue-after 128` |
| F100 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --continue-after 128 --attention growing` |
| F101 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --mesh 4 1 --continue-after 128` |
| F102 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --continue-after 128` |
| F103 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 112 --long-weight 16 --wandb-mode offline --mesh 4 1 --attention growing` |
| F104 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 80 --at-update 96 --long-weight 16 --wandb-mode offline --mesh 4 1 --attention growing` |
| F105 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 96 --long-weight 16 --wandb-mode offline --mesh 4 1 --attention growing` |
| F106 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --mesh 1 1 --attention growing` |
| F107 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --mesh 4 1 --attention growing` |
| F108 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --mesh 4 1` |
| F109 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --at-update 96 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expert-capacity 1.15 --mesh 2 1` |
| F110 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --at-update 96 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expert-capacity 1.35 --mesh 2 1` |
| F111 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 1 --wandb-mode offline` |
| F112 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline` |
| F113 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --attention growing` |
| F114 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --attention growing --history row` |
| F115 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --attention growing --intact-plan slots-d768-u128-a.npz e865366848e0521e2c86aa969a37344c69c9d38b0006a47cd81f3c7242c36b53` |
| F116 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --attention growing --intact-plan slots-d768-u128-a.npz e865366848e0521e2c86aa969a37344c69c9d38b0006a47cd81f3c7242c36b53 --intact-source natural-s171-2048-b.npz b75b3a286f41ff743b01eb3da84944a8ade431617c70041fa41fccb8761b9834` |
| F117 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --distill adaptive` |
| F118 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --distill ce` |
| F119 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --distill constant` |
| F120 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expand-global-kv` |
| F121 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expert-capacity 1.35` |
| F122 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expert-capacity 1.35 --mesh 2 1` |
| F123 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expert-capacity 1.5` |
| F124 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --router-bias frozen` |
| F125 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --mesh 4 1` |
| F126 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline` |
| F127 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024 --lr-multiplier .31648` |
| F128 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention early` |
| F129 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing` |
| F130 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --history row` |
| F131 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --long-pool-min 262144` |
| F132 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --prefix-factor 4` |
| F133 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --prefix-factor 4 --audit-tail-rows 128` |
| F134 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --tail-factor 3` |
| F135 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --tail-factor 3 --audit-tail-rows 128` |
| F136 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --mesh 4 1` |
| F137 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 64 --wandb-mode offline` |
| F138 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --continue-after 1024` |
| F139 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --data-seed 169 --attention growing --continue-after 1024` |
| F140 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --attention growing --continue-after 1024` |
| F141 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --data-seed 169 --continue-after 1024` |
| F142 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --attention growing --continue-after 128 --continue-after 1024` |
| F143 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --continue-after 128 --continue-after 1024` |
| F144 | `--phase 65k --updates 184 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 4 --wandb-mode offline --from-16k 4 1153 --from-16k-continue-after 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 512 --from-16k-at-update 1024` |
| F145 | `--phase 65k --updates 184 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 4 --wandb-mode offline --from-16k 4 1153 --from-16k-continue-after 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 512 --from-16k-at-update 1024 --attention growing` |
| F146 | `--phase 65k --updates 2048 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --at-update 768 --at-update 1024 --at-update 1466 --at-update 1536 --at-update 1594 --at-update 1850 --long-weight 16 --wandb-mode offline --accelerator GB200 --direct-from-4k --attention growing` |
| F147 | `--phase 65k --updates 2048 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --at-update 1024 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024 --attention growing --continue-after 512` |
| F148 | `--phase 65k --updates 2048 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --at-update 1024 --long-weight 4 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024 --continue-after 512` |
| F149 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --adam-lr-multiplier .25` |
| F150 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expert-bank-lr-multiplier .25` |
| F151 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expert-bank-lr-multiplier .25 --adam-lr-multiplier .25` |
| F152 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --lr-multiplier .25` |
| F153 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline` |
| F154 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --data-seed 169` |
| F155 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --data-seed 169 --attention growing` |
| F156 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 1 --wandb-mode offline --continue-after 128` |
| F157 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 16 --wandb-mode offline --continue-after 128 --attention growing` |
| F158 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 4 --wandb-mode offline --continue-after 128` |
| F159 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 4 --wandb-mode offline --continue-after 128 --attention growing` |
| F160 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024` |
| F161 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024 --attention growing` |
| F162 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 1 1 --attention growing` |
| F163 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 2 1 --attention growing` |
| F164 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 2 1 --step-diagnostic --attention growing` |
| F165 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 2 1 --step-diagnostic --attention growing --gram-product dense` |
| F166 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --from-16k 4 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --attention growing` |
| F167 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --mesh 4 2 --attention growing` |
| F168 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024` |
| F169 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024 --attention growing` |
| F170 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --from-16k 4 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128` |
| F171 | `--phase 65k --updates 534 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --continue-after 384` |
| F172 | `--phase 65k --updates 534 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --attention growing --continue-after 128 --continue-after 384` |
| F173 | `--phase 65k --updates 534 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --attention growing --continue-after 128 --continue-after 384` |
| F174 | `--phase 65k --updates 534 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --continue-after 128 --continue-after 384` |
| F175 | `--phase 65k --updates 640 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --from-16k 4 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-restore-update 128 --attention growing` |
| F176 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing` |
| F177 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 4 --wandb-mode offline --direct-from-4k` |
| F178 | `--qk 1.3 --log-scale 4608 .2 1` |
| F179 | `--qk 1.3 --log-scale 4608 .20 1` |
| F180 | `--qk 1.3 --log-scale 4608 .20 1 --conditions 4k 16k --batch-tokens 32768` |
| F181 | `--qk 1.3 --log-scale 4608 .20 1 --sources book code agent` |
| F182 | `--qk 1.3 --log-scale 4608 .20 1 --token-losses` |
| F183 | `--qk 1.30 --log-scale 1536 0.105 1 --batch-tokens 32768` |
| F184 | `--qk 1.30 --log-scale 4608 .20 1` |
| F185 | `--qk 1.38 --log-scale 4608 0.14 1 --batch-tokens 32768` |
| F186 | `--qk 1.48` |
| F187 | `--qk 1.48 --batch-tokens 32768` |
| F188 | `--qk 1.48 --log-scale 16384 .2 1 --sources book code lookup mrcr` |
| F189 | `--qk 1.48 --log-scale 16384 .20 1` |
| F190 | `--qk 1.48 --log-scale 16384 .20 1 --conditions 4k 16k 65k --batch-tokens 32768` |
| F191 | `--qk 1.48 --log-scale 16384 .20 1 --conditions swapped --sources book code` |
| F192 | `--qk 1.48 --log-scale 16384 .20 1 --recent-beta -0.125` |
| F193 | `--qk 1.48 --log-scale 16384 .20 1 --recent-beta 0.125` |
| F194 | `--qk 1.48 --log-scale 16384 .20 1 --sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F195 | `--qk 1.48 --log-scale 16384 .20 1 --sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 64k full` |
| F196 | `--qk 1.48 --log-scale 16384 .20 1 --sources book agent --conditions 4k 16k 32k full --token-losses` |
| F197 | `--qk 1.48 --log-scale 16384 .20 1 --sources code --conditions 4k 16k 32k full --token-losses` |
| F198 | `--qk 1.48 --log-scale 16384 .20 1 --sources code --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F199 | `--qk 1.48 --log-scale 16384 .20 1 --tail-slope 0` |
| F200 | `--qk 1.48 --log-scale 16384 .20 1 --tail-slope 0.1` |
| F201 | `--qk 1.48 --log-scale 16384 .20 1 --tail-slope 0.3` |
| F202 | `--qk 1.48 --log-scale 5632 .113 1` |
| F203 | `--qk 1.48 --log-scale 5632 .113 1 --conditions 4k 16k 65k --batch-tokens 32768` |
| F204 | `--qk 1.48 --log-scale 5632 .113 1 --conditions 4k full --sources book code --per-source 8 --batch-tokens 16384 --history-guard 0 --similarity-scale 16 --arm blend_0125 --repeats 3` |
| F205 | `--qk 1.48 --log-scale 5632 .113 1 --conditions swapped --sources book code` |
| F206 | `--qk 1.48 --log-scale 5632 .113 1 --continuous-cache --sources book code --conditions 4k 16k full` |
| F207 | `--qk 1.48 --log-scale 5632 .113 1 --sources agent` |
| F208 | `--qk 1.48 --log-scale 5632 .113 1 --sources agent --conditions 4k 16k 32k full` |
| F209 | `--qk 1.48 --log-scale 5632 .113 1 --sources book` |
| F210 | `--qk 1.48 --log-scale 5632 .113 1 --sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F211 | `--qk 1.48 --log-scale 5632 .113 1 --sources book agent` |
| F212 | `--qk 1.48 --log-scale 5632 .113 1 --sources book agent --conditions 4k 16k 32k full --history-guard 0 --token-losses` |
| F213 | `--qk 1.48 --log-scale 5632 .113 1 --sources book agent --conditions 4k 16k 32k full --history-guard 0 --token-losses --batch-tokens 16384 --coefficient .125` |
| F214 | `--qk 1.48 --log-scale 5632 .113 1 --sources book agent --conditions 4k 16k 32k full --history-guard 0 --token-losses --batch-tokens 16384 --coefficient .25` |
| F215 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code` |
| F216 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full` |
| F217 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0` |
| F218 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --similarity-scale 16 --token-losses --entropy-coefficient .25` |
| F219 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses` |
| F220 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses --batch-tokens 16384 --coefficient .125` |
| F221 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses --batch-tokens 16384 --coefficient .25` |
| F222 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 16384` |
| F223 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 4096` |
| F224 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --similarity-scale 32` |
| F225 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --similarity-scale 8` |
| F226 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions full --history-guard 0` |
| F227 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr` |
| F228 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --depth-ramp -.08` |
| F229 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --depth-ramp .08` |
| F230 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-h-a-0.npz` |
| F231 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-h-a-128.npz` |
| F232 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-h-a-32.npz` |
| F233 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-h-a-512.npz` |
| F234 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-l-a-128.npz` |
| F235 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-l-a-32.npz` |
| F236 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-l-a-512.npz` |
| F237 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-s-a-0.npz` |
| F238 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-s-a-128.npz` |
| F239 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-s-a-32.npz` |
| F240 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-s-a-512.npz` |
| F241 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --uniform-ramp -.08` |
| F242 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --uniform-ramp .08` |
| F243 | `--qk 1.48 --log-scale 5632 .113 1 --sources code` |
| F244 | `--qk 1.48 --log-scale 5632 .113 1 --sources code --conditions 4k 16k 32k full --history-guard 0 --token-losses` |
| F245 | `--qk 1.48 --log-scale 5632 .113 1 --sources code --conditions 4k 16k 32k full --history-guard 0 --token-losses --batch-tokens 16384 --coefficient .125` |
| F246 | `--qk 1.48 --log-scale 5632 .113 1 --sources code --conditions 4k 16k 32k full --history-guard 0 --token-losses --batch-tokens 16384 --coefficient .25` |
| F247 | `--qk 1.48 --log-scale 5632 .113 1 --sources code --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F248 | `--qk 1.48 --log-scale 5632 .113 1 --token-losses --sources book code lookup mrcr` |
| F249 | `--qk 1.48 --log-scale 8192 0.14 1 --batch-tokens 32768` |
| F250 | `--qk 1.66 --log-scale 32768 0.2025 1 --sources book code lookup mrcr` |
| F251 | `--qk 1.66 --log-scale 65536 .1 2` |
| F252 | `--qk 1.66 --log-scale 65536 .20 1` |
| F253 | `--rate .003 --save 0 1 --smoke` |
| F254 | `--rate .003 --save 0 32 128 512` |
| F255 | `--rate .01 --save 0 32 128 512` |
| F256 | `--seed 170 --rows 512` |
| F257 | `--seed 171 --rows 2048` |
| F258 | `--sources agent` |
| F259 | `--sources agent --conditions 4k 16k 32k full` |
| F260 | `--sources book --conditions 4k 16k 32k 64k 128k full --token-losses` |
| F261 | `--sources book --conditions 4k 16k 32k full --token-losses` |
| F262 | `--sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F263 | `--sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 64k full` |
| F264 | `--sources book --token-losses` |
| F265 | `--sources book agent` |
| F266 | `--sources book agent --conditions 4k 16k 32k full --history-guard 0 --token-losses` |
| F267 | `--sources book agent --conditions 4k 16k 32k full --token-losses` |
| F268 | `--sources book code --conditions 4k 16k 32k full` |
| F269 | `--sources book code --conditions 4k 16k 32k full --history-guard 0` |
| F270 | `--sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses` |
| F271 | `--sources book code --conditions 4k 16k full --per-source 1 --qk 1.48 --log-scale 16384 .20 1 --token-losses` |
| F272 | `--sources book code --conditions 4k 16k full --per-source 1 --qk 1.48 --log-scale 16384 .20 1 --token-losses --global-kv clone` |
| F273 | `--sources book code --token-losses` |
| F274 | `--sources book code agent` |
| F275 | `--sources book code lookup mrcr` |
| F276 | `--sources book code lookup mrcr --log-scale 16384 0.2 1` |
| F277 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .2 1` |
| F278 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1` |
| F279 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1 --token-losses` |
| F280 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1 --token-losses --global-kv expanded` |
| F281 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1 --token-losses --recent-beta -0.125` |
| F282 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1 --token-losses --recent-beta 0.125` |
| F283 | `--sources book code lookup mrcr --qk 1.48 --log-scale 5632 .113 1` |
| F284 | `--sources book code lookup mrcr --qk 1.48 --log-scale 5632 .113 1 --token-losses` |
| F285 | `--sources book code lookup mrcr --token-losses` |
| F286 | `--sources code --conditions 4k 16k 32k 64k 128k full --token-losses` |
| F287 | `--sources code --conditions 4k 16k 32k full --history-guard 0 --token-losses` |
| F288 | `--sources code --conditions 4k 16k 32k full --token-losses` |
| F289 | `--sources code --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F290 | `--token-losses` |
| F291 | `--token-losses --conditions 4k full --sources book code agent` |
| F292 | `--token-losses --conditions 4k full --sources book code agent --batch-tokens 32768` |
| F293 | `--updates 128 --intact-plan slots-d768-u128-a.npz e865366848e0521e2c86aa969a37344c69c9d38b0006a47cd81f3c7242c36b53 --intact-source natural-s171-2048-b.npz b75b3a286f41ff743b01eb3da84944a8ade431617c70041fa41fccb8761b9834` |
| F294 | `--updates 128 --long-weight 4 --long-pool-min 262144` |
| F295 | `--updates 128 --max-pairs 1024` |
| F296 | `--updates 256 --at-update 32 --at-update 128` |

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
| K12 | `cg169-d1024-65k-x16-128-direct4k-growing-frozenqb-d1c8cc99` |
| K13 | `cg169-d1024-65k-x16-128-direct4k-growing-kv1to2-87583140` |
| K14 | `cg169-d1024-65k-x16-128-growing-98f75f67` |
| K15 | `cg169-d1024-65k-x16-1429-from1024-9b5263c5` |
| K16 | `cg169-d1024-65k-x16-1429-growing-from1024-444c3823` |
| K17 | `cg169-d1024-65k-x16-1429-growing-from1024-79fa758e` |
| K18 | `cg169-d1024-65k-x16-512-p256-growing-319fb8f5` |
| K19 | `cg169-d1024-65k-x16-640-p128-growing-693ae728` |
| K20 | `cg169-d1024-65k-x16-768-direct4k-growing-c986e1cf` |
| K21 | `cg169-d1024-65k-x4-1024-4c4963ec` |
| K22 | `cg169-d1024-65k-x4-1024-early-from128-0e73abfd` |
| K23 | `cg169-d1024-65k-x4-1024-from128-024c8e0d` |
| K24 | `cg169-d1024-65k-x4-1024-growing-5c6482fa` |
| K25 | `cg169-d1024-65k-x4-128-54fd1d59` |
| K26 | `cg169-d1024-65k-x4-128-early-8e15024e` |
| K27 | `cg169-d1024-65k-x4-1429-from1024-07280659` |
| K28 | `cg169-d1024-65k-x4-1429-from1024-84038fb2` |
| K29 | `cg169-d1024-65k-x4-1429-growing-from1024-618e7204` |
| K30 | `cg169-d1024-65k-x4-512-p256-202ed4a0` |
| K31 | `cg169-d1024-65k-x4-768-direct4k-a6b153fd` |
| K32 | `cg169-d1536-16k-x1-256-n4cp1-186af3c0` |
| K33 | `cg169-d1536-16k-x16-256-n4cp1-25f40583` |
| K34 | `cg169-d1536-262k-x16-754-growing-8b776e41` |
| K35 | `cg169-d1536-262k-x4-754-6d8e74c6` |
| K36 | `cg169-d1536-65k-x16-1024-n4cp1-from128-4e41a03b` |
| K37 | `cg169-d1536-65k-x16-128-n4cp1-bf01be3f` |
| K38 | `cg169-d1536-65k-x4-1024-n4cp1-from128-21875b89` |
| K39 | `cg169-d1536-65k-x4-128-n4cp1-4cd795a8` |
| K40 | `cg169-d2048-16k-x1-256-gb200-4b5203ca` |
| K41 | `cg169-d2048-16k-x16-2048-growing-gb200-990270aa` |
| K42 | `cg169-d2048-16k-x16-256-gb200-e20d4b0d` |
| K43 | `cg169-d2048-16k-x4-2048-gb200-486cb765` |
| K44 | `cg169-d2048-65k-x16-2048-direct4k-growing-gb200-b696bd7f` |
| K45 | `cg169-d2048-65k-x16-2048-p2048-growing-gb200-from512-6cf90148` |
| K46 | `cg169-d2048-65k-x16-512-p2048-gb200-13e81c70` |
| K47 | `cg169-d2048-65k-x16-512-p2048-growing-gb200-629d81bb` |
| K48 | `cg169-d2048-65k-x4-128-p2048-lr0p31648-gb200-e1b29a07` |
| K49 | `cg169-d2048-65k-x4-512-p2048-gb200-3a5e25c1` |
| K50 | `cg169-d2048-65k-x4-512-p2048-growing-gb200-bfcdf408` |
| K51 | `cg169-d512-16k-x1-256-f6559370` |
| K52 | `cg169-d512-16k-x16-256-distant16-3da4ce0c` |
| K53 | `cg169-d512-16k-x16-256-distant4-81f5ab19` |
| K54 | `cg169-d512-16k-x16-256-f49dfb37` |
| K55 | `cg169-d512-16k-x16-256-growing-20bde503` |
| K56 | `cg169-d512-16k-x16-256-growing-54b8d883` |
| K57 | `cg169-d512-16k-x16-256-lr2-31bbe88a` |
| K58 | `cg169-d512-16k-x16-256-replay0p02-3697b212` |
| K59 | `cg169-d512-16k-x4-1153-from256-4824810c` |
| K60 | `cg169-d512-16k-x4-256-50ec29f7` |
| K61 | `cg169-d512-16k-x4-256-951ae02a` |
| K62 | `cg169-d512-16k-x4-256-growing-e2ea021b` |
| K63 | `cg169-d512-16k-x4-256-growing-e47430a8` |
| K64 | `cg169-d512-16k-x4-256-growing-lr0p75-aa6905db` |
| K65 | `cg169-d512-16k-x64-256-9bdbc3d5` |
| K66 | `cg169-d512-262k-x16-33-growing-73bb272f` |
| K67 | `cg169-d512-262k-x4-33-2ebd5969` |
| K68 | `cg169-d512-65k-x1-128-de778bdb` |
| K69 | `cg169-d512-65k-x16-128-0f9db6a4` |
| K70 | `cg169-d512-65k-x16-128-growing-98f75f67` |
| K71 | `cg169-d512-65k-x4-128-54fd1d59` |
| K72 | `cg169-d512-65k-x4-184-p1153-a5c2447e` |
| K73 | `cg169-d512-65k-x4-184-p1153-growing-ed0cdeae` |
| K74 | `cg169-d512-65k-x64-128-98bff48f` |
| K75 | `cg169-d768-16k-x1-256-f6559370` |
| K76 | `cg169-d768-16k-x16-256-f49dfb37` |
| K77 | `cg169-d768-16k-x16-256-growing-20bde503` |
| K78 | `cg169-d768-16k-x4-256-951ae02a` |
| K79 | `cg169-d768-16k-x4-256-growing-e47430a8` |
| K80 | `cg169-d768-262k-x16-95-growing-0beff900` |
| K81 | `cg169-d768-262k-x4-95-73a1bcf6` |
| K82 | `cg169-d768-65k-x1-128-de778bdb` |
| K83 | `cg169-d768-65k-x1-384-from128-77837f35` |
| K84 | `cg169-d768-65k-x16-128-direct4k-growing-cap1p35-8116130b` |
| K85 | `cg169-d768-65k-x16-128-direct4k-growing-cap1p5-e0c21905` |
| K86 | `cg169-d768-65k-x16-128-direct4k-growing-distilladaptive-20e2160e` |
| K87 | `cg169-d768-65k-x16-128-direct4k-growing-distillce-cdd66793` |
| K88 | `cg169-d768-65k-x16-128-direct4k-growing-distillconstant-a2c14c33` |
| K89 | `cg169-d768-65k-x16-128-direct4k-growing-frozenqb-9a2b82ff` |
| K90 | `cg169-d768-65k-x16-128-growing-98f75f67` |
| K91 | `cg169-d768-65k-x16-128-growing-intact-08130c98` |
| K92 | `cg169-d768-65k-x16-128-growing-natural-3f0d7bcc` |
| K93 | `cg169-d768-65k-x16-128-growing-row-9012cd0f` |
| K94 | `cg169-d768-65k-x16-256-direct4k-growing-adam0p25-1a63a3ba` |
| K95 | `cg169-d768-65k-x16-256-direct4k-growing-bank0p25-8091303d` |
| K96 | `cg169-d768-65k-x16-256-direct4k-growing-bank0p25-adam0p25-9bca3e0c` |
| K97 | `cg169-d768-65k-x16-256-direct4k-growing-lr0p25-28c3d59c` |
| K98 | `cg169-d768-65k-x16-384-76c8b9cb` |
| K99 | `cg169-d768-65k-x16-384-growing-from128-adf862dd` |
| K100 | `cg169-d768-65k-x16-512-p256-growing-069beaa2` |
| K101 | `cg169-d768-65k-x16-534-from384-6a03547f` |
| K102 | `cg169-d768-65k-x16-534-growing-from384-4186e0ed` |
| K103 | `cg169-d768-65k-x16-640-p128-growing-f819934c` |
| K104 | `cg169-d768-65k-x16-768-direct4k-growing-f72c2318` |
| K105 | `cg169-d768-65k-x4-128-54fd1d59` |
| K106 | `cg169-d768-65k-x4-128-early-8e15024e` |
| K107 | `cg169-d768-65k-x4-128-growing-d1f511ff` |
| K108 | `cg169-d768-65k-x4-128-growing-pool262144-16679cbc` |
| K109 | `cg169-d768-65k-x4-128-growing-prefix4-86555cc4` |
| K110 | `cg169-d768-65k-x4-128-growing-row-6c5eb72b` |
| K111 | `cg169-d768-65k-x4-128-growing-tail3-f2831894` |
| K112 | `cg169-d768-65k-x4-384-bd2fc568` |
| K113 | `cg169-d768-65k-x4-384-from128-82189c0f` |
| K114 | `cg169-d768-65k-x4-384-growing-7e3fe02f` |
| K115 | `cg169-d768-65k-x4-384-growing-from128-5e1ee3ab` |
| K116 | `cg169-d768-65k-x4-512-p256-3971053a` |
| K117 | `cg169-d768-65k-x4-534-from384-91165031` |
| K118 | `cg169-d768-65k-x4-534-growing-from384-59d2cffa` |
| K119 | `cg169-d768-65k-x4-768-direct4k-ea09aa31` |
| K120 | `mochiko-d1024-ctx4k` |

## Training attempts

| Job | Snapshot | Profile | Workers | Size | Flags | Artifact | State |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cg169-tr1024-16-x1-a | train2 | R03 | 4×8 H100, CP1 | d1024 | F65 | K01 | succeeded |
| cg169-tr1024-16-x16-a | train2 | R03 | 4×8 H100, CP1 | d1024 | F70 | K02 | succeeded |
| cg169-tr1024-16-x16-grow-a | train7 | R03 | 4×8 H100, CP1 | d1024 | F73 | K03 | succeeded |
| cg169-tr1024-16-x4-a | train7 | R03 | 4×8 H100, CP1 | d1024 | F79 | K04 | succeeded |
| cg169-tr1024-262-x16-grow-to254-a | train27 | R03 | 2×8 H100, CP8 | d1024 | F85 | K05 | succeeded |
| cg169-tr1024-262-x4-to254-a | train27 | R03 | 2×8 H100, CP8 | d1024 | F86 | K06 | succeeded |
| cg169-tr1024-65-x1-a | train4 | R03 | 1×8 H100, CP1 | d1024 | F111 | K08 | succeeded |
| cg169-tr1024-65-x1-to1024-a | train8 | R09 | 1×8 H100, CP1 | d1024 | F99 | K07 | succeeded |
| cg169-tr1024-65-x16-grow-a | train4 | R03 | 1×8 H100, CP1 | d1024 | F113 | K14 | succeeded |
| cg169-tr1024-65-x16-grow-direct-cap1p15-n2cp1-to128-b | train34 | R07 | 2×8 H100, CP1 | d1024 | F109 | – | running |
| cg169-tr1024-65-x16-grow-direct-cap1p35-n2cp1-to128-a | train32 | R03 | 2×8 H100, CP1 | d1024 | F122 | – | killed |
| cg169-tr1024-65-x16-grow-direct-cap1p35-n2cp1-to128-b | train34 | R07 | 2×8 H100, CP1 | d1024 | F110 | – | running |
| cg169-tr1024-65-x16-grow-direct-cap1p35-to128-a | train32 | R03 | 1×8 H100, CP1 | d1024 | F121 | – | failed |
| cg169-tr1024-65-x16-grow-direct-frozenqb-to128-a | train29 | R03 | 1×8 H100, CP1 | d1024 | F124 | K12 | succeeded |
| cg169-tr1024-65-x16-grow-direct-kv-to128-a | train33 | R03 | 1×8 H100, CP1 | d1024 | F120 | K13 | succeeded |
| cg169-tr1024-65-x16-grow-direct-to768-a | train23 | R03 | 1×8 H100, CP1 | d1024 | F176 | K20 | succeeded |
| cg169-tr1024-65-x16-grow-p256-to512-a | train22 | R03 | 1×8 H100, CP1 | d1024 | F166 | K18 | succeeded |
| cg169-tr1024-65-x16-grow-parent128-to640-a | train26 | R03 | 1×8 H100, CP1 | d1024 | F175 | K19 | succeeded |
| cg169-tr1024-65-x16-grow-seed169-to1024-a | train17 | R03 | 1×8 H100, CP1 | d1024 | F95 | K10 | succeeded |
| cg169-tr1024-65-x16-grow-seed169-to1429-a | train22 | R03 | 1×8 H100, CP1 | d1024 | F139 | K17 | succeeded |
| cg169-tr1024-65-x16-grow-to1024-a | train8 | R09 | 1×8 H100, CP1 | d1024 | F100 | K11 | succeeded |
| cg169-tr1024-65-x16-grow-to1429-a | train22 | R03 | 1×8 H100, CP1 | d1024 | F142 | K16 | succeeded |
| cg169-tr1024-65-x16-std-to1024-a | train10 | R03 | 1×8 H100, CP1 | d1024 | F94 | K09 | succeeded |
| cg169-tr1024-65-x16-to1429-a | train22 | R03 | 1×8 H100, CP1 | d1024 | F138 | K15 | succeeded |
| cg169-tr1024-65-x4-a | train7 | R03 | 1×8 H100, CP1 | d1024 | F126 | K25 | succeeded |
| cg169-tr1024-65-x4-direct-to768-a | train23 | R03 | 1×8 H100, CP1 | d1024 | F177 | K31 | succeeded |
| cg169-tr1024-65-x4-early-a | train13 | R03 | 1×8 H100, CP1 | d1024 | F128 | K26 | succeeded |
| cg169-tr1024-65-x4-early-to1024-a | train14 | R03 | 1×8 H100, CP1 | d1024 | F96 | K22 | succeeded |
| cg169-tr1024-65-x4-grow-to1024-a | train10 | R03 | 1×8 H100, CP1 | d1024 | F97 | K24 | succeeded |
| cg169-tr1024-65-x4-grow-to1429-a | train22 | R03 | 1×8 H100, CP1 | d1024 | F140 | K29 | succeeded |
| cg169-tr1024-65-x4-p256-to512-a | train22 | R03 | 1×8 H100, CP1 | d1024 | F170 | K30 | succeeded |
| cg169-tr1024-65-x4-seed169-to1024-a | train17 | R03 | 1×8 H100, CP1 | d1024 | F98 | K21 | succeeded |
| cg169-tr1024-65-x4-seed169-to1429-a | train22 | R03 | 1×8 H100, CP1 | d1024 | F141 | K28 | succeeded |
| cg169-tr1024-65-x4-to1024-a | train8 | R09 | 1×8 H100, CP1 | d1024 | F102 | K23 | succeeded |
| cg169-tr1024-65-x4-to1429-a | train22 | R03 | 1×8 H100, CP1 | d1024 | F143 | K27 | succeeded |
| cg169-tr1536-16-x1-a | train2 | R03 | 8×8 H100, CP1 | d1536 | F65 | – | killed |
| cg169-tr1536-16-x1-b | train2 | R07 | 8×8 H100, CP1 | d1536 | F65 | – | killed |
| cg169-tr1536-16-x1-block-a | train7 | R08 | 4×8 H100, CP1 | d1536 | F63 | K32 | succeeded |
| cg169-tr1536-16-x1-c | train6 | R07 | 4×8 H100, CP1 | d1536 | F68 | – | killed |
| cg169-tr1536-16-x1-cp4-a | train7 | R07 | 4×8 H100, CP4 | d1536 | F69 | – | killed |
| cg169-tr1536-16-x1-d | train6 | R06 | 4×8 H100, CP1 | d1536 | F68 | – | killed |
| cg169-tr1536-16-x1-gb-a | train7 | R26 | 8×4 GB200, CP1 | d1536 | F67 | – | killed |
| cg169-tr1536-16-x16-block-a | train7 | R08 | 4×8 H100, CP1 | d1536 | F64 | K33 | succeeded |
| cg169-tr1536-16-x16-gb-a | train7 | R26 | 8×4 GB200, CP1 | d1536 | F72 | – | killed |
| cg169-tr1536-262-x16-grow-to754-a | train27 | R03 | 4×8 H100, CP4 | d1536 | F89 | – | running |
| cg169-tr1536-262-x4-to754-a | train27 | R03 | 4×8 H100, CP4 | d1536 | F90 | K35 | succeeded |
| cg169-tr1536-65-x16-grow-cp2-a | train17 | R08 | 4×8 H100, CP2 | d1536 | F167 | – | killed |
| cg169-tr1536-65-x16-grow-dense-gb-a | train20 | R26 | 4×4 GB200, CP1 | d1536 | F165 | – | killed |
| cg169-tr1536-65-x16-grow-diag-gb-a | train18 | R26 | 4×4 GB200, CP1 | d1536 | F164 | – | killed |
| cg169-tr1536-65-x16-grow-n1-gb-a | train15 | R26 | 2×4 GB200, CP1 | d1536 | F162 | – | killed |
| cg169-tr1536-65-x16-grow-n2-gb-a | train15 | R26 | 4×4 GB200, CP1 | d1536 | F163 | – | killed |
| cg169-tr1536-65-x16-grow-nolt-cp1-a | train15 | R05 | 4×8 H100, CP1 | d1536 | F103 | – | killed |
| cg169-tr1536-65-x16-grow-serial-cp1-b | train15 | R25 | 4×8 H100, CP1 | d1536 | F105 | – | killed |
| cg169-tr1536-65-x16-grow-serial-cp1-c | train15 | R04 | 4×8 H100, CP1 | d1536 | F104 | – | killed |
| cg169-tr1536-65-x16-grow-serial-cp1-n1-a | train15 | R04 | 1×8 H100, CP1 | d1536 | F106 | – | killed |
| cg169-tr1536-65-x16-grow-sync-cp1-a | train15 | R08 | 4×8 H100, CP1 | d1536 | F107 | – | killed |
| cg169-tr1536-65-x16-std-cp1-a | train15 | R08 | 4×8 H100, CP1 | d1536 | F125 | K37 | succeeded |
| cg169-tr1536-65-x16-to1024-sync-cp1-a | train15 | R08 | 4×8 H100, CP1 | d1536 | F101 | K36 | succeeded |
| cg169-tr1536-65-x4-block-a | train7 | R08 | 4×8 H100, CP4 | d1536 | F126 | – | killed |
| cg169-tr1536-65-x4-cp1-a | train13 | R08 | 4×8 H100, CP1 | d1536 | F136 | – | killed |
| cg169-tr1536-65-x4-sync-cp1-a | train15 | R08 | 4×8 H100, CP1 | d1536 | F108 | K39 | succeeded |
| cg169-tr1536-65-x4-to1024-sync-cp1-a | train15 | R08 | 4×8 H100, CP1 | d1536 | F93 | K38 | succeeded |
| cg169-tr2048-16-x1-gb-a | train7 | R26 | 16×4 GB200, CP1 | d2048 | F66 | K40 | succeeded |
| cg169-tr2048-16-x16-gb-a | train7 | R26 | 16×4 GB200, CP1 | d2048 | F71 | K42 | succeeded |
| cg169-tr2048-16-x16-grow-to2048-gb-a | train8 | R27 | 16×4 GB200, CP1 | d2048 | F61 | K41 | succeeded |
| cg169-tr2048-16-x4-to2048-gb-a | train8 | R27 | 16×4 GB200, CP1 | d2048 | F62 | K43 | succeeded |
| cg169-tr2048-65-x16-grow-direct-to2048-gb-a | train26 | R26 | 16×4 GB200, CP1 | d2048 | F146 | K44 | succeeded |
| cg169-tr2048-65-x16-grow-to2048-gb-a | train10 | R26 | 16×4 GB200, CP1 | d2048 | F147 | K45 | succeeded |
| cg169-tr2048-65-x16-grow-to512-gb-a | train10 | R26 | 16×4 GB200, CP1 | d2048 | F161 | K47 | succeeded |
| cg169-tr2048-65-x16-to512-gb-a | train10 | R26 | 16×4 GB200, CP1 | d2048 | F160 | K46 | succeeded |
| cg169-tr2048-65-x4-grow-to512-gb-a | train10 | R26 | 16×4 GB200, CP1 | d2048 | F169 | K50 | succeeded |
| cg169-tr2048-65-x4-lr316-gb-a | train10 | R26 | 16×4 GB200, CP1 | d2048 | F127 | K48 | succeeded |
| cg169-tr2048-65-x4-to2048-gb-a | train10 | R26 | 16×4 GB200, CP1 | d2048 | F148 | – | running |
| cg169-tr2048-65-x4-to512-gb-a | train10 | R26 | 16×4 GB200, CP1 | d2048 | F168 | K49 | succeeded |
| cg169-tr512-16-x1-a | train2 | R03 | 1×8 H100, CP1 | d512 | F65 | K51 | succeeded |
| cg169-tr512-16-x16-a | train2 | R03 | 1×8 H100, CP1 | d512 | F70 | K54 | succeeded |
| cg169-tr512-16-x16-agent-a | train7 | R03 | 1×8 H100, CP1 | d512 | F74 | K56 | succeeded |
| cg169-tr512-16-x16-dist16-a | train5 | R03 | 1×8 H100, CP1 | d512 | F75 | K52 | succeeded |
| cg169-tr512-16-x16-dist4-a | train5 | R03 | 1×8 H100, CP1 | d512 | F76 | K53 | succeeded |
| cg169-tr512-16-x16-grow-a | train4 | R03 | 1×8 H100, CP1 | d512 | F73 | K55 | succeeded |
| cg169-tr512-16-x16-lr2-a | train10 | R03 | 1×8 H100, CP1 | d512 | F77 | K57 | succeeded |
| cg169-tr512-16-x16-replay-a | train11 | R03 | 1×8 H100, CP1 | d512 | F78 | K58 | succeeded |
| cg169-tr512-16-x4-a | train4 | R03 | 1×8 H100, CP1 | d512 | F79 | K61 | succeeded |
| cg169-tr512-16-x4-grow-a | train17 | R03 | 1×8 H100, CP1 | d512 | F80 | K63 | succeeded |
| cg169-tr512-16-x4-grow-lr75-s169-a | train17 | R03 | 1×8 H100, CP1 | d512 | F81 | – | failed |
| cg169-tr512-16-x4-grow-s169-a | train17 | R03 | 1×8 H100, CP1 | d512 | F83 | K62 | succeeded |
| cg169-tr512-16-x4-std-s169-a | train17 | R03 | 1×8 H100, CP1 | d512 | F82 | K60 | succeeded |
| cg169-tr512-16-x4-to1153-a | train13 | R03 | 1×8 H100, CP1 | d512 | F60 | K59 | succeeded |
| cg169-tr512-16-x64-a | train4 | R03 | 1×8 H100, CP1 | d512 | F84 | K65 | succeeded |
| cg169-tr512-262-x16-grow-to33-a | train27 | R03 | 1×8 H100, CP4 | d512 | F87 | K66 | succeeded |
| cg169-tr512-262-x4-to33-a | train27 | R03 | 1×8 H100, CP4 | d512 | F88 | K67 | succeeded |
| cg169-tr512-65-x1-a | train2 | R03 | 1×8 H100, CP1 | d512 | F111 | K68 | succeeded |
| cg169-tr512-65-x16-a | train2 | R03 | 1×8 H100, CP1 | d512 | F112 | K69 | succeeded |
| cg169-tr512-65-x16-grow-a | train4 | R03 | 1×8 H100, CP1 | d512 | F113 | K70 | succeeded |
| cg169-tr512-65-x4-a | train4 | R03 | 1×8 H100, CP1 | d512 | F126 | K71 | succeeded |
| cg169-tr512-65-x4-full-a | train14 | R03 | 1×8 H100, CP1 | d512 | F144 | K72 | succeeded |
| cg169-tr512-65-x4-grow-full-a | train14 | R03 | 1×8 H100, CP1 | d512 | F145 | K73 | succeeded |
| cg169-tr512-65-x64-a | train4 | R03 | 1×8 H100, CP1 | d512 | F137 | K74 | succeeded |
| cg169-tr512-base-a | train1 | R02 | 1×8 H100, CP1 | d512 | F296 | – | failed |
| cg169-tr768-16-x1-a | train2 | R03 | 2×8 H100, CP1 | d768 | F65 | K75 | succeeded |
| cg169-tr768-16-x16-a | train2 | R03 | 2×8 H100, CP1 | d768 | F70 | K76 | succeeded |
| cg169-tr768-16-x16-grow-a | train7 | R03 | 2×8 H100, CP1 | d768 | F73 | K77 | succeeded |
| cg169-tr768-16-x4-a | train7 | R03 | 2×8 H100, CP1 | d768 | F79 | K78 | succeeded |
| cg169-tr768-16-x4-grow-a | train17 | R03 | 2×8 H100, CP1 | d768 | F80 | K79 | succeeded |
| cg169-tr768-262-x16-grow-to95-a | train27 | R03 | 2×8 H100, CP8 | d768 | F91 | K80 | succeeded |
| cg169-tr768-262-x4-to95-a | train27 | R03 | 2×8 H100, CP8 | d768 | F92 | K81 | succeeded |
| cg169-tr768-65-x1-a | train4 | R03 | 1×8 H100, CP1 | d768 | F111 | K82 | succeeded |
| cg169-tr768-65-x1-to384-a | train8 | R03 | 1×8 H100, CP1 | d768 | F156 | K83 | succeeded |
| cg169-tr768-65-x16-grow-a | train4 | R03 | 1×8 H100, CP1 | d768 | F113 | K90 | succeeded |
| cg169-tr768-65-x16-grow-direct-adam-to256-a | train25 | R03 | 1×8 H100, CP1 | d768 | F149 | K94 | succeeded |
| cg169-tr768-65-x16-grow-direct-all-to256-a | train25 | R03 | 1×8 H100, CP1 | d768 | F152 | K97 | succeeded |
| cg169-tr768-65-x16-grow-direct-bank-to256-a | train25 | R03 | 1×8 H100, CP1 | d768 | F150 | K95 | succeeded |
| cg169-tr768-65-x16-grow-direct-both-to256-a | train25 | R03 | 1×8 H100, CP1 | d768 | F151 | K96 | succeeded |
| cg169-tr768-65-x16-grow-direct-cap1p35-to128-a | train32 | R03 | 1×8 H100, CP1 | d768 | F121 | K84 | succeeded |
| cg169-tr768-65-x16-grow-direct-cap1p5-to128-a | train32 | R03 | 1×8 H100, CP1 | d768 | F123 | K85 | succeeded |
| cg169-tr768-65-x16-grow-direct-dadaptive-to128-a | train30 | R03 | 1×8 H100, CP1 | d768 | F117 | K86 | succeeded |
| cg169-tr768-65-x16-grow-direct-dce-to128-a | train30 | R03 | 1×8 H100, CP1 | d768 | F118 | K87 | succeeded |
| cg169-tr768-65-x16-grow-direct-dconstant-to128-a | train31 | R03 | 1×8 H100, CP1 | d768 | F119 | K88 | succeeded |
| cg169-tr768-65-x16-grow-direct-frozenqb-to128-a | train29 | R03 | 1×8 H100, CP1 | d768 | F124 | K89 | succeeded |
| cg169-tr768-65-x16-grow-direct-to768-a | train23 | R03 | 1×8 H100, CP1 | d768 | F176 | K104 | succeeded |
| cg169-tr768-65-x16-grow-intact-u128-a | intact4 | R03 | 1×8 H100, CP1 | d768 | F115 | K91 | succeeded |
| cg169-tr768-65-x16-grow-natural-u128-a | intact4 | R03 | 1×8 H100, CP1 | d768 | F116 | K92 | succeeded |
| cg169-tr768-65-x16-grow-p256-to512-a | train22 | R03 | 1×8 H100, CP1 | d768 | F166 | K100 | succeeded |
| cg169-tr768-65-x16-grow-parent128-to640-a | train26 | R03 | 1×8 H100, CP1 | d768 | F175 | K103 | succeeded |
| cg169-tr768-65-x16-grow-row-a | train21 | R03 | 1×8 H100, CP1 | d768 | F114 | K93 | succeeded |
| cg169-tr768-65-x16-grow-to384-a | train8 | R03 | 1×8 H100, CP1 | d768 | F157 | K99 | succeeded |
| cg169-tr768-65-x16-grow-to534-a | train22 | R03 | 1×8 H100, CP1 | d768 | F172 | K102 | succeeded |
| cg169-tr768-65-x16-to384-a | train10 | R03 | 1×8 H100, CP1 | d768 | F153 | K98 | succeeded |
| cg169-tr768-65-x16-to534-a | train22 | R03 | 1×8 H100, CP1 | d768 | F171 | K101 | succeeded |
| cg169-tr768-65-x4-a | train7 | R03 | 1×8 H100, CP1 | d768 | F126 | K105 | succeeded |
| cg169-tr768-65-x4-direct-to768-a | train23 | R03 | 1×8 H100, CP1 | d768 | F177 | K119 | succeeded |
| cg169-tr768-65-x4-early-a | train13 | R03 | 1×8 H100, CP1 | d768 | F128 | K106 | succeeded |
| cg169-tr768-65-x4-grow-a | train7 | R03 | 1×8 H100, CP1 | d768 | F129 | K107 | succeeded |
| cg169-tr768-65-x4-grow-pool262144-a | train16 | R03 | 1×8 H100, CP1 | d768 | F131 | K108 | succeeded |
| cg169-tr768-65-x4-grow-prefix4-a | train24 | R03 | 1×8 H100, CP1 | d768 | F132 | K109 | succeeded |
| cg169-tr768-65-x4-grow-row-a | train21 | R03 | 1×8 H100, CP1 | d768 | F130 | K110 | succeeded |
| cg169-tr768-65-x4-grow-seed169-a | train12 | R03 | 1×8 H100, CP1 | d768 | F155 | K114 | succeeded |
| cg169-tr768-65-x4-grow-tail3-a | train12 | R03 | 1×8 H100, CP1 | d768 | F134 | K111 | succeeded |
| cg169-tr768-65-x4-grow-to384-a | train10 | R03 | 1×8 H100, CP1 | d768 | F159 | K115 | succeeded |
| cg169-tr768-65-x4-grow-to534-a | train22 | R03 | 1×8 H100, CP1 | d768 | F173 | K118 | succeeded |
| cg169-tr768-65-x4-p256-to512-a | train22 | R03 | 1×8 H100, CP1 | d768 | F170 | K116 | succeeded |
| cg169-tr768-65-x4-seed169-a | train12 | R03 | 1×8 H100, CP1 | d768 | F154 | K112 | succeeded |
| cg169-tr768-65-x4-to384-a | train8 | R03 | 1×8 H100, CP1 | d768 | F158 | K113 | succeeded |
| cg169-tr768-65-x4-to534-a | train22 | R03 | 1×8 H100, CP1 | d768 | F174 | K117 | succeeded |

## Attention fits

| Job | Snapshot | Profile | Cmd | Size | Flags | K/STEP | State |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cg169-ga-fit-d768-high-a | adapter4 | R18 | GT | d768 | F255 | K104/11548 | succeeded |
| cg169-ga-fit-d768-low-a | adapter4 | R18 | GT | d768 | F254 | K104/11548 | succeeded |
| cg169-ga-fit-d768-smoke-a | adapter4 | R18 | GT | d768 | F253 | K104/11548 | succeeded |
| cg169-qa-fit-d768-h-a | adapter2 | R22 | F | d768 | F38 | K107/14897 | succeeded |
| cg169-qa-fit-d768-l-a | adapter2 | R22 | F | d768 | F37 | K107/14897 | succeeded |
| cg169-qa-fit-d768-s-a | adapter2 | R22 | F | d768 | F39 | K107/14897 | succeeded |

## CPU checks

| Job | Snapshot | Profile | Cmd | Size | Flags | State |
| --- | --- | --- | --- | --- | --- | --- |
| cg169-audit-pool-d768-a | train17 | R01 | P | d768 | F294 | succeeded |
| cg169-audit-prefix-d768-f4-a | train24 | R10 | A | d768 | F133 | succeeded |
| cg169-audit-tail-d768-a | train12 | R10 | A | d768 | F135 | succeeded |
| cg169-icheck-d768-u128-a | intact4 | R01 | I | d768 | F293 | succeeded |
| cg169-natural-s171-2048-a | intact1 | R01 | N | - | F257 | failed |
| cg169-natural-s171-2048-b | intact2 | R01 | N | - | F257 | succeeded |
| cg169-qa-rows-s170-a | adapter1 | R01 | R | d768 | F256 | succeeded |
| cg169-slots-d768-u128-a | intact3 | R01 | H | d768 | F295 | succeeded |

## Evaluation attempts

| Job | Snapshot | Profile | Cmd | Panel | Size | Stage | Flags | K/STEP | State |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cg169-agdev-d1024-65x16gr-u1024-a | eval12 | R17 | G | D04 | d1024 | ctx65k | F203 | K11/40536 | succeeded |
| cg169-agdev-d1024-65x16gr-u128-a | eval12 | R17 | G | D04 | d1024 | ctx65k | F203 | K14/39640 | succeeded |
| cg169-agdev-d1024-65x16gr-u256-a | eval12 | R17 | G | D04 | d1024 | ctx65k | F203 | K11/39768 | succeeded |
| cg169-agdev-d1024-65x16gr-u512-a | eval12 | R17 | G | D04 | d1024 | ctx65k | F203 | K11/40024 | succeeded |
| cg169-agdev-d1024-65x16gsr-u1024-a | eval12 | R17 | G | D04 | d1024 | ctx65k | F203 | K10/40536 | succeeded |
| cg169-agdev-d1024-65x16gsr-u1429-a | eval12 | R17 | G | D04 | d1024 | ctx65k | F203 | K17/40941 | succeeded |
| cg169-agdev-d1024-65x4-u1024-a | eval12 | R17 | G | D04 | d1024 | ctx65k | F16 | K23/40536 | succeeded |
| cg169-agdev-d1024-65x4-u128-a | eval12 | R17 | G | D04 | d1024 | ctx65k | F16 | K25/39640 | succeeded |
| cg169-agdev-d1024-65x4-u256-a | eval12 | R17 | G | D04 | d1024 | ctx65k | F16 | K23/39768 | succeeded |
| cg169-agdev-d1024-65x4-u512-a | eval12 | R17 | G | D04 | d1024 | ctx65k | F16 | K23/40024 | succeeded |
| cg169-agdev-d1024-65x4s-u1024-a | eval12 | R17 | G | D04 | d1024 | ctx65k | F16 | K21/40536 | succeeded |
| cg169-agdev-d1024-65x4s-u1429-a | eval12 | R17 | G | D04 | d1024 | ctx65k | F16 | K28/40941 | succeeded |
| cg169-agdev-d2048-16x16g-u2048-a | eval12 | R13 | G | D04 | d2048 | ctx16k | F180 | K41/222836 | succeeded |
| cg169-agdev-d2048-16x4-u2048-a | eval12 | R13 | G | D04 | d2048 | ctx16k | F15 | K43/222836 | succeeded |
| cg169-agdev-d2048-65x16gd4k-u1024-a | eval12 | R13 | G | D04 | d2048 | ctx65k | F190 | K44/221812 | succeeded |
| cg169-agdev-d2048-65x16gd4k-u128-a | eval12 | R13 | G | D04 | d2048 | ctx65k | F190 | K44/220916 | succeeded |
| cg169-agdev-d2048-65x16gd4k-u2048-a | eval12 | R13 | G | D04 | d2048 | ctx65k | F190 | K44/222836 | succeeded |
| cg169-agdev-d2048-65x16gd4k-u256-a | eval12 | R13 | G | D04 | d2048 | ctx65k | F190 | K44/221044 | succeeded |
| cg169-agdev-d2048-65x16gd4k-u512-a | eval12 | R13 | G | D04 | d2048 | ctx65k | F190 | K44/221300 | succeeded |
| cg169-agdev-d2048-65x16gr-u1024-a | eval12 | R13 | G | D04 | d2048 | ctx65k | F203 | K45/223860 | succeeded |
| cg169-agdev-d2048-65x16gr-u128-a | eval12 | R13 | G | D04 | d2048 | ctx65k | F203 | K47/222964 | succeeded |
| cg169-agdev-d2048-65x16gr-u2048-a | eval12 | R13 | G | D04 | d2048 | ctx65k | F203 | K45/224884 | succeeded |
| cg169-agdev-d2048-65x16gr-u256-a | eval12 | R13 | G | D04 | d2048 | ctx65k | F203 | K47/223092 | succeeded |
| cg169-agdev-d2048-65x16gr-u512-a | eval12 | R13 | G | D04 | d2048 | ctx65k | F203 | K47/223348 | succeeded |
| cg169-agdev-d2048-65x4-u128-a | eval12 | R13 | G | D04 | d2048 | ctx65k | F16 | K49/222964 | succeeded |
| cg169-agdev-d2048-65x4-u256-a | eval12 | R13 | G | D04 | d2048 | ctx65k | F16 | K49/223092 | succeeded |
| cg169-agdev-d2048-65x4-u512-a | eval12 | R13 | G | D04 | d2048 | ctx65k | F16 | K49/223348 | succeeded |
| cg169-agdev-d768-65x16gr-u128-a | eval12 | R20 | G | D04 | d768 | ctx65k | F203 | K90/14897 | succeeded |
| cg169-agdev-d768-65x16gr-u256-a | eval12 | R20 | G | D04 | d768 | ctx65k | F203 | K99/15025 | succeeded |
| cg169-agdev-d768-65x16gr-u512-a | eval12 | R20 | G | D04 | d768 | ctx65k | F203 | K102/15281 | succeeded |
| cg169-agdev-d768-65x4-u128-a | eval12 | R20 | G | D04 | d768 | ctx65k | F16 | K105/14897 | succeeded |
| cg169-agdev-d768-65x4-u256-a | eval12 | R20 | G | D04 | d768 | ctx65k | F16 | K113/15025 | succeeded |
| cg169-agdev-d768-65x4-u512-a | eval12 | R20 | G | D04 | d768 | ctx65k | F16 | K117/15281 | succeeded |
| cg169-agdev-q2b-a | eval12 | R21 | G | D04 | 2B | qwen | F16 | – | succeeded |
| cg169-agdev-q35-a | eval12 | R11 | G | D04 | 35B-A3B | qwen | F16 | – | succeeded |
| cg169-b262-d1024-262-a | eval11 | R22 | M | D11 | d1024 | ctx262k | – | – | succeeded |
| cg169-b262-d1024-262x16g-u128-a | eval11 | R22 | M | D11 | d1024 | ctx262k | F252 | K05/41069 | succeeded |
| cg169-b262-d1024-262x16g-u16-a | eval11 | R22 | M | D11 | d1024 | ctx262k | F252 | K05/40957 | succeeded |
| cg169-b262-d1024-262x16g-u254-a | eval11 | R22 | M | D11 | d1024 | ctx262k | F252 | K05/41195 | succeeded |
| cg169-b262-d1024-262x16g-u32-a | eval11 | R22 | M | D11 | d1024 | ctx262k | F252 | K05/40973 | succeeded |
| cg169-b262-d1024-262x16g-u4-a | eval11 | R22 | M | D11 | d1024 | ctx262k | F252 | K05/40945 | succeeded |
| cg169-b262-d1024-262x16g-u64-a | eval11 | R22 | M | D11 | d1024 | ctx262k | F252 | K05/41005 | succeeded |
| cg169-b262-d1024-262x16g-u8-a | eval11 | R22 | M | D11 | d1024 | ctx262k | F252 | K05/40949 | succeeded |
| cg169-b262-d1024-262x4-u128-a | eval11 | R22 | M | D11 | d1024 | ctx262k | – | K06/41069 | succeeded |
| cg169-b262-d1024-262x4-u16-a | eval11 | R22 | M | D11 | d1024 | ctx262k | – | K06/40957 | succeeded |
| cg169-b262-d1024-262x4-u254-a | eval11 | R22 | M | D11 | d1024 | ctx262k | – | K06/41195 | succeeded |
| cg169-b262-d1024-262x4-u32-a | eval11 | R22 | M | D11 | d1024 | ctx262k | – | K06/40973 | succeeded |
| cg169-b262-d1024-262x4-u4-a | eval11 | R22 | M | D11 | d1024 | ctx262k | – | K06/40945 | succeeded |
| cg169-b262-d1024-262x4-u64-a | eval11 | R22 | M | D11 | d1024 | ctx262k | – | K06/41005 | succeeded |
| cg169-b262-d1024-262x4-u8-a | eval11 | R22 | M | D11 | d1024 | ctx262k | – | K06/40949 | succeeded |
| cg169-b262-d1024-65-a | eval11 | R22 | M | D11 | d1024 | ctx65k | – | – | succeeded |
| cg169-b262-d1024-65l200-a | eval11 | R22 | M | D11 | d1024 | ctx65k | F252 | – | succeeded |
| cg169-b262-d1024-65pub-a | eval11 | R22 | M | D11 | d1024 | ctx65k | F251 | – | succeeded |
| cg169-b262-d1024-65x16g-u1429-a | eval11 | R18 | M | D11 | d1024 | ctx65k | F189 | K17/40941 | succeeded |
| cg169-b262-d1024-65x4-u1429-a | eval11 | R18 | M | D11 | d1024 | ctx65k | – | K28/40941 | succeeded |
| cg169-b262-d1024-65x4l-u1429-a | eval11 | R18 | M | D11 | d1024 | ctx65k | F57 | K28/40941 | succeeded |
| cg169-b262-d1536-262-a | eval8 | R18 | M | D11 | d1536 | ctx262k | – | – | succeeded |
| cg169-b262-d1536-262x16g-u128-a | eval11 | R18 | M | D11 | d1536 | ctx262k | F252 | K34/121759 | succeeded |
| cg169-b262-d1536-262x16g-u16-a | eval11 | R18 | M | D11 | d1536 | ctx262k | F252 | K34/121647 | succeeded |
| cg169-b262-d1536-262x16g-u32-a | eval11 | R18 | M | D11 | d1536 | ctx262k | F252 | K34/121663 | succeeded |
| cg169-b262-d1536-262x16g-u4-a | eval11 | R18 | M | D11 | d1536 | ctx262k | F252 | K34/121635 | succeeded |
| cg169-b262-d1536-262x16g-u64-a | eval11 | R18 | M | D11 | d1536 | ctx262k | F252 | K34/121695 | succeeded |
| cg169-b262-d1536-262x16g-u8-a | eval11 | R18 | M | D11 | d1536 | ctx262k | F252 | K34/121639 | succeeded |
| cg169-b262-d1536-262x4-u128-a | eval11 | R18 | M | D11 | d1536 | ctx262k | – | K35/121759 | succeeded |
| cg169-b262-d1536-262x4-u16-a | eval11 | R18 | M | D11 | d1536 | ctx262k | – | K35/121647 | succeeded |
| cg169-b262-d1536-262x4-u256-a | eval11 | R18 | M | D11 | d1536 | ctx262k | – | K35/121887 | succeeded |
| cg169-b262-d1536-262x4-u32-a | eval11 | R18 | M | D11 | d1536 | ctx262k | – | K35/121663 | succeeded |
| cg169-b262-d1536-262x4-u4-a | eval11 | R18 | M | D11 | d1536 | ctx262k | – | K35/121635 | succeeded |
| cg169-b262-d1536-262x4-u512-a | eval11 | R18 | M | D11 | d1536 | ctx262k | – | K35/122143 | succeeded |
| cg169-b262-d1536-262x4-u64-a | eval11 | R18 | M | D11 | d1536 | ctx262k | – | K35/121695 | succeeded |
| cg169-b262-d1536-262x4-u754-a | eval11 | R18 | M | D11 | d1536 | ctx262k | – | K35/122385 | succeeded |
| cg169-b262-d1536-262x4-u8-a | eval11 | R18 | M | D11 | d1536 | ctx262k | – | K35/121639 | succeeded |
| cg169-b262-d1536-65-a | eval8 | R18 | M | D11 | d1536 | ctx65k | – | – | succeeded |
| cg169-b262-d1536-65l200-a | eval8 | R18 | M | D11 | d1536 | ctx65k | F57 | – | succeeded |
| cg169-b262-d1536-65pub-a | eval11 | R18 | M | D11 | d1536 | ctx65k | F251 | – | succeeded |
| cg169-b262-d2048-65er-a | eval11 | R14 | M | D11 | d2048 | ctx262k | F202 | K45/224884 | succeeded |
| cg169-b262-d2048-65ih-a | eval11 | R14 | M | D11 | d2048 | ctx262k | F189 | K45/224884 | succeeded |
| cg169-b262-d2048-65ih-recentn125-a | train34 | R14 | M | D11 | d2048 | ctx262k | F192 | K45/224884 | running |
| cg169-b262-d2048-65ih-recentp125-a | train34 | R14 | M | D11 | d2048 | ctx262k | F193 | K45/224884 | running |
| cg169-b262-d2048-65ih-slope0-a | eval20 | R14 | M | D11 | d2048 | ctx262k | F199 | K45/224884 | succeeded |
| cg169-b262-d2048-65ih-slope100-a | eval20 | R14 | M | D11 | d2048 | ctx262k | F200 | K45/224884 | succeeded |
| cg169-b262-d2048-65ih-slope300-a | eval20 | R14 | M | D11 | d2048 | ctx262k | F201 | K45/224884 | succeeded |
| cg169-b262-d2048-65l200-a | eval11 | R14 | M | D11 | d2048 | ctx262k | F252 | K45/224884 | succeeded |
| cg169-b262-d2048-65pub-a | eval11 | R14 | M | D11 | d2048 | ctx262k | F251 | K45/224884 | succeeded |
| cg169-b262-d2048-65x16g-u512-a | eval11 | R14 | M | D11 | d2048 | ctx65k | F189 | K47/223348 | succeeded |
| cg169-b262-d2048-65x4-u512-a | eval11 | R14 | M | D11 | d2048 | ctx65k | – | K49/223348 | succeeded |
| cg169-b262-d2048-65x4l-u512-a | eval11 | R14 | M | D11 | d2048 | ctx65k | F57 | K49/223348 | succeeded |
| cg169-b262-d512-262-a | eval11 | R22 | M | D11 | d512 | ctx262k | – | – | succeeded |
| cg169-b262-d512-262x16g-u16-a | eval11 | R22 | M | D11 | d512 | ctx262k | F252 | K66/5283 | succeeded |
| cg169-b262-d512-262x16g-u32-a | eval11 | R22 | M | D11 | d512 | ctx262k | F252 | K66/5299 | succeeded |
| cg169-b262-d512-262x16g-u33-a | eval11 | R22 | M | D11 | d512 | ctx262k | F252 | K66/5300 | succeeded |
| cg169-b262-d512-262x16g-u4-a | eval11 | R22 | M | D11 | d512 | ctx262k | F252 | K66/5271 | succeeded |
| cg169-b262-d512-262x16g-u8-a | eval11 | R22 | M | D11 | d512 | ctx262k | F252 | K66/5275 | succeeded |
| cg169-b262-d512-262x4-u16-a | eval11 | R22 | M | D11 | d512 | ctx262k | – | K67/5283 | succeeded |
| cg169-b262-d512-262x4-u32-a | eval11 | R22 | M | D11 | d512 | ctx262k | – | K67/5299 | succeeded |
| cg169-b262-d512-262x4-u33-a | eval11 | R22 | M | D11 | d512 | ctx262k | – | K67/5300 | succeeded |
| cg169-b262-d512-262x4-u4-a | eval11 | R22 | M | D11 | d512 | ctx262k | – | K67/5271 | succeeded |
| cg169-b262-d512-262x4-u8-a | eval11 | R22 | M | D11 | d512 | ctx262k | – | K67/5275 | succeeded |
| cg169-b262-d512-65-a | eval11 | R22 | M | D11 | d512 | ctx65k | – | – | succeeded |
| cg169-b262-d512-65l200-a | eval11 | R22 | M | D11 | d512 | ctx65k | F252 | – | succeeded |
| cg169-b262-d512-65pub-a | eval11 | R22 | M | D11 | d512 | ctx65k | F251 | – | succeeded |
| cg169-b262-d768-262-a | eval11 | R22 | M | D11 | d768 | ctx262k | – | – | succeeded |
| cg169-b262-d768-262x16g-u16-a | eval11 | R22 | M | D11 | d768 | ctx262k | F252 | K80/15319 | succeeded |
| cg169-b262-d768-262x16g-u32-a | eval11 | R22 | M | D11 | d768 | ctx262k | F252 | K80/15335 | succeeded |
| cg169-b262-d768-262x16g-u4-a | eval11 | R22 | M | D11 | d768 | ctx262k | F252 | K80/15307 | succeeded |
| cg169-b262-d768-262x16g-u64-a | eval11 | R22 | M | D11 | d768 | ctx262k | F252 | K80/15367 | succeeded |
| cg169-b262-d768-262x16g-u8-a | eval11 | R22 | M | D11 | d768 | ctx262k | F252 | K80/15311 | succeeded |
| cg169-b262-d768-262x16g-u95-a | eval11 | R22 | M | D11 | d768 | ctx262k | F252 | K80/15398 | succeeded |
| cg169-b262-d768-262x4-u16-a | eval11 | R22 | M | D11 | d768 | ctx262k | – | K81/15319 | succeeded |
| cg169-b262-d768-262x4-u32-a | eval11 | R22 | M | D11 | d768 | ctx262k | – | K81/15335 | succeeded |
| cg169-b262-d768-262x4-u4-a | eval11 | R22 | M | D11 | d768 | ctx262k | – | K81/15307 | succeeded |
| cg169-b262-d768-262x4-u64-a | eval11 | R22 | M | D11 | d768 | ctx262k | – | K81/15367 | succeeded |
| cg169-b262-d768-262x4-u8-a | eval11 | R22 | M | D11 | d768 | ctx262k | – | K81/15311 | succeeded |
| cg169-b262-d768-262x4-u95-a | eval11 | R22 | M | D11 | d768 | ctx262k | – | K81/15398 | succeeded |
| cg169-b262-d768-65-a | eval11 | R22 | M | D11 | d768 | ctx65k | – | – | succeeded |
| cg169-b262-d768-65l200-a | eval11 | R22 | M | D11 | d768 | ctx65k | F252 | – | succeeded |
| cg169-b262-d768-65pub-a | eval11 | R22 | M | D11 | d768 | ctx65k | F251 | – | succeeded |
| cg169-b262-q2b-tok | eval19 | R23 | M | D11 | 2B | qwen | F264 | – | succeeded |
| cg169-b262-q35-a | eval11 | R12 | M | D11 | 35B-A3B | qwen | F09 | – | failed |
| cg169-b262-q35-b | eval19 | R12 | M | D11 | 35B-A3B | qwen | F09 | – | succeeded |
| cg169-bias65-d1024-65x16gr-u1024-a | bias1 | R22 | B | D02 | d1024 | ctx65k | F216 | K11/40536 | succeeded |
| cg169-bias65-d2048-65x16gr-u512-a | bias1 | R14 | B | D02 | d2048 | ctx65k | F216 | K47/223348 | succeeded |
| cg169-bias65-d2048-65x4-u512-a | bias1 | R14 | B | D02 | d2048 | ctx65k | F268 | K49/223348 | succeeded |
| cg169-bias65-d768-65x4gr-u128-a | bias1 | R22 | B | D02 | d768 | ctx65k | F216 | K107/14897 | succeeded |
| cg169-biasa65-d2048-65x16gr-u512-a | bias1 | R14 | B | D03 | d2048 | ctx65k | F208 | K47/223348 | succeeded |
| cg169-biasa65-d2048-65x4-u512-a | bias1 | R14 | B | D03 | d2048 | ctx65k | F259 | K49/223348 | succeeded |
| cg169-c16-d1536-16-a | eval8 | R18 | C | D05 | d1536 | ctx16k | – | – | succeeded |
| cg169-c16-d1536-262-a | eval8 | R18 | C | D05 | d1536 | ctx262k | – | – | succeeded |
| cg169-c16-d1536-4-a | eval8 | R18 | C | D05 | d1536 | ctx4k | – | – | succeeded |
| cg169-c16-d1536-65-a | eval8 | R18 | C | D05 | d1536 | ctx65k | – | – | succeeded |
| cg169-c16-q08-a | eval8 | R23 | C | D05 | 0.8B | qwen | – | – | succeeded |
| cg169-c16-q2b-a | eval8 | R23 | C | D05 | 2B | qwen | – | – | succeeded |
| cg169-c65-d1536-16-a | eval8 | R18 | C | D06 | d1536 | ctx16k | – | – | succeeded |
| cg169-c65-d1536-16l200-a | eval8 | R18 | C | D06 | d1536 | ctx16k | F48 | – | succeeded |
| cg169-c65-d1536-262-a | eval8 | R18 | C | D06 | d1536 | ctx262k | – | – | succeeded |
| cg169-c65-d1536-65-a | eval8 | R18 | C | D06 | d1536 | ctx65k | – | – | succeeded |
| cg169-c65-q08-a | eval8 | R23 | C | D06 | 0.8B | qwen | – | – | succeeded |
| cg169-c65-q2b-a | eval8 | R23 | C | D06 | 2B | qwen | – | – | succeeded |
| cg169-cache65-d1024-65x16gr-u1024-a | cache3 | R22 | M | D02 | d1024 | ctx65k | F206 | K11/40536 | succeeded |
| cg169-cache65-d1024-65x4-u1024-a | cache3 | R22 | M | D02 | d1024 | ctx65k | F24 | K23/40536 | succeeded |
| cg169-cache65-d2048-65x16gr-u512-a | cache3 | R14 | M | D02 | d2048 | ctx65k | F206 | K47/223348 | succeeded |
| cg169-cache65-d2048-65x4-u512-a | cache3 | R14 | M | D02 | d2048 | ctx65k | F24 | K49/223348 | succeeded |
| cg169-cache65-d768-65x4gr-u128-a | cache1 | R22 | M | D02 | d768 | ctx65k | F206 | K107/14897 | failed |
| cg169-cache65-d768-65x4gr-u128-b | cache2 | R22 | M | D02 | d768 | ctx65k | F206 | K107/14897 | failed |
| cg169-cache65-d768-65x4gr-u128-c | cache3 | R22 | M | D02 | d768 | ctx65k | F206 | K107/14897 | succeeded |
| cg169-checkbias65-d1024-65x16gr-u1024-a | bias2 | R22 | V | D02 | d1024 | ctx65k | F215 | K11/40536 | succeeded |
| cg169-checkbias65-d2048-65x16gr-u512-a | bias2 | R14 | V | D02 | d2048 | ctx65k | F215 | K47/223348 | succeeded |
| cg169-checkbias65-d768-65x4gr-u128-a | bias2 | R22 | V | D02 | d768 | ctx65k | F215 | K107/14897 | succeeded |
| cg169-checkbiasc65-d1024-65x16gr-u1024-fg0 | bias6 | R22 | Y | D02 | d1024 | ctx65k | F226 | K11/40536 | succeeded |
| cg169-checkbiasc65-d2048-65x16gr-u512-fg0 | bias6 | R14 | Y | D02 | d2048 | ctx65k | F226 | K47/223348 | succeeded |
| cg169-checkbiasc65-d2048-65x16gr-u512-g0 | bias5 | R14 | Y | D02 | d2048 | ctx65k | F226 | K47/223348 | succeeded |
| cg169-checkbiasc65-d768-65x4gr-u128-fg0 | bias6 | R22 | Y | D02 | d768 | ctx65k | F226 | K107/14897 | succeeded |
| cg169-checkbiasc65-d768-65x4gr-u128-g0 | bias5 | R22 | Y | D02 | d768 | ctx65k | F226 | K107/14897 | failed |
| cg169-checkcache-d2048-16gr-u512-a | cache4 | R14 | K | D02 | d2048 | ctx65k | F215 | K47/223348 | succeeded |
| cg169-checkcache-d768-4gr-u128-a | cache4 | R22 | K | D02 | d768 | ctx65k | F215 | K107/14897 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-a | bias3 | R22 | D | D02 | d1024 | ctx65k | F216 | K11/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-fg0 | bias6 | R22 | D | D02 | d1024 | ctx65k | F217 | K11/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-g0 | bias4 | R22 | D | D02 | d1024 | ctx65k | F217 | K11/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-g4 | bias4 | R22 | D | D02 | d1024 | ctx65k | F223 | K11/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-t32 | bias4 | R22 | D | D02 | d1024 | ctx65k | F224 | K11/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-t8 | bias4 | R22 | D | D02 | d1024 | ctx65k | F225 | K11/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-tok | bias7 | R22 | D | D02 | d1024 | ctx65k | F219 | K11/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u128-tok | bias7 | R22 | D | D02 | d1024 | ctx65k | F219 | K14/39640 | succeeded |
| cg169-cond65-d1024-65x16gr-u256-tok | bias7 | R22 | D | D02 | d1024 | ctx65k | F219 | K11/39768 | succeeded |
| cg169-cond65-d1024-65x16gr-u512-tok | bias7 | R22 | D | D02 | d1024 | ctx65k | F219 | K11/40024 | succeeded |
| cg169-cond65-d1024-65x16gsr-u1429-tok | bias6 | R22 | D | D02 | d1024 | ctx65k | F219 | K17/40941 | succeeded |
| cg169-cond65-d1024-65x4s-u1429-tok | bias7 | R22 | D | D02 | d1024 | ctx65k | F270 | K28/40941 | succeeded |
| cg169-cond65-d2048-65x16gr-u1024-tok | bias7 | R14 | D | D02 | d2048 | ctx65k | F219 | K45/223860 | succeeded |
| cg169-cond65-d2048-65x16gr-u128-tok | bias7 | R14 | D | D02 | d2048 | ctx65k | F219 | K47/222964 | succeeded |
| cg169-cond65-d2048-65x16gr-u2048-tok | bias7 | R14 | D | D02 | d2048 | ctx65k | F219 | K45/224884 | succeeded |
| cg169-cond65-d2048-65x16gr-u256-tok | bias7 | R14 | D | D02 | d2048 | ctx65k | F219 | K47/223092 | succeeded |
| cg169-cond65-d2048-65x16gr-u512-a | bias4 | R14 | D | D02 | d2048 | ctx65k | F216 | K47/223348 | succeeded |
| cg169-cond65-d2048-65x16gr-u512-fg0 | bias6 | R14 | D | D02 | d2048 | ctx65k | F217 | K47/223348 | succeeded |
| cg169-cond65-d2048-65x16gr-u512-g0 | bias4 | R14 | D | D02 | d2048 | ctx65k | F217 | K47/223348 | succeeded |
| cg169-cond65-d2048-65x16gr-u512-tok | bias6 | R14 | D | D02 | d2048 | ctx65k | F219 | K47/223348 | succeeded |
| cg169-cond65-d2048-65x4-u512-a | bias4 | R14 | D | D02 | d2048 | ctx65k | F268 | K49/223348 | succeeded |
| cg169-cond65-d2048-65x4-u512-fg0 | bias6 | R14 | D | D02 | d2048 | ctx65k | F269 | K49/223348 | succeeded |
| cg169-cond65-d2048-65x4-u512-g0 | bias4 | R14 | D | D02 | d2048 | ctx65k | F269 | K49/223348 | succeeded |
| cg169-cond65-d2048-65x4-u512-tok | bias6 | R14 | D | D02 | d2048 | ctx65k | F270 | K49/223348 | succeeded |
| cg169-cond65-d768-65x16gr-u128-tok | bias7 | R22 | D | D02 | d768 | ctx65k | F219 | K90/14897 | succeeded |
| cg169-cond65-d768-65x16gr-u256-tok | bias7 | R22 | D | D02 | d768 | ctx65k | F219 | K99/15025 | succeeded |
| cg169-cond65-d768-65x16gr-u512-ent25 | bias9 | R22 | D | D02 | d768 | ctx65k | F218 | K102/15281 | succeeded |
| cg169-cond65-d768-65x16gr-u512-tok | bias7 | R22 | D | D02 | d768 | ctx65k | F219 | K102/15281 | succeeded |
| cg169-cond65-d768-65x16gr-u534-tok | bias6 | R22 | D | D02 | d768 | ctx65k | F219 | K102/15303 | succeeded |
| cg169-cond65-d768-65x4-u534-tok | bias7 | R22 | D | D02 | d768 | ctx65k | F270 | K117/15303 | succeeded |
| cg169-cond65-d768-65x4gr-u128-a | bias3 | R22 | D | D02 | d768 | ctx65k | F216 | K107/14897 | succeeded |
| cg169-cond65-d768-65x4gr-u128-fg0 | bias6 | R22 | D | D02 | d768 | ctx65k | F217 | K107/14897 | succeeded |
| cg169-cond65-d768-65x4gr-u128-g0 | bias4 | R22 | D | D02 | d768 | ctx65k | F217 | K107/14897 | succeeded |
| cg169-cond65-d768-65x4gr-u128-g4 | bias4 | R22 | D | D02 | d768 | ctx65k | F223 | K107/14897 | succeeded |
| cg169-cond65-d768-65x4gr-u128-t32 | bias4 | R22 | D | D02 | d768 | ctx65k | F224 | K107/14897 | succeeded |
| cg169-cond65-d768-65x4gr-u128-t8 | bias4 | R22 | D | D02 | d768 | ctx65k | F225 | K107/14897 | succeeded |
| cg169-condb262-d1536-262x4-u256-a | eval19 | R19 | D | D11 | d1536 | ctx262k | F263 | K35/121887 | succeeded |
| cg169-condb262-d2048-65ih-a | eval19 | R15 | D | D11 | d2048 | ctx262k | F195 | K45/224884 | succeeded |
| cg169-condcrossbooks262-d2048-65ih-tok | train34 | R14 | D | D07 | d2048 | ctx262k | F194 | K45/224884 | running |
| cg169-condcrossbooks65-d2048-65x16gr-u512-tok | train34 | R14 | D | D08 | d2048 | ctx65k | F210 | K47/223348 | succeeded |
| cg169-condcrossbooks65-d2048-65x4-u512-tok | train34 | R14 | D | D08 | d2048 | ctx65k | F262 | K49/223348 | succeeded |
| cg169-condh65-d1024-65x16gsr-u1429-tok | bias7 | R22 | D | D10 | d1024 | ctx65k | F212 | K17/40941 | succeeded |
| cg169-condh65-d1024-65x4s-u1429-tok | bias7 | R22 | D | D10 | d1024 | ctx65k | F266 | K28/40941 | succeeded |
| cg169-condh65-d2048-65x16gr-u1024-tok | bias7 | R14 | D | D10 | d2048 | ctx65k | F212 | K45/223860 | succeeded |
| cg169-condh65-d2048-65x16gr-u128-tok | bias7 | R14 | D | D10 | d2048 | ctx65k | F212 | K47/222964 | succeeded |
| cg169-condh65-d2048-65x16gr-u2048-tok | bias7 | R14 | D | D10 | d2048 | ctx65k | F212 | K45/224884 | succeeded |
| cg169-condh65-d2048-65x16gr-u512-tok | bias7 | R14 | D | D10 | d2048 | ctx65k | F212 | K47/223348 | succeeded |
| cg169-condh65-d2048-65x4-u512-tok | bias7 | R14 | D | D10 | d2048 | ctx65k | F266 | K49/223348 | succeeded |
| cg169-condh65-d768-65x16gr-u534-tok | bias7 | R22 | D | D10 | d768 | ctx65k | F212 | K102/15303 | succeeded |
| cg169-condh65-d768-65x4-u534-tok | bias7 | R22 | D | D10 | d768 | ctx65k | F266 | K117/15303 | succeeded |
| cg169-condp65-d1024-65x16gsr-u1429-tok | bias7 | R22 | D | D15 | d1024 | ctx65k | F244 | K17/40941 | succeeded |
| cg169-condp65-d1024-65x4s-u1429-tok | bias7 | R22 | D | D15 | d1024 | ctx65k | F287 | K28/40941 | succeeded |
| cg169-condp65-d2048-65x16gr-u1024-tok | bias7 | R14 | D | D15 | d2048 | ctx65k | F244 | K45/223860 | succeeded |
| cg169-condp65-d2048-65x16gr-u128-tok | bias7 | R14 | D | D15 | d2048 | ctx65k | F244 | K47/222964 | succeeded |
| cg169-condp65-d2048-65x16gr-u2048-tok | bias7 | R14 | D | D15 | d2048 | ctx65k | F244 | K45/224884 | succeeded |
| cg169-condp65-d2048-65x16gr-u512-tok | bias7 | R14 | D | D15 | d2048 | ctx65k | F244 | K47/223348 | succeeded |
| cg169-condp65-d2048-65x4-u512-tok | bias7 | R14 | D | D15 | d2048 | ctx65k | F287 | K49/223348 | succeeded |
| cg169-condp65-d768-65x16gr-u534-tok | bias7 | R22 | D | D15 | d768 | ctx65k | F244 | K102/15303 | succeeded |
| cg169-condp65-d768-65x4-u534-tok | bias7 | R22 | D | D15 | d768 | ctx65k | F287 | K117/15303 | succeeded |
| cg169-condproject262-d2048-65ih-tok | train34 | R14 | D | D16 | d2048 | ctx262k | F198 | K45/224884 | running |
| cg169-condproject65-d2048-65x16gr-u512-tok | train34 | R14 | D | D17 | d2048 | ctx65k | F247 | K47/223348 | succeeded |
| cg169-condproject65-d2048-65x4-u512-tok | train34 | R14 | D | D17 | d2048 | ctx65k | F289 | K49/223348 | succeeded |
| cg169-condrb262-d2048-65ih-a | eval19 | R15 | D | D18 | d2048 | ctx262k | F194 | K45/224884 | succeeded |
| cg169-cost-d2048-65x16gr-u512-a | train25 | R14 | W | D02 | d2048 | ctx65k | F204 | K47/223348 | succeeded |
| cg169-crossbooks262-q2b-tok | eval19 | R23 | M | D07 | 2B | qwen | F260 | – | running |
| cg169-crossbooks65-q2b-tok | eval19 | R23 | M | D08 | 2B | qwen | F261 | – | succeeded |
| cg169-e16-d1024-16-a | eval1 | R22 | M | D01 | d1024 | ctx16k | – | – | failed |
| cg169-e16-d1024-16-b | eval2 | R22 | M | D01 | d1024 | ctx16k | F12 | – | succeeded |
| cg169-e16-d1024-262-a | eval1 | R22 | M | D01 | d1024 | ctx262k | – | – | failed |
| cg169-e16-d1024-262-b | eval2 | R22 | M | D01 | d1024 | ctx262k | F12 | – | succeeded |
| cg169-e16-d1024-4-a | eval1 | R22 | M | D01 | d1024 | ctx4k | – | – | failed |
| cg169-e16-d1024-4-b | eval2 | R22 | M | D01 | d1024 | ctx4k | F12 | – | succeeded |
| cg169-e16-d1024-4q148-a | eval1 | R22 | M | D01 | d1024 | ctx4k | F186 | – | failed |
| cg169-e16-d1024-4q148-b | eval2 | R22 | M | D01 | d1024 | ctx4k | F187 | – | succeeded |
| cg169-e16-d1024-65-a | eval1 | R22 | M | D01 | d1024 | ctx65k | – | – | failed |
| cg169-e16-d1024-65-b | eval2 | R22 | M | D01 | d1024 | ctx65k | F12 | – | succeeded |
| cg169-e16-d1536-16-a | eval5 | R18 | M | D01 | d1536 | ctx16k | F12 | – | succeeded |
| cg169-e16-d1536-262-a | eval5 | R18 | M | D01 | d1536 | ctx262k | F12 | – | succeeded |
| cg169-e16-d1536-4-a | eval3 | R18 | M | D01 | d1536 | ctx4k | F12 | – | succeeded |
| cg169-e16-d1536-4q148-a | eval3 | R18 | M | D01 | d1536 | ctx4k | F187 | – | succeeded |
| cg169-e16-d1536-65-a | eval5 | R18 | M | D01 | d1536 | ctx65k | F12 | – | succeeded |
| cg169-e16-d2048-4-a | eval3 | R14 | M | D01 | d2048 | ctx4k | – | – | succeeded |
| cg169-e16-d2048-4q148-a | eval6 | R14 | M | D01 | d2048 | ctx4k | F186 | – | succeeded |
| cg169-e16-d512-16-a | eval1 | R22 | M | D01 | d512 | ctx16k | – | – | succeeded |
| cg169-e16-d512-262-a | eval1 | R22 | M | D01 | d512 | ctx262k | – | – | succeeded |
| cg169-e16-d512-4-a | eval1 | R22 | M | D01 | d512 | ctx4k | – | – | succeeded |
| cg169-e16-d512-4q148-a | eval1 | R22 | M | D01 | d512 | ctx4k | F186 | – | succeeded |
| cg169-e16-d512-65-a | eval1 | R22 | M | D01 | d512 | ctx65k | – | – | succeeded |
| cg169-e16-d768-16-a | eval1 | R22 | M | D01 | d768 | ctx16k | – | – | succeeded |
| cg169-e16-d768-262-a | eval1 | R22 | M | D01 | d768 | ctx262k | – | – | succeeded |
| cg169-e16-d768-4-a | eval1 | R22 | M | D01 | d768 | ctx4k | – | – | succeeded |
| cg169-e16-d768-4q148-a | eval1 | R22 | M | D01 | d768 | ctx4k | F186 | – | succeeded |
| cg169-e16-d768-65-a | eval1 | R22 | M | D01 | d768 | ctx65k | – | – | succeeded |
| cg169-e16-q08-a | eval1 | R24 | M | D01 | 0.8B | qwen | – | – | failed |
| cg169-e16-q08-b | eval1 | R23 | M | D01 | 0.8B | qwen | – | – | failed |
| cg169-e16-q08-c | eval2 | R23 | M | D01 | 0.8B | qwen | – | – | succeeded |
| cg169-e16-q2b-a | eval2 | R16 | M | D01 | 2B | qwen | – | – | succeeded |
| cg169-e16-q35-a | eval7 | R11 | M | D01 | 35B-A3B | qwen | F08 | – | succeeded |
| cg169-e16-q9b-a | eval2 | R16 | M | D01 | 9B | qwen | – | – | succeeded |
| cg169-e65-d1024-16-a | eval4 | R22 | M | D02 | d1024 | ctx16k | F275 | – | succeeded |
| cg169-e65-d1024-262-a | eval4 | R22 | M | D02 | d1024 | ctx262k | F275 | – | succeeded |
| cg169-e65-d1024-4-a | eval4 | R22 | M | D02 | d1024 | ctx4k | F275 | – | succeeded |
| cg169-e65-d1024-65-a | eval4 | R22 | M | D02 | d1024 | ctx65k | F275 | – | succeeded |
| cg169-e65-d1536-16-a | eval5 | R18 | M | D02 | d1536 | ctx16k | F275 | – | succeeded |
| cg169-e65-d1536-262-a | eval5 | R18 | M | D02 | d1536 | ctx262k | F275 | – | succeeded |
| cg169-e65-d1536-4-a | eval4 | R18 | M | D02 | d1536 | ctx4k | F275 | – | succeeded |
| cg169-e65-d1536-65-a | eval5 | R18 | M | D02 | d1536 | ctx65k | F275 | – | succeeded |
| cg169-e65-d2048-4-a | eval4 | R14 | M | D02 | d2048 | ctx4k | F275 | – | succeeded |
| cg169-e65-d512-16-a | eval2 | R22 | M | D02 | d512 | ctx16k | F275 | – | succeeded |
| cg169-e65-d512-262-a | eval2 | R22 | M | D02 | d512 | ctx262k | F275 | – | succeeded |
| cg169-e65-d512-4-a | eval2 | R22 | M | D02 | d512 | ctx4k | F275 | – | succeeded |
| cg169-e65-d512-65-a | eval2 | R22 | M | D02 | d512 | ctx65k | F275 | – | succeeded |
| cg169-e65-d768-16-a | eval2 | R22 | M | D02 | d768 | ctx16k | F275 | – | succeeded |
| cg169-e65-d768-262-a | eval2 | R22 | M | D02 | d768 | ctx262k | F275 | – | succeeded |
| cg169-e65-d768-4-a | eval2 | R22 | M | D02 | d768 | ctx4k | F275 | – | succeeded |
| cg169-e65-d768-65-a | eval2 | R22 | M | D02 | d768 | ctx65k | F275 | – | succeeded |
| cg169-e65-q08-a | eval2 | R23 | M | D02 | 0.8B | qwen | F275 | – | failed |
| cg169-e65-q08-b | eval5 | R23 | M | D02 | 0.8B | qwen | F275 | – | succeeded |
| cg169-e65-q2b-a | eval2 | R23 | M | D02 | 2B | qwen | F275 | – | failed |
| cg169-e65-q2b-b | eval5 | R23 | M | D02 | 2B | qwen | F275 | – | succeeded |
| cg169-e65-q2b-tok | eval11 | R23 | M | D02 | 2B | qwen | F273 | – | succeeded |
| cg169-e65-q35-a | eval11 | R11 | M | D02 | 35B-A3B | qwen | F10 | – | succeeded |
| cg169-e65-q35-tok | eval11 | R11 | M | D02 | 35B-A3B | qwen | F273 | – | succeeded |
| cg169-eB262-q2b-a | eval8 | R23 | M | D11 | 2B | qwen | – | – | succeeded |
| cg169-eH16-d2048-16x16g-u2048-a | eval11 | R14 | M | D09 | d2048 | ctx16k | F181 | K41/222836 | succeeded |
| cg169-eH16-d2048-16x16g-u256-a | eval11 | R14 | M | D09 | d2048 | ctx16k | F181 | K41/221044 | succeeded |
| cg169-eH16-d2048-16x4-u2048-a | eval11 | R14 | M | D09 | d2048 | ctx16k | F274 | K43/222836 | succeeded |
| cg169-eH16-d2048-16x4-u256-a | eval11 | R14 | M | D09 | d2048 | ctx16k | F274 | K43/221044 | succeeded |
| cg169-eH16-q2b-a | eval11 | R23 | M | D09 | 2B | qwen | F274 | – | succeeded |
| cg169-eH16-q35-a | eval11 | R11 | M | D09 | 35B-A3B | qwen | F274 | – | succeeded |
| cg169-eH65-q08-a | eval6 | R23 | M | D10 | 0.8B | qwen | – | – | succeeded |
| cg169-eH65-q2b-a | eval6 | R23 | M | D10 | 2B | qwen | – | – | succeeded |
| cg169-ea65-d1024-16-a | eval5 | R22 | M | D03 | d1024 | ctx16k | – | – | succeeded |
| cg169-ea65-d1024-262-a | eval5 | R22 | M | D03 | d1024 | ctx262k | – | – | succeeded |
| cg169-ea65-d1024-4-a | eval5 | R22 | M | D03 | d1024 | ctx4k | – | – | succeeded |
| cg169-ea65-d1024-65-a | eval5 | R22 | M | D03 | d1024 | ctx65k | – | – | succeeded |
| cg169-ea65-d1536-16-a | eval5 | R18 | M | D03 | d1536 | ctx16k | – | – | succeeded |
| cg169-ea65-d1536-262-a | eval5 | R18 | M | D03 | d1536 | ctx262k | – | – | succeeded |
| cg169-ea65-d1536-4-a | eval5 | R18 | M | D03 | d1536 | ctx4k | – | – | succeeded |
| cg169-ea65-d1536-65-a | eval5 | R18 | M | D03 | d1536 | ctx65k | – | – | succeeded |
| cg169-ea65-d512-16-a | eval5 | R22 | M | D03 | d512 | ctx16k | – | – | succeeded |
| cg169-ea65-d512-262-a | eval5 | R22 | M | D03 | d512 | ctx262k | – | – | succeeded |
| cg169-ea65-d512-4-a | eval5 | R22 | M | D03 | d512 | ctx4k | – | – | succeeded |
| cg169-ea65-d512-65-a | eval5 | R22 | M | D03 | d512 | ctx65k | – | – | succeeded |
| cg169-ea65-d768-16-a | eval5 | R22 | M | D03 | d768 | ctx16k | – | – | succeeded |
| cg169-ea65-d768-262-a | eval5 | R22 | M | D03 | d768 | ctx262k | – | – | succeeded |
| cg169-ea65-d768-4-a | eval5 | R22 | M | D03 | d768 | ctx4k | – | – | succeeded |
| cg169-ea65-d768-65-a | eval5 | R22 | M | D03 | d768 | ctx65k | – | – | succeeded |
| cg169-ea65-q08-a | eval5 | R23 | M | D03 | 0.8B | qwen | – | – | succeeded |
| cg169-ea65-q2b-a | eval5 | R23 | M | D03 | 2B | qwen | – | – | succeeded |
| cg169-eh65-d1024-65x16gd4k-u128-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F196 | K20/30680 | succeeded |
| cg169-eh65-d1024-65x16gd4kqb-u128-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F196 | K12/30680 | succeeded |
| cg169-eh65-d768-65x16gd4k-u128-a | eval11 | R22 | M | D10 | d768 | ctx65k | F196 | K104/11548 | succeeded |
| cg169-eh65-d768-65x16gd4kcap1p35-u128-a | eval11 | R22 | M | D10 | d768 | ctx65k | F196 | K84/11548 | succeeded |
| cg169-eh65-d768-65x16gd4kqb-u128-a | eval11 | R22 | M | D10 | d768 | ctx65k | F196 | K89/11548 | succeeded |
| cg169-eh65-q2b-tok | eval11 | R23 | M | D10 | 2B | qwen | F267 | – | succeeded |
| cg169-eh65-q35-tok | eval11 | R11 | M | D10 | 35B-A3B | qwen | F267 | – | succeeded |
| cg169-ep65-d1024-65x16gd4k-u128-a | eval11 | R22 | M | D15 | d1024 | ctx65k | F197 | K20/30680 | succeeded |
| cg169-ep65-d1024-65x16gd4kqb-u128-a | eval11 | R22 | M | D15 | d1024 | ctx65k | F197 | K12/30680 | succeeded |
| cg169-ep65-d768-65x16gd4k-u128-a | eval11 | R22 | M | D15 | d768 | ctx65k | F197 | K104/11548 | succeeded |
| cg169-ep65-d768-65x16gd4kcap1p35-u128-a | eval11 | R22 | M | D15 | d768 | ctx65k | F197 | K84/11548 | succeeded |
| cg169-ep65-d768-65x16gd4kqb-u128-a | eval11 | R22 | M | D15 | d768 | ctx65k | F197 | K89/11548 | succeeded |
| cg169-ep65-q2b-tok | eval11 | R23 | M | D15 | 2B | qwen | F288 | – | succeeded |
| cg169-ep65-q35-tok | eval11 | R11 | M | D15 | 35B-A3B | qwen | F288 | – | succeeded |
| cg169-ga65-d768-high-u128-a | adapter4 | R18 | GS | D02 | d768 | ctx65k | F01 | K104/11548 | succeeded |
| cg169-ga65-d768-high-u32-a | adapter4 | R18 | GS | D02 | d768 | ctx65k | F02 | K104/11548 | succeeded |
| cg169-ga65-d768-high-u512-a | adapter4 | R18 | GS | D02 | d768 | ctx65k | F03 | K104/11548 | succeeded |
| cg169-ga65-d768-low-u0-a | adapter4 | R18 | GS | D02 | d768 | ctx65k | F04 | K104/11548 | succeeded |
| cg169-ga65-d768-low-u128-a | adapter4 | R18 | GS | D02 | d768 | ctx65k | F05 | K104/11548 | succeeded |
| cg169-ga65-d768-low-u32-a | adapter4 | R18 | GS | D02 | d768 | ctx65k | F06 | K104/11548 | succeeded |
| cg169-ga65-d768-low-u512-a | adapter4 | R18 | GS | D02 | d768 | ctx65k | F07 | K104/11548 | succeeded |
| cg169-h65-d1536-16-a | eval6 | R18 | M | D10 | d1536 | ctx16k | – | – | succeeded |
| cg169-h65-d1536-16l200-a | eval6 | R18 | M | D10 | d1536 | ctx16k | F44 | – | succeeded |
| cg169-h65-d1536-65-a | eval6 | R18 | M | D10 | d1536 | ctx65k | – | – | succeeded |
| cg169-head65-d1024-65x16gr-u1024-a | head1 | R22 | J | D02 | d1024 | ctx65k | F222 | K11/40536 | succeeded |
| cg169-head65-d2048-65x16gr-u512-a | head1 | R14 | J | D02 | d2048 | ctx65k | F222 | K47/223348 | succeeded |
| cg169-head65-d768-65x4gr-u128-a | head1 | R22 | J | D02 | d768 | ctx65k | F222 | K107/14897 | succeeded |
| cg169-ib262-d1024-262x4-u254-all25-a | eval16 | R18 | Z | D11 | d1024 | ctx262k | F29 | K06/41195 | succeeded |
| cg169-ib262-d1024-262x4-u254-all50-a | eval16 | R18 | Z | D11 | d1024 | ctx262k | F30 | K06/41195 | succeeded |
| cg169-ib262-d1024-262x4-u254-all75-a | eval16 | R18 | Z | D11 | d1024 | ctx262k | F31 | K06/41195 | succeeded |
| cg169-ib262-d1024-262x4-u254-all75e100-a | eval16 | R18 | Z | D11 | d1024 | ctx262k | F32 | K06/41195 | succeeded |
| cg169-ib262-d1024-262x4-u254-all75l150-a | eval16 | R18 | Z | D11 | d1024 | ctx262k | F34 | K06/41195 | succeeded |
| cg169-ib262-d1536-262x4-u128-all75-a | eval16 | R18 | Z | D11 | d1536 | ctx262k | F31 | K35/121759 | succeeded |
| cg169-ib262-d1536-262x4-u256-all75-a | eval16 | R18 | Z | D11 | d1536 | ctx262k | F31 | K35/121887 | succeeded |
| cg169-ib262-d1536-262x4-u256-all75e100-a | eval16 | R18 | Z | D11 | d1536 | ctx262k | F32 | K35/121887 | succeeded |
| cg169-ib262-d1536-262x4-u256-all75l150-a | eval16 | R18 | Z | D11 | d1536 | ctx262k | F34 | K35/121887 | succeeded |
| cg169-ib262-d1536-262x4-u512-all75-a | eval16 | R18 | Z | D11 | d1536 | ctx262k | F31 | K35/122143 | succeeded |
| cg169-ib262-d1536-262x4-u754-all75-a | eval16 | R18 | Z | D11 | d1536 | ctx262k | F31 | K35/122385 | succeeded |
| cg169-ib262-d1536-262x4-u754-all75e100-a | eval16 | R18 | Z | D11 | d1536 | ctx262k | F32 | K35/122385 | succeeded |
| cg169-ib262-d768-262x4-u95-all50-a | eval16 | R22 | Z | D11 | d768 | ctx262k | F30 | K81/15398 | succeeded |
| cg169-ib262-d768-262x4-u95-all75-a | eval16 | R22 | Z | D11 | d768 | ctx262k | F31 | K81/15398 | succeeded |
| cg169-ib262-d768-262x4-u95-all75e100-a | eval16 | R22 | Z | D11 | d768 | ctx262k | F32 | K81/15398 | succeeded |
| cg169-ib262-d768-262x4-u95-all75l100-a | eval16 | R22 | Z | D11 | d768 | ctx262k | F33 | K81/15398 | succeeded |
| cg169-ib262-d768-262x4-u95-all75l150-a | eval16 | R22 | Z | D11 | d768 | ctx262k | F34 | K81/15398 | succeeded |
| cg169-ib262-d768-262x4-u95-all75l200-a | eval16 | R22 | Z | D11 | d768 | ctx262k | F35 | K81/15398 | succeeded |
| cg169-ib262-d768-262x4-u95-attention100-a | eval16 | R22 | Z | D11 | d768 | ctx262k | F36 | K81/15398 | succeeded |
| cg169-irb262-d1024-262x4-u254-all25-a | eval16 | R18 | Z | D18 | d1024 | ctx262k | F29 | K06/41195 | succeeded |
| cg169-irb262-d1024-262x4-u254-all75-a | eval16 | R18 | Z | D18 | d1024 | ctx262k | F31 | K06/41195 | succeeded |
| cg169-irb262-d1024-262x4-u254-all75e100-a | eval16 | R18 | Z | D18 | d1024 | ctx262k | F32 | K06/41195 | succeeded |
| cg169-irb262-d1024-262x4-u254-all75l150-a | eval16 | R18 | Z | D18 | d1024 | ctx262k | F34 | K06/41195 | succeeded |
| cg169-irb262-d1536-262x4-u128-all75-a | eval16 | R18 | Z | D18 | d1536 | ctx262k | F31 | K35/121759 | succeeded |
| cg169-irb262-d1536-262x4-u256-all75-a | eval16 | R18 | Z | D18 | d1536 | ctx262k | F31 | K35/121887 | succeeded |
| cg169-irb262-d1536-262x4-u256-all75e100-a | eval16 | R18 | Z | D18 | d1536 | ctx262k | F32 | K35/121887 | succeeded |
| cg169-irb262-d1536-262x4-u256-all75l150-a | eval16 | R18 | Z | D18 | d1536 | ctx262k | F34 | K35/121887 | succeeded |
| cg169-irb262-d1536-262x4-u754-all75-a | eval16 | R18 | Z | D18 | d1536 | ctx262k | F31 | K35/122385 | running |
| cg169-irb262-d1536-262x4-u754-all75e100-a | eval16 | R18 | Z | D18 | d1536 | ctx262k | F32 | K35/122385 | running |
| cg169-irb262-d768-262x4-u95-all75-a | eval16 | R22 | Z | D18 | d768 | ctx262k | F31 | K81/15398 | succeeded |
| cg169-irb262-d768-262x4-u95-all75e100-a | eval16 | R22 | Z | D18 | d768 | ctx262k | F32 | K81/15398 | succeeded |
| cg169-irb262-d768-262x4-u95-all75l150-a | eval16 | R22 | Z | D18 | d768 | ctx262k | F34 | K81/15398 | succeeded |
| cg169-kv65-d1024-4k-clone-a | train33 | R22 | M | D02 | d1024 | ctx65k | F272 | K120/30552 | succeeded |
| cg169-kv65-d1024-4k-tied-a | train33 | R22 | M | D02 | d1024 | ctx65k | F271 | K120/30552 | succeeded |
| cg169-l16-d1024-16f4608a100-a | eval6 | R18 | M | D01 | d1024 | ctx16k | F51 | – | succeeded |
| cg169-l16-d1024-16x16-u256-a | eval11 | R22 | M | D01 | d1024 | ctx16k | F17 | K02/30808 | succeeded |
| cg169-l16-d1024-4f4608a200-a | eval6 | R22 | M | D01 | d1024 | ctx4k | F53 | – | succeeded |
| cg169-l16-d1024-4f4608a300-a | eval6 | R22 | M | D01 | d1024 | ctx4k | F55 | – | succeeded |
| cg169-l16-d1536-16f4608a100-a | eval6 | R18 | M | D01 | d1536 | ctx16k | F51 | – | succeeded |
| cg169-l16-d1536-16f8192a140-a | eval8 | R18 | M | D01 | d1536 | ctx16k | F13 | – | succeeded |
| cg169-l16-d1536-4f4608a200-a | eval6 | R18 | M | D01 | d1536 | ctx4k | F53 | – | succeeded |
| cg169-l16-d1536-4f4608a300-a | eval6 | R18 | M | D01 | d1536 | ctx4k | F55 | – | succeeded |
| cg169-l16-d2048-16x16-u256-a | eval11 | R14 | M | D01 | d2048 | ctx16k | F18 | K42/221044 | succeeded |
| cg169-l16-d2048-4f4608a200-a | eval6 | R14 | M | D01 | d2048 | ctx4k | F52 | – | succeeded |
| cg169-l16-d2048-4f4608a300-a | eval6 | R14 | M | D01 | d2048 | ctx4k | F54 | – | succeeded |
| cg169-l16-d2048-4f4608a400-a | eval8 | R14 | M | D01 | d2048 | ctx4k | F56 | – | succeeded |
| cg169-l16-d512-16f4608a100-a | eval6 | R22 | M | D01 | d512 | ctx16k | F50 | – | succeeded |
| cg169-l16-d512-16f4608a200-a | eval6 | R22 | M | D01 | d512 | ctx16k | F52 | – | succeeded |
| cg169-l16-d512-16f4608a50-a | eval6 | R22 | M | D01 | d512 | ctx16k | F49 | – | succeeded |
| cg169-l16-d512-16x16-u256-a | eval11 | R22 | M | D01 | d512 | ctx16k | F17 | K54/4186 | succeeded |
| cg169-l16-d512-4f4608a100-a | eval6 | R22 | M | D01 | d512 | ctx4k | F50 | – | succeeded |
| cg169-l16-d512-4f4608a200-a | eval6 | R22 | M | D01 | d512 | ctx4k | F52 | – | succeeded |
| cg169-l16-d512-4f4608a50-a | eval6 | R22 | M | D01 | d512 | ctx4k | F49 | – | succeeded |
| cg169-l16-d768-16f4608a100-a | eval6 | R22 | M | D01 | d768 | ctx16k | F50 | – | succeeded |
| cg169-l16-d768-16f4608a200-a | eval6 | R22 | M | D01 | d768 | ctx16k | F52 | – | succeeded |
| cg169-l16-d768-4f4608a100-a | eval6 | R22 | M | D01 | d768 | ctx4k | F50 | – | succeeded |
| cg169-l16-d768-4f4608a200-a | eval6 | R22 | M | D01 | d768 | ctx4k | F52 | – | succeeded |
| cg169-l65-d1024-16f16384a200-a | eval6 | R22 | M | D02 | d1024 | ctx16k | F40 | – | succeeded |
| cg169-l65-d1536-16f16384a100-a | eval6 | R18 | M | D02 | d1536 | ctx16k | F42 | – | succeeded |
| cg169-l65-d1536-16f16384a150-a | eval6 | R18 | M | D02 | d1536 | ctx16k | F43 | – | succeeded |
| cg169-l65-d1536-16f16384a200-a | eval6 | R18 | M | D02 | d1536 | ctx16k | F47 | – | succeeded |
| cg169-l65-d1536-16f16384a50-a | eval6 | R18 | M | D02 | d1536 | ctx16k | F41 | – | succeeded |
| cg169-l65-d2048-16x4-u2048-a0-a | eval11 | R14 | M | D02 | d2048 | ctx16k | F275 | K43/222836 | succeeded |
| cg169-l65-d2048-16x4-u2048-a20-a | eval11 | R14 | M | D02 | d2048 | ctx16k | F276 | K43/222836 | succeeded |
| cg169-l65-d2048-16x4-u256-a0-a | eval11 | R14 | M | D02 | d2048 | ctx16k | F275 | K43/221044 | succeeded |
| cg169-l65-d2048-16x4-u256-a20-a | eval11 | R14 | M | D02 | d2048 | ctx16k | F276 | K43/221044 | succeeded |
| cg169-l65-d512-16f16384a200-a | eval6 | R22 | M | D02 | d512 | ctx16k | F40 | – | succeeded |
| cg169-l65-d768-16f16384a200-a | eval6 | R22 | M | D02 | d768 | ctx16k | F40 | – | succeeded |
| cg169-la65-d1536-16f16384a200-a | eval6 | R18 | M | D03 | d1536 | ctx16k | F48 | – | succeeded |
| cg169-newton65-d1024-65x16gr-u512-a | eval18 | R18 | NW | D02 | d1024 | ctx65k | F221 | K11/40024 | succeeded |
| cg169-newton65-d2048-65x16gr-u512-a | eval18 | R14 | NW | D02 | d2048 | ctx65k | F220 | K47/223348 | succeeded |
| cg169-newton65-d768-65x16gr-u512-a | eval17 | R22 | NW | D02 | d768 | ctx65k | F221 | K102/15281 | failed |
| cg169-newton65-d768-65x16gr-u512-b | eval18 | R22 | NW | D02 | d768 | ctx65k | F221 | K102/15281 | succeeded |
| cg169-newtonh65-d1024-65x16gsr-u1429-a | eval18 | R18 | NW | D10 | d1024 | ctx65k | F214 | K17/40941 | succeeded |
| cg169-newtonh65-d2048-65x16gr-u512-a | eval18 | R14 | NW | D10 | d2048 | ctx65k | F213 | K47/223348 | succeeded |
| cg169-newtonh65-d768-65x16gr-u534-a | eval18 | R22 | NW | D10 | d768 | ctx65k | F214 | K102/15303 | succeeded |
| cg169-newtonp65-d1024-65x16gsr-u1429-a | eval18 | R18 | NW | D15 | d1024 | ctx65k | F246 | K17/40941 | succeeded |
| cg169-newtonp65-d2048-65x16gr-u512-a | eval18 | R14 | NW | D15 | d2048 | ctx65k | F245 | K47/223348 | succeeded |
| cg169-newtonp65-d768-65x16gr-u534-a | eval18 | R22 | NW | D15 | d768 | ctx65k | F246 | K102/15303 | succeeded |
| cg169-o16-d1536-16-a | eval6 | R18 | M | D12 | d1536 | ctx16k | F12 | – | succeeded |
| cg169-o16-d1536-4-a | eval6 | R18 | M | D12 | d1536 | ctx4k | F12 | – | succeeded |
| cg169-o16-d2048-16x16g-u2048-a | eval11 | R14 | M | D12 | d2048 | ctx16k | F179 | K41/222836 | succeeded |
| cg169-o16-d2048-16x4-u2048-a | eval11 | R14 | M | D12 | d2048 | ctx16k | – | K43/222836 | succeeded |
| cg169-o16-q08-a | eval6 | R23 | M | D12 | 0.8B | qwen | – | – | succeeded |
| cg169-o16-q2b-a | eval6 | R23 | M | D12 | 2B | qwen | – | – | succeeded |
| cg169-o262-d1024-65x16g-u1429-a | eval11 | R18 | M | D13 | d1024 | ctx65k | F189 | K17/40941 | succeeded |
| cg169-o262-d1024-65x4-u1429-a | eval11 | R18 | M | D13 | d1024 | ctx65k | – | K28/40941 | succeeded |
| cg169-o262-d1024-65x4l-u1429-a | eval11 | R18 | M | D13 | d1024 | ctx65k | F57 | K28/40941 | succeeded |
| cg169-o262-d1536-262-a | eval6 | R18 | M | D13 | d1536 | ctx262k | – | – | succeeded |
| cg169-o262-d1536-65-a | eval6 | R18 | M | D13 | d1536 | ctx65k | – | – | succeeded |
| cg169-o262-d1536-65l200-a | eval6 | R18 | M | D13 | d1536 | ctx65k | F57 | – | succeeded |
| cg169-o262-d2048-65ih-a | eval11 | R14 | M | D13 | d2048 | ctx262k | F189 | K45/224884 | succeeded |
| cg169-o262-d2048-65x16g-u512-a | eval11 | R14 | M | D13 | d2048 | ctx65k | F189 | K47/223348 | succeeded |
| cg169-o262-d2048-65x4-u512-a | eval11 | R14 | M | D13 | d2048 | ctx65k | – | K49/223348 | succeeded |
| cg169-o262-d2048-65x4l-u512-a | eval11 | R14 | M | D13 | d2048 | ctx65k | F57 | K49/223348 | succeeded |
| cg169-o262-q2b-a | eval11 | R23 | M | D13 | 2B | qwen | – | – | succeeded |
| cg169-o65-d1024-65x16gsr-u1024-a | eval11 | R22 | M | D14 | d1024 | ctx65k | F202 | K10/40536 | succeeded |
| cg169-o65-d1024-65x16gsr-u1429-a | eval11 | R22 | M | D14 | d1024 | ctx65k | F202 | K17/40941 | succeeded |
| cg169-o65-d1024-65x4s-u1024-a | eval11 | R22 | M | D14 | d1024 | ctx65k | – | K21/40536 | succeeded |
| cg169-o65-d1024-65x4s-u1429-a | eval11 | R22 | M | D14 | d1024 | ctx65k | – | K28/40941 | succeeded |
| cg169-o65-d1536-16-a | eval6 | R18 | M | D14 | d1536 | ctx16k | – | – | succeeded |
| cg169-o65-d1536-16l200-a | eval6 | R18 | M | D14 | d1536 | ctx16k | F44 | – | succeeded |
| cg169-o65-d1536-262-a | eval6 | R18 | M | D14 | d1536 | ctx262k | – | – | succeeded |
| cg169-o65-d1536-4-a | eval6 | R18 | M | D14 | d1536 | ctx4k | – | – | succeeded |
| cg169-o65-d1536-65-a | eval6 | R18 | M | D14 | d1536 | ctx65k | – | – | succeeded |
| cg169-o65-d2048-65x16gr-u1024-a | eval11 | R14 | M | D14 | d2048 | ctx65k | F202 | K45/223860 | succeeded |
| cg169-o65-d2048-65x16gr-u2048-a | eval11 | R14 | M | D14 | d2048 | ctx65k | F202 | K45/224884 | succeeded |
| cg169-o65-d2048-65x16gr-u512-a | eval11 | R14 | M | D14 | d2048 | ctx65k | F202 | K47/223348 | succeeded |
| cg169-o65-d2048-65x4-u512-a | eval11 | R14 | M | D14 | d2048 | ctx65k | – | K49/223348 | succeeded |
| cg169-o65-q08-a | eval6 | R23 | M | D14 | 0.8B | qwen | – | – | succeeded |
| cg169-o65-q2b-a | eval6 | R23 | M | D14 | 2B | qwen | – | – | succeeded |
| cg169-p16-d1024-16x1-u128-a | eval4 | R22 | M | D01 | d1024 | ctx16k | F12 | K01/30680 | succeeded |
| cg169-p16-d1024-16x1-u256-a | eval4 | R22 | M | D01 | d1024 | ctx16k | F12 | K01/30808 | succeeded |
| cg169-p16-d1024-16x1-u32-a | eval4 | R22 | M | D01 | d1024 | ctx16k | F12 | K01/30584 | succeeded |
| cg169-p16-d1024-16x1-u8-a | eval4 | R22 | M | D01 | d1024 | ctx16k | F12 | K01/30560 | succeeded |
| cg169-p16-d1024-16x16-u128-a | eval4 | R22 | M | D01 | d1024 | ctx16k | F12 | K02/30680 | succeeded |
| cg169-p16-d1024-16x16-u256-a | eval4 | R22 | M | D01 | d1024 | ctx16k | F12 | K02/30808 | succeeded |
| cg169-p16-d1024-16x16-u32-a | eval4 | R22 | M | D01 | d1024 | ctx16k | F12 | K02/30584 | succeeded |
| cg169-p16-d1024-16x16-u8-a | eval4 | R22 | M | D01 | d1024 | ctx16k | F12 | K02/30560 | succeeded |
| cg169-p16-d1024-16x16g-u128-a | eval8 | R22 | M | D01 | d1024 | ctx16k | F14 | K03/30680 | succeeded |
| cg169-p16-d1024-16x16g-u256-a | eval8 | R22 | M | D01 | d1024 | ctx16k | F14 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16g-u32-a | eval8 | R22 | M | D01 | d1024 | ctx16k | F14 | K03/30584 | succeeded |
| cg169-p16-d1024-16x16g-u8-a | eval8 | R22 | M | D01 | d1024 | ctx16k | F14 | K03/30560 | succeeded |
| cg169-p16-d1024-16x16ge-u256-a | eval11 | R22 | M | D01 | d1024 | ctx16k | F183 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16gf-u256-a | eval11 | R22 | M | D01 | d1024 | ctx16k | F249 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16gm-u256-a | eval11 | R22 | M | D01 | d1024 | ctx16k | F185 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16gx-u256-a | eval11 | R22 | M | D01 | d1024 | ctx16k | F187 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16tail-u256-a | eval8 | R22 | M | D01 | d1024 | ctx16k | F59 | K02/30808 | succeeded |
| cg169-p16-d1024-16x4-u128-a | eval8 | R22 | M | D01 | d1024 | ctx16k | F12 | K04/30680 | succeeded |
| cg169-p16-d1024-16x4-u256-a | eval8 | R22 | M | D01 | d1024 | ctx16k | F12 | K04/30808 | succeeded |
| cg169-p16-d1024-16x4-u32-a | eval8 | R22 | M | D01 | d1024 | ctx16k | F12 | K04/30584 | succeeded |
| cg169-p16-d1024-16x4-u8-a | eval8 | R22 | M | D01 | d1024 | ctx16k | F12 | K04/30560 | succeeded |
| cg169-p16-d1536-16x1-u128-a | eval8 | R18 | M | D01 | d1536 | ctx16k | F12 | K32/90895 | succeeded |
| cg169-p16-d1536-16x1-u256-a | eval8 | R18 | M | D01 | d1536 | ctx16k | F12 | K32/91023 | succeeded |
| cg169-p16-d1536-16x1-u32-a | eval8 | R18 | M | D01 | d1536 | ctx16k | F12 | K32/90799 | succeeded |
| cg169-p16-d1536-16x1-u8-a | eval8 | R18 | M | D01 | d1536 | ctx16k | F12 | K32/90775 | succeeded |
| cg169-p16-d1536-16x16-u128-a | eval8 | R18 | M | D01 | d1536 | ctx16k | F12 | K33/90895 | succeeded |
| cg169-p16-d1536-16x16-u256-a | eval8 | R18 | M | D01 | d1536 | ctx16k | F12 | K33/91023 | succeeded |
| cg169-p16-d1536-16x16-u32-a | eval8 | R18 | M | D01 | d1536 | ctx16k | F12 | K33/90799 | succeeded |
| cg169-p16-d1536-16x16-u8-a | eval8 | R18 | M | D01 | d1536 | ctx16k | F12 | K33/90775 | succeeded |
| cg169-p16-d2048-16x1-u128-a | eval8 | R14 | M | D01 | d2048 | ctx16k | – | K40/220916 | succeeded |
| cg169-p16-d2048-16x1-u256-a | eval8 | R14 | M | D01 | d2048 | ctx16k | – | K40/221044 | succeeded |
| cg169-p16-d2048-16x1-u32-a | eval8 | R14 | M | D01 | d2048 | ctx16k | – | K40/220820 | succeeded |
| cg169-p16-d2048-16x1-u8-a | eval8 | R14 | M | D01 | d2048 | ctx16k | – | K40/220796 | succeeded |
| cg169-p16-d2048-16x16-u128-a | eval8 | R14 | M | D01 | d2048 | ctx16k | – | K42/220916 | succeeded |
| cg169-p16-d2048-16x16-u256-a | eval8 | R14 | M | D01 | d2048 | ctx16k | – | K42/221044 | succeeded |
| cg169-p16-d2048-16x16-u32-a | eval8 | R14 | M | D01 | d2048 | ctx16k | – | K42/220820 | succeeded |
| cg169-p16-d2048-16x16-u8-a | eval8 | R14 | M | D01 | d2048 | ctx16k | – | K42/220796 | succeeded |
| cg169-p16-d2048-16x16g-u1024-a | eval11 | R14 | M | D01 | d2048 | ctx16k | F182 | K41/221812 | succeeded |
| cg169-p16-d2048-16x16g-u128-a | eval11 | R14 | M | D01 | d2048 | ctx16k | F182 | K41/220916 | succeeded |
| cg169-p16-d2048-16x16g-u2048-a | eval11 | R14 | M | D01 | d2048 | ctx16k | F182 | K41/222836 | succeeded |
| cg169-p16-d2048-16x16g-u256-a | eval11 | R14 | M | D01 | d2048 | ctx16k | F182 | K41/221044 | succeeded |
| cg169-p16-d2048-16x16g-u32-a | eval11 | R14 | M | D01 | d2048 | ctx16k | F182 | K41/220820 | succeeded |
| cg169-p16-d2048-16x16g-u512-a | eval11 | R14 | M | D01 | d2048 | ctx16k | F182 | K41/221300 | succeeded |
| cg169-p16-d2048-16x16g-u8-a | eval11 | R14 | M | D01 | d2048 | ctx16k | F182 | K41/220796 | succeeded |
| cg169-p16-d2048-16x4-u1024-a | eval11 | R14 | M | D01 | d2048 | ctx16k | F290 | K43/221812 | succeeded |
| cg169-p16-d2048-16x4-u128-a | eval11 | R14 | M | D01 | d2048 | ctx16k | F290 | K43/220916 | succeeded |
| cg169-p16-d2048-16x4-u2048-a | eval11 | R14 | M | D01 | d2048 | ctx16k | F290 | K43/222836 | succeeded |
| cg169-p16-d2048-16x4-u256-a | eval11 | R14 | M | D01 | d2048 | ctx16k | F290 | K43/221044 | succeeded |
| cg169-p16-d2048-16x4-u32-a | eval8 | R14 | M | D01 | d2048 | ctx16k | – | K43/220820 | succeeded |
| cg169-p16-d2048-16x4-u512-a | eval11 | R14 | M | D01 | d2048 | ctx16k | F290 | K43/221300 | succeeded |
| cg169-p16-d2048-16x4-u8-a | eval8 | R14 | M | D01 | d2048 | ctx16k | – | K43/220796 | succeeded |
| cg169-p16-d512-16x1-u128-a | eval4 | R22 | M | D01 | d512 | ctx16k | F08 | K51/4058 | succeeded |
| cg169-p16-d512-16x1-u256-a | eval4 | R22 | M | D01 | d512 | ctx16k | F08 | K51/4186 | succeeded |
| cg169-p16-d512-16x1-u32-a | eval4 | R22 | M | D01 | d512 | ctx16k | F08 | K51/3962 | succeeded |
| cg169-p16-d512-16x1-u8-a | eval4 | R22 | M | D01 | d512 | ctx16k | F08 | K51/3938 | succeeded |
| cg169-p16-d512-16x16-u128-a | eval4 | R22 | M | D01 | d512 | ctx16k | F08 | K54/4058 | succeeded |
| cg169-p16-d512-16x16-u256-a | eval4 | R22 | M | D01 | d512 | ctx16k | F08 | K54/4186 | succeeded |
| cg169-p16-d512-16x16-u32-a | eval4 | R22 | M | D01 | d512 | ctx16k | F08 | K54/3962 | succeeded |
| cg169-p16-d512-16x16-u8-a | eval4 | R22 | M | D01 | d512 | ctx16k | F08 | K54/3938 | succeeded |
| cg169-p16-d512-16x16d16-u128-a | eval8 | R22 | M | D01 | d512 | ctx16k | – | K52/4058 | succeeded |
| cg169-p16-d512-16x16d16-u256-a | eval8 | R22 | M | D01 | d512 | ctx16k | – | K52/4186 | succeeded |
| cg169-p16-d512-16x16d16-u32-a | eval8 | R22 | M | D01 | d512 | ctx16k | – | K52/3962 | succeeded |
| cg169-p16-d512-16x16d16-u8-a | eval8 | R22 | M | D01 | d512 | ctx16k | – | K52/3938 | succeeded |
| cg169-p16-d512-16x16d4-u128-a | eval8 | R22 | M | D01 | d512 | ctx16k | – | K53/4058 | succeeded |
| cg169-p16-d512-16x16d4-u256-a | eval8 | R22 | M | D01 | d512 | ctx16k | – | K53/4186 | succeeded |
| cg169-p16-d512-16x16d4-u32-a | eval8 | R22 | M | D01 | d512 | ctx16k | – | K53/3962 | succeeded |
| cg169-p16-d512-16x16d4-u8-a | eval8 | R22 | M | D01 | d512 | ctx16k | – | K53/3938 | succeeded |
| cg169-p16-d512-16x16g-u128-a | eval6 | R22 | M | D01 | d512 | ctx16k | F178 | K55/4058 | succeeded |
| cg169-p16-d512-16x16g-u256-a | eval6 | R22 | M | D01 | d512 | ctx16k | F178 | K55/4186 | succeeded |
| cg169-p16-d512-16x16g-u32-a | eval6 | R22 | M | D01 | d512 | ctx16k | F178 | K55/3962 | succeeded |
| cg169-p16-d512-16x16g-u8-a | eval6 | R22 | M | D01 | d512 | ctx16k | F178 | K55/3938 | succeeded |
| cg169-p16-d512-16x16ga-u128-a | eval8 | R22 | M | D01 | d512 | ctx16k | F184 | K56/4058 | succeeded |
| cg169-p16-d512-16x16ga-u256-a | eval8 | R22 | M | D01 | d512 | ctx16k | F184 | K56/4186 | succeeded |
| cg169-p16-d512-16x16ga-u32-a | eval8 | R22 | M | D01 | d512 | ctx16k | F184 | K56/3962 | succeeded |
| cg169-p16-d512-16x16ga-u8-a | eval8 | R22 | M | D01 | d512 | ctx16k | F184 | K56/3938 | succeeded |
| cg169-p16-d512-16x16gs-u256-a | eval6 | R22 | M | D01 | d512 | ctx16k | – | K55/4186 | succeeded |
| cg169-p16-d512-16x16lr-u128-a | eval11 | R22 | M | D01 | d512 | ctx16k | – | K57/4058 | succeeded |
| cg169-p16-d512-16x16lr-u256-a | eval11 | R22 | M | D01 | d512 | ctx16k | – | K57/4186 | succeeded |
| cg169-p16-d512-16x16lr-u32-a | eval11 | R22 | M | D01 | d512 | ctx16k | – | K57/3962 | succeeded |
| cg169-p16-d512-16x16lr-u8-a | eval11 | R22 | M | D01 | d512 | ctx16k | – | K57/3938 | succeeded |
| cg169-p16-d512-16x16replay-u128-a | eval11 | R22 | M | D01 | d512 | ctx16k | – | K58/4058 | succeeded |
| cg169-p16-d512-16x16replay-u256-a | eval11 | R22 | M | D01 | d512 | ctx16k | – | K58/4186 | succeeded |
| cg169-p16-d512-16x16replay-u32-a | eval11 | R22 | M | D01 | d512 | ctx16k | – | K58/3962 | succeeded |
| cg169-p16-d512-16x16replay-u8-a | eval11 | R22 | M | D01 | d512 | ctx16k | – | K58/3938 | succeeded |
| cg169-p16-d512-16x16sg-u256-a | eval6 | R22 | M | D01 | d512 | ctx16k | F178 | K54/4186 | succeeded |
| cg169-p16-d512-16x16tail-u256-a | eval8 | R22 | M | D01 | d512 | ctx16k | F58 | K54/4186 | succeeded |
| cg169-p16-d512-16x4-u1024-a | eval11 | R22 | M | D01 | d512 | ctx16k | – | K59/4954 | succeeded |
| cg169-p16-d512-16x4-u1153-a | eval11 | R22 | M | D01 | d512 | ctx16k | – | K59/5083 | succeeded |
| cg169-p16-d512-16x4-u128-a | eval11 | R22 | M | D01 | d512 | ctx16k | – | K61/4058 | succeeded |
| cg169-p16-d512-16x4-u256-a | eval8 | R22 | M | D01 | d512 | ctx16k | – | K61/4186 | succeeded |
| cg169-p16-d512-16x4-u32-a | eval11 | R22 | M | D01 | d512 | ctx16k | – | K61/3962 | succeeded |
| cg169-p16-d512-16x4-u512-a | eval11 | R22 | M | D01 | d512 | ctx16k | – | K59/4442 | succeeded |
| cg169-p16-d512-16x4-u8-a | eval11 | R22 | M | D01 | d512 | ctx16k | – | K61/3938 | succeeded |
| cg169-p16-d512-16x4g-u128-a | eval11 | R22 | M | D01 | d512 | ctx16k | F184 | K63/4058 | succeeded |
| cg169-p16-d512-16x4g-u256-a | eval11 | R22 | M | D01 | d512 | ctx16k | F184 | K63/4186 | succeeded |
| cg169-p16-d512-16x4g-u32-a | eval11 | R22 | M | D01 | d512 | ctx16k | F184 | K63/3962 | succeeded |
| cg169-p16-d512-16x4g-u8-a | eval11 | R22 | M | D01 | d512 | ctx16k | F184 | K63/3938 | succeeded |
| cg169-p16-d512-16x4gs-u128-a | eval11 | R22 | M | D01 | d512 | ctx16k | F184 | K62/4058 | succeeded |
| cg169-p16-d512-16x4gs-u256-a | eval11 | R22 | M | D01 | d512 | ctx16k | F184 | K62/4186 | succeeded |
| cg169-p16-d512-16x4gs-u32-a | eval11 | R22 | M | D01 | d512 | ctx16k | F184 | K62/3962 | succeeded |
| cg169-p16-d512-16x4gs-u8-a | eval11 | R22 | M | D01 | d512 | ctx16k | F184 | K62/3938 | succeeded |
| cg169-p16-d512-16x4gs75-u32-a | eval11 | R22 | M | D01 | d512 | ctx16k | F184 | K64/3962 | succeeded |
| cg169-p16-d512-16x4gs75-u8-a | eval11 | R22 | M | D01 | d512 | ctx16k | F184 | K64/3938 | succeeded |
| cg169-p16-d512-16x4s-u128-a | eval11 | R22 | M | D01 | d512 | ctx16k | – | K60/4058 | succeeded |
| cg169-p16-d512-16x4s-u256-a | eval11 | R22 | M | D01 | d512 | ctx16k | – | K60/4186 | succeeded |
| cg169-p16-d512-16x4s-u32-a | eval11 | R22 | M | D01 | d512 | ctx16k | – | K60/3962 | succeeded |
| cg169-p16-d512-16x4s-u8-a | eval11 | R22 | M | D01 | d512 | ctx16k | – | K60/3938 | succeeded |
| cg169-p16-d512-16x4tail-u256-a | eval8 | R22 | M | D01 | d512 | ctx16k | F58 | K61/4186 | succeeded |
| cg169-p16-d512-16x64-u256-a | eval8 | R22 | M | D01 | d512 | ctx16k | – | K65/4186 | succeeded |
| cg169-p16-d768-16x1-u128-a | eval4 | R22 | M | D01 | d768 | ctx16k | F08 | K75/11548 | succeeded |
| cg169-p16-d768-16x1-u256-a | eval4 | R22 | M | D01 | d768 | ctx16k | – | K75/11676 | succeeded |
| cg169-p16-d768-16x1-u32-a | eval4 | R22 | M | D01 | d768 | ctx16k | F08 | K75/11452 | succeeded |
| cg169-p16-d768-16x1-u8-a | eval4 | R22 | M | D01 | d768 | ctx16k | F08 | K75/11428 | succeeded |
| cg169-p16-d768-16x16-u128-a | eval4 | R22 | M | D01 | d768 | ctx16k | F08 | K76/11548 | succeeded |
| cg169-p16-d768-16x16-u256-a | eval4 | R22 | M | D01 | d768 | ctx16k | – | K76/11676 | succeeded |
| cg169-p16-d768-16x16-u32-a | eval4 | R22 | M | D01 | d768 | ctx16k | F08 | K76/11452 | succeeded |
| cg169-p16-d768-16x16-u8-a | eval4 | R22 | M | D01 | d768 | ctx16k | F08 | K76/11428 | succeeded |
| cg169-p16-d768-16x16g-u128-a | eval8 | R22 | M | D01 | d768 | ctx16k | F179 | K77/11548 | succeeded |
| cg169-p16-d768-16x16g-u256-a | eval8 | R22 | M | D01 | d768 | ctx16k | F179 | K77/11676 | succeeded |
| cg169-p16-d768-16x16g-u32-a | eval8 | R22 | M | D01 | d768 | ctx16k | F179 | K77/11452 | succeeded |
| cg169-p16-d768-16x16g-u8-a | eval8 | R22 | M | D01 | d768 | ctx16k | F179 | K77/11428 | succeeded |
| cg169-p16-d768-16x16tail-u256-a | eval8 | R22 | M | D01 | d768 | ctx16k | F58 | K76/11676 | succeeded |
| cg169-p16-d768-16x4-u128-a | eval8 | R22 | M | D01 | d768 | ctx16k | – | K78/11548 | succeeded |
| cg169-p16-d768-16x4-u256-a | eval8 | R22 | M | D01 | d768 | ctx16k | – | K78/11676 | succeeded |
| cg169-p16-d768-16x4-u32-a | eval8 | R22 | M | D01 | d768 | ctx16k | – | K78/11452 | succeeded |
| cg169-p16-d768-16x4-u8-a | eval8 | R22 | M | D01 | d768 | ctx16k | – | K78/11428 | succeeded |
| cg169-p16-d768-16x4g-u128-a | eval11 | R22 | M | D01 | d768 | ctx16k | F184 | K79/11548 | succeeded |
| cg169-p16-d768-16x4g-u256-a | eval11 | R22 | M | D01 | d768 | ctx16k | F184 | K79/11676 | succeeded |
| cg169-p16-d768-16x4g-u32-a | eval11 | R22 | M | D01 | d768 | ctx16k | F184 | K79/11452 | succeeded |
| cg169-p16-d768-16x4g-u8-a | eval11 | R22 | M | D01 | d768 | ctx16k | F184 | K79/11428 | succeeded |
| cg169-p65-d1024-65x1-u1024-a | eval8 | R22 | M | D02 | d1024 | ctx65k | F275 | K07/40536 | succeeded |
| cg169-p65-d1024-65x1-u128-a | eval8 | R22 | M | D02 | d1024 | ctx65k | F275 | K08/39640 | succeeded |
| cg169-p65-d1024-65x1-u256-a | eval8 | R22 | M | D02 | d1024 | ctx65k | F275 | K07/39768 | succeeded |
| cg169-p65-d1024-65x1-u32-a | eval8 | R22 | M | D02 | d1024 | ctx65k | F275 | K08/39544 | succeeded |
| cg169-p65-d1024-65x1-u512-a | eval8 | R22 | M | D02 | d1024 | ctx65k | F275 | K07/40024 | succeeded |
| cg169-p65-d1024-65x1-u64-a | eval8 | R22 | M | D02 | d1024 | ctx65k | F275 | K08/39576 | succeeded |
| cg169-p65-d1024-65x1-u8-a | eval8 | R22 | M | D02 | d1024 | ctx65k | F275 | K08/39520 | succeeded |
| cg169-p65-d1024-65x16-u1024-a | eval8 | R22 | M | D02 | d1024 | ctx65k | F275 | K09/40536 | succeeded |
| cg169-p65-d1024-65x16-u128-a | eval8 | R22 | M | D02 | d1024 | ctx65k | F275 | K09/39640 | succeeded |
| cg169-p65-d1024-65x16-u1429-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F285 | K15/40941 | succeeded |
| cg169-p65-d1024-65x16-u256-a | eval8 | R22 | M | D02 | d1024 | ctx65k | F275 | K09/39768 | succeeded |
| cg169-p65-d1024-65x16-u32-a | eval8 | R22 | M | D02 | d1024 | ctx65k | F275 | K09/39544 | succeeded |
| cg169-p65-d1024-65x16-u512-a | eval8 | R22 | M | D02 | d1024 | ctx65k | F275 | K09/40024 | succeeded |
| cg169-p65-d1024-65x16-u64-a | eval8 | R22 | M | D02 | d1024 | ctx65k | F275 | K09/39576 | succeeded |
| cg169-p65-d1024-65x16-u8-a | eval8 | R22 | M | D02 | d1024 | ctx65k | F275 | K09/39520 | succeeded |
| cg169-p65-d1024-65x16g-u1024-a | eval8 | R22 | M | D02 | d1024 | ctx65k | F278 | K11/40536 | succeeded |
| cg169-p65-d1024-65x16g-u128-a | eval8 | R22 | M | D02 | d1024 | ctx65k | F278 | K14/39640 | succeeded |
| cg169-p65-d1024-65x16g-u1429-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F279 | K16/40941 | succeeded |
| cg169-p65-d1024-65x16g-u256-a | eval8 | R22 | M | D02 | d1024 | ctx65k | F278 | K11/39768 | succeeded |
| cg169-p65-d1024-65x16g-u32-a | eval8 | R22 | M | D02 | d1024 | ctx65k | F278 | K14/39544 | succeeded |
| cg169-p65-d1024-65x16g-u512-a | eval8 | R22 | M | D02 | d1024 | ctx65k | F278 | K11/40024 | succeeded |
| cg169-p65-d1024-65x16g-u64-a | eval8 | R22 | M | D02 | d1024 | ctx65k | F278 | K14/39576 | succeeded |
| cg169-p65-d1024-65x16g-u8-a | eval8 | R22 | M | D02 | d1024 | ctx65k | F278 | K14/39520 | succeeded |
| cg169-p65-d1024-65x16gd4k-u128-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F279 | K20/30680 | succeeded |
| cg169-p65-d1024-65x16gd4k-u256-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F279 | K20/30808 | succeeded |
| cg169-p65-d1024-65x16gd4k-u32-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F279 | K20/30584 | succeeded |
| cg169-p65-d1024-65x16gd4k-u384-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F279 | K20/30936 | succeeded |
| cg169-p65-d1024-65x16gd4k-u512-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F279 | K20/31064 | succeeded |
| cg169-p65-d1024-65x16gd4k-u64-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F279 | K20/30616 | succeeded |
| cg169-p65-d1024-65x16gd4k-u768-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F279 | K20/31320 | succeeded |
| cg169-p65-d1024-65x16gd4k-u8-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F279 | K20/30560 | succeeded |
| cg169-p65-d1024-65x16gd4kkv1-u128-a | train33 | R22 | M | D02 | d1024 | ctx65k | F280 | K13/30680 | running |
| cg169-p65-d1024-65x16gd4kkv1-u32-a | train33 | R22 | M | D02 | d1024 | ctx65k | F280 | K13/30584 | succeeded |
| cg169-p65-d1024-65x16gd4kkv1-u64-a | train33 | R22 | M | D02 | d1024 | ctx65k | F280 | K13/30616 | succeeded |
| cg169-p65-d1024-65x16gd4kkv1-u8-a | train33 | R22 | M | D02 | d1024 | ctx65k | F280 | K13/30560 | succeeded |
| cg169-p65-d1024-65x16gd4kqb-u128-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F279 | K12/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kqb-u32-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F279 | K12/30584 | succeeded |
| cg169-p65-d1024-65x16gd4kqb-u64-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F279 | K12/30616 | succeeded |
| cg169-p65-d1024-65x16gd4kqb-u8-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F279 | K12/30560 | succeeded |
| cg169-p65-d1024-65x16gd4kqbtoreg-u128-a | eval20 | R22 | QB | D02 | d1024 | ctx65k | F26 | K12/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kr-u128-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F248 | K20/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kr-u256-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F248 | K20/30808 | succeeded |
| cg169-p65-d1024-65x16gd4kr-u384-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F248 | K20/30936 | succeeded |
| cg169-p65-d1024-65x16gd4kr-u512-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F248 | K20/31064 | succeeded |
| cg169-p65-d1024-65x16gd4kr-u768-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F248 | K20/31320 | succeeded |
| cg169-p65-d1024-65x16gd4kregtoqb-u128-a | eval20 | R22 | QB | D02 | d1024 | ctx65k | F25 | K20/30680 | succeeded |
| cg169-p65-d1024-65x16gp128-u128-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F279 | K19/30808 | succeeded |
| cg169-p65-d1024-65x16gp128-u256-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F279 | K19/30936 | succeeded |
| cg169-p65-d1024-65x16gp128-u32-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F279 | K19/30712 | succeeded |
| cg169-p65-d1024-65x16gp128-u384-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F279 | K19/31064 | succeeded |
| cg169-p65-d1024-65x16gp128-u512-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F279 | K19/31192 | succeeded |
| cg169-p65-d1024-65x16gp128-u64-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F279 | K19/30744 | succeeded |
| cg169-p65-d1024-65x16gp128-u640-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F279 | K19/31320 | succeeded |
| cg169-p65-d1024-65x16gp128-u8-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F279 | K19/30688 | succeeded |
| cg169-p65-d1024-65x16gp128r-u256-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F248 | K19/30936 | succeeded |
| cg169-p65-d1024-65x16gp128r-u384-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F248 | K19/31064 | succeeded |
| cg169-p65-d1024-65x16gp128r-u512-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F248 | K19/31192 | succeeded |
| cg169-p65-d1024-65x16gp128r-u640-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F248 | K19/31320 | succeeded |
| cg169-p65-d1024-65x16gp256-u128-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F279 | K18/30936 | succeeded |
| cg169-p65-d1024-65x16gp256-u256-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F279 | K18/31064 | succeeded |
| cg169-p65-d1024-65x16gp256-u32-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F279 | K18/30840 | succeeded |
| cg169-p65-d1024-65x16gp256-u512-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F279 | K18/31320 | succeeded |
| cg169-p65-d1024-65x16gp256-u64-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F279 | K18/30872 | succeeded |
| cg169-p65-d1024-65x16gp256-u8-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F279 | K18/30816 | succeeded |
| cg169-p65-d1024-65x16gp256r-u128-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F248 | K18/30936 | succeeded |
| cg169-p65-d1024-65x16gp256r-u256-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F248 | K18/31064 | succeeded |
| cg169-p65-d1024-65x16gp256r-u512-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F248 | K18/31320 | succeeded |
| cg169-p65-d1024-65x16gr-u1024-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F227 | K11/40536 | succeeded |
| cg169-p65-d1024-65x16gr-u128-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F248 | K14/39640 | succeeded |
| cg169-p65-d1024-65x16gr-u1429-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F284 | K16/40941 | succeeded |
| cg169-p65-d1024-65x16gr-u256-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F227 | K11/39768 | succeeded |
| cg169-p65-d1024-65x16gr-u512-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F227 | K11/40024 | succeeded |
| cg169-p65-d1024-65x16grdm-u1024-a | eval13 | R22 | M | D02 | d1024 | ctx65k | F228 | K11/40536 | succeeded |
| cg169-p65-d1024-65x16grdp-u1024-a | eval13 | R22 | M | D02 | d1024 | ctx65k | F229 | K11/40536 | succeeded |
| cg169-p65-d1024-65x16grum-u1024-a | eval13 | R22 | M | D02 | d1024 | ctx65k | F241 | K11/40536 | succeeded |
| cg169-p65-d1024-65x16grup-u1024-a | eval13 | R22 | M | D02 | d1024 | ctx65k | F242 | K11/40536 | succeeded |
| cg169-p65-d1024-65x16gs-u1024-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F278 | K10/40536 | succeeded |
| cg169-p65-d1024-65x16gs-u128-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F278 | K10/39640 | succeeded |
| cg169-p65-d1024-65x16gs-u1429-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F279 | K17/40941 | succeeded |
| cg169-p65-d1024-65x16gs-u256-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F278 | K10/39768 | succeeded |
| cg169-p65-d1024-65x16gs-u32-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F278 | K10/39544 | succeeded |
| cg169-p65-d1024-65x16gs-u512-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F278 | K10/40024 | succeeded |
| cg169-p65-d1024-65x16gs-u64-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F278 | K10/39576 | succeeded |
| cg169-p65-d1024-65x16gs-u8-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F278 | K10/39520 | succeeded |
| cg169-p65-d1024-65x16gsr-u1024-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F227 | K10/40536 | succeeded |
| cg169-p65-d1024-65x16gsr-u1429-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F284 | K17/40941 | succeeded |
| cg169-p65-d1024-65x4-u1024-a | eval8 | R22 | M | D02 | d1024 | ctx65k | F275 | K23/40536 | succeeded |
| cg169-p65-d1024-65x4-u128-a | eval8 | R22 | M | D02 | d1024 | ctx65k | F275 | K25/39640 | succeeded |
| cg169-p65-d1024-65x4-u1429-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F285 | K27/40941 | succeeded |
| cg169-p65-d1024-65x4-u256-a | eval8 | R22 | M | D02 | d1024 | ctx65k | F275 | K23/39768 | succeeded |
| cg169-p65-d1024-65x4-u32-a | eval8 | R22 | M | D02 | d1024 | ctx65k | F275 | K25/39544 | succeeded |
| cg169-p65-d1024-65x4-u512-a | eval8 | R22 | M | D02 | d1024 | ctx65k | F275 | K23/40024 | succeeded |
| cg169-p65-d1024-65x4-u64-a | eval8 | R22 | M | D02 | d1024 | ctx65k | F275 | K25/39576 | succeeded |
| cg169-p65-d1024-65x4-u8-a | eval8 | R22 | M | D02 | d1024 | ctx65k | F275 | K25/39520 | succeeded |
| cg169-p65-d1024-65x4a10-u128-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F42 | K25/39640 | succeeded |
| cg169-p65-d1024-65x4d4k-u128-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F285 | K31/30680 | succeeded |
| cg169-p65-d1024-65x4d4k-u256-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F285 | K31/30808 | succeeded |
| cg169-p65-d1024-65x4d4k-u32-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F285 | K31/30584 | succeeded |
| cg169-p65-d1024-65x4d4k-u384-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F285 | K31/30936 | succeeded |
| cg169-p65-d1024-65x4d4k-u512-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F285 | K31/31064 | succeeded |
| cg169-p65-d1024-65x4d4k-u64-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F285 | K31/30616 | succeeded |
| cg169-p65-d1024-65x4d4k-u768-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F285 | K31/31320 | succeeded |
| cg169-p65-d1024-65x4d4k-u8-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F285 | K31/30560 | succeeded |
| cg169-p65-d1024-65x4e-u1024-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F283 | K22/40536 | succeeded |
| cg169-p65-d1024-65x4e-u128-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F283 | K26/39640 | succeeded |
| cg169-p65-d1024-65x4e-u256-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F283 | K22/39768 | succeeded |
| cg169-p65-d1024-65x4e-u32-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F283 | K26/39544 | succeeded |
| cg169-p65-d1024-65x4e-u512-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F283 | K22/40024 | succeeded |
| cg169-p65-d1024-65x4e-u64-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F283 | K26/39576 | succeeded |
| cg169-p65-d1024-65x4e-u8-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F283 | K26/39520 | succeeded |
| cg169-p65-d1024-65x4g-u1024-a | eval8 | R22 | M | D02 | d1024 | ctx65k | F278 | K24/40536 | succeeded |
| cg169-p65-d1024-65x4g-u128-a | eval8 | R22 | M | D02 | d1024 | ctx65k | F278 | K24/39640 | succeeded |
| cg169-p65-d1024-65x4g-u1429-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F279 | K29/40941 | succeeded |
| cg169-p65-d1024-65x4g-u256-a | eval8 | R22 | M | D02 | d1024 | ctx65k | F278 | K24/39768 | succeeded |
| cg169-p65-d1024-65x4g-u32-a | eval8 | R22 | M | D02 | d1024 | ctx65k | F278 | K24/39544 | succeeded |
| cg169-p65-d1024-65x4g-u512-a | eval8 | R22 | M | D02 | d1024 | ctx65k | F278 | K24/40024 | succeeded |
| cg169-p65-d1024-65x4g-u64-a | eval8 | R22 | M | D02 | d1024 | ctx65k | F278 | K24/39576 | succeeded |
| cg169-p65-d1024-65x4g-u8-a | eval8 | R22 | M | D02 | d1024 | ctx65k | F278 | K24/39520 | succeeded |
| cg169-p65-d1024-65x4gr-u1024-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F227 | K24/40536 | succeeded |
| cg169-p65-d1024-65x4gr-u128-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F227 | K24/39640 | succeeded |
| cg169-p65-d1024-65x4gr-u1429-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F284 | K29/40941 | succeeded |
| cg169-p65-d1024-65x4gr-u256-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F227 | K24/39768 | succeeded |
| cg169-p65-d1024-65x4h-u128-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F285 | K30/30936 | succeeded |
| cg169-p65-d1024-65x4h-u256-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F285 | K30/31064 | succeeded |
| cg169-p65-d1024-65x4h-u32-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F285 | K30/30840 | succeeded |
| cg169-p65-d1024-65x4h-u512-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F285 | K30/31320 | succeeded |
| cg169-p65-d1024-65x4h-u64-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F285 | K30/30872 | succeeded |
| cg169-p65-d1024-65x4h-u8-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F285 | K30/30816 | succeeded |
| cg169-p65-d1024-65x4l2025-u128-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F250 | K25/39640 | succeeded |
| cg169-p65-d1024-65x4s-u1024-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F275 | K21/40536 | succeeded |
| cg169-p65-d1024-65x4s-u128-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F275 | K21/39640 | succeeded |
| cg169-p65-d1024-65x4s-u1429-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F285 | K28/40941 | succeeded |
| cg169-p65-d1024-65x4s-u256-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F275 | K21/39768 | succeeded |
| cg169-p65-d1024-65x4s-u32-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F275 | K21/39544 | succeeded |
| cg169-p65-d1024-65x4s-u512-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F275 | K21/40024 | succeeded |
| cg169-p65-d1024-65x4s-u64-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F275 | K21/39576 | succeeded |
| cg169-p65-d1024-65x4s-u8-a | eval11 | R22 | M | D02 | d1024 | ctx65k | F275 | K21/39520 | succeeded |
| cg169-p65-d1536-65x16-u1024-a | eval11 | R18 | M | D02 | d1536 | ctx65k | F285 | K36/118410 | succeeded |
| cg169-p65-d1536-65x16-u128-a | eval11 | R18 | M | D02 | d1536 | ctx65k | F275 | K37/117514 | succeeded |
| cg169-p65-d1536-65x16-u256-a | eval11 | R18 | M | D02 | d1536 | ctx65k | F285 | K36/117642 | succeeded |
| cg169-p65-d1536-65x16-u32-a | eval11 | R18 | M | D02 | d1536 | ctx65k | F275 | K37/117418 | succeeded |
| cg169-p65-d1536-65x16-u512-a | eval11 | R18 | M | D02 | d1536 | ctx65k | F285 | K36/117898 | succeeded |
| cg169-p65-d1536-65x16-u64-a | eval11 | R18 | M | D02 | d1536 | ctx65k | F275 | K37/117450 | succeeded |
| cg169-p65-d1536-65x16-u8-a | eval11 | R18 | M | D02 | d1536 | ctx65k | F275 | K37/117394 | succeeded |
| cg169-p65-d1536-65x4-u1024-a | eval11 | R18 | M | D02 | d1536 | ctx65k | F285 | K38/118410 | succeeded |
| cg169-p65-d1536-65x4-u128-a | eval11 | R18 | M | D02 | d1536 | ctx65k | F275 | K39/117514 | succeeded |
| cg169-p65-d1536-65x4-u256-a | eval11 | R18 | M | D02 | d1536 | ctx65k | F285 | K38/117642 | succeeded |
| cg169-p65-d1536-65x4-u32-a | eval11 | R18 | M | D02 | d1536 | ctx65k | F275 | K39/117418 | succeeded |
| cg169-p65-d1536-65x4-u512-a | eval11 | R18 | M | D02 | d1536 | ctx65k | F285 | K38/117898 | succeeded |
| cg169-p65-d1536-65x4-u64-a | eval11 | R18 | M | D02 | d1536 | ctx65k | F275 | K39/117450 | succeeded |
| cg169-p65-d1536-65x4-u8-a | eval11 | R18 | M | D02 | d1536 | ctx65k | F275 | K39/117394 | succeeded |
| cg169-p65-d1536-65x4a10-u128-a | eval11 | R18 | M | D02 | d1536 | ctx65k | F42 | K39/117514 | succeeded |
| cg169-p65-d2048-65x16-u128-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F285 | K46/222964 | succeeded |
| cg169-p65-d2048-65x16-u256-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F285 | K46/223092 | succeeded |
| cg169-p65-d2048-65x16-u32-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F275 | K46/222868 | succeeded |
| cg169-p65-d2048-65x16-u512-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F285 | K46/223348 | succeeded |
| cg169-p65-d2048-65x16-u64-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F275 | K46/222900 | succeeded |
| cg169-p65-d2048-65x16-u8-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F275 | K46/222844 | succeeded |
| cg169-p65-d2048-65x16g-u1024-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F279 | K45/223860 | succeeded |
| cg169-p65-d2048-65x16g-u128-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F279 | K47/222964 | succeeded |
| cg169-p65-d2048-65x16g-u2048-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F279 | K45/224884 | succeeded |
| cg169-p65-d2048-65x16g-u256-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F279 | K47/223092 | succeeded |
| cg169-p65-d2048-65x16g-u32-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F279 | K47/222868 | succeeded |
| cg169-p65-d2048-65x16g-u512-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F279 | K47/223348 | succeeded |
| cg169-p65-d2048-65x16g-u64-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F279 | K47/222900 | succeeded |
| cg169-p65-d2048-65x16g-u8-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F279 | K47/222844 | succeeded |
| cg169-p65-d2048-65x16gd4k-u1024-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F279 | K44/221812 | succeeded |
| cg169-p65-d2048-65x16gd4k-u128-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F279 | K44/220916 | succeeded |
| cg169-p65-d2048-65x16gd4k-u1466-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F279 | K44/222254 | succeeded |
| cg169-p65-d2048-65x16gd4k-u1536-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F279 | K44/222324 | succeeded |
| cg169-p65-d2048-65x16gd4k-u1594-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F279 | K44/222382 | succeeded |
| cg169-p65-d2048-65x16gd4k-u1850-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F279 | K44/222638 | succeeded |
| cg169-p65-d2048-65x16gd4k-u2048-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F279 | K44/222836 | succeeded |
| cg169-p65-d2048-65x16gd4k-u2048-recentn125-a | train34 | R14 | M | D02 | d2048 | ctx65k | F281 | K44/222836 | running |
| cg169-p65-d2048-65x16gd4k-u2048-recentp125-a | train34 | R14 | M | D02 | d2048 | ctx65k | F282 | K44/222836 | running |
| cg169-p65-d2048-65x16gd4k-u256-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F279 | K44/221044 | succeeded |
| cg169-p65-d2048-65x16gd4k-u32-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F279 | K44/220820 | succeeded |
| cg169-p65-d2048-65x16gd4k-u384-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F279 | K44/221172 | succeeded |
| cg169-p65-d2048-65x16gd4k-u512-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F279 | K44/221300 | succeeded |
| cg169-p65-d2048-65x16gd4k-u64-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F279 | K44/220852 | succeeded |
| cg169-p65-d2048-65x16gd4k-u768-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F279 | K44/221556 | succeeded |
| cg169-p65-d2048-65x16gd4k-u8-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F279 | K44/220796 | succeeded |
| cg169-p65-d2048-65x16gd4kr-u1024-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F248 | K44/221812 | succeeded |
| cg169-p65-d2048-65x16gd4kr-u2048-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F248 | K44/222836 | succeeded |
| cg169-p65-d2048-65x16gd4kr-u512-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F248 | K44/221300 | succeeded |
| cg169-p65-d2048-65x16gr-u1024-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F248 | K45/223860 | succeeded |
| cg169-p65-d2048-65x16gr-u128-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F227 | K47/222964 | succeeded |
| cg169-p65-d2048-65x16gr-u2048-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F248 | K45/224884 | succeeded |
| cg169-p65-d2048-65x16gr-u256-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F227 | K47/223092 | succeeded |
| cg169-p65-d2048-65x16gr-u512-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F284 | K47/223348 | succeeded |
| cg169-p65-d2048-65x4-u128-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F285 | K49/222964 | succeeded |
| cg169-p65-d2048-65x4-u256-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F285 | K49/223092 | succeeded |
| cg169-p65-d2048-65x4-u32-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F285 | K49/222868 | succeeded |
| cg169-p65-d2048-65x4-u512-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F285 | K49/223348 | succeeded |
| cg169-p65-d2048-65x4-u64-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F285 | K49/222900 | succeeded |
| cg169-p65-d2048-65x4-u8-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F285 | K49/222844 | succeeded |
| cg169-p65-d2048-65x4a10-u512-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F42 | K49/223348 | succeeded |
| cg169-p65-d2048-65x4g-u128-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F279 | K50/222964 | succeeded |
| cg169-p65-d2048-65x4g-u256-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F279 | K50/223092 | succeeded |
| cg169-p65-d2048-65x4g-u32-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F278 | K50/222868 | succeeded |
| cg169-p65-d2048-65x4g-u512-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F279 | K50/223348 | succeeded |
| cg169-p65-d2048-65x4g-u64-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F278 | K50/222900 | succeeded |
| cg169-p65-d2048-65x4g-u8-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F278 | K50/222844 | succeeded |
| cg169-p65-d2048-65x4gr-u128-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F227 | K50/222964 | succeeded |
| cg169-p65-d2048-65x4gr-u256-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F227 | K50/223092 | succeeded |
| cg169-p65-d2048-65x4gr-u512-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F227 | K50/223348 | succeeded |
| cg169-p65-d2048-65x4lr-u128-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F285 | K48/222964 | succeeded |
| cg169-p65-d2048-65x4lr-u32-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F285 | K48/222868 | succeeded |
| cg169-p65-d2048-65x4lr-u64-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F285 | K48/222900 | succeeded |
| cg169-p65-d2048-65x4lr-u8-a | eval11 | R14 | M | D02 | d2048 | ctx65k | F285 | K48/222844 | succeeded |
| cg169-p65-d512-65x1-u128-a | eval4 | R22 | M | D02 | d512 | ctx65k | F275 | K68/5211 | succeeded |
| cg169-p65-d512-65x1-u32-a | eval4 | R22 | M | D02 | d512 | ctx65k | F275 | K68/5115 | succeeded |
| cg169-p65-d512-65x1-u64-a | eval4 | R22 | M | D02 | d512 | ctx65k | F275 | K68/5147 | succeeded |
| cg169-p65-d512-65x1-u8-a | eval4 | R22 | M | D02 | d512 | ctx65k | F275 | K68/5091 | succeeded |
| cg169-p65-d512-65x16-u128-a | eval4 | R22 | M | D02 | d512 | ctx65k | F275 | K69/5211 | succeeded |
| cg169-p65-d512-65x16-u32-a | eval4 | R22 | M | D02 | d512 | ctx65k | F275 | K69/5115 | succeeded |
| cg169-p65-d512-65x16-u64-a | eval4 | R22 | M | D02 | d512 | ctx65k | F275 | K69/5147 | succeeded |
| cg169-p65-d512-65x16-u8-a | eval4 | R22 | M | D02 | d512 | ctx65k | F275 | K69/5091 | succeeded |
| cg169-p65-d512-65x16g-u128-a | eval6 | R22 | M | D02 | d512 | ctx65k | F188 | K70/5211 | succeeded |
| cg169-p65-d512-65x16g-u32-a | eval6 | R22 | M | D02 | d512 | ctx65k | F188 | K70/5115 | succeeded |
| cg169-p65-d512-65x16g-u64-a | eval6 | R22 | M | D02 | d512 | ctx65k | F188 | K70/5147 | succeeded |
| cg169-p65-d512-65x16g-u8-a | eval6 | R22 | M | D02 | d512 | ctx65k | F188 | K70/5091 | succeeded |
| cg169-p65-d512-65x16gs-u128-a | eval6 | R22 | M | D02 | d512 | ctx65k | F275 | K70/5211 | succeeded |
| cg169-p65-d512-65x16sg-u128-a | eval6 | R22 | M | D02 | d512 | ctx65k | F277 | K69/5211 | succeeded |
| cg169-p65-d512-65x4-u128-a | eval8 | R22 | M | D02 | d512 | ctx65k | F275 | K71/5211 | succeeded |
| cg169-p65-d512-65x4f-u128-a | eval11 | R22 | M | D02 | d512 | ctx65k | F275 | K72/5211 | succeeded |
| cg169-p65-d512-65x4f-u184-a | eval11 | R22 | M | D02 | d512 | ctx65k | F275 | K72/5267 | succeeded |
| cg169-p65-d512-65x4f-u32-a | eval11 | R22 | M | D02 | d512 | ctx65k | F275 | K72/5115 | succeeded |
| cg169-p65-d512-65x4f-u64-a | eval11 | R22 | M | D02 | d512 | ctx65k | F275 | K72/5147 | succeeded |
| cg169-p65-d512-65x4f-u8-a | eval11 | R22 | M | D02 | d512 | ctx65k | F275 | K72/5091 | succeeded |
| cg169-p65-d512-65x4fg-u128-a | eval11 | R22 | M | D02 | d512 | ctx65k | F278 | K73/5211 | succeeded |
| cg169-p65-d512-65x4fg-u184-a | eval11 | R22 | M | D02 | d512 | ctx65k | F278 | K73/5267 | succeeded |
| cg169-p65-d512-65x4fg-u32-a | eval11 | R22 | M | D02 | d512 | ctx65k | F278 | K73/5115 | succeeded |
| cg169-p65-d512-65x4fg-u64-a | eval11 | R22 | M | D02 | d512 | ctx65k | F278 | K73/5147 | succeeded |
| cg169-p65-d512-65x4fg-u8-a | eval11 | R22 | M | D02 | d512 | ctx65k | F278 | K73/5091 | succeeded |
| cg169-p65-d512-65x4fgr-u128-a | eval11 | R22 | M | D02 | d512 | ctx65k | F227 | K73/5211 | succeeded |
| cg169-p65-d512-65x4fgr-u184-a | eval11 | R22 | M | D02 | d512 | ctx65k | F227 | K73/5267 | succeeded |
| cg169-p65-d512-65x64-u128-a | eval8 | R22 | M | D02 | d512 | ctx65k | F275 | K74/5211 | succeeded |
| cg169-p65-d768-65x1-u128-a | eval8 | R22 | M | D02 | d768 | ctx65k | F275 | K82/14897 | succeeded |
| cg169-p65-d768-65x1-u256-a | eval8 | R22 | M | D02 | d768 | ctx65k | F275 | K83/15025 | succeeded |
| cg169-p65-d768-65x1-u32-a | eval8 | R22 | M | D02 | d768 | ctx65k | F275 | K82/14801 | succeeded |
| cg169-p65-d768-65x1-u384-a | eval8 | R22 | M | D02 | d768 | ctx65k | F275 | K83/15153 | succeeded |
| cg169-p65-d768-65x1-u64-a | eval8 | R22 | M | D02 | d768 | ctx65k | F275 | K82/14833 | succeeded |
| cg169-p65-d768-65x1-u8-a | eval8 | R22 | M | D02 | d768 | ctx65k | F275 | K82/14777 | succeeded |
| cg169-p65-d768-65x16-u128-a | eval8 | R22 | M | D02 | d768 | ctx65k | F275 | K98/14897 | succeeded |
| cg169-p65-d768-65x16-u256-a | eval8 | R22 | M | D02 | d768 | ctx65k | F275 | K98/15025 | succeeded |
| cg169-p65-d768-65x16-u32-a | eval8 | R22 | M | D02 | d768 | ctx65k | F275 | K98/14801 | succeeded |
| cg169-p65-d768-65x16-u384-a | eval8 | R22 | M | D02 | d768 | ctx65k | F275 | K98/15153 | succeeded |
| cg169-p65-d768-65x16-u512-a | eval11 | R22 | M | D02 | d768 | ctx65k | F285 | K101/15281 | succeeded |
| cg169-p65-d768-65x16-u534-a | eval11 | R22 | M | D02 | d768 | ctx65k | F285 | K101/15303 | succeeded |
| cg169-p65-d768-65x16-u64-a | eval8 | R22 | M | D02 | d768 | ctx65k | F275 | K98/14833 | succeeded |
| cg169-p65-d768-65x16-u8-a | eval8 | R22 | M | D02 | d768 | ctx65k | F275 | K98/14777 | succeeded |
| cg169-p65-d768-65x16g-u128-a | eval8 | R22 | M | D02 | d768 | ctx65k | F278 | K90/14897 | succeeded |
| cg169-p65-d768-65x16g-u256-a | eval8 | R22 | M | D02 | d768 | ctx65k | F278 | K99/15025 | succeeded |
| cg169-p65-d768-65x16g-u32-a | eval8 | R22 | M | D02 | d768 | ctx65k | F278 | K90/14801 | succeeded |
| cg169-p65-d768-65x16g-u384-a | eval8 | R22 | M | D02 | d768 | ctx65k | F278 | K99/15153 | succeeded |
| cg169-p65-d768-65x16g-u512-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K102/15281 | succeeded |
| cg169-p65-d768-65x16g-u534-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K102/15303 | succeeded |
| cg169-p65-d768-65x16g-u64-a | eval8 | R22 | M | D02 | d768 | ctx65k | F278 | K90/14833 | succeeded |
| cg169-p65-d768-65x16g-u8-a | eval8 | R22 | M | D02 | d768 | ctx65k | F278 | K90/14777 | succeeded |
| cg169-p65-d768-65x16gd4k-u128-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K104/11548 | succeeded |
| cg169-p65-d768-65x16gd4k-u256-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K104/11676 | succeeded |
| cg169-p65-d768-65x16gd4k-u32-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K104/11452 | succeeded |
| cg169-p65-d768-65x16gd4k-u384-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K104/11804 | succeeded |
| cg169-p65-d768-65x16gd4k-u512-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K104/11932 | succeeded |
| cg169-p65-d768-65x16gd4k-u64-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K104/11484 | succeeded |
| cg169-p65-d768-65x16gd4k-u768-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K104/12188 | succeeded |
| cg169-p65-d768-65x16gd4k-u8-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K104/11428 | succeeded |
| cg169-p65-d768-65x16gd4kadam-u128-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K94/11548 | succeeded |
| cg169-p65-d768-65x16gd4kadam-u256-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K94/11676 | succeeded |
| cg169-p65-d768-65x16gd4kadam-u32-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K94/11452 | succeeded |
| cg169-p65-d768-65x16gd4kadam-u64-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K94/11484 | succeeded |
| cg169-p65-d768-65x16gd4kadam-u8-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K94/11428 | succeeded |
| cg169-p65-d768-65x16gd4kadamr-u256-a | eval11 | R22 | M | D02 | d768 | ctx65k | F248 | K94/11676 | succeeded |
| cg169-p65-d768-65x16gd4kall-u128-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K97/11548 | succeeded |
| cg169-p65-d768-65x16gd4kall-u256-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K97/11676 | succeeded |
| cg169-p65-d768-65x16gd4kall-u32-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K97/11452 | succeeded |
| cg169-p65-d768-65x16gd4kall-u64-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K97/11484 | succeeded |
| cg169-p65-d768-65x16gd4kall-u8-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K97/11428 | succeeded |
| cg169-p65-d768-65x16gd4kallr-u256-a | eval11 | R22 | M | D02 | d768 | ctx65k | F248 | K97/11676 | succeeded |
| cg169-p65-d768-65x16gd4kbank-u128-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K95/11548 | succeeded |
| cg169-p65-d768-65x16gd4kbank-u256-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K95/11676 | succeeded |
| cg169-p65-d768-65x16gd4kbank-u32-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K95/11452 | succeeded |
| cg169-p65-d768-65x16gd4kbank-u64-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K95/11484 | succeeded |
| cg169-p65-d768-65x16gd4kbank-u8-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K95/11428 | succeeded |
| cg169-p65-d768-65x16gd4kbankr-u256-a | eval11 | R22 | M | D02 | d768 | ctx65k | F248 | K95/11676 | succeeded |
| cg169-p65-d768-65x16gd4kboth-u128-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K96/11548 | succeeded |
| cg169-p65-d768-65x16gd4kboth-u256-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K96/11676 | succeeded |
| cg169-p65-d768-65x16gd4kboth-u32-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K96/11452 | succeeded |
| cg169-p65-d768-65x16gd4kboth-u64-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K96/11484 | succeeded |
| cg169-p65-d768-65x16gd4kboth-u8-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K96/11428 | succeeded |
| cg169-p65-d768-65x16gd4kbothr-u256-a | eval11 | R22 | M | D02 | d768 | ctx65k | F248 | K96/11676 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p35-u128-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K84/11548 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p35-u32-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K84/11452 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p35-u64-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K84/11484 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p35-u8-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K84/11428 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p5-u128-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K85/11548 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p5-u32-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K85/11452 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p5-u64-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K85/11484 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p5-u8-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K85/11428 | succeeded |
| cg169-p65-d768-65x16gd4kdstadaptive-u128-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K86/11548 | succeeded |
| cg169-p65-d768-65x16gd4kdstadaptive-u32-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K86/11452 | succeeded |
| cg169-p65-d768-65x16gd4kdstadaptive-u64-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K86/11484 | succeeded |
| cg169-p65-d768-65x16gd4kdstadaptive-u8-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K86/11428 | succeeded |
| cg169-p65-d768-65x16gd4kdstce-u128-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K87/11548 | succeeded |
| cg169-p65-d768-65x16gd4kdstce-u32-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K87/11452 | succeeded |
| cg169-p65-d768-65x16gd4kdstce-u64-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K87/11484 | succeeded |
| cg169-p65-d768-65x16gd4kdstce-u8-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K87/11428 | succeeded |
| cg169-p65-d768-65x16gd4kdstconstant-u128-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K88/11548 | succeeded |
| cg169-p65-d768-65x16gd4kdstconstant-u32-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K88/11452 | succeeded |
| cg169-p65-d768-65x16gd4kdstconstant-u64-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K88/11484 | succeeded |
| cg169-p65-d768-65x16gd4kdstconstant-u8-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K88/11428 | succeeded |
| cg169-p65-d768-65x16gd4kqb-u128-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K89/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqb-u32-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K89/11452 | succeeded |
| cg169-p65-d768-65x16gd4kqb-u64-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K89/11484 | succeeded |
| cg169-p65-d768-65x16gd4kqb-u8-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K89/11428 | succeeded |
| cg169-p65-d768-65x16gd4kqbself-u128-a | eval20 | R22 | QB | D02 | d768 | ctx65k | F28 | K104/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqbtoreg-u128-a | eval20 | R22 | QB | D02 | d768 | ctx65k | F28 | K89/11548 | succeeded |
| cg169-p65-d768-65x16gd4kr-u256-a | eval11 | R22 | M | D02 | d768 | ctx65k | F248 | K104/11676 | succeeded |
| cg169-p65-d768-65x16gd4kr-u384-a | eval11 | R22 | M | D02 | d768 | ctx65k | F248 | K104/11804 | succeeded |
| cg169-p65-d768-65x16gd4kr-u512-a | eval11 | R22 | M | D02 | d768 | ctx65k | F248 | K104/11932 | succeeded |
| cg169-p65-d768-65x16gd4kr-u768-a | eval11 | R22 | M | D02 | d768 | ctx65k | F248 | K104/12188 | succeeded |
| cg169-p65-d768-65x16gd4kregtoqb-u128-a | eval20 | R22 | QB | D02 | d768 | ctx65k | F27 | K104/11548 | succeeded |
| cg169-p65-d768-65x16gh-u128-a | eval11 | R22 | M | D02 | d768 | ctx65k | F278 | K91/14897 | succeeded |
| cg169-p65-d768-65x16gh-u32-a | eval11 | R22 | M | D02 | d768 | ctx65k | F278 | K91/14801 | succeeded |
| cg169-p65-d768-65x16gh-u64-a | eval11 | R22 | M | D02 | d768 | ctx65k | F278 | K91/14833 | succeeded |
| cg169-p65-d768-65x16gh-u8-a | eval11 | R22 | M | D02 | d768 | ctx65k | F278 | K91/14777 | succeeded |
| cg169-p65-d768-65x16ghr-u128-a | eval11 | R22 | M | D02 | d768 | ctx65k | F283 | K91/14897 | succeeded |
| cg169-p65-d768-65x16gn-u128-a | eval11 | R22 | M | D02 | d768 | ctx65k | F278 | K92/14897 | succeeded |
| cg169-p65-d768-65x16gn-u32-a | eval11 | R22 | M | D02 | d768 | ctx65k | F278 | K92/14801 | succeeded |
| cg169-p65-d768-65x16gn-u64-a | eval11 | R22 | M | D02 | d768 | ctx65k | F278 | K92/14833 | succeeded |
| cg169-p65-d768-65x16gn-u8-a | eval11 | R22 | M | D02 | d768 | ctx65k | F278 | K92/14777 | succeeded |
| cg169-p65-d768-65x16gnr-u128-a | eval11 | R22 | M | D02 | d768 | ctx65k | F283 | K92/14897 | succeeded |
| cg169-p65-d768-65x16gp128-u128-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K103/11676 | succeeded |
| cg169-p65-d768-65x16gp128-u256-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K103/11804 | succeeded |
| cg169-p65-d768-65x16gp128-u32-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K103/11580 | succeeded |
| cg169-p65-d768-65x16gp128-u384-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K103/11932 | succeeded |
| cg169-p65-d768-65x16gp128-u512-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K103/12060 | succeeded |
| cg169-p65-d768-65x16gp128-u64-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K103/11612 | succeeded |
| cg169-p65-d768-65x16gp128-u640-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K103/12188 | succeeded |
| cg169-p65-d768-65x16gp128-u8-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K103/11556 | succeeded |
| cg169-p65-d768-65x16gp128r-u256-a | eval11 | R22 | M | D02 | d768 | ctx65k | F248 | K103/11804 | succeeded |
| cg169-p65-d768-65x16gp128r-u384-a | eval11 | R22 | M | D02 | d768 | ctx65k | F248 | K103/11932 | succeeded |
| cg169-p65-d768-65x16gp256-u128-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K100/11804 | succeeded |
| cg169-p65-d768-65x16gp256-u256-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K100/11932 | succeeded |
| cg169-p65-d768-65x16gp256-u32-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K100/11708 | succeeded |
| cg169-p65-d768-65x16gp256-u512-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K100/12188 | succeeded |
| cg169-p65-d768-65x16gp256-u64-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K100/11740 | succeeded |
| cg169-p65-d768-65x16gp256-u8-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K100/11684 | succeeded |
| cg169-p65-d768-65x16gr-u128-a | eval11 | R22 | M | D02 | d768 | ctx65k | F227 | K90/14897 | succeeded |
| cg169-p65-d768-65x16gr-u256-a | eval11 | R22 | M | D02 | d768 | ctx65k | F248 | K99/15025 | succeeded |
| cg169-p65-d768-65x16gr-u512-a | eval11 | R22 | M | D02 | d768 | ctx65k | F248 | K102/15281 | succeeded |
| cg169-p65-d768-65x16gr-u534-a | eval11 | R22 | M | D02 | d768 | ctx65k | F284 | K102/15303 | succeeded |
| cg169-p65-d768-65x16gw-u128-a | eval11 | R22 | M | D02 | d768 | ctx65k | F278 | K93/14897 | succeeded |
| cg169-p65-d768-65x16gw-u32-a | eval11 | R22 | M | D02 | d768 | ctx65k | F278 | K93/14801 | succeeded |
| cg169-p65-d768-65x16gw-u64-a | eval11 | R22 | M | D02 | d768 | ctx65k | F278 | K93/14833 | succeeded |
| cg169-p65-d768-65x16gw-u8-a | eval11 | R22 | M | D02 | d768 | ctx65k | F278 | K93/14777 | succeeded |
| cg169-p65-d768-65x16gwr-u128-a | eval11 | R22 | M | D02 | d768 | ctx65k | F283 | K93/14897 | succeeded |
| cg169-p65-d768-65x4-u128-a | eval8 | R22 | M | D02 | d768 | ctx65k | F275 | K105/14897 | succeeded |
| cg169-p65-d768-65x4-u256-a | eval8 | R22 | M | D02 | d768 | ctx65k | F275 | K113/15025 | succeeded |
| cg169-p65-d768-65x4-u32-a | eval8 | R22 | M | D02 | d768 | ctx65k | F275 | K105/14801 | succeeded |
| cg169-p65-d768-65x4-u384-a | eval8 | R22 | M | D02 | d768 | ctx65k | F275 | K113/15153 | succeeded |
| cg169-p65-d768-65x4-u512-a | eval11 | R22 | M | D02 | d768 | ctx65k | F285 | K117/15281 | succeeded |
| cg169-p65-d768-65x4-u534-a | eval11 | R22 | M | D02 | d768 | ctx65k | F285 | K117/15303 | succeeded |
| cg169-p65-d768-65x4-u64-a | eval8 | R22 | M | D02 | d768 | ctx65k | F275 | K105/14833 | succeeded |
| cg169-p65-d768-65x4-u8-a | eval8 | R22 | M | D02 | d768 | ctx65k | F275 | K105/14777 | succeeded |
| cg169-p65-d768-65x4a10-u256-a | eval11 | R22 | M | D02 | d768 | ctx65k | F42 | K113/15025 | succeeded |
| cg169-p65-d768-65x4a5-u256-a | eval11 | R22 | M | D02 | d768 | ctx65k | F41 | K113/15025 | succeeded |
| cg169-p65-d768-65x4d4k-u128-a | eval11 | R22 | M | D02 | d768 | ctx65k | F285 | K119/11548 | succeeded |
| cg169-p65-d768-65x4d4k-u256-a | eval11 | R22 | M | D02 | d768 | ctx65k | F285 | K119/11676 | succeeded |
| cg169-p65-d768-65x4d4k-u32-a | eval11 | R22 | M | D02 | d768 | ctx65k | F285 | K119/11452 | succeeded |
| cg169-p65-d768-65x4d4k-u384-a | eval11 | R22 | M | D02 | d768 | ctx65k | F285 | K119/11804 | succeeded |
| cg169-p65-d768-65x4d4k-u512-a | eval11 | R22 | M | D02 | d768 | ctx65k | F285 | K119/11932 | succeeded |
| cg169-p65-d768-65x4d4k-u64-a | eval11 | R22 | M | D02 | d768 | ctx65k | F285 | K119/11484 | succeeded |
| cg169-p65-d768-65x4d4k-u768-a | eval11 | R22 | M | D02 | d768 | ctx65k | F285 | K119/12188 | succeeded |
| cg169-p65-d768-65x4d4k-u8-a | eval11 | R22 | M | D02 | d768 | ctx65k | F285 | K119/11428 | succeeded |
| cg169-p65-d768-65x4e-u128-a | eval11 | R22 | M | D02 | d768 | ctx65k | F283 | K106/14897 | succeeded |
| cg169-p65-d768-65x4e-u32-a | eval11 | R22 | M | D02 | d768 | ctx65k | F283 | K106/14801 | succeeded |
| cg169-p65-d768-65x4e-u64-a | eval11 | R22 | M | D02 | d768 | ctx65k | F283 | K106/14833 | succeeded |
| cg169-p65-d768-65x4e-u8-a | eval11 | R22 | M | D02 | d768 | ctx65k | F283 | K106/14777 | succeeded |
| cg169-p65-d768-65x4g-u128-a | eval8 | R22 | M | D02 | d768 | ctx65k | F278 | K107/14897 | succeeded |
| cg169-p65-d768-65x4g-u256-a | eval8 | R22 | M | D02 | d768 | ctx65k | F278 | K115/15025 | succeeded |
| cg169-p65-d768-65x4g-u32-a | eval8 | R22 | M | D02 | d768 | ctx65k | F278 | K107/14801 | succeeded |
| cg169-p65-d768-65x4g-u384-a | eval8 | R22 | M | D02 | d768 | ctx65k | F278 | K115/15153 | succeeded |
| cg169-p65-d768-65x4g-u512-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K118/15281 | succeeded |
| cg169-p65-d768-65x4g-u534-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K118/15303 | succeeded |
| cg169-p65-d768-65x4g-u64-a | eval8 | R22 | M | D02 | d768 | ctx65k | F278 | K107/14833 | succeeded |
| cg169-p65-d768-65x4g-u8-a | eval8 | R22 | M | D02 | d768 | ctx65k | F278 | K107/14777 | succeeded |
| cg169-p65-d768-65x4gp-u128-a | eval11 | R22 | M | D02 | d768 | ctx65k | F278 | K108/14897 | succeeded |
| cg169-p65-d768-65x4gp-u32-a | eval11 | R22 | M | D02 | d768 | ctx65k | F278 | K108/14801 | succeeded |
| cg169-p65-d768-65x4gp-u64-a | eval11 | R22 | M | D02 | d768 | ctx65k | F278 | K108/14833 | succeeded |
| cg169-p65-d768-65x4gp-u8-a | eval11 | R22 | M | D02 | d768 | ctx65k | F278 | K108/14777 | succeeded |
| cg169-p65-d768-65x4gpr-u128-a | eval11 | R22 | M | D02 | d768 | ctx65k | F227 | K108/14897 | succeeded |
| cg169-p65-d768-65x4gpre4-u128-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K109/14897 | succeeded |
| cg169-p65-d768-65x4gpre4-u32-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K109/14801 | succeeded |
| cg169-p65-d768-65x4gpre4-u64-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K109/14833 | succeeded |
| cg169-p65-d768-65x4gpre4-u8-a | eval11 | R22 | M | D02 | d768 | ctx65k | F279 | K109/14777 | succeeded |
| cg169-p65-d768-65x4gpre4r-u128-a | eval11 | R22 | M | D02 | d768 | ctx65k | F284 | K109/14897 | succeeded |
| cg169-p65-d768-65x4gr-u128-a | eval11 | R22 | M | D02 | d768 | ctx65k | F227 | K107/14897 | succeeded |
| cg169-p65-d768-65x4gr-u256-a | eval11 | R22 | M | D02 | d768 | ctx65k | F227 | K115/15025 | succeeded |
| cg169-p65-d768-65x4gr-u384-a | eval11 | R22 | M | D02 | d768 | ctx65k | F227 | K115/15153 | succeeded |
| cg169-p65-d768-65x4gr-u534-a | eval11 | R22 | M | D02 | d768 | ctx65k | F284 | K118/15303 | succeeded |
| cg169-p65-d768-65x4grdm-u128-a | eval13 | R22 | M | D02 | d768 | ctx65k | F228 | K107/14897 | succeeded |
| cg169-p65-d768-65x4grdp-u128-a | eval13 | R22 | M | D02 | d768 | ctx65k | F229 | K107/14897 | succeeded |
| cg169-p65-d768-65x4grqh0-u128-a | adapter2 | R22 | M | D02 | d768 | ctx65k | F230 | K107/14897 | succeeded |
| cg169-p65-d768-65x4grqh128-u128-a | adapter2 | R22 | M | D02 | d768 | ctx65k | F231 | K107/14897 | succeeded |
| cg169-p65-d768-65x4grqh32-u128-a | adapter2 | R22 | M | D02 | d768 | ctx65k | F232 | K107/14897 | succeeded |
| cg169-p65-d768-65x4grqh512-u128-a | adapter2 | R22 | M | D02 | d768 | ctx65k | F233 | K107/14897 | succeeded |
| cg169-p65-d768-65x4grql128-u128-a | adapter2 | R22 | M | D02 | d768 | ctx65k | F234 | K107/14897 | succeeded |
| cg169-p65-d768-65x4grql32-u128-a | adapter2 | R22 | M | D02 | d768 | ctx65k | F235 | K107/14897 | succeeded |
| cg169-p65-d768-65x4grql512-u128-a | adapter2 | R22 | M | D02 | d768 | ctx65k | F236 | K107/14897 | succeeded |
| cg169-p65-d768-65x4grqs0-u128-a | adapter2 | R22 | M | D02 | d768 | ctx65k | F237 | K107/14897 | succeeded |
| cg169-p65-d768-65x4grqs128-u128-a | adapter2 | R22 | M | D02 | d768 | ctx65k | F238 | K107/14897 | succeeded |
| cg169-p65-d768-65x4grqs32-u128-a | adapter2 | R22 | M | D02 | d768 | ctx65k | F239 | K107/14897 | succeeded |
| cg169-p65-d768-65x4grqs512-u128-a | adapter2 | R22 | M | D02 | d768 | ctx65k | F240 | K107/14897 | succeeded |
| cg169-p65-d768-65x4grum-u128-a | eval13 | R22 | M | D02 | d768 | ctx65k | F241 | K107/14897 | succeeded |
| cg169-p65-d768-65x4grup-u128-a | eval13 | R22 | M | D02 | d768 | ctx65k | F242 | K107/14897 | succeeded |
| cg169-p65-d768-65x4grzh0-u128-a | adapter3 | R22 | M | D02 | d768 | ctx65k | F230 | K107/14897 | succeeded |
| cg169-p65-d768-65x4grzh128-u128-a | adapter3 | R22 | M | D02 | d768 | ctx65k | F231 | K107/14897 | succeeded |
| cg169-p65-d768-65x4grzh32-u128-a | adapter3 | R22 | M | D02 | d768 | ctx65k | F232 | K107/14897 | succeeded |
| cg169-p65-d768-65x4grzh512-u128-a | adapter3 | R22 | M | D02 | d768 | ctx65k | F233 | K107/14897 | succeeded |
| cg169-p65-d768-65x4grzl128-u128-a | adapter3 | R22 | M | D02 | d768 | ctx65k | F234 | K107/14897 | succeeded |
| cg169-p65-d768-65x4grzl32-u128-a | adapter3 | R22 | M | D02 | d768 | ctx65k | F235 | K107/14897 | succeeded |
| cg169-p65-d768-65x4grzl512-u128-a | adapter3 | R22 | M | D02 | d768 | ctx65k | F236 | K107/14897 | succeeded |
| cg169-p65-d768-65x4grzs0-u128-a | adapter3 | R22 | M | D02 | d768 | ctx65k | F237 | K107/14897 | succeeded |
| cg169-p65-d768-65x4grzs128-u128-a | adapter3 | R22 | M | D02 | d768 | ctx65k | F238 | K107/14897 | succeeded |
| cg169-p65-d768-65x4grzs32-u128-a | adapter3 | R22 | M | D02 | d768 | ctx65k | F239 | K107/14897 | succeeded |
| cg169-p65-d768-65x4grzs512-u128-a | adapter3 | R22 | M | D02 | d768 | ctx65k | F240 | K107/14897 | succeeded |
| cg169-p65-d768-65x4gs-u128-a | eval11 | R22 | M | D02 | d768 | ctx65k | F278 | K114/14897 | succeeded |
| cg169-p65-d768-65x4gs-u384-a | eval11 | R22 | M | D02 | d768 | ctx65k | F278 | K114/15153 | succeeded |
| cg169-p65-d768-65x4gsr-u128-a | eval11 | R22 | M | D02 | d768 | ctx65k | F227 | K114/14897 | succeeded |
| cg169-p65-d768-65x4gsr-u384-a | eval11 | R22 | M | D02 | d768 | ctx65k | F227 | K114/15153 | succeeded |
| cg169-p65-d768-65x4gt-u128-a | eval11 | R22 | M | D02 | d768 | ctx65k | F278 | K111/14897 | succeeded |
| cg169-p65-d768-65x4gt-u32-a | eval11 | R22 | M | D02 | d768 | ctx65k | F278 | K111/14801 | succeeded |
| cg169-p65-d768-65x4gt-u64-a | eval11 | R22 | M | D02 | d768 | ctx65k | F278 | K111/14833 | succeeded |
| cg169-p65-d768-65x4gt-u8-a | eval11 | R22 | M | D02 | d768 | ctx65k | F278 | K111/14777 | succeeded |
| cg169-p65-d768-65x4gw-u128-a | eval11 | R22 | M | D02 | d768 | ctx65k | F278 | K110/14897 | succeeded |
| cg169-p65-d768-65x4gw-u32-a | eval11 | R22 | M | D02 | d768 | ctx65k | F278 | K110/14801 | succeeded |
| cg169-p65-d768-65x4gw-u64-a | eval11 | R22 | M | D02 | d768 | ctx65k | F278 | K110/14833 | succeeded |
| cg169-p65-d768-65x4gw-u8-a | eval11 | R22 | M | D02 | d768 | ctx65k | F278 | K110/14777 | succeeded |
| cg169-p65-d768-65x4gwr-u128-a | eval11 | R22 | M | D02 | d768 | ctx65k | F283 | K110/14897 | succeeded |
| cg169-p65-d768-65x4h-u128-a | eval11 | R22 | M | D02 | d768 | ctx65k | F285 | K116/11804 | succeeded |
| cg169-p65-d768-65x4h-u256-a | eval11 | R22 | M | D02 | d768 | ctx65k | F285 | K116/11932 | succeeded |
| cg169-p65-d768-65x4h-u32-a | eval11 | R22 | M | D02 | d768 | ctx65k | F285 | K116/11708 | succeeded |
| cg169-p65-d768-65x4h-u512-a | eval11 | R22 | M | D02 | d768 | ctx65k | F285 | K116/12188 | succeeded |
| cg169-p65-d768-65x4h-u64-a | eval11 | R22 | M | D02 | d768 | ctx65k | F285 | K116/11740 | succeeded |
| cg169-p65-d768-65x4h-u8-a | eval11 | R22 | M | D02 | d768 | ctx65k | F285 | K116/11684 | succeeded |
| cg169-p65-d768-65x4l2025-u256-a | eval11 | R22 | M | D02 | d768 | ctx65k | F250 | K113/15025 | succeeded |
| cg169-p65-d768-65x4r-u256-a | eval11 | R22 | M | D02 | d768 | ctx65k | F227 | K113/15025 | succeeded |
| cg169-p65-d768-65x4s-u128-a | eval11 | R22 | M | D02 | d768 | ctx65k | F275 | K112/14897 | succeeded |
| cg169-p65-d768-65x4s-u384-a | eval11 | R22 | M | D02 | d768 | ctx65k | F275 | K112/15153 | succeeded |
| cg169-pa65-d1024-65x16gr-u1024-a | eval11 | R22 | M | D03 | d1024 | ctx65k | F207 | K11/40536 | succeeded |
| cg169-pa65-d1024-65x16gr-u256-a | eval11 | R22 | M | D03 | d1024 | ctx65k | F207 | K11/39768 | succeeded |
| cg169-pa65-d1024-65x16gsr-u1024-a | eval11 | R22 | M | D03 | d1024 | ctx65k | F207 | K10/40536 | succeeded |
| cg169-pa65-d1024-65x16gsr-u1429-a | eval11 | R22 | M | D03 | d1024 | ctx65k | F207 | K17/40941 | succeeded |
| cg169-pa65-d1024-65x4-u1024-a | eval11 | R22 | M | D03 | d1024 | ctx65k | F258 | K23/40536 | succeeded |
| cg169-pa65-d1024-65x4-u256-a | eval11 | R22 | M | D03 | d1024 | ctx65k | F258 | K23/39768 | succeeded |
| cg169-pa65-d1024-65x4gr-u256-a | eval11 | R22 | M | D03 | d1024 | ctx65k | F207 | K24/39768 | succeeded |
| cg169-pa65-d1024-65x4s-u1024-a | eval11 | R22 | M | D03 | d1024 | ctx65k | F258 | K21/40536 | succeeded |
| cg169-pa65-d1024-65x4s-u1429-a | eval11 | R22 | M | D03 | d1024 | ctx65k | F258 | K28/40941 | succeeded |
| cg169-pa65-d2048-16x4-u2048-a0-a | eval11 | R14 | M | D03 | d2048 | ctx16k | F258 | K43/222836 | succeeded |
| cg169-pa65-d2048-16x4-u2048-a20-a | eval11 | R14 | M | D03 | d2048 | ctx16k | F46 | K43/222836 | succeeded |
| cg169-pa65-d2048-65x16-u512-a | eval11 | R14 | M | D03 | d2048 | ctx65k | F258 | K46/223348 | succeeded |
| cg169-pa65-d2048-65x16gr-u1024-a | eval11 | R14 | M | D03 | d2048 | ctx65k | F207 | K45/223860 | succeeded |
| cg169-pa65-d2048-65x16gr-u2048-a | eval11 | R14 | M | D03 | d2048 | ctx65k | F207 | K45/224884 | succeeded |
| cg169-pa65-d2048-65x16gr-u512-a | eval11 | R14 | M | D03 | d2048 | ctx65k | F207 | K47/223348 | succeeded |
| cg169-pa65-d2048-65x4-u128-a | eval11 | R14 | M | D03 | d2048 | ctx65k | F258 | K49/222964 | succeeded |
| cg169-pa65-d2048-65x4-u512-a | eval11 | R14 | M | D03 | d2048 | ctx65k | F258 | K49/223348 | succeeded |
| cg169-pa65-d2048-65x4gr-u512-a | eval11 | R14 | M | D03 | d2048 | ctx65k | F207 | K50/223348 | succeeded |
| cg169-pa65-d768-65x4-u128-a | eval11 | R22 | M | D03 | d768 | ctx65k | F258 | K105/14897 | succeeded |
| cg169-pa65-d768-65x4e-u128-a | eval11 | R22 | M | D03 | d768 | ctx65k | F207 | K106/14897 | succeeded |
| cg169-pa65-d768-65x4gr-u128-a | eval11 | R22 | M | D03 | d768 | ctx65k | F207 | K107/14897 | succeeded |
| cg169-project262-q2b-tok | eval19 | R23 | M | D16 | 2B | qwen | F286 | – | succeeded |
| cg169-project65-q2b-tok | eval19 | R23 | M | D17 | 2B | qwen | F288 | – | succeeded |
| cg169-r16-d1536-16-a | eval9 | R18 | C | D20 | d1536 | ctx16k | – | – | succeeded |
| cg169-r16-d1536-262-a | eval9 | R18 | C | D20 | d1536 | ctx262k | – | – | succeeded |
| cg169-r16-d1536-4-a | eval9 | R18 | C | D20 | d1536 | ctx4k | – | – | succeeded |
| cg169-r16-d1536-65-a | eval9 | R18 | C | D20 | d1536 | ctx65k | – | – | succeeded |
| cg169-r16-q08-a | eval9 | R23 | C | D20 | 0.8B | qwen | – | – | succeeded |
| cg169-r16-q2b-a | eval9 | R23 | C | D20 | 2B | qwen | – | – | succeeded |
| cg169-r65-d1024-65x16gr-u1024-a | eval11 | R22 | M | D19 | d1024 | ctx65k | F202 | K11/40536 | succeeded |
| cg169-r65-d1024-65x16gr-u128-a | eval11 | R22 | M | D19 | d1024 | ctx65k | F202 | K14/39640 | succeeded |
| cg169-r65-d1024-65x16gr-u256-a | eval11 | R22 | M | D19 | d1024 | ctx65k | F202 | K11/39768 | succeeded |
| cg169-r65-d1024-65x16gr-u512-a | eval11 | R22 | M | D19 | d1024 | ctx65k | F202 | K11/40024 | succeeded |
| cg169-r65-d1536-16-a | eval9 | R18 | C | D21 | d1536 | ctx16k | – | – | succeeded |
| cg169-r65-d1536-16l200-a | eval9 | R18 | C | D21 | d1536 | ctx16k | F48 | – | succeeded |
| cg169-r65-d1536-262-a | eval9 | R18 | C | D21 | d1536 | ctx262k | – | – | succeeded |
| cg169-r65-d1536-65-a | eval9 | R18 | C | D21 | d1536 | ctx65k | – | – | succeeded |
| cg169-r65-d2048-65x16gd4k-u1024-a | eval11 | R14 | M | D19 | d2048 | ctx65k | F189 | K44/221812 | succeeded |
| cg169-r65-d2048-65x16gd4k-u128-a | eval11 | R14 | M | D19 | d2048 | ctx65k | F189 | K44/220916 | succeeded |
| cg169-r65-d2048-65x16gd4k-u2048-a | eval11 | R14 | M | D19 | d2048 | ctx65k | F189 | K44/222836 | succeeded |
| cg169-r65-d2048-65x16gd4k-u256-a | eval11 | R14 | M | D19 | d2048 | ctx65k | F189 | K44/221044 | succeeded |
| cg169-r65-d2048-65x16gd4k-u512-a | eval11 | R14 | M | D19 | d2048 | ctx65k | F189 | K44/221300 | succeeded |
| cg169-r65-d2048-65x16gr-u1024-a | eval11 | R14 | M | D19 | d2048 | ctx65k | F202 | K45/223860 | succeeded |
| cg169-r65-d2048-65x16gr-u128-a | eval11 | R14 | M | D19 | d2048 | ctx65k | F202 | K47/222964 | succeeded |
| cg169-r65-d2048-65x16gr-u2048-a | eval11 | R14 | M | D19 | d2048 | ctx65k | F202 | K45/224884 | succeeded |
| cg169-r65-d2048-65x16gr-u256-a | eval11 | R14 | M | D19 | d2048 | ctx65k | F202 | K47/223092 | succeeded |
| cg169-r65-d2048-65x16gr-u512-a | eval11 | R14 | M | D19 | d2048 | ctx65k | F202 | K47/223348 | succeeded |
| cg169-r65-d2048-65x4-u512-a | eval11 | R14 | M | D19 | d2048 | ctx65k | – | K49/223348 | succeeded |
| cg169-r65-d768-65x16gr-u128-a | eval11 | R22 | M | D19 | d768 | ctx65k | F202 | K90/14897 | succeeded |
| cg169-r65-d768-65x16gr-u256-a | eval11 | R22 | M | D19 | d768 | ctx65k | F202 | K99/15025 | succeeded |
| cg169-r65-d768-65x16gr-u512-a | eval11 | R22 | M | D19 | d768 | ctx65k | F202 | K102/15281 | succeeded |
| cg169-r65-q08-a | eval9 | R23 | C | D21 | 0.8B | qwen | – | – | succeeded |
| cg169-r65-q2b-a | eval9 | R23 | C | D21 | 2B | qwen | – | – | succeeded |
| cg169-r65-q2b-repl | eval11 | R23 | M | D19 | 2B | qwen | – | – | succeeded |
| cg169-rb262-d1024-262-a | eval11 | R22 | M | D18 | d1024 | ctx262k | – | – | succeeded |
| cg169-rb262-d1024-262x4-u254-a | eval11 | R22 | M | D18 | d1024 | ctx262k | – | K06/41195 | succeeded |
| cg169-rb262-d1024-65-a | eval11 | R18 | M | D18 | d1024 | ctx65k | – | – | succeeded |
| cg169-rb262-d1024-65pub-a | eval11 | R22 | M | D18 | d1024 | ctx65k | F251 | – | succeeded |
| cg169-rb262-d1536-262-a | eval11 | R18 | M | D18 | d1536 | ctx262k | – | – | succeeded |
| cg169-rb262-d1536-262x4-u128-a | eval11 | R18 | M | D18 | d1536 | ctx262k | – | K35/121759 | succeeded |
| cg169-rb262-d1536-262x4-u256-a | eval11 | R18 | M | D18 | d1536 | ctx262k | – | K35/121887 | succeeded |
| cg169-rb262-d1536-262x4-u754-a | eval11 | R18 | M | D18 | d1536 | ctx262k | – | K35/122385 | running |
| cg169-rb262-d1536-65-a | eval11 | R18 | M | D18 | d1536 | ctx65k | – | – | succeeded |
| cg169-rb262-d1536-65pub-a | eval11 | R18 | M | D18 | d1536 | ctx65k | F251 | – | succeeded |
| cg169-rb262-d2048-65ih-a | eval11 | R14 | M | D18 | d2048 | ctx262k | F189 | K45/224884 | succeeded |
| cg169-rb262-d2048-65pub-a | eval11 | R14 | M | D18 | d2048 | ctx262k | F251 | K45/224884 | succeeded |
| cg169-rb262-d768-262-a | eval11 | R22 | M | D18 | d768 | ctx262k | – | – | succeeded |
| cg169-rb262-d768-262x4-u95-a | eval11 | R22 | M | D18 | d768 | ctx262k | – | K81/15398 | succeeded |
| cg169-rb262-d768-65-a | eval11 | R18 | M | D18 | d768 | ctx65k | – | – | succeeded |
| cg169-rb262-d768-65pub-a | eval11 | R22 | M | D18 | d768 | ctx65k | F251 | – | succeeded |
| cg169-rb262-q2b-a | eval11 | R23 | M | D18 | 2B | qwen | – | – | succeeded |
| cg169-rb262-q2b-tok | eval19 | R23 | M | D18 | 2B | qwen | F264 | – | succeeded |
| cg169-rb262-q35-a | eval19 | R12 | M | D18 | 35B-A3B | qwen | F09 | – | succeeded |
| cg169-rv65-d1024-65x16gr-u512-a | eval15 | R22 | U | D02 | d1024 | ctx65k | F215 | K11/40024 | succeeded |
| cg169-rv65-d2048-65x16gr-u512-a | eval15 | R14 | L | D02 | d2048 | ctx65k | F215 | K47/223348 | succeeded |
| cg169-rv65-d768-65x16gr-u512-a | eval15 | R22 | L | D02 | d768 | ctx65k | F215 | K102/15281 | succeeded |
| cg169-rvh65-d2048-65x16gr-u512-a | eval15 | R14 | U | D10 | d2048 | ctx65k | F209 | K47/223348 | succeeded |
| cg169-rvp65-d2048-65x16gr-u512-a | eval15 | R14 | U | D15 | d2048 | ctx65k | F243 | K47/223348 | succeeded |
| cg169-s16-d1024-16x1-u128-a | eval8 | R22 | M | D22 | d1024 | ctx16k | F20 | K01/30680 | succeeded |
| cg169-s16-d1024-16x1-u256-a | eval8 | R22 | M | D22 | d1024 | ctx16k | F20 | K01/30808 | succeeded |
| cg169-s16-d1024-16x1-u32-a | eval8 | R22 | M | D22 | d1024 | ctx16k | F20 | K01/30584 | succeeded |
| cg169-s16-d1024-16x1-u8-a | eval8 | R22 | M | D22 | d1024 | ctx16k | F20 | K01/30560 | succeeded |
| cg169-s16-d1024-16x16-u128-a | eval8 | R22 | M | D22 | d1024 | ctx16k | F20 | K02/30680 | succeeded |
| cg169-s16-d1024-16x16-u256-a | eval8 | R22 | M | D22 | d1024 | ctx16k | F20 | K02/30808 | succeeded |
| cg169-s16-d1024-16x16-u32-a | eval8 | R22 | M | D22 | d1024 | ctx16k | F20 | K02/30584 | succeeded |
| cg169-s16-d1024-16x16-u8-a | eval8 | R22 | M | D22 | d1024 | ctx16k | F20 | K02/30560 | succeeded |
| cg169-s16-d1024-4q148-a | eval8 | R18 | M | D22 | d1024 | ctx4k | F22 | – | succeeded |
| cg169-s16-d1536-16-a | eval8 | R18 | M | D22 | d1536 | ctx16k | F19 | – | succeeded |
| cg169-s16-d1536-16x1-u128-a | eval8 | R18 | M | D22 | d1536 | ctx16k | F20 | K32/90895 | succeeded |
| cg169-s16-d1536-16x1-u256-a | eval8 | R18 | M | D22 | d1536 | ctx16k | F20 | K32/91023 | succeeded |
| cg169-s16-d1536-16x1-u32-a | eval8 | R18 | M | D22 | d1536 | ctx16k | F20 | K32/90799 | succeeded |
| cg169-s16-d1536-16x1-u8-a | eval8 | R18 | M | D22 | d1536 | ctx16k | F20 | K32/90775 | succeeded |
| cg169-s16-d1536-16x16-u128-a | eval8 | R18 | M | D22 | d1536 | ctx16k | F20 | K33/90895 | succeeded |
| cg169-s16-d1536-16x16-u256-a | eval8 | R18 | M | D22 | d1536 | ctx16k | F20 | K33/91023 | succeeded |
| cg169-s16-d1536-16x16-u32-a | eval8 | R18 | M | D22 | d1536 | ctx16k | F20 | K33/90799 | succeeded |
| cg169-s16-d1536-16x16-u8-a | eval8 | R18 | M | D22 | d1536 | ctx16k | F20 | K33/90775 | succeeded |
| cg169-s16-d1536-4-a | eval8 | R18 | M | D22 | d1536 | ctx4k | F19 | – | succeeded |
| cg169-s16-d1536-4q148-a | eval8 | R18 | M | D22 | d1536 | ctx4k | F22 | – | succeeded |
| cg169-s16-d1536-65-a | eval8 | R18 | M | D22 | d1536 | ctx65k | F19 | – | succeeded |
| cg169-s16-d2048-16x1-u128-a | eval8 | R14 | M | D22 | d2048 | ctx16k | F19 | K40/220916 | succeeded |
| cg169-s16-d2048-16x1-u256-a | eval8 | R14 | M | D22 | d2048 | ctx16k | F19 | K40/221044 | succeeded |
| cg169-s16-d2048-16x1-u32-a | eval8 | R14 | M | D22 | d2048 | ctx16k | F19 | K40/220820 | succeeded |
| cg169-s16-d2048-16x1-u8-a | eval8 | R14 | M | D22 | d2048 | ctx16k | F19 | K40/220796 | succeeded |
| cg169-s16-d2048-16x16-u128-a | eval8 | R14 | M | D22 | d2048 | ctx16k | F19 | K42/220916 | succeeded |
| cg169-s16-d2048-16x16-u256-a | eval8 | R14 | M | D22 | d2048 | ctx16k | F19 | K42/221044 | succeeded |
| cg169-s16-d2048-16x16-u32-a | eval8 | R14 | M | D22 | d2048 | ctx16k | F19 | K42/220820 | succeeded |
| cg169-s16-d2048-16x16-u8-a | eval8 | R14 | M | D22 | d2048 | ctx16k | F19 | K42/220796 | succeeded |
| cg169-s16-d2048-16x4-u2048-a | eval8 | R14 | M | D22 | d2048 | ctx16k | F19 | K43/222836 | succeeded |
| cg169-s16-d2048-16x4-u256-a | eval8 | R14 | M | D22 | d2048 | ctx16k | F19 | K43/221044 | succeeded |
| cg169-s16-d2048-16x4-u32-a | eval8 | R14 | M | D22 | d2048 | ctx16k | F19 | K43/220820 | succeeded |
| cg169-s16-d2048-4q148-a | eval8 | R14 | M | D22 | d2048 | ctx4k | F21 | – | succeeded |
| cg169-s16-d512-16x1-u128-a | eval8 | R22 | M | D22 | d512 | ctx16k | F19 | K51/4058 | succeeded |
| cg169-s16-d512-16x1-u256-a | eval8 | R22 | M | D22 | d512 | ctx16k | F19 | K51/4186 | succeeded |
| cg169-s16-d512-16x1-u32-a | eval8 | R22 | M | D22 | d512 | ctx16k | F19 | K51/3962 | succeeded |
| cg169-s16-d512-16x1-u8-a | eval8 | R22 | M | D22 | d512 | ctx16k | F19 | K51/3938 | succeeded |
| cg169-s16-d512-16x16-u128-a | eval8 | R22 | M | D22 | d512 | ctx16k | F19 | K54/4058 | succeeded |
| cg169-s16-d512-16x16-u256-a | eval8 | R22 | M | D22 | d512 | ctx16k | F19 | K54/4186 | succeeded |
| cg169-s16-d512-16x16-u32-a | eval8 | R22 | M | D22 | d512 | ctx16k | F19 | K54/3962 | succeeded |
| cg169-s16-d512-16x16-u8-a | eval8 | R22 | M | D22 | d512 | ctx16k | F19 | K54/3938 | succeeded |
| cg169-s16-d512-4q148-a | eval8 | R18 | M | D22 | d512 | ctx4k | F21 | – | succeeded |
| cg169-s16-d768-16x1-u128-a | eval8 | R22 | M | D22 | d768 | ctx16k | F19 | K75/11548 | succeeded |
| cg169-s16-d768-16x1-u256-a | eval8 | R22 | M | D22 | d768 | ctx16k | F19 | K75/11676 | succeeded |
| cg169-s16-d768-16x1-u32-a | eval8 | R22 | M | D22 | d768 | ctx16k | F19 | K75/11452 | succeeded |
| cg169-s16-d768-16x1-u8-a | eval8 | R22 | M | D22 | d768 | ctx16k | F19 | K75/11428 | succeeded |
| cg169-s16-d768-16x16-u128-a | eval8 | R22 | M | D22 | d768 | ctx16k | F19 | K76/11548 | succeeded |
| cg169-s16-d768-16x16-u256-a | eval8 | R22 | M | D22 | d768 | ctx16k | F19 | K76/11676 | succeeded |
| cg169-s16-d768-16x16-u32-a | eval8 | R22 | M | D22 | d768 | ctx16k | F19 | K76/11452 | succeeded |
| cg169-s16-d768-16x16-u8-a | eval8 | R22 | M | D22 | d768 | ctx16k | F19 | K76/11428 | succeeded |
| cg169-s16-d768-4q148-a | eval8 | R18 | M | D22 | d768 | ctx4k | F21 | – | succeeded |
| cg169-s16-q08-a | eval8 | R23 | M | D23 | 0.8B | qwen | F19 | – | succeeded |
| cg169-s16-q2b-a | eval8 | R23 | M | D23 | 2B | qwen | F19 | – | succeeded |
| cg169-s65-d1024-65x16gr-u1024-a | eval11 | R22 | M | D24 | d1024 | ctx65k | F205 | K11/40536 | succeeded |
| cg169-s65-d1024-65x16gr-u256-a | eval11 | R22 | M | D24 | d1024 | ctx65k | F205 | K11/39768 | succeeded |
| cg169-s65-d1024-65x16gsr-u1024-a | eval11 | R22 | M | D24 | d1024 | ctx65k | F205 | K10/40536 | succeeded |
| cg169-s65-d1024-65x16gsr-u1429-a | eval11 | R22 | M | D24 | d1024 | ctx65k | F205 | K17/40941 | succeeded |
| cg169-s65-d1024-65x4-u1024-a | eval11 | R22 | M | D24 | d1024 | ctx65k | F23 | K23/40536 | succeeded |
| cg169-s65-d1024-65x4-u256-a | eval11 | R22 | M | D24 | d1024 | ctx65k | F23 | K23/39768 | succeeded |
| cg169-s65-d1024-65x4gr-u256-a | eval11 | R22 | M | D24 | d1024 | ctx65k | F205 | K24/39768 | succeeded |
| cg169-s65-d1024-65x4s-u1024-a | eval11 | R22 | M | D24 | d1024 | ctx65k | F23 | K21/40536 | succeeded |
| cg169-s65-d1024-65x4s-u1429-a | eval11 | R22 | M | D24 | d1024 | ctx65k | F23 | K28/40941 | succeeded |
| cg169-s65-d1536-16-a | eval11 | R18 | M | D24 | d1536 | ctx16k | F23 | – | succeeded |
| cg169-s65-d1536-16f16384a200-a | eval11 | R18 | M | D24 | d1536 | ctx16k | F45 | – | succeeded |
| cg169-s65-d1536-65-a | eval11 | R18 | M | D24 | d1536 | ctx65k | F23 | – | succeeded |
| cg169-s65-d2048-16x4-u2048-a0-a | eval11 | R14 | M | D24 | d2048 | ctx16k | F23 | K43/222836 | succeeded |
| cg169-s65-d2048-16x4-u2048-a20-a | eval11 | R14 | M | D24 | d2048 | ctx16k | F45 | K43/222836 | succeeded |
| cg169-s65-d2048-65x16gr-u1024-a | eval11 | R14 | M | D24 | d2048 | ctx65k | F205 | K45/223860 | succeeded |
| cg169-s65-d2048-65x16gr-u2048-a | eval11 | R14 | M | D24 | d2048 | ctx65k | F205 | K45/224884 | succeeded |
| cg169-s65-d2048-65x16gr-u512-a | eval11 | R14 | M | D24 | d2048 | ctx65k | F205 | K47/223348 | succeeded |
| cg169-s65-d2048-65x4-u128-a | eval11 | R14 | M | D24 | d2048 | ctx65k | F23 | K49/222964 | succeeded |
| cg169-s65-d2048-65x4-u512-a | eval11 | R14 | M | D24 | d2048 | ctx65k | F23 | K49/223348 | succeeded |
| cg169-s65-d768-65x4-u128-a | eval11 | R22 | M | D24 | d768 | ctx65k | F23 | K105/14897 | succeeded |
| cg169-s65-d768-65x4e-u128-a | eval11 | R22 | M | D24 | d768 | ctx65k | F205 | K106/14897 | succeeded |
| cg169-s65-d768-65x4g-u128-a | eval11 | R22 | M | D24 | d768 | ctx65k | F191 | K107/14897 | succeeded |
| cg169-s65-d768-65x4gr-u128-a | eval11 | R22 | M | D24 | d768 | ctx65k | F205 | K107/14897 | succeeded |
| cg169-s65-q2b-a | eval11 | R23 | M | D25 | 2B | qwen | F23 | – | succeeded |
| cg169-t16-d1024-16x16-u256-a | eval10 | R22 | M | D01 | d1024 | ctx16k | F292 | K02/30808 | succeeded |
| cg169-t16-d2048-16x1-u256-a | eval10 | R14 | M | D01 | d2048 | ctx16k | F291 | K40/221044 | succeeded |
| cg169-t16-d512-16x16-u256-a | eval10 | R22 | M | D01 | d512 | ctx16k | F291 | K54/4186 | succeeded |
| cg169-t16-q2b-a | eval10 | R23 | M | D01 | 2B | qwen | F291 | – | succeeded |
| cg169-t16-q35-a | eval10 | R11 | M | D01 | 35B-A3B | qwen | F11 | – | succeeded |
| cg169-th65-d1024-65x16gr-u1024-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F211 | K11/40536 | succeeded |
| cg169-th65-d1024-65x16gsr-u1024-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F211 | K10/40536 | succeeded |
| cg169-th65-d1024-65x4-u1024-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F265 | K23/40536 | succeeded |
| cg169-th65-d1024-65x4s-u1024-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F265 | K21/40536 | succeeded |
