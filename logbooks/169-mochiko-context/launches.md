# Mochiko context launch manifest

This index covers 1884 of 1884 scripted attempts. Monitoring states through 2026-12-24 02:14 UTC include 18 failed, 20 killed, 6 running, 1840 succeeded. Each job ID identifies a separate launch, including failed attempts and retries. The machine columns describe requested capacity. A coordinator can fail before its workers start.

## Replay conventions

Use the source commit in the marin-community/marin-logbooks repository and its locked workspace dependencies. The following templates reproduce the worker or coordinator arguments. Substitute the table values and the flags identified by F. A dash omits the corresponding argument.

```text
N  python -m logbooks.169-mochiko-context.natural_rows --out A/ID.npz FLAGS --corpus (the seven P panels)
H  python -m logbooks.169-mochiko-context.slot_plan --size SIZE --out A/ID.npz FLAGS --corpus (the seven P panels)
I  python -m logbooks.169-mochiko-context.intact_audit --size SIZE FLAGS --corpus (the seven P panels)
B  python -m logbooks.169-mochiko-context.residual_bias (use M arguments, paired frequency corrections)
V  python -m logbooks.169-mochiko-context.residual_audit (use M arguments, projection and causal checks)
D  python -m logbooks.169-mochiko-context.conditional_bias (use M arguments, conditional corrections)
ML python -m logbooks.169-mochiko-context.prompt_mlp (use M arguments, fit one final shared MLP step per prompt and view)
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
BT python -m logbooks.169-mochiko-context.sparse_bonus train --size SIZE --checkpoint K/STEP --rows A/rows-s170-512-a.npz --sha256 b90923354d7b793bf12d8612bf41c593a73b369c7d996c7da2c5fe062dfd9502 --exclude crossbooks65-fd4e86c8.jsonl.gz project65-e8f4b56a.jsonl.gz --out A/JOB.npz FLAGS
CT as BT with logbooks.169-mochiko-context.calibrated_bonus
JT as BT with logbooks.169-mochiko-context.joint_cache
JS as BS with logbooks.169-mochiko-context.joint_cache (produces JOB-{native,joint,constant,semantic,lexical,rotated}.jsonl)
CS as BS with logbooks.169-mochiko-context.calibrated_bonus (produces JOB-{native,control,contrast,calibrated,calibrated_control}.jsonl)
BS python -m logbooks.169-mochiko-context.sparse_bonus score --corpus PANEL --out JOB FLAGS (head under A, produces JOB-{native,learned,constant,placebo}.jsonl)
GS python -m logbooks.169-mochiko-context.fit_global score (use M arguments with --adapter under A for a learned correction)
F  python -m logbooks.169-mochiko-context.fit_adapter --size SIZE --checkpoint K/STEP --rows A/rows-s170-512-a.npz --sha256 b90923354d7b793bf12d8612bf41c593a73b369c7d996c7da2c5fe062dfd9502 --out A/JOB FLAGS
T  python -m logbooks.169-mochiko-context.train --version 2026.12.23 --size SIZE FLAGS --run
P  python -m logbooks.169-mochiko-context.pool_audit --size SIZE FLAGS --corpus 16k-2ed8f9a0.jsonl.gz 65k-0e41b287.jsonl.gz holdout16k-c9e353ec.jsonl.gz holdout65k-11bd92f4.jsonl.gz agent65k-78e9d7bf.jsonl.gz package16k-0e319815.jsonl.gz package65k-a0a5bc20.jsonl.gz
A  python -m logbooks.169-mochiko-context.train --version 2026.12.23 --size SIZE FLAGS
G  python -m logbooks.169-mochiko-context.agent_score --corpus PANEL --size SIZE --stage STAGE --out JOB.jsonl FLAGS
M  python -m logbooks.169-mochiko-context.measure --corpus PANEL --size SIZE --stage STAGE --out JOB.jsonl FLAGS
TM python -m logbooks.169-mochiko-context.temporal_mean (use M arguments, average the four absolute --steps from this checkpoint's run)
QB python -m logbooks.169-mochiko-context.bias_transplant (use M arguments with --donor-checkpoint)
Z  python -m logbooks.169-mochiko-context.interpolate (use M arguments, interpolate from the 65K parent, matched peer or earlier save)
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
| train28 | `d32f0c33220c3ccd126d27fca7bc723aa4d0b982` |
| train29 | `f3deac1856a401d6a80afd7c15ea7bfe01624dcc` |
| train30 | `90a3d19514bf85a39eb32d6c8b4e52eac8f19d7a` |
| train31 | `ad9aad9abbe33e8f079c4bbef069c0d75ab26788` |
| train32 | `064e5921879436e6b3ad66dc5f15bc58c88e9bd7` |
| train33 | `59eb12ccd707019ee7c68a6dc3c0a4722f9c32ac` |
| train34 | `c932ff3d473ce789bce31151ab098e2e2cd14625` |
| train35 | `cfebbe955244144b299aa9f268917fd5e74a5799` |
| train36 | `804865ea46e0034bd95abe8da8fcf1990cdf6db9` |
| train37 | `c9a0497420470f0ff1cbeb2a4ec3b1c7b9a013a5` |
| train38 | `98e5ae71dd6eb71ccec5fb283c90dab4d8ba5bb9` |
| train39 | `2075470cc1b3f3a2282947603bd569095e0044d3` |
| train4 | `6959018f849c207a1f74498c6dc6a5408fd4b092` |
| train40 | `0f3e8ac253acb4a1259a04a5ca1dac12215967d7` |
| train41 | `d7e0dc9996e11075946f7c85c2240ea993353fe5` |
| train42 | `5ef4d779bf6289e94abad3e00baf65199ffdff0d` |
| train43 | `cbe301cf13f82f20131794e3635f78e9ad3f26b9` |
| train44 | `da5f1bd5682c7fcaf00b736babf420871e1cb47e` |
| train45 | `4282fb5dfe3debefd9dc179a866d6be6b8431fdb` |
| train46 | `3a6c325e195d0e3ce1789d88b4f5049e48c874d6` |
| train47 | `d20af9f26608c2dd13714f94c7e94782b13f4e32` |
| train48 | `f8176c10fa740d554eef6d9c26c22bc2b2e32c1c` |
| train49 | `d5daec8bfc55831af8d29ee79ff8603c83fa8434` |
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
| D22 | `sp4crossbooks65-marin-be2e75dd.jsonl.gz` | `be2e75ddbaaa22382c3c88d66f0010f928e5a144cd17227807081aee26a9b6a3` |
| D23 | `sp4crossbooks65-qwen-b8843ead.jsonl.gz` | `b8843eadc688bc766d71f544efdbcfc3727077f8aab8c9605165ecf3e2e69dd5` |
| D24 | `sp4project65-marin-3781780b.jsonl.gz` | `3781780b9e766d6fbcdb01497e8508ed0237a5383500224178118b484a5758e9` |
| D25 | `sp4project65-qwen-63e394eb.jsonl.gz` | `63e394eb8000e857eefa1970807bf2f3b0a8cfad40530fef7f993530ce05c55a` |
| D26 | `swap16-marin-2d0c5308.jsonl.gz` | `2d0c53083644ee39f1bba60e36f6c4b4a3e1c33c171ea47fd65a095ce491721f` |
| D27 | `swap16-qwen-81fdb28f.jsonl.gz` | `81fdb28f4b6266fc154f43b2c931d227f0118a58abf942910e2f6c459682890a` |
| D28 | `swap65k-marin-1ca4df03.jsonl.gz` | `1ca4df033f3f2fa7bf8c3cc2c89bb9dec07130dd680b310eab0cca17a9db5501` |
| D29 | `swap65k-qwen-63dfaa2c.jsonl.gz` | `63dfaa2c6c8a5285d0f31cb268285ca2242c4b4ee187300767829299a7f40938` |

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
| R03 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 10800 | – |
| R04 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 12600 | – |
| R05 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 14400 | – |
| R06 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 14400 | `XLA_FLAGS='--xla_gpu_shard_autotuning=false --xla_gpu_disable_async_collectives=ALLCOLLECTIVES --xla_gpu_experimental_parallel_collective_overlap_limit=1'` |
| R07 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 14400 | `XLA_FLAGS='--xla_gpu_shard_autotuning=false --xla_gpu_enable_cublaslt=false'`<br>`CUDA_LAUNCH_BLOCKING=1` |
| R08 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 14400 | `XLA_FLAGS='--xla_gpu_shard_autotuning=false --xla_gpu_enable_latency_hiding_scheduler=false --xla_gpu_disable_async_collectives=ALLCOLLECTIVES'` |
| R09 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 14400 | `XLA_FLAGS=--xla_gpu_shard_autotuning=false` |
| R10 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 14400 | `XLA_FLAGS=--xla_gpu_shard_autotuning=false`<br>`CUDA_LAUNCH_BLOCKING=1` |
| R11 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 16000 | – |
| R12 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 24000 | – |
| R13 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 28800 | – |
| R14 | us-east-02a | cpu | 8 | 40GB | 40GB | none | 1800 | `JAX_PLATFORMS=cpu` |
| R15 | us-east-02a | gpu | 18 | 230GB | 210GB | H100x2 | 10800 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`TRITON_CACHE_DIR=/tmp/marin-triton-cache`<br>`TRITON_HOME=/tmp/cg-triton`<br>`uv pip install --target /tmp/cg-fla --no-deps accelerate==1.12.0 fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R16 | us-east-02a | gpu | 18 | 340GB | 210GB | H100x4 | 10800 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`TRITON_CACHE_DIR=/tmp/marin-triton-cache`<br>`TRITON_HOME=/tmp/cg-triton`<br>`uv pip install --target /tmp/cg-fla --no-deps accelerate==1.12.0 fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R17 | us-east-02a | gpu | 24 | 340GB | 128GB | H100x4 | 10800 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R18 | us-east-02a | gpu | 24 | 340GB | 128GB | H100x4 | 12600 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R19 | us-east-02a | gpu | 24 | 340GB | 128GB | H100x4 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R20 | us-east-02a | gpu | 24 | 340GB | 128GB | H100x4 | 9600 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R21 | us-east-02a | gpu | 8 | 100GB | 128GB | H100x1 | 8000 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R22 | us-east-02a | gpu | 8 | 104GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R23 | us-east-02a | gpu | 8 | 130GB | 128GB | H100x1 | 10800 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R24 | us-east-02a | gpu | 8 | 144GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R25 | us-east-02a | gpu | 8 | 152GB | 128GB | H100x1 | 12600 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R26 | us-east-02a | gpu | 8 | 154GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`TRITON_CACHE_DIR=/tmp/marin-triton-cache`<br>`TRITON_HOME=/tmp/cg-triton`<br>`uv pip install --target /tmp/cg-fla --no-deps fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R27 | us-east-02a | gpu | 8 | 170GB | 128GB | H100x1 | 10800 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R28 | us-east-02a | gpu | 8 | 180GB | 128GB | H100x1 | 12600 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R29 | us-east-02a | gpu | 8 | 180GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R30 | us-east-02a | gpu | 8 | 180GB | 128GB | H100x1 | 8000 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R31 | us-east-02a | gpu | 8 | 180GB | 128GB | H100x1 | 9600 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R32 | us-east-02a | gpu | 8 | 218GB | 128GB | H100x1 | 10800 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R33 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 12600 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R34 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 18000 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`TRITON_CACHE_DIR=/tmp/marin-triton-cache`<br>`TRITON_HOME=/tmp/cg-triton`<br>`uv pip install --target /tmp/cg-fla --no-deps fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R35 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R36 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`TRITON_CACHE_DIR=/tmp/marin-triton-cache`<br>`TRITON_HOME=/tmp/cg-triton`<br>`uv pip install --target /tmp/cg-fla --no-deps fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R37 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`uv pip install --target /tmp/cg-fla --no-deps fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R38 | us-east-08a | cpu | 4 | 14GB | 40GB | none | 14400 | `XLA_FLAGS='--xla_gpu_shard_autotuning=false --xla_gpu_disable_async_collectives=ALLCOLLECTIVES --xla_gpu_experimental_parallel_collective_overlap_limit=1'` |
| R39 | us-east-08a | cpu | 4 | 14GB | 40GB | none | 14400 | `XLA_FLAGS=--xla_gpu_shard_autotuning=false` |
| R40 | us-east-08a | cpu | 4 | 14GB | 40GB | none | 28800 | `XLA_FLAGS=--xla_gpu_shard_autotuning=false` |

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
| F23 | `--conditions swapped --sources book` |
| F24 | `--conditions swapped --sources book code` |
| F25 | `--conditions swapped --sources code` |
| F26 | `--continuous-cache --sources book code --conditions 4k 16k full` |
| F27 | `--donor-checkpoint ROOT/grug/cg169-d1024-65k-x16-128-direct4k-growing-frozenqb-d1c8cc99/2026.12.23/checkpoints/step-30680 --qk 1.48 --log-scale 16384 .20 1 --sources book code --conditions 4k 8k 16k 32k full --token-losses` |
| F28 | `--donor-checkpoint ROOT/grug/cg169-d1024-65k-x16-768-direct4k-growing-c986e1cf/2026.12.23/checkpoints/step-30680 --qk 1.48 --log-scale 16384 .20 1 --sources book code --conditions 4k 8k 16k 32k full --token-losses` |
| F29 | `--donor-checkpoint ROOT/grug/cg169-d768-65k-x16-128-direct4k-growing-frozenqb-9a2b82ff/2026.12.23/checkpoints/step-11548 --qk 1.48 --log-scale 16384 .20 1 --sources book code --conditions 4k 8k 16k 32k full --token-losses` |
| F30 | `--donor-checkpoint ROOT/grug/cg169-d768-65k-x16-768-direct4k-growing-f72c2318/2026.12.23/checkpoints/step-11548 --qk 1.48 --log-scale 16384 .20 1 --sources book code --conditions 4k 8k 16k 32k full --token-losses` |
| F31 | `--fraction 0.25 --scope all` |
| F32 | `--fraction 0.5 --scope all` |
| F33 | `--fraction 0.75 --scope all` |
| F34 | `--fraction 0.75 --scope all --qk 1.66 --log-scale 32768 0.10 1` |
| F35 | `--fraction 0.75 --scope all --qk 1.66 --log-scale 65536 .20 1` |
| F36 | `--fraction 0.75 --scope all --qk 1.66 --log-scale 65536 0.10 1` |
| F37 | `--fraction 0.75 --scope all --qk 1.66 --log-scale 65536 0.15 1` |
| F38 | `--fraction 0.75 --scope all --qk 1.66 --log-scale 65536 0.20 1` |
| F39 | `--fraction 1 --scope attention` |
| F40 | `--head cg169-sb-fit-d2048-4-u512-a.npz --sha256 d50c4132d34548d98f41a607e230bfec4d9503246f9eeeadb6ed43443a0ee03b --policy --sources book code --conditions 4k 16k 32k full --batch-tokens 16384` |
| F41 | `--head cg169-sb-fit-d2048-4-u512-cal.npz --sha256 38b7dc2c0f3481058bf626fa0ed6a214d0d930edef4dbedb043f6b0221f62c72 --policy --sources book --conditions 4k 16k 32k full --batch-tokens 16384` |
| F42 | `--head cg169-sb-fit-d2048-4-u512-cal.npz --sha256 38b7dc2c0f3481058bf626fa0ed6a214d0d930edef4dbedb043f6b0221f62c72 --policy --sources book code --conditions 4k 16k 32k full --batch-tokens 16384` |
| F43 | `--head cg169-sb-fit-d2048-4-u512-cal.npz --sha256 38b7dc2c0f3481058bf626fa0ed6a214d0d930edef4dbedb043f6b0221f62c72 --policy --sources code --conditions 4k 16k 32k full --batch-tokens 16384` |
| F44 | `--head cg169-sb-fit-d2048-4-u512-knn.npz --sha256 7fcf0cde73037ce59bc9873aa5905f5873ff88908c5347408b054b0a0e8e6d51 --policy --sources book --conditions 4k 16k 32k full --batch-tokens 16384` |
| F45 | `--head cg169-sb-fit-d2048-4-u512-knn.npz --sha256 7fcf0cde73037ce59bc9873aa5905f5873ff88908c5347408b054b0a0e8e6d51 --policy --sources book code --conditions 4k 16k 32k full --batch-tokens 16384` |
| F46 | `--head cg169-sb-fit-d2048-4-u512-knn.npz --sha256 7fcf0cde73037ce59bc9873aa5905f5873ff88908c5347408b054b0a0e8e6d51 --policy --sources code --conditions 4k 16k 32k full --batch-tokens 16384` |
| F47 | `--head cg169-sb-fit-d768-16gd4k-u128-a.npz --sha256 5e485681b9d6e9625cb2e344a97f3ef63d6860834af21c461b68f2edee99c533 --policy --sources book --conditions 4k 16k 32k full --batch-tokens 16384` |
| F48 | `--head cg169-sb-fit-d768-16gd4k-u128-a.npz --sha256 5e485681b9d6e9625cb2e344a97f3ef63d6860834af21c461b68f2edee99c533 --policy --sources book agent --conditions 4k 16k 32k full --batch-tokens 16384` |
| F49 | `--head cg169-sb-fit-d768-16gd4k-u128-a.npz --sha256 5e485681b9d6e9625cb2e344a97f3ef63d6860834af21c461b68f2edee99c533 --policy --sources book code --conditions 4k 16k 32k full --batch-tokens 16384` |
| F50 | `--head cg169-sb-fit-d768-16gd4k-u128-a.npz --sha256 5e485681b9d6e9625cb2e344a97f3ef63d6860834af21c461b68f2edee99c533 --policy --sources code --conditions 4k 16k 32k full --batch-tokens 16384` |
| F51 | `--head cg169-sb-fit-d768-16gd4k-u128-cal.npz --sha256 e70425d094ef52842075967578a2bee2966b3c8e4e419762a7df45f012a2c260 --policy --sources book --conditions 4k 16k 32k full --batch-tokens 16384` |
| F52 | `--head cg169-sb-fit-d768-16gd4k-u128-cal.npz --sha256 e70425d094ef52842075967578a2bee2966b3c8e4e419762a7df45f012a2c260 --policy --sources book agent --conditions 4k 16k 32k full --batch-tokens 16384` |
| F53 | `--head cg169-sb-fit-d768-16gd4k-u128-cal.npz --sha256 e70425d094ef52842075967578a2bee2966b3c8e4e419762a7df45f012a2c260 --policy --sources book code --conditions 4k 16k 32k full --batch-tokens 16384` |
| F54 | `--head cg169-sb-fit-d768-16gd4k-u128-cal.npz --sha256 e70425d094ef52842075967578a2bee2966b3c8e4e419762a7df45f012a2c260 --policy --sources code --conditions 4k 16k 32k full --batch-tokens 16384` |
| F55 | `--head cg169-sb-fit-d768-16gd4k-u128-knn.npz --sha256 7c55f27c9c2f681bc170f6ee7f7a3816858a15509e51a2d0865b5ab888d3f683 --policy --sources book --conditions 4k 16k 32k full --batch-tokens 16384` |
| F56 | `--head cg169-sb-fit-d768-16gd4k-u128-knn.npz --sha256 7c55f27c9c2f681bc170f6ee7f7a3816858a15509e51a2d0865b5ab888d3f683 --policy --sources book code --conditions 4k 16k 32k full --batch-tokens 16384` |
| F57 | `--head cg169-sb-fit-d768-16gd4k-u128-knn.npz --sha256 7c55f27c9c2f681bc170f6ee7f7a3816858a15509e51a2d0865b5ab888d3f683 --policy --sources code --conditions 4k 16k 32k full --batch-tokens 16384` |
| F58 | `--kind rank8 --rate 0.0005 --seed 169 --save 32 128 512` |
| F59 | `--kind rank8 --rate 0.002 --seed 169 --save 32 128 512` |
| F60 | `--kind scale --rate 0.01 --seed 169 --save 32 128 512` |
| F61 | `--log-scale 16384 .20 1 --sources book code lookup mrcr` |
| F62 | `--log-scale 16384 0.05 1 --sources book code lookup mrcr` |
| F63 | `--log-scale 16384 0.1 1 --sources book code lookup mrcr` |
| F64 | `--log-scale 16384 0.15 1 --sources book code lookup mrcr` |
| F65 | `--log-scale 16384 0.2 1` |
| F66 | `--log-scale 16384 0.2 1 --conditions swapped --sources book code` |
| F67 | `--log-scale 16384 0.2 1 --sources agent` |
| F68 | `--log-scale 16384 0.2 1 --sources book code lookup mrcr` |
| F69 | `--log-scale 16384 0.20 1` |
| F70 | `--log-scale 4608 0.05 1` |
| F71 | `--log-scale 4608 0.1 1` |
| F72 | `--log-scale 4608 0.10 1 --batch-tokens 32768` |
| F73 | `--log-scale 4608 0.2 1` |
| F74 | `--log-scale 4608 0.2 1 --batch-tokens 32768` |
| F75 | `--log-scale 4608 0.3 1` |
| F76 | `--log-scale 4608 0.3 1 --batch-tokens 32768` |
| F77 | `--log-scale 4608 0.40 1` |
| F78 | `--log-scale 65536 .20 1` |
| F79 | `--log-scale 65536 0.20 1` |
| F80 | `--log-scale 8192 0.14 1` |
| F81 | `--log-scale 8192 0.14 1 --batch-tokens 32768` |
| F82 | `--parent-checkpoint ROOT/grug/cg169-d1024-65k-x16-1024-growing-from128-0c8289fc/2026.12.23/checkpoints/step-39768 --fraction .5 --scope all --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F83 | `--parent-checkpoint ROOT/grug/cg169-d1024-65k-x16-1024-growing-from128-0c8289fc/2026.12.23/checkpoints/step-40024 --fraction .5 --scope all --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F84 | `--parent-checkpoint ROOT/grug/cg169-d1024-65k-x16-128-direct4k-growing-relabelweight-b9e40ecf/2026.12.23/checkpoints/step-30680 --scope all --fraction 0.5 --qk 1.48 --log-scale 16384 .20 1` |
| F85 | `--parent-checkpoint ROOT/grug/cg169-d1024-65k-x16-128-direct4k-growing-relabelweight-b9e40ecf/2026.12.23/checkpoints/step-30680 --scope all --fraction 0.5 --qk 1.48 --log-scale 16384 .20 1 --sources book agent --conditions 4k 16k 32k full --token-losses` |
| F86 | `--parent-checkpoint ROOT/grug/cg169-d1024-65k-x16-128-direct4k-growing-relabelweight-b9e40ecf/2026.12.23/checkpoints/step-30680 --scope all --fraction 0.5 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F87 | `--parent-checkpoint ROOT/grug/cg169-d1024-65k-x16-128-direct4k-growing-relabelweight-b9e40ecf/2026.12.23/checkpoints/step-30680 --scope all --fraction 0.5 --qk 1.48 --log-scale 16384 .20 1 --sources code --conditions 4k 16k 32k full --token-losses` |
| F88 | `--parent-checkpoint ROOT/grug/cg169-d1024-65k-x16-128-direct4k-growing-relabelweight-b9e40ecf/2026.12.23/checkpoints/step-30680 --scope all --fraction 0.5 --qk 1.48 --log-scale 16384 .20 1 --tool-arguments --conditions 4k 16k 65k --batch-tokens 32768` |
| F89 | `--parent-checkpoint ROOT/grug/cg169-d1024-65k-x16-128-growing-98f75f67/2026.12.23/checkpoints/step-39640 --fraction .5 --scope all --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F90 | `--parent-checkpoint ROOT/grug/cg169-d1024-65k-x16-768-direct4k-growing-c986e1cf/2026.12.23/checkpoints/step-30680 --fraction 0.5 --scope all --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F91 | `--parent-checkpoint ROOT/grug/cg169-d1024-65k-x16-768-direct4k-growing-c986e1cf/2026.12.23/checkpoints/step-31064 --fraction 0.5 --scope all --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F92 | `--parent-checkpoint ROOT/grug/cg169-d1024-65k-x4-1024-from128-024c8e0d/2026.12.23/checkpoints/step-39768 --fraction .5 --scope all --sources book code lookup mrcr --token-losses` |
| F93 | `--parent-checkpoint ROOT/grug/cg169-d1024-65k-x4-1024-from128-024c8e0d/2026.12.23/checkpoints/step-40024 --fraction .5 --scope all --sources book code lookup mrcr --token-losses` |
| F94 | `--parent-checkpoint ROOT/grug/cg169-d1024-65k-x4-128-54fd1d59/2026.12.23/checkpoints/step-39640 --fraction .5 --scope all --sources book code lookup mrcr --token-losses` |
| F95 | `--parent-checkpoint ROOT/grug/cg169-d2048-65k-x16-2048-direct4k-growing-gb200-b696bd7f/2026.12.23/checkpoints/step-222324 --fraction 0.5 --scope all --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F96 | `--parent-checkpoint ROOT/grug/cg169-d2048-65k-x16-2048-direct4k-growing-gb200-b696bd7f/2026.12.23/checkpoints/step-222638 --fraction 0.5 --scope all --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F97 | `--parent-checkpoint ROOT/grug/cg169-d2048-65k-x16-2048-p2048-growing-gb200-from512-6cf90148/2026.12.23/checkpoints/step-224884 --fraction 0.62 --scope all --qk 1.48 --log-scale 16384 .20 1` |
| F98 | `--parent-checkpoint ROOT/grug/cg169-d2048-65k-x16-2048-p2048-growing-gb200-from512-6cf90148/2026.12.23/checkpoints/step-224884 --fraction 0.75 --scope all --qk 1.48 --log-scale 16384 .20 1` |
| F99 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-128-direct4k-growing-relabelswap-e688949b/2026.12.23/checkpoints/step-11548 --scope attention --fraction 1 --qk 1.48 --log-scale 16384 .20 1` |
| F100 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-128-direct4k-growing-relabelswap-e688949b/2026.12.23/checkpoints/step-11548 --scope attention --fraction 1 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F101 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-128-direct4k-growing-relabelweight-75a69cd1/2026.12.23/checkpoints/step-11548 --scope all --fraction 0.5 --qk 1.48 --log-scale 16384 .20 1` |
| F102 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-128-direct4k-growing-relabelweight-75a69cd1/2026.12.23/checkpoints/step-11548 --scope all --fraction 0.5 --qk 1.48 --log-scale 16384 .20 1 --sources book agent --conditions 4k 16k 32k full --token-losses` |
| F103 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-128-direct4k-growing-relabelweight-75a69cd1/2026.12.23/checkpoints/step-11548 --scope all --fraction 0.5 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F104 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-128-direct4k-growing-relabelweight-75a69cd1/2026.12.23/checkpoints/step-11548 --scope all --fraction 0.5 --qk 1.48 --log-scale 16384 .20 1 --sources code --conditions 4k 16k 32k full --token-losses` |
| F105 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-128-direct4k-growing-relabelweight-75a69cd1/2026.12.23/checkpoints/step-11548 --scope all --fraction 0.5 --qk 1.48 --log-scale 16384 .20 1 --tool-arguments --conditions 4k 16k 65k --batch-tokens 32768` |
| F106 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-128-direct4k-growing-relabelweight-75a69cd1/2026.12.23/checkpoints/step-11548 --scope attention --fraction 1 --qk 1.48 --log-scale 16384 .20 1` |
| F107 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-128-direct4k-growing-relabelweight-75a69cd1/2026.12.23/checkpoints/step-11548 --scope attention --fraction 1 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F108 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-768-direct4k-growing-f72c2318/2026.12.23/checkpoints/step-11548 --fraction 0.5 --scope all --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F109 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-768-direct4k-growing-f72c2318/2026.12.23/checkpoints/step-11548 --scope all --fraction 0.5 --qk 1.48 --log-scale 16384 .20 1` |
| F110 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-768-direct4k-growing-f72c2318/2026.12.23/checkpoints/step-11548 --scope all --fraction 0.5 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F111 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-768-direct4k-growing-f72c2318/2026.12.23/checkpoints/step-11548 --scope all --fraction 0.5 --qk 1.48 --log-scale 16384 .20 1 --tool-arguments --conditions 4k 16k 65k --batch-tokens 32768` |
| F112 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-768-direct4k-growing-f72c2318/2026.12.23/checkpoints/step-11932 --fraction 0.5 --scope all --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F113 | `--phase 16k --updates 1153 --at-update 8 --at-update 32 --at-update 128 --at-update 512 --at-update 1024 --long-weight 4 --wandb-mode offline --continue-after 256` |
| F114 | `--phase 16k --updates 2048 --at-update 8 --at-update 32 --at-update 128 --at-update 256 --at-update 512 --at-update 1024 --long-weight 16 --wandb-mode offline --accelerator GB200 --attention growing` |
| F115 | `--phase 16k --updates 2048 --at-update 8 --at-update 32 --at-update 128 --at-update 256 --at-update 512 --at-update 1024 --long-weight 4 --wandb-mode offline --accelerator GB200` |
| F116 | `--phase 16k --updates 256 --at-update 8 --at-update 16 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --mesh 4 1` |
| F117 | `--phase 16k --updates 256 --at-update 8 --at-update 16 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --mesh 4 1` |
| F118 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline` |
| F119 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --accelerator GB200` |
| F120 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --accelerator GB200 --mesh 4 1` |
| F121 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --mesh 4 1` |
| F122 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --mesh 4 4` |
| F123 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline` |
| F124 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --accelerator GB200` |
| F125 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 4 1` |
| F126 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --attention growing` |
| F127 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --attention growing --agent-weight 3 --code-weight 1.17` |
| F128 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --distant-factor 16` |
| F129 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --distant-factor 4` |
| F130 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --lr-multiplier 2` |
| F131 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --replay-fraction 0.02` |
| F132 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 4 --wandb-mode offline` |
| F133 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 4 --wandb-mode offline --attention growing` |
| F134 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 4 --wandb-mode offline --attention growing --data-seed 169 --lr-multiplier .75` |
| F135 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 4 --wandb-mode offline --data-seed 169` |
| F136 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 4 --wandb-mode offline --data-seed 169 --attention growing` |
| F137 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 64 --wandb-mode offline` |
| F138 | `--phase 262k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-65k-16g --attention inherit --continue-after 32` |
| F139 | `--phase 262k --updates 254 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --attention growing` |
| F140 | `--phase 262k --updates 254 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 128 --long-weight 4 --wandb-mode offline` |
| F141 | `--phase 262k --updates 256 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-65k-16g --attention inherit --lr-multiplier 0.25` |
| F142 | `--phase 262k --updates 32 --at-update 8 --at-update 16 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-65k-16g --attention growing` |
| F143 | `--phase 262k --updates 32 --at-update 8 --at-update 16 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-65k-16g --attention inherit` |
| F144 | `--phase 262k --updates 32 --at-update 8 --at-update 16 --long-weight 4 --wandb-mode offline --accelerator GB200 --from-65k-16g` |
| F145 | `--phase 262k --updates 33 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --long-weight 16 --wandb-mode offline --attention growing` |
| F146 | `--phase 262k --updates 33 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --long-weight 4 --wandb-mode offline` |
| F147 | `--phase 262k --updates 64 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --long-weight 16 --wandb-mode offline --attention growing --lr-multiplier 4` |
| F148 | `--phase 262k --updates 754 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --attention growing` |
| F149 | `--phase 262k --updates 754 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline` |
| F150 | `--phase 262k --updates 95 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --attention growing` |
| F151 | `--phase 262k --updates 95 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline` |
| F152 | `--phase 65k --updates 1024 --at-update 128 --at-update 256 --at-update 512 --at-update 768 --long-weight 4 --wandb-mode offline --mesh 4 4 --direct-from-4k --attention growing` |
| F153 | `--phase 65k --updates 1024 --at-update 128 --at-update 256 --at-update 512 --at-update 768 --long-weight 8 --wandb-mode offline --mesh 4 4 --direct-from-4k --attention growing` |
| F154 | `--phase 65k --updates 1024 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --mesh 4 1 --continue-after 128` |
| F155 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --at-update 768 --at-update 896 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --continue-after 768` |
| F156 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline` |
| F157 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --data-seed 169 --attention growing` |
| F158 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --attention early --continue-after 128` |
| F159 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --attention growing` |
| F160 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --data-seed 169` |
| F161 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 1 --wandb-mode offline --continue-after 128` |
| F162 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --continue-after 128 --attention growing` |
| F163 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --mesh 4 1 --continue-after 128` |
| F164 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --continue-after 128` |
| F165 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 112 --long-weight 16 --wandb-mode offline --mesh 4 1 --attention growing` |
| F166 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 80 --at-update 96 --long-weight 16 --wandb-mode offline --mesh 4 1 --attention growing` |
| F167 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 96 --long-weight 16 --wandb-mode offline --mesh 4 1 --attention growing` |
| F168 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --mesh 1 1 --attention growing` |
| F169 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --mesh 4 1 --attention growing` |
| F170 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --mesh 4 1` |
| F171 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --at-update 96 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expert-capacity 1.15 --mesh 2 1` |
| F172 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --at-update 96 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expert-capacity 1.35 --mesh 2 1` |
| F173 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 1 --wandb-mode offline` |
| F174 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline` |
| F175 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --attention growing` |
| F176 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --attention growing --history row` |
| F177 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --attention growing --intact-plan slots-d768-u128-a.npz e865366848e0521e2c86aa969a37344c69c9d38b0006a47cd81f3c7242c36b53` |
| F178 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --attention growing --intact-plan slots-d768-u128-a.npz e865366848e0521e2c86aa969a37344c69c9d38b0006a47cd81f3c7242c36b53 --intact-source natural-s171-2048-b.npz b75b3a286f41ff743b01eb3da84944a8ade431617c70041fa41fccb8761b9834` |
| F179 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --distant-choice restricted` |
| F180 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --distant-choice unrestricted` |
| F181 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --distill adaptive` |
| F182 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --distill ce` |
| F183 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --distill constant` |
| F184 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expand-global-kv` |
| F185 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expert-capacity 1.35` |
| F186 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expert-capacity 1.35 --mesh 2 1` |
| F187 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expert-capacity 1.5` |
| F188 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --global-attention-lr-multiplier 0.5` |
| F189 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --global-attention-lr-multiplier 2` |
| F190 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --global-attention-lr-multiplier 4` |
| F191 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --history-gradient aligned` |
| F192 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --history-gradient rotated` |
| F193 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --query-gate-scale -0.1` |
| F194 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --query-gate-scale 0.1` |
| F195 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --relabel swap` |
| F196 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --relabel swap --audit-tail-rows 128` |
| F197 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --relabel weight` |
| F198 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --router-bias frozen` |
| F199 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --mesh 4 1` |
| F200 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline` |
| F201 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024 --lr-multiplier .31648` |
| F202 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention early` |
| F203 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing` |
| F204 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --history row` |
| F205 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --long-pool-min 262144` |
| F206 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --prefix-factor 4` |
| F207 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --prefix-factor 4 --audit-tail-rows 128` |
| F208 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --tail-factor 3` |
| F209 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --tail-factor 3 --audit-tail-rows 128` |
| F210 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --mesh 4 1` |
| F211 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 64 --wandb-mode offline` |
| F212 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --continue-after 1024` |
| F213 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --data-seed 169 --attention growing --continue-after 1024` |
| F214 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --attention growing --continue-after 1024` |
| F215 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --data-seed 169 --continue-after 1024` |
| F216 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --attention growing --continue-after 128 --continue-after 1024` |
| F217 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --continue-after 128 --continue-after 1024` |
| F218 | `--phase 65k --updates 184 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 4 --wandb-mode offline --from-16k 4 1153 --from-16k-continue-after 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 512 --from-16k-at-update 1024` |
| F219 | `--phase 65k --updates 184 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 4 --wandb-mode offline --from-16k 4 1153 --from-16k-continue-after 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 512 --from-16k-at-update 1024 --attention growing` |
| F220 | `--phase 65k --updates 2048 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --at-update 768 --at-update 1024 --at-update 1466 --at-update 1536 --at-update 1594 --at-update 1850 --long-weight 16 --wandb-mode offline --accelerator GB200 --direct-from-4k --attention growing` |
| F221 | `--phase 65k --updates 2048 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --at-update 768 --at-update 1024 --at-update 1466 --at-update 1536 --at-update 1594 --at-update 1850 --long-weight 16 --wandb-mode offline --accelerator GB200 --direct-from-4k --attention growing --cooldown 1850 192 .0155` |
| F222 | `--phase 65k --updates 2048 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --at-update 1024 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024 --attention growing --continue-after 512` |
| F223 | `--phase 65k --updates 2048 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --at-update 1024 --long-weight 4 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024 --continue-after 512` |
| F224 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --adam-lr-multiplier .25` |
| F225 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --data-seed 65537` |
| F226 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expert-bank-lr-multiplier .25` |
| F227 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expert-bank-lr-multiplier .25 --adam-lr-multiplier .25` |
| F228 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --global-attention-lr-multiplier 2 --continue-after 128` |
| F229 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --global-attention-lr-multiplier 4 --continue-after 128` |
| F230 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --lr-multiplier .25` |
| F231 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 4 --wandb-mode offline --direct-from-4k --attention growing` |
| F232 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 8 --wandb-mode offline --direct-from-4k --attention growing` |
| F233 | `--phase 65k --updates 2560 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --at-update 768 --at-update 1024 --at-update 1280 --at-update 1536 --at-update 1664 --at-update 1792 --at-update 2048 --at-update 2304 --long-weight 16 --wandb-mode offline --mesh 4 4 --direct-from-4k --attention growing --continue-after 768` |
| F234 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline` |
| F235 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --data-seed 169` |
| F236 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --data-seed 169 --attention growing` |
| F237 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --direct-from-4k --attention growing` |
| F238 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 8 --wandb-mode offline --direct-from-4k --attention growing` |
| F239 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 1 --wandb-mode offline --continue-after 128` |
| F240 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 16 --wandb-mode offline --continue-after 128 --attention growing` |
| F241 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 4 --wandb-mode offline --continue-after 128` |
| F242 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 4 --wandb-mode offline --continue-after 128 --attention growing` |
| F243 | `--phase 65k --updates 4096 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --at-update 768 --at-update 1024 --at-update 1466 --at-update 1536 --at-update 1594 --at-update 1850 --at-update 2048 --at-update 2176 --at-update 2304 --at-update 2362 --at-update 2560 --at-update 3072 --at-update 3386 --at-update 3584 --long-weight 16 --wandb-mode offline --accelerator GB200 --direct-from-4k --attention growing --continue-after 2048` |
| F244 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expand-global-kv --continue-after 128` |
| F245 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024` |
| F246 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024 --attention growing` |
| F247 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 1 1 --attention growing` |
| F248 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 2 1 --attention growing` |
| F249 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 2 1 --step-diagnostic --attention growing` |
| F250 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 2 1 --step-diagnostic --attention growing --gram-product dense` |
| F251 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --from-16k 4 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --attention growing` |
| F252 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --mesh 4 2 --attention growing` |
| F253 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --mesh 4 4` |
| F254 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --mesh 4 4 --attention growing` |
| F255 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024` |
| F256 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024 --attention growing` |
| F257 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --from-16k 4 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128` |
| F258 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --mesh 4 4` |
| F259 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --mesh 4 4 --attention growing` |
| F260 | `--phase 65k --updates 534 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --continue-after 384` |
| F261 | `--phase 65k --updates 534 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --attention growing --continue-after 128 --continue-after 384` |
| F262 | `--phase 65k --updates 534 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --attention growing --continue-after 128 --continue-after 384` |
| F263 | `--phase 65k --updates 534 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --continue-after 128 --continue-after 384` |
| F264 | `--phase 65k --updates 640 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --from-16k 4 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-restore-update 128 --attention growing` |
| F265 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing` |
| F266 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --cooldown 128 32 .0155 --cool-to-update 256` |
| F267 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --cooldown 512 64 .0155` |
| F268 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --cooldown 64 16 .0155 --cool-to-update 128` |
| F269 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --mesh 4 4 --direct-from-4k --attention growing` |
| F270 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --mesh 4 4 --direct-from-4k --attention growing --cooldown 512 64 .0155` |
| F271 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 4 --wandb-mode offline --direct-from-4k` |
| F272 | `--qk 1.3 --log-scale 4608 .2 1` |
| F273 | `--qk 1.3 --log-scale 4608 .20 1` |
| F274 | `--qk 1.3 --log-scale 4608 .20 1 --conditions 4k 16k --batch-tokens 32768` |
| F275 | `--qk 1.3 --log-scale 4608 .20 1 --sources book code agent` |
| F276 | `--qk 1.3 --log-scale 4608 .20 1 --token-losses` |
| F277 | `--qk 1.30 --log-scale 1536 0.105 1 --batch-tokens 32768` |
| F278 | `--qk 1.30 --log-scale 4608 .20 1` |
| F279 | `--qk 1.38 --log-scale 4608 0.14 1 --batch-tokens 32768` |
| F280 | `--qk 1.48` |
| F281 | `--qk 1.48 --batch-tokens 32768` |
| F282 | `--qk 1.48 --log-scale 16384 .2 1 --sources book code lookup mrcr` |
| F283 | `--qk 1.48 --log-scale 16384 .20 1` |
| F284 | `--qk 1.48 --log-scale 16384 .20 1 --conditions 4k 16k 65k --batch-tokens 32768` |
| F285 | `--qk 1.48 --log-scale 16384 .20 1 --conditions swapped --sources book code` |
| F286 | `--qk 1.48 --log-scale 16384 .20 1 --queries 512` |
| F287 | `--qk 1.48 --log-scale 16384 .20 1 --recent-beta -0.125` |
| F288 | `--qk 1.48 --log-scale 16384 .20 1 --recent-beta 0.125` |
| F289 | `--qk 1.48 --log-scale 16384 .20 1 --sources book --conditions 4k 16k full --batch-tokens 16384` |
| F290 | `--qk 1.48 --log-scale 16384 .20 1 --sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F291 | `--qk 1.48 --log-scale 16384 .20 1 --sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F292 | `--qk 1.48 --log-scale 16384 .20 1 --sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 64k full` |
| F293 | `--qk 1.48 --log-scale 16384 .20 1 --sources book agent --conditions 4k 16k 32k full --token-losses` |
| F294 | `--qk 1.48 --log-scale 16384 .20 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --similarity-scale 16 --token-losses` |
| F295 | `--qk 1.48 --log-scale 16384 .20 1 --sources code --conditions 4k 16k 32k full --token-losses` |
| F296 | `--qk 1.48 --log-scale 16384 .20 1 --sources code --conditions 4k 16k full --batch-tokens 16384` |
| F297 | `--qk 1.48 --log-scale 16384 .20 1 --sources code --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F298 | `--qk 1.48 --log-scale 16384 .20 1 --sources code --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F299 | `--qk 1.48 --log-scale 16384 .20 1 --tail-slope 0` |
| F300 | `--qk 1.48 --log-scale 16384 .20 1 --tail-slope 0.1` |
| F301 | `--qk 1.48 --log-scale 16384 .20 1 --tail-slope 0.3` |
| F302 | `--qk 1.48 --log-scale 5632 .113 1` |
| F303 | `--qk 1.48 --log-scale 5632 .113 1 --conditions 4k 16k 65k --batch-tokens 32768` |
| F304 | `--qk 1.48 --log-scale 5632 .113 1 --conditions 4k full --sources book code --per-source 8 --batch-tokens 16384 --history-guard 0 --similarity-scale 16 --arm blend_0125 --repeats 3` |
| F305 | `--qk 1.48 --log-scale 5632 .113 1 --conditions swapped --sources book` |
| F306 | `--qk 1.48 --log-scale 5632 .113 1 --conditions swapped --sources book code` |
| F307 | `--qk 1.48 --log-scale 5632 .113 1 --conditions swapped --sources code` |
| F308 | `--qk 1.48 --log-scale 5632 .113 1 --continuous-cache --sources book code --conditions 4k 16k full` |
| F309 | `--qk 1.48 --log-scale 5632 .113 1 --sources agent` |
| F310 | `--qk 1.48 --log-scale 5632 .113 1 --sources agent --conditions 4k 16k 32k full` |
| F311 | `--qk 1.48 --log-scale 5632 .113 1 --sources book` |
| F312 | `--qk 1.48 --log-scale 5632 .113 1 --sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F313 | `--qk 1.48 --log-scale 5632 .113 1 --sources book agent` |
| F314 | `--qk 1.48 --log-scale 5632 .113 1 --sources book agent --conditions 4k 16k 32k full --history-guard 0 --token-losses` |
| F315 | `--qk 1.48 --log-scale 5632 .113 1 --sources book agent --conditions 4k 16k 32k full --history-guard 0 --token-losses --batch-tokens 16384 --coefficient .125` |
| F316 | `--qk 1.48 --log-scale 5632 .113 1 --sources book agent --conditions 4k 16k 32k full --history-guard 0 --token-losses --batch-tokens 16384 --coefficient .25` |
| F317 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code` |
| F318 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full` |
| F319 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0` |
| F320 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --similarity-scale 16 --token-losses --entropy-coefficient .25` |
| F321 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses` |
| F322 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses --batch-tokens 16384 --coefficient .125` |
| F323 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses --batch-tokens 16384 --coefficient .25` |
| F324 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses --rate 0 --sampling spread` |
| F325 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses --rate 0.001 --sampling recent` |
| F326 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses --rate 0.001 --sampling spread` |
| F327 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses --rate 0.004 --sampling recent` |
| F328 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses --rate 0.004 --sampling spread` |
| F329 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses --rate 0.016 --sampling spread` |
| F330 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 16384` |
| F331 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 4096` |
| F332 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --similarity-scale 32` |
| F333 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --similarity-scale 8` |
| F334 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions full --history-guard 0` |
| F335 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr` |
| F336 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --depth-ramp -.08` |
| F337 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --depth-ramp .08` |
| F338 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-h-a-0.npz` |
| F339 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-h-a-128.npz` |
| F340 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-h-a-32.npz` |
| F341 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-h-a-512.npz` |
| F342 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-l-a-128.npz` |
| F343 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-l-a-32.npz` |
| F344 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-l-a-512.npz` |
| F345 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-s-a-0.npz` |
| F346 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-s-a-128.npz` |
| F347 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-s-a-32.npz` |
| F348 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-s-a-512.npz` |
| F349 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --uniform-ramp -.08` |
| F350 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --uniform-ramp .08` |
| F351 | `--qk 1.48 --log-scale 5632 .113 1 --sources code` |
| F352 | `--qk 1.48 --log-scale 5632 .113 1 --sources code --conditions 4k 16k 32k full --history-guard 0 --token-losses` |
| F353 | `--qk 1.48 --log-scale 5632 .113 1 --sources code --conditions 4k 16k 32k full --history-guard 0 --token-losses --batch-tokens 16384 --coefficient .125` |
| F354 | `--qk 1.48 --log-scale 5632 .113 1 --sources code --conditions 4k 16k 32k full --history-guard 0 --token-losses --batch-tokens 16384 --coefficient .25` |
| F355 | `--qk 1.48 --log-scale 5632 .113 1 --sources code --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F356 | `--qk 1.48 --log-scale 5632 .113 1 --token-losses --sources book code lookup mrcr` |
| F357 | `--qk 1.48 --log-scale 8192 0.14 1 --batch-tokens 32768` |
| F358 | `--qk 1.66 --log-scale 32768 .10 1` |
| F359 | `--qk 1.66 --log-scale 32768 0.2025 1 --sources book code lookup mrcr` |
| F360 | `--qk 1.66 --log-scale 65536 .1 2` |
| F361 | `--qk 1.66 --log-scale 65536 .20 1` |
| F362 | `--queries 512` |
| F363 | `--rate .003 --save 0 1 --smoke` |
| F364 | `--rate .003 --save 0 32 128 512` |
| F365 | `--rate .01 --save 0 32 128 512` |
| F366 | `--seed 170 --rows 512` |
| F367 | `--seed 171 --rows 2048` |
| F368 | `--sources agent` |
| F369 | `--sources agent --conditions 4k 16k 32k full` |
| F370 | `--sources book --batch-tokens 16384 --token-losses` |
| F371 | `--sources book --conditions 4k 16k 32k 64k 128k full --token-losses` |
| F372 | `--sources book --conditions 4k 16k 32k full --token-losses` |
| F373 | `--sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F374 | `--sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 64k full` |
| F375 | `--sources book --token-losses` |
| F376 | `--sources book agent` |
| F377 | `--sources book agent --conditions 4k 16k 32k full --history-guard 0 --token-losses` |
| F378 | `--sources book agent --conditions 4k 16k 32k full --token-losses` |
| F379 | `--sources book code --conditions 4k 16k 32k full` |
| F380 | `--sources book code --conditions 4k 16k 32k full --history-guard 0` |
| F381 | `--sources book code --conditions 4k 16k 32k full --history-guard 0 --similarity-scale 16 --token-losses` |
| F382 | `--sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses` |
| F383 | `--sources book code --conditions 4k 16k full --per-source 1 --qk 1.48 --log-scale 16384 .20 1 --token-losses` |
| F384 | `--sources book code --conditions 4k 16k full --per-source 1 --qk 1.48 --log-scale 16384 .20 1 --token-losses --global-kv clone` |
| F385 | `--sources book code --token-losses` |
| F386 | `--sources book code agent` |
| F387 | `--sources book code lookup mrcr` |
| F388 | `--sources book code lookup mrcr --log-scale 16384 0.2 1` |
| F389 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .2 1` |
| F390 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1` |
| F391 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1 --token-losses` |
| F392 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1 --token-losses --global-kv expanded` |
| F393 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1 --token-losses --query-gate-scale -0.1` |
| F394 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1 --token-losses --query-gate-scale 0.1` |
| F395 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1 --token-losses --recent-beta -0.125` |
| F396 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1 --token-losses --recent-beta 0.125` |
| F397 | `--sources book code lookup mrcr --qk 1.48 --log-scale 5632 .113 1` |
| F398 | `--sources book code lookup mrcr --qk 1.48 --log-scale 5632 .113 1 --token-losses` |
| F399 | `--sources book code lookup mrcr --token-losses` |
| F400 | `--sources code --batch-tokens 16384 --token-losses` |
| F401 | `--sources code --conditions 4k 16k 32k 64k 128k full --token-losses` |
| F402 | `--sources code --conditions 4k 16k 32k full --history-guard 0 --token-losses` |
| F403 | `--sources code --conditions 4k 16k 32k full --token-losses` |
| F404 | `--sources code --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F405 | `--steps 11676 11804 11932 12188 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F406 | `--steps 223860 224174 224372 224884 --qk 1.48 --log-scale 16384 .20 1 --sources book --conditions 4k 16k full --batch-tokens 16384` |
| F407 | `--steps 223860 224174 224372 224884 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F408 | `--steps 223860 224174 224372 224884 --qk 1.48 --log-scale 16384 .20 1 --sources code --conditions 4k 16k full --batch-tokens 16384` |
| F409 | `--steps 30808 30936 31064 31320 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F410 | `--steps 91023 91151 91279 91535 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F411 | `--token-losses` |
| F412 | `--token-losses --conditions 4k full --sources book code agent` |
| F413 | `--token-losses --conditions 4k full --sources book code agent --batch-tokens 32768` |
| F414 | `--updates 128 --intact-plan slots-d768-u128-a.npz e865366848e0521e2c86aa969a37344c69c9d38b0006a47cd81f3c7242c36b53 --intact-source natural-s171-2048-b.npz b75b3a286f41ff743b01eb3da84944a8ade431617c70041fa41fccb8761b9834` |
| F415 | `--updates 128 --long-weight 4 --long-pool-min 262144` |
| F416 | `--updates 128 --max-pairs 1024` |
| F417 | `--updates 256 --at-update 32 --at-update 128` |

## Training artifacts

| ID | RUN |
| --- | --- |
| K01 | `cg169-d1024-16k-x1-256-f6559370` |
| K02 | `cg169-d1024-16k-x16-256-f49dfb37` |
| K03 | `cg169-d1024-16k-x16-256-growing-20bde503` |
| K04 | `cg169-d1024-16k-x4-256-951ae02a` |
| K05 | `cg169-d1024-262k-x16-254-growing-a6a97892` |
| K06 | `cg169-d1024-262k-x16-64-growing-lr4-fb20a7f7` |
| K07 | `cg169-d1024-262k-x4-254-7e088017` |
| K08 | `cg169-d1024-65k-x1-1024-from128-dd50aa45` |
| K09 | `cg169-d1024-65k-x1-128-de778bdb` |
| K10 | `cg169-d1024-65k-x16-1024-bda4cc68` |
| K11 | `cg169-d1024-65k-x16-1024-direct4k-growing-from768-9b88341f` |
| K12 | `cg169-d1024-65k-x16-1024-growing-5abc5475` |
| K13 | `cg169-d1024-65k-x16-1024-growing-from128-0c8289fc` |
| K14 | `cg169-d1024-65k-x16-128-direct4k-growing-cap1p35-n2cp1-967d3c38` |
| K15 | `cg169-d1024-65k-x16-128-direct4k-growing-frozenqb-d1c8cc99` |
| K16 | `cg169-d1024-65k-x16-128-direct4k-growing-gattn2-09097dc9` |
| K17 | `cg169-d1024-65k-x16-128-direct4k-growing-gattn4-981f2b40` |
| K18 | `cg169-d1024-65k-x16-128-direct4k-growing-kv1to2-87583140` |
| K19 | `cg169-d1024-65k-x16-128-direct4k-growing-n2cp1-2dea36e3` |
| K20 | `cg169-d1024-65k-x16-128-direct4k-growing-relabelswap-20dfc3d0` |
| K21 | `cg169-d1024-65k-x16-128-direct4k-growing-relabelweight-b9e40ecf` |
| K22 | `cg169-d1024-65k-x16-128-growing-98f75f67` |
| K23 | `cg169-d1024-65k-x16-1429-from1024-9b5263c5` |
| K24 | `cg169-d1024-65k-x16-1429-growing-from1024-444c3823` |
| K25 | `cg169-d1024-65k-x16-1429-growing-from1024-79fa758e` |
| K26 | `cg169-d1024-65k-x16-256-direct4k-growing-cool32-from128-fb8f3edf` |
| K27 | `cg169-d1024-65k-x16-512-direct4k-growing-kv1to2-from128-172282fd` |
| K28 | `cg169-d1024-65k-x16-512-p256-growing-319fb8f5` |
| K29 | `cg169-d1024-65k-x16-640-p128-growing-693ae728` |
| K30 | `cg169-d1024-65k-x16-768-direct4k-growing-c986e1cf` |
| K31 | `cg169-d1024-65k-x16-768-direct4k-growing-cool64-from512-34d9c64f` |
| K32 | `cg169-d1024-65k-x4-1024-4c4963ec` |
| K33 | `cg169-d1024-65k-x4-1024-early-from128-0e73abfd` |
| K34 | `cg169-d1024-65k-x4-1024-from128-024c8e0d` |
| K35 | `cg169-d1024-65k-x4-1024-growing-5c6482fa` |
| K36 | `cg169-d1024-65k-x4-128-54fd1d59` |
| K37 | `cg169-d1024-65k-x4-128-early-8e15024e` |
| K38 | `cg169-d1024-65k-x4-1429-from1024-07280659` |
| K39 | `cg169-d1024-65k-x4-1429-from1024-84038fb2` |
| K40 | `cg169-d1024-65k-x4-1429-growing-from1024-618e7204` |
| K41 | `cg169-d1024-65k-x4-384-direct4k-growing-593fc808` |
| K42 | `cg169-d1024-65k-x4-512-p256-202ed4a0` |
| K43 | `cg169-d1024-65k-x4-768-direct4k-a6b153fd` |
| K44 | `cg169-d1024-65k-x8-384-direct4k-growing-0b945e4e` |
| K45 | `cg169-d1536-16k-x1-256-n4cp1-186af3c0` |
| K46 | `cg169-d1536-16k-x16-256-n4cp1-25f40583` |
| K47 | `cg169-d1536-262k-x16-754-growing-8b776e41` |
| K48 | `cg169-d1536-262k-x4-754-6d8e74c6` |
| K49 | `cg169-d1536-65k-x16-1024-n4cp1-from128-4e41a03b` |
| K50 | `cg169-d1536-65k-x16-128-n4cp1-bf01be3f` |
| K51 | `cg169-d1536-65k-x16-2560-direct4k-growing-n4cp4-from768-28e69004` |
| K52 | `cg169-d1536-65k-x16-512-growing-n4cp4-3939bd67` |
| K53 | `cg169-d1536-65k-x16-512-n4cp4-7ad5d3af` |
| K54 | `cg169-d1536-65k-x16-768-direct4k-growing-n4cp4-0ac666d2` |
| K55 | `cg169-d1536-65k-x16-768-direct4k-growing-n4cp4-cool64-from512-ba9e81e4` |
| K56 | `cg169-d1536-65k-x4-1024-direct4k-growing-n4cp4-286a4a74` |
| K57 | `cg169-d1536-65k-x4-1024-n4cp1-from128-21875b89` |
| K58 | `cg169-d1536-65k-x4-128-n4cp1-4cd795a8` |
| K59 | `cg169-d1536-65k-x4-512-growing-n4cp4-6c1067e3` |
| K60 | `cg169-d1536-65k-x4-512-n4cp4-3b448820` |
| K61 | `cg169-d2048-16k-x1-256-gb200-4b5203ca` |
| K62 | `cg169-d2048-16k-x16-2048-growing-gb200-990270aa` |
| K63 | `cg169-d2048-16k-x16-256-gb200-e20d4b0d` |
| K64 | `cg169-d2048-16k-x4-2048-gb200-486cb765` |
| K65 | `cg169-d2048-262k-x16-128-s224884-inherit-gb200-from32-74b57db0` |
| K66 | `cg169-d2048-262k-x16-256-s224884-inherit-lr0p25-gb200-b135d21a` |
| K67 | `cg169-d2048-262k-x16-32-s224884-inherit-gb200-e06c562e` |
| K68 | `cg169-d2048-262k-x4-32-s224884-gb200-cd10bd4f` |
| K69 | `cg169-d2048-65k-x16-2048-direct4k-growing-gb200-b696bd7f` |
| K70 | `cg169-d2048-65k-x16-2048-direct4k-growing-gb200-cool192-from1850-b7c950f1` |
| K71 | `cg169-d2048-65k-x16-2048-p2048-growing-gb200-from512-6cf90148` |
| K72 | `cg169-d2048-65k-x16-4096-direct4k-growing-gb200-from2048-8d8ebbf4` |
| K73 | `cg169-d2048-65k-x16-512-p2048-gb200-13e81c70` |
| K74 | `cg169-d2048-65k-x16-512-p2048-growing-gb200-629d81bb` |
| K75 | `cg169-d2048-65k-x4-128-p2048-lr0p31648-gb200-e1b29a07` |
| K76 | `cg169-d2048-65k-x4-2048-p2048-gb200-from512-76afebe7` |
| K77 | `cg169-d2048-65k-x4-512-p2048-gb200-3a5e25c1` |
| K78 | `cg169-d2048-65k-x4-512-p2048-growing-gb200-bfcdf408` |
| K79 | `cg169-d512-16k-x1-256-f6559370` |
| K80 | `cg169-d512-16k-x16-256-distant16-3da4ce0c` |
| K81 | `cg169-d512-16k-x16-256-distant4-81f5ab19` |
| K82 | `cg169-d512-16k-x16-256-f49dfb37` |
| K83 | `cg169-d512-16k-x16-256-growing-20bde503` |
| K84 | `cg169-d512-16k-x16-256-growing-54b8d883` |
| K85 | `cg169-d512-16k-x16-256-lr2-31bbe88a` |
| K86 | `cg169-d512-16k-x16-256-replay0p02-3697b212` |
| K87 | `cg169-d512-16k-x4-1153-from256-4824810c` |
| K88 | `cg169-d512-16k-x4-256-50ec29f7` |
| K89 | `cg169-d512-16k-x4-256-951ae02a` |
| K90 | `cg169-d512-16k-x4-256-growing-e2ea021b` |
| K91 | `cg169-d512-16k-x4-256-growing-e47430a8` |
| K92 | `cg169-d512-16k-x4-256-growing-lr0p75-aa6905db` |
| K93 | `cg169-d512-16k-x64-256-9bdbc3d5` |
| K94 | `cg169-d512-262k-x16-33-growing-73bb272f` |
| K95 | `cg169-d512-262k-x4-33-2ebd5969` |
| K96 | `cg169-d512-65k-x1-128-de778bdb` |
| K97 | `cg169-d512-65k-x16-128-0f9db6a4` |
| K98 | `cg169-d512-65k-x16-128-growing-98f75f67` |
| K99 | `cg169-d512-65k-x4-128-54fd1d59` |
| K100 | `cg169-d512-65k-x4-184-p1153-a5c2447e` |
| K101 | `cg169-d512-65k-x4-184-p1153-growing-ed0cdeae` |
| K102 | `cg169-d512-65k-x64-128-98bff48f` |
| K103 | `cg169-d768-16k-x1-256-f6559370` |
| K104 | `cg169-d768-16k-x16-256-f49dfb37` |
| K105 | `cg169-d768-16k-x16-256-growing-20bde503` |
| K106 | `cg169-d768-16k-x4-256-951ae02a` |
| K107 | `cg169-d768-16k-x4-256-growing-e47430a8` |
| K108 | `cg169-d768-262k-x16-95-growing-0beff900` |
| K109 | `cg169-d768-262k-x4-95-73a1bcf6` |
| K110 | `cg169-d768-65k-x1-128-de778bdb` |
| K111 | `cg169-d768-65k-x1-384-from128-77837f35` |
| K112 | `cg169-d768-65k-x16-128-direct4k-growing-cap1p35-8116130b` |
| K113 | `cg169-d768-65k-x16-128-direct4k-growing-cap1p5-e0c21905` |
| K114 | `cg169-d768-65k-x16-128-direct4k-growing-choicerestricted-0780f186` |
| K115 | `cg169-d768-65k-x16-128-direct4k-growing-choiceunrestricted-e2edaee2` |
| K116 | `cg169-d768-65k-x16-128-direct4k-growing-cool16-from64-1f69d044` |
| K117 | `cg169-d768-65k-x16-128-direct4k-growing-distilladaptive-20e2160e` |
| K118 | `cg169-d768-65k-x16-128-direct4k-growing-distillce-cdd66793` |
| K119 | `cg169-d768-65k-x16-128-direct4k-growing-distillconstant-a2c14c33` |
| K120 | `cg169-d768-65k-x16-128-direct4k-growing-frozenqb-9a2b82ff` |
| K121 | `cg169-d768-65k-x16-128-direct4k-growing-gattn0p5-8491d2ae` |
| K122 | `cg169-d768-65k-x16-128-direct4k-growing-gattn2-d3246fa6` |
| K123 | `cg169-d768-65k-x16-128-direct4k-growing-gattn4-064fdf3e` |
| K124 | `cg169-d768-65k-x16-128-direct4k-growing-hgradaligned-c5306fcc` |
| K125 | `cg169-d768-65k-x16-128-direct4k-growing-hgradrotated-95db044c` |
| K126 | `cg169-d768-65k-x16-128-direct4k-growing-qgate0p1-96f01e9b` |
| K127 | `cg169-d768-65k-x16-128-direct4k-growing-qgatem0p1-8c36539e` |
| K128 | `cg169-d768-65k-x16-128-direct4k-growing-relabelswap-e688949b` |
| K129 | `cg169-d768-65k-x16-128-direct4k-growing-relabelweight-75a69cd1` |
| K130 | `cg169-d768-65k-x16-128-growing-98f75f67` |
| K131 | `cg169-d768-65k-x16-128-growing-intact-08130c98` |
| K132 | `cg169-d768-65k-x16-128-growing-natural-3f0d7bcc` |
| K133 | `cg169-d768-65k-x16-128-growing-row-9012cd0f` |
| K134 | `cg169-d768-65k-x16-256-direct4k-growing-5c9011ed` |
| K135 | `cg169-d768-65k-x16-256-direct4k-growing-adam0p25-1a63a3ba` |
| K136 | `cg169-d768-65k-x16-256-direct4k-growing-bank0p25-8091303d` |
| K137 | `cg169-d768-65k-x16-256-direct4k-growing-bank0p25-adam0p25-9bca3e0c` |
| K138 | `cg169-d768-65k-x16-256-direct4k-growing-gattn2-from128-7e564366` |
| K139 | `cg169-d768-65k-x16-256-direct4k-growing-gattn4-from128-675b5ed0` |
| K140 | `cg169-d768-65k-x16-256-direct4k-growing-lr0p25-28c3d59c` |
| K141 | `cg169-d768-65k-x16-384-76c8b9cb` |
| K142 | `cg169-d768-65k-x16-384-growing-from128-adf862dd` |
| K143 | `cg169-d768-65k-x16-512-p256-growing-069beaa2` |
| K144 | `cg169-d768-65k-x16-534-from384-6a03547f` |
| K145 | `cg169-d768-65k-x16-534-growing-from384-4186e0ed` |
| K146 | `cg169-d768-65k-x16-640-p128-growing-f819934c` |
| K147 | `cg169-d768-65k-x16-768-direct4k-growing-cool64-from512-177bf895` |
| K148 | `cg169-d768-65k-x16-768-direct4k-growing-f72c2318` |
| K149 | `cg169-d768-65k-x4-128-54fd1d59` |
| K150 | `cg169-d768-65k-x4-128-early-8e15024e` |
| K151 | `cg169-d768-65k-x4-128-growing-d1f511ff` |
| K152 | `cg169-d768-65k-x4-128-growing-pool262144-16679cbc` |
| K153 | `cg169-d768-65k-x4-128-growing-prefix4-86555cc4` |
| K154 | `cg169-d768-65k-x4-128-growing-row-6c5eb72b` |
| K155 | `cg169-d768-65k-x4-128-growing-tail3-f2831894` |
| K156 | `cg169-d768-65k-x4-256-direct4k-growing-51b941fa` |
| K157 | `cg169-d768-65k-x4-384-bd2fc568` |
| K158 | `cg169-d768-65k-x4-384-from128-82189c0f` |
| K159 | `cg169-d768-65k-x4-384-growing-7e3fe02f` |
| K160 | `cg169-d768-65k-x4-384-growing-from128-5e1ee3ab` |
| K161 | `cg169-d768-65k-x4-512-p256-3971053a` |
| K162 | `cg169-d768-65k-x4-534-from384-91165031` |
| K163 | `cg169-d768-65k-x4-534-growing-from384-59d2cffa` |
| K164 | `cg169-d768-65k-x4-768-direct4k-ea09aa31` |
| K165 | `cg169-d768-65k-x8-256-direct4k-growing-d08783fd` |
| K166 | `mochiko-d1024-ctx4k` |

## Training attempts

| Job | Snapshot | Profile | Workers | Size | Flags | Artifact | State |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cg169-tr1024-16-x1-a | train2 | R05 | 4×8 H100, CP1 | d1024 | F118 | K01 | succeeded |
| cg169-tr1024-16-x16-a | train2 | R05 | 4×8 H100, CP1 | d1024 | F123 | K02 | succeeded |
| cg169-tr1024-16-x16-grow-a | train7 | R05 | 4×8 H100, CP1 | d1024 | F126 | K03 | succeeded |
| cg169-tr1024-16-x4-a | train7 | R05 | 4×8 H100, CP1 | d1024 | F132 | K04 | succeeded |
| cg169-tr1024-262-x16-grow-lr4-to64-a | train27 | R05 | 2×8 H100, CP8 | d1024 | F147 | K06 | succeeded |
| cg169-tr1024-262-x16-grow-to254-a | train27 | R05 | 2×8 H100, CP8 | d1024 | F139 | K05 | succeeded |
| cg169-tr1024-262-x4-to254-a | train27 | R05 | 2×8 H100, CP8 | d1024 | F140 | K07 | succeeded |
| cg169-tr1024-65-x1-a | train4 | R05 | 1×8 H100, CP1 | d1024 | F173 | K09 | succeeded |
| cg169-tr1024-65-x1-to1024-a | train8 | R13 | 1×8 H100, CP1 | d1024 | F161 | K08 | succeeded |
| cg169-tr1024-65-x16-cool32-direct-a | train46 | R05 | 1×8 H100, CP1 | d1024 | F266 | K26 | succeeded |
| cg169-tr1024-65-x16-cool64-direct-a | train45 | R05 | 1×8 H100, CP1 | d1024 | F267 | K31 | succeeded |
| cg169-tr1024-65-x16-grow-a | train4 | R05 | 1×8 H100, CP1 | d1024 | F175 | K22 | succeeded |
| cg169-tr1024-65-x16-grow-direct-cap1p15-n2cp1-to128-b | train34 | R09 | 2×8 H100, CP1 | d1024 | F171 | K19 | succeeded |
| cg169-tr1024-65-x16-grow-direct-cap1p35-n2cp1-to128-a | train32 | R05 | 2×8 H100, CP1 | d1024 | F186 | – | killed |
| cg169-tr1024-65-x16-grow-direct-cap1p35-n2cp1-to128-b | train34 | R09 | 2×8 H100, CP1 | d1024 | F172 | K14 | succeeded |
| cg169-tr1024-65-x16-grow-direct-cap1p35-to128-a | train32 | R05 | 1×8 H100, CP1 | d1024 | F185 | – | failed |
| cg169-tr1024-65-x16-grow-direct-frozenqb-to128-a | train29 | R05 | 1×8 H100, CP1 | d1024 | F198 | K15 | succeeded |
| cg169-tr1024-65-x16-grow-direct-gattn2-to128-a | train35 | R05 | 1×8 H100, CP1 | d1024 | F189 | K16 | succeeded |
| cg169-tr1024-65-x16-grow-direct-gattn4-to128-a | train35 | R05 | 1×8 H100, CP1 | d1024 | F190 | K17 | succeeded |
| cg169-tr1024-65-x16-grow-direct-kv-to128-a | train33 | R05 | 1×8 H100, CP1 | d1024 | F184 | K18 | succeeded |
| cg169-tr1024-65-x16-grow-direct-kv-to512-a | train33 | R05 | 1×8 H100, CP1 | d1024 | F244 | K27 | succeeded |
| cg169-tr1024-65-x16-grow-direct-relabelswap-to128-a | train38 | R05 | 1×8 H100, CP1 | d1024 | F195 | K20 | succeeded |
| cg169-tr1024-65-x16-grow-direct-relabelweight-to128-a | train38 | R05 | 1×8 H100, CP1 | d1024 | F197 | K21 | succeeded |
| cg169-tr1024-65-x16-grow-direct-to1024-a | train47 | R05 | 1×8 H100, CP1 | d1024 | F155 | K11 | succeeded |
| cg169-tr1024-65-x16-grow-direct-to768-a | train23 | R05 | 1×8 H100, CP1 | d1024 | F265 | K30 | succeeded |
| cg169-tr1024-65-x16-grow-p256-to512-a | train22 | R05 | 1×8 H100, CP1 | d1024 | F251 | K28 | succeeded |
| cg169-tr1024-65-x16-grow-parent128-to640-a | train26 | R05 | 1×8 H100, CP1 | d1024 | F264 | K29 | succeeded |
| cg169-tr1024-65-x16-grow-seed169-to1024-a | train17 | R05 | 1×8 H100, CP1 | d1024 | F157 | K12 | succeeded |
| cg169-tr1024-65-x16-grow-seed169-to1429-a | train22 | R05 | 1×8 H100, CP1 | d1024 | F213 | K25 | succeeded |
| cg169-tr1024-65-x16-grow-to1024-a | train8 | R13 | 1×8 H100, CP1 | d1024 | F162 | K13 | succeeded |
| cg169-tr1024-65-x16-grow-to1429-a | train22 | R05 | 1×8 H100, CP1 | d1024 | F216 | K24 | succeeded |
| cg169-tr1024-65-x16-std-to1024-a | train10 | R05 | 1×8 H100, CP1 | d1024 | F156 | K10 | succeeded |
| cg169-tr1024-65-x16-to1429-a | train22 | R05 | 1×8 H100, CP1 | d1024 | F212 | K23 | succeeded |
| cg169-tr1024-65-x4-a | train7 | R05 | 1×8 H100, CP1 | d1024 | F200 | K36 | succeeded |
| cg169-tr1024-65-x4-direct-to768-a | train23 | R05 | 1×8 H100, CP1 | d1024 | F271 | K43 | succeeded |
| cg169-tr1024-65-x4-early-a | train13 | R05 | 1×8 H100, CP1 | d1024 | F202 | K37 | succeeded |
| cg169-tr1024-65-x4-early-to1024-a | train14 | R05 | 1×8 H100, CP1 | d1024 | F158 | K33 | succeeded |
| cg169-tr1024-65-x4-grow-direct-odds-a | train47 | R03 | 1×8 H100, CP1 | d1024 | F237 | K41 | succeeded |
| cg169-tr1024-65-x4-grow-to1024-a | train10 | R05 | 1×8 H100, CP1 | d1024 | F159 | K35 | succeeded |
| cg169-tr1024-65-x4-grow-to1429-a | train22 | R05 | 1×8 H100, CP1 | d1024 | F214 | K40 | succeeded |
| cg169-tr1024-65-x4-p256-to512-a | train22 | R05 | 1×8 H100, CP1 | d1024 | F257 | K42 | succeeded |
| cg169-tr1024-65-x4-seed169-to1024-a | train17 | R05 | 1×8 H100, CP1 | d1024 | F160 | K32 | succeeded |
| cg169-tr1024-65-x4-seed169-to1429-a | train22 | R05 | 1×8 H100, CP1 | d1024 | F215 | K39 | succeeded |
| cg169-tr1024-65-x4-to1024-a | train8 | R13 | 1×8 H100, CP1 | d1024 | F164 | K34 | succeeded |
| cg169-tr1024-65-x4-to1429-a | train22 | R05 | 1×8 H100, CP1 | d1024 | F217 | K38 | succeeded |
| cg169-tr1024-65-x8-grow-direct-odds-a | train47 | R03 | 1×8 H100, CP1 | d1024 | F238 | K44 | succeeded |
| cg169-tr1536-16-x1-a | train2 | R05 | 8×8 H100, CP1 | d1536 | F118 | – | killed |
| cg169-tr1536-16-x1-b | train2 | R09 | 8×8 H100, CP1 | d1536 | F118 | – | killed |
| cg169-tr1536-16-x1-block-a | train7 | R10 | 4×8 H100, CP1 | d1536 | F116 | K45 | succeeded |
| cg169-tr1536-16-x1-c | train6 | R09 | 4×8 H100, CP1 | d1536 | F121 | – | killed |
| cg169-tr1536-16-x1-cp4-a | train7 | R09 | 4×8 H100, CP4 | d1536 | F122 | – | killed |
| cg169-tr1536-16-x1-d | train6 | R08 | 4×8 H100, CP1 | d1536 | F121 | – | killed |
| cg169-tr1536-16-x1-gb-a | train7 | R39 | 8×4 GB200, CP1 | d1536 | F120 | – | killed |
| cg169-tr1536-16-x16-block-a | train7 | R10 | 4×8 H100, CP1 | d1536 | F117 | K46 | succeeded |
| cg169-tr1536-16-x16-gb-a | train7 | R39 | 8×4 GB200, CP1 | d1536 | F125 | – | killed |
| cg169-tr1536-262-x16-grow-to754-a | train27 | R05 | 4×8 H100, CP4 | d1536 | F148 | K47 | succeeded |
| cg169-tr1536-262-x4-to754-a | train27 | R05 | 4×8 H100, CP4 | d1536 | F149 | K48 | succeeded |
| cg169-tr1536-65-x16-cool64-direct-a | train45 | R05 | 4×8 H100, CP4 | d1536 | F270 | K55 | succeeded |
| cg169-tr1536-65-x16-grow-cp2-a | train17 | R10 | 4×8 H100, CP2 | d1536 | F252 | – | killed |
| cg169-tr1536-65-x16-grow-cp4-a | train38 | R05 | 4×8 H100, CP4 | d1536 | F254 | K52 | succeeded |
| cg169-tr1536-65-x16-grow-dense-gb-a | train20 | R39 | 4×4 GB200, CP1 | d1536 | F250 | – | killed |
| cg169-tr1536-65-x16-grow-diag-gb-a | train18 | R39 | 4×4 GB200, CP1 | d1536 | F249 | – | killed |
| cg169-tr1536-65-x16-grow-direct-cp4-a | train38 | R05 | 4×8 H100, CP4 | d1536 | F269 | K54 | succeeded |
| cg169-tr1536-65-x16-grow-direct-to2560-cp4-a | train47 | R12 | 4×8 H100, CP4 | d1536 | F233 | – | running |
| cg169-tr1536-65-x16-grow-n1-gb-a | train15 | R39 | 2×4 GB200, CP1 | d1536 | F247 | – | killed |
| cg169-tr1536-65-x16-grow-n2-gb-a | train15 | R39 | 4×4 GB200, CP1 | d1536 | F248 | – | killed |
| cg169-tr1536-65-x16-grow-nolt-cp1-a | train15 | R07 | 4×8 H100, CP1 | d1536 | F165 | – | killed |
| cg169-tr1536-65-x16-grow-serial-cp1-b | train15 | R38 | 4×8 H100, CP1 | d1536 | F167 | – | killed |
| cg169-tr1536-65-x16-grow-serial-cp1-c | train15 | R06 | 4×8 H100, CP1 | d1536 | F166 | – | killed |
| cg169-tr1536-65-x16-grow-serial-cp1-n1-a | train15 | R06 | 1×8 H100, CP1 | d1536 | F168 | – | killed |
| cg169-tr1536-65-x16-grow-sync-cp1-a | train15 | R10 | 4×8 H100, CP1 | d1536 | F169 | – | killed |
| cg169-tr1536-65-x16-std-cp1-a | train15 | R10 | 4×8 H100, CP1 | d1536 | F199 | K50 | succeeded |
| cg169-tr1536-65-x16-std-cp4-a | train38 | R05 | 4×8 H100, CP4 | d1536 | F253 | K53 | succeeded |
| cg169-tr1536-65-x16-to1024-sync-cp1-a | train15 | R10 | 4×8 H100, CP1 | d1536 | F163 | K49 | succeeded |
| cg169-tr1536-65-x4-block-a | train7 | R10 | 4×8 H100, CP4 | d1536 | F200 | – | killed |
| cg169-tr1536-65-x4-cp1-a | train13 | R10 | 4×8 H100, CP1 | d1536 | F210 | – | killed |
| cg169-tr1536-65-x4-grow-cp4-a | train38 | R05 | 4×8 H100, CP4 | d1536 | F259 | K59 | succeeded |
| cg169-tr1536-65-x4-grow-direct-odds-a | train47 | R11 | 4×8 H100, CP4 | d1536 | F152 | – | running |
| cg169-tr1536-65-x4-std-cp4-a | train38 | R05 | 4×8 H100, CP4 | d1536 | F258 | K60 | succeeded |
| cg169-tr1536-65-x4-sync-cp1-a | train15 | R10 | 4×8 H100, CP1 | d1536 | F170 | K58 | succeeded |
| cg169-tr1536-65-x4-to1024-sync-cp1-a | train15 | R10 | 4×8 H100, CP1 | d1536 | F154 | K57 | succeeded |
| cg169-tr1536-65-x8-grow-direct-odds-a | train47 | R11 | 4×8 H100, CP4 | d1536 | F153 | – | running |
| cg169-tr2048-16-x1-gb-a | train7 | R39 | 16×4 GB200, CP1 | d2048 | F119 | K61 | succeeded |
| cg169-tr2048-16-x16-gb-a | train7 | R39 | 16×4 GB200, CP1 | d2048 | F124 | K63 | succeeded |
| cg169-tr2048-16-x16-grow-to2048-gb-a | train8 | R40 | 16×4 GB200, CP1 | d2048 | F114 | K62 | succeeded |
| cg169-tr2048-16-x4-to2048-gb-a | train8 | R40 | 16×4 GB200, CP1 | d2048 | F115 | K64 | succeeded |
| cg169-tr2048-262-x16-growing-to32-gb-a | train28 | R39 | 16×4 GB200, CP4 | d2048 | F142 | – | running |
| cg169-tr2048-262-x16-inherit-quarter-to256-gb-a | train28 | R39 | 16×4 GB200, CP4 | d2048 | F141 | K66 | succeeded |
| cg169-tr2048-262-x16-inherit-to128-gb-a | train28 | R39 | 16×4 GB200, CP4 | d2048 | F138 | K65 | succeeded |
| cg169-tr2048-262-x16-inherit-to32-gb-a | train28 | R39 | 16×4 GB200, CP4 | d2048 | F143 | K67 | succeeded |
| cg169-tr2048-262-x4-standard-to32-gb-a | train28 | R39 | 16×4 GB200, CP4 | d2048 | F144 | K68 | succeeded |
| cg169-tr2048-65-x16-cool192-direct-gb-a | train45 | R39 | 16×4 GB200, CP1 | d2048 | F221 | K70 | succeeded |
| cg169-tr2048-65-x16-grow-direct-to2048-gb-a | train26 | R39 | 16×4 GB200, CP1 | d2048 | F220 | K69 | succeeded |
| cg169-tr2048-65-x16-grow-direct-to4096-gb-a | train26 | R39 | 16×4 GB200, CP1 | d2048 | F243 | K72 | succeeded |
| cg169-tr2048-65-x16-grow-to2048-gb-a | train10 | R39 | 16×4 GB200, CP1 | d2048 | F222 | K71 | succeeded |
| cg169-tr2048-65-x16-grow-to512-gb-a | train10 | R39 | 16×4 GB200, CP1 | d2048 | F246 | K74 | succeeded |
| cg169-tr2048-65-x16-to512-gb-a | train10 | R39 | 16×4 GB200, CP1 | d2048 | F245 | K73 | succeeded |
| cg169-tr2048-65-x4-grow-to512-gb-a | train10 | R39 | 16×4 GB200, CP1 | d2048 | F256 | K78 | succeeded |
| cg169-tr2048-65-x4-lr316-gb-a | train10 | R39 | 16×4 GB200, CP1 | d2048 | F201 | K75 | succeeded |
| cg169-tr2048-65-x4-to2048-gb-a | train10 | R39 | 16×4 GB200, CP1 | d2048 | F223 | K76 | succeeded |
| cg169-tr2048-65-x4-to512-gb-a | train10 | R39 | 16×4 GB200, CP1 | d2048 | F255 | K77 | succeeded |
| cg169-tr512-16-x1-a | train2 | R05 | 1×8 H100, CP1 | d512 | F118 | K79 | succeeded |
| cg169-tr512-16-x16-a | train2 | R05 | 1×8 H100, CP1 | d512 | F123 | K82 | succeeded |
| cg169-tr512-16-x16-agent-a | train7 | R05 | 1×8 H100, CP1 | d512 | F127 | K84 | succeeded |
| cg169-tr512-16-x16-dist16-a | train5 | R05 | 1×8 H100, CP1 | d512 | F128 | K80 | succeeded |
| cg169-tr512-16-x16-dist4-a | train5 | R05 | 1×8 H100, CP1 | d512 | F129 | K81 | succeeded |
| cg169-tr512-16-x16-grow-a | train4 | R05 | 1×8 H100, CP1 | d512 | F126 | K83 | succeeded |
| cg169-tr512-16-x16-lr2-a | train10 | R05 | 1×8 H100, CP1 | d512 | F130 | K85 | succeeded |
| cg169-tr512-16-x16-replay-a | train11 | R05 | 1×8 H100, CP1 | d512 | F131 | K86 | succeeded |
| cg169-tr512-16-x4-a | train4 | R05 | 1×8 H100, CP1 | d512 | F132 | K89 | succeeded |
| cg169-tr512-16-x4-grow-a | train17 | R05 | 1×8 H100, CP1 | d512 | F133 | K91 | succeeded |
| cg169-tr512-16-x4-grow-lr75-s169-a | train17 | R05 | 1×8 H100, CP1 | d512 | F134 | – | failed |
| cg169-tr512-16-x4-grow-s169-a | train17 | R05 | 1×8 H100, CP1 | d512 | F136 | K90 | succeeded |
| cg169-tr512-16-x4-std-s169-a | train17 | R05 | 1×8 H100, CP1 | d512 | F135 | K88 | succeeded |
| cg169-tr512-16-x4-to1153-a | train13 | R05 | 1×8 H100, CP1 | d512 | F113 | K87 | succeeded |
| cg169-tr512-16-x64-a | train4 | R05 | 1×8 H100, CP1 | d512 | F137 | K93 | succeeded |
| cg169-tr512-262-x16-grow-to33-a | train27 | R05 | 1×8 H100, CP4 | d512 | F145 | K94 | succeeded |
| cg169-tr512-262-x4-to33-a | train27 | R05 | 1×8 H100, CP4 | d512 | F146 | K95 | succeeded |
| cg169-tr512-65-x1-a | train2 | R05 | 1×8 H100, CP1 | d512 | F173 | K96 | succeeded |
| cg169-tr512-65-x16-a | train2 | R05 | 1×8 H100, CP1 | d512 | F174 | K97 | succeeded |
| cg169-tr512-65-x16-grow-a | train4 | R05 | 1×8 H100, CP1 | d512 | F175 | K98 | succeeded |
| cg169-tr512-65-x4-a | train4 | R05 | 1×8 H100, CP1 | d512 | F200 | K99 | succeeded |
| cg169-tr512-65-x4-full-a | train14 | R05 | 1×8 H100, CP1 | d512 | F218 | K100 | succeeded |
| cg169-tr512-65-x4-grow-full-a | train14 | R05 | 1×8 H100, CP1 | d512 | F219 | K101 | succeeded |
| cg169-tr512-65-x64-a | train4 | R05 | 1×8 H100, CP1 | d512 | F211 | K102 | succeeded |
| cg169-tr512-base-a | train1 | R02 | 1×8 H100, CP1 | d512 | F417 | – | failed |
| cg169-tr768-16-x1-a | train2 | R05 | 2×8 H100, CP1 | d768 | F118 | K103 | succeeded |
| cg169-tr768-16-x16-a | train2 | R05 | 2×8 H100, CP1 | d768 | F123 | K104 | succeeded |
| cg169-tr768-16-x16-grow-a | train7 | R05 | 2×8 H100, CP1 | d768 | F126 | K105 | succeeded |
| cg169-tr768-16-x4-a | train7 | R05 | 2×8 H100, CP1 | d768 | F132 | K106 | succeeded |
| cg169-tr768-16-x4-grow-a | train17 | R05 | 2×8 H100, CP1 | d768 | F133 | K107 | succeeded |
| cg169-tr768-262-x16-grow-to95-a | train27 | R05 | 2×8 H100, CP8 | d768 | F150 | K108 | succeeded |
| cg169-tr768-262-x4-to95-a | train27 | R05 | 2×8 H100, CP8 | d768 | F151 | K109 | succeeded |
| cg169-tr768-65-x1-a | train4 | R05 | 1×8 H100, CP1 | d768 | F173 | K110 | succeeded |
| cg169-tr768-65-x1-to384-a | train8 | R05 | 1×8 H100, CP1 | d768 | F239 | K111 | succeeded |
| cg169-tr768-65-x16-choicerestricted-a | train48 | R04 | 1×8 H100, CP1 | d768 | F179 | K114 | succeeded |
| cg169-tr768-65-x16-choiceunrestricted-a | train48 | R04 | 1×8 H100, CP1 | d768 | F180 | K115 | succeeded |
| cg169-tr768-65-x16-cool16-direct-a | train46 | R05 | 1×8 H100, CP1 | d768 | F268 | K116 | succeeded |
| cg169-tr768-65-x16-cool64-direct-a | train45 | R05 | 1×8 H100, CP1 | d768 | F267 | K147 | succeeded |
| cg169-tr768-65-x16-grow-a | train4 | R05 | 1×8 H100, CP1 | d768 | F175 | K130 | succeeded |
| cg169-tr768-65-x16-grow-direct-adam-to256-a | train25 | R05 | 1×8 H100, CP1 | d768 | F224 | K135 | succeeded |
| cg169-tr768-65-x16-grow-direct-all-to256-a | train25 | R05 | 1×8 H100, CP1 | d768 | F230 | K140 | succeeded |
| cg169-tr768-65-x16-grow-direct-bank-to256-a | train25 | R05 | 1×8 H100, CP1 | d768 | F226 | K136 | succeeded |
| cg169-tr768-65-x16-grow-direct-both-to256-a | train25 | R05 | 1×8 H100, CP1 | d768 | F227 | K137 | succeeded |
| cg169-tr768-65-x16-grow-direct-cap1p35-to128-a | train32 | R05 | 1×8 H100, CP1 | d768 | F185 | K112 | succeeded |
| cg169-tr768-65-x16-grow-direct-cap1p5-to128-a | train32 | R05 | 1×8 H100, CP1 | d768 | F187 | K113 | succeeded |
| cg169-tr768-65-x16-grow-direct-dadaptive-to128-a | train30 | R05 | 1×8 H100, CP1 | d768 | F181 | K117 | succeeded |
| cg169-tr768-65-x16-grow-direct-dce-to128-a | train30 | R05 | 1×8 H100, CP1 | d768 | F182 | K118 | succeeded |
| cg169-tr768-65-x16-grow-direct-dconstant-to128-a | train31 | R05 | 1×8 H100, CP1 | d768 | F183 | K119 | succeeded |
| cg169-tr768-65-x16-grow-direct-frozenqb-to128-a | train29 | R05 | 1×8 H100, CP1 | d768 | F198 | K120 | succeeded |
| cg169-tr768-65-x16-grow-direct-gattn0p5-to128-a | train35 | R05 | 1×8 H100, CP1 | d768 | F188 | K121 | succeeded |
| cg169-tr768-65-x16-grow-direct-gattn2-to128-a | train35 | R05 | 1×8 H100, CP1 | d768 | F189 | K122 | succeeded |
| cg169-tr768-65-x16-grow-direct-gattn2-to256-a | train35 | R05 | 1×8 H100, CP1 | d768 | F228 | K138 | succeeded |
| cg169-tr768-65-x16-grow-direct-gattn4-to128-a | train35 | R05 | 1×8 H100, CP1 | d768 | F190 | K123 | succeeded |
| cg169-tr768-65-x16-grow-direct-gattn4-to256-a | train35 | R05 | 1×8 H100, CP1 | d768 | F229 | K139 | succeeded |
| cg169-tr768-65-x16-grow-direct-hgradaligned-to128-a | train39 | R05 | 1×8 H100, CP1 | d768 | F191 | K124 | succeeded |
| cg169-tr768-65-x16-grow-direct-hgradrotated-to128-a | train39 | R05 | 1×8 H100, CP1 | d768 | F192 | K125 | succeeded |
| cg169-tr768-65-x16-grow-direct-qgate0p1-to128-a | train37 | R05 | 1×8 H100, CP1 | d768 | F194 | K126 | succeeded |
| cg169-tr768-65-x16-grow-direct-qgatem0p1-to128-a | train37 | R05 | 1×8 H100, CP1 | d768 | F193 | K127 | succeeded |
| cg169-tr768-65-x16-grow-direct-relabelswap-to128-a | train38 | R05 | 1×8 H100, CP1 | d768 | F195 | K128 | succeeded |
| cg169-tr768-65-x16-grow-direct-relabelweight-to128-a | train38 | R05 | 1×8 H100, CP1 | d768 | F197 | K129 | succeeded |
| cg169-tr768-65-x16-grow-direct-s65537-a | train49 | R03 | 1×8 H100, CP1 | d768 | F225 | K134 | succeeded |
| cg169-tr768-65-x16-grow-direct-to768-a | train23 | R05 | 1×8 H100, CP1 | d768 | F265 | K148 | succeeded |
| cg169-tr768-65-x16-grow-intact-u128-a | intact4 | R05 | 1×8 H100, CP1 | d768 | F177 | K131 | succeeded |
| cg169-tr768-65-x16-grow-natural-u128-a | intact4 | R05 | 1×8 H100, CP1 | d768 | F178 | K132 | succeeded |
| cg169-tr768-65-x16-grow-p256-to512-a | train22 | R05 | 1×8 H100, CP1 | d768 | F251 | K143 | succeeded |
| cg169-tr768-65-x16-grow-parent128-to640-a | train26 | R05 | 1×8 H100, CP1 | d768 | F264 | K146 | succeeded |
| cg169-tr768-65-x16-grow-row-a | train21 | R05 | 1×8 H100, CP1 | d768 | F176 | K133 | succeeded |
| cg169-tr768-65-x16-grow-to384-a | train8 | R05 | 1×8 H100, CP1 | d768 | F240 | K142 | succeeded |
| cg169-tr768-65-x16-grow-to534-a | train22 | R05 | 1×8 H100, CP1 | d768 | F261 | K145 | succeeded |
| cg169-tr768-65-x16-to384-a | train10 | R05 | 1×8 H100, CP1 | d768 | F234 | K141 | succeeded |
| cg169-tr768-65-x16-to534-a | train22 | R05 | 1×8 H100, CP1 | d768 | F260 | K144 | succeeded |
| cg169-tr768-65-x4-a | train7 | R05 | 1×8 H100, CP1 | d768 | F200 | K149 | succeeded |
| cg169-tr768-65-x4-direct-to768-a | train23 | R05 | 1×8 H100, CP1 | d768 | F271 | K164 | succeeded |
| cg169-tr768-65-x4-early-a | train13 | R05 | 1×8 H100, CP1 | d768 | F202 | K150 | succeeded |
| cg169-tr768-65-x4-grow-a | train7 | R05 | 1×8 H100, CP1 | d768 | F203 | K151 | succeeded |
| cg169-tr768-65-x4-grow-direct-odds-a | train47 | R03 | 1×8 H100, CP1 | d768 | F231 | K156 | succeeded |
| cg169-tr768-65-x4-grow-pool262144-a | train16 | R05 | 1×8 H100, CP1 | d768 | F205 | K152 | succeeded |
| cg169-tr768-65-x4-grow-prefix4-a | train24 | R05 | 1×8 H100, CP1 | d768 | F206 | K153 | succeeded |
| cg169-tr768-65-x4-grow-row-a | train21 | R05 | 1×8 H100, CP1 | d768 | F204 | K154 | succeeded |
| cg169-tr768-65-x4-grow-seed169-a | train12 | R05 | 1×8 H100, CP1 | d768 | F236 | K159 | succeeded |
| cg169-tr768-65-x4-grow-tail3-a | train12 | R05 | 1×8 H100, CP1 | d768 | F208 | K155 | succeeded |
| cg169-tr768-65-x4-grow-to384-a | train10 | R05 | 1×8 H100, CP1 | d768 | F242 | K160 | succeeded |
| cg169-tr768-65-x4-grow-to534-a | train22 | R05 | 1×8 H100, CP1 | d768 | F262 | K163 | succeeded |
| cg169-tr768-65-x4-p256-to512-a | train22 | R05 | 1×8 H100, CP1 | d768 | F257 | K161 | succeeded |
| cg169-tr768-65-x4-seed169-a | train12 | R05 | 1×8 H100, CP1 | d768 | F235 | K157 | succeeded |
| cg169-tr768-65-x4-to384-a | train8 | R05 | 1×8 H100, CP1 | d768 | F241 | K158 | succeeded |
| cg169-tr768-65-x4-to534-a | train22 | R05 | 1×8 H100, CP1 | d768 | F263 | K162 | succeeded |
| cg169-tr768-65-x8-grow-direct-odds-a | train47 | R03 | 1×8 H100, CP1 | d768 | F232 | K165 | succeeded |

## Attention fits

| Job | Snapshot | Profile | Cmd | Size | Flags | K/STEP | State |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cg169-ga-fit-d768-high-a | adapter4 | R29 | GT | d768 | F365 | K148/11548 | succeeded |
| cg169-ga-fit-d768-low-a | adapter4 | R29 | GT | d768 | F364 | K148/11548 | succeeded |
| cg169-ga-fit-d768-smoke-a | adapter4 | R29 | GT | d768 | F363 | K148/11548 | succeeded |
| cg169-qa-fit-d768-h-a | adapter2 | R35 | F | d768 | F59 | K151/14897 | succeeded |
| cg169-qa-fit-d768-l-a | adapter2 | R35 | F | d768 | F58 | K151/14897 | succeeded |
| cg169-qa-fit-d768-s-a | adapter2 | R35 | F | d768 | F60 | K151/14897 | succeeded |
| cg169-sb-fit-d2048-4-u512-a | train42 | R18 | BT | d2048 | F362 | K77/223348 | succeeded |
| cg169-sb-fit-d2048-4-u512-cal | train43 | R18 | CT | d2048 | – | K77/223348 | succeeded |
| cg169-sb-fit-d2048-4-u512-knn | train47 | R18 | JT | d2048 | – | K77/223348 | succeeded |
| cg169-sb-fit-d768-16gd4k-u128-a | train42 | R25 | BT | d768 | F286 | K148/11548 | succeeded |
| cg169-sb-fit-d768-16gd4k-u128-cal | train43 | R25 | CT | d768 | F283 | K148/11548 | succeeded |
| cg169-sb-fit-d768-16gd4k-u128-knn | train47 | R25 | JT | d768 | F283 | K148/11548 | succeeded |

## CPU checks

| Job | Snapshot | Profile | Cmd | Size | Flags | State |
| --- | --- | --- | --- | --- | --- | --- |
| cg169-audit-pool-d768-a | train17 | R01 | P | d768 | F415 | succeeded |
| cg169-audit-prefix-d768-f4-a | train24 | R14 | A | d768 | F207 | succeeded |
| cg169-audit-relabel-d768-a | train38 | R14 | A | d768 | F196 | succeeded |
| cg169-audit-tail-d768-a | train12 | R14 | A | d768 | F209 | succeeded |
| cg169-icheck-d768-u128-a | intact4 | R01 | I | d768 | F414 | succeeded |
| cg169-natural-s171-2048-a | intact1 | R01 | N | - | F367 | failed |
| cg169-natural-s171-2048-b | intact2 | R01 | N | - | F367 | succeeded |
| cg169-qa-rows-s170-a | adapter1 | R01 | R | d768 | F366 | succeeded |
| cg169-slots-d768-u128-a | intact3 | R01 | H | d768 | F416 | succeeded |

## Evaluation attempts

| Job | Snapshot | Profile | Cmd | Panel | Size | Stage | Flags | K/STEP | State |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cg169-agdev-d1024-65x16gd4k-u128-a | eval12 | R33 | G | D04 | d1024 | ctx65k | F284 | K30/30680 | succeeded |
| cg169-agdev-d1024-65x16gd4kgattn2-u128-a | eval12 | R33 | G | D04 | d1024 | ctx65k | F284 | K16/30680 | succeeded |
| cg169-agdev-d1024-65x16gd4kgattn4-u128-a | eval12 | R33 | G | D04 | d1024 | ctx65k | F284 | K17/30680 | succeeded |
| cg169-agdev-d1024-65x16gd4kpeerhalf-u128-a | train41 | R33 | Z | D04 | d1024 | ctx65k | F88 | K20/30680 | succeeded |
| cg169-agdev-d1024-65x16gd4krelabelswap-u128-a | eval12 | R33 | G | D04 | d1024 | ctx65k | F284 | K20/30680 | succeeded |
| cg169-agdev-d1024-65x16gd4krelabelweight-u128-a | eval12 | R33 | G | D04 | d1024 | ctx65k | F284 | K21/30680 | succeeded |
| cg169-agdev-d1024-65x16gr-u1024-a | eval12 | R28 | G | D04 | d1024 | ctx65k | F303 | K13/40536 | succeeded |
| cg169-agdev-d1024-65x16gr-u128-a | eval12 | R28 | G | D04 | d1024 | ctx65k | F303 | K22/39640 | succeeded |
| cg169-agdev-d1024-65x16gr-u256-a | eval12 | R28 | G | D04 | d1024 | ctx65k | F303 | K13/39768 | succeeded |
| cg169-agdev-d1024-65x16gr-u512-a | eval12 | R28 | G | D04 | d1024 | ctx65k | F303 | K13/40024 | succeeded |
| cg169-agdev-d1024-65x16gsr-u1024-a | eval12 | R28 | G | D04 | d1024 | ctx65k | F303 | K12/40536 | succeeded |
| cg169-agdev-d1024-65x16gsr-u1429-a | eval12 | R28 | G | D04 | d1024 | ctx65k | F303 | K25/40941 | succeeded |
| cg169-agdev-d1024-65x4-u1024-a | eval12 | R28 | G | D04 | d1024 | ctx65k | F16 | K34/40536 | succeeded |
| cg169-agdev-d1024-65x4-u128-a | eval12 | R28 | G | D04 | d1024 | ctx65k | F16 | K36/39640 | succeeded |
| cg169-agdev-d1024-65x4-u256-a | eval12 | R28 | G | D04 | d1024 | ctx65k | F16 | K34/39768 | succeeded |
| cg169-agdev-d1024-65x4-u512-a | eval12 | R28 | G | D04 | d1024 | ctx65k | F16 | K34/40024 | succeeded |
| cg169-agdev-d1024-65x4s-u1024-a | eval12 | R28 | G | D04 | d1024 | ctx65k | F16 | K32/40536 | succeeded |
| cg169-agdev-d1024-65x4s-u1429-a | eval12 | R28 | G | D04 | d1024 | ctx65k | F16 | K39/40941 | succeeded |
| cg169-agdev-d2048-16x16g-u2048-a | eval12 | R18 | G | D04 | d2048 | ctx16k | F274 | K62/222836 | succeeded |
| cg169-agdev-d2048-16x4-u2048-a | eval12 | R18 | G | D04 | d2048 | ctx16k | F15 | K64/222836 | succeeded |
| cg169-agdev-d2048-65x16gd4k-u1024-a | eval12 | R18 | G | D04 | d2048 | ctx65k | F284 | K69/221812 | succeeded |
| cg169-agdev-d2048-65x16gd4k-u128-a | eval12 | R18 | G | D04 | d2048 | ctx65k | F284 | K69/220916 | succeeded |
| cg169-agdev-d2048-65x16gd4k-u2048-a | eval12 | R18 | G | D04 | d2048 | ctx65k | F284 | K69/222836 | succeeded |
| cg169-agdev-d2048-65x16gd4k-u256-a | eval12 | R18 | G | D04 | d2048 | ctx65k | F284 | K69/221044 | succeeded |
| cg169-agdev-d2048-65x16gd4k-u4096-a | eval12 | R18 | G | D04 | d2048 | ctx65k | F284 | K72/224884 | succeeded |
| cg169-agdev-d2048-65x16gd4k-u512-a | eval12 | R18 | G | D04 | d2048 | ctx65k | F284 | K69/221300 | succeeded |
| cg169-agdev-d2048-65x16gr-u1024-a | eval12 | R18 | G | D04 | d2048 | ctx65k | F303 | K71/223860 | succeeded |
| cg169-agdev-d2048-65x16gr-u128-a | eval12 | R18 | G | D04 | d2048 | ctx65k | F303 | K74/222964 | succeeded |
| cg169-agdev-d2048-65x16gr-u2048-a | eval12 | R18 | G | D04 | d2048 | ctx65k | F303 | K71/224884 | succeeded |
| cg169-agdev-d2048-65x16gr-u256-a | eval12 | R18 | G | D04 | d2048 | ctx65k | F303 | K74/223092 | succeeded |
| cg169-agdev-d2048-65x16gr-u512-a | eval12 | R18 | G | D04 | d2048 | ctx65k | F303 | K74/223348 | succeeded |
| cg169-agdev-d2048-65x4-u128-a | eval12 | R18 | G | D04 | d2048 | ctx65k | F16 | K77/222964 | succeeded |
| cg169-agdev-d2048-65x4-u256-a | eval12 | R18 | G | D04 | d2048 | ctx65k | F16 | K77/223092 | succeeded |
| cg169-agdev-d2048-65x4-u512-a | eval12 | R18 | G | D04 | d2048 | ctx65k | F16 | K77/223348 | succeeded |
| cg169-agdev-d768-65x16gd4k-u128-a | eval12 | R33 | G | D04 | d768 | ctx65k | F284 | K148/11548 | succeeded |
| cg169-agdev-d768-65x16gd4kgattn2-u128-a | eval12 | R33 | G | D04 | d768 | ctx65k | F284 | K122/11548 | succeeded |
| cg169-agdev-d768-65x16gd4kgattn4-u128-a | eval12 | R33 | G | D04 | d768 | ctx65k | F284 | K123/11548 | succeeded |
| cg169-agdev-d768-65x16gd4kpeerhalf-u128-a | train41 | R33 | Z | D04 | d768 | ctx65k | F105 | K128/11548 | succeeded |
| cg169-agdev-d768-65x16gd4kpeerwhalf-u128-a | train41 | R33 | Z | D04 | d768 | ctx65k | F111 | K129/11548 | succeeded |
| cg169-agdev-d768-65x16gd4krelabelswap-u128-a | eval12 | R33 | G | D04 | d768 | ctx65k | F284 | K128/11548 | succeeded |
| cg169-agdev-d768-65x16gd4krelabelweight-u128-a | eval12 | R33 | G | D04 | d768 | ctx65k | F284 | K129/11548 | succeeded |
| cg169-agdev-d768-65x16gr-u128-a | eval12 | R33 | G | D04 | d768 | ctx65k | F303 | K130/14897 | succeeded |
| cg169-agdev-d768-65x16gr-u256-a | eval12 | R33 | G | D04 | d768 | ctx65k | F303 | K142/15025 | succeeded |
| cg169-agdev-d768-65x16gr-u512-a | eval12 | R33 | G | D04 | d768 | ctx65k | F303 | K145/15281 | succeeded |
| cg169-agdev-d768-65x4-u128-a | eval12 | R33 | G | D04 | d768 | ctx65k | F16 | K149/14897 | succeeded |
| cg169-agdev-d768-65x4-u256-a | eval12 | R33 | G | D04 | d768 | ctx65k | F16 | K158/15025 | succeeded |
| cg169-agdev-d768-65x4-u512-a | eval12 | R33 | G | D04 | d768 | ctx65k | F16 | K162/15281 | succeeded |
| cg169-agdev-q2b-a | eval12 | R34 | G | D04 | 2B | qwen | F16 | – | succeeded |
| cg169-agdev-q35-a | eval12 | R15 | G | D04 | 35B-A3B | qwen | F16 | – | succeeded |
| cg169-b262-d1024-262-a | eval11 | R35 | M | D11 | d1024 | ctx262k | – | – | succeeded |
| cg169-b262-d1024-262x16g-u128-a | eval11 | R35 | M | D11 | d1024 | ctx262k | F361 | K05/41069 | succeeded |
| cg169-b262-d1024-262x16g-u16-a | eval11 | R35 | M | D11 | d1024 | ctx262k | F361 | K05/40957 | succeeded |
| cg169-b262-d1024-262x16g-u254-a | eval11 | R35 | M | D11 | d1024 | ctx262k | F361 | K05/41195 | succeeded |
| cg169-b262-d1024-262x16g-u32-a | eval11 | R35 | M | D11 | d1024 | ctx262k | F361 | K05/40973 | succeeded |
| cg169-b262-d1024-262x16g-u4-a | eval11 | R35 | M | D11 | d1024 | ctx262k | F361 | K05/40945 | succeeded |
| cg169-b262-d1024-262x16g-u64-a | eval11 | R35 | M | D11 | d1024 | ctx262k | F361 | K05/41005 | succeeded |
| cg169-b262-d1024-262x16g-u8-a | eval11 | R35 | M | D11 | d1024 | ctx262k | F361 | K05/40949 | succeeded |
| cg169-b262-d1024-262x16glr4-u16-a | eval11 | R24 | M | D11 | d1024 | ctx262k | F361 | K06/40957 | succeeded |
| cg169-b262-d1024-262x16glr4-u32-a | eval11 | R24 | M | D11 | d1024 | ctx262k | F361 | K06/40973 | succeeded |
| cg169-b262-d1024-262x16glr4-u4-a | eval11 | R24 | M | D11 | d1024 | ctx262k | F361 | K06/40945 | succeeded |
| cg169-b262-d1024-262x16glr4-u64-a | eval11 | R24 | M | D11 | d1024 | ctx262k | F361 | K06/41005 | succeeded |
| cg169-b262-d1024-262x16glr4-u8-a | eval11 | R24 | M | D11 | d1024 | ctx262k | F361 | K06/40949 | succeeded |
| cg169-b262-d1024-262x4-u128-a | eval11 | R35 | M | D11 | d1024 | ctx262k | – | K07/41069 | succeeded |
| cg169-b262-d1024-262x4-u16-a | eval11 | R35 | M | D11 | d1024 | ctx262k | – | K07/40957 | succeeded |
| cg169-b262-d1024-262x4-u254-a | eval11 | R35 | M | D11 | d1024 | ctx262k | – | K07/41195 | succeeded |
| cg169-b262-d1024-262x4-u32-a | eval11 | R35 | M | D11 | d1024 | ctx262k | – | K07/40973 | succeeded |
| cg169-b262-d1024-262x4-u4-a | eval11 | R35 | M | D11 | d1024 | ctx262k | – | K07/40945 | succeeded |
| cg169-b262-d1024-262x4-u64-a | eval11 | R35 | M | D11 | d1024 | ctx262k | – | K07/41005 | succeeded |
| cg169-b262-d1024-262x4-u8-a | eval11 | R35 | M | D11 | d1024 | ctx262k | – | K07/40949 | succeeded |
| cg169-b262-d1024-65-a | eval11 | R35 | M | D11 | d1024 | ctx65k | – | – | succeeded |
| cg169-b262-d1024-65l200-a | eval11 | R35 | M | D11 | d1024 | ctx65k | F361 | – | succeeded |
| cg169-b262-d1024-65pub-a | eval11 | R35 | M | D11 | d1024 | ctx65k | F360 | – | succeeded |
| cg169-b262-d1024-65x16g-u1429-a | eval11 | R29 | M | D11 | d1024 | ctx65k | F283 | K25/40941 | succeeded |
| cg169-b262-d1024-65x4-u1429-a | eval11 | R29 | M | D11 | d1024 | ctx65k | – | K39/40941 | succeeded |
| cg169-b262-d1024-65x4l-u1429-a | eval11 | R29 | M | D11 | d1024 | ctx65k | F79 | K39/40941 | succeeded |
| cg169-b262-d1536-262-a | eval8 | R29 | M | D11 | d1536 | ctx262k | – | – | succeeded |
| cg169-b262-d1536-262x16g-u128-a | eval11 | R29 | M | D11 | d1536 | ctx262k | F361 | K47/121759 | succeeded |
| cg169-b262-d1536-262x16g-u16-a | eval11 | R29 | M | D11 | d1536 | ctx262k | F361 | K47/121647 | succeeded |
| cg169-b262-d1536-262x16g-u256-a | eval11 | R29 | M | D11 | d1536 | ctx262k | F361 | K47/121887 | succeeded |
| cg169-b262-d1536-262x16g-u32-a | eval11 | R29 | M | D11 | d1536 | ctx262k | F361 | K47/121663 | succeeded |
| cg169-b262-d1536-262x16g-u4-a | eval11 | R29 | M | D11 | d1536 | ctx262k | F361 | K47/121635 | succeeded |
| cg169-b262-d1536-262x16g-u512-a | eval11 | R29 | M | D11 | d1536 | ctx262k | F361 | K47/122143 | succeeded |
| cg169-b262-d1536-262x16g-u64-a | eval11 | R29 | M | D11 | d1536 | ctx262k | F361 | K47/121695 | succeeded |
| cg169-b262-d1536-262x16g-u754-a | eval11 | R29 | M | D11 | d1536 | ctx262k | F361 | K47/122385 | succeeded |
| cg169-b262-d1536-262x16g-u754-e100-a | eval11 | R29 | M | D11 | d1536 | ctx262k | F358 | K47/122385 | succeeded |
| cg169-b262-d1536-262x16g-u8-a | eval11 | R29 | M | D11 | d1536 | ctx262k | F361 | K47/121639 | succeeded |
| cg169-b262-d1536-262x4-u128-a | eval11 | R29 | M | D11 | d1536 | ctx262k | – | K48/121759 | succeeded |
| cg169-b262-d1536-262x4-u16-a | eval11 | R29 | M | D11 | d1536 | ctx262k | – | K48/121647 | succeeded |
| cg169-b262-d1536-262x4-u256-a | eval11 | R29 | M | D11 | d1536 | ctx262k | – | K48/121887 | succeeded |
| cg169-b262-d1536-262x4-u32-a | eval11 | R29 | M | D11 | d1536 | ctx262k | – | K48/121663 | succeeded |
| cg169-b262-d1536-262x4-u4-a | eval11 | R29 | M | D11 | d1536 | ctx262k | – | K48/121635 | succeeded |
| cg169-b262-d1536-262x4-u512-a | eval11 | R29 | M | D11 | d1536 | ctx262k | – | K48/122143 | succeeded |
| cg169-b262-d1536-262x4-u64-a | eval11 | R29 | M | D11 | d1536 | ctx262k | – | K48/121695 | succeeded |
| cg169-b262-d1536-262x4-u754-a | eval11 | R29 | M | D11 | d1536 | ctx262k | – | K48/122385 | succeeded |
| cg169-b262-d1536-262x4-u754-e100-a | eval11 | R29 | M | D11 | d1536 | ctx262k | F358 | K48/122385 | succeeded |
| cg169-b262-d1536-262x4-u8-a | eval11 | R29 | M | D11 | d1536 | ctx262k | – | K48/121639 | succeeded |
| cg169-b262-d1536-65-a | eval8 | R29 | M | D11 | d1536 | ctx65k | – | – | succeeded |
| cg169-b262-d1536-65e100-a | eval11 | R29 | M | D11 | d1536 | ctx65k | F358 | – | succeeded |
| cg169-b262-d1536-65l200-a | eval8 | R29 | M | D11 | d1536 | ctx65k | F79 | – | succeeded |
| cg169-b262-d1536-65pub-a | eval11 | R29 | M | D11 | d1536 | ctx65k | F360 | – | succeeded |
| cg169-b262-d2048-262x16ih-u128-a | eval11 | R19 | M | D11 | d2048 | ctx262k | F283 | K65/225012 | succeeded |
| cg169-b262-d2048-262x16ih-u16-a | eval11 | R19 | M | D11 | d2048 | ctx262k | F283 | K67/224900 | succeeded |
| cg169-b262-d2048-262x16ih-u32-a | eval11 | R19 | M | D11 | d2048 | ctx262k | F283 | K67/224916 | succeeded |
| cg169-b262-d2048-262x16ih-u64-a | eval11 | R19 | M | D11 | d2048 | ctx262k | F283 | K65/224948 | succeeded |
| cg169-b262-d2048-262x16ih-u8-a | eval11 | R19 | M | D11 | d2048 | ctx262k | F283 | K67/224892 | succeeded |
| cg169-b262-d2048-262x16q-u128-a | eval11 | R19 | M | D11 | d2048 | ctx262k | F283 | K66/225012 | succeeded |
| cg169-b262-d2048-262x16q-u16-a | eval11 | R19 | M | D11 | d2048 | ctx262k | F283 | K66/224900 | succeeded |
| cg169-b262-d2048-262x16q-u256-a | eval11 | R19 | M | D11 | d2048 | ctx262k | F283 | K66/225140 | succeeded |
| cg169-b262-d2048-262x16q-u32-a | eval11 | R19 | M | D11 | d2048 | ctx262k | F283 | K66/224916 | succeeded |
| cg169-b262-d2048-262x16q-u64-a | eval11 | R19 | M | D11 | d2048 | ctx262k | F283 | K66/224948 | succeeded |
| cg169-b262-d2048-262x16q-u8-a | eval11 | R19 | M | D11 | d2048 | ctx262k | F283 | K66/224892 | succeeded |
| cg169-b262-d2048-262x4-u32-a | eval11 | R19 | M | D11 | d2048 | ctx262k | – | K68/224916 | running |
| cg169-b262-d2048-262x4-u32-ih-a | eval11 | R19 | M | D11 | d2048 | ctx262k | F283 | K68/224916 | running |
| cg169-b262-d2048-65er-a | eval11 | R19 | M | D11 | d2048 | ctx262k | F302 | K71/224884 | succeeded |
| cg169-b262-d2048-65ih-a | eval11 | R19 | M | D11 | d2048 | ctx262k | F283 | K71/224884 | succeeded |
| cg169-b262-d2048-65ih-recentn125-a | train34 | R19 | M | D11 | d2048 | ctx262k | F287 | K71/224884 | succeeded |
| cg169-b262-d2048-65ih-recentp125-a | train34 | R19 | M | D11 | d2048 | ctx262k | F288 | K71/224884 | succeeded |
| cg169-b262-d2048-65ih-slope0-a | eval20 | R19 | M | D11 | d2048 | ctx262k | F299 | K71/224884 | succeeded |
| cg169-b262-d2048-65ih-slope100-a | eval20 | R19 | M | D11 | d2048 | ctx262k | F300 | K71/224884 | succeeded |
| cg169-b262-d2048-65ih-slope300-a | eval20 | R19 | M | D11 | d2048 | ctx262k | F301 | K71/224884 | succeeded |
| cg169-b262-d2048-65l200-a | eval11 | R19 | M | D11 | d2048 | ctx262k | F361 | K71/224884 | succeeded |
| cg169-b262-d2048-65pub-a | eval11 | R19 | M | D11 | d2048 | ctx262k | F360 | K71/224884 | succeeded |
| cg169-b262-d2048-65x16g-u512-a | eval11 | R19 | M | D11 | d2048 | ctx65k | F283 | K74/223348 | succeeded |
| cg169-b262-d2048-65x4-u512-a | eval11 | R19 | M | D11 | d2048 | ctx65k | – | K77/223348 | succeeded |
| cg169-b262-d2048-65x4l-u512-a | eval11 | R19 | M | D11 | d2048 | ctx65k | F79 | K77/223348 | succeeded |
| cg169-b262-d512-262-a | eval11 | R35 | M | D11 | d512 | ctx262k | – | – | succeeded |
| cg169-b262-d512-262x16g-u16-a | eval11 | R35 | M | D11 | d512 | ctx262k | F361 | K94/5283 | succeeded |
| cg169-b262-d512-262x16g-u32-a | eval11 | R35 | M | D11 | d512 | ctx262k | F361 | K94/5299 | succeeded |
| cg169-b262-d512-262x16g-u33-a | eval11 | R35 | M | D11 | d512 | ctx262k | F361 | K94/5300 | succeeded |
| cg169-b262-d512-262x16g-u4-a | eval11 | R35 | M | D11 | d512 | ctx262k | F361 | K94/5271 | succeeded |
| cg169-b262-d512-262x16g-u8-a | eval11 | R35 | M | D11 | d512 | ctx262k | F361 | K94/5275 | succeeded |
| cg169-b262-d512-262x4-u16-a | eval11 | R35 | M | D11 | d512 | ctx262k | – | K95/5283 | succeeded |
| cg169-b262-d512-262x4-u32-a | eval11 | R35 | M | D11 | d512 | ctx262k | – | K95/5299 | succeeded |
| cg169-b262-d512-262x4-u33-a | eval11 | R35 | M | D11 | d512 | ctx262k | – | K95/5300 | succeeded |
| cg169-b262-d512-262x4-u4-a | eval11 | R35 | M | D11 | d512 | ctx262k | – | K95/5271 | succeeded |
| cg169-b262-d512-262x4-u8-a | eval11 | R35 | M | D11 | d512 | ctx262k | – | K95/5275 | succeeded |
| cg169-b262-d512-65-a | eval11 | R35 | M | D11 | d512 | ctx65k | – | – | succeeded |
| cg169-b262-d512-65l200-a | eval11 | R35 | M | D11 | d512 | ctx65k | F361 | – | succeeded |
| cg169-b262-d512-65pub-a | eval11 | R35 | M | D11 | d512 | ctx65k | F360 | – | succeeded |
| cg169-b262-d768-262-a | eval11 | R35 | M | D11 | d768 | ctx262k | – | – | succeeded |
| cg169-b262-d768-262x16g-u16-a | eval11 | R35 | M | D11 | d768 | ctx262k | F361 | K108/15319 | succeeded |
| cg169-b262-d768-262x16g-u32-a | eval11 | R35 | M | D11 | d768 | ctx262k | F361 | K108/15335 | succeeded |
| cg169-b262-d768-262x16g-u4-a | eval11 | R35 | M | D11 | d768 | ctx262k | F361 | K108/15307 | succeeded |
| cg169-b262-d768-262x16g-u64-a | eval11 | R35 | M | D11 | d768 | ctx262k | F361 | K108/15367 | succeeded |
| cg169-b262-d768-262x16g-u8-a | eval11 | R35 | M | D11 | d768 | ctx262k | F361 | K108/15311 | succeeded |
| cg169-b262-d768-262x16g-u95-a | eval11 | R35 | M | D11 | d768 | ctx262k | F361 | K108/15398 | succeeded |
| cg169-b262-d768-262x4-u16-a | eval11 | R35 | M | D11 | d768 | ctx262k | – | K109/15319 | succeeded |
| cg169-b262-d768-262x4-u32-a | eval11 | R35 | M | D11 | d768 | ctx262k | – | K109/15335 | succeeded |
| cg169-b262-d768-262x4-u4-a | eval11 | R35 | M | D11 | d768 | ctx262k | – | K109/15307 | succeeded |
| cg169-b262-d768-262x4-u64-a | eval11 | R35 | M | D11 | d768 | ctx262k | – | K109/15367 | succeeded |
| cg169-b262-d768-262x4-u8-a | eval11 | R35 | M | D11 | d768 | ctx262k | – | K109/15311 | succeeded |
| cg169-b262-d768-262x4-u95-a | eval11 | R35 | M | D11 | d768 | ctx262k | – | K109/15398 | succeeded |
| cg169-b262-d768-65-a | eval11 | R35 | M | D11 | d768 | ctx65k | – | – | succeeded |
| cg169-b262-d768-65l200-a | eval11 | R35 | M | D11 | d768 | ctx65k | F361 | – | succeeded |
| cg169-b262-d768-65pub-a | eval11 | R35 | M | D11 | d768 | ctx65k | F360 | – | succeeded |
| cg169-b262-q2b-tok | eval19 | R36 | M | D11 | 2B | qwen | F375 | – | succeeded |
| cg169-b262-q35-a | eval11 | R16 | M | D11 | 35B-A3B | qwen | F09 | – | failed |
| cg169-b262-q35-b | eval19 | R16 | M | D11 | 35B-A3B | qwen | F09 | – | succeeded |
| cg169-bias65-d1024-65x16gr-u1024-a | bias1 | R35 | B | D02 | d1024 | ctx65k | F318 | K13/40536 | succeeded |
| cg169-bias65-d2048-65x16gr-u512-a | bias1 | R19 | B | D02 | d2048 | ctx65k | F318 | K74/223348 | succeeded |
| cg169-bias65-d2048-65x4-u512-a | bias1 | R19 | B | D02 | d2048 | ctx65k | F379 | K77/223348 | succeeded |
| cg169-bias65-d768-65x4gr-u128-a | bias1 | R35 | B | D02 | d768 | ctx65k | F318 | K151/14897 | succeeded |
| cg169-biasa65-d2048-65x16gr-u512-a | bias1 | R19 | B | D03 | d2048 | ctx65k | F310 | K74/223348 | succeeded |
| cg169-biasa65-d2048-65x4-u512-a | bias1 | R19 | B | D03 | d2048 | ctx65k | F369 | K77/223348 | succeeded |
| cg169-c16-d1536-16-a | eval8 | R29 | C | D05 | d1536 | ctx16k | – | – | succeeded |
| cg169-c16-d1536-262-a | eval8 | R29 | C | D05 | d1536 | ctx262k | – | – | succeeded |
| cg169-c16-d1536-4-a | eval8 | R29 | C | D05 | d1536 | ctx4k | – | – | succeeded |
| cg169-c16-d1536-65-a | eval8 | R29 | C | D05 | d1536 | ctx65k | – | – | succeeded |
| cg169-c16-q08-a | eval8 | R36 | C | D05 | 0.8B | qwen | – | – | succeeded |
| cg169-c16-q2b-a | eval8 | R36 | C | D05 | 2B | qwen | – | – | succeeded |
| cg169-c65-d1536-16-a | eval8 | R29 | C | D06 | d1536 | ctx16k | – | – | succeeded |
| cg169-c65-d1536-16l200-a | eval8 | R29 | C | D06 | d1536 | ctx16k | F69 | – | succeeded |
| cg169-c65-d1536-262-a | eval8 | R29 | C | D06 | d1536 | ctx262k | – | – | succeeded |
| cg169-c65-d1536-65-a | eval8 | R29 | C | D06 | d1536 | ctx65k | – | – | succeeded |
| cg169-c65-q08-a | eval8 | R36 | C | D06 | 0.8B | qwen | – | – | succeeded |
| cg169-c65-q2b-a | eval8 | R36 | C | D06 | 2B | qwen | – | – | succeeded |
| cg169-cache65-d1024-65x16gr-u1024-a | cache3 | R35 | M | D02 | d1024 | ctx65k | F308 | K13/40536 | succeeded |
| cg169-cache65-d1024-65x4-u1024-a | cache3 | R35 | M | D02 | d1024 | ctx65k | F26 | K34/40536 | succeeded |
| cg169-cache65-d2048-65x16gr-u512-a | cache3 | R19 | M | D02 | d2048 | ctx65k | F308 | K74/223348 | succeeded |
| cg169-cache65-d2048-65x4-u512-a | cache3 | R19 | M | D02 | d2048 | ctx65k | F26 | K77/223348 | succeeded |
| cg169-cache65-d768-65x4gr-u128-a | cache1 | R35 | M | D02 | d768 | ctx65k | F308 | K151/14897 | failed |
| cg169-cache65-d768-65x4gr-u128-b | cache2 | R35 | M | D02 | d768 | ctx65k | F308 | K151/14897 | failed |
| cg169-cache65-d768-65x4gr-u128-c | cache3 | R35 | M | D02 | d768 | ctx65k | F308 | K151/14897 | succeeded |
| cg169-checkbias65-d1024-65x16gr-u1024-a | bias2 | R35 | V | D02 | d1024 | ctx65k | F317 | K13/40536 | succeeded |
| cg169-checkbias65-d2048-65x16gr-u512-a | bias2 | R19 | V | D02 | d2048 | ctx65k | F317 | K74/223348 | succeeded |
| cg169-checkbias65-d768-65x4gr-u128-a | bias2 | R35 | V | D02 | d768 | ctx65k | F317 | K151/14897 | succeeded |
| cg169-checkbiasc65-d1024-65x16gr-u1024-fg0 | bias6 | R35 | Y | D02 | d1024 | ctx65k | F334 | K13/40536 | succeeded |
| cg169-checkbiasc65-d2048-65x16gr-u512-fg0 | bias6 | R19 | Y | D02 | d2048 | ctx65k | F334 | K74/223348 | succeeded |
| cg169-checkbiasc65-d2048-65x16gr-u512-g0 | bias5 | R19 | Y | D02 | d2048 | ctx65k | F334 | K74/223348 | succeeded |
| cg169-checkbiasc65-d768-65x4gr-u128-fg0 | bias6 | R35 | Y | D02 | d768 | ctx65k | F334 | K151/14897 | succeeded |
| cg169-checkbiasc65-d768-65x4gr-u128-g0 | bias5 | R35 | Y | D02 | d768 | ctx65k | F334 | K151/14897 | failed |
| cg169-checkcache-d2048-16gr-u512-a | cache4 | R19 | K | D02 | d2048 | ctx65k | F317 | K74/223348 | succeeded |
| cg169-checkcache-d768-4gr-u128-a | cache4 | R35 | K | D02 | d768 | ctx65k | F317 | K151/14897 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-a | bias3 | R35 | D | D02 | d1024 | ctx65k | F318 | K13/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-fg0 | bias6 | R35 | D | D02 | d1024 | ctx65k | F319 | K13/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-g0 | bias4 | R35 | D | D02 | d1024 | ctx65k | F319 | K13/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-g4 | bias4 | R35 | D | D02 | d1024 | ctx65k | F331 | K13/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-t32 | bias4 | R35 | D | D02 | d1024 | ctx65k | F332 | K13/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-t8 | bias4 | R35 | D | D02 | d1024 | ctx65k | F333 | K13/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-tok | bias7 | R35 | D | D02 | d1024 | ctx65k | F321 | K13/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u128-tok | bias7 | R35 | D | D02 | d1024 | ctx65k | F321 | K22/39640 | succeeded |
| cg169-cond65-d1024-65x16gr-u256-tok | bias7 | R35 | D | D02 | d1024 | ctx65k | F321 | K13/39768 | succeeded |
| cg169-cond65-d1024-65x16gr-u512-tok | bias7 | R35 | D | D02 | d1024 | ctx65k | F321 | K13/40024 | succeeded |
| cg169-cond65-d1024-65x16gsr-u1429-tok | bias6 | R35 | D | D02 | d1024 | ctx65k | F321 | K25/40941 | succeeded |
| cg169-cond65-d1024-65x4s-u1429-tok | bias7 | R35 | D | D02 | d1024 | ctx65k | F382 | K39/40941 | succeeded |
| cg169-cond65-d2048-65x16g-u1024-tok | train34 | R19 | D | D02 | d2048 | ctx65k | F294 | K71/223860 | succeeded |
| cg169-cond65-d2048-65x16g-u2048-tok | train34 | R19 | D | D02 | d2048 | ctx65k | F294 | K71/224884 | succeeded |
| cg169-cond65-d2048-65x16g-u512-tok | train34 | R19 | D | D02 | d2048 | ctx65k | F294 | K74/223348 | succeeded |
| cg169-cond65-d2048-65x16gd4k-u1024-tok | train34 | R19 | D | D02 | d2048 | ctx65k | F294 | K69/221812 | succeeded |
| cg169-cond65-d2048-65x16gd4k-u1850-tok | train34 | R19 | D | D02 | d2048 | ctx65k | F294 | K69/222638 | succeeded |
| cg169-cond65-d2048-65x16gd4k-u2048-tok | train34 | R19 | D | D02 | d2048 | ctx65k | F294 | K69/222836 | succeeded |
| cg169-cond65-d2048-65x16gd4k-u2362-tok | train34 | R19 | D | D02 | d2048 | ctx65k | F294 | K72/223150 | succeeded |
| cg169-cond65-d2048-65x16gd4k-u3072-tok | train34 | R19 | D | D02 | d2048 | ctx65k | F294 | K72/223860 | succeeded |
| cg169-cond65-d2048-65x16gd4k-u3386-tok | train34 | R19 | D | D02 | d2048 | ctx65k | F294 | K72/224174 | succeeded |
| cg169-cond65-d2048-65x16gd4k-u4096-tok | train34 | R19 | D | D02 | d2048 | ctx65k | F294 | K72/224884 | succeeded |
| cg169-cond65-d2048-65x16gd4k-u512-tok | train34 | R19 | D | D02 | d2048 | ctx65k | F294 | K69/221300 | succeeded |
| cg169-cond65-d2048-65x16gr-u1024-tok | bias7 | R19 | D | D02 | d2048 | ctx65k | F321 | K71/223860 | succeeded |
| cg169-cond65-d2048-65x16gr-u128-tok | bias7 | R19 | D | D02 | d2048 | ctx65k | F321 | K74/222964 | succeeded |
| cg169-cond65-d2048-65x16gr-u2048-tok | bias7 | R19 | D | D02 | d2048 | ctx65k | F321 | K71/224884 | succeeded |
| cg169-cond65-d2048-65x16gr-u256-tok | bias7 | R19 | D | D02 | d2048 | ctx65k | F321 | K74/223092 | succeeded |
| cg169-cond65-d2048-65x16gr-u512-a | bias4 | R19 | D | D02 | d2048 | ctx65k | F318 | K74/223348 | succeeded |
| cg169-cond65-d2048-65x16gr-u512-fg0 | bias6 | R19 | D | D02 | d2048 | ctx65k | F319 | K74/223348 | succeeded |
| cg169-cond65-d2048-65x16gr-u512-g0 | bias4 | R19 | D | D02 | d2048 | ctx65k | F319 | K74/223348 | succeeded |
| cg169-cond65-d2048-65x16gr-u512-tok | bias6 | R19 | D | D02 | d2048 | ctx65k | F321 | K74/223348 | succeeded |
| cg169-cond65-d2048-65x4-u1024-tok | train34 | R19 | D | D02 | d2048 | ctx65k | F381 | K76/223860 | succeeded |
| cg169-cond65-d2048-65x4-u2048-tok | train34 | R19 | D | D02 | d2048 | ctx65k | F381 | K76/224884 | succeeded |
| cg169-cond65-d2048-65x4-u512-a | bias4 | R19 | D | D02 | d2048 | ctx65k | F379 | K77/223348 | succeeded |
| cg169-cond65-d2048-65x4-u512-fg0 | bias6 | R19 | D | D02 | d2048 | ctx65k | F380 | K77/223348 | succeeded |
| cg169-cond65-d2048-65x4-u512-g0 | bias4 | R19 | D | D02 | d2048 | ctx65k | F380 | K77/223348 | succeeded |
| cg169-cond65-d2048-65x4-u512-tok | bias6 | R19 | D | D02 | d2048 | ctx65k | F382 | K77/223348 | succeeded |
| cg169-cond65-d768-65x16gr-u128-tok | bias7 | R35 | D | D02 | d768 | ctx65k | F321 | K130/14897 | succeeded |
| cg169-cond65-d768-65x16gr-u256-tok | bias7 | R35 | D | D02 | d768 | ctx65k | F321 | K142/15025 | succeeded |
| cg169-cond65-d768-65x16gr-u512-ent25 | bias9 | R35 | D | D02 | d768 | ctx65k | F320 | K145/15281 | succeeded |
| cg169-cond65-d768-65x16gr-u512-tok | bias7 | R35 | D | D02 | d768 | ctx65k | F321 | K145/15281 | succeeded |
| cg169-cond65-d768-65x16gr-u534-tok | bias6 | R35 | D | D02 | d768 | ctx65k | F321 | K145/15303 | succeeded |
| cg169-cond65-d768-65x4-u534-tok | bias7 | R35 | D | D02 | d768 | ctx65k | F382 | K162/15303 | succeeded |
| cg169-cond65-d768-65x4gr-u128-a | bias3 | R35 | D | D02 | d768 | ctx65k | F318 | K151/14897 | succeeded |
| cg169-cond65-d768-65x4gr-u128-fg0 | bias6 | R35 | D | D02 | d768 | ctx65k | F319 | K151/14897 | succeeded |
| cg169-cond65-d768-65x4gr-u128-g0 | bias4 | R35 | D | D02 | d768 | ctx65k | F319 | K151/14897 | succeeded |
| cg169-cond65-d768-65x4gr-u128-g4 | bias4 | R35 | D | D02 | d768 | ctx65k | F331 | K151/14897 | succeeded |
| cg169-cond65-d768-65x4gr-u128-t32 | bias4 | R35 | D | D02 | d768 | ctx65k | F332 | K151/14897 | succeeded |
| cg169-cond65-d768-65x4gr-u128-t8 | bias4 | R35 | D | D02 | d768 | ctx65k | F333 | K151/14897 | succeeded |
| cg169-condb262-d1536-262x4-u256-a | eval19 | R31 | D | D11 | d1536 | ctx262k | F374 | K48/121887 | succeeded |
| cg169-condb262-d2048-65ih-a | eval19 | R20 | D | D11 | d2048 | ctx262k | F292 | K71/224884 | succeeded |
| cg169-condcrossbooks262-d2048-65ih-tok | train34 | R19 | D | D07 | d2048 | ctx262k | F290 | K71/224884 | succeeded |
| cg169-condcrossbooks65-d2048-65x16g-u1024-tok | train34 | R19 | D | D08 | d2048 | ctx65k | F291 | K71/223860 | succeeded |
| cg169-condcrossbooks65-d2048-65x16g-u2048-tok | train34 | R19 | D | D08 | d2048 | ctx65k | F291 | K71/224884 | succeeded |
| cg169-condcrossbooks65-d2048-65x16g-u512-tok | train34 | R19 | D | D08 | d2048 | ctx65k | F291 | K74/223348 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u1850-tok | train34 | R19 | D | D08 | d2048 | ctx65k | F291 | K69/222638 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u2048-tok | train34 | R19 | D | D08 | d2048 | ctx65k | F291 | K69/222836 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u2362-tok | train34 | R19 | D | D08 | d2048 | ctx65k | F291 | K72/223150 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u3072-tok | train34 | R19 | D | D08 | d2048 | ctx65k | F291 | K72/223860 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u3386-tok | train34 | R19 | D | D08 | d2048 | ctx65k | F291 | K72/224174 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u4096-tok | train34 | R19 | D | D08 | d2048 | ctx65k | F291 | K72/224884 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u512-tok | train34 | R19 | D | D08 | d2048 | ctx65k | F291 | K69/221300 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gr-u1024-tok | train34 | R19 | D | D08 | d2048 | ctx65k | F312 | K71/223860 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gr-u2048-tok | train34 | R19 | D | D08 | d2048 | ctx65k | F312 | K71/224884 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gr-u512-tok | train34 | R19 | D | D08 | d2048 | ctx65k | F312 | K74/223348 | succeeded |
| cg169-condcrossbooks65-d2048-65x4-u1024-tok | train34 | R19 | D | D08 | d2048 | ctx65k | F373 | K76/223860 | succeeded |
| cg169-condcrossbooks65-d2048-65x4-u2048-tok | train34 | R19 | D | D08 | d2048 | ctx65k | F373 | K76/224884 | succeeded |
| cg169-condcrossbooks65-d2048-65x4-u512-tok | train34 | R19 | D | D08 | d2048 | ctx65k | F373 | K77/223348 | succeeded |
| cg169-condh65-d1024-65x16gsr-u1429-tok | bias7 | R35 | D | D10 | d1024 | ctx65k | F314 | K25/40941 | succeeded |
| cg169-condh65-d1024-65x4s-u1429-tok | bias7 | R35 | D | D10 | d1024 | ctx65k | F377 | K39/40941 | succeeded |
| cg169-condh65-d2048-65x16gr-u1024-tok | bias7 | R19 | D | D10 | d2048 | ctx65k | F314 | K71/223860 | succeeded |
| cg169-condh65-d2048-65x16gr-u128-tok | bias7 | R19 | D | D10 | d2048 | ctx65k | F314 | K74/222964 | succeeded |
| cg169-condh65-d2048-65x16gr-u2048-tok | bias7 | R19 | D | D10 | d2048 | ctx65k | F314 | K71/224884 | succeeded |
| cg169-condh65-d2048-65x16gr-u512-tok | bias7 | R19 | D | D10 | d2048 | ctx65k | F314 | K74/223348 | succeeded |
| cg169-condh65-d2048-65x4-u512-tok | bias7 | R19 | D | D10 | d2048 | ctx65k | F377 | K77/223348 | succeeded |
| cg169-condh65-d768-65x16gr-u534-tok | bias7 | R35 | D | D10 | d768 | ctx65k | F314 | K145/15303 | succeeded |
| cg169-condh65-d768-65x4-u534-tok | bias7 | R35 | D | D10 | d768 | ctx65k | F377 | K162/15303 | succeeded |
| cg169-condp65-d1024-65x16gsr-u1429-tok | bias7 | R35 | D | D15 | d1024 | ctx65k | F352 | K25/40941 | succeeded |
| cg169-condp65-d1024-65x4s-u1429-tok | bias7 | R35 | D | D15 | d1024 | ctx65k | F402 | K39/40941 | succeeded |
| cg169-condp65-d2048-65x16gr-u1024-tok | bias7 | R19 | D | D15 | d2048 | ctx65k | F352 | K71/223860 | succeeded |
| cg169-condp65-d2048-65x16gr-u128-tok | bias7 | R19 | D | D15 | d2048 | ctx65k | F352 | K74/222964 | succeeded |
| cg169-condp65-d2048-65x16gr-u2048-tok | bias7 | R19 | D | D15 | d2048 | ctx65k | F352 | K71/224884 | succeeded |
| cg169-condp65-d2048-65x16gr-u512-tok | bias7 | R19 | D | D15 | d2048 | ctx65k | F352 | K74/223348 | succeeded |
| cg169-condp65-d2048-65x4-u512-tok | bias7 | R19 | D | D15 | d2048 | ctx65k | F402 | K77/223348 | succeeded |
| cg169-condp65-d768-65x16gr-u534-tok | bias7 | R35 | D | D15 | d768 | ctx65k | F352 | K145/15303 | succeeded |
| cg169-condp65-d768-65x4-u534-tok | bias7 | R35 | D | D15 | d768 | ctx65k | F402 | K162/15303 | succeeded |
| cg169-condproject262-d2048-65ih-tok | train34 | R19 | D | D16 | d2048 | ctx262k | F297 | K71/224884 | succeeded |
| cg169-condproject65-d2048-65x16g-u1024-tok | train34 | R19 | D | D17 | d2048 | ctx65k | F298 | K71/223860 | succeeded |
| cg169-condproject65-d2048-65x16g-u2048-tok | train34 | R19 | D | D17 | d2048 | ctx65k | F298 | K71/224884 | succeeded |
| cg169-condproject65-d2048-65x16g-u512-tok | train34 | R19 | D | D17 | d2048 | ctx65k | F298 | K74/223348 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u1850-tok | train34 | R19 | D | D17 | d2048 | ctx65k | F298 | K69/222638 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u2048-tok | train34 | R19 | D | D17 | d2048 | ctx65k | F298 | K69/222836 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u2362-tok | train34 | R19 | D | D17 | d2048 | ctx65k | F298 | K72/223150 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u3072-tok | train34 | R19 | D | D17 | d2048 | ctx65k | F298 | K72/223860 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u3386-tok | train34 | R19 | D | D17 | d2048 | ctx65k | F298 | K72/224174 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u4096-tok | train34 | R19 | D | D17 | d2048 | ctx65k | F298 | K72/224884 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u512-tok | train34 | R19 | D | D17 | d2048 | ctx65k | F298 | K69/221300 | succeeded |
| cg169-condproject65-d2048-65x16gr-u1024-tok | train34 | R19 | D | D17 | d2048 | ctx65k | F355 | K71/223860 | succeeded |
| cg169-condproject65-d2048-65x16gr-u2048-tok | train34 | R19 | D | D17 | d2048 | ctx65k | F355 | K71/224884 | succeeded |
| cg169-condproject65-d2048-65x16gr-u512-tok | train34 | R19 | D | D17 | d2048 | ctx65k | F355 | K74/223348 | succeeded |
| cg169-condproject65-d2048-65x4-u1024-tok | train34 | R19 | D | D17 | d2048 | ctx65k | F404 | K76/223860 | succeeded |
| cg169-condproject65-d2048-65x4-u2048-tok | train34 | R19 | D | D17 | d2048 | ctx65k | F404 | K76/224884 | succeeded |
| cg169-condproject65-d2048-65x4-u512-tok | train34 | R19 | D | D17 | d2048 | ctx65k | F404 | K77/223348 | succeeded |
| cg169-condrb262-d2048-65ih-a | eval19 | R20 | D | D18 | d2048 | ctx262k | F290 | K71/224884 | succeeded |
| cg169-cost-d2048-65x16gr-u512-a | train25 | R19 | W | D02 | d2048 | ctx65k | F304 | K74/223348 | succeeded |
| cg169-crossbooks262-d2048-262x16ih-u128-a | eval11 | R19 | M | D07 | d2048 | ctx262k | F283 | K65/225012 | succeeded |
| cg169-crossbooks262-d2048-262x16ih-u32-a | eval11 | R19 | M | D07 | d2048 | ctx262k | F283 | K67/224916 | succeeded |
| cg169-crossbooks262-q08-tok | eval19 | R36 | M | D07 | 0.8B | qwen | F370 | – | succeeded |
| cg169-crossbooks262-q2b-tok | eval19 | R36 | M | D07 | 2B | qwen | F371 | – | succeeded |
| cg169-crossbooks262-q35-tok | eval19 | R16 | M | D07 | 35B-A3B | qwen | F370 | – | succeeded |
| cg169-crossbooks65-q2b-tok | eval19 | R36 | M | D08 | 2B | qwen | F372 | – | succeeded |
| cg169-e16-d1024-16-a | eval1 | R35 | M | D01 | d1024 | ctx16k | – | – | failed |
| cg169-e16-d1024-16-b | eval2 | R35 | M | D01 | d1024 | ctx16k | F12 | – | succeeded |
| cg169-e16-d1024-262-a | eval1 | R35 | M | D01 | d1024 | ctx262k | – | – | failed |
| cg169-e16-d1024-262-b | eval2 | R35 | M | D01 | d1024 | ctx262k | F12 | – | succeeded |
| cg169-e16-d1024-4-a | eval1 | R35 | M | D01 | d1024 | ctx4k | – | – | failed |
| cg169-e16-d1024-4-b | eval2 | R35 | M | D01 | d1024 | ctx4k | F12 | – | succeeded |
| cg169-e16-d1024-4q148-a | eval1 | R35 | M | D01 | d1024 | ctx4k | F280 | – | failed |
| cg169-e16-d1024-4q148-b | eval2 | R35 | M | D01 | d1024 | ctx4k | F281 | – | succeeded |
| cg169-e16-d1024-65-a | eval1 | R35 | M | D01 | d1024 | ctx65k | – | – | failed |
| cg169-e16-d1024-65-b | eval2 | R35 | M | D01 | d1024 | ctx65k | F12 | – | succeeded |
| cg169-e16-d1536-16-a | eval5 | R29 | M | D01 | d1536 | ctx16k | F12 | – | succeeded |
| cg169-e16-d1536-262-a | eval5 | R29 | M | D01 | d1536 | ctx262k | F12 | – | succeeded |
| cg169-e16-d1536-4-a | eval3 | R29 | M | D01 | d1536 | ctx4k | F12 | – | succeeded |
| cg169-e16-d1536-4q148-a | eval3 | R29 | M | D01 | d1536 | ctx4k | F281 | – | succeeded |
| cg169-e16-d1536-65-a | eval5 | R29 | M | D01 | d1536 | ctx65k | F12 | – | succeeded |
| cg169-e16-d2048-4-a | eval3 | R19 | M | D01 | d2048 | ctx4k | – | – | succeeded |
| cg169-e16-d2048-4q148-a | eval6 | R19 | M | D01 | d2048 | ctx4k | F280 | – | succeeded |
| cg169-e16-d512-16-a | eval1 | R35 | M | D01 | d512 | ctx16k | – | – | succeeded |
| cg169-e16-d512-262-a | eval1 | R35 | M | D01 | d512 | ctx262k | – | – | succeeded |
| cg169-e16-d512-4-a | eval1 | R35 | M | D01 | d512 | ctx4k | – | – | succeeded |
| cg169-e16-d512-4q148-a | eval1 | R35 | M | D01 | d512 | ctx4k | F280 | – | succeeded |
| cg169-e16-d512-65-a | eval1 | R35 | M | D01 | d512 | ctx65k | – | – | succeeded |
| cg169-e16-d768-16-a | eval1 | R35 | M | D01 | d768 | ctx16k | – | – | succeeded |
| cg169-e16-d768-262-a | eval1 | R35 | M | D01 | d768 | ctx262k | – | – | succeeded |
| cg169-e16-d768-4-a | eval1 | R35 | M | D01 | d768 | ctx4k | – | – | succeeded |
| cg169-e16-d768-4q148-a | eval1 | R35 | M | D01 | d768 | ctx4k | F280 | – | succeeded |
| cg169-e16-d768-65-a | eval1 | R35 | M | D01 | d768 | ctx65k | – | – | succeeded |
| cg169-e16-q08-a | eval1 | R37 | M | D01 | 0.8B | qwen | – | – | failed |
| cg169-e16-q08-b | eval1 | R36 | M | D01 | 0.8B | qwen | – | – | failed |
| cg169-e16-q08-c | eval2 | R36 | M | D01 | 0.8B | qwen | – | – | succeeded |
| cg169-e16-q2b-a | eval2 | R26 | M | D01 | 2B | qwen | – | – | succeeded |
| cg169-e16-q35-a | eval7 | R15 | M | D01 | 35B-A3B | qwen | F08 | – | succeeded |
| cg169-e16-q9b-a | eval2 | R26 | M | D01 | 9B | qwen | – | – | succeeded |
| cg169-e65-d1024-16-a | eval4 | R35 | M | D02 | d1024 | ctx16k | F387 | – | succeeded |
| cg169-e65-d1024-262-a | eval4 | R35 | M | D02 | d1024 | ctx262k | F387 | – | succeeded |
| cg169-e65-d1024-4-a | eval4 | R35 | M | D02 | d1024 | ctx4k | F387 | – | succeeded |
| cg169-e65-d1024-65-a | eval4 | R35 | M | D02 | d1024 | ctx65k | F387 | – | succeeded |
| cg169-e65-d1536-16-a | eval5 | R29 | M | D02 | d1536 | ctx16k | F387 | – | succeeded |
| cg169-e65-d1536-262-a | eval5 | R29 | M | D02 | d1536 | ctx262k | F387 | – | succeeded |
| cg169-e65-d1536-4-a | eval4 | R29 | M | D02 | d1536 | ctx4k | F387 | – | succeeded |
| cg169-e65-d1536-65-a | eval5 | R29 | M | D02 | d1536 | ctx65k | F387 | – | succeeded |
| cg169-e65-d2048-4-a | eval4 | R19 | M | D02 | d2048 | ctx4k | F387 | – | succeeded |
| cg169-e65-d512-16-a | eval2 | R35 | M | D02 | d512 | ctx16k | F387 | – | succeeded |
| cg169-e65-d512-262-a | eval2 | R35 | M | D02 | d512 | ctx262k | F387 | – | succeeded |
| cg169-e65-d512-4-a | eval2 | R35 | M | D02 | d512 | ctx4k | F387 | – | succeeded |
| cg169-e65-d512-65-a | eval2 | R35 | M | D02 | d512 | ctx65k | F387 | – | succeeded |
| cg169-e65-d768-16-a | eval2 | R35 | M | D02 | d768 | ctx16k | F387 | – | succeeded |
| cg169-e65-d768-262-a | eval2 | R35 | M | D02 | d768 | ctx262k | F387 | – | succeeded |
| cg169-e65-d768-4-a | eval2 | R35 | M | D02 | d768 | ctx4k | F387 | – | succeeded |
| cg169-e65-d768-65-a | eval2 | R35 | M | D02 | d768 | ctx65k | F387 | – | succeeded |
| cg169-e65-q08-a | eval2 | R36 | M | D02 | 0.8B | qwen | F387 | – | failed |
| cg169-e65-q08-b | eval5 | R36 | M | D02 | 0.8B | qwen | F387 | – | succeeded |
| cg169-e65-q2b-a | eval2 | R36 | M | D02 | 2B | qwen | F387 | – | failed |
| cg169-e65-q2b-b | eval5 | R36 | M | D02 | 2B | qwen | F387 | – | succeeded |
| cg169-e65-q2b-tok | eval11 | R36 | M | D02 | 2B | qwen | F385 | – | succeeded |
| cg169-e65-q35-a | eval11 | R15 | M | D02 | 35B-A3B | qwen | F10 | – | succeeded |
| cg169-e65-q35-tok | eval11 | R15 | M | D02 | 35B-A3B | qwen | F385 | – | succeeded |
| cg169-eB262-q2b-a | eval8 | R36 | M | D11 | 2B | qwen | – | – | succeeded |
| cg169-eH16-d2048-16x16g-u2048-a | eval11 | R19 | M | D09 | d2048 | ctx16k | F275 | K62/222836 | succeeded |
| cg169-eH16-d2048-16x16g-u256-a | eval11 | R19 | M | D09 | d2048 | ctx16k | F275 | K62/221044 | succeeded |
| cg169-eH16-d2048-16x4-u2048-a | eval11 | R19 | M | D09 | d2048 | ctx16k | F386 | K64/222836 | succeeded |
| cg169-eH16-d2048-16x4-u256-a | eval11 | R19 | M | D09 | d2048 | ctx16k | F386 | K64/221044 | succeeded |
| cg169-eH16-q2b-a | eval11 | R36 | M | D09 | 2B | qwen | F386 | – | succeeded |
| cg169-eH16-q35-a | eval11 | R15 | M | D09 | 35B-A3B | qwen | F386 | – | succeeded |
| cg169-eH65-q08-a | eval6 | R36 | M | D10 | 0.8B | qwen | – | – | succeeded |
| cg169-eH65-q2b-a | eval6 | R36 | M | D10 | 2B | qwen | – | – | succeeded |
| cg169-ea65-d1024-16-a | eval5 | R35 | M | D03 | d1024 | ctx16k | – | – | succeeded |
| cg169-ea65-d1024-262-a | eval5 | R35 | M | D03 | d1024 | ctx262k | – | – | succeeded |
| cg169-ea65-d1024-4-a | eval5 | R35 | M | D03 | d1024 | ctx4k | – | – | succeeded |
| cg169-ea65-d1024-65-a | eval5 | R35 | M | D03 | d1024 | ctx65k | – | – | succeeded |
| cg169-ea65-d1536-16-a | eval5 | R29 | M | D03 | d1536 | ctx16k | – | – | succeeded |
| cg169-ea65-d1536-262-a | eval5 | R29 | M | D03 | d1536 | ctx262k | – | – | succeeded |
| cg169-ea65-d1536-4-a | eval5 | R29 | M | D03 | d1536 | ctx4k | – | – | succeeded |
| cg169-ea65-d1536-65-a | eval5 | R29 | M | D03 | d1536 | ctx65k | – | – | succeeded |
| cg169-ea65-d512-16-a | eval5 | R35 | M | D03 | d512 | ctx16k | – | – | succeeded |
| cg169-ea65-d512-262-a | eval5 | R35 | M | D03 | d512 | ctx262k | – | – | succeeded |
| cg169-ea65-d512-4-a | eval5 | R35 | M | D03 | d512 | ctx4k | – | – | succeeded |
| cg169-ea65-d512-65-a | eval5 | R35 | M | D03 | d512 | ctx65k | – | – | succeeded |
| cg169-ea65-d768-16-a | eval5 | R35 | M | D03 | d768 | ctx16k | – | – | succeeded |
| cg169-ea65-d768-262-a | eval5 | R35 | M | D03 | d768 | ctx262k | – | – | succeeded |
| cg169-ea65-d768-4-a | eval5 | R35 | M | D03 | d768 | ctx4k | – | – | succeeded |
| cg169-ea65-d768-65-a | eval5 | R35 | M | D03 | d768 | ctx65k | – | – | succeeded |
| cg169-ea65-q08-a | eval5 | R36 | M | D03 | 0.8B | qwen | – | – | succeeded |
| cg169-ea65-q2b-a | eval5 | R36 | M | D03 | 2B | qwen | – | – | succeeded |
| cg169-eh65-d1024-65x16gd4k-u128-a | eval11 | R35 | M | D10 | d1024 | ctx65k | F293 | K30/30680 | succeeded |
| cg169-eh65-d1024-65x16gd4kcap1p15m-u128-a | eval11 | R35 | M | D10 | d1024 | ctx65k | F293 | K19/30680 | succeeded |
| cg169-eh65-d1024-65x16gd4kcap1p35m-u128-a | eval11 | R35 | M | D10 | d1024 | ctx65k | F293 | K14/30680 | succeeded |
| cg169-eh65-d1024-65x16gd4kgattn2-u128-a | eval11 | R35 | M | D10 | d1024 | ctx65k | F293 | K16/30680 | succeeded |
| cg169-eh65-d1024-65x16gd4kgattn4-u128-a | eval11 | R35 | M | D10 | d1024 | ctx65k | F293 | K17/30680 | succeeded |
| cg169-eh65-d1024-65x16gd4kpeerhalf-u128-a | train40 | R35 | Z | D10 | d1024 | ctx65k | F85 | K20/30680 | succeeded |
| cg169-eh65-d1024-65x16gd4kqb-u128-a | eval11 | R35 | M | D10 | d1024 | ctx65k | F293 | K15/30680 | succeeded |
| cg169-eh65-d768-65x16gd4k-u128-a | eval11 | R35 | M | D10 | d768 | ctx65k | F293 | K148/11548 | succeeded |
| cg169-eh65-d768-65x16gd4kcap1p35-u128-a | eval11 | R35 | M | D10 | d768 | ctx65k | F293 | K112/11548 | succeeded |
| cg169-eh65-d768-65x16gd4kgattn2-u128-a | eval11 | R35 | M | D10 | d768 | ctx65k | F293 | K122/11548 | succeeded |
| cg169-eh65-d768-65x16gd4kgattn4-u128-a | eval11 | R35 | M | D10 | d768 | ctx65k | F293 | K123/11548 | succeeded |
| cg169-eh65-d768-65x16gd4kpeerhalf-u128-a | train40 | R35 | Z | D10 | d768 | ctx65k | F102 | K128/11548 | succeeded |
| cg169-eh65-d768-65x16gd4kqb-u128-a | eval11 | R35 | M | D10 | d768 | ctx65k | F293 | K120/11548 | succeeded |
| cg169-eh65-q2b-tok | eval11 | R36 | M | D10 | 2B | qwen | F378 | – | succeeded |
| cg169-eh65-q35-tok | eval11 | R15 | M | D10 | 35B-A3B | qwen | F378 | – | succeeded |
| cg169-ep65-d1024-65x16gd4k-u128-a | eval11 | R35 | M | D15 | d1024 | ctx65k | F295 | K30/30680 | succeeded |
| cg169-ep65-d1024-65x16gd4kcap1p15m-u128-a | eval11 | R35 | M | D15 | d1024 | ctx65k | F295 | K19/30680 | succeeded |
| cg169-ep65-d1024-65x16gd4kcap1p35m-u128-a | eval11 | R35 | M | D15 | d1024 | ctx65k | F295 | K14/30680 | succeeded |
| cg169-ep65-d1024-65x16gd4kgattn2-u128-a | eval11 | R35 | M | D15 | d1024 | ctx65k | F295 | K16/30680 | succeeded |
| cg169-ep65-d1024-65x16gd4kgattn4-u128-a | eval11 | R35 | M | D15 | d1024 | ctx65k | F295 | K17/30680 | succeeded |
| cg169-ep65-d1024-65x16gd4kpeerhalf-u128-a | train40 | R35 | Z | D15 | d1024 | ctx65k | F87 | K20/30680 | succeeded |
| cg169-ep65-d1024-65x16gd4kqb-u128-a | eval11 | R35 | M | D15 | d1024 | ctx65k | F295 | K15/30680 | succeeded |
| cg169-ep65-d768-65x16gd4k-u128-a | eval11 | R35 | M | D15 | d768 | ctx65k | F295 | K148/11548 | succeeded |
| cg169-ep65-d768-65x16gd4kcap1p35-u128-a | eval11 | R35 | M | D15 | d768 | ctx65k | F295 | K112/11548 | succeeded |
| cg169-ep65-d768-65x16gd4kgattn2-u128-a | eval11 | R35 | M | D15 | d768 | ctx65k | F295 | K122/11548 | succeeded |
| cg169-ep65-d768-65x16gd4kgattn4-u128-a | eval11 | R35 | M | D15 | d768 | ctx65k | F295 | K123/11548 | succeeded |
| cg169-ep65-d768-65x16gd4kpeerhalf-u128-a | train40 | R35 | Z | D15 | d768 | ctx65k | F104 | K128/11548 | succeeded |
| cg169-ep65-d768-65x16gd4kqb-u128-a | eval11 | R35 | M | D15 | d768 | ctx65k | F295 | K120/11548 | succeeded |
| cg169-ep65-q2b-tok | eval11 | R36 | M | D15 | 2B | qwen | F403 | – | succeeded |
| cg169-ep65-q35-tok | eval11 | R15 | M | D15 | 35B-A3B | qwen | F403 | – | succeeded |
| cg169-ga65-d768-high-u128-a | adapter4 | R29 | GS | D02 | d768 | ctx65k | F01 | K148/11548 | succeeded |
| cg169-ga65-d768-high-u32-a | adapter4 | R29 | GS | D02 | d768 | ctx65k | F02 | K148/11548 | succeeded |
| cg169-ga65-d768-high-u512-a | adapter4 | R29 | GS | D02 | d768 | ctx65k | F03 | K148/11548 | succeeded |
| cg169-ga65-d768-low-u0-a | adapter4 | R29 | GS | D02 | d768 | ctx65k | F04 | K148/11548 | succeeded |
| cg169-ga65-d768-low-u128-a | adapter4 | R29 | GS | D02 | d768 | ctx65k | F05 | K148/11548 | succeeded |
| cg169-ga65-d768-low-u32-a | adapter4 | R29 | GS | D02 | d768 | ctx65k | F06 | K148/11548 | succeeded |
| cg169-ga65-d768-low-u512-a | adapter4 | R29 | GS | D02 | d768 | ctx65k | F07 | K148/11548 | succeeded |
| cg169-h65-d1536-16-a | eval6 | R29 | M | D10 | d1536 | ctx16k | – | – | succeeded |
| cg169-h65-d1536-16l200-a | eval6 | R29 | M | D10 | d1536 | ctx16k | F65 | – | succeeded |
| cg169-h65-d1536-65-a | eval6 | R29 | M | D10 | d1536 | ctx65k | – | – | succeeded |
| cg169-head65-d1024-65x16gr-u1024-a | head1 | R35 | J | D02 | d1024 | ctx65k | F330 | K13/40536 | succeeded |
| cg169-head65-d2048-65x16gr-u512-a | head1 | R19 | J | D02 | d2048 | ctx65k | F330 | K74/223348 | succeeded |
| cg169-head65-d768-65x4gr-u128-a | head1 | R35 | J | D02 | d768 | ctx65k | F330 | K151/14897 | succeeded |
| cg169-ib262-d1024-262x4-u254-all25-a | eval16 | R29 | Z | D11 | d1024 | ctx262k | F31 | K07/41195 | succeeded |
| cg169-ib262-d1024-262x4-u254-all50-a | eval16 | R29 | Z | D11 | d1024 | ctx262k | F32 | K07/41195 | succeeded |
| cg169-ib262-d1024-262x4-u254-all75-a | eval16 | R29 | Z | D11 | d1024 | ctx262k | F33 | K07/41195 | succeeded |
| cg169-ib262-d1024-262x4-u254-all75e100-a | eval16 | R29 | Z | D11 | d1024 | ctx262k | F34 | K07/41195 | succeeded |
| cg169-ib262-d1024-262x4-u254-all75l150-a | eval16 | R29 | Z | D11 | d1024 | ctx262k | F37 | K07/41195 | succeeded |
| cg169-ib262-d1536-262x16g-u754-all75-a | eval16 | R29 | Z | D11 | d1536 | ctx262k | F35 | K47/122385 | succeeded |
| cg169-ib262-d1536-262x16g-u754-all75e100-a | eval16 | R29 | Z | D11 | d1536 | ctx262k | F34 | K47/122385 | succeeded |
| cg169-ib262-d1536-262x4-u128-all75-a | eval16 | R29 | Z | D11 | d1536 | ctx262k | F33 | K48/121759 | succeeded |
| cg169-ib262-d1536-262x4-u256-all75-a | eval16 | R29 | Z | D11 | d1536 | ctx262k | F33 | K48/121887 | succeeded |
| cg169-ib262-d1536-262x4-u256-all75e100-a | eval16 | R29 | Z | D11 | d1536 | ctx262k | F34 | K48/121887 | succeeded |
| cg169-ib262-d1536-262x4-u256-all75l150-a | eval16 | R29 | Z | D11 | d1536 | ctx262k | F37 | K48/121887 | succeeded |
| cg169-ib262-d1536-262x4-u512-all75-a | eval16 | R29 | Z | D11 | d1536 | ctx262k | F33 | K48/122143 | succeeded |
| cg169-ib262-d1536-262x4-u754-all75-a | eval16 | R29 | Z | D11 | d1536 | ctx262k | F33 | K48/122385 | succeeded |
| cg169-ib262-d1536-262x4-u754-all75e100-a | eval16 | R29 | Z | D11 | d1536 | ctx262k | F34 | K48/122385 | succeeded |
| cg169-ib262-d2048-262x16ih-u128-all75-a | train41 | R19 | Z | D11 | d2048 | ctx262k | F98 | K65/225012 | succeeded |
| cg169-ib262-d2048-262x16ih-u32-all75-a | train41 | R19 | Z | D11 | d2048 | ctx262k | F98 | K67/224916 | succeeded |
| cg169-ib262-d768-262x4-u95-all50-a | eval16 | R35 | Z | D11 | d768 | ctx262k | F32 | K109/15398 | succeeded |
| cg169-ib262-d768-262x4-u95-all75-a | eval16 | R35 | Z | D11 | d768 | ctx262k | F33 | K109/15398 | succeeded |
| cg169-ib262-d768-262x4-u95-all75e100-a | eval16 | R35 | Z | D11 | d768 | ctx262k | F34 | K109/15398 | succeeded |
| cg169-ib262-d768-262x4-u95-all75l100-a | eval16 | R35 | Z | D11 | d768 | ctx262k | F36 | K109/15398 | succeeded |
| cg169-ib262-d768-262x4-u95-all75l150-a | eval16 | R35 | Z | D11 | d768 | ctx262k | F37 | K109/15398 | succeeded |
| cg169-ib262-d768-262x4-u95-all75l200-a | eval16 | R35 | Z | D11 | d768 | ctx262k | F38 | K109/15398 | succeeded |
| cg169-ib262-d768-262x4-u95-attention100-a | eval16 | R35 | Z | D11 | d768 | ctx262k | F39 | K109/15398 | succeeded |
| cg169-icrossbooks262-d2048-262x16ih-u128-all62-a | train41 | R19 | Z | D07 | d2048 | ctx262k | F97 | K65/225012 | succeeded |
| cg169-icrossbooks262-d2048-262x16ih-u128-all75-a | train41 | R19 | Z | D07 | d2048 | ctx262k | F98 | K65/225012 | succeeded |
| cg169-iproject262-d2048-262x16ih-u128-all62-a | train41 | R19 | Z | D16 | d2048 | ctx262k | F97 | K65/225012 | succeeded |
| cg169-iproject262-d2048-262x16ih-u128-all75-a | train41 | R19 | Z | D16 | d2048 | ctx262k | F98 | K65/225012 | succeeded |
| cg169-irb262-d1024-262x4-u254-all25-a | eval16 | R29 | Z | D18 | d1024 | ctx262k | F31 | K07/41195 | succeeded |
| cg169-irb262-d1024-262x4-u254-all75-a | eval16 | R29 | Z | D18 | d1024 | ctx262k | F33 | K07/41195 | succeeded |
| cg169-irb262-d1024-262x4-u254-all75e100-a | eval16 | R29 | Z | D18 | d1024 | ctx262k | F34 | K07/41195 | succeeded |
| cg169-irb262-d1024-262x4-u254-all75l150-a | eval16 | R29 | Z | D18 | d1024 | ctx262k | F37 | K07/41195 | succeeded |
| cg169-irb262-d1536-262x16g-u754-all75-a | eval16 | R29 | Z | D18 | d1536 | ctx262k | F35 | K47/122385 | succeeded |
| cg169-irb262-d1536-262x16g-u754-all75e100-a | eval16 | R29 | Z | D18 | d1536 | ctx262k | F34 | K47/122385 | succeeded |
| cg169-irb262-d1536-262x4-u128-all75-a | eval16 | R29 | Z | D18 | d1536 | ctx262k | F33 | K48/121759 | succeeded |
| cg169-irb262-d1536-262x4-u256-all75-a | eval16 | R29 | Z | D18 | d1536 | ctx262k | F33 | K48/121887 | succeeded |
| cg169-irb262-d1536-262x4-u256-all75e100-a | eval16 | R29 | Z | D18 | d1536 | ctx262k | F34 | K48/121887 | succeeded |
| cg169-irb262-d1536-262x4-u256-all75l150-a | eval16 | R29 | Z | D18 | d1536 | ctx262k | F37 | K48/121887 | succeeded |
| cg169-irb262-d1536-262x4-u754-all75-a | eval16 | R29 | Z | D18 | d1536 | ctx262k | F33 | K48/122385 | succeeded |
| cg169-irb262-d1536-262x4-u754-all75e100-a | eval16 | R29 | Z | D18 | d1536 | ctx262k | F34 | K48/122385 | succeeded |
| cg169-irb262-d2048-262x16ih-u128-all75-a | train41 | R19 | Z | D18 | d2048 | ctx262k | F98 | K65/225012 | succeeded |
| cg169-irb262-d768-262x4-u95-all75-a | eval16 | R35 | Z | D18 | d768 | ctx262k | F33 | K109/15398 | succeeded |
| cg169-irb262-d768-262x4-u95-all75e100-a | eval16 | R35 | Z | D18 | d768 | ctx262k | F34 | K109/15398 | succeeded |
| cg169-irb262-d768-262x4-u95-all75l150-a | eval16 | R35 | Z | D18 | d768 | ctx262k | F37 | K109/15398 | succeeded |
| cg169-kv65-d1024-4k-clone-a | train33 | R35 | M | D02 | d1024 | ctx65k | F384 | K166/30552 | succeeded |
| cg169-kv65-d1024-4k-tied-a | train33 | R35 | M | D02 | d1024 | ctx65k | F383 | K166/30552 | succeeded |
| cg169-l16-d1024-16f4608a100-a | eval6 | R29 | M | D01 | d1024 | ctx16k | F72 | – | succeeded |
| cg169-l16-d1024-16x16-u256-a | eval11 | R35 | M | D01 | d1024 | ctx16k | F17 | K02/30808 | succeeded |
| cg169-l16-d1024-4f4608a200-a | eval6 | R35 | M | D01 | d1024 | ctx4k | F74 | – | succeeded |
| cg169-l16-d1024-4f4608a300-a | eval6 | R35 | M | D01 | d1024 | ctx4k | F76 | – | succeeded |
| cg169-l16-d1536-16f4608a100-a | eval6 | R29 | M | D01 | d1536 | ctx16k | F72 | – | succeeded |
| cg169-l16-d1536-16f8192a140-a | eval8 | R29 | M | D01 | d1536 | ctx16k | F13 | – | succeeded |
| cg169-l16-d1536-4f4608a200-a | eval6 | R29 | M | D01 | d1536 | ctx4k | F74 | – | succeeded |
| cg169-l16-d1536-4f4608a300-a | eval6 | R29 | M | D01 | d1536 | ctx4k | F76 | – | succeeded |
| cg169-l16-d2048-16x16-u256-a | eval11 | R19 | M | D01 | d2048 | ctx16k | F18 | K63/221044 | succeeded |
| cg169-l16-d2048-4f4608a200-a | eval6 | R19 | M | D01 | d2048 | ctx4k | F73 | – | succeeded |
| cg169-l16-d2048-4f4608a300-a | eval6 | R19 | M | D01 | d2048 | ctx4k | F75 | – | succeeded |
| cg169-l16-d2048-4f4608a400-a | eval8 | R19 | M | D01 | d2048 | ctx4k | F77 | – | succeeded |
| cg169-l16-d512-16f4608a100-a | eval6 | R35 | M | D01 | d512 | ctx16k | F71 | – | succeeded |
| cg169-l16-d512-16f4608a200-a | eval6 | R35 | M | D01 | d512 | ctx16k | F73 | – | succeeded |
| cg169-l16-d512-16f4608a50-a | eval6 | R35 | M | D01 | d512 | ctx16k | F70 | – | succeeded |
| cg169-l16-d512-16x16-u256-a | eval11 | R35 | M | D01 | d512 | ctx16k | F17 | K82/4186 | succeeded |
| cg169-l16-d512-4f4608a100-a | eval6 | R35 | M | D01 | d512 | ctx4k | F71 | – | succeeded |
| cg169-l16-d512-4f4608a200-a | eval6 | R35 | M | D01 | d512 | ctx4k | F73 | – | succeeded |
| cg169-l16-d512-4f4608a50-a | eval6 | R35 | M | D01 | d512 | ctx4k | F70 | – | succeeded |
| cg169-l16-d768-16f4608a100-a | eval6 | R35 | M | D01 | d768 | ctx16k | F71 | – | succeeded |
| cg169-l16-d768-16f4608a200-a | eval6 | R35 | M | D01 | d768 | ctx16k | F73 | – | succeeded |
| cg169-l16-d768-4f4608a100-a | eval6 | R35 | M | D01 | d768 | ctx4k | F71 | – | succeeded |
| cg169-l16-d768-4f4608a200-a | eval6 | R35 | M | D01 | d768 | ctx4k | F73 | – | succeeded |
| cg169-l65-d1024-16f16384a200-a | eval6 | R35 | M | D02 | d1024 | ctx16k | F61 | – | succeeded |
| cg169-l65-d1536-16f16384a100-a | eval6 | R29 | M | D02 | d1536 | ctx16k | F63 | – | succeeded |
| cg169-l65-d1536-16f16384a150-a | eval6 | R29 | M | D02 | d1536 | ctx16k | F64 | – | succeeded |
| cg169-l65-d1536-16f16384a200-a | eval6 | R29 | M | D02 | d1536 | ctx16k | F68 | – | succeeded |
| cg169-l65-d1536-16f16384a50-a | eval6 | R29 | M | D02 | d1536 | ctx16k | F62 | – | succeeded |
| cg169-l65-d2048-16x4-u2048-a0-a | eval11 | R19 | M | D02 | d2048 | ctx16k | F387 | K64/222836 | succeeded |
| cg169-l65-d2048-16x4-u2048-a20-a | eval11 | R19 | M | D02 | d2048 | ctx16k | F388 | K64/222836 | succeeded |
| cg169-l65-d2048-16x4-u256-a0-a | eval11 | R19 | M | D02 | d2048 | ctx16k | F387 | K64/221044 | succeeded |
| cg169-l65-d2048-16x4-u256-a20-a | eval11 | R19 | M | D02 | d2048 | ctx16k | F388 | K64/221044 | succeeded |
| cg169-l65-d512-16f16384a200-a | eval6 | R35 | M | D02 | d512 | ctx16k | F61 | – | succeeded |
| cg169-l65-d768-16f16384a200-a | eval6 | R35 | M | D02 | d768 | ctx16k | F61 | – | succeeded |
| cg169-la65-d1536-16f16384a200-a | eval6 | R29 | M | D03 | d1536 | ctx16k | F69 | – | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u1024-a | eval11 | R21 | M | D08 | d1024 | ctx65k | F289 | K11/31576 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u128-a | eval11 | R21 | M | D08 | d1024 | ctx65k | F289 | K30/30680 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u256-a | eval11 | R21 | M | D08 | d1024 | ctx65k | F289 | K30/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u32-a | eval11 | R21 | M | D08 | d1024 | ctx65k | F289 | K30/30584 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u384-a | eval11 | R21 | M | D08 | d1024 | ctx65k | F289 | K30/30936 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u512-a | eval11 | R21 | M | D08 | d1024 | ctx65k | F289 | K30/31064 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u64-a | eval11 | R21 | M | D08 | d1024 | ctx65k | F289 | K30/30616 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u768-a | eval11 | R21 | M | D08 | d1024 | ctx65k | F289 | K30/31320 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u8-a | eval11 | R21 | M | D08 | d1024 | ctx65k | F289 | K30/30560 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u896-a | eval11 | R21 | M | D08 | d1024 | ctx65k | F289 | K11/31448 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4kcool-u256-a | eval11 | R21 | M | D08 | d1024 | ctx65k | F289 | K26/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4kcool-u768-a | eval11 | R21 | M | D08 | d1024 | ctx65k | F289 | K31/31320 | succeeded |
| cg169-lcrossbooks65-d1024-65x4gd4k-u128-a | eval11 | R21 | M | D08 | d1024 | ctx65k | F289 | K41/30680 | succeeded |
| cg169-lcrossbooks65-d1024-65x4gd4k-u256-a | eval11 | R21 | M | D08 | d1024 | ctx65k | F289 | K41/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x4gd4k-u32-a | eval11 | R21 | M | D08 | d1024 | ctx65k | F289 | K41/30584 | succeeded |
| cg169-lcrossbooks65-d1024-65x4gd4k-u384-a | eval11 | R21 | M | D08 | d1024 | ctx65k | F289 | K41/30936 | succeeded |
| cg169-lcrossbooks65-d1024-65x4gd4k-u64-a | eval11 | R21 | M | D08 | d1024 | ctx65k | F289 | K41/30616 | succeeded |
| cg169-lcrossbooks65-d1024-65x4gd4k-u8-a | eval11 | R21 | M | D08 | d1024 | ctx65k | F289 | K41/30560 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4k-u128-a | eval11 | R21 | M | D08 | d1024 | ctx65k | F289 | K44/30680 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4k-u256-a | eval11 | R21 | M | D08 | d1024 | ctx65k | F289 | K44/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4k-u32-a | eval11 | R21 | M | D08 | d1024 | ctx65k | F289 | K44/30584 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4k-u384-a | eval11 | R21 | M | D08 | d1024 | ctx65k | F289 | K44/30936 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4k-u64-a | eval11 | R21 | M | D08 | d1024 | ctx65k | F289 | K44/30616 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4k-u8-a | eval11 | R21 | M | D08 | d1024 | ctx65k | F289 | K44/30560 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u1024-a | eval11 | R30 | M | D08 | d1536 | ctx65k | F289 | K51/91791 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u128-a | eval11 | R30 | M | D08 | d1536 | ctx65k | F289 | K54/90895 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u1280-a | eval11 | R30 | M | D08 | d1536 | ctx65k | F289 | K51/92047 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u256-a | eval11 | R30 | M | D08 | d1536 | ctx65k | F289 | K54/91023 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u32-a | eval11 | R30 | M | D08 | d1536 | ctx65k | F289 | K54/90799 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u384-a | eval11 | R30 | M | D08 | d1536 | ctx65k | F289 | K54/91151 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u512-a | eval11 | R30 | M | D08 | d1536 | ctx65k | F289 | K54/91279 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u64-a | eval11 | R30 | M | D08 | d1536 | ctx65k | F289 | K54/90831 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u768-a | eval11 | R30 | M | D08 | d1536 | ctx65k | F289 | K54/91535 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u8-a | eval11 | R30 | M | D08 | d1536 | ctx65k | F289 | K54/90775 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4kcool-u768-a | eval11 | R30 | M | D08 | d1536 | ctx65k | F289 | K55/91535 | succeeded |
| cg169-lcrossbooks65-d1536-65x4gd4k-u128-a | eval11 | R30 | M | D08 | d1536 | ctx65k | F289 | K56/90895 | succeeded |
| cg169-lcrossbooks65-d1536-65x4gd4k-u256-a | eval11 | R30 | M | D08 | d1536 | ctx65k | F289 | K56/91023 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4k-u1024-a | eval11 | R19 | M | D08 | d2048 | ctx65k | F289 | K69/221812 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4k-u128-a | eval11 | R19 | M | D08 | d2048 | ctx65k | F289 | K69/220916 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4k-u256-a | eval11 | R19 | M | D08 | d2048 | ctx65k | F289 | K69/221044 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4k-u32-a | eval11 | R19 | M | D08 | d2048 | ctx65k | F289 | K69/220820 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4k-u64-a | eval11 | R19 | M | D08 | d2048 | ctx65k | F289 | K69/220852 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4kcool-u2048-a | eval11 | R19 | M | D08 | d2048 | ctx65k | F289 | K70/222836 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4kmean-u4096-a | train49 | R17 | TM | D08 | d2048 | ctx65k | F406 | K72/224884 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4k-u128-a | eval11 | R21 | M | D08 | d768 | ctx65k | F289 | K148/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4k-u256-a | eval11 | R21 | M | D08 | d768 | ctx65k | F289 | K148/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4k-u32-a | eval11 | R21 | M | D08 | d768 | ctx65k | F289 | K148/11452 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4k-u384-a | eval11 | R21 | M | D08 | d768 | ctx65k | F289 | K148/11804 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4k-u512-a | eval11 | R21 | M | D08 | d768 | ctx65k | F289 | K148/11932 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4k-u64-a | eval11 | R21 | M | D08 | d768 | ctx65k | F289 | K148/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4k-u768-a | eval11 | R21 | M | D08 | d768 | ctx65k | F289 | K148/12188 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4k-u8-a | eval11 | R21 | M | D08 | d768 | ctx65k | F289 | K148/11428 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4kchoicerestricted-u128-a | eval11 | R21 | M | D08 | d768 | ctx65k | F289 | K114/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4kchoicerestricted-u64-a | eval11 | R21 | M | D08 | d768 | ctx65k | F289 | K114/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4kchoiceunrestricted-u128-a | eval11 | R21 | M | D08 | d768 | ctx65k | F289 | K115/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4kchoiceunrestricted-u64-a | eval11 | R21 | M | D08 | d768 | ctx65k | F289 | K115/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4kcool-u128-a | eval11 | R21 | M | D08 | d768 | ctx65k | F289 | K116/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4kcool-u768-a | eval11 | R21 | M | D08 | d768 | ctx65k | F289 | K147/12188 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4ks65537-u128-a | eval11 | R21 | M | D08 | d768 | ctx65k | F289 | K134/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4ks65537-u32-a | eval11 | R21 | M | D08 | d768 | ctx65k | F289 | K134/11452 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4ks65537-u64-a | eval11 | R21 | M | D08 | d768 | ctx65k | F289 | K134/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4ks65537-u8-a | eval11 | R21 | M | D08 | d768 | ctx65k | F289 | K134/11428 | succeeded |
| cg169-lcrossbooks65-d768-65x4gd4k-u128-a | eval11 | R21 | M | D08 | d768 | ctx65k | F289 | K156/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x4gd4k-u256-a | eval11 | R21 | M | D08 | d768 | ctx65k | F289 | K156/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x4gd4k-u32-a | eval11 | R21 | M | D08 | d768 | ctx65k | F289 | K156/11452 | succeeded |
| cg169-lcrossbooks65-d768-65x4gd4k-u64-a | eval11 | R21 | M | D08 | d768 | ctx65k | F289 | K156/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x4gd4k-u8-a | eval11 | R21 | M | D08 | d768 | ctx65k | F289 | K156/11428 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4k-u128-a | eval11 | R21 | M | D08 | d768 | ctx65k | F289 | K165/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4k-u256-a | eval11 | R21 | M | D08 | d768 | ctx65k | F289 | K165/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4k-u32-a | eval11 | R21 | M | D08 | d768 | ctx65k | F289 | K165/11452 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4k-u64-a | eval11 | R21 | M | D08 | d768 | ctx65k | F289 | K165/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4k-u8-a | eval11 | R21 | M | D08 | d768 | ctx65k | F289 | K165/11428 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u1024-a | eval11 | R21 | M | D17 | d1024 | ctx65k | F296 | K11/31576 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u128-a | eval11 | R21 | M | D17 | d1024 | ctx65k | F296 | K30/30680 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u256-a | eval11 | R21 | M | D17 | d1024 | ctx65k | F296 | K30/30808 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u32-a | eval11 | R21 | M | D17 | d1024 | ctx65k | F296 | K30/30584 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u384-a | eval11 | R21 | M | D17 | d1024 | ctx65k | F296 | K30/30936 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u512-a | eval11 | R21 | M | D17 | d1024 | ctx65k | F296 | K30/31064 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u64-a | eval11 | R21 | M | D17 | d1024 | ctx65k | F296 | K30/30616 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u768-a | eval11 | R21 | M | D17 | d1024 | ctx65k | F296 | K30/31320 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u8-a | eval11 | R21 | M | D17 | d1024 | ctx65k | F296 | K30/30560 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u896-a | eval11 | R21 | M | D17 | d1024 | ctx65k | F296 | K11/31448 | succeeded |
| cg169-lproject65-d1024-65x16gd4kcool-u256-a | eval11 | R21 | M | D17 | d1024 | ctx65k | F296 | K26/30808 | succeeded |
| cg169-lproject65-d1024-65x16gd4kcool-u768-a | eval11 | R21 | M | D17 | d1024 | ctx65k | F296 | K31/31320 | succeeded |
| cg169-lproject65-d1024-65x4gd4k-u128-a | eval11 | R21 | M | D17 | d1024 | ctx65k | F296 | K41/30680 | succeeded |
| cg169-lproject65-d1024-65x4gd4k-u256-a | eval11 | R21 | M | D17 | d1024 | ctx65k | F296 | K41/30808 | succeeded |
| cg169-lproject65-d1024-65x4gd4k-u32-a | eval11 | R21 | M | D17 | d1024 | ctx65k | F296 | K41/30584 | succeeded |
| cg169-lproject65-d1024-65x4gd4k-u384-a | eval11 | R21 | M | D17 | d1024 | ctx65k | F296 | K41/30936 | succeeded |
| cg169-lproject65-d1024-65x4gd4k-u64-a | eval11 | R21 | M | D17 | d1024 | ctx65k | F296 | K41/30616 | succeeded |
| cg169-lproject65-d1024-65x4gd4k-u8-a | eval11 | R21 | M | D17 | d1024 | ctx65k | F296 | K41/30560 | succeeded |
| cg169-lproject65-d1024-65x8gd4k-u128-a | eval11 | R21 | M | D17 | d1024 | ctx65k | F296 | K44/30680 | succeeded |
| cg169-lproject65-d1024-65x8gd4k-u256-a | eval11 | R21 | M | D17 | d1024 | ctx65k | F296 | K44/30808 | succeeded |
| cg169-lproject65-d1024-65x8gd4k-u32-a | eval11 | R21 | M | D17 | d1024 | ctx65k | F296 | K44/30584 | succeeded |
| cg169-lproject65-d1024-65x8gd4k-u384-a | eval11 | R21 | M | D17 | d1024 | ctx65k | F296 | K44/30936 | succeeded |
| cg169-lproject65-d1024-65x8gd4k-u64-a | eval11 | R21 | M | D17 | d1024 | ctx65k | F296 | K44/30616 | succeeded |
| cg169-lproject65-d1024-65x8gd4k-u8-a | eval11 | R21 | M | D17 | d1024 | ctx65k | F296 | K44/30560 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u1024-a | eval11 | R30 | M | D17 | d1536 | ctx65k | F296 | K51/91791 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u128-a | eval11 | R30 | M | D17 | d1536 | ctx65k | F296 | K54/90895 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u1280-a | eval11 | R30 | M | D17 | d1536 | ctx65k | F296 | K51/92047 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u256-a | eval11 | R30 | M | D17 | d1536 | ctx65k | F296 | K54/91023 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u32-a | eval11 | R30 | M | D17 | d1536 | ctx65k | F296 | K54/90799 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u384-a | eval11 | R30 | M | D17 | d1536 | ctx65k | F296 | K54/91151 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u512-a | eval11 | R30 | M | D17 | d1536 | ctx65k | F296 | K54/91279 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u64-a | eval11 | R30 | M | D17 | d1536 | ctx65k | F296 | K54/90831 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u768-a | eval11 | R30 | M | D17 | d1536 | ctx65k | F296 | K54/91535 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u8-a | eval11 | R30 | M | D17 | d1536 | ctx65k | F296 | K54/90775 | succeeded |
| cg169-lproject65-d1536-65x16gd4kcool-u768-a | eval11 | R30 | M | D17 | d1536 | ctx65k | F296 | K55/91535 | succeeded |
| cg169-lproject65-d1536-65x4gd4k-u128-a | eval11 | R30 | M | D17 | d1536 | ctx65k | F296 | K56/90895 | succeeded |
| cg169-lproject65-d1536-65x4gd4k-u256-a | eval11 | R30 | M | D17 | d1536 | ctx65k | F296 | K56/91023 | succeeded |
| cg169-lproject65-d2048-65x16gd4k-u1024-a | eval11 | R19 | M | D17 | d2048 | ctx65k | F296 | K69/221812 | succeeded |
| cg169-lproject65-d2048-65x16gd4k-u128-a | eval11 | R19 | M | D17 | d2048 | ctx65k | F296 | K69/220916 | succeeded |
| cg169-lproject65-d2048-65x16gd4k-u256-a | eval11 | R19 | M | D17 | d2048 | ctx65k | F296 | K69/221044 | succeeded |
| cg169-lproject65-d2048-65x16gd4k-u32-a | eval11 | R19 | M | D17 | d2048 | ctx65k | F296 | K69/220820 | succeeded |
| cg169-lproject65-d2048-65x16gd4k-u64-a | eval11 | R19 | M | D17 | d2048 | ctx65k | F296 | K69/220852 | succeeded |
| cg169-lproject65-d2048-65x16gd4kcool-u2048-a | eval11 | R19 | M | D17 | d2048 | ctx65k | F296 | K70/222836 | succeeded |
| cg169-lproject65-d2048-65x16gd4kmean-u4096-a | train49 | R17 | TM | D17 | d2048 | ctx65k | F408 | K72/224884 | succeeded |
| cg169-lproject65-d768-65x16gd4k-u128-a | eval11 | R21 | M | D17 | d768 | ctx65k | F296 | K148/11548 | succeeded |
| cg169-lproject65-d768-65x16gd4k-u256-a | eval11 | R21 | M | D17 | d768 | ctx65k | F296 | K148/11676 | succeeded |
| cg169-lproject65-d768-65x16gd4k-u32-a | eval11 | R21 | M | D17 | d768 | ctx65k | F296 | K148/11452 | succeeded |
| cg169-lproject65-d768-65x16gd4k-u384-a | eval11 | R21 | M | D17 | d768 | ctx65k | F296 | K148/11804 | succeeded |
| cg169-lproject65-d768-65x16gd4k-u512-a | eval11 | R21 | M | D17 | d768 | ctx65k | F296 | K148/11932 | succeeded |
| cg169-lproject65-d768-65x16gd4k-u64-a | eval11 | R21 | M | D17 | d768 | ctx65k | F296 | K148/11484 | succeeded |
| cg169-lproject65-d768-65x16gd4k-u768-a | eval11 | R21 | M | D17 | d768 | ctx65k | F296 | K148/12188 | succeeded |
| cg169-lproject65-d768-65x16gd4k-u8-a | eval11 | R21 | M | D17 | d768 | ctx65k | F296 | K148/11428 | succeeded |
| cg169-lproject65-d768-65x16gd4kchoicerestricted-u128-a | eval11 | R21 | M | D17 | d768 | ctx65k | F296 | K114/11548 | succeeded |
| cg169-lproject65-d768-65x16gd4kchoicerestricted-u64-a | eval11 | R21 | M | D17 | d768 | ctx65k | F296 | K114/11484 | succeeded |
| cg169-lproject65-d768-65x16gd4kchoiceunrestricted-u128-a | eval11 | R21 | M | D17 | d768 | ctx65k | F296 | K115/11548 | succeeded |
| cg169-lproject65-d768-65x16gd4kchoiceunrestricted-u64-a | eval11 | R21 | M | D17 | d768 | ctx65k | F296 | K115/11484 | succeeded |
| cg169-lproject65-d768-65x16gd4kcool-u128-a | eval11 | R21 | M | D17 | d768 | ctx65k | F296 | K116/11548 | succeeded |
| cg169-lproject65-d768-65x16gd4kcool-u768-a | eval11 | R21 | M | D17 | d768 | ctx65k | F296 | K147/12188 | succeeded |
| cg169-lproject65-d768-65x16gd4ks65537-u128-a | eval11 | R21 | M | D17 | d768 | ctx65k | F296 | K134/11548 | succeeded |
| cg169-lproject65-d768-65x16gd4ks65537-u32-a | eval11 | R21 | M | D17 | d768 | ctx65k | F296 | K134/11452 | succeeded |
| cg169-lproject65-d768-65x16gd4ks65537-u64-a | eval11 | R21 | M | D17 | d768 | ctx65k | F296 | K134/11484 | succeeded |
| cg169-lproject65-d768-65x16gd4ks65537-u8-a | eval11 | R21 | M | D17 | d768 | ctx65k | F296 | K134/11428 | succeeded |
| cg169-lproject65-d768-65x4gd4k-u128-a | eval11 | R21 | M | D17 | d768 | ctx65k | F296 | K156/11548 | succeeded |
| cg169-lproject65-d768-65x4gd4k-u256-a | eval11 | R21 | M | D17 | d768 | ctx65k | F296 | K156/11676 | succeeded |
| cg169-lproject65-d768-65x4gd4k-u32-a | eval11 | R21 | M | D17 | d768 | ctx65k | F296 | K156/11452 | succeeded |
| cg169-lproject65-d768-65x4gd4k-u64-a | eval11 | R21 | M | D17 | d768 | ctx65k | F296 | K156/11484 | succeeded |
| cg169-lproject65-d768-65x4gd4k-u8-a | eval11 | R21 | M | D17 | d768 | ctx65k | F296 | K156/11428 | succeeded |
| cg169-lproject65-d768-65x8gd4k-u128-a | eval11 | R21 | M | D17 | d768 | ctx65k | F296 | K165/11548 | succeeded |
| cg169-lproject65-d768-65x8gd4k-u256-a | eval11 | R21 | M | D17 | d768 | ctx65k | F296 | K165/11676 | succeeded |
| cg169-lproject65-d768-65x8gd4k-u32-a | eval11 | R21 | M | D17 | d768 | ctx65k | F296 | K165/11452 | succeeded |
| cg169-lproject65-d768-65x8gd4k-u64-a | eval11 | R21 | M | D17 | d768 | ctx65k | F296 | K165/11484 | succeeded |
| cg169-lproject65-d768-65x8gd4k-u8-a | eval11 | R21 | M | D17 | d768 | ctx65k | F296 | K165/11428 | succeeded |
| cg169-ml65-d768-65x16gr-u512-recent1-tok | train36 | R35 | ML | D02 | d768 | ctx65k | F325 | K145/15281 | succeeded |
| cg169-ml65-d768-65x16gr-u512-recent4-tok | train36 | R35 | ML | D02 | d768 | ctx65k | F327 | K145/15281 | succeeded |
| cg169-ml65-d768-65x16gr-u512-spread0-tok | train36 | R35 | ML | D02 | d768 | ctx65k | F324 | K145/15281 | succeeded |
| cg169-ml65-d768-65x16gr-u512-spread1-tok | train36 | R35 | ML | D02 | d768 | ctx65k | F326 | K145/15281 | succeeded |
| cg169-ml65-d768-65x16gr-u512-spread16-tok | train36 | R35 | ML | D02 | d768 | ctx65k | F329 | K145/15281 | succeeded |
| cg169-ml65-d768-65x16gr-u512-spread4-tok | train36 | R35 | ML | D02 | d768 | ctx65k | F328 | K145/15281 | succeeded |
| cg169-newton65-d1024-65x16gr-u512-a | eval18 | R29 | NW | D02 | d1024 | ctx65k | F323 | K13/40024 | succeeded |
| cg169-newton65-d2048-65x16gr-u512-a | eval18 | R19 | NW | D02 | d2048 | ctx65k | F322 | K74/223348 | succeeded |
| cg169-newton65-d768-65x16gr-u512-a | eval17 | R35 | NW | D02 | d768 | ctx65k | F323 | K145/15281 | failed |
| cg169-newton65-d768-65x16gr-u512-b | eval18 | R35 | NW | D02 | d768 | ctx65k | F323 | K145/15281 | succeeded |
| cg169-newtonh65-d1024-65x16gsr-u1429-a | eval18 | R29 | NW | D10 | d1024 | ctx65k | F316 | K25/40941 | succeeded |
| cg169-newtonh65-d2048-65x16gr-u512-a | eval18 | R19 | NW | D10 | d2048 | ctx65k | F315 | K74/223348 | succeeded |
| cg169-newtonh65-d768-65x16gr-u534-a | eval18 | R35 | NW | D10 | d768 | ctx65k | F316 | K145/15303 | succeeded |
| cg169-newtonp65-d1024-65x16gsr-u1429-a | eval18 | R29 | NW | D15 | d1024 | ctx65k | F354 | K25/40941 | succeeded |
| cg169-newtonp65-d2048-65x16gr-u512-a | eval18 | R19 | NW | D15 | d2048 | ctx65k | F353 | K74/223348 | succeeded |
| cg169-newtonp65-d768-65x16gr-u534-a | eval18 | R35 | NW | D15 | d768 | ctx65k | F354 | K145/15303 | succeeded |
| cg169-o16-d1536-16-a | eval6 | R29 | M | D12 | d1536 | ctx16k | F12 | – | succeeded |
| cg169-o16-d1536-4-a | eval6 | R29 | M | D12 | d1536 | ctx4k | F12 | – | succeeded |
| cg169-o16-d2048-16x16g-u2048-a | eval11 | R19 | M | D12 | d2048 | ctx16k | F273 | K62/222836 | succeeded |
| cg169-o16-d2048-16x4-u2048-a | eval11 | R19 | M | D12 | d2048 | ctx16k | – | K64/222836 | succeeded |
| cg169-o16-q08-a | eval6 | R36 | M | D12 | 0.8B | qwen | – | – | succeeded |
| cg169-o16-q2b-a | eval6 | R36 | M | D12 | 2B | qwen | – | – | succeeded |
| cg169-o262-d1024-65x16g-u1429-a | eval11 | R29 | M | D13 | d1024 | ctx65k | F283 | K25/40941 | succeeded |
| cg169-o262-d1024-65x4-u1429-a | eval11 | R29 | M | D13 | d1024 | ctx65k | – | K39/40941 | succeeded |
| cg169-o262-d1024-65x4l-u1429-a | eval11 | R29 | M | D13 | d1024 | ctx65k | F79 | K39/40941 | succeeded |
| cg169-o262-d1536-262-a | eval6 | R29 | M | D13 | d1536 | ctx262k | – | – | succeeded |
| cg169-o262-d1536-65-a | eval6 | R29 | M | D13 | d1536 | ctx65k | – | – | succeeded |
| cg169-o262-d1536-65l200-a | eval6 | R29 | M | D13 | d1536 | ctx65k | F79 | – | succeeded |
| cg169-o262-d2048-262x16ih-u128-a | eval11 | R19 | M | D13 | d2048 | ctx262k | F283 | K65/225012 | succeeded |
| cg169-o262-d2048-65ih-a | eval11 | R19 | M | D13 | d2048 | ctx262k | F283 | K71/224884 | succeeded |
| cg169-o262-d2048-65x16g-u512-a | eval11 | R19 | M | D13 | d2048 | ctx65k | F283 | K74/223348 | succeeded |
| cg169-o262-d2048-65x4-u512-a | eval11 | R19 | M | D13 | d2048 | ctx65k | – | K77/223348 | succeeded |
| cg169-o262-d2048-65x4l-u512-a | eval11 | R19 | M | D13 | d2048 | ctx65k | F79 | K77/223348 | succeeded |
| cg169-o262-q2b-a | eval11 | R36 | M | D13 | 2B | qwen | – | – | succeeded |
| cg169-o65-d1024-65x16gsr-u1024-a | eval11 | R35 | M | D14 | d1024 | ctx65k | F302 | K12/40536 | succeeded |
| cg169-o65-d1024-65x16gsr-u1429-a | eval11 | R35 | M | D14 | d1024 | ctx65k | F302 | K25/40941 | succeeded |
| cg169-o65-d1024-65x4s-u1024-a | eval11 | R35 | M | D14 | d1024 | ctx65k | – | K32/40536 | succeeded |
| cg169-o65-d1024-65x4s-u1429-a | eval11 | R35 | M | D14 | d1024 | ctx65k | – | K39/40941 | succeeded |
| cg169-o65-d1536-16-a | eval6 | R29 | M | D14 | d1536 | ctx16k | – | – | succeeded |
| cg169-o65-d1536-16l200-a | eval6 | R29 | M | D14 | d1536 | ctx16k | F65 | – | succeeded |
| cg169-o65-d1536-262-a | eval6 | R29 | M | D14 | d1536 | ctx262k | – | – | succeeded |
| cg169-o65-d1536-4-a | eval6 | R29 | M | D14 | d1536 | ctx4k | – | – | succeeded |
| cg169-o65-d1536-65-a | eval6 | R29 | M | D14 | d1536 | ctx65k | – | – | succeeded |
| cg169-o65-d2048-65x16gr-u1024-a | eval11 | R19 | M | D14 | d2048 | ctx65k | F302 | K71/223860 | succeeded |
| cg169-o65-d2048-65x16gr-u2048-a | eval11 | R19 | M | D14 | d2048 | ctx65k | F302 | K71/224884 | succeeded |
| cg169-o65-d2048-65x16gr-u512-a | eval11 | R19 | M | D14 | d2048 | ctx65k | F302 | K74/223348 | succeeded |
| cg169-o65-d2048-65x4-u512-a | eval11 | R19 | M | D14 | d2048 | ctx65k | – | K77/223348 | succeeded |
| cg169-o65-q08-a | eval6 | R36 | M | D14 | 0.8B | qwen | – | – | succeeded |
| cg169-o65-q2b-a | eval6 | R36 | M | D14 | 2B | qwen | – | – | succeeded |
| cg169-p16-d1024-16x1-u128-a | eval4 | R35 | M | D01 | d1024 | ctx16k | F12 | K01/30680 | succeeded |
| cg169-p16-d1024-16x1-u256-a | eval4 | R35 | M | D01 | d1024 | ctx16k | F12 | K01/30808 | succeeded |
| cg169-p16-d1024-16x1-u32-a | eval4 | R35 | M | D01 | d1024 | ctx16k | F12 | K01/30584 | succeeded |
| cg169-p16-d1024-16x1-u8-a | eval4 | R35 | M | D01 | d1024 | ctx16k | F12 | K01/30560 | succeeded |
| cg169-p16-d1024-16x16-u128-a | eval4 | R35 | M | D01 | d1024 | ctx16k | F12 | K02/30680 | succeeded |
| cg169-p16-d1024-16x16-u256-a | eval4 | R35 | M | D01 | d1024 | ctx16k | F12 | K02/30808 | succeeded |
| cg169-p16-d1024-16x16-u32-a | eval4 | R35 | M | D01 | d1024 | ctx16k | F12 | K02/30584 | succeeded |
| cg169-p16-d1024-16x16-u8-a | eval4 | R35 | M | D01 | d1024 | ctx16k | F12 | K02/30560 | succeeded |
| cg169-p16-d1024-16x16g-u128-a | eval8 | R35 | M | D01 | d1024 | ctx16k | F14 | K03/30680 | succeeded |
| cg169-p16-d1024-16x16g-u256-a | eval8 | R35 | M | D01 | d1024 | ctx16k | F14 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16g-u32-a | eval8 | R35 | M | D01 | d1024 | ctx16k | F14 | K03/30584 | succeeded |
| cg169-p16-d1024-16x16g-u8-a | eval8 | R35 | M | D01 | d1024 | ctx16k | F14 | K03/30560 | succeeded |
| cg169-p16-d1024-16x16ge-u256-a | eval11 | R35 | M | D01 | d1024 | ctx16k | F277 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16gf-u256-a | eval11 | R35 | M | D01 | d1024 | ctx16k | F357 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16gm-u256-a | eval11 | R35 | M | D01 | d1024 | ctx16k | F279 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16gx-u256-a | eval11 | R35 | M | D01 | d1024 | ctx16k | F281 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16tail-u256-a | eval8 | R35 | M | D01 | d1024 | ctx16k | F81 | K02/30808 | succeeded |
| cg169-p16-d1024-16x4-u128-a | eval8 | R35 | M | D01 | d1024 | ctx16k | F12 | K04/30680 | succeeded |
| cg169-p16-d1024-16x4-u256-a | eval8 | R35 | M | D01 | d1024 | ctx16k | F12 | K04/30808 | succeeded |
| cg169-p16-d1024-16x4-u32-a | eval8 | R35 | M | D01 | d1024 | ctx16k | F12 | K04/30584 | succeeded |
| cg169-p16-d1024-16x4-u8-a | eval8 | R35 | M | D01 | d1024 | ctx16k | F12 | K04/30560 | succeeded |
| cg169-p16-d1536-16x1-u128-a | eval8 | R29 | M | D01 | d1536 | ctx16k | F12 | K45/90895 | succeeded |
| cg169-p16-d1536-16x1-u256-a | eval8 | R29 | M | D01 | d1536 | ctx16k | F12 | K45/91023 | succeeded |
| cg169-p16-d1536-16x1-u32-a | eval8 | R29 | M | D01 | d1536 | ctx16k | F12 | K45/90799 | succeeded |
| cg169-p16-d1536-16x1-u8-a | eval8 | R29 | M | D01 | d1536 | ctx16k | F12 | K45/90775 | succeeded |
| cg169-p16-d1536-16x16-u128-a | eval8 | R29 | M | D01 | d1536 | ctx16k | F12 | K46/90895 | succeeded |
| cg169-p16-d1536-16x16-u256-a | eval8 | R29 | M | D01 | d1536 | ctx16k | F12 | K46/91023 | succeeded |
| cg169-p16-d1536-16x16-u32-a | eval8 | R29 | M | D01 | d1536 | ctx16k | F12 | K46/90799 | succeeded |
| cg169-p16-d1536-16x16-u8-a | eval8 | R29 | M | D01 | d1536 | ctx16k | F12 | K46/90775 | succeeded |
| cg169-p16-d2048-16x1-u128-a | eval8 | R19 | M | D01 | d2048 | ctx16k | – | K61/220916 | succeeded |
| cg169-p16-d2048-16x1-u256-a | eval8 | R19 | M | D01 | d2048 | ctx16k | – | K61/221044 | succeeded |
| cg169-p16-d2048-16x1-u32-a | eval8 | R19 | M | D01 | d2048 | ctx16k | – | K61/220820 | succeeded |
| cg169-p16-d2048-16x1-u8-a | eval8 | R19 | M | D01 | d2048 | ctx16k | – | K61/220796 | succeeded |
| cg169-p16-d2048-16x16-u128-a | eval8 | R19 | M | D01 | d2048 | ctx16k | – | K63/220916 | succeeded |
| cg169-p16-d2048-16x16-u256-a | eval8 | R19 | M | D01 | d2048 | ctx16k | – | K63/221044 | succeeded |
| cg169-p16-d2048-16x16-u32-a | eval8 | R19 | M | D01 | d2048 | ctx16k | – | K63/220820 | succeeded |
| cg169-p16-d2048-16x16-u8-a | eval8 | R19 | M | D01 | d2048 | ctx16k | – | K63/220796 | succeeded |
| cg169-p16-d2048-16x16g-u1024-a | eval11 | R19 | M | D01 | d2048 | ctx16k | F276 | K62/221812 | succeeded |
| cg169-p16-d2048-16x16g-u128-a | eval11 | R19 | M | D01 | d2048 | ctx16k | F276 | K62/220916 | succeeded |
| cg169-p16-d2048-16x16g-u2048-a | eval11 | R19 | M | D01 | d2048 | ctx16k | F276 | K62/222836 | succeeded |
| cg169-p16-d2048-16x16g-u256-a | eval11 | R19 | M | D01 | d2048 | ctx16k | F276 | K62/221044 | succeeded |
| cg169-p16-d2048-16x16g-u32-a | eval11 | R19 | M | D01 | d2048 | ctx16k | F276 | K62/220820 | succeeded |
| cg169-p16-d2048-16x16g-u512-a | eval11 | R19 | M | D01 | d2048 | ctx16k | F276 | K62/221300 | succeeded |
| cg169-p16-d2048-16x16g-u8-a | eval11 | R19 | M | D01 | d2048 | ctx16k | F276 | K62/220796 | succeeded |
| cg169-p16-d2048-16x4-u1024-a | eval11 | R19 | M | D01 | d2048 | ctx16k | F411 | K64/221812 | succeeded |
| cg169-p16-d2048-16x4-u128-a | eval11 | R19 | M | D01 | d2048 | ctx16k | F411 | K64/220916 | succeeded |
| cg169-p16-d2048-16x4-u2048-a | eval11 | R19 | M | D01 | d2048 | ctx16k | F411 | K64/222836 | succeeded |
| cg169-p16-d2048-16x4-u256-a | eval11 | R19 | M | D01 | d2048 | ctx16k | F411 | K64/221044 | succeeded |
| cg169-p16-d2048-16x4-u32-a | eval8 | R19 | M | D01 | d2048 | ctx16k | – | K64/220820 | succeeded |
| cg169-p16-d2048-16x4-u512-a | eval11 | R19 | M | D01 | d2048 | ctx16k | F411 | K64/221300 | succeeded |
| cg169-p16-d2048-16x4-u8-a | eval8 | R19 | M | D01 | d2048 | ctx16k | – | K64/220796 | succeeded |
| cg169-p16-d512-16x1-u128-a | eval4 | R35 | M | D01 | d512 | ctx16k | F08 | K79/4058 | succeeded |
| cg169-p16-d512-16x1-u256-a | eval4 | R35 | M | D01 | d512 | ctx16k | F08 | K79/4186 | succeeded |
| cg169-p16-d512-16x1-u32-a | eval4 | R35 | M | D01 | d512 | ctx16k | F08 | K79/3962 | succeeded |
| cg169-p16-d512-16x1-u8-a | eval4 | R35 | M | D01 | d512 | ctx16k | F08 | K79/3938 | succeeded |
| cg169-p16-d512-16x16-u128-a | eval4 | R35 | M | D01 | d512 | ctx16k | F08 | K82/4058 | succeeded |
| cg169-p16-d512-16x16-u256-a | eval4 | R35 | M | D01 | d512 | ctx16k | F08 | K82/4186 | succeeded |
| cg169-p16-d512-16x16-u32-a | eval4 | R35 | M | D01 | d512 | ctx16k | F08 | K82/3962 | succeeded |
| cg169-p16-d512-16x16-u8-a | eval4 | R35 | M | D01 | d512 | ctx16k | F08 | K82/3938 | succeeded |
| cg169-p16-d512-16x16d16-u128-a | eval8 | R35 | M | D01 | d512 | ctx16k | – | K80/4058 | succeeded |
| cg169-p16-d512-16x16d16-u256-a | eval8 | R35 | M | D01 | d512 | ctx16k | – | K80/4186 | succeeded |
| cg169-p16-d512-16x16d16-u32-a | eval8 | R35 | M | D01 | d512 | ctx16k | – | K80/3962 | succeeded |
| cg169-p16-d512-16x16d16-u8-a | eval8 | R35 | M | D01 | d512 | ctx16k | – | K80/3938 | succeeded |
| cg169-p16-d512-16x16d4-u128-a | eval8 | R35 | M | D01 | d512 | ctx16k | – | K81/4058 | succeeded |
| cg169-p16-d512-16x16d4-u256-a | eval8 | R35 | M | D01 | d512 | ctx16k | – | K81/4186 | succeeded |
| cg169-p16-d512-16x16d4-u32-a | eval8 | R35 | M | D01 | d512 | ctx16k | – | K81/3962 | succeeded |
| cg169-p16-d512-16x16d4-u8-a | eval8 | R35 | M | D01 | d512 | ctx16k | – | K81/3938 | succeeded |
| cg169-p16-d512-16x16g-u128-a | eval6 | R35 | M | D01 | d512 | ctx16k | F272 | K83/4058 | succeeded |
| cg169-p16-d512-16x16g-u256-a | eval6 | R35 | M | D01 | d512 | ctx16k | F272 | K83/4186 | succeeded |
| cg169-p16-d512-16x16g-u32-a | eval6 | R35 | M | D01 | d512 | ctx16k | F272 | K83/3962 | succeeded |
| cg169-p16-d512-16x16g-u8-a | eval6 | R35 | M | D01 | d512 | ctx16k | F272 | K83/3938 | succeeded |
| cg169-p16-d512-16x16ga-u128-a | eval8 | R35 | M | D01 | d512 | ctx16k | F278 | K84/4058 | succeeded |
| cg169-p16-d512-16x16ga-u256-a | eval8 | R35 | M | D01 | d512 | ctx16k | F278 | K84/4186 | succeeded |
| cg169-p16-d512-16x16ga-u32-a | eval8 | R35 | M | D01 | d512 | ctx16k | F278 | K84/3962 | succeeded |
| cg169-p16-d512-16x16ga-u8-a | eval8 | R35 | M | D01 | d512 | ctx16k | F278 | K84/3938 | succeeded |
| cg169-p16-d512-16x16gs-u256-a | eval6 | R35 | M | D01 | d512 | ctx16k | – | K83/4186 | succeeded |
| cg169-p16-d512-16x16lr-u128-a | eval11 | R35 | M | D01 | d512 | ctx16k | – | K85/4058 | succeeded |
| cg169-p16-d512-16x16lr-u256-a | eval11 | R35 | M | D01 | d512 | ctx16k | – | K85/4186 | succeeded |
| cg169-p16-d512-16x16lr-u32-a | eval11 | R35 | M | D01 | d512 | ctx16k | – | K85/3962 | succeeded |
| cg169-p16-d512-16x16lr-u8-a | eval11 | R35 | M | D01 | d512 | ctx16k | – | K85/3938 | succeeded |
| cg169-p16-d512-16x16replay-u128-a | eval11 | R35 | M | D01 | d512 | ctx16k | – | K86/4058 | succeeded |
| cg169-p16-d512-16x16replay-u256-a | eval11 | R35 | M | D01 | d512 | ctx16k | – | K86/4186 | succeeded |
| cg169-p16-d512-16x16replay-u32-a | eval11 | R35 | M | D01 | d512 | ctx16k | – | K86/3962 | succeeded |
| cg169-p16-d512-16x16replay-u8-a | eval11 | R35 | M | D01 | d512 | ctx16k | – | K86/3938 | succeeded |
| cg169-p16-d512-16x16sg-u256-a | eval6 | R35 | M | D01 | d512 | ctx16k | F272 | K82/4186 | succeeded |
| cg169-p16-d512-16x16tail-u256-a | eval8 | R35 | M | D01 | d512 | ctx16k | F80 | K82/4186 | succeeded |
| cg169-p16-d512-16x4-u1024-a | eval11 | R35 | M | D01 | d512 | ctx16k | – | K87/4954 | succeeded |
| cg169-p16-d512-16x4-u1153-a | eval11 | R35 | M | D01 | d512 | ctx16k | – | K87/5083 | succeeded |
| cg169-p16-d512-16x4-u128-a | eval11 | R35 | M | D01 | d512 | ctx16k | – | K89/4058 | succeeded |
| cg169-p16-d512-16x4-u256-a | eval8 | R35 | M | D01 | d512 | ctx16k | – | K89/4186 | succeeded |
| cg169-p16-d512-16x4-u32-a | eval11 | R35 | M | D01 | d512 | ctx16k | – | K89/3962 | succeeded |
| cg169-p16-d512-16x4-u512-a | eval11 | R35 | M | D01 | d512 | ctx16k | – | K87/4442 | succeeded |
| cg169-p16-d512-16x4-u8-a | eval11 | R35 | M | D01 | d512 | ctx16k | – | K89/3938 | succeeded |
| cg169-p16-d512-16x4g-u128-a | eval11 | R35 | M | D01 | d512 | ctx16k | F278 | K91/4058 | succeeded |
| cg169-p16-d512-16x4g-u256-a | eval11 | R35 | M | D01 | d512 | ctx16k | F278 | K91/4186 | succeeded |
| cg169-p16-d512-16x4g-u32-a | eval11 | R35 | M | D01 | d512 | ctx16k | F278 | K91/3962 | succeeded |
| cg169-p16-d512-16x4g-u8-a | eval11 | R35 | M | D01 | d512 | ctx16k | F278 | K91/3938 | succeeded |
| cg169-p16-d512-16x4gs-u128-a | eval11 | R35 | M | D01 | d512 | ctx16k | F278 | K90/4058 | succeeded |
| cg169-p16-d512-16x4gs-u256-a | eval11 | R35 | M | D01 | d512 | ctx16k | F278 | K90/4186 | succeeded |
| cg169-p16-d512-16x4gs-u32-a | eval11 | R35 | M | D01 | d512 | ctx16k | F278 | K90/3962 | succeeded |
| cg169-p16-d512-16x4gs-u8-a | eval11 | R35 | M | D01 | d512 | ctx16k | F278 | K90/3938 | succeeded |
| cg169-p16-d512-16x4gs75-u32-a | eval11 | R35 | M | D01 | d512 | ctx16k | F278 | K92/3962 | succeeded |
| cg169-p16-d512-16x4gs75-u8-a | eval11 | R35 | M | D01 | d512 | ctx16k | F278 | K92/3938 | succeeded |
| cg169-p16-d512-16x4s-u128-a | eval11 | R35 | M | D01 | d512 | ctx16k | – | K88/4058 | succeeded |
| cg169-p16-d512-16x4s-u256-a | eval11 | R35 | M | D01 | d512 | ctx16k | – | K88/4186 | succeeded |
| cg169-p16-d512-16x4s-u32-a | eval11 | R35 | M | D01 | d512 | ctx16k | – | K88/3962 | succeeded |
| cg169-p16-d512-16x4s-u8-a | eval11 | R35 | M | D01 | d512 | ctx16k | – | K88/3938 | succeeded |
| cg169-p16-d512-16x4tail-u256-a | eval8 | R35 | M | D01 | d512 | ctx16k | F80 | K89/4186 | succeeded |
| cg169-p16-d512-16x64-u256-a | eval8 | R35 | M | D01 | d512 | ctx16k | – | K93/4186 | succeeded |
| cg169-p16-d768-16x1-u128-a | eval4 | R35 | M | D01 | d768 | ctx16k | F08 | K103/11548 | succeeded |
| cg169-p16-d768-16x1-u256-a | eval4 | R35 | M | D01 | d768 | ctx16k | – | K103/11676 | succeeded |
| cg169-p16-d768-16x1-u32-a | eval4 | R35 | M | D01 | d768 | ctx16k | F08 | K103/11452 | succeeded |
| cg169-p16-d768-16x1-u8-a | eval4 | R35 | M | D01 | d768 | ctx16k | F08 | K103/11428 | succeeded |
| cg169-p16-d768-16x16-u128-a | eval4 | R35 | M | D01 | d768 | ctx16k | F08 | K104/11548 | succeeded |
| cg169-p16-d768-16x16-u256-a | eval4 | R35 | M | D01 | d768 | ctx16k | – | K104/11676 | succeeded |
| cg169-p16-d768-16x16-u32-a | eval4 | R35 | M | D01 | d768 | ctx16k | F08 | K104/11452 | succeeded |
| cg169-p16-d768-16x16-u8-a | eval4 | R35 | M | D01 | d768 | ctx16k | F08 | K104/11428 | succeeded |
| cg169-p16-d768-16x16g-u128-a | eval8 | R35 | M | D01 | d768 | ctx16k | F273 | K105/11548 | succeeded |
| cg169-p16-d768-16x16g-u256-a | eval8 | R35 | M | D01 | d768 | ctx16k | F273 | K105/11676 | succeeded |
| cg169-p16-d768-16x16g-u32-a | eval8 | R35 | M | D01 | d768 | ctx16k | F273 | K105/11452 | succeeded |
| cg169-p16-d768-16x16g-u8-a | eval8 | R35 | M | D01 | d768 | ctx16k | F273 | K105/11428 | succeeded |
| cg169-p16-d768-16x16tail-u256-a | eval8 | R35 | M | D01 | d768 | ctx16k | F80 | K104/11676 | succeeded |
| cg169-p16-d768-16x4-u128-a | eval8 | R35 | M | D01 | d768 | ctx16k | – | K106/11548 | succeeded |
| cg169-p16-d768-16x4-u256-a | eval8 | R35 | M | D01 | d768 | ctx16k | – | K106/11676 | succeeded |
| cg169-p16-d768-16x4-u32-a | eval8 | R35 | M | D01 | d768 | ctx16k | – | K106/11452 | succeeded |
| cg169-p16-d768-16x4-u8-a | eval8 | R35 | M | D01 | d768 | ctx16k | – | K106/11428 | succeeded |
| cg169-p16-d768-16x4g-u128-a | eval11 | R35 | M | D01 | d768 | ctx16k | F278 | K107/11548 | succeeded |
| cg169-p16-d768-16x4g-u256-a | eval11 | R35 | M | D01 | d768 | ctx16k | F278 | K107/11676 | succeeded |
| cg169-p16-d768-16x4g-u32-a | eval11 | R35 | M | D01 | d768 | ctx16k | F278 | K107/11452 | succeeded |
| cg169-p16-d768-16x4g-u8-a | eval11 | R35 | M | D01 | d768 | ctx16k | F278 | K107/11428 | succeeded |
| cg169-p65-d1024-65x1-u1024-a | eval8 | R35 | M | D02 | d1024 | ctx65k | F387 | K08/40536 | succeeded |
| cg169-p65-d1024-65x1-u128-a | eval8 | R35 | M | D02 | d1024 | ctx65k | F387 | K09/39640 | succeeded |
| cg169-p65-d1024-65x1-u256-a | eval8 | R35 | M | D02 | d1024 | ctx65k | F387 | K08/39768 | succeeded |
| cg169-p65-d1024-65x1-u32-a | eval8 | R35 | M | D02 | d1024 | ctx65k | F387 | K09/39544 | succeeded |
| cg169-p65-d1024-65x1-u512-a | eval8 | R35 | M | D02 | d1024 | ctx65k | F387 | K08/40024 | succeeded |
| cg169-p65-d1024-65x1-u64-a | eval8 | R35 | M | D02 | d1024 | ctx65k | F387 | K09/39576 | succeeded |
| cg169-p65-d1024-65x1-u8-a | eval8 | R35 | M | D02 | d1024 | ctx65k | F387 | K09/39520 | succeeded |
| cg169-p65-d1024-65x16-u1024-a | eval8 | R35 | M | D02 | d1024 | ctx65k | F387 | K10/40536 | succeeded |
| cg169-p65-d1024-65x16-u128-a | eval8 | R35 | M | D02 | d1024 | ctx65k | F387 | K10/39640 | succeeded |
| cg169-p65-d1024-65x16-u1429-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F399 | K23/40941 | succeeded |
| cg169-p65-d1024-65x16-u256-a | eval8 | R35 | M | D02 | d1024 | ctx65k | F387 | K10/39768 | succeeded |
| cg169-p65-d1024-65x16-u32-a | eval8 | R35 | M | D02 | d1024 | ctx65k | F387 | K10/39544 | succeeded |
| cg169-p65-d1024-65x16-u512-a | eval8 | R35 | M | D02 | d1024 | ctx65k | F387 | K10/40024 | succeeded |
| cg169-p65-d1024-65x16-u64-a | eval8 | R35 | M | D02 | d1024 | ctx65k | F387 | K10/39576 | succeeded |
| cg169-p65-d1024-65x16-u8-a | eval8 | R35 | M | D02 | d1024 | ctx65k | F387 | K10/39520 | succeeded |
| cg169-p65-d1024-65x16g-u1024-a | eval8 | R35 | M | D02 | d1024 | ctx65k | F390 | K13/40536 | succeeded |
| cg169-p65-d1024-65x16g-u128-a | eval8 | R35 | M | D02 | d1024 | ctx65k | F390 | K22/39640 | succeeded |
| cg169-p65-d1024-65x16g-u1429-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K24/40941 | succeeded |
| cg169-p65-d1024-65x16g-u256-a | eval8 | R35 | M | D02 | d1024 | ctx65k | F390 | K13/39768 | succeeded |
| cg169-p65-d1024-65x16g-u32-a | eval8 | R35 | M | D02 | d1024 | ctx65k | F390 | K22/39544 | succeeded |
| cg169-p65-d1024-65x16g-u512-a | eval8 | R35 | M | D02 | d1024 | ctx65k | F390 | K13/40024 | succeeded |
| cg169-p65-d1024-65x16g-u64-a | eval8 | R35 | M | D02 | d1024 | ctx65k | F390 | K22/39576 | succeeded |
| cg169-p65-d1024-65x16g-u8-a | eval8 | R35 | M | D02 | d1024 | ctx65k | F390 | K22/39520 | succeeded |
| cg169-p65-d1024-65x16gavg-u128-a | train41 | R35 | Z | D02 | d1024 | ctx65k | F89 | K12/39640 | succeeded |
| cg169-p65-d1024-65x16gavg-u256-a | train41 | R35 | Z | D02 | d1024 | ctx65k | F82 | K12/39768 | succeeded |
| cg169-p65-d1024-65x16gavg-u512-a | train41 | R35 | Z | D02 | d1024 | ctx65k | F83 | K12/40024 | succeeded |
| cg169-p65-d1024-65x16gd4k-u1024-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K11/31576 | succeeded |
| cg169-p65-d1024-65x16gd4k-u128-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K30/30680 | succeeded |
| cg169-p65-d1024-65x16gd4k-u256-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K30/30808 | succeeded |
| cg169-p65-d1024-65x16gd4k-u32-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K30/30584 | succeeded |
| cg169-p65-d1024-65x16gd4k-u384-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K30/30936 | succeeded |
| cg169-p65-d1024-65x16gd4k-u512-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K30/31064 | succeeded |
| cg169-p65-d1024-65x16gd4k-u64-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K30/30616 | succeeded |
| cg169-p65-d1024-65x16gd4k-u768-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K30/31320 | succeeded |
| cg169-p65-d1024-65x16gd4k-u8-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K30/30560 | succeeded |
| cg169-p65-d1024-65x16gd4k-u896-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K11/31448 | succeeded |
| cg169-p65-d1024-65x16gd4kcap1p15m-u128-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K19/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kcap1p15m-u32-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K19/30584 | succeeded |
| cg169-p65-d1024-65x16gd4kcap1p15m-u64-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K19/30616 | succeeded |
| cg169-p65-d1024-65x16gd4kcap1p15m-u8-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K19/30560 | succeeded |
| cg169-p65-d1024-65x16gd4kcap1p35m-u128-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K14/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kcap1p35m-u32-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K14/30584 | succeeded |
| cg169-p65-d1024-65x16gd4kcap1p35m-u64-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K14/30616 | succeeded |
| cg169-p65-d1024-65x16gd4kcap1p35m-u8-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K14/30560 | succeeded |
| cg169-p65-d1024-65x16gd4kcool-u256-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K26/30808 | succeeded |
| cg169-p65-d1024-65x16gd4kcool-u768-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K31/31320 | succeeded |
| cg169-p65-d1024-65x16gd4kgattn2-u128-a | train35 | R35 | M | D02 | d1024 | ctx65k | F391 | K16/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kgattn2-u32-a | train35 | R35 | M | D02 | d1024 | ctx65k | F391 | K16/30584 | succeeded |
| cg169-p65-d1024-65x16gd4kgattn2-u64-a | train35 | R35 | M | D02 | d1024 | ctx65k | F391 | K16/30616 | succeeded |
| cg169-p65-d1024-65x16gd4kgattn2-u8-a | train35 | R35 | M | D02 | d1024 | ctx65k | F391 | K16/30560 | succeeded |
| cg169-p65-d1024-65x16gd4kgattn4-u128-a | train35 | R35 | M | D02 | d1024 | ctx65k | F391 | K17/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kgattn4-u32-a | train35 | R35 | M | D02 | d1024 | ctx65k | F391 | K17/30584 | succeeded |
| cg169-p65-d1024-65x16gd4kgattn4-u64-a | train35 | R35 | M | D02 | d1024 | ctx65k | F391 | K17/30616 | succeeded |
| cg169-p65-d1024-65x16gd4kgattn4-u8-a | train35 | R35 | M | D02 | d1024 | ctx65k | F391 | K17/30560 | succeeded |
| cg169-p65-d1024-65x16gd4kkv1-u128-a | train33 | R35 | M | D02 | d1024 | ctx65k | F392 | K18/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kkv1-u256-a | train33 | R35 | M | D02 | d1024 | ctx65k | F392 | K27/30808 | succeeded |
| cg169-p65-d1024-65x16gd4kkv1-u32-a | train33 | R35 | M | D02 | d1024 | ctx65k | F392 | K18/30584 | succeeded |
| cg169-p65-d1024-65x16gd4kkv1-u384-a | train33 | R35 | M | D02 | d1024 | ctx65k | F392 | K27/30936 | succeeded |
| cg169-p65-d1024-65x16gd4kkv1-u512-a | train33 | R35 | M | D02 | d1024 | ctx65k | F392 | K27/31064 | succeeded |
| cg169-p65-d1024-65x16gd4kkv1-u64-a | train33 | R35 | M | D02 | d1024 | ctx65k | F392 | K18/30616 | succeeded |
| cg169-p65-d1024-65x16gd4kkv1-u8-a | train33 | R35 | M | D02 | d1024 | ctx65k | F392 | K18/30560 | succeeded |
| cg169-p65-d1024-65x16gd4kmean-u768-a | train49 | R27 | TM | D02 | d1024 | ctx65k | F409 | K30/31320 | succeeded |
| cg169-p65-d1024-65x16gd4kmean128f50-u256-a | train44 | R22 | Z | D02 | d1024 | ctx65k | F90 | K30/30808 | succeeded |
| cg169-p65-d1024-65x16gd4kmean512f50-u768-a | train44 | R22 | Z | D02 | d1024 | ctx65k | F91 | K30/31320 | succeeded |
| cg169-p65-d1024-65x16gd4kpeerhalf-u128-a | train40 | R35 | Z | D02 | d1024 | ctx65k | F86 | K20/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kqb-u128-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K15/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kqb-u32-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K15/30584 | succeeded |
| cg169-p65-d1024-65x16gd4kqb-u64-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K15/30616 | succeeded |
| cg169-p65-d1024-65x16gd4kqb-u8-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K15/30560 | succeeded |
| cg169-p65-d1024-65x16gd4kqbtoreg-u128-a | eval20 | R35 | QB | D02 | d1024 | ctx65k | F28 | K15/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kr-u128-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F356 | K30/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kr-u256-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F356 | K30/30808 | succeeded |
| cg169-p65-d1024-65x16gd4kr-u384-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F356 | K30/30936 | succeeded |
| cg169-p65-d1024-65x16gd4kr-u512-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F356 | K30/31064 | succeeded |
| cg169-p65-d1024-65x16gd4kr-u768-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F356 | K30/31320 | succeeded |
| cg169-p65-d1024-65x16gd4kregtoqb-u128-a | eval20 | R35 | QB | D02 | d1024 | ctx65k | F27 | K30/30680 | succeeded |
| cg169-p65-d1024-65x16gd4krelabelswap-u128-a | train38 | R35 | M | D02 | d1024 | ctx65k | F391 | K20/30680 | succeeded |
| cg169-p65-d1024-65x16gd4krelabelswap-u32-a | train38 | R35 | M | D02 | d1024 | ctx65k | F391 | K20/30584 | succeeded |
| cg169-p65-d1024-65x16gd4krelabelswap-u64-a | train38 | R35 | M | D02 | d1024 | ctx65k | F391 | K20/30616 | succeeded |
| cg169-p65-d1024-65x16gd4krelabelswap-u8-a | train38 | R35 | M | D02 | d1024 | ctx65k | F391 | K20/30560 | succeeded |
| cg169-p65-d1024-65x16gd4krelabelweight-u128-a | train38 | R35 | M | D02 | d1024 | ctx65k | F391 | K21/30680 | succeeded |
| cg169-p65-d1024-65x16gd4krelabelweight-u32-a | train38 | R35 | M | D02 | d1024 | ctx65k | F391 | K21/30584 | succeeded |
| cg169-p65-d1024-65x16gd4krelabelweight-u64-a | train38 | R35 | M | D02 | d1024 | ctx65k | F391 | K21/30616 | succeeded |
| cg169-p65-d1024-65x16gd4krelabelweight-u8-a | train38 | R35 | M | D02 | d1024 | ctx65k | F391 | K21/30560 | succeeded |
| cg169-p65-d1024-65x16gp128-u128-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K29/30808 | succeeded |
| cg169-p65-d1024-65x16gp128-u256-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K29/30936 | succeeded |
| cg169-p65-d1024-65x16gp128-u32-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K29/30712 | succeeded |
| cg169-p65-d1024-65x16gp128-u384-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K29/31064 | succeeded |
| cg169-p65-d1024-65x16gp128-u512-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K29/31192 | succeeded |
| cg169-p65-d1024-65x16gp128-u64-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K29/30744 | succeeded |
| cg169-p65-d1024-65x16gp128-u640-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K29/31320 | succeeded |
| cg169-p65-d1024-65x16gp128-u8-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K29/30688 | succeeded |
| cg169-p65-d1024-65x16gp128r-u256-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F356 | K29/30936 | succeeded |
| cg169-p65-d1024-65x16gp128r-u384-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F356 | K29/31064 | succeeded |
| cg169-p65-d1024-65x16gp128r-u512-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F356 | K29/31192 | succeeded |
| cg169-p65-d1024-65x16gp128r-u640-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F356 | K29/31320 | succeeded |
| cg169-p65-d1024-65x16gp256-u128-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K28/30936 | succeeded |
| cg169-p65-d1024-65x16gp256-u256-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K28/31064 | succeeded |
| cg169-p65-d1024-65x16gp256-u32-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K28/30840 | succeeded |
| cg169-p65-d1024-65x16gp256-u512-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K28/31320 | succeeded |
| cg169-p65-d1024-65x16gp256-u64-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K28/30872 | succeeded |
| cg169-p65-d1024-65x16gp256-u8-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K28/30816 | succeeded |
| cg169-p65-d1024-65x16gp256r-u128-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F356 | K28/30936 | succeeded |
| cg169-p65-d1024-65x16gp256r-u256-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F356 | K28/31064 | succeeded |
| cg169-p65-d1024-65x16gp256r-u512-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F356 | K28/31320 | succeeded |
| cg169-p65-d1024-65x16gr-u1024-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F335 | K13/40536 | succeeded |
| cg169-p65-d1024-65x16gr-u128-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F356 | K22/39640 | succeeded |
| cg169-p65-d1024-65x16gr-u1429-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F398 | K24/40941 | succeeded |
| cg169-p65-d1024-65x16gr-u256-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F335 | K13/39768 | succeeded |
| cg169-p65-d1024-65x16gr-u512-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F335 | K13/40024 | succeeded |
| cg169-p65-d1024-65x16grdm-u1024-a | eval13 | R35 | M | D02 | d1024 | ctx65k | F336 | K13/40536 | succeeded |
| cg169-p65-d1024-65x16grdp-u1024-a | eval13 | R35 | M | D02 | d1024 | ctx65k | F337 | K13/40536 | succeeded |
| cg169-p65-d1024-65x16grum-u1024-a | eval13 | R35 | M | D02 | d1024 | ctx65k | F349 | K13/40536 | succeeded |
| cg169-p65-d1024-65x16grup-u1024-a | eval13 | R35 | M | D02 | d1024 | ctx65k | F350 | K13/40536 | succeeded |
| cg169-p65-d1024-65x16gs-u1024-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F390 | K12/40536 | succeeded |
| cg169-p65-d1024-65x16gs-u128-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F390 | K12/39640 | succeeded |
| cg169-p65-d1024-65x16gs-u1429-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K25/40941 | succeeded |
| cg169-p65-d1024-65x16gs-u256-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F390 | K12/39768 | succeeded |
| cg169-p65-d1024-65x16gs-u32-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F390 | K12/39544 | succeeded |
| cg169-p65-d1024-65x16gs-u512-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F390 | K12/40024 | succeeded |
| cg169-p65-d1024-65x16gs-u64-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F390 | K12/39576 | succeeded |
| cg169-p65-d1024-65x16gs-u8-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F390 | K12/39520 | succeeded |
| cg169-p65-d1024-65x16gsr-u1024-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F335 | K12/40536 | succeeded |
| cg169-p65-d1024-65x16gsr-u1429-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F398 | K25/40941 | succeeded |
| cg169-p65-d1024-65x4-u1024-a | eval8 | R35 | M | D02 | d1024 | ctx65k | F387 | K34/40536 | succeeded |
| cg169-p65-d1024-65x4-u128-a | eval8 | R35 | M | D02 | d1024 | ctx65k | F387 | K36/39640 | succeeded |
| cg169-p65-d1024-65x4-u1429-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F399 | K38/40941 | succeeded |
| cg169-p65-d1024-65x4-u256-a | eval8 | R35 | M | D02 | d1024 | ctx65k | F387 | K34/39768 | succeeded |
| cg169-p65-d1024-65x4-u32-a | eval8 | R35 | M | D02 | d1024 | ctx65k | F387 | K36/39544 | succeeded |
| cg169-p65-d1024-65x4-u512-a | eval8 | R35 | M | D02 | d1024 | ctx65k | F387 | K34/40024 | succeeded |
| cg169-p65-d1024-65x4-u64-a | eval8 | R35 | M | D02 | d1024 | ctx65k | F387 | K36/39576 | succeeded |
| cg169-p65-d1024-65x4-u8-a | eval8 | R35 | M | D02 | d1024 | ctx65k | F387 | K36/39520 | succeeded |
| cg169-p65-d1024-65x4a10-u128-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F63 | K36/39640 | succeeded |
| cg169-p65-d1024-65x4avg-u128-a | train41 | R35 | Z | D02 | d1024 | ctx65k | F94 | K32/39640 | succeeded |
| cg169-p65-d1024-65x4avg-u256-a | train41 | R35 | Z | D02 | d1024 | ctx65k | F92 | K32/39768 | succeeded |
| cg169-p65-d1024-65x4avg-u512-a | train41 | R35 | Z | D02 | d1024 | ctx65k | F93 | K32/40024 | succeeded |
| cg169-p65-d1024-65x4d4k-u128-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F399 | K43/30680 | succeeded |
| cg169-p65-d1024-65x4d4k-u256-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F399 | K43/30808 | succeeded |
| cg169-p65-d1024-65x4d4k-u32-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F399 | K43/30584 | succeeded |
| cg169-p65-d1024-65x4d4k-u384-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F399 | K43/30936 | succeeded |
| cg169-p65-d1024-65x4d4k-u512-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F399 | K43/31064 | succeeded |
| cg169-p65-d1024-65x4d4k-u64-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F399 | K43/30616 | succeeded |
| cg169-p65-d1024-65x4d4k-u768-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F399 | K43/31320 | succeeded |
| cg169-p65-d1024-65x4d4k-u8-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F399 | K43/30560 | succeeded |
| cg169-p65-d1024-65x4e-u1024-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F397 | K33/40536 | succeeded |
| cg169-p65-d1024-65x4e-u128-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F397 | K37/39640 | succeeded |
| cg169-p65-d1024-65x4e-u256-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F397 | K33/39768 | succeeded |
| cg169-p65-d1024-65x4e-u32-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F397 | K37/39544 | succeeded |
| cg169-p65-d1024-65x4e-u512-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F397 | K33/40024 | succeeded |
| cg169-p65-d1024-65x4e-u64-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F397 | K37/39576 | succeeded |
| cg169-p65-d1024-65x4e-u8-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F397 | K37/39520 | succeeded |
| cg169-p65-d1024-65x4g-u1024-a | eval8 | R35 | M | D02 | d1024 | ctx65k | F390 | K35/40536 | succeeded |
| cg169-p65-d1024-65x4g-u128-a | eval8 | R35 | M | D02 | d1024 | ctx65k | F390 | K35/39640 | succeeded |
| cg169-p65-d1024-65x4g-u1429-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K40/40941 | succeeded |
| cg169-p65-d1024-65x4g-u256-a | eval8 | R35 | M | D02 | d1024 | ctx65k | F390 | K35/39768 | succeeded |
| cg169-p65-d1024-65x4g-u32-a | eval8 | R35 | M | D02 | d1024 | ctx65k | F390 | K35/39544 | succeeded |
| cg169-p65-d1024-65x4g-u512-a | eval8 | R35 | M | D02 | d1024 | ctx65k | F390 | K35/40024 | succeeded |
| cg169-p65-d1024-65x4g-u64-a | eval8 | R35 | M | D02 | d1024 | ctx65k | F390 | K35/39576 | succeeded |
| cg169-p65-d1024-65x4g-u8-a | eval8 | R35 | M | D02 | d1024 | ctx65k | F390 | K35/39520 | succeeded |
| cg169-p65-d1024-65x4gd4k-u128-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K41/30680 | succeeded |
| cg169-p65-d1024-65x4gd4k-u256-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K41/30808 | succeeded |
| cg169-p65-d1024-65x4gd4k-u32-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K41/30584 | succeeded |
| cg169-p65-d1024-65x4gd4k-u384-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K41/30936 | succeeded |
| cg169-p65-d1024-65x4gd4k-u64-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K41/30616 | succeeded |
| cg169-p65-d1024-65x4gd4k-u8-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K41/30560 | succeeded |
| cg169-p65-d1024-65x4gr-u1024-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F335 | K35/40536 | succeeded |
| cg169-p65-d1024-65x4gr-u128-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F335 | K35/39640 | succeeded |
| cg169-p65-d1024-65x4gr-u1429-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F398 | K40/40941 | succeeded |
| cg169-p65-d1024-65x4gr-u256-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F335 | K35/39768 | succeeded |
| cg169-p65-d1024-65x4h-u128-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F399 | K42/30936 | succeeded |
| cg169-p65-d1024-65x4h-u256-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F399 | K42/31064 | succeeded |
| cg169-p65-d1024-65x4h-u32-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F399 | K42/30840 | succeeded |
| cg169-p65-d1024-65x4h-u512-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F399 | K42/31320 | succeeded |
| cg169-p65-d1024-65x4h-u64-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F399 | K42/30872 | succeeded |
| cg169-p65-d1024-65x4h-u8-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F399 | K42/30816 | succeeded |
| cg169-p65-d1024-65x4l2025-u128-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F359 | K36/39640 | succeeded |
| cg169-p65-d1024-65x4s-u1024-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F387 | K32/40536 | succeeded |
| cg169-p65-d1024-65x4s-u128-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F387 | K32/39640 | succeeded |
| cg169-p65-d1024-65x4s-u1429-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F399 | K39/40941 | succeeded |
| cg169-p65-d1024-65x4s-u256-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F387 | K32/39768 | succeeded |
| cg169-p65-d1024-65x4s-u32-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F387 | K32/39544 | succeeded |
| cg169-p65-d1024-65x4s-u512-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F387 | K32/40024 | succeeded |
| cg169-p65-d1024-65x4s-u64-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F387 | K32/39576 | succeeded |
| cg169-p65-d1024-65x4s-u8-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F387 | K32/39520 | succeeded |
| cg169-p65-d1024-65x8gd4k-u128-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K44/30680 | succeeded |
| cg169-p65-d1024-65x8gd4k-u256-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K44/30808 | succeeded |
| cg169-p65-d1024-65x8gd4k-u32-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K44/30584 | succeeded |
| cg169-p65-d1024-65x8gd4k-u384-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K44/30936 | succeeded |
| cg169-p65-d1024-65x8gd4k-u64-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K44/30616 | succeeded |
| cg169-p65-d1024-65x8gd4k-u8-a | eval11 | R35 | M | D02 | d1024 | ctx65k | F391 | K44/30560 | succeeded |
| cg169-p65-d1536-65x16-u1024-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F399 | K49/118410 | succeeded |
| cg169-p65-d1536-65x16-u128-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F387 | K50/117514 | succeeded |
| cg169-p65-d1536-65x16-u256-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F399 | K49/117642 | succeeded |
| cg169-p65-d1536-65x16-u32-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F387 | K50/117418 | succeeded |
| cg169-p65-d1536-65x16-u512-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F399 | K49/117898 | succeeded |
| cg169-p65-d1536-65x16-u64-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F387 | K50/117450 | succeeded |
| cg169-p65-d1536-65x16-u8-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F387 | K50/117394 | succeeded |
| cg169-p65-d1536-65x16cp4-u128-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F399 | K53/117514 | succeeded |
| cg169-p65-d1536-65x16cp4-u256-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F399 | K53/117642 | succeeded |
| cg169-p65-d1536-65x16cp4-u32-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F399 | K53/117418 | succeeded |
| cg169-p65-d1536-65x16cp4-u512-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F399 | K53/117898 | succeeded |
| cg169-p65-d1536-65x16cp4-u64-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F399 | K53/117450 | succeeded |
| cg169-p65-d1536-65x16cp4-u8-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F399 | K53/117394 | succeeded |
| cg169-p65-d1536-65x16g-u128-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F391 | K52/117514 | succeeded |
| cg169-p65-d1536-65x16g-u256-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F391 | K52/117642 | succeeded |
| cg169-p65-d1536-65x16g-u32-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F391 | K52/117418 | succeeded |
| cg169-p65-d1536-65x16g-u512-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F391 | K52/117898 | succeeded |
| cg169-p65-d1536-65x16g-u64-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F391 | K52/117450 | succeeded |
| cg169-p65-d1536-65x16g-u8-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F391 | K52/117394 | succeeded |
| cg169-p65-d1536-65x16gd4k-u1024-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F391 | K51/91791 | succeeded |
| cg169-p65-d1536-65x16gd4k-u128-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F391 | K54/90895 | succeeded |
| cg169-p65-d1536-65x16gd4k-u1280-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F391 | K51/92047 | succeeded |
| cg169-p65-d1536-65x16gd4k-u256-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F391 | K54/91023 | succeeded |
| cg169-p65-d1536-65x16gd4k-u32-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F391 | K54/90799 | succeeded |
| cg169-p65-d1536-65x16gd4k-u384-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F391 | K54/91151 | succeeded |
| cg169-p65-d1536-65x16gd4k-u512-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F391 | K54/91279 | succeeded |
| cg169-p65-d1536-65x16gd4k-u64-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F391 | K54/90831 | succeeded |
| cg169-p65-d1536-65x16gd4k-u768-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F391 | K54/91535 | succeeded |
| cg169-p65-d1536-65x16gd4k-u8-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F391 | K54/90775 | succeeded |
| cg169-p65-d1536-65x16gd4kcool-u768-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F391 | K55/91535 | succeeded |
| cg169-p65-d1536-65x16gd4kmean-u768-a | train49 | R32 | TM | D02 | d1536 | ctx65k | F410 | K54/91535 | succeeded |
| cg169-p65-d1536-65x4-u1024-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F399 | K57/118410 | succeeded |
| cg169-p65-d1536-65x4-u128-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F387 | K58/117514 | succeeded |
| cg169-p65-d1536-65x4-u256-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F399 | K57/117642 | succeeded |
| cg169-p65-d1536-65x4-u32-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F387 | K58/117418 | succeeded |
| cg169-p65-d1536-65x4-u512-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F399 | K57/117898 | succeeded |
| cg169-p65-d1536-65x4-u64-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F387 | K58/117450 | succeeded |
| cg169-p65-d1536-65x4-u8-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F387 | K58/117394 | succeeded |
| cg169-p65-d1536-65x4a10-u128-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F63 | K58/117514 | succeeded |
| cg169-p65-d1536-65x4cp4-u128-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F399 | K60/117514 | succeeded |
| cg169-p65-d1536-65x4cp4-u256-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F399 | K60/117642 | succeeded |
| cg169-p65-d1536-65x4cp4-u32-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F399 | K60/117418 | succeeded |
| cg169-p65-d1536-65x4cp4-u512-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F399 | K60/117898 | succeeded |
| cg169-p65-d1536-65x4cp4-u64-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F399 | K60/117450 | succeeded |
| cg169-p65-d1536-65x4cp4-u8-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F399 | K60/117394 | succeeded |
| cg169-p65-d1536-65x4g-u128-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F391 | K59/117514 | succeeded |
| cg169-p65-d1536-65x4g-u256-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F391 | K59/117642 | succeeded |
| cg169-p65-d1536-65x4g-u32-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F391 | K59/117418 | succeeded |
| cg169-p65-d1536-65x4g-u512-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F391 | K59/117898 | succeeded |
| cg169-p65-d1536-65x4g-u64-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F391 | K59/117450 | succeeded |
| cg169-p65-d1536-65x4g-u8-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F391 | K59/117394 | succeeded |
| cg169-p65-d1536-65x4gd4k-u128-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F391 | K56/90895 | succeeded |
| cg169-p65-d1536-65x4gd4k-u256-a | eval11 | R29 | M | D02 | d1536 | ctx65k | F391 | K56/91023 | succeeded |
| cg169-p65-d2048-65x16-u128-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F399 | K73/222964 | succeeded |
| cg169-p65-d2048-65x16-u256-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F399 | K73/223092 | succeeded |
| cg169-p65-d2048-65x16-u32-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F387 | K73/222868 | succeeded |
| cg169-p65-d2048-65x16-u512-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F399 | K73/223348 | succeeded |
| cg169-p65-d2048-65x16-u64-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F387 | K73/222900 | succeeded |
| cg169-p65-d2048-65x16-u8-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F387 | K73/222844 | succeeded |
| cg169-p65-d2048-65x16g-u1024-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F391 | K71/223860 | succeeded |
| cg169-p65-d2048-65x16g-u128-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F391 | K74/222964 | succeeded |
| cg169-p65-d2048-65x16g-u2048-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F391 | K71/224884 | succeeded |
| cg169-p65-d2048-65x16g-u256-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F391 | K74/223092 | succeeded |
| cg169-p65-d2048-65x16g-u32-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F391 | K74/222868 | succeeded |
| cg169-p65-d2048-65x16g-u512-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F391 | K74/223348 | succeeded |
| cg169-p65-d2048-65x16g-u64-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F391 | K74/222900 | succeeded |
| cg169-p65-d2048-65x16g-u8-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F391 | K74/222844 | succeeded |
| cg169-p65-d2048-65x16gd4k-u1024-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F391 | K69/221812 | succeeded |
| cg169-p65-d2048-65x16gd4k-u128-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F391 | K69/220916 | succeeded |
| cg169-p65-d2048-65x16gd4k-u1466-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F391 | K69/222254 | succeeded |
| cg169-p65-d2048-65x16gd4k-u1536-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F391 | K69/222324 | succeeded |
| cg169-p65-d2048-65x16gd4k-u1594-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F391 | K69/222382 | succeeded |
| cg169-p65-d2048-65x16gd4k-u1850-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F391 | K69/222638 | succeeded |
| cg169-p65-d2048-65x16gd4k-u2048-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F391 | K69/222836 | succeeded |
| cg169-p65-d2048-65x16gd4k-u2048-recentn125-a | train34 | R19 | M | D02 | d2048 | ctx65k | F395 | K69/222836 | succeeded |
| cg169-p65-d2048-65x16gd4k-u2048-recentp125-a | train34 | R19 | M | D02 | d2048 | ctx65k | F396 | K69/222836 | succeeded |
| cg169-p65-d2048-65x16gd4k-u2176-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F391 | K72/222964 | succeeded |
| cg169-p65-d2048-65x16gd4k-u2304-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F391 | K72/223092 | succeeded |
| cg169-p65-d2048-65x16gd4k-u2362-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F391 | K72/223150 | succeeded |
| cg169-p65-d2048-65x16gd4k-u256-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F391 | K69/221044 | succeeded |
| cg169-p65-d2048-65x16gd4k-u2560-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F391 | K72/223348 | succeeded |
| cg169-p65-d2048-65x16gd4k-u3072-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F391 | K72/223860 | succeeded |
| cg169-p65-d2048-65x16gd4k-u32-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F391 | K69/220820 | succeeded |
| cg169-p65-d2048-65x16gd4k-u3386-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F391 | K72/224174 | succeeded |
| cg169-p65-d2048-65x16gd4k-u3584-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F391 | K72/224372 | succeeded |
| cg169-p65-d2048-65x16gd4k-u384-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F391 | K69/221172 | succeeded |
| cg169-p65-d2048-65x16gd4k-u4096-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F391 | K72/224884 | succeeded |
| cg169-p65-d2048-65x16gd4k-u512-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F391 | K69/221300 | succeeded |
| cg169-p65-d2048-65x16gd4k-u64-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F391 | K69/220852 | succeeded |
| cg169-p65-d2048-65x16gd4k-u768-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F391 | K69/221556 | succeeded |
| cg169-p65-d2048-65x16gd4k-u8-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F391 | K69/220796 | succeeded |
| cg169-p65-d2048-65x16gd4kcool-u2048-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F391 | K70/222836 | succeeded |
| cg169-p65-d2048-65x16gd4kmean-u4096-a | train49 | R17 | TM | D02 | d2048 | ctx65k | F407 | K72/224884 | succeeded |
| cg169-p65-d2048-65x16gd4kmean1536f50-u2048-a | train44 | R19 | Z | D02 | d2048 | ctx65k | F95 | K69/222836 | succeeded |
| cg169-p65-d2048-65x16gd4kmean1850f50-u2048-a | train44 | R19 | Z | D02 | d2048 | ctx65k | F96 | K69/222836 | succeeded |
| cg169-p65-d2048-65x16gd4kr-u1024-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F356 | K69/221812 | succeeded |
| cg169-p65-d2048-65x16gd4kr-u2048-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F356 | K69/222836 | succeeded |
| cg169-p65-d2048-65x16gd4kr-u512-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F356 | K69/221300 | succeeded |
| cg169-p65-d2048-65x16gr-u1024-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F356 | K71/223860 | succeeded |
| cg169-p65-d2048-65x16gr-u128-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F335 | K74/222964 | succeeded |
| cg169-p65-d2048-65x16gr-u2048-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F356 | K71/224884 | succeeded |
| cg169-p65-d2048-65x16gr-u256-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F335 | K74/223092 | succeeded |
| cg169-p65-d2048-65x16gr-u512-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F398 | K74/223348 | succeeded |
| cg169-p65-d2048-65x4-u1024-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F399 | K76/223860 | succeeded |
| cg169-p65-d2048-65x4-u128-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F399 | K77/222964 | succeeded |
| cg169-p65-d2048-65x4-u2048-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F399 | K76/224884 | succeeded |
| cg169-p65-d2048-65x4-u256-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F399 | K77/223092 | succeeded |
| cg169-p65-d2048-65x4-u32-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F399 | K77/222868 | succeeded |
| cg169-p65-d2048-65x4-u512-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F399 | K77/223348 | succeeded |
| cg169-p65-d2048-65x4-u64-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F399 | K77/222900 | succeeded |
| cg169-p65-d2048-65x4-u8-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F399 | K77/222844 | succeeded |
| cg169-p65-d2048-65x4a10-u512-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F63 | K77/223348 | succeeded |
| cg169-p65-d2048-65x4g-u128-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F391 | K78/222964 | succeeded |
| cg169-p65-d2048-65x4g-u256-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F391 | K78/223092 | succeeded |
| cg169-p65-d2048-65x4g-u32-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F390 | K78/222868 | succeeded |
| cg169-p65-d2048-65x4g-u512-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F391 | K78/223348 | succeeded |
| cg169-p65-d2048-65x4g-u64-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F390 | K78/222900 | succeeded |
| cg169-p65-d2048-65x4g-u8-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F390 | K78/222844 | succeeded |
| cg169-p65-d2048-65x4gr-u128-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F335 | K78/222964 | succeeded |
| cg169-p65-d2048-65x4gr-u256-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F335 | K78/223092 | succeeded |
| cg169-p65-d2048-65x4gr-u512-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F335 | K78/223348 | succeeded |
| cg169-p65-d2048-65x4lr-u128-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F399 | K75/222964 | succeeded |
| cg169-p65-d2048-65x4lr-u32-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F399 | K75/222868 | succeeded |
| cg169-p65-d2048-65x4lr-u64-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F399 | K75/222900 | succeeded |
| cg169-p65-d2048-65x4lr-u8-a | eval11 | R19 | M | D02 | d2048 | ctx65k | F399 | K75/222844 | succeeded |
| cg169-p65-d512-65x1-u128-a | eval4 | R35 | M | D02 | d512 | ctx65k | F387 | K96/5211 | succeeded |
| cg169-p65-d512-65x1-u32-a | eval4 | R35 | M | D02 | d512 | ctx65k | F387 | K96/5115 | succeeded |
| cg169-p65-d512-65x1-u64-a | eval4 | R35 | M | D02 | d512 | ctx65k | F387 | K96/5147 | succeeded |
| cg169-p65-d512-65x1-u8-a | eval4 | R35 | M | D02 | d512 | ctx65k | F387 | K96/5091 | succeeded |
| cg169-p65-d512-65x16-u128-a | eval4 | R35 | M | D02 | d512 | ctx65k | F387 | K97/5211 | succeeded |
| cg169-p65-d512-65x16-u32-a | eval4 | R35 | M | D02 | d512 | ctx65k | F387 | K97/5115 | succeeded |
| cg169-p65-d512-65x16-u64-a | eval4 | R35 | M | D02 | d512 | ctx65k | F387 | K97/5147 | succeeded |
| cg169-p65-d512-65x16-u8-a | eval4 | R35 | M | D02 | d512 | ctx65k | F387 | K97/5091 | succeeded |
| cg169-p65-d512-65x16g-u128-a | eval6 | R35 | M | D02 | d512 | ctx65k | F282 | K98/5211 | succeeded |
| cg169-p65-d512-65x16g-u32-a | eval6 | R35 | M | D02 | d512 | ctx65k | F282 | K98/5115 | succeeded |
| cg169-p65-d512-65x16g-u64-a | eval6 | R35 | M | D02 | d512 | ctx65k | F282 | K98/5147 | succeeded |
| cg169-p65-d512-65x16g-u8-a | eval6 | R35 | M | D02 | d512 | ctx65k | F282 | K98/5091 | succeeded |
| cg169-p65-d512-65x16gs-u128-a | eval6 | R35 | M | D02 | d512 | ctx65k | F387 | K98/5211 | succeeded |
| cg169-p65-d512-65x16sg-u128-a | eval6 | R35 | M | D02 | d512 | ctx65k | F389 | K97/5211 | succeeded |
| cg169-p65-d512-65x4-u128-a | eval8 | R35 | M | D02 | d512 | ctx65k | F387 | K99/5211 | succeeded |
| cg169-p65-d512-65x4f-u128-a | eval11 | R35 | M | D02 | d512 | ctx65k | F387 | K100/5211 | succeeded |
| cg169-p65-d512-65x4f-u184-a | eval11 | R35 | M | D02 | d512 | ctx65k | F387 | K100/5267 | succeeded |
| cg169-p65-d512-65x4f-u32-a | eval11 | R35 | M | D02 | d512 | ctx65k | F387 | K100/5115 | succeeded |
| cg169-p65-d512-65x4f-u64-a | eval11 | R35 | M | D02 | d512 | ctx65k | F387 | K100/5147 | succeeded |
| cg169-p65-d512-65x4f-u8-a | eval11 | R35 | M | D02 | d512 | ctx65k | F387 | K100/5091 | succeeded |
| cg169-p65-d512-65x4fg-u128-a | eval11 | R35 | M | D02 | d512 | ctx65k | F390 | K101/5211 | succeeded |
| cg169-p65-d512-65x4fg-u184-a | eval11 | R35 | M | D02 | d512 | ctx65k | F390 | K101/5267 | succeeded |
| cg169-p65-d512-65x4fg-u32-a | eval11 | R35 | M | D02 | d512 | ctx65k | F390 | K101/5115 | succeeded |
| cg169-p65-d512-65x4fg-u64-a | eval11 | R35 | M | D02 | d512 | ctx65k | F390 | K101/5147 | succeeded |
| cg169-p65-d512-65x4fg-u8-a | eval11 | R35 | M | D02 | d512 | ctx65k | F390 | K101/5091 | succeeded |
| cg169-p65-d512-65x4fgr-u128-a | eval11 | R35 | M | D02 | d512 | ctx65k | F335 | K101/5211 | succeeded |
| cg169-p65-d512-65x4fgr-u184-a | eval11 | R35 | M | D02 | d512 | ctx65k | F335 | K101/5267 | succeeded |
| cg169-p65-d512-65x64-u128-a | eval8 | R35 | M | D02 | d512 | ctx65k | F387 | K102/5211 | succeeded |
| cg169-p65-d768-65x1-u128-a | eval8 | R35 | M | D02 | d768 | ctx65k | F387 | K110/14897 | succeeded |
| cg169-p65-d768-65x1-u256-a | eval8 | R35 | M | D02 | d768 | ctx65k | F387 | K111/15025 | succeeded |
| cg169-p65-d768-65x1-u32-a | eval8 | R35 | M | D02 | d768 | ctx65k | F387 | K110/14801 | succeeded |
| cg169-p65-d768-65x1-u384-a | eval8 | R35 | M | D02 | d768 | ctx65k | F387 | K111/15153 | succeeded |
| cg169-p65-d768-65x1-u64-a | eval8 | R35 | M | D02 | d768 | ctx65k | F387 | K110/14833 | succeeded |
| cg169-p65-d768-65x1-u8-a | eval8 | R35 | M | D02 | d768 | ctx65k | F387 | K110/14777 | succeeded |
| cg169-p65-d768-65x16-u128-a | eval8 | R35 | M | D02 | d768 | ctx65k | F387 | K141/14897 | succeeded |
| cg169-p65-d768-65x16-u256-a | eval8 | R35 | M | D02 | d768 | ctx65k | F387 | K141/15025 | succeeded |
| cg169-p65-d768-65x16-u32-a | eval8 | R35 | M | D02 | d768 | ctx65k | F387 | K141/14801 | succeeded |
| cg169-p65-d768-65x16-u384-a | eval8 | R35 | M | D02 | d768 | ctx65k | F387 | K141/15153 | succeeded |
| cg169-p65-d768-65x16-u512-a | eval11 | R35 | M | D02 | d768 | ctx65k | F399 | K144/15281 | succeeded |
| cg169-p65-d768-65x16-u534-a | eval11 | R35 | M | D02 | d768 | ctx65k | F399 | K144/15303 | succeeded |
| cg169-p65-d768-65x16-u64-a | eval8 | R35 | M | D02 | d768 | ctx65k | F387 | K141/14833 | succeeded |
| cg169-p65-d768-65x16-u8-a | eval8 | R35 | M | D02 | d768 | ctx65k | F387 | K141/14777 | succeeded |
| cg169-p65-d768-65x16g-u128-a | eval8 | R35 | M | D02 | d768 | ctx65k | F390 | K130/14897 | succeeded |
| cg169-p65-d768-65x16g-u256-a | eval8 | R35 | M | D02 | d768 | ctx65k | F390 | K142/15025 | succeeded |
| cg169-p65-d768-65x16g-u32-a | eval8 | R35 | M | D02 | d768 | ctx65k | F390 | K130/14801 | succeeded |
| cg169-p65-d768-65x16g-u384-a | eval8 | R35 | M | D02 | d768 | ctx65k | F390 | K142/15153 | succeeded |
| cg169-p65-d768-65x16g-u512-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K145/15281 | succeeded |
| cg169-p65-d768-65x16g-u534-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K145/15303 | succeeded |
| cg169-p65-d768-65x16g-u64-a | eval8 | R35 | M | D02 | d768 | ctx65k | F390 | K130/14833 | succeeded |
| cg169-p65-d768-65x16g-u8-a | eval8 | R35 | M | D02 | d768 | ctx65k | F390 | K130/14777 | succeeded |
| cg169-p65-d768-65x16gd4k-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K148/11548 | succeeded |
| cg169-p65-d768-65x16gd4k-u256-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K148/11676 | succeeded |
| cg169-p65-d768-65x16gd4k-u32-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K148/11452 | succeeded |
| cg169-p65-d768-65x16gd4k-u384-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K148/11804 | succeeded |
| cg169-p65-d768-65x16gd4k-u512-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K148/11932 | succeeded |
| cg169-p65-d768-65x16gd4k-u64-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K148/11484 | succeeded |
| cg169-p65-d768-65x16gd4k-u768-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K148/12188 | succeeded |
| cg169-p65-d768-65x16gd4k-u8-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K148/11428 | succeeded |
| cg169-p65-d768-65x16gd4kadam-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K135/11548 | succeeded |
| cg169-p65-d768-65x16gd4kadam-u256-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K135/11676 | succeeded |
| cg169-p65-d768-65x16gd4kadam-u32-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K135/11452 | succeeded |
| cg169-p65-d768-65x16gd4kadam-u64-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K135/11484 | succeeded |
| cg169-p65-d768-65x16gd4kadam-u8-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K135/11428 | succeeded |
| cg169-p65-d768-65x16gd4kadamr-u256-a | eval11 | R35 | M | D02 | d768 | ctx65k | F356 | K135/11676 | succeeded |
| cg169-p65-d768-65x16gd4kall-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K140/11548 | succeeded |
| cg169-p65-d768-65x16gd4kall-u256-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K140/11676 | succeeded |
| cg169-p65-d768-65x16gd4kall-u32-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K140/11452 | succeeded |
| cg169-p65-d768-65x16gd4kall-u64-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K140/11484 | succeeded |
| cg169-p65-d768-65x16gd4kall-u8-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K140/11428 | succeeded |
| cg169-p65-d768-65x16gd4kallr-u256-a | eval11 | R35 | M | D02 | d768 | ctx65k | F356 | K140/11676 | succeeded |
| cg169-p65-d768-65x16gd4kbank-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K136/11548 | succeeded |
| cg169-p65-d768-65x16gd4kbank-u256-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K136/11676 | succeeded |
| cg169-p65-d768-65x16gd4kbank-u32-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K136/11452 | succeeded |
| cg169-p65-d768-65x16gd4kbank-u64-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K136/11484 | succeeded |
| cg169-p65-d768-65x16gd4kbank-u8-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K136/11428 | succeeded |
| cg169-p65-d768-65x16gd4kbankr-u256-a | eval11 | R35 | M | D02 | d768 | ctx65k | F356 | K136/11676 | succeeded |
| cg169-p65-d768-65x16gd4kboth-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K137/11548 | succeeded |
| cg169-p65-d768-65x16gd4kboth-u256-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K137/11676 | succeeded |
| cg169-p65-d768-65x16gd4kboth-u32-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K137/11452 | succeeded |
| cg169-p65-d768-65x16gd4kboth-u64-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K137/11484 | succeeded |
| cg169-p65-d768-65x16gd4kboth-u8-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K137/11428 | succeeded |
| cg169-p65-d768-65x16gd4kbothr-u256-a | eval11 | R35 | M | D02 | d768 | ctx65k | F356 | K137/11676 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p35-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K112/11548 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p35-u32-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K112/11452 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p35-u64-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K112/11484 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p35-u8-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K112/11428 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p5-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K113/11548 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p5-u32-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K113/11452 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p5-u64-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K113/11484 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p5-u8-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K113/11428 | succeeded |
| cg169-p65-d768-65x16gd4kchoicerestricted-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K114/11548 | succeeded |
| cg169-p65-d768-65x16gd4kchoicerestricted-u64-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K114/11484 | succeeded |
| cg169-p65-d768-65x16gd4kchoiceunrestricted-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K115/11548 | succeeded |
| cg169-p65-d768-65x16gd4kchoiceunrestricted-u64-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K115/11484 | succeeded |
| cg169-p65-d768-65x16gd4kcool-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K116/11548 | succeeded |
| cg169-p65-d768-65x16gd4kcool-u768-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K147/12188 | succeeded |
| cg169-p65-d768-65x16gd4kdstadaptive-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K117/11548 | succeeded |
| cg169-p65-d768-65x16gd4kdstadaptive-u32-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K117/11452 | succeeded |
| cg169-p65-d768-65x16gd4kdstadaptive-u64-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K117/11484 | succeeded |
| cg169-p65-d768-65x16gd4kdstadaptive-u8-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K117/11428 | succeeded |
| cg169-p65-d768-65x16gd4kdstce-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K118/11548 | succeeded |
| cg169-p65-d768-65x16gd4kdstce-u32-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K118/11452 | succeeded |
| cg169-p65-d768-65x16gd4kdstce-u64-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K118/11484 | succeeded |
| cg169-p65-d768-65x16gd4kdstce-u8-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K118/11428 | succeeded |
| cg169-p65-d768-65x16gd4kdstconstant-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K119/11548 | succeeded |
| cg169-p65-d768-65x16gd4kdstconstant-u32-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K119/11452 | succeeded |
| cg169-p65-d768-65x16gd4kdstconstant-u64-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K119/11484 | succeeded |
| cg169-p65-d768-65x16gd4kdstconstant-u8-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K119/11428 | succeeded |
| cg169-p65-d768-65x16gd4kgattn0p5-u128-a | train35 | R35 | M | D02 | d768 | ctx65k | F391 | K121/11548 | succeeded |
| cg169-p65-d768-65x16gd4kgattn0p5-u32-a | train35 | R35 | M | D02 | d768 | ctx65k | F391 | K121/11452 | succeeded |
| cg169-p65-d768-65x16gd4kgattn0p5-u64-a | train35 | R35 | M | D02 | d768 | ctx65k | F391 | K121/11484 | succeeded |
| cg169-p65-d768-65x16gd4kgattn0p5-u8-a | train35 | R35 | M | D02 | d768 | ctx65k | F391 | K121/11428 | succeeded |
| cg169-p65-d768-65x16gd4kgattn2-u128-a | train35 | R35 | M | D02 | d768 | ctx65k | F391 | K122/11548 | succeeded |
| cg169-p65-d768-65x16gd4kgattn2-u256-a | train35 | R35 | M | D02 | d768 | ctx65k | F391 | K138/11676 | succeeded |
| cg169-p65-d768-65x16gd4kgattn2-u32-a | train35 | R35 | M | D02 | d768 | ctx65k | F391 | K122/11452 | succeeded |
| cg169-p65-d768-65x16gd4kgattn2-u64-a | train35 | R35 | M | D02 | d768 | ctx65k | F391 | K122/11484 | succeeded |
| cg169-p65-d768-65x16gd4kgattn2-u8-a | train35 | R35 | M | D02 | d768 | ctx65k | F391 | K122/11428 | succeeded |
| cg169-p65-d768-65x16gd4kgattn4-u128-a | train35 | R35 | M | D02 | d768 | ctx65k | F391 | K123/11548 | succeeded |
| cg169-p65-d768-65x16gd4kgattn4-u256-a | train35 | R35 | M | D02 | d768 | ctx65k | F391 | K139/11676 | succeeded |
| cg169-p65-d768-65x16gd4kgattn4-u32-a | train35 | R35 | M | D02 | d768 | ctx65k | F391 | K123/11452 | succeeded |
| cg169-p65-d768-65x16gd4kgattn4-u64-a | train35 | R35 | M | D02 | d768 | ctx65k | F391 | K123/11484 | succeeded |
| cg169-p65-d768-65x16gd4kgattn4-u8-a | train35 | R35 | M | D02 | d768 | ctx65k | F391 | K123/11428 | succeeded |
| cg169-p65-d768-65x16gd4khgradaligned-u128-a | train39 | R35 | M | D02 | d768 | ctx65k | F391 | K124/11548 | succeeded |
| cg169-p65-d768-65x16gd4khgradaligned-u32-a | train39 | R35 | M | D02 | d768 | ctx65k | F391 | K124/11452 | succeeded |
| cg169-p65-d768-65x16gd4khgradaligned-u64-a | train39 | R35 | M | D02 | d768 | ctx65k | F391 | K124/11484 | succeeded |
| cg169-p65-d768-65x16gd4khgradaligned-u8-a | train39 | R35 | M | D02 | d768 | ctx65k | F391 | K124/11428 | succeeded |
| cg169-p65-d768-65x16gd4khgradrotated-u128-a | train39 | R35 | M | D02 | d768 | ctx65k | F391 | K125/11548 | succeeded |
| cg169-p65-d768-65x16gd4khgradrotated-u32-a | train39 | R35 | M | D02 | d768 | ctx65k | F391 | K125/11452 | succeeded |
| cg169-p65-d768-65x16gd4khgradrotated-u64-a | train39 | R35 | M | D02 | d768 | ctx65k | F391 | K125/11484 | succeeded |
| cg169-p65-d768-65x16gd4khgradrotated-u8-a | train39 | R35 | M | D02 | d768 | ctx65k | F391 | K125/11428 | succeeded |
| cg169-p65-d768-65x16gd4kmean-u768-a | train49 | R23 | TM | D02 | d768 | ctx65k | F405 | K148/12188 | succeeded |
| cg169-p65-d768-65x16gd4kmean128f50-u256-a | train44 | R22 | Z | D02 | d768 | ctx65k | F108 | K148/11676 | succeeded |
| cg169-p65-d768-65x16gd4kmean512f50-u768-a | train44 | R22 | Z | D02 | d768 | ctx65k | F112 | K148/12188 | succeeded |
| cg169-p65-d768-65x16gd4kpeerhalf-u128-a | train40 | R35 | Z | D02 | d768 | ctx65k | F103 | K128/11548 | succeeded |
| cg169-p65-d768-65x16gd4kpeersa-u128-a | train40 | R35 | Z | D02 | d768 | ctx65k | F107 | K128/11548 | succeeded |
| cg169-p65-d768-65x16gd4kpeerwa-u128-a | train40 | R35 | Z | D02 | d768 | ctx65k | F100 | K129/11548 | succeeded |
| cg169-p65-d768-65x16gd4kpeerwhalf-u128-a | train40 | R35 | Z | D02 | d768 | ctx65k | F110 | K129/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqb-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K120/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqb-u32-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K120/11452 | succeeded |
| cg169-p65-d768-65x16gd4kqb-u64-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K120/11484 | succeeded |
| cg169-p65-d768-65x16gd4kqb-u8-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K120/11428 | succeeded |
| cg169-p65-d768-65x16gd4kqbself-u128-a | eval20 | R35 | QB | D02 | d768 | ctx65k | F30 | K148/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqbtoreg-u128-a | eval20 | R35 | QB | D02 | d768 | ctx65k | F30 | K120/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqgate0p1-u128-a | train37 | R35 | M | D02 | d768 | ctx65k | F394 | K126/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqgate0p1-u32-a | train37 | R35 | M | D02 | d768 | ctx65k | F394 | K126/11452 | succeeded |
| cg169-p65-d768-65x16gd4kqgate0p1-u64-a | train37 | R35 | M | D02 | d768 | ctx65k | F394 | K126/11484 | succeeded |
| cg169-p65-d768-65x16gd4kqgate0p1-u8-a | train37 | R35 | M | D02 | d768 | ctx65k | F394 | K126/11428 | succeeded |
| cg169-p65-d768-65x16gd4kqgate0p1base-u128-a | train37 | R35 | M | D02 | d768 | ctx65k | F394 | K148/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqgate0p1off-u128-a | train37 | R35 | M | D02 | d768 | ctx65k | F391 | K126/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqgatem0p1-u128-a | train37 | R35 | M | D02 | d768 | ctx65k | F393 | K127/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqgatem0p1-u32-a | train37 | R35 | M | D02 | d768 | ctx65k | F393 | K127/11452 | succeeded |
| cg169-p65-d768-65x16gd4kqgatem0p1-u64-a | train37 | R35 | M | D02 | d768 | ctx65k | F393 | K127/11484 | succeeded |
| cg169-p65-d768-65x16gd4kqgatem0p1-u8-a | train37 | R35 | M | D02 | d768 | ctx65k | F393 | K127/11428 | succeeded |
| cg169-p65-d768-65x16gd4kqgatem0p1base-u128-a | train37 | R35 | M | D02 | d768 | ctx65k | F393 | K148/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqgatem0p1off-u128-a | train37 | R35 | M | D02 | d768 | ctx65k | F391 | K127/11548 | succeeded |
| cg169-p65-d768-65x16gd4kr-u256-a | eval11 | R35 | M | D02 | d768 | ctx65k | F356 | K148/11676 | succeeded |
| cg169-p65-d768-65x16gd4kr-u384-a | eval11 | R35 | M | D02 | d768 | ctx65k | F356 | K148/11804 | succeeded |
| cg169-p65-d768-65x16gd4kr-u512-a | eval11 | R35 | M | D02 | d768 | ctx65k | F356 | K148/11932 | succeeded |
| cg169-p65-d768-65x16gd4kr-u768-a | eval11 | R35 | M | D02 | d768 | ctx65k | F356 | K148/12188 | succeeded |
| cg169-p65-d768-65x16gd4kregtoqb-u128-a | eval20 | R35 | QB | D02 | d768 | ctx65k | F29 | K148/11548 | succeeded |
| cg169-p65-d768-65x16gd4krelabelswap-u128-a | train38 | R35 | M | D02 | d768 | ctx65k | F391 | K128/11548 | succeeded |
| cg169-p65-d768-65x16gd4krelabelswap-u32-a | train38 | R35 | M | D02 | d768 | ctx65k | F391 | K128/11452 | succeeded |
| cg169-p65-d768-65x16gd4krelabelswap-u64-a | train38 | R35 | M | D02 | d768 | ctx65k | F391 | K128/11484 | succeeded |
| cg169-p65-d768-65x16gd4krelabelswap-u8-a | train38 | R35 | M | D02 | d768 | ctx65k | F391 | K128/11428 | succeeded |
| cg169-p65-d768-65x16gd4krelabelweight-u128-a | train38 | R35 | M | D02 | d768 | ctx65k | F391 | K129/11548 | succeeded |
| cg169-p65-d768-65x16gd4krelabelweight-u32-a | train38 | R35 | M | D02 | d768 | ctx65k | F391 | K129/11452 | succeeded |
| cg169-p65-d768-65x16gd4krelabelweight-u64-a | train38 | R35 | M | D02 | d768 | ctx65k | F391 | K129/11484 | succeeded |
| cg169-p65-d768-65x16gd4krelabelweight-u8-a | train38 | R35 | M | D02 | d768 | ctx65k | F391 | K129/11428 | succeeded |
| cg169-p65-d768-65x16gd4ks65537-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K134/11548 | succeeded |
| cg169-p65-d768-65x16gd4ks65537-u32-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K134/11452 | succeeded |
| cg169-p65-d768-65x16gd4ks65537-u64-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K134/11484 | succeeded |
| cg169-p65-d768-65x16gd4ks65537-u8-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K134/11428 | succeeded |
| cg169-p65-d768-65x16gh-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F390 | K131/14897 | succeeded |
| cg169-p65-d768-65x16gh-u32-a | eval11 | R35 | M | D02 | d768 | ctx65k | F390 | K131/14801 | succeeded |
| cg169-p65-d768-65x16gh-u64-a | eval11 | R35 | M | D02 | d768 | ctx65k | F390 | K131/14833 | succeeded |
| cg169-p65-d768-65x16gh-u8-a | eval11 | R35 | M | D02 | d768 | ctx65k | F390 | K131/14777 | succeeded |
| cg169-p65-d768-65x16ghr-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F397 | K131/14897 | succeeded |
| cg169-p65-d768-65x16gn-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F390 | K132/14897 | succeeded |
| cg169-p65-d768-65x16gn-u32-a | eval11 | R35 | M | D02 | d768 | ctx65k | F390 | K132/14801 | succeeded |
| cg169-p65-d768-65x16gn-u64-a | eval11 | R35 | M | D02 | d768 | ctx65k | F390 | K132/14833 | succeeded |
| cg169-p65-d768-65x16gn-u8-a | eval11 | R35 | M | D02 | d768 | ctx65k | F390 | K132/14777 | succeeded |
| cg169-p65-d768-65x16gnr-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F397 | K132/14897 | succeeded |
| cg169-p65-d768-65x16gp128-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K146/11676 | succeeded |
| cg169-p65-d768-65x16gp128-u256-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K146/11804 | succeeded |
| cg169-p65-d768-65x16gp128-u32-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K146/11580 | succeeded |
| cg169-p65-d768-65x16gp128-u384-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K146/11932 | succeeded |
| cg169-p65-d768-65x16gp128-u512-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K146/12060 | succeeded |
| cg169-p65-d768-65x16gp128-u64-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K146/11612 | succeeded |
| cg169-p65-d768-65x16gp128-u640-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K146/12188 | succeeded |
| cg169-p65-d768-65x16gp128-u8-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K146/11556 | succeeded |
| cg169-p65-d768-65x16gp128r-u256-a | eval11 | R35 | M | D02 | d768 | ctx65k | F356 | K146/11804 | succeeded |
| cg169-p65-d768-65x16gp128r-u384-a | eval11 | R35 | M | D02 | d768 | ctx65k | F356 | K146/11932 | succeeded |
| cg169-p65-d768-65x16gp256-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K143/11804 | succeeded |
| cg169-p65-d768-65x16gp256-u256-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K143/11932 | succeeded |
| cg169-p65-d768-65x16gp256-u32-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K143/11708 | succeeded |
| cg169-p65-d768-65x16gp256-u512-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K143/12188 | succeeded |
| cg169-p65-d768-65x16gp256-u64-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K143/11740 | succeeded |
| cg169-p65-d768-65x16gp256-u8-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K143/11684 | succeeded |
| cg169-p65-d768-65x16gr-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F335 | K130/14897 | succeeded |
| cg169-p65-d768-65x16gr-u256-a | eval11 | R35 | M | D02 | d768 | ctx65k | F356 | K142/15025 | succeeded |
| cg169-p65-d768-65x16gr-u512-a | eval11 | R35 | M | D02 | d768 | ctx65k | F356 | K145/15281 | succeeded |
| cg169-p65-d768-65x16gr-u534-a | eval11 | R35 | M | D02 | d768 | ctx65k | F398 | K145/15303 | succeeded |
| cg169-p65-d768-65x16gw-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F390 | K133/14897 | succeeded |
| cg169-p65-d768-65x16gw-u32-a | eval11 | R35 | M | D02 | d768 | ctx65k | F390 | K133/14801 | succeeded |
| cg169-p65-d768-65x16gw-u64-a | eval11 | R35 | M | D02 | d768 | ctx65k | F390 | K133/14833 | succeeded |
| cg169-p65-d768-65x16gw-u8-a | eval11 | R35 | M | D02 | d768 | ctx65k | F390 | K133/14777 | succeeded |
| cg169-p65-d768-65x16gwr-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F397 | K133/14897 | succeeded |
| cg169-p65-d768-65x4-u128-a | eval8 | R35 | M | D02 | d768 | ctx65k | F387 | K149/14897 | succeeded |
| cg169-p65-d768-65x4-u256-a | eval8 | R35 | M | D02 | d768 | ctx65k | F387 | K158/15025 | succeeded |
| cg169-p65-d768-65x4-u32-a | eval8 | R35 | M | D02 | d768 | ctx65k | F387 | K149/14801 | succeeded |
| cg169-p65-d768-65x4-u384-a | eval8 | R35 | M | D02 | d768 | ctx65k | F387 | K158/15153 | succeeded |
| cg169-p65-d768-65x4-u512-a | eval11 | R35 | M | D02 | d768 | ctx65k | F399 | K162/15281 | succeeded |
| cg169-p65-d768-65x4-u534-a | eval11 | R35 | M | D02 | d768 | ctx65k | F399 | K162/15303 | succeeded |
| cg169-p65-d768-65x4-u64-a | eval8 | R35 | M | D02 | d768 | ctx65k | F387 | K149/14833 | succeeded |
| cg169-p65-d768-65x4-u8-a | eval8 | R35 | M | D02 | d768 | ctx65k | F387 | K149/14777 | succeeded |
| cg169-p65-d768-65x4a10-u256-a | eval11 | R35 | M | D02 | d768 | ctx65k | F63 | K158/15025 | succeeded |
| cg169-p65-d768-65x4a5-u256-a | eval11 | R35 | M | D02 | d768 | ctx65k | F62 | K158/15025 | succeeded |
| cg169-p65-d768-65x4d4k-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F399 | K164/11548 | succeeded |
| cg169-p65-d768-65x4d4k-u256-a | eval11 | R35 | M | D02 | d768 | ctx65k | F399 | K164/11676 | succeeded |
| cg169-p65-d768-65x4d4k-u32-a | eval11 | R35 | M | D02 | d768 | ctx65k | F399 | K164/11452 | succeeded |
| cg169-p65-d768-65x4d4k-u384-a | eval11 | R35 | M | D02 | d768 | ctx65k | F399 | K164/11804 | succeeded |
| cg169-p65-d768-65x4d4k-u512-a | eval11 | R35 | M | D02 | d768 | ctx65k | F399 | K164/11932 | succeeded |
| cg169-p65-d768-65x4d4k-u64-a | eval11 | R35 | M | D02 | d768 | ctx65k | F399 | K164/11484 | succeeded |
| cg169-p65-d768-65x4d4k-u768-a | eval11 | R35 | M | D02 | d768 | ctx65k | F399 | K164/12188 | succeeded |
| cg169-p65-d768-65x4d4k-u8-a | eval11 | R35 | M | D02 | d768 | ctx65k | F399 | K164/11428 | succeeded |
| cg169-p65-d768-65x4e-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F397 | K150/14897 | succeeded |
| cg169-p65-d768-65x4e-u32-a | eval11 | R35 | M | D02 | d768 | ctx65k | F397 | K150/14801 | succeeded |
| cg169-p65-d768-65x4e-u64-a | eval11 | R35 | M | D02 | d768 | ctx65k | F397 | K150/14833 | succeeded |
| cg169-p65-d768-65x4e-u8-a | eval11 | R35 | M | D02 | d768 | ctx65k | F397 | K150/14777 | succeeded |
| cg169-p65-d768-65x4g-u128-a | eval8 | R35 | M | D02 | d768 | ctx65k | F390 | K151/14897 | succeeded |
| cg169-p65-d768-65x4g-u256-a | eval8 | R35 | M | D02 | d768 | ctx65k | F390 | K160/15025 | succeeded |
| cg169-p65-d768-65x4g-u32-a | eval8 | R35 | M | D02 | d768 | ctx65k | F390 | K151/14801 | succeeded |
| cg169-p65-d768-65x4g-u384-a | eval8 | R35 | M | D02 | d768 | ctx65k | F390 | K160/15153 | succeeded |
| cg169-p65-d768-65x4g-u512-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K163/15281 | succeeded |
| cg169-p65-d768-65x4g-u534-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K163/15303 | succeeded |
| cg169-p65-d768-65x4g-u64-a | eval8 | R35 | M | D02 | d768 | ctx65k | F390 | K151/14833 | succeeded |
| cg169-p65-d768-65x4g-u8-a | eval8 | R35 | M | D02 | d768 | ctx65k | F390 | K151/14777 | succeeded |
| cg169-p65-d768-65x4gd4k-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K156/11548 | succeeded |
| cg169-p65-d768-65x4gd4k-u256-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K156/11676 | succeeded |
| cg169-p65-d768-65x4gd4k-u32-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K156/11452 | succeeded |
| cg169-p65-d768-65x4gd4k-u64-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K156/11484 | succeeded |
| cg169-p65-d768-65x4gd4k-u8-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K156/11428 | succeeded |
| cg169-p65-d768-65x4gp-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F390 | K152/14897 | succeeded |
| cg169-p65-d768-65x4gp-u32-a | eval11 | R35 | M | D02 | d768 | ctx65k | F390 | K152/14801 | succeeded |
| cg169-p65-d768-65x4gp-u64-a | eval11 | R35 | M | D02 | d768 | ctx65k | F390 | K152/14833 | succeeded |
| cg169-p65-d768-65x4gp-u8-a | eval11 | R35 | M | D02 | d768 | ctx65k | F390 | K152/14777 | succeeded |
| cg169-p65-d768-65x4gpr-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F335 | K152/14897 | succeeded |
| cg169-p65-d768-65x4gpre4-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K153/14897 | succeeded |
| cg169-p65-d768-65x4gpre4-u32-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K153/14801 | succeeded |
| cg169-p65-d768-65x4gpre4-u64-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K153/14833 | succeeded |
| cg169-p65-d768-65x4gpre4-u8-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K153/14777 | succeeded |
| cg169-p65-d768-65x4gpre4r-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F398 | K153/14897 | succeeded |
| cg169-p65-d768-65x4gr-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F335 | K151/14897 | succeeded |
| cg169-p65-d768-65x4gr-u256-a | eval11 | R35 | M | D02 | d768 | ctx65k | F335 | K160/15025 | succeeded |
| cg169-p65-d768-65x4gr-u384-a | eval11 | R35 | M | D02 | d768 | ctx65k | F335 | K160/15153 | succeeded |
| cg169-p65-d768-65x4gr-u534-a | eval11 | R35 | M | D02 | d768 | ctx65k | F398 | K163/15303 | succeeded |
| cg169-p65-d768-65x4grdm-u128-a | eval13 | R35 | M | D02 | d768 | ctx65k | F336 | K151/14897 | succeeded |
| cg169-p65-d768-65x4grdp-u128-a | eval13 | R35 | M | D02 | d768 | ctx65k | F337 | K151/14897 | succeeded |
| cg169-p65-d768-65x4grqh0-u128-a | adapter2 | R35 | M | D02 | d768 | ctx65k | F338 | K151/14897 | succeeded |
| cg169-p65-d768-65x4grqh128-u128-a | adapter2 | R35 | M | D02 | d768 | ctx65k | F339 | K151/14897 | succeeded |
| cg169-p65-d768-65x4grqh32-u128-a | adapter2 | R35 | M | D02 | d768 | ctx65k | F340 | K151/14897 | succeeded |
| cg169-p65-d768-65x4grqh512-u128-a | adapter2 | R35 | M | D02 | d768 | ctx65k | F341 | K151/14897 | succeeded |
| cg169-p65-d768-65x4grql128-u128-a | adapter2 | R35 | M | D02 | d768 | ctx65k | F342 | K151/14897 | succeeded |
| cg169-p65-d768-65x4grql32-u128-a | adapter2 | R35 | M | D02 | d768 | ctx65k | F343 | K151/14897 | succeeded |
| cg169-p65-d768-65x4grql512-u128-a | adapter2 | R35 | M | D02 | d768 | ctx65k | F344 | K151/14897 | succeeded |
| cg169-p65-d768-65x4grqs0-u128-a | adapter2 | R35 | M | D02 | d768 | ctx65k | F345 | K151/14897 | succeeded |
| cg169-p65-d768-65x4grqs128-u128-a | adapter2 | R35 | M | D02 | d768 | ctx65k | F346 | K151/14897 | succeeded |
| cg169-p65-d768-65x4grqs32-u128-a | adapter2 | R35 | M | D02 | d768 | ctx65k | F347 | K151/14897 | succeeded |
| cg169-p65-d768-65x4grqs512-u128-a | adapter2 | R35 | M | D02 | d768 | ctx65k | F348 | K151/14897 | succeeded |
| cg169-p65-d768-65x4grum-u128-a | eval13 | R35 | M | D02 | d768 | ctx65k | F349 | K151/14897 | succeeded |
| cg169-p65-d768-65x4grup-u128-a | eval13 | R35 | M | D02 | d768 | ctx65k | F350 | K151/14897 | succeeded |
| cg169-p65-d768-65x4grzh0-u128-a | adapter3 | R35 | M | D02 | d768 | ctx65k | F338 | K151/14897 | succeeded |
| cg169-p65-d768-65x4grzh128-u128-a | adapter3 | R35 | M | D02 | d768 | ctx65k | F339 | K151/14897 | succeeded |
| cg169-p65-d768-65x4grzh32-u128-a | adapter3 | R35 | M | D02 | d768 | ctx65k | F340 | K151/14897 | succeeded |
| cg169-p65-d768-65x4grzh512-u128-a | adapter3 | R35 | M | D02 | d768 | ctx65k | F341 | K151/14897 | succeeded |
| cg169-p65-d768-65x4grzl128-u128-a | adapter3 | R35 | M | D02 | d768 | ctx65k | F342 | K151/14897 | succeeded |
| cg169-p65-d768-65x4grzl32-u128-a | adapter3 | R35 | M | D02 | d768 | ctx65k | F343 | K151/14897 | succeeded |
| cg169-p65-d768-65x4grzl512-u128-a | adapter3 | R35 | M | D02 | d768 | ctx65k | F344 | K151/14897 | succeeded |
| cg169-p65-d768-65x4grzs0-u128-a | adapter3 | R35 | M | D02 | d768 | ctx65k | F345 | K151/14897 | succeeded |
| cg169-p65-d768-65x4grzs128-u128-a | adapter3 | R35 | M | D02 | d768 | ctx65k | F346 | K151/14897 | succeeded |
| cg169-p65-d768-65x4grzs32-u128-a | adapter3 | R35 | M | D02 | d768 | ctx65k | F347 | K151/14897 | succeeded |
| cg169-p65-d768-65x4grzs512-u128-a | adapter3 | R35 | M | D02 | d768 | ctx65k | F348 | K151/14897 | succeeded |
| cg169-p65-d768-65x4gs-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F390 | K159/14897 | succeeded |
| cg169-p65-d768-65x4gs-u384-a | eval11 | R35 | M | D02 | d768 | ctx65k | F390 | K159/15153 | succeeded |
| cg169-p65-d768-65x4gsr-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F335 | K159/14897 | succeeded |
| cg169-p65-d768-65x4gsr-u384-a | eval11 | R35 | M | D02 | d768 | ctx65k | F335 | K159/15153 | succeeded |
| cg169-p65-d768-65x4gt-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F390 | K155/14897 | succeeded |
| cg169-p65-d768-65x4gt-u32-a | eval11 | R35 | M | D02 | d768 | ctx65k | F390 | K155/14801 | succeeded |
| cg169-p65-d768-65x4gt-u64-a | eval11 | R35 | M | D02 | d768 | ctx65k | F390 | K155/14833 | succeeded |
| cg169-p65-d768-65x4gt-u8-a | eval11 | R35 | M | D02 | d768 | ctx65k | F390 | K155/14777 | succeeded |
| cg169-p65-d768-65x4gw-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F390 | K154/14897 | succeeded |
| cg169-p65-d768-65x4gw-u32-a | eval11 | R35 | M | D02 | d768 | ctx65k | F390 | K154/14801 | succeeded |
| cg169-p65-d768-65x4gw-u64-a | eval11 | R35 | M | D02 | d768 | ctx65k | F390 | K154/14833 | succeeded |
| cg169-p65-d768-65x4gw-u8-a | eval11 | R35 | M | D02 | d768 | ctx65k | F390 | K154/14777 | succeeded |
| cg169-p65-d768-65x4gwr-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F397 | K154/14897 | succeeded |
| cg169-p65-d768-65x4h-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F399 | K161/11804 | succeeded |
| cg169-p65-d768-65x4h-u256-a | eval11 | R35 | M | D02 | d768 | ctx65k | F399 | K161/11932 | succeeded |
| cg169-p65-d768-65x4h-u32-a | eval11 | R35 | M | D02 | d768 | ctx65k | F399 | K161/11708 | succeeded |
| cg169-p65-d768-65x4h-u512-a | eval11 | R35 | M | D02 | d768 | ctx65k | F399 | K161/12188 | succeeded |
| cg169-p65-d768-65x4h-u64-a | eval11 | R35 | M | D02 | d768 | ctx65k | F399 | K161/11740 | succeeded |
| cg169-p65-d768-65x4h-u8-a | eval11 | R35 | M | D02 | d768 | ctx65k | F399 | K161/11684 | succeeded |
| cg169-p65-d768-65x4l2025-u256-a | eval11 | R35 | M | D02 | d768 | ctx65k | F359 | K158/15025 | succeeded |
| cg169-p65-d768-65x4r-u256-a | eval11 | R35 | M | D02 | d768 | ctx65k | F335 | K158/15025 | succeeded |
| cg169-p65-d768-65x4s-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F387 | K157/14897 | succeeded |
| cg169-p65-d768-65x4s-u384-a | eval11 | R35 | M | D02 | d768 | ctx65k | F387 | K157/15153 | succeeded |
| cg169-p65-d768-65x8gd4k-u128-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K165/11548 | succeeded |
| cg169-p65-d768-65x8gd4k-u256-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K165/11676 | succeeded |
| cg169-p65-d768-65x8gd4k-u32-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K165/11452 | succeeded |
| cg169-p65-d768-65x8gd4k-u64-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K165/11484 | succeeded |
| cg169-p65-d768-65x8gd4k-u8-a | eval11 | R35 | M | D02 | d768 | ctx65k | F391 | K165/11428 | succeeded |
| cg169-pa65-d1024-65x16gr-u1024-a | eval11 | R35 | M | D03 | d1024 | ctx65k | F309 | K13/40536 | succeeded |
| cg169-pa65-d1024-65x16gr-u256-a | eval11 | R35 | M | D03 | d1024 | ctx65k | F309 | K13/39768 | succeeded |
| cg169-pa65-d1024-65x16gsr-u1024-a | eval11 | R35 | M | D03 | d1024 | ctx65k | F309 | K12/40536 | succeeded |
| cg169-pa65-d1024-65x16gsr-u1429-a | eval11 | R35 | M | D03 | d1024 | ctx65k | F309 | K25/40941 | succeeded |
| cg169-pa65-d1024-65x4-u1024-a | eval11 | R35 | M | D03 | d1024 | ctx65k | F368 | K34/40536 | succeeded |
| cg169-pa65-d1024-65x4-u256-a | eval11 | R35 | M | D03 | d1024 | ctx65k | F368 | K34/39768 | succeeded |
| cg169-pa65-d1024-65x4gr-u256-a | eval11 | R35 | M | D03 | d1024 | ctx65k | F309 | K35/39768 | succeeded |
| cg169-pa65-d1024-65x4s-u1024-a | eval11 | R35 | M | D03 | d1024 | ctx65k | F368 | K32/40536 | succeeded |
| cg169-pa65-d1024-65x4s-u1429-a | eval11 | R35 | M | D03 | d1024 | ctx65k | F368 | K39/40941 | succeeded |
| cg169-pa65-d2048-16x4-u2048-a0-a | eval11 | R19 | M | D03 | d2048 | ctx16k | F368 | K64/222836 | succeeded |
| cg169-pa65-d2048-16x4-u2048-a20-a | eval11 | R19 | M | D03 | d2048 | ctx16k | F67 | K64/222836 | succeeded |
| cg169-pa65-d2048-65x16-u512-a | eval11 | R19 | M | D03 | d2048 | ctx65k | F368 | K73/223348 | succeeded |
| cg169-pa65-d2048-65x16gr-u1024-a | eval11 | R19 | M | D03 | d2048 | ctx65k | F309 | K71/223860 | succeeded |
| cg169-pa65-d2048-65x16gr-u2048-a | eval11 | R19 | M | D03 | d2048 | ctx65k | F309 | K71/224884 | succeeded |
| cg169-pa65-d2048-65x16gr-u512-a | eval11 | R19 | M | D03 | d2048 | ctx65k | F309 | K74/223348 | succeeded |
| cg169-pa65-d2048-65x4-u128-a | eval11 | R19 | M | D03 | d2048 | ctx65k | F368 | K77/222964 | succeeded |
| cg169-pa65-d2048-65x4-u512-a | eval11 | R19 | M | D03 | d2048 | ctx65k | F368 | K77/223348 | succeeded |
| cg169-pa65-d2048-65x4gr-u512-a | eval11 | R19 | M | D03 | d2048 | ctx65k | F309 | K78/223348 | succeeded |
| cg169-pa65-d768-65x4-u128-a | eval11 | R35 | M | D03 | d768 | ctx65k | F368 | K149/14897 | succeeded |
| cg169-pa65-d768-65x4e-u128-a | eval11 | R35 | M | D03 | d768 | ctx65k | F309 | K150/14897 | succeeded |
| cg169-pa65-d768-65x4gr-u128-a | eval11 | R35 | M | D03 | d768 | ctx65k | F309 | K151/14897 | succeeded |
| cg169-project262-d2048-262x16ih-u128-a | eval11 | R19 | M | D16 | d2048 | ctx262k | F283 | K65/225012 | succeeded |
| cg169-project262-d2048-262x16ih-u32-a | eval11 | R19 | M | D16 | d2048 | ctx262k | F283 | K67/224916 | succeeded |
| cg169-project262-q08-tok | eval19 | R36 | M | D16 | 0.8B | qwen | F400 | – | succeeded |
| cg169-project262-q2b-tok | eval19 | R36 | M | D16 | 2B | qwen | F401 | – | succeeded |
| cg169-project262-q35-tok | eval19 | R16 | M | D16 | 35B-A3B | qwen | F400 | – | succeeded |
| cg169-project65-q2b-tok | eval19 | R36 | M | D17 | 2B | qwen | F403 | – | succeeded |
| cg169-r16-d1536-16-a | eval9 | R29 | C | D20 | d1536 | ctx16k | – | – | succeeded |
| cg169-r16-d1536-262-a | eval9 | R29 | C | D20 | d1536 | ctx262k | – | – | succeeded |
| cg169-r16-d1536-4-a | eval9 | R29 | C | D20 | d1536 | ctx4k | – | – | succeeded |
| cg169-r16-d1536-65-a | eval9 | R29 | C | D20 | d1536 | ctx65k | – | – | succeeded |
| cg169-r16-q08-a | eval9 | R36 | C | D20 | 0.8B | qwen | – | – | succeeded |
| cg169-r16-q2b-a | eval9 | R36 | C | D20 | 2B | qwen | – | – | succeeded |
| cg169-r65-d1024-65x16gd4k-u128-a | eval11 | R35 | M | D19 | d1024 | ctx65k | F283 | K30/30680 | succeeded |
| cg169-r65-d1024-65x16gd4kpeerhalf-u128-a | train40 | R35 | Z | D19 | d1024 | ctx65k | F84 | K20/30680 | succeeded |
| cg169-r65-d1024-65x16gd4krelabelswap-u128-a | eval11 | R35 | M | D19 | d1024 | ctx65k | F283 | K20/30680 | succeeded |
| cg169-r65-d1024-65x16gd4krelabelweight-u128-a | eval11 | R35 | M | D19 | d1024 | ctx65k | F283 | K21/30680 | succeeded |
| cg169-r65-d1024-65x16gr-u1024-a | eval11 | R35 | M | D19 | d1024 | ctx65k | F302 | K13/40536 | succeeded |
| cg169-r65-d1024-65x16gr-u128-a | eval11 | R35 | M | D19 | d1024 | ctx65k | F302 | K22/39640 | succeeded |
| cg169-r65-d1024-65x16gr-u256-a | eval11 | R35 | M | D19 | d1024 | ctx65k | F302 | K13/39768 | succeeded |
| cg169-r65-d1024-65x16gr-u512-a | eval11 | R35 | M | D19 | d1024 | ctx65k | F302 | K13/40024 | succeeded |
| cg169-r65-d1536-16-a | eval9 | R29 | C | D21 | d1536 | ctx16k | – | – | succeeded |
| cg169-r65-d1536-16l200-a | eval9 | R29 | C | D21 | d1536 | ctx16k | F69 | – | succeeded |
| cg169-r65-d1536-262-a | eval9 | R29 | C | D21 | d1536 | ctx262k | – | – | succeeded |
| cg169-r65-d1536-65-a | eval9 | R29 | C | D21 | d1536 | ctx65k | – | – | succeeded |
| cg169-r65-d2048-65x16gd4k-u1024-a | eval11 | R19 | M | D19 | d2048 | ctx65k | F283 | K69/221812 | succeeded |
| cg169-r65-d2048-65x16gd4k-u128-a | eval11 | R19 | M | D19 | d2048 | ctx65k | F283 | K69/220916 | succeeded |
| cg169-r65-d2048-65x16gd4k-u2048-a | eval11 | R19 | M | D19 | d2048 | ctx65k | F283 | K69/222836 | succeeded |
| cg169-r65-d2048-65x16gd4k-u256-a | eval11 | R19 | M | D19 | d2048 | ctx65k | F283 | K69/221044 | succeeded |
| cg169-r65-d2048-65x16gd4k-u4096-a | eval11 | R19 | M | D19 | d2048 | ctx65k | F283 | K72/224884 | succeeded |
| cg169-r65-d2048-65x16gd4k-u512-a | eval11 | R19 | M | D19 | d2048 | ctx65k | F283 | K69/221300 | succeeded |
| cg169-r65-d2048-65x16gr-u1024-a | eval11 | R19 | M | D19 | d2048 | ctx65k | F302 | K71/223860 | succeeded |
| cg169-r65-d2048-65x16gr-u128-a | eval11 | R19 | M | D19 | d2048 | ctx65k | F302 | K74/222964 | succeeded |
| cg169-r65-d2048-65x16gr-u2048-a | eval11 | R19 | M | D19 | d2048 | ctx65k | F302 | K71/224884 | succeeded |
| cg169-r65-d2048-65x16gr-u256-a | eval11 | R19 | M | D19 | d2048 | ctx65k | F302 | K74/223092 | succeeded |
| cg169-r65-d2048-65x16gr-u512-a | eval11 | R19 | M | D19 | d2048 | ctx65k | F302 | K74/223348 | succeeded |
| cg169-r65-d2048-65x4-u512-a | eval11 | R19 | M | D19 | d2048 | ctx65k | – | K77/223348 | succeeded |
| cg169-r65-d768-65x16gd4k-u128-a | eval11 | R35 | M | D19 | d768 | ctx65k | F283 | K148/11548 | succeeded |
| cg169-r65-d768-65x16gd4kpeerhalf-u128-a | train40 | R35 | Z | D19 | d768 | ctx65k | F101 | K128/11548 | succeeded |
| cg169-r65-d768-65x16gd4kpeersa-u128-a | train40 | R35 | Z | D19 | d768 | ctx65k | F106 | K128/11548 | succeeded |
| cg169-r65-d768-65x16gd4kpeerwa-u128-a | train40 | R35 | Z | D19 | d768 | ctx65k | F99 | K129/11548 | succeeded |
| cg169-r65-d768-65x16gd4kpeerwhalf-u128-a | train40 | R35 | Z | D19 | d768 | ctx65k | F109 | K129/11548 | succeeded |
| cg169-r65-d768-65x16gd4krelabelswap-u128-a | eval11 | R35 | M | D19 | d768 | ctx65k | F283 | K128/11548 | succeeded |
| cg169-r65-d768-65x16gd4krelabelweight-u128-a | eval11 | R35 | M | D19 | d768 | ctx65k | F283 | K129/11548 | succeeded |
| cg169-r65-d768-65x16gr-u128-a | eval11 | R35 | M | D19 | d768 | ctx65k | F302 | K130/14897 | succeeded |
| cg169-r65-d768-65x16gr-u256-a | eval11 | R35 | M | D19 | d768 | ctx65k | F302 | K142/15025 | succeeded |
| cg169-r65-d768-65x16gr-u512-a | eval11 | R35 | M | D19 | d768 | ctx65k | F302 | K145/15281 | succeeded |
| cg169-r65-q08-a | eval9 | R36 | C | D21 | 0.8B | qwen | – | – | succeeded |
| cg169-r65-q2b-a | eval9 | R36 | C | D21 | 2B | qwen | – | – | succeeded |
| cg169-r65-q2b-repl | eval11 | R36 | M | D19 | 2B | qwen | – | – | succeeded |
| cg169-rb262-d1024-262-a | eval11 | R35 | M | D18 | d1024 | ctx262k | – | – | succeeded |
| cg169-rb262-d1024-262x4-u254-a | eval11 | R35 | M | D18 | d1024 | ctx262k | – | K07/41195 | succeeded |
| cg169-rb262-d1024-65-a | eval11 | R29 | M | D18 | d1024 | ctx65k | – | – | succeeded |
| cg169-rb262-d1024-65pub-a | eval11 | R35 | M | D18 | d1024 | ctx65k | F360 | – | succeeded |
| cg169-rb262-d1536-262-a | eval11 | R29 | M | D18 | d1536 | ctx262k | – | – | succeeded |
| cg169-rb262-d1536-262x16g-u256-a | eval11 | R29 | M | D18 | d1536 | ctx262k | F361 | K47/121887 | succeeded |
| cg169-rb262-d1536-262x16g-u512-a | eval11 | R29 | M | D18 | d1536 | ctx262k | F361 | K47/122143 | succeeded |
| cg169-rb262-d1536-262x16g-u754-a | eval11 | R29 | M | D18 | d1536 | ctx262k | F361 | K47/122385 | succeeded |
| cg169-rb262-d1536-262x16g-u754-e100-a | eval11 | R29 | M | D18 | d1536 | ctx262k | F358 | K47/122385 | succeeded |
| cg169-rb262-d1536-262x4-u128-a | eval11 | R29 | M | D18 | d1536 | ctx262k | – | K48/121759 | succeeded |
| cg169-rb262-d1536-262x4-u256-a | eval11 | R29 | M | D18 | d1536 | ctx262k | – | K48/121887 | succeeded |
| cg169-rb262-d1536-262x4-u754-a | eval11 | R29 | M | D18 | d1536 | ctx262k | – | K48/122385 | succeeded |
| cg169-rb262-d1536-262x4-u754-e100-a | eval11 | R29 | M | D18 | d1536 | ctx262k | F358 | K48/122385 | succeeded |
| cg169-rb262-d1536-65-a | eval11 | R29 | M | D18 | d1536 | ctx65k | – | – | succeeded |
| cg169-rb262-d1536-65e100-a | eval11 | R29 | M | D18 | d1536 | ctx65k | F358 | – | succeeded |
| cg169-rb262-d1536-65l200-a | eval11 | R29 | M | D18 | d1536 | ctx65k | F78 | – | succeeded |
| cg169-rb262-d1536-65pub-a | eval11 | R29 | M | D18 | d1536 | ctx65k | F360 | – | succeeded |
| cg169-rb262-d2048-262x16ih-u128-a | eval11 | R19 | M | D18 | d2048 | ctx262k | F283 | K65/225012 | succeeded |
| cg169-rb262-d2048-262x16ih-u32-a | eval11 | R19 | M | D18 | d2048 | ctx262k | F283 | K67/224916 | succeeded |
| cg169-rb262-d2048-65ih-a | eval11 | R19 | M | D18 | d2048 | ctx262k | F283 | K71/224884 | succeeded |
| cg169-rb262-d2048-65pub-a | eval11 | R19 | M | D18 | d2048 | ctx262k | F360 | K71/224884 | succeeded |
| cg169-rb262-d768-262-a | eval11 | R35 | M | D18 | d768 | ctx262k | – | – | succeeded |
| cg169-rb262-d768-262x4-u95-a | eval11 | R35 | M | D18 | d768 | ctx262k | – | K109/15398 | succeeded |
| cg169-rb262-d768-65-a | eval11 | R29 | M | D18 | d768 | ctx65k | – | – | succeeded |
| cg169-rb262-d768-65pub-a | eval11 | R35 | M | D18 | d768 | ctx65k | F360 | – | succeeded |
| cg169-rb262-q2b-a | eval11 | R36 | M | D18 | 2B | qwen | – | – | succeeded |
| cg169-rb262-q2b-tok | eval19 | R36 | M | D18 | 2B | qwen | F375 | – | succeeded |
| cg169-rb262-q35-a | eval19 | R16 | M | D18 | 35B-A3B | qwen | F09 | – | succeeded |
| cg169-rv65-d1024-65x16gr-u512-a | eval15 | R35 | U | D02 | d1024 | ctx65k | F317 | K13/40024 | succeeded |
| cg169-rv65-d2048-65x16gr-u512-a | eval15 | R19 | L | D02 | d2048 | ctx65k | F317 | K74/223348 | succeeded |
| cg169-rv65-d768-65x16gr-u512-a | eval15 | R35 | L | D02 | d768 | ctx65k | F317 | K145/15281 | succeeded |
| cg169-rvh65-d2048-65x16gr-u512-a | eval15 | R19 | U | D10 | d2048 | ctx65k | F311 | K74/223348 | succeeded |
| cg169-rvp65-d2048-65x16gr-u512-a | eval15 | R19 | U | D15 | d2048 | ctx65k | F351 | K74/223348 | succeeded |
| cg169-s16-d1024-16x1-u128-a | eval8 | R35 | M | D26 | d1024 | ctx16k | F20 | K01/30680 | succeeded |
| cg169-s16-d1024-16x1-u256-a | eval8 | R35 | M | D26 | d1024 | ctx16k | F20 | K01/30808 | succeeded |
| cg169-s16-d1024-16x1-u32-a | eval8 | R35 | M | D26 | d1024 | ctx16k | F20 | K01/30584 | succeeded |
| cg169-s16-d1024-16x1-u8-a | eval8 | R35 | M | D26 | d1024 | ctx16k | F20 | K01/30560 | succeeded |
| cg169-s16-d1024-16x16-u128-a | eval8 | R35 | M | D26 | d1024 | ctx16k | F20 | K02/30680 | succeeded |
| cg169-s16-d1024-16x16-u256-a | eval8 | R35 | M | D26 | d1024 | ctx16k | F20 | K02/30808 | succeeded |
| cg169-s16-d1024-16x16-u32-a | eval8 | R35 | M | D26 | d1024 | ctx16k | F20 | K02/30584 | succeeded |
| cg169-s16-d1024-16x16-u8-a | eval8 | R35 | M | D26 | d1024 | ctx16k | F20 | K02/30560 | succeeded |
| cg169-s16-d1024-4q148-a | eval8 | R29 | M | D26 | d1024 | ctx4k | F22 | – | succeeded |
| cg169-s16-d1536-16-a | eval8 | R29 | M | D26 | d1536 | ctx16k | F19 | – | succeeded |
| cg169-s16-d1536-16x1-u128-a | eval8 | R29 | M | D26 | d1536 | ctx16k | F20 | K45/90895 | succeeded |
| cg169-s16-d1536-16x1-u256-a | eval8 | R29 | M | D26 | d1536 | ctx16k | F20 | K45/91023 | succeeded |
| cg169-s16-d1536-16x1-u32-a | eval8 | R29 | M | D26 | d1536 | ctx16k | F20 | K45/90799 | succeeded |
| cg169-s16-d1536-16x1-u8-a | eval8 | R29 | M | D26 | d1536 | ctx16k | F20 | K45/90775 | succeeded |
| cg169-s16-d1536-16x16-u128-a | eval8 | R29 | M | D26 | d1536 | ctx16k | F20 | K46/90895 | succeeded |
| cg169-s16-d1536-16x16-u256-a | eval8 | R29 | M | D26 | d1536 | ctx16k | F20 | K46/91023 | succeeded |
| cg169-s16-d1536-16x16-u32-a | eval8 | R29 | M | D26 | d1536 | ctx16k | F20 | K46/90799 | succeeded |
| cg169-s16-d1536-16x16-u8-a | eval8 | R29 | M | D26 | d1536 | ctx16k | F20 | K46/90775 | succeeded |
| cg169-s16-d1536-4-a | eval8 | R29 | M | D26 | d1536 | ctx4k | F19 | – | succeeded |
| cg169-s16-d1536-4q148-a | eval8 | R29 | M | D26 | d1536 | ctx4k | F22 | – | succeeded |
| cg169-s16-d1536-65-a | eval8 | R29 | M | D26 | d1536 | ctx65k | F19 | – | succeeded |
| cg169-s16-d2048-16x1-u128-a | eval8 | R19 | M | D26 | d2048 | ctx16k | F19 | K61/220916 | succeeded |
| cg169-s16-d2048-16x1-u256-a | eval8 | R19 | M | D26 | d2048 | ctx16k | F19 | K61/221044 | succeeded |
| cg169-s16-d2048-16x1-u32-a | eval8 | R19 | M | D26 | d2048 | ctx16k | F19 | K61/220820 | succeeded |
| cg169-s16-d2048-16x1-u8-a | eval8 | R19 | M | D26 | d2048 | ctx16k | F19 | K61/220796 | succeeded |
| cg169-s16-d2048-16x16-u128-a | eval8 | R19 | M | D26 | d2048 | ctx16k | F19 | K63/220916 | succeeded |
| cg169-s16-d2048-16x16-u256-a | eval8 | R19 | M | D26 | d2048 | ctx16k | F19 | K63/221044 | succeeded |
| cg169-s16-d2048-16x16-u32-a | eval8 | R19 | M | D26 | d2048 | ctx16k | F19 | K63/220820 | succeeded |
| cg169-s16-d2048-16x16-u8-a | eval8 | R19 | M | D26 | d2048 | ctx16k | F19 | K63/220796 | succeeded |
| cg169-s16-d2048-16x4-u2048-a | eval8 | R19 | M | D26 | d2048 | ctx16k | F19 | K64/222836 | succeeded |
| cg169-s16-d2048-16x4-u256-a | eval8 | R19 | M | D26 | d2048 | ctx16k | F19 | K64/221044 | succeeded |
| cg169-s16-d2048-16x4-u32-a | eval8 | R19 | M | D26 | d2048 | ctx16k | F19 | K64/220820 | succeeded |
| cg169-s16-d2048-4q148-a | eval8 | R19 | M | D26 | d2048 | ctx4k | F21 | – | succeeded |
| cg169-s16-d512-16x1-u128-a | eval8 | R35 | M | D26 | d512 | ctx16k | F19 | K79/4058 | succeeded |
| cg169-s16-d512-16x1-u256-a | eval8 | R35 | M | D26 | d512 | ctx16k | F19 | K79/4186 | succeeded |
| cg169-s16-d512-16x1-u32-a | eval8 | R35 | M | D26 | d512 | ctx16k | F19 | K79/3962 | succeeded |
| cg169-s16-d512-16x1-u8-a | eval8 | R35 | M | D26 | d512 | ctx16k | F19 | K79/3938 | succeeded |
| cg169-s16-d512-16x16-u128-a | eval8 | R35 | M | D26 | d512 | ctx16k | F19 | K82/4058 | succeeded |
| cg169-s16-d512-16x16-u256-a | eval8 | R35 | M | D26 | d512 | ctx16k | F19 | K82/4186 | succeeded |
| cg169-s16-d512-16x16-u32-a | eval8 | R35 | M | D26 | d512 | ctx16k | F19 | K82/3962 | succeeded |
| cg169-s16-d512-16x16-u8-a | eval8 | R35 | M | D26 | d512 | ctx16k | F19 | K82/3938 | succeeded |
| cg169-s16-d512-4q148-a | eval8 | R29 | M | D26 | d512 | ctx4k | F21 | – | succeeded |
| cg169-s16-d768-16x1-u128-a | eval8 | R35 | M | D26 | d768 | ctx16k | F19 | K103/11548 | succeeded |
| cg169-s16-d768-16x1-u256-a | eval8 | R35 | M | D26 | d768 | ctx16k | F19 | K103/11676 | succeeded |
| cg169-s16-d768-16x1-u32-a | eval8 | R35 | M | D26 | d768 | ctx16k | F19 | K103/11452 | succeeded |
| cg169-s16-d768-16x1-u8-a | eval8 | R35 | M | D26 | d768 | ctx16k | F19 | K103/11428 | succeeded |
| cg169-s16-d768-16x16-u128-a | eval8 | R35 | M | D26 | d768 | ctx16k | F19 | K104/11548 | succeeded |
| cg169-s16-d768-16x16-u256-a | eval8 | R35 | M | D26 | d768 | ctx16k | F19 | K104/11676 | succeeded |
| cg169-s16-d768-16x16-u32-a | eval8 | R35 | M | D26 | d768 | ctx16k | F19 | K104/11452 | succeeded |
| cg169-s16-d768-16x16-u8-a | eval8 | R35 | M | D26 | d768 | ctx16k | F19 | K104/11428 | succeeded |
| cg169-s16-d768-4q148-a | eval8 | R29 | M | D26 | d768 | ctx4k | F21 | – | succeeded |
| cg169-s16-q08-a | eval8 | R36 | M | D27 | 0.8B | qwen | F19 | – | succeeded |
| cg169-s16-q2b-a | eval8 | R36 | M | D27 | 2B | qwen | F19 | – | succeeded |
| cg169-s65-d1024-65x16gr-u1024-a | eval11 | R35 | M | D28 | d1024 | ctx65k | F306 | K13/40536 | succeeded |
| cg169-s65-d1024-65x16gr-u256-a | eval11 | R35 | M | D28 | d1024 | ctx65k | F306 | K13/39768 | succeeded |
| cg169-s65-d1024-65x16gsr-u1024-a | eval11 | R35 | M | D28 | d1024 | ctx65k | F306 | K12/40536 | succeeded |
| cg169-s65-d1024-65x16gsr-u1429-a | eval11 | R35 | M | D28 | d1024 | ctx65k | F306 | K25/40941 | succeeded |
| cg169-s65-d1024-65x4-u1024-a | eval11 | R35 | M | D28 | d1024 | ctx65k | F24 | K34/40536 | succeeded |
| cg169-s65-d1024-65x4-u256-a | eval11 | R35 | M | D28 | d1024 | ctx65k | F24 | K34/39768 | succeeded |
| cg169-s65-d1024-65x4gr-u256-a | eval11 | R35 | M | D28 | d1024 | ctx65k | F306 | K35/39768 | succeeded |
| cg169-s65-d1024-65x4s-u1024-a | eval11 | R35 | M | D28 | d1024 | ctx65k | F24 | K32/40536 | succeeded |
| cg169-s65-d1024-65x4s-u1429-a | eval11 | R35 | M | D28 | d1024 | ctx65k | F24 | K39/40941 | succeeded |
| cg169-s65-d1536-16-a | eval11 | R29 | M | D28 | d1536 | ctx16k | F24 | – | succeeded |
| cg169-s65-d1536-16f16384a200-a | eval11 | R29 | M | D28 | d1536 | ctx16k | F66 | – | succeeded |
| cg169-s65-d1536-65-a | eval11 | R29 | M | D28 | d1536 | ctx65k | F24 | – | succeeded |
| cg169-s65-d2048-16x4-u2048-a0-a | eval11 | R19 | M | D28 | d2048 | ctx16k | F24 | K64/222836 | succeeded |
| cg169-s65-d2048-16x4-u2048-a20-a | eval11 | R19 | M | D28 | d2048 | ctx16k | F66 | K64/222836 | succeeded |
| cg169-s65-d2048-65x16gr-u1024-a | eval11 | R19 | M | D28 | d2048 | ctx65k | F306 | K71/223860 | succeeded |
| cg169-s65-d2048-65x16gr-u2048-a | eval11 | R19 | M | D28 | d2048 | ctx65k | F306 | K71/224884 | succeeded |
| cg169-s65-d2048-65x16gr-u512-a | eval11 | R19 | M | D28 | d2048 | ctx65k | F306 | K74/223348 | succeeded |
| cg169-s65-d2048-65x4-u128-a | eval11 | R19 | M | D28 | d2048 | ctx65k | F24 | K77/222964 | succeeded |
| cg169-s65-d2048-65x4-u512-a | eval11 | R19 | M | D28 | d2048 | ctx65k | F24 | K77/223348 | succeeded |
| cg169-s65-d768-65x4-u128-a | eval11 | R35 | M | D28 | d768 | ctx65k | F24 | K149/14897 | succeeded |
| cg169-s65-d768-65x4e-u128-a | eval11 | R35 | M | D28 | d768 | ctx65k | F306 | K150/14897 | succeeded |
| cg169-s65-d768-65x4g-u128-a | eval11 | R35 | M | D28 | d768 | ctx65k | F285 | K151/14897 | succeeded |
| cg169-s65-d768-65x4gr-u128-a | eval11 | R35 | M | D28 | d768 | ctx65k | F306 | K151/14897 | succeeded |
| cg169-s65-q2b-a | eval11 | R36 | M | D29 | 2B | qwen | F24 | – | succeeded |
| cg169-sb-eval-d2048-crossbooks-4-u512-cal | train43 | R18 | CS | D08 | d2048 | ctx65k | F41 | – | succeeded |
| cg169-sb-eval-d2048-crossbooks-4-u512-knn | train47 | R18 | JS | D08 | d2048 | ctx65k | F44 | – | succeeded |
| cg169-sb-eval-d2048-dev-4-u512-a | train42 | R18 | BS | D02 | d2048 | ctx65k | F40 | – | succeeded |
| cg169-sb-eval-d2048-dev-4-u512-cal | train43 | R18 | CS | D02 | d2048 | ctx65k | F42 | – | succeeded |
| cg169-sb-eval-d2048-dev-4-u512-knn | train47 | R18 | JS | D02 | d2048 | ctx65k | F45 | – | succeeded |
| cg169-sb-eval-d2048-project-4-u512-cal | train43 | R18 | CS | D17 | d2048 | ctx65k | F43 | – | succeeded |
| cg169-sb-eval-d2048-project-4-u512-knn | train47 | R18 | JS | D17 | d2048 | ctx65k | F46 | – | succeeded |
| cg169-sb-eval-d768-crossbooks-16gd4k-u128-a | train42 | R25 | BS | D08 | d768 | ctx65k | F47 | – | succeeded |
| cg169-sb-eval-d768-crossbooks-16gd4k-u128-cal | train43 | R25 | CS | D08 | d768 | ctx65k | F51 | – | succeeded |
| cg169-sb-eval-d768-crossbooks-16gd4k-u128-knn | train47 | R25 | JS | D08 | d768 | ctx65k | F55 | – | succeeded |
| cg169-sb-eval-d768-dev-16gd4k-u128-a | train42 | R25 | BS | D02 | d768 | ctx65k | F49 | – | succeeded |
| cg169-sb-eval-d768-dev-16gd4k-u128-cal | train43 | R25 | CS | D02 | d768 | ctx65k | F53 | – | succeeded |
| cg169-sb-eval-d768-dev-16gd4k-u128-knn | train47 | R25 | JS | D02 | d768 | ctx65k | F56 | – | succeeded |
| cg169-sb-eval-d768-h-16gd4k-u128-a | train42 | R25 | BS | D10 | d768 | ctx65k | F48 | – | succeeded |
| cg169-sb-eval-d768-h-16gd4k-u128-cal | train43 | R25 | CS | D10 | d768 | ctx65k | F52 | – | succeeded |
| cg169-sb-eval-d768-p-16gd4k-u128-a | train42 | R25 | BS | D15 | d768 | ctx65k | F50 | – | succeeded |
| cg169-sb-eval-d768-p-16gd4k-u128-cal | train43 | R25 | CS | D15 | d768 | ctx65k | F54 | – | succeeded |
| cg169-sb-eval-d768-project-16gd4k-u128-a | train42 | R25 | BS | D17 | d768 | ctx65k | F50 | – | succeeded |
| cg169-sb-eval-d768-project-16gd4k-u128-cal | train43 | R25 | CS | D17 | d768 | ctx65k | F54 | – | succeeded |
| cg169-sb-eval-d768-project-16gd4k-u128-knn | train47 | R25 | JS | D17 | d768 | ctx65k | F57 | – | succeeded |
| cg169-sp4crossbooks65-d2048-65x16gr-u2048-a | eval11 | R19 | M | D22 | d2048 | ctx65k | F305 | K71/224884 | succeeded |
| cg169-sp4crossbooks65-d2048-65x4-u512-a | eval11 | R19 | M | D22 | d2048 | ctx65k | F23 | K77/223348 | succeeded |
| cg169-sp4crossbooks65-q2b-a | eval11 | R36 | M | D23 | 2B | qwen | F23 | – | succeeded |
| cg169-sp4project65-d2048-65x16gr-u2048-a | eval11 | R19 | M | D24 | d2048 | ctx65k | F307 | K71/224884 | succeeded |
| cg169-sp4project65-d2048-65x4-u512-a | eval11 | R19 | M | D24 | d2048 | ctx65k | F25 | K77/223348 | succeeded |
| cg169-sp4project65-q2b-a | eval11 | R36 | M | D25 | 2B | qwen | F25 | – | succeeded |
| cg169-t16-d1024-16x16-u256-a | eval10 | R35 | M | D01 | d1024 | ctx16k | F413 | K02/30808 | succeeded |
| cg169-t16-d2048-16x1-u256-a | eval10 | R19 | M | D01 | d2048 | ctx16k | F412 | K61/221044 | succeeded |
| cg169-t16-d512-16x16-u256-a | eval10 | R35 | M | D01 | d512 | ctx16k | F412 | K82/4186 | succeeded |
| cg169-t16-q2b-a | eval10 | R36 | M | D01 | 2B | qwen | F412 | – | succeeded |
| cg169-t16-q35-a | eval10 | R15 | M | D01 | 35B-A3B | qwen | F11 | – | succeeded |
| cg169-th65-d1024-65x16gr-u1024-a | eval11 | R35 | M | D10 | d1024 | ctx65k | F313 | K13/40536 | succeeded |
| cg169-th65-d1024-65x16gsr-u1024-a | eval11 | R35 | M | D10 | d1024 | ctx65k | F313 | K12/40536 | succeeded |
| cg169-th65-d1024-65x4-u1024-a | eval11 | R35 | M | D10 | d1024 | ctx65k | F376 | K34/40536 | succeeded |
| cg169-th65-d1024-65x4s-u1024-a | eval11 | R35 | M | D10 | d1024 | ctx65k | F376 | K32/40536 | succeeded |
