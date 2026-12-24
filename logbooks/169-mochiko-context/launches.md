# Mochiko context launch manifest

This index covers 2605 of 2605 scripted attempts. Monitoring states through 2026-12-24 08:42 UTC include 18 failed, 20 killed, 27 running, 2540 succeeded. Each job ID identifies a separate launch, including failed attempts and retries. The machine columns describe requested capacity. A coordinator can fail before its workers start.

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
P2 python -m logbooks.169-mochiko-context.pool_audit --size SIZE FLAGS --corpus longbooks262-v1-b66d08cb.jsonl.gz repbooks262-312582f6.jsonl.gz crossbooks262-3158ebe1.jsonl.gz project262-43940ef8.jsonl.gz repl262-508bd0d0.jsonl.gz newbooks262-09e9d7f3.jsonl.gz fresh262-0fcffc4b.jsonl.gz
A  python -m logbooks.169-mochiko-context.train --version 2026.12.23 --size SIZE FLAGS
G  python -m logbooks.169-mochiko-context.agent_score --corpus PANEL --size SIZE --stage STAGE --out JOB.jsonl FLAGS
M  python -m logbooks.169-mochiko-context.measure --corpus PANEL --size SIZE --stage STAGE --out JOB.jsonl FLAGS
HC python -m logbooks.169-mochiko-context.history_contrast (use M arguments, add strength times the full − cut change to the four-save cut mean)
HT python -m logbooks.169-mochiko-context.history_transfer (use M arguments, add strength times the full − anchor change to the four-save compute-matched mean)
TM python -m logbooks.169-mochiko-context.temporal_mean (use M arguments, average the four absolute --steps from this checkpoint's trajectory, following registered restarts)
QB python -m logbooks.169-mochiko-context.bias_transplant (use M arguments with --donor-checkpoint)
Z  python -m logbooks.169-mochiko-context.interpolate (use M arguments, interpolate from the 65K parent, matched peer or earlier save)
C  python -m logbooks.169-mochiko-context.mrcr_choice score --corpus PANEL --size SIZE --stage STAGE --out JOB.jsonl FLAGS
```

For a K/STEP entry, append `--checkpoint ROOT/grug/RUN/2026.12.23/checkpoints/step-STEP`. RUN comes from the artifact table and ROOT is the regional storage root. Use version `2026.12.11` for the published mochiko-d1024-ctx4k checkpoint at step 30552. Other native evaluations resolve the final Mochiko checkpoint at the indicated size and stage using version `2026.12.11`. Qwen uses the pinned base weights below. The output basename always follows the job ID.

A is the adapters directory of this experiment. Resolve adapter basenames under A. A step zero probe has the step 32 down projection and a zero up projection or a zero log scale. F trains only the small adapter at one row per step.

Training starts from the final 4K checkpoint for 16K and direct 65K, or a 16K checkpoint for staged 65K. For 262K use the specified 65K parent. The --from-direct-65k flag selects the earlier direct save at each width. The --from-16k flags select the matching 16K pilot. The reverse 65K leg restores direct 262K at --from-direct-262k 32 and resumes the 65K stream. Use the Harrier sample `grug/mochiko/harrier-d2048-sample/2026.12.15` for the sampled pilots. The initial train1 attempt requested the original store. The global batch is 4,194,304 tokens per update. CP is the context-parallel degree. The notebook records the data construction commands and failure diagnoses.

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
| train50 | `8ec4bbd1b2c94737c3c0c7d33ff5266661865949` |
| train51 | `42f82cdf71ebe8c05823ae64da853dbbf2155b36` |
| train52 | `04dc5d38814288ca75535a352453b28deef8190c` |
| train53 | `2a0b67bd5effeb4bd5f6d9f12cb38e4a7064998a` |
| train54 | `3633ba48f22314fa9a02898a034a1ba9a415ea9e` |
| train55 | `841ae0def54dac76c499addeeeefd2acf1682d3f` |
| train56 | `c79445b6947afcf7aa1772aac386c60d583a5aa6` |
| train57 | `8c682d0c08b6e4246af3838113bdcf6a513f325b` |
| train58 | `4801d33444f158d913b8f75a2afc8fbe7f59977d` |
| train6 | `5df31e1dafc67e189d51e86486a09a2c7798a3eb` |
| train60 | `2076409704b0bf0fbf89d7dc76842b2fa1fd0859` |
| train61 | `fddb9f565019c257d74740907cf18ffc986236e2` |
| train62 | `b1770dc62a1f5ab12d56ca6c04e6adf93330751e` |
| train63 | `eca45fbbc0e870c9f01b5c8dfb2bf1c28c25f406` |
| train64 | `388b95d9993c63de3689dac8c6245e59302d8573` |
| train65 | `fc27f0a2ee6ea3853b63ea768810de1dd81c4c17` |
| train69 | `6463bc8a3bf9269913cc80398ae792f1b8818858` |
| train7 | `62630376c2eec7db15e4a82c028027b341fffcae` |
| train70 | `7bf7bc303eb97b0673b6b338ee554abd75d4e5e6` |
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
| D09 | `fresh262-0fcffc4b.jsonl.gz` | `0fcffc4b54d056332abbf236fec425e372844ae25dfecacfdf3f3ba1572d9a46` |
| D10 | `fresh65-7ebabde0.jsonl.gz` | `7ebabde074f5e2570af09c6dce996212de6e7ccd0b8b1feb24e9a434b0fe603f` |
| D11 | `holdout16k-c9e353ec.jsonl.gz` | `c9e353ecf6557bd25e39620e082fbbd6eb08a1cecacbdb6fe41036ade3a8fc6d` |
| D12 | `holdout65k-11bd92f4.jsonl.gz` | `11bd92f413ac9fc6f8c8db24b3ca1971d5c4fcd9ffaf6c979dd960064ccd0909` |
| D13 | `longbooks262-v1-b66d08cb.jsonl.gz` | `b66d08cb50418f47747d99d40fb5782b42547de449bae97a071df47aa71b25f9` |
| D14 | `newbooks262-09e9d7f3.jsonl.gz` | `09e9d7f3abe3c00a8896ef90c7bd07f3268e3e9b88e77ec2da82c7fe6d86926e` |
| D15 | `newbooks65-82632202.jsonl.gz` | `826322026ede187f189984e420d0a09cf42253c8af73b49670c66a76ac9af7dd` |
| D16 | `oracle16k-bdbfd7f8.jsonl.gz` | `bdbfd7f8c38d7dc91a2d15207a93225543c2259db7baf634f67e4c03d1731682` |
| D17 | `oracle262k-2c9f33d5.jsonl.gz` | `2c9f33d52985843faa7e21074193ab43f4ba723f398844c9b79835fdc344115c` |
| D18 | `oracle65k-530ffa48.jsonl.gz` | `530ffa48e5ebaf5d9563eb10df48ba0e3bd38c5ecd4bb93639b7b04330bda02e` |
| D19 | `package65k-a0a5bc20.jsonl.gz` | `a0a5bc20e79281e3c035e0031176cd7118ad54a3acb6ccf17e8fafedae05541b` |
| D20 | `project262-43940ef8.jsonl.gz` | `43940ef867d12111cdefff8bac6781171254e9968eef6b5b298a6e5aed375b25` |
| D21 | `project65-e8f4b56a.jsonl.gz` | `e8f4b56a7cd94fbb42e7a6c117afdcce4b59efbde898eca828dbc1a923314c01` |
| D22 | `repbooks262-312582f6.jsonl.gz` | `312582f6add594ae03b30fde4545f164001fa0381647de5f8fbfbc0db6c59e4c` |
| D23 | `repl262-508bd0d0.jsonl.gz` | `508bd0d040f72daa19e1898460f2f3acce8e0ed670862e45c09024cf3890484c` |
| D24 | `replication65k-16998f77.jsonl.gz` | `16998f778c3f64e0565c21bcf77c3e4e3f40d19e67de43c7d08902d9056fc198` |
| D25 | `reverse16-620933b8.jsonl.gz` | `620933b83c10e88ee90278c7c7034836dabf7ecc81e97b187276c5d6b7de43ac` |
| D26 | `reverse65-6919b8e7.jsonl.gz` | `6919b8e76163d4a0433a1b3cd099db2048ba703e24456cb357db8eadf8a25513` |
| D27 | `sp4crossbooks65-marin-be2e75dd.jsonl.gz` | `be2e75ddbaaa22382c3c88d66f0010f928e5a144cd17227807081aee26a9b6a3` |
| D28 | `sp4crossbooks65-qwen-b8843ead.jsonl.gz` | `b8843eadc688bc766d71f544efdbcfc3727077f8aab8c9605165ecf3e2e69dd5` |
| D29 | `sp4project65-marin-3781780b.jsonl.gz` | `3781780b9e766d6fbcdb01497e8508ed0237a5383500224178118b484a5758e9` |
| D30 | `sp4project65-qwen-63e394eb.jsonl.gz` | `63e394eb8000e857eefa1970807bf2f3b0a8cfad40530fef7f993530ce05c55a` |
| D31 | `swap16-marin-2d0c5308.jsonl.gz` | `2d0c53083644ee39f1bba60e36f6c4b4a3e1c33c171ea47fd65a095ce491721f` |
| D32 | `swap16-qwen-81fdb28f.jsonl.gz` | `81fdb28f4b6266fc154f43b2c931d227f0118a58abf942910e2f6c459682890a` |
| D33 | `swap65k-marin-1ca4df03.jsonl.gz` | `1ca4df033f3f2fa7bf8c3cc2c89bb9dec07130dd680b310eab0cca17a9db5501` |
| D34 | `swap65k-qwen-63dfaa2c.jsonl.gz` | `63dfaa2c6c8a5285d0f31cb268285ca2242c4b4ee187300767829299a7f40938` |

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
| R04 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 12000 | – |
| R05 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 12600 | – |
| R06 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 14400 | – |
| R07 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 14400 | `XLA_FLAGS='--xla_gpu_shard_autotuning=false --xla_gpu_disable_async_collectives=ALLCOLLECTIVES --xla_gpu_experimental_parallel_collective_overlap_limit=1'` |
| R08 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 14400 | `XLA_FLAGS='--xla_gpu_shard_autotuning=false --xla_gpu_enable_cublaslt=false'`<br>`CUDA_LAUNCH_BLOCKING=1` |
| R09 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 14400 | `XLA_FLAGS='--xla_gpu_shard_autotuning=false --xla_gpu_enable_latency_hiding_scheduler=false --xla_gpu_disable_async_collectives=ALLCOLLECTIVES'` |
| R10 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 14400 | `XLA_FLAGS=--xla_gpu_shard_autotuning=false` |
| R11 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 14400 | `XLA_FLAGS=--xla_gpu_shard_autotuning=false`<br>`CUDA_LAUNCH_BLOCKING=1` |
| R12 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 16000 | – |
| R13 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 24000 | – |
| R14 | us-east-02a | cpu | 4 | 14GB | 40GB | none | 28800 | – |
| R15 | us-east-02a | cpu | 8 | 40GB | 40GB | none | 1800 | `JAX_PLATFORMS=cpu` |
| R16 | us-east-02a | gpu | 18 | 230GB | 210GB | H100x2 | 10800 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`TRITON_CACHE_DIR=/tmp/marin-triton-cache`<br>`TRITON_HOME=/tmp/cg-triton`<br>`uv pip install --target /tmp/cg-fla --no-deps accelerate==1.12.0 fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R17 | us-east-02a | gpu | 18 | 340GB | 210GB | H100x4 | 10800 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`TRITON_CACHE_DIR=/tmp/marin-triton-cache`<br>`TRITON_HOME=/tmp/cg-triton`<br>`uv pip install --target /tmp/cg-fla --no-deps accelerate==1.12.0 fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R18 | us-east-02a | gpu | 24 | 340GB | 128GB | H100x4 | 10800 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R19 | us-east-02a | gpu | 24 | 340GB | 128GB | H100x4 | 12600 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R20 | us-east-02a | gpu | 24 | 340GB | 128GB | H100x4 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R21 | us-east-02a | gpu | 24 | 340GB | 128GB | H100x4 | 9600 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R22 | us-east-02a | gpu | 8 | 100GB | 128GB | H100x1 | 8000 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R23 | us-east-02a | gpu | 8 | 104GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R24 | us-east-02a | gpu | 8 | 130GB | 128GB | H100x1 | 10800 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R25 | us-east-02a | gpu | 8 | 144GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R26 | us-east-02a | gpu | 8 | 152GB | 128GB | H100x1 | 12600 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R27 | us-east-02a | gpu | 8 | 154GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`TRITON_CACHE_DIR=/tmp/marin-triton-cache`<br>`TRITON_HOME=/tmp/cg-triton`<br>`uv pip install --target /tmp/cg-fla --no-deps fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R28 | us-east-02a | gpu | 8 | 170GB | 128GB | H100x1 | 10800 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R29 | us-east-02a | gpu | 8 | 180GB | 128GB | H100x1 | 10800 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R30 | us-east-02a | gpu | 8 | 180GB | 128GB | H100x1 | 12600 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R31 | us-east-02a | gpu | 8 | 180GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R32 | us-east-02a | gpu | 8 | 180GB | 128GB | H100x1 | 8000 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R33 | us-east-02a | gpu | 8 | 180GB | 128GB | H100x1 | 9600 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R34 | us-east-02a | gpu | 8 | 218GB | 128GB | H100x1 | 10800 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R35 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 10800 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R36 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 10800 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`TRITON_CACHE_DIR=/tmp/marin-triton-cache`<br>`TRITON_HOME=/tmp/cg-triton`<br>`uv pip install --target /tmp/cg-fla --no-deps fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R37 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 12600 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R38 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 18000 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`TRITON_CACHE_DIR=/tmp/marin-triton-cache`<br>`TRITON_HOME=/tmp/cg-triton`<br>`uv pip install --target /tmp/cg-fla --no-deps fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R39 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R40 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`TRITON_CACHE_DIR=/tmp/marin-triton-cache`<br>`TRITON_HOME=/tmp/cg-triton`<br>`uv pip install --target /tmp/cg-fla --no-deps fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R41 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`uv pip install --target /tmp/cg-fla --no-deps fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R42 | us-east-08a | cpu | 4 | 14GB | 40GB | none | 14400 | `XLA_FLAGS='--xla_gpu_shard_autotuning=false --xla_gpu_disable_async_collectives=ALLCOLLECTIVES --xla_gpu_experimental_parallel_collective_overlap_limit=1'` |
| R43 | us-east-08a | cpu | 4 | 14GB | 40GB | none | 14400 | `XLA_FLAGS=--xla_gpu_shard_autotuning=false` |
| R44 | us-east-08a | cpu | 4 | 14GB | 40GB | none | 28800 | `XLA_FLAGS=--xla_gpu_shard_autotuning=false` |
| R45 | us-east-08a | cpu | 4 | 14GB | 40GB | none | 43200 | `XLA_FLAGS=--xla_gpu_shard_autotuning=false` |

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
| F98 | `--parent-checkpoint ROOT/grug/cg169-d2048-65k-x16-2048-p2048-growing-gb200-from512-6cf90148/2026.12.23/checkpoints/step-224884 --fraction 0.62 --scope all --qk 1.48 --log-scale 16384 .20 1 --sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F99 | `--parent-checkpoint ROOT/grug/cg169-d2048-65k-x16-2048-p2048-growing-gb200-from512-6cf90148/2026.12.23/checkpoints/step-224884 --fraction 0.62 --scope all --qk 1.48 --log-scale 16384 .20 1 --sources code --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F100 | `--parent-checkpoint ROOT/grug/cg169-d2048-65k-x16-2048-p2048-growing-gb200-from512-6cf90148/2026.12.23/checkpoints/step-224884 --fraction 0.75 --scope all --qk 1.48 --log-scale 16384 .20 1` |
| F101 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-128-direct4k-growing-relabelswap-e688949b/2026.12.23/checkpoints/step-11548 --scope attention --fraction 1 --qk 1.48 --log-scale 16384 .20 1` |
| F102 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-128-direct4k-growing-relabelswap-e688949b/2026.12.23/checkpoints/step-11548 --scope attention --fraction 1 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F103 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-128-direct4k-growing-relabelweight-75a69cd1/2026.12.23/checkpoints/step-11548 --scope all --fraction 0.5 --qk 1.48 --log-scale 16384 .20 1` |
| F104 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-128-direct4k-growing-relabelweight-75a69cd1/2026.12.23/checkpoints/step-11548 --scope all --fraction 0.5 --qk 1.48 --log-scale 16384 .20 1 --sources book agent --conditions 4k 16k 32k full --token-losses` |
| F105 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-128-direct4k-growing-relabelweight-75a69cd1/2026.12.23/checkpoints/step-11548 --scope all --fraction 0.5 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F106 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-128-direct4k-growing-relabelweight-75a69cd1/2026.12.23/checkpoints/step-11548 --scope all --fraction 0.5 --qk 1.48 --log-scale 16384 .20 1 --sources code --conditions 4k 16k 32k full --token-losses` |
| F107 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-128-direct4k-growing-relabelweight-75a69cd1/2026.12.23/checkpoints/step-11548 --scope all --fraction 0.5 --qk 1.48 --log-scale 16384 .20 1 --tool-arguments --conditions 4k 16k 65k --batch-tokens 32768` |
| F108 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-128-direct4k-growing-relabelweight-75a69cd1/2026.12.23/checkpoints/step-11548 --scope attention --fraction 1 --qk 1.48 --log-scale 16384 .20 1` |
| F109 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-128-direct4k-growing-relabelweight-75a69cd1/2026.12.23/checkpoints/step-11548 --scope attention --fraction 1 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F110 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-768-direct4k-growing-f72c2318/2026.12.23/checkpoints/step-11548 --fraction 0.5 --scope all --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F111 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-768-direct4k-growing-f72c2318/2026.12.23/checkpoints/step-11548 --scope all --fraction 0.5 --qk 1.48 --log-scale 16384 .20 1` |
| F112 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-768-direct4k-growing-f72c2318/2026.12.23/checkpoints/step-11548 --scope all --fraction 0.5 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F113 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-768-direct4k-growing-f72c2318/2026.12.23/checkpoints/step-11548 --scope all --fraction 0.5 --qk 1.48 --log-scale 16384 .20 1 --tool-arguments --conditions 4k 16k 65k --batch-tokens 32768` |
| F114 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-768-direct4k-growing-f72c2318/2026.12.23/checkpoints/step-11932 --fraction 0.5 --scope all --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F115 | `--phase 16k --updates 1153 --at-update 8 --at-update 32 --at-update 128 --at-update 512 --at-update 1024 --long-weight 4 --wandb-mode offline --continue-after 256` |
| F116 | `--phase 16k --updates 2048 --at-update 8 --at-update 32 --at-update 128 --at-update 256 --at-update 512 --at-update 1024 --long-weight 16 --wandb-mode offline --accelerator GB200 --attention growing` |
| F117 | `--phase 16k --updates 2048 --at-update 8 --at-update 32 --at-update 128 --at-update 256 --at-update 512 --at-update 1024 --long-weight 4 --wandb-mode offline --accelerator GB200` |
| F118 | `--phase 16k --updates 256 --at-update 8 --at-update 16 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --mesh 4 1` |
| F119 | `--phase 16k --updates 256 --at-update 8 --at-update 16 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --mesh 4 1` |
| F120 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline` |
| F121 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --accelerator GB200` |
| F122 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --accelerator GB200 --mesh 4 1` |
| F123 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --mesh 4 1` |
| F124 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --mesh 4 4` |
| F125 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline` |
| F126 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --accelerator GB200` |
| F127 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 4 1` |
| F128 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --attention growing` |
| F129 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --attention growing --agent-weight 3 --code-weight 1.17` |
| F130 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --distant-factor 16` |
| F131 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --distant-factor 4` |
| F132 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --lr-multiplier 2` |
| F133 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --replay-fraction 0.02` |
| F134 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 4 --wandb-mode offline` |
| F135 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 4 --wandb-mode offline --attention growing` |
| F136 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 4 --wandb-mode offline --attention growing --data-seed 169 --lr-multiplier .75` |
| F137 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 4 --wandb-mode offline --data-seed 169` |
| F138 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 4 --wandb-mode offline --data-seed 169 --attention growing` |
| F139 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 64 --wandb-mode offline` |
| F140 | `--phase 262k --updates 128 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --from-direct-65k --attention inherit --history chunks65k` |
| F141 | `--phase 262k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-65k-16g --attention inherit --continue-after 32` |
| F142 | `--phase 262k --updates 254 --at-update 2 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --from-direct-65k --attention inherit` |
| F143 | `--phase 262k --updates 254 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --attention growing` |
| F144 | `--phase 262k --updates 254 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 128 --long-weight 4 --wandb-mode offline` |
| F145 | `--phase 262k --updates 256 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-65k-16g --attention inherit --lr-multiplier 0.25` |
| F146 | `--phase 262k --updates 32 --at-update 4 --at-update 8 --at-update 16 --long-weight 16 --wandb-mode offline --attention inherit --from-matched-65k 32` |
| F147 | `--phase 262k --updates 32 --at-update 8 --at-update 16 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-65k-16g --attention growing` |
| F148 | `--phase 262k --updates 32 --at-update 8 --at-update 16 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-65k-16g --attention inherit` |
| F149 | `--phase 262k --updates 32 --at-update 8 --at-update 16 --long-weight 4 --wandb-mode offline --accelerator GB200 --from-65k-16g` |
| F150 | `--phase 262k --updates 33 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --long-weight 16 --wandb-mode offline --attention growing` |
| F151 | `--phase 262k --updates 33 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --long-weight 4 --wandb-mode offline` |
| F152 | `--phase 262k --updates 64 --at-update 1 --at-update 2 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --long-weight 16 --wandb-mode offline --from-direct-65k --attention inherit --history chunks65k` |
| F153 | `--phase 262k --updates 64 --at-update 2 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --long-weight 16 --wandb-mode offline --from-direct-65k --attention inherit --history chunks65k` |
| F154 | `--phase 262k --updates 64 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --long-weight 16 --wandb-mode offline --attention growing --lr-multiplier 4` |
| F155 | `--phase 262k --updates 64 --at-update 8 --at-update 16 --at-update 32 --long-weight 16 --wandb-mode offline --attention inherit --from-matched-65k 64` |
| F156 | `--phase 262k --updates 64 --at-update 8 --at-update 16 --at-update 32 --long-weight 16 --wandb-mode offline --from-direct-65k --attention inherit --long-pool-min 262144` |
| F157 | `--phase 262k --updates 64 --at-update 8 --at-update 16 --at-update 32 --long-weight 16 --wandb-mode offline --from-direct-65k --attention inherit --lr-multiplier .5` |
| F158 | `--phase 262k --updates 64 --at-update 8 --at-update 16 --at-update 32 --long-weight 16 --wandb-mode offline --from-direct-65k --attention inherit --lr-multiplier .5 --global-attention-lr-multiplier 2` |
| F159 | `--phase 262k --updates 64 --long-weight 16 --long-pool-min 262144` |
| F160 | `--phase 262k --updates 754 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --attention growing` |
| F161 | `--phase 262k --updates 754 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --from-direct-65k --attention inherit` |
| F162 | `--phase 262k --updates 754 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline` |
| F163 | `--phase 262k --updates 95 --at-update 1 --at-update 2 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --from-direct-65k --attention inherit` |
| F164 | `--phase 262k --updates 95 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --attention growing` |
| F165 | `--phase 262k --updates 95 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline` |
| F166 | `--phase 65k --updates 1024 --at-update 128 --at-update 256 --at-update 512 --at-update 768 --long-weight 32 --wandb-mode offline --mesh 4 4 --direct-from-4k --attention growing` |
| F167 | `--phase 65k --updates 1024 --at-update 128 --at-update 256 --at-update 512 --at-update 768 --long-weight 4 --wandb-mode offline --mesh 4 4 --direct-from-4k --attention growing` |
| F168 | `--phase 65k --updates 1024 --at-update 128 --at-update 256 --at-update 512 --at-update 768 --long-weight 8 --wandb-mode offline --mesh 4 4 --direct-from-4k --attention growing` |
| F169 | `--phase 65k --updates 1024 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --mesh 4 1 --continue-after 128` |
| F170 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --at-update 768 --at-update 896 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --continue-after 768` |
| F171 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline` |
| F172 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --data-seed 169 --attention growing` |
| F173 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --attention early --continue-after 128` |
| F174 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --attention growing` |
| F175 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --data-seed 169` |
| F176 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 1 --wandb-mode offline --continue-after 128` |
| F177 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --continue-after 128 --attention growing` |
| F178 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --mesh 4 1 --continue-after 128` |
| F179 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --continue-after 128` |
| F180 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 112 --long-weight 16 --wandb-mode offline --mesh 4 1 --attention growing` |
| F181 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 80 --at-update 96 --long-weight 16 --wandb-mode offline --mesh 4 1 --attention growing` |
| F182 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 96 --long-weight 16 --wandb-mode offline --mesh 4 1 --attention growing` |
| F183 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --mesh 1 1 --attention growing` |
| F184 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --mesh 4 1 --attention growing` |
| F185 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --mesh 4 1` |
| F186 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --at-update 96 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expert-capacity 1.15 --mesh 2 1` |
| F187 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --at-update 96 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expert-capacity 1.35 --mesh 2 1` |
| F188 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 1 --wandb-mode offline` |
| F189 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline` |
| F190 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --attention growing` |
| F191 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --attention growing --history row` |
| F192 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --attention growing --intact-plan slots-d768-u128-a.npz e865366848e0521e2c86aa969a37344c69c9d38b0006a47cd81f3c7242c36b53` |
| F193 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --attention growing --intact-plan slots-d768-u128-a.npz e865366848e0521e2c86aa969a37344c69c9d38b0006a47cd81f3c7242c36b53 --intact-source natural-s171-2048-b.npz b75b3a286f41ff743b01eb3da84944a8ade431617c70041fa41fccb8761b9834` |
| F194 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --distant-choice restricted` |
| F195 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --distant-choice unrestricted` |
| F196 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --distill adaptive` |
| F197 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --distill ce` |
| F198 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --distill constant` |
| F199 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expand-global-kv` |
| F200 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expert-capacity 1.35` |
| F201 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expert-capacity 1.35 --mesh 2 1` |
| F202 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expert-capacity 1.5` |
| F203 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --global-attention-lr-multiplier 0.5` |
| F204 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --global-attention-lr-multiplier 2` |
| F205 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --global-attention-lr-multiplier 4` |
| F206 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --history-gradient aligned` |
| F207 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --history-gradient rotated` |
| F208 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --query-gate-scale -0.1` |
| F209 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --query-gate-scale 0.1` |
| F210 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --relabel swap` |
| F211 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --relabel swap --audit-tail-rows 128` |
| F212 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --relabel weight` |
| F213 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --router-bias frozen` |
| F214 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --mesh 4 1` |
| F215 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline` |
| F216 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024 --lr-multiplier .31648` |
| F217 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention early` |
| F218 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing` |
| F219 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --history row` |
| F220 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --long-pool-min 262144` |
| F221 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --prefix-factor 4` |
| F222 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --prefix-factor 4 --audit-tail-rows 128` |
| F223 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --tail-factor 3` |
| F224 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --tail-factor 3 --audit-tail-rows 128` |
| F225 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --mesh 4 1` |
| F226 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 64 --wandb-mode offline` |
| F227 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --continue-after 1024` |
| F228 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --data-seed 169 --attention growing --continue-after 1024` |
| F229 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --attention growing --continue-after 1024` |
| F230 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --data-seed 169 --continue-after 1024` |
| F231 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --attention growing --continue-after 128 --continue-after 1024` |
| F232 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --continue-after 128 --continue-after 1024` |
| F233 | `--phase 65k --updates 184 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 4 --wandb-mode offline --from-16k 4 1153 --from-16k-continue-after 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 512 --from-16k-at-update 1024` |
| F234 | `--phase 65k --updates 184 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 4 --wandb-mode offline --from-16k 4 1153 --from-16k-continue-after 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 512 --from-16k-at-update 1024 --attention growing` |
| F235 | `--phase 65k --updates 2048 --at-update 512 --at-update 1024 --at-update 1850 --long-weight 4 --wandb-mode offline --accelerator GB200 --direct-from-4k --attention growing` |
| F236 | `--phase 65k --updates 2048 --at-update 512 --at-update 1024 --at-update 1850 --long-weight 8 --wandb-mode offline --accelerator GB200 --direct-from-4k --attention growing` |
| F237 | `--phase 65k --updates 2048 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --at-update 768 --at-update 1024 --at-update 1466 --at-update 1536 --at-update 1594 --at-update 1850 --long-weight 16 --wandb-mode offline --accelerator GB200 --direct-from-4k --attention growing` |
| F238 | `--phase 65k --updates 2048 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --at-update 768 --at-update 1024 --at-update 1466 --at-update 1536 --at-update 1594 --at-update 1850 --long-weight 16 --wandb-mode offline --accelerator GB200 --direct-from-4k --attention growing --cooldown 1850 192 .0155` |
| F239 | `--phase 65k --updates 2048 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --at-update 1024 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024 --attention growing --continue-after 512` |
| F240 | `--phase 65k --updates 2048 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --at-update 1024 --long-weight 4 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024 --continue-after 512` |
| F241 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention anchored` |
| F242 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --adam-lr-multiplier .25` |
| F243 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --data-seed 65537` |
| F244 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --data-seed 65538` |
| F245 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expert-bank-lr-multiplier .25` |
| F246 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expert-bank-lr-multiplier .25 --adam-lr-multiplier .25` |
| F247 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --global-attention-lr-multiplier 2 --continue-after 128` |
| F248 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --global-attention-lr-multiplier 4 --continue-after 128` |
| F249 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --lr-multiplier .25` |
| F250 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 32 --wandb-mode offline --direct-from-4k --attention growing` |
| F251 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 4 --wandb-mode offline --direct-from-4k --attention growing` |
| F252 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 8 --wandb-mode offline --direct-from-4k --attention growing` |
| F253 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 8 --wandb-mode offline --direct-from-4k --attention growing --data-seed 65537` |
| F254 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 8 --wandb-mode offline --direct-from-4k --attention growing --data-seed 65538` |
| F255 | `--phase 65k --updates 2560 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --at-update 768 --at-update 1024 --at-update 1280 --at-update 1536 --at-update 1664 --at-update 1792 --at-update 2048 --at-update 2304 --long-weight 16 --wandb-mode offline --mesh 4 4 --direct-from-4k --attention growing --continue-after 768` |
| F256 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline` |
| F257 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --direct-from-4k --attention anchored` |
| F258 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --data-seed 65537` |
| F259 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --data-seed 65538` |
| F260 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 32 --wandb-mode offline --direct-from-4k --attention growing` |
| F261 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --data-seed 169` |
| F262 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --data-seed 169 --attention growing` |
| F263 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --direct-from-4k --attention growing` |
| F264 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 8 --wandb-mode offline --direct-from-4k --attention growing` |
| F265 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 8 --wandb-mode offline --direct-from-4k --attention growing --data-seed 65537` |
| F266 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 8 --wandb-mode offline --direct-from-4k --attention growing --data-seed 65538` |
| F267 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 1 --wandb-mode offline --continue-after 128` |
| F268 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 16 --wandb-mode offline --continue-after 128 --attention growing` |
| F269 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 4 --wandb-mode offline --continue-after 128` |
| F270 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 4 --wandb-mode offline --continue-after 128 --attention growing` |
| F271 | `--phase 65k --updates 4096 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --at-update 768 --at-update 1024 --at-update 1466 --at-update 1536 --at-update 1594 --at-update 1850 --at-update 2048 --at-update 2176 --at-update 2304 --at-update 2362 --at-update 2560 --at-update 3072 --at-update 3386 --at-update 3584 --long-weight 16 --wandb-mode offline --accelerator GB200 --direct-from-4k --attention growing --continue-after 2048` |
| F272 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expand-global-kv --continue-after 128` |
| F273 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024` |
| F274 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024 --attention growing` |
| F275 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 1 1 --attention growing` |
| F276 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 2 1 --attention growing` |
| F277 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 2 1 --step-diagnostic --attention growing` |
| F278 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 2 1 --step-diagnostic --attention growing --gram-product dense` |
| F279 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --from-16k 4 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --attention growing` |
| F280 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --mesh 4 2 --attention growing` |
| F281 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --mesh 4 4` |
| F282 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --mesh 4 4 --attention growing` |
| F283 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024` |
| F284 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024 --attention growing` |
| F285 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --from-16k 4 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128` |
| F286 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --mesh 4 4` |
| F287 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --mesh 4 4 --attention growing` |
| F288 | `--phase 65k --updates 534 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --continue-after 384` |
| F289 | `--phase 65k --updates 534 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --attention growing --continue-after 128 --continue-after 384` |
| F290 | `--phase 65k --updates 534 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --attention growing --continue-after 128 --continue-after 384` |
| F291 | `--phase 65k --updates 534 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --continue-after 128 --continue-after 384` |
| F292 | `--phase 65k --updates 6144 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --at-update 768 --at-update 1024 --at-update 1466 --at-update 1536 --at-update 1594 --at-update 1850 --at-update 2048 --at-update 2176 --at-update 2304 --at-update 2362 --at-update 2560 --at-update 3072 --at-update 3386 --at-update 3584 --at-update 4096 --at-update 4352 --at-update 4608 --at-update 4864 --at-update 5120 --at-update 5376 --at-update 5632 --at-update 5888 --long-weight 16 --wandb-mode offline --accelerator GB200 --direct-from-4k --attention growing --continue-after 2048 --continue-after 4096` |
| F293 | `--phase 65k --updates 640 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --from-16k 4 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-restore-update 128 --attention growing` |
| F294 | `--phase 65k --updates 768 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --mesh 4 4 --direct-from-4k --attention growing --data-seed 65537` |
| F295 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing` |
| F296 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --cooldown 128 32 .0155 --cool-to-update 256` |
| F297 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --cooldown 512 64 .0155` |
| F298 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --cooldown 64 16 .0155 --cool-to-update 128` |
| F299 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --curriculum long-first 128 256` |
| F300 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --curriculum short-first 128 256` |
| F301 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --mesh 4 4 --direct-from-4k --attention growing` |
| F302 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --mesh 4 4 --direct-from-4k --attention growing --cooldown 512 64 .0155` |
| F303 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 4 --wandb-mode offline --direct-from-4k` |
| F304 | `--phase 65k --updates 83 --at-update 10 --at-update 21 --at-update 42 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --from-direct-262k 32` |
| F305 | `--phase 65k --updates 85 --at-update 11 --at-update 21 --at-update 42 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --from-direct-262k 32` |
| F306 | `--qk 1.3 --log-scale 4608 .2 1` |
| F307 | `--qk 1.3 --log-scale 4608 .20 1` |
| F308 | `--qk 1.3 --log-scale 4608 .20 1 --conditions 4k 16k --batch-tokens 32768` |
| F309 | `--qk 1.3 --log-scale 4608 .20 1 --sources book code agent` |
| F310 | `--qk 1.3 --log-scale 4608 .20 1 --token-losses` |
| F311 | `--qk 1.3 --log-scale 4608 0.17105210486051683 1 --sources book --conditions 4k 16k full --batch-tokens 16384` |
| F312 | `--qk 1.3 --log-scale 4608 0.17105210486051683 1 --sources code --conditions 4k 16k full --batch-tokens 16384` |
| F313 | `--qk 1.30 --log-scale 1536 0.105 1 --batch-tokens 32768` |
| F314 | `--qk 1.30 --log-scale 4608 .20 1` |
| F315 | `--qk 1.38 --log-scale 4608 0.14 1 --batch-tokens 32768` |
| F316 | `--qk 1.48` |
| F317 | `--qk 1.48 --batch-tokens 32768` |
| F318 | `--qk 1.48 --log-scale 16384 .2 1 --sources book code lookup mrcr` |
| F319 | `--qk 1.48 --log-scale 16384 .20 1` |
| F320 | `--qk 1.48 --log-scale 16384 .20 1 --conditions 4k 16k 65k --batch-tokens 32768` |
| F321 | `--qk 1.48 --log-scale 16384 .20 1 --conditions swapped --sources book code` |
| F322 | `--qk 1.48 --log-scale 16384 .20 1 --queries 512` |
| F323 | `--qk 1.48 --log-scale 16384 .20 1 --recent-beta -0.125` |
| F324 | `--qk 1.48 --log-scale 16384 .20 1 --recent-beta 0.125` |
| F325 | `--qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F326 | `--qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F327 | `--qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --history-guard 0 --similarity-scale 16 --token-losses --conditions 4k 16k 32k 64k 128k full` |
| F328 | `--qk 1.48 --log-scale 16384 .20 1 --sources book --conditions 4k 16k full --batch-tokens 16384` |
| F329 | `--qk 1.48 --log-scale 16384 .20 1 --sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F330 | `--qk 1.48 --log-scale 16384 .20 1 --sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F331 | `--qk 1.48 --log-scale 16384 .20 1 --sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 64k full` |
| F332 | `--qk 1.48 --log-scale 16384 .20 1 --sources book agent --conditions 4k 16k 32k full --token-losses` |
| F333 | `--qk 1.48 --log-scale 16384 .20 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --similarity-scale 16 --token-losses` |
| F334 | `--qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F335 | `--qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --history-guard 0 --similarity-scale 16 --token-losses --conditions 4k 16k 32k 64k 128k full` |
| F336 | `--qk 1.48 --log-scale 16384 .20 1 --sources code --conditions 4k 16k 32k full --token-losses` |
| F337 | `--qk 1.48 --log-scale 16384 .20 1 --sources code --conditions 4k 16k full --batch-tokens 16384` |
| F338 | `--qk 1.48 --log-scale 16384 .20 1 --sources code --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F339 | `--qk 1.48 --log-scale 16384 .20 1 --sources code --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F340 | `--qk 1.48 --log-scale 16384 .20 1 --tail-slope 0` |
| F341 | `--qk 1.48 --log-scale 16384 .20 1 --tail-slope 0.1` |
| F342 | `--qk 1.48 --log-scale 16384 .20 1 --tail-slope 0.3` |
| F343 | `--qk 1.48 --log-scale 5632 .113 1` |
| F344 | `--qk 1.48 --log-scale 5632 .113 1 --conditions 4k 16k 65k --batch-tokens 32768` |
| F345 | `--qk 1.48 --log-scale 5632 .113 1 --conditions 4k full --sources book code --per-source 8 --batch-tokens 16384 --history-guard 0 --similarity-scale 16 --arm blend_0125 --repeats 3` |
| F346 | `--qk 1.48 --log-scale 5632 .113 1 --conditions swapped --sources book` |
| F347 | `--qk 1.48 --log-scale 5632 .113 1 --conditions swapped --sources book code` |
| F348 | `--qk 1.48 --log-scale 5632 .113 1 --conditions swapped --sources code` |
| F349 | `--qk 1.48 --log-scale 5632 .113 1 --continuous-cache --sources book code --conditions 4k 16k full` |
| F350 | `--qk 1.48 --log-scale 5632 .113 1 --sources agent` |
| F351 | `--qk 1.48 --log-scale 5632 .113 1 --sources agent --conditions 4k 16k 32k full` |
| F352 | `--qk 1.48 --log-scale 5632 .113 1 --sources book` |
| F353 | `--qk 1.48 --log-scale 5632 .113 1 --sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F354 | `--qk 1.48 --log-scale 5632 .113 1 --sources book agent` |
| F355 | `--qk 1.48 --log-scale 5632 .113 1 --sources book agent --conditions 4k 16k 32k full --history-guard 0 --token-losses` |
| F356 | `--qk 1.48 --log-scale 5632 .113 1 --sources book agent --conditions 4k 16k 32k full --history-guard 0 --token-losses --batch-tokens 16384 --coefficient .125` |
| F357 | `--qk 1.48 --log-scale 5632 .113 1 --sources book agent --conditions 4k 16k 32k full --history-guard 0 --token-losses --batch-tokens 16384 --coefficient .25` |
| F358 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code` |
| F359 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full` |
| F360 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0` |
| F361 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --similarity-scale 16 --token-losses --entropy-coefficient .25` |
| F362 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses` |
| F363 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses --batch-tokens 16384 --coefficient .125` |
| F364 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses --batch-tokens 16384 --coefficient .25` |
| F365 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses --rate 0 --sampling spread` |
| F366 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses --rate 0.001 --sampling recent` |
| F367 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses --rate 0.001 --sampling spread` |
| F368 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses --rate 0.004 --sampling recent` |
| F369 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses --rate 0.004 --sampling spread` |
| F370 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses --rate 0.016 --sampling spread` |
| F371 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 16384` |
| F372 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 4096` |
| F373 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --similarity-scale 32` |
| F374 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --similarity-scale 8` |
| F375 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions full --history-guard 0` |
| F376 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr` |
| F377 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --depth-ramp -.08` |
| F378 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --depth-ramp .08` |
| F379 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-h-a-0.npz` |
| F380 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-h-a-128.npz` |
| F381 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-h-a-32.npz` |
| F382 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-h-a-512.npz` |
| F383 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-l-a-128.npz` |
| F384 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-l-a-32.npz` |
| F385 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-l-a-512.npz` |
| F386 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-s-a-0.npz` |
| F387 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-s-a-128.npz` |
| F388 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-s-a-32.npz` |
| F389 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-s-a-512.npz` |
| F390 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --uniform-ramp -.08` |
| F391 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --uniform-ramp .08` |
| F392 | `--qk 1.48 --log-scale 5632 .113 1 --sources code` |
| F393 | `--qk 1.48 --log-scale 5632 .113 1 --sources code --conditions 4k 16k 32k full --history-guard 0 --token-losses` |
| F394 | `--qk 1.48 --log-scale 5632 .113 1 --sources code --conditions 4k 16k 32k full --history-guard 0 --token-losses --batch-tokens 16384 --coefficient .125` |
| F395 | `--qk 1.48 --log-scale 5632 .113 1 --sources code --conditions 4k 16k 32k full --history-guard 0 --token-losses --batch-tokens 16384 --coefficient .25` |
| F396 | `--qk 1.48 --log-scale 5632 .113 1 --sources code --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F397 | `--qk 1.48 --log-scale 5632 .113 1 --token-losses --sources book code lookup mrcr` |
| F398 | `--qk 1.48 --log-scale 8192 0.14 1 --batch-tokens 32768` |
| F399 | `--qk 1.66 --log-scale 32768 .10 1` |
| F400 | `--qk 1.66 --log-scale 32768 0.2025 1 --sources book code lookup mrcr` |
| F401 | `--qk 1.66 --log-scale 65536 .1 2` |
| F402 | `--qk 1.66 --log-scale 65536 .20 1` |
| F403 | `--queries 512` |
| F404 | `--rate .003 --save 0 1 --smoke` |
| F405 | `--rate .003 --save 0 32 128 512` |
| F406 | `--rate .01 --save 0 32 128 512` |
| F407 | `--seed 170 --rows 512` |
| F408 | `--seed 171 --rows 2048` |
| F409 | `--sources agent` |
| F410 | `--sources agent --conditions 4k 16k 32k full` |
| F411 | `--sources book --batch-tokens 16384 --token-losses` |
| F412 | `--sources book --conditions 4k 16k 32k 64k 128k full --token-losses` |
| F413 | `--sources book --conditions 4k 16k 32k full --token-losses` |
| F414 | `--sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F415 | `--sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 64k full` |
| F416 | `--sources book --token-losses` |
| F417 | `--sources book agent` |
| F418 | `--sources book agent --conditions 4k 16k 32k full --history-guard 0 --token-losses` |
| F419 | `--sources book agent --conditions 4k 16k 32k full --token-losses` |
| F420 | `--sources book code --conditions 4k 16k 32k full` |
| F421 | `--sources book code --conditions 4k 16k 32k full --history-guard 0` |
| F422 | `--sources book code --conditions 4k 16k 32k full --history-guard 0 --similarity-scale 16 --token-losses` |
| F423 | `--sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses` |
| F424 | `--sources book code --conditions 4k 16k full --per-source 1 --qk 1.48 --log-scale 16384 .20 1 --token-losses` |
| F425 | `--sources book code --conditions 4k 16k full --per-source 1 --qk 1.48 --log-scale 16384 .20 1 --token-losses --global-kv clone` |
| F426 | `--sources book code --token-losses` |
| F427 | `--sources book code agent` |
| F428 | `--sources book code lookup mrcr` |
| F429 | `--sources book code lookup mrcr --log-scale 16384 0.2 1` |
| F430 | `--sources book code lookup mrcr --qk 1.3 --log-scale 4608 0.17105210486051683 1 --token-losses` |
| F431 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .2 1` |
| F432 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1` |
| F433 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1 --token-losses` |
| F434 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1 --token-losses --global-kv expanded` |
| F435 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1 --token-losses --query-gate-scale -0.1` |
| F436 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1 --token-losses --query-gate-scale 0.1` |
| F437 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1 --token-losses --recent-beta -0.125` |
| F438 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1 --token-losses --recent-beta 0.125` |
| F439 | `--sources book code lookup mrcr --qk 1.48 --log-scale 5632 .113 1` |
| F440 | `--sources book code lookup mrcr --qk 1.48 --log-scale 5632 .113 1 --token-losses` |
| F441 | `--sources book code lookup mrcr --token-losses` |
| F442 | `--sources code --batch-tokens 16384 --token-losses` |
| F443 | `--sources code --conditions 4k 16k 32k 64k 128k full --token-losses` |
| F444 | `--sources code --conditions 4k 16k 32k full --history-guard 0 --token-losses` |
| F445 | `--sources code --conditions 4k 16k 32k full --token-losses` |
| F446 | `--sources code --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F447 | `--steps 11452 11484 11548 11676 --qk 1.48 --log-scale 16384 .20 1 --sources book --conditions 4k 16k full --batch-tokens 16384` |
| F448 | `--steps 11452 11484 11548 11676 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F449 | `--steps 11452 11484 11548 11676 --qk 1.48 --log-scale 16384 .20 1 --sources code --conditions 4k 16k full --batch-tokens 16384` |
| F450 | `--steps 11676 11804 11932 12188 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F451 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F452 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F453 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 0.5 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F454 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F455 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F456 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F457 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --anchor matched --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F458 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --anchor matched --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F459 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --anchor matched --strength 0.5 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F460 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F461 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F462 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F463 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F464 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --strength 1.25 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F465 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --strength 1.25 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F466 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --strength 1.25 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F467 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --strength 1.5 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F468 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --strength 1.5 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F469 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --strength 1.5 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F470 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --strength 2 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F471 | `--steps 11684 11692 11708 11791 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F472 | `--steps 11684 11692 11708 11791 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F473 | `--steps 11684 11692 11708 11791 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F474 | `--steps 11692 11708 11740 11771 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F475 | `--steps 11692 11708 11740 11771 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F476 | `--steps 11697 11718 11759 11791 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F477 | `--steps 11697 11718 11759 11791 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F478 | `--steps 11697 11718 11759 11791 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F479 | `--steps 11697 11718 11759 11842 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F480 | `--steps 11697 11718 11759 11842 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F481 | `--steps 11697 11718 11759 11842 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F482 | `--steps 11718 11729 11750 11791 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F483 | `--steps 11718 11729 11750 11791 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F484 | `--steps 11718 11729 11750 11791 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F485 | `--steps 11763 11767 11775 11791 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F486 | `--steps 11763 11767 11775 11791 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F487 | `--steps 11763 11767 11775 11791 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F488 | `--steps 223860 224174 224372 224884 --qk 1.48 --log-scale 16384 .20 1 --sources book --conditions 4k 16k full --batch-tokens 16384` |
| F489 | `--steps 223860 224174 224372 224884 --qk 1.48 --log-scale 16384 .20 1 --sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F490 | `--steps 223860 224174 224372 224884 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F491 | `--steps 223860 224174 224372 224884 --qk 1.48 --log-scale 16384 .20 1 --sources code --conditions 4k 16k full --batch-tokens 16384` |
| F492 | `--steps 223860 224174 224372 224884 --qk 1.48 --log-scale 16384 .20 1 --sources code --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F493 | `--steps 224900 224916 224948 225012 --qk 1.48 --log-scale 16384 .20 1` |
| F494 | `--steps 224900 224916 224948 225012 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F495 | `--steps 224900 224916 224948 225012 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --history-guard 0 --similarity-scale 16 --token-losses --conditions 4k 16k 32k 64k 128k full` |
| F496 | `--steps 224900 224916 224948 225012 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --history-guard 0 --similarity-scale 16 --token-losses --conditions 4k 16k 32k 64k 128k full` |
| F497 | `--steps 225140 225396 225652 225908 --qk 1.48 --log-scale 16384 .20 1` |
| F498 | `--steps 225140 225396 225652 225908 --qk 1.48 --log-scale 16384 .20 1 --sources book --conditions 4k 16k full --batch-tokens 16384` |
| F499 | `--steps 225140 225396 225652 225908 --qk 1.48 --log-scale 16384 .20 1 --sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F500 | `--steps 225140 225396 225652 225908 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F501 | `--steps 225140 225396 225652 225908 --qk 1.48 --log-scale 16384 .20 1 --sources code --conditions 4k 16k full --batch-tokens 16384` |
| F502 | `--steps 225140 225396 225652 225908 --qk 1.48 --log-scale 16384 .20 1 --sources code --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F503 | `--steps 226164 226420 226676 226932 --qk 1.48 --log-scale 16384 .20 1` |
| F504 | `--steps 226164 226420 226676 226932 --qk 1.48 --log-scale 16384 .20 1 --sources book --conditions 4k 16k full --batch-tokens 16384` |
| F505 | `--steps 226164 226420 226676 226932 --qk 1.48 --log-scale 16384 .20 1 --sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F506 | `--steps 226164 226420 226676 226932 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F507 | `--steps 226164 226420 226676 226932 --qk 1.48 --log-scale 16384 .20 1 --sources code --conditions 4k 16k full --batch-tokens 16384` |
| F508 | `--steps 226164 226420 226676 226932 --qk 1.48 --log-scale 16384 .20 1 --sources code --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F509 | `--steps 30808 30936 31064 31320 --qk 1.48 --log-scale 16384 .20 1 --sources book --conditions 4k 16k full --batch-tokens 16384` |
| F510 | `--steps 30808 30936 31064 31320 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F511 | `--steps 30808 30936 31064 31320 --qk 1.48 --log-scale 16384 .20 1 --sources code --conditions 4k 16k full --batch-tokens 16384` |
| F512 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F513 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F514 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 0.5 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F515 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F516 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F517 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F518 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --anchor matched --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F519 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --anchor matched --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F520 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --anchor matched --strength 0.5 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F521 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F522 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F523 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F524 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --strength 1.25 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F525 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --strength 1.25 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F526 | `--steps 31072 31080 31096 31181 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F527 | `--steps 31072 31080 31096 31181 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F528 | `--steps 31072 31080 31096 31181 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F529 | `--steps 31085 31106 31149 31181 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F530 | `--steps 31085 31106 31149 31181 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F531 | `--steps 31085 31106 31149 31181 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F532 | `--steps 31085 31106 31149 31234 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F533 | `--steps 31085 31106 31149 31234 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F534 | `--steps 31085 31106 31149 31234 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F535 | `--steps 31096 31128 31192 31318 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F536 | `--steps 31096 31128 31192 31318 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F537 | `--steps 31096 31128 31192 31318 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F538 | `--steps 31107 31117 31138 31181 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F539 | `--steps 31107 31117 31138 31181 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F540 | `--steps 31107 31117 31138 31181 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F541 | `--steps 31153 31157 31165 31181 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F542 | `--steps 31153 31157 31165 31181 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F543 | `--steps 31153 31157 31165 31181 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F544 | `--steps 91023 91151 91279 91535 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F545 | `--steps 92047 92303 92559 92815 --qk 1.48 --log-scale 16384 .20 1 --sources book --conditions 4k 16k full --batch-tokens 16384` |
| F546 | `--steps 92047 92303 92559 92815 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F547 | `--steps 92047 92303 92559 92815 --qk 1.48 --log-scale 16384 .20 1 --sources code --conditions 4k 16k full --batch-tokens 16384` |
| F548 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F549 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F550 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 0.5 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F551 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F552 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F553 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F554 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --anchor matched --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F555 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --anchor matched --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F556 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --anchor matched --strength 0.5 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F557 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F558 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F559 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F560 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --strength 1.25 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F561 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --strength 1.25 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F562 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --strength 1.25 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F563 | `--steps 92447 92463 92495 92559 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F564 | `--steps 92447 92463 92495 92559 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F565 | `--steps 92447 92463 92495 92559 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F566 | `--steps 92451 92472 92513 92545 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F567 | `--steps 92451 92472 92513 92545 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F568 | `--steps 92451 92472 92513 92545 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F569 | `--steps 92451 92472 92513 92595 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F570 | `--steps 92451 92472 92513 92595 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F571 | `--steps 92451 92472 92513 92595 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F572 | `--steps 92472 92513 92595 92659 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F573 | `--steps 92472 92513 92595 92659 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F574 | `--steps 92472 92513 92595 92659 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F575 | `--steps 92472 92513 92595 92758 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F576 | `--steps 92472 92513 92595 92758 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F577 | `--steps 92472 92513 92595 92758 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F578 | `--steps 92517 92521 92529 92545 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F579 | `--steps 92517 92521 92529 92545 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F580 | `--steps 92517 92521 92529 92545 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F581 | `--steps 92559 92687 92943 93185 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F582 | `--steps 92559 92687 92943 93185 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F583 | `--steps 92559 92687 92943 93185 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F584 | `--steps 92559 92815 93071 93327 --qk 1.48 --log-scale 16384 .20 1 --sources book --conditions 4k 16k full --batch-tokens 16384` |
| F585 | `--steps 92559 92815 93071 93327 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F586 | `--steps 92559 92815 93071 93327 --qk 1.48 --log-scale 16384 .20 1 --sources code --conditions 4k 16k full --batch-tokens 16384` |
| F587 | `--steps 92603 92611 92627 92659 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F588 | `--steps 92603 92611 92627 92659 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F589 | `--steps 92603 92611 92627 92659 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F590 | `--token-losses` |
| F591 | `--token-losses --conditions 4k full --sources book code agent` |
| F592 | `--token-losses --conditions 4k full --sources book code agent --batch-tokens 32768` |
| F593 | `--updates 128 --intact-plan slots-d768-u128-a.npz e865366848e0521e2c86aa969a37344c69c9d38b0006a47cd81f3c7242c36b53 --intact-source natural-s171-2048-b.npz b75b3a286f41ff743b01eb3da84944a8ade431617c70041fa41fccb8761b9834` |
| F594 | `--updates 128 --long-weight 4 --long-pool-min 262144` |
| F595 | `--updates 128 --max-pairs 1024` |
| F596 | `--updates 256 --at-update 32 --at-update 128` |
| F597 | `--wandb-mode offline --mesh 4 4 --phase 65k --direct-from-4k --long-weight 16 --attention growing --resume-control --at-update 20 --at-update 41 --at-update 82 --at-update 164 --updates 327` |
| F598 | `--wandb-mode offline --phase 65k --direct-from-4k --long-weight 16 --attention growing --resume-control --at-update 21 --at-update 42 --at-update 83 --updates 166` |
| F599 | `--wandb-mode offline --phase 65k --direct-from-4k --long-weight 16 --attention growing --resume-control --at-update 21 --at-update 42 --at-update 85 --updates 170` |

## Training artifacts

| ID | RUN |
| --- | --- |
| K01 | `cg169-d1024-16k-x1-256-f6559370` |
| K02 | `cg169-d1024-16k-x16-256-f49dfb37` |
| K03 | `cg169-d1024-16k-x16-256-growing-20bde503` |
| K04 | `cg169-d1024-16k-x4-256-951ae02a` |
| K05 | `cg169-d1024-262k-x16-254-direct65-inherit-fc00ac45` |
| K06 | `cg169-d1024-262k-x16-254-growing-a6a97892` |
| K07 | `cg169-d1024-262k-x16-32-matched65u32-inherit-dcb7813a` |
| K08 | `cg169-d1024-262k-x16-64-direct65-inherit-chunks65k-82502152` |
| K09 | `cg169-d1024-262k-x16-64-direct65-inherit-pool262144-13143d37` |
| K10 | `cg169-d1024-262k-x16-64-growing-lr4-fb20a7f7` |
| K11 | `cg169-d1024-262k-x4-254-7e088017` |
| K12 | `cg169-d1024-65k-x1-1024-from128-dd50aa45` |
| K13 | `cg169-d1024-65k-x1-128-de778bdb` |
| K14 | `cg169-d1024-65k-x16-1024-bda4cc68` |
| K15 | `cg169-d1024-65k-x16-1024-direct4k-growing-from768-9b88341f` |
| K16 | `cg169-d1024-65k-x16-1024-growing-5abc5475` |
| K17 | `cg169-d1024-65k-x16-1024-growing-from128-0c8289fc` |
| K18 | `cg169-d1024-65k-x16-128-direct4k-growing-cap1p35-n2cp1-967d3c38` |
| K19 | `cg169-d1024-65k-x16-128-direct4k-growing-frozenqb-d1c8cc99` |
| K20 | `cg169-d1024-65k-x16-128-direct4k-growing-gattn2-09097dc9` |
| K21 | `cg169-d1024-65k-x16-128-direct4k-growing-gattn4-981f2b40` |
| K22 | `cg169-d1024-65k-x16-128-direct4k-growing-kv1to2-87583140` |
| K23 | `cg169-d1024-65k-x16-128-direct4k-growing-n2cp1-2dea36e3` |
| K24 | `cg169-d1024-65k-x16-128-direct4k-growing-relabelswap-20dfc3d0` |
| K25 | `cg169-d1024-65k-x16-128-direct4k-growing-relabelweight-b9e40ecf` |
| K26 | `cg169-d1024-65k-x16-128-growing-98f75f67` |
| K27 | `cg169-d1024-65k-x16-1429-from1024-9b5263c5` |
| K28 | `cg169-d1024-65k-x16-1429-growing-from1024-444c3823` |
| K29 | `cg169-d1024-65k-x16-1429-growing-from1024-79fa758e` |
| K30 | `cg169-d1024-65k-x16-256-direct4k-growing-cool32-from128-fb8f3edf` |
| K31 | `cg169-d1024-65k-x16-256-direct4k-growing-long-first-from128-aa2dcf63` |
| K32 | `cg169-d1024-65k-x16-256-direct4k-growing-short-first-from128-d6979709` |
| K33 | `cg169-d1024-65k-x16-384-direct4k-anchored-6f26ec80` |
| K34 | `cg169-d1024-65k-x16-384-direct4k-growing-283eb797` |
| K35 | `cg169-d1024-65k-x16-384-direct4k-growing-566a3a62` |
| K36 | `cg169-d1024-65k-x16-512-direct4k-growing-kv1to2-from128-172282fd` |
| K37 | `cg169-d1024-65k-x16-512-p256-growing-319fb8f5` |
| K38 | `cg169-d1024-65k-x16-640-p128-growing-693ae728` |
| K39 | `cg169-d1024-65k-x16-682-direct4k-growing-matched-from512-547a8914` |
| K40 | `cg169-d1024-65k-x16-768-direct4k-growing-c986e1cf` |
| K41 | `cg169-d1024-65k-x16-768-direct4k-growing-cool64-from512-34d9c64f` |
| K42 | `cg169-d1024-65k-x16-85-direct262u32-growing-cdd85e3e` |
| K43 | `cg169-d1024-65k-x32-384-direct4k-growing-c91d6455` |
| K44 | `cg169-d1024-65k-x4-1024-4c4963ec` |
| K45 | `cg169-d1024-65k-x4-1024-early-from128-0e73abfd` |
| K46 | `cg169-d1024-65k-x4-1024-from128-024c8e0d` |
| K47 | `cg169-d1024-65k-x4-1024-growing-5c6482fa` |
| K48 | `cg169-d1024-65k-x4-128-54fd1d59` |
| K49 | `cg169-d1024-65k-x4-128-early-8e15024e` |
| K50 | `cg169-d1024-65k-x4-1429-from1024-07280659` |
| K51 | `cg169-d1024-65k-x4-1429-from1024-84038fb2` |
| K52 | `cg169-d1024-65k-x4-1429-growing-from1024-618e7204` |
| K53 | `cg169-d1024-65k-x4-384-direct4k-growing-593fc808` |
| K54 | `cg169-d1024-65k-x4-512-p256-202ed4a0` |
| K55 | `cg169-d1024-65k-x4-768-direct4k-a6b153fd` |
| K56 | `cg169-d1024-65k-x8-384-direct4k-growing-0b945e4e` |
| K57 | `cg169-d1024-65k-x8-384-direct4k-growing-aa13be90` |
| K58 | `cg169-d1024-65k-x8-384-direct4k-growing-e143041f` |
| K59 | `cg169-d1536-16k-x1-256-n4cp1-186af3c0` |
| K60 | `cg169-d1536-16k-x16-256-n4cp1-25f40583` |
| K61 | `cg169-d1536-262k-x16-128-direct65-inherit-chunks65k-dff1d52d` |
| K62 | `cg169-d1536-262k-x16-32-matched65u32-inherit-6a7232e0` |
| K63 | `cg169-d1536-262k-x16-64-direct65-inherit-pool262144-cfb37f0f` |
| K64 | `cg169-d1536-262k-x16-64-matched65u64-inherit-7a60cf02` |
| K65 | `cg169-d1536-262k-x16-754-direct65-inherit-18aeecf6` |
| K66 | `cg169-d1536-262k-x16-754-growing-8b776e41` |
| K67 | `cg169-d1536-262k-x4-754-6d8e74c6` |
| K68 | `cg169-d1536-65k-x16-1024-n4cp1-from128-4e41a03b` |
| K69 | `cg169-d1536-65k-x16-128-n4cp1-bf01be3f` |
| K70 | `cg169-d1536-65k-x16-1991-direct4k-growing-n4cp4-matched-from1664-36cfc5ce` |
| K71 | `cg169-d1536-65k-x16-2560-direct4k-growing-n4cp4-from768-28e69004` |
| K72 | `cg169-d1536-65k-x16-512-growing-n4cp4-3939bd67` |
| K73 | `cg169-d1536-65k-x16-512-n4cp4-7ad5d3af` |
| K74 | `cg169-d1536-65k-x16-768-direct4k-growing-n4cp4-0ac666d2` |
| K75 | `cg169-d1536-65k-x16-768-direct4k-growing-n4cp4-cool64-from512-ba9e81e4` |
| K76 | `cg169-d1536-65k-x32-1024-direct4k-growing-n4cp4-30edcb34` |
| K77 | `cg169-d1536-65k-x4-1024-direct4k-growing-n4cp4-286a4a74` |
| K78 | `cg169-d1536-65k-x4-1024-n4cp1-from128-21875b89` |
| K79 | `cg169-d1536-65k-x4-128-n4cp1-4cd795a8` |
| K80 | `cg169-d1536-65k-x4-512-growing-n4cp4-6c1067e3` |
| K81 | `cg169-d1536-65k-x4-512-n4cp4-3b448820` |
| K82 | `cg169-d1536-65k-x8-1024-direct4k-growing-n4cp4-6b7ba32f` |
| K83 | `cg169-d2048-16k-x1-256-gb200-4b5203ca` |
| K84 | `cg169-d2048-16k-x16-2048-growing-gb200-990270aa` |
| K85 | `cg169-d2048-16k-x16-256-gb200-e20d4b0d` |
| K86 | `cg169-d2048-16k-x4-2048-gb200-486cb765` |
| K87 | `cg169-d2048-262k-x16-128-s224884-inherit-gb200-from32-74b57db0` |
| K88 | `cg169-d2048-262k-x16-256-s224884-inherit-lr0p25-gb200-b135d21a` |
| K89 | `cg169-d2048-262k-x16-32-s224884-growing-gb200-869f8c8e` |
| K90 | `cg169-d2048-262k-x16-32-s224884-inherit-gb200-e06c562e` |
| K91 | `cg169-d2048-262k-x4-32-s224884-gb200-cd10bd4f` |
| K92 | `cg169-d2048-65k-x16-2048-direct4k-growing-gb200-b696bd7f` |
| K93 | `cg169-d2048-65k-x16-2048-direct4k-growing-gb200-cool192-from1850-b7c950f1` |
| K94 | `cg169-d2048-65k-x16-2048-p2048-growing-gb200-from512-6cf90148` |
| K95 | `cg169-d2048-65k-x16-4096-direct4k-growing-gb200-from2048-8d8ebbf4` |
| K96 | `cg169-d2048-65k-x16-512-p2048-gb200-13e81c70` |
| K97 | `cg169-d2048-65k-x16-512-p2048-growing-gb200-629d81bb` |
| K98 | `cg169-d2048-65k-x16-6144-direct4k-growing-gb200-from4096-d3b77102` |
| K99 | `cg169-d2048-65k-x4-128-p2048-lr0p31648-gb200-e1b29a07` |
| K100 | `cg169-d2048-65k-x4-2048-direct4k-growing-gb200-a8f693b2` |
| K101 | `cg169-d2048-65k-x4-2048-p2048-gb200-from512-76afebe7` |
| K102 | `cg169-d2048-65k-x4-512-p2048-gb200-3a5e25c1` |
| K103 | `cg169-d2048-65k-x4-512-p2048-growing-gb200-bfcdf408` |
| K104 | `cg169-d2048-65k-x8-2048-direct4k-growing-gb200-8008b133` |
| K105 | `cg169-d512-16k-x1-256-f6559370` |
| K106 | `cg169-d512-16k-x16-256-distant16-3da4ce0c` |
| K107 | `cg169-d512-16k-x16-256-distant4-81f5ab19` |
| K108 | `cg169-d512-16k-x16-256-f49dfb37` |
| K109 | `cg169-d512-16k-x16-256-growing-20bde503` |
| K110 | `cg169-d512-16k-x16-256-growing-54b8d883` |
| K111 | `cg169-d512-16k-x16-256-lr2-31bbe88a` |
| K112 | `cg169-d512-16k-x16-256-replay0p02-3697b212` |
| K113 | `cg169-d512-16k-x4-1153-from256-4824810c` |
| K114 | `cg169-d512-16k-x4-256-50ec29f7` |
| K115 | `cg169-d512-16k-x4-256-951ae02a` |
| K116 | `cg169-d512-16k-x4-256-growing-e2ea021b` |
| K117 | `cg169-d512-16k-x4-256-growing-e47430a8` |
| K118 | `cg169-d512-16k-x4-256-growing-lr0p75-aa6905db` |
| K119 | `cg169-d512-16k-x64-256-9bdbc3d5` |
| K120 | `cg169-d512-262k-x16-33-growing-73bb272f` |
| K121 | `cg169-d512-262k-x4-33-2ebd5969` |
| K122 | `cg169-d512-65k-x1-128-de778bdb` |
| K123 | `cg169-d512-65k-x16-128-0f9db6a4` |
| K124 | `cg169-d512-65k-x16-128-growing-98f75f67` |
| K125 | `cg169-d512-65k-x4-128-54fd1d59` |
| K126 | `cg169-d512-65k-x4-184-p1153-a5c2447e` |
| K127 | `cg169-d512-65k-x4-184-p1153-growing-ed0cdeae` |
| K128 | `cg169-d512-65k-x64-128-98bff48f` |
| K129 | `cg169-d768-16k-x1-256-f6559370` |
| K130 | `cg169-d768-16k-x16-256-f49dfb37` |
| K131 | `cg169-d768-16k-x16-256-growing-20bde503` |
| K132 | `cg169-d768-16k-x4-256-951ae02a` |
| K133 | `cg169-d768-16k-x4-256-growing-e47430a8` |
| K134 | `cg169-d768-262k-x16-32-matched65u32-inherit-3c4539a5` |
| K135 | `cg169-d768-262k-x16-64-direct65-inherit-chunks65k-9506cf60` |
| K136 | `cg169-d768-262k-x16-95-direct65-inherit-f5196a23` |
| K137 | `cg169-d768-262k-x16-95-growing-0beff900` |
| K138 | `cg169-d768-262k-x4-95-73a1bcf6` |
| K139 | `cg169-d768-65k-x1-128-de778bdb` |
| K140 | `cg169-d768-65k-x1-384-from128-77837f35` |
| K141 | `cg169-d768-65k-x16-128-direct4k-growing-cap1p35-8116130b` |
| K142 | `cg169-d768-65k-x16-128-direct4k-growing-cap1p5-e0c21905` |
| K143 | `cg169-d768-65k-x16-128-direct4k-growing-choicerestricted-0780f186` |
| K144 | `cg169-d768-65k-x16-128-direct4k-growing-choiceunrestricted-e2edaee2` |
| K145 | `cg169-d768-65k-x16-128-direct4k-growing-cool16-from64-1f69d044` |
| K146 | `cg169-d768-65k-x16-128-direct4k-growing-distilladaptive-20e2160e` |
| K147 | `cg169-d768-65k-x16-128-direct4k-growing-distillce-cdd66793` |
| K148 | `cg169-d768-65k-x16-128-direct4k-growing-distillconstant-a2c14c33` |
| K149 | `cg169-d768-65k-x16-128-direct4k-growing-frozenqb-9a2b82ff` |
| K150 | `cg169-d768-65k-x16-128-direct4k-growing-gattn0p5-8491d2ae` |
| K151 | `cg169-d768-65k-x16-128-direct4k-growing-gattn2-d3246fa6` |
| K152 | `cg169-d768-65k-x16-128-direct4k-growing-gattn4-064fdf3e` |
| K153 | `cg169-d768-65k-x16-128-direct4k-growing-hgradaligned-c5306fcc` |
| K154 | `cg169-d768-65k-x16-128-direct4k-growing-hgradrotated-95db044c` |
| K155 | `cg169-d768-65k-x16-128-direct4k-growing-qgate0p1-96f01e9b` |
| K156 | `cg169-d768-65k-x16-128-direct4k-growing-qgatem0p1-8c36539e` |
| K157 | `cg169-d768-65k-x16-128-direct4k-growing-relabelswap-e688949b` |
| K158 | `cg169-d768-65k-x16-128-direct4k-growing-relabelweight-75a69cd1` |
| K159 | `cg169-d768-65k-x16-128-growing-98f75f67` |
| K160 | `cg169-d768-65k-x16-128-growing-intact-08130c98` |
| K161 | `cg169-d768-65k-x16-128-growing-natural-3f0d7bcc` |
| K162 | `cg169-d768-65k-x16-128-growing-row-9012cd0f` |
| K163 | `cg169-d768-65k-x16-256-direct4k-anchored-fff6175f` |
| K164 | `cg169-d768-65k-x16-256-direct4k-growing-5c9011ed` |
| K165 | `cg169-d768-65k-x16-256-direct4k-growing-7bdfe500` |
| K166 | `cg169-d768-65k-x16-256-direct4k-growing-adam0p25-1a63a3ba` |
| K167 | `cg169-d768-65k-x16-256-direct4k-growing-bank0p25-8091303d` |
| K168 | `cg169-d768-65k-x16-256-direct4k-growing-bank0p25-adam0p25-9bca3e0c` |
| K169 | `cg169-d768-65k-x16-256-direct4k-growing-gattn2-from128-7e564366` |
| K170 | `cg169-d768-65k-x16-256-direct4k-growing-gattn4-from128-675b5ed0` |
| K171 | `cg169-d768-65k-x16-256-direct4k-growing-long-first-from128-0cd9a842` |
| K172 | `cg169-d768-65k-x16-256-direct4k-growing-lr0p25-28c3d59c` |
| K173 | `cg169-d768-65k-x16-256-direct4k-growing-short-first-from128-2ce41459` |
| K174 | `cg169-d768-65k-x16-384-76c8b9cb` |
| K175 | `cg169-d768-65k-x16-384-growing-from128-adf862dd` |
| K176 | `cg169-d768-65k-x16-422-direct4k-growing-matched-from256-4b70e260` |
| K177 | `cg169-d768-65k-x16-512-p256-growing-069beaa2` |
| K178 | `cg169-d768-65k-x16-534-from384-6a03547f` |
| K179 | `cg169-d768-65k-x16-534-growing-from384-4186e0ed` |
| K180 | `cg169-d768-65k-x16-640-p128-growing-f819934c` |
| K181 | `cg169-d768-65k-x16-768-direct4k-growing-cool64-from512-177bf895` |
| K182 | `cg169-d768-65k-x16-768-direct4k-growing-f72c2318` |
| K183 | `cg169-d768-65k-x16-83-direct262u32-growing-622265fb` |
| K184 | `cg169-d768-65k-x32-256-direct4k-growing-fc77569f` |
| K185 | `cg169-d768-65k-x4-128-54fd1d59` |
| K186 | `cg169-d768-65k-x4-128-early-8e15024e` |
| K187 | `cg169-d768-65k-x4-128-growing-d1f511ff` |
| K188 | `cg169-d768-65k-x4-128-growing-pool262144-16679cbc` |
| K189 | `cg169-d768-65k-x4-128-growing-prefix4-86555cc4` |
| K190 | `cg169-d768-65k-x4-128-growing-row-6c5eb72b` |
| K191 | `cg169-d768-65k-x4-128-growing-tail3-f2831894` |
| K192 | `cg169-d768-65k-x4-256-direct4k-growing-51b941fa` |
| K193 | `cg169-d768-65k-x4-384-bd2fc568` |
| K194 | `cg169-d768-65k-x4-384-from128-82189c0f` |
| K195 | `cg169-d768-65k-x4-384-growing-7e3fe02f` |
| K196 | `cg169-d768-65k-x4-384-growing-from128-5e1ee3ab` |
| K197 | `cg169-d768-65k-x4-512-p256-3971053a` |
| K198 | `cg169-d768-65k-x4-534-from384-91165031` |
| K199 | `cg169-d768-65k-x4-534-growing-from384-59d2cffa` |
| K200 | `cg169-d768-65k-x4-768-direct4k-ea09aa31` |
| K201 | `cg169-d768-65k-x8-256-direct4k-growing-56414960` |
| K202 | `cg169-d768-65k-x8-256-direct4k-growing-a67c0350` |
| K203 | `cg169-d768-65k-x8-256-direct4k-growing-d08783fd` |
| K204 | `mochiko-d1024-ctx4k` |

## Training attempts

| Job | Snapshot | Profile | Workers | Size | Flags | Artifact | State |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cg169-tr1024-16-x1-a | train2 | R06 | 4×8 H100, CP1 | d1024 | F120 | K01 | succeeded |
| cg169-tr1024-16-x16-a | train2 | R06 | 4×8 H100, CP1 | d1024 | F125 | K02 | succeeded |
| cg169-tr1024-16-x16-grow-a | train7 | R06 | 4×8 H100, CP1 | d1024 | F128 | K03 | succeeded |
| cg169-tr1024-16-x4-a | train7 | R06 | 4×8 H100, CP1 | d1024 | F134 | K04 | succeeded |
| cg169-tr1024-262-x16-direct65-chunks65k-to64-a | train55 | R06 | 2×8 H100, CP8 | d1024 | F153 | K08 | succeeded |
| cg169-tr1024-262-x16-direct65-inherit-focus-a | train70 | R06 | 2×8 H100, CP8 | d1024 | F158 | – | running |
| cg169-tr1024-262-x16-direct65-inherit-half-a | train70 | R06 | 2×8 H100, CP8 | d1024 | F157 | – | running |
| cg169-tr1024-262-x16-direct65-inherit-pool262144-a | train64 | R04 | 2×8 H100, CP8 | d1024 | F156 | K09 | succeeded |
| cg169-tr1024-262-x16-direct65-inherit-to254-a | train53 | R06 | 2×8 H100, CP8 | d1024 | F142 | K05 | succeeded |
| cg169-tr1024-262-x16-grow-lr4-to64-a | train27 | R06 | 2×8 H100, CP8 | d1024 | F154 | K10 | succeeded |
| cg169-tr1024-262-x16-grow-to254-a | train27 | R06 | 2×8 H100, CP8 | d1024 | F143 | K06 | succeeded |
| cg169-tr1024-262-x16-matched65u32-inherit-a | train61 | R03 | 2×8 H100, CP8 | d1024 | F146 | K07 | succeeded |
| cg169-tr1024-262-x4-to254-a | train27 | R06 | 2×8 H100, CP8 | d1024 | F144 | K11 | succeeded |
| cg169-tr1024-65-x1-a | train4 | R06 | 1×8 H100, CP1 | d1024 | F188 | K13 | succeeded |
| cg169-tr1024-65-x1-to1024-a | train8 | R14 | 1×8 H100, CP1 | d1024 | F176 | K12 | succeeded |
| cg169-tr1024-65-x16-anchored-direct-odds-a | train52 | R03 | 1×8 H100, CP1 | d1024 | F257 | K33 | succeeded |
| cg169-tr1024-65-x16-cool32-direct-a | train46 | R06 | 1×8 H100, CP1 | d1024 | F296 | K30 | succeeded |
| cg169-tr1024-65-x16-cool64-direct-a | train45 | R06 | 1×8 H100, CP1 | d1024 | F297 | K41 | succeeded |
| cg169-tr1024-65-x16-grow-a | train4 | R06 | 1×8 H100, CP1 | d1024 | F190 | K26 | succeeded |
| cg169-tr1024-65-x16-grow-direct-cap1p15-n2cp1-to128-b | train34 | R10 | 2×8 H100, CP1 | d1024 | F186 | K23 | succeeded |
| cg169-tr1024-65-x16-grow-direct-cap1p35-n2cp1-to128-a | train32 | R06 | 2×8 H100, CP1 | d1024 | F201 | – | killed |
| cg169-tr1024-65-x16-grow-direct-cap1p35-n2cp1-to128-b | train34 | R10 | 2×8 H100, CP1 | d1024 | F187 | K18 | succeeded |
| cg169-tr1024-65-x16-grow-direct-cap1p35-to128-a | train32 | R06 | 1×8 H100, CP1 | d1024 | F200 | – | failed |
| cg169-tr1024-65-x16-grow-direct-frozenqb-to128-a | train29 | R06 | 1×8 H100, CP1 | d1024 | F213 | K19 | succeeded |
| cg169-tr1024-65-x16-grow-direct-gattn2-to128-a | train35 | R06 | 1×8 H100, CP1 | d1024 | F204 | K20 | succeeded |
| cg169-tr1024-65-x16-grow-direct-gattn4-to128-a | train35 | R06 | 1×8 H100, CP1 | d1024 | F205 | K21 | succeeded |
| cg169-tr1024-65-x16-grow-direct-kv-to128-a | train33 | R06 | 1×8 H100, CP1 | d1024 | F199 | K22 | succeeded |
| cg169-tr1024-65-x16-grow-direct-kv-to512-a | train33 | R06 | 1×8 H100, CP1 | d1024 | F272 | K36 | succeeded |
| cg169-tr1024-65-x16-grow-direct-relabelswap-to128-a | train38 | R06 | 1×8 H100, CP1 | d1024 | F210 | K24 | succeeded |
| cg169-tr1024-65-x16-grow-direct-relabelweight-to128-a | train38 | R06 | 1×8 H100, CP1 | d1024 | F212 | K25 | succeeded |
| cg169-tr1024-65-x16-grow-direct-s65537-a | train49 | R03 | 1×8 H100, CP1 | d1024 | F258 | K35 | succeeded |
| cg169-tr1024-65-x16-grow-direct-s65538-a | train49 | R03 | 1×8 H100, CP1 | d1024 | F259 | K34 | succeeded |
| cg169-tr1024-65-x16-grow-direct-to1024-a | train47 | R06 | 1×8 H100, CP1 | d1024 | F170 | K15 | succeeded |
| cg169-tr1024-65-x16-grow-direct-to768-a | train23 | R06 | 1×8 H100, CP1 | d1024 | F295 | K40 | succeeded |
| cg169-tr1024-65-x16-grow-long-first-u128-256-a | train50 | R03 | 1×8 H100, CP1 | d1024 | F299 | K31 | succeeded |
| cg169-tr1024-65-x16-grow-matched-a | train57 | R03 | 1×8 H100, CP1 | d1024 | F599 | K39 | succeeded |
| cg169-tr1024-65-x16-grow-p256-to512-a | train22 | R06 | 1×8 H100, CP1 | d1024 | F279 | K37 | succeeded |
| cg169-tr1024-65-x16-grow-parent128-to640-a | train26 | R06 | 1×8 H100, CP1 | d1024 | F293 | K38 | succeeded |
| cg169-tr1024-65-x16-grow-seed169-to1024-a | train17 | R06 | 1×8 H100, CP1 | d1024 | F172 | K16 | succeeded |
| cg169-tr1024-65-x16-grow-seed169-to1429-a | train22 | R06 | 1×8 H100, CP1 | d1024 | F228 | K29 | succeeded |
| cg169-tr1024-65-x16-grow-short-first-u128-256-a | train50 | R03 | 1×8 H100, CP1 | d1024 | F300 | K32 | succeeded |
| cg169-tr1024-65-x16-grow-to1024-a | train8 | R14 | 1×8 H100, CP1 | d1024 | F177 | K17 | succeeded |
| cg169-tr1024-65-x16-grow-to1429-a | train22 | R06 | 1×8 H100, CP1 | d1024 | F231 | K28 | succeeded |
| cg169-tr1024-65-x16-reverse32-a | train69 | R03 | 1×8 H100, CP1 | d1024 | F305 | K42 | succeeded |
| cg169-tr1024-65-x16-std-to1024-a | train10 | R06 | 1×8 H100, CP1 | d1024 | F171 | K14 | succeeded |
| cg169-tr1024-65-x16-to1429-a | train22 | R06 | 1×8 H100, CP1 | d1024 | F227 | K27 | succeeded |
| cg169-tr1024-65-x32-grow-direct-odds-up-a | train47 | R03 | 1×8 H100, CP1 | d1024 | F260 | K43 | succeeded |
| cg169-tr1024-65-x4-a | train7 | R06 | 1×8 H100, CP1 | d1024 | F215 | K48 | succeeded |
| cg169-tr1024-65-x4-direct-to768-a | train23 | R06 | 1×8 H100, CP1 | d1024 | F303 | K55 | succeeded |
| cg169-tr1024-65-x4-early-a | train13 | R06 | 1×8 H100, CP1 | d1024 | F217 | K49 | succeeded |
| cg169-tr1024-65-x4-early-to1024-a | train14 | R06 | 1×8 H100, CP1 | d1024 | F173 | K45 | succeeded |
| cg169-tr1024-65-x4-grow-direct-odds-a | train47 | R03 | 1×8 H100, CP1 | d1024 | F263 | K53 | succeeded |
| cg169-tr1024-65-x4-grow-to1024-a | train10 | R06 | 1×8 H100, CP1 | d1024 | F174 | K47 | succeeded |
| cg169-tr1024-65-x4-grow-to1429-a | train22 | R06 | 1×8 H100, CP1 | d1024 | F229 | K52 | succeeded |
| cg169-tr1024-65-x4-p256-to512-a | train22 | R06 | 1×8 H100, CP1 | d1024 | F285 | K54 | succeeded |
| cg169-tr1024-65-x4-seed169-to1024-a | train17 | R06 | 1×8 H100, CP1 | d1024 | F175 | K44 | succeeded |
| cg169-tr1024-65-x4-seed169-to1429-a | train22 | R06 | 1×8 H100, CP1 | d1024 | F230 | K51 | succeeded |
| cg169-tr1024-65-x4-to1024-a | train8 | R14 | 1×8 H100, CP1 | d1024 | F179 | K46 | succeeded |
| cg169-tr1024-65-x4-to1429-a | train22 | R06 | 1×8 H100, CP1 | d1024 | F232 | K50 | succeeded |
| cg169-tr1024-65-x8-grow-direct-odds-a | train47 | R03 | 1×8 H100, CP1 | d1024 | F264 | K56 | succeeded |
| cg169-tr1024-65-x8-grow-direct-s65537-a | train49 | R03 | 1×8 H100, CP1 | d1024 | F265 | K58 | succeeded |
| cg169-tr1024-65-x8-grow-direct-s65538-a | train49 | R03 | 1×8 H100, CP1 | d1024 | F266 | K57 | succeeded |
| cg169-tr1536-16-x1-a | train2 | R06 | 8×8 H100, CP1 | d1536 | F120 | – | killed |
| cg169-tr1536-16-x1-b | train2 | R10 | 8×8 H100, CP1 | d1536 | F120 | – | killed |
| cg169-tr1536-16-x1-block-a | train7 | R11 | 4×8 H100, CP1 | d1536 | F118 | K59 | succeeded |
| cg169-tr1536-16-x1-c | train6 | R10 | 4×8 H100, CP1 | d1536 | F123 | – | killed |
| cg169-tr1536-16-x1-cp4-a | train7 | R10 | 4×8 H100, CP4 | d1536 | F124 | – | killed |
| cg169-tr1536-16-x1-d | train6 | R09 | 4×8 H100, CP1 | d1536 | F123 | – | killed |
| cg169-tr1536-16-x1-gb-a | train7 | R43 | 8×4 GB200, CP1 | d1536 | F122 | – | killed |
| cg169-tr1536-16-x16-block-a | train7 | R11 | 4×8 H100, CP1 | d1536 | F119 | K60 | succeeded |
| cg169-tr1536-16-x16-gb-a | train7 | R43 | 8×4 GB200, CP1 | d1536 | F127 | – | killed |
| cg169-tr1536-262-x16-direct65-chunks65k-to128-a | train60 | R14 | 4×8 H100, CP4 | d1536 | F140 | K61 | succeeded |
| cg169-tr1536-262-x16-direct65-inherit-pool262144-a | train64 | R04 | 4×8 H100, CP4 | d1536 | F156 | K63 | succeeded |
| cg169-tr1536-262-x16-direct65-inherit-to754-a | train53 | R14 | 4×8 H100, CP4 | d1536 | F161 | K65 | succeeded |
| cg169-tr1536-262-x16-grow-to754-a | train27 | R06 | 4×8 H100, CP4 | d1536 | F160 | K66 | succeeded |
| cg169-tr1536-262-x16-matched65u32-inherit-a | train61 | R03 | 4×8 H100, CP4 | d1536 | F146 | K62 | succeeded |
| cg169-tr1536-262-x16-matched65u64-inherit-a | train61 | R03 | 4×8 H100, CP4 | d1536 | F155 | K64 | succeeded |
| cg169-tr1536-262-x4-to754-a | train27 | R06 | 4×8 H100, CP4 | d1536 | F162 | K67 | succeeded |
| cg169-tr1536-65-x16-cool64-direct-a | train45 | R06 | 4×8 H100, CP4 | d1536 | F302 | K75 | succeeded |
| cg169-tr1536-65-x16-grow-cp2-a | train17 | R11 | 4×8 H100, CP2 | d1536 | F280 | – | killed |
| cg169-tr1536-65-x16-grow-cp4-a | train38 | R06 | 4×8 H100, CP4 | d1536 | F282 | K72 | succeeded |
| cg169-tr1536-65-x16-grow-dense-gb-a | train20 | R43 | 4×4 GB200, CP1 | d1536 | F278 | – | killed |
| cg169-tr1536-65-x16-grow-diag-gb-a | train18 | R43 | 4×4 GB200, CP1 | d1536 | F277 | – | killed |
| cg169-tr1536-65-x16-grow-direct-cp4-a | train38 | R06 | 4×8 H100, CP4 | d1536 | F301 | K74 | succeeded |
| cg169-tr1536-65-x16-grow-direct-s65537-a | train49 | R12 | 4×8 H100, CP4 | d1536 | F294 | – | running |
| cg169-tr1536-65-x16-grow-direct-to2560-cp4-a | train47 | R13 | 4×8 H100, CP4 | d1536 | F255 | K71 | succeeded |
| cg169-tr1536-65-x16-grow-matched-a | train57 | R12 | 4×8 H100, CP4 | d1536 | F597 | K70 | succeeded |
| cg169-tr1536-65-x16-grow-n1-gb-a | train15 | R43 | 2×4 GB200, CP1 | d1536 | F275 | – | killed |
| cg169-tr1536-65-x16-grow-n2-gb-a | train15 | R43 | 4×4 GB200, CP1 | d1536 | F276 | – | killed |
| cg169-tr1536-65-x16-grow-nolt-cp1-a | train15 | R08 | 4×8 H100, CP1 | d1536 | F180 | – | killed |
| cg169-tr1536-65-x16-grow-serial-cp1-b | train15 | R42 | 4×8 H100, CP1 | d1536 | F182 | – | killed |
| cg169-tr1536-65-x16-grow-serial-cp1-c | train15 | R07 | 4×8 H100, CP1 | d1536 | F181 | – | killed |
| cg169-tr1536-65-x16-grow-serial-cp1-n1-a | train15 | R07 | 1×8 H100, CP1 | d1536 | F183 | – | killed |
| cg169-tr1536-65-x16-grow-sync-cp1-a | train15 | R11 | 4×8 H100, CP1 | d1536 | F184 | – | killed |
| cg169-tr1536-65-x16-std-cp1-a | train15 | R11 | 4×8 H100, CP1 | d1536 | F214 | K69 | succeeded |
| cg169-tr1536-65-x16-std-cp4-a | train38 | R06 | 4×8 H100, CP4 | d1536 | F281 | K73 | succeeded |
| cg169-tr1536-65-x16-to1024-sync-cp1-a | train15 | R11 | 4×8 H100, CP1 | d1536 | F178 | K68 | succeeded |
| cg169-tr1536-65-x32-grow-direct-odds-up-a | train47 | R12 | 4×8 H100, CP4 | d1536 | F166 | K76 | succeeded |
| cg169-tr1536-65-x4-block-a | train7 | R11 | 4×8 H100, CP4 | d1536 | F215 | – | killed |
| cg169-tr1536-65-x4-cp1-a | train13 | R11 | 4×8 H100, CP1 | d1536 | F225 | – | killed |
| cg169-tr1536-65-x4-grow-cp4-a | train38 | R06 | 4×8 H100, CP4 | d1536 | F287 | K80 | succeeded |
| cg169-tr1536-65-x4-grow-direct-odds-a | train47 | R12 | 4×8 H100, CP4 | d1536 | F167 | K77 | succeeded |
| cg169-tr1536-65-x4-std-cp4-a | train38 | R06 | 4×8 H100, CP4 | d1536 | F286 | K81 | succeeded |
| cg169-tr1536-65-x4-sync-cp1-a | train15 | R11 | 4×8 H100, CP1 | d1536 | F185 | K79 | succeeded |
| cg169-tr1536-65-x4-to1024-sync-cp1-a | train15 | R11 | 4×8 H100, CP1 | d1536 | F169 | K78 | succeeded |
| cg169-tr1536-65-x8-grow-direct-odds-a | train47 | R12 | 4×8 H100, CP4 | d1536 | F168 | K82 | succeeded |
| cg169-tr2048-16-x1-gb-a | train7 | R43 | 16×4 GB200, CP1 | d2048 | F121 | K83 | succeeded |
| cg169-tr2048-16-x16-gb-a | train7 | R43 | 16×4 GB200, CP1 | d2048 | F126 | K85 | succeeded |
| cg169-tr2048-16-x16-grow-to2048-gb-a | train8 | R44 | 16×4 GB200, CP1 | d2048 | F116 | K84 | succeeded |
| cg169-tr2048-16-x4-to2048-gb-a | train8 | R44 | 16×4 GB200, CP1 | d2048 | F117 | K86 | succeeded |
| cg169-tr2048-262-x16-growing-to32-gb-a | train28 | R43 | 16×4 GB200, CP4 | d2048 | F147 | K89 | succeeded |
| cg169-tr2048-262-x16-inherit-quarter-to256-gb-a | train28 | R43 | 16×4 GB200, CP4 | d2048 | F145 | K88 | succeeded |
| cg169-tr2048-262-x16-inherit-to128-gb-a | train28 | R43 | 16×4 GB200, CP4 | d2048 | F141 | K87 | succeeded |
| cg169-tr2048-262-x16-inherit-to32-gb-a | train28 | R43 | 16×4 GB200, CP4 | d2048 | F148 | K90 | succeeded |
| cg169-tr2048-262-x4-standard-to32-gb-a | train28 | R43 | 16×4 GB200, CP4 | d2048 | F149 | K91 | succeeded |
| cg169-tr2048-65-x16-cool192-direct-gb-a | train45 | R43 | 16×4 GB200, CP1 | d2048 | F238 | K93 | succeeded |
| cg169-tr2048-65-x16-grow-direct-to2048-gb-a | train26 | R43 | 16×4 GB200, CP1 | d2048 | F237 | K92 | succeeded |
| cg169-tr2048-65-x16-grow-direct-to4096-gb-a | train26 | R43 | 16×4 GB200, CP1 | d2048 | F271 | K95 | succeeded |
| cg169-tr2048-65-x16-grow-direct-to6144-gb-a | train47 | R43 | 16×4 GB200, CP1 | d2048 | F292 | K98 | succeeded |
| cg169-tr2048-65-x16-grow-to2048-gb-a | train10 | R43 | 16×4 GB200, CP1 | d2048 | F239 | K94 | succeeded |
| cg169-tr2048-65-x16-grow-to512-gb-a | train10 | R43 | 16×4 GB200, CP1 | d2048 | F274 | K97 | succeeded |
| cg169-tr2048-65-x16-to512-gb-a | train10 | R43 | 16×4 GB200, CP1 | d2048 | F273 | K96 | succeeded |
| cg169-tr2048-65-x4-grow-direct-gb-odds-a | train47 | R45 | 16×4 GB200, CP1 | d2048 | F235 | – | running |
| cg169-tr2048-65-x4-grow-to512-gb-a | train10 | R43 | 16×4 GB200, CP1 | d2048 | F284 | K103 | succeeded |
| cg169-tr2048-65-x4-lr316-gb-a | train10 | R43 | 16×4 GB200, CP1 | d2048 | F216 | K99 | succeeded |
| cg169-tr2048-65-x4-to2048-gb-a | train10 | R43 | 16×4 GB200, CP1 | d2048 | F240 | K101 | succeeded |
| cg169-tr2048-65-x4-to512-gb-a | train10 | R43 | 16×4 GB200, CP1 | d2048 | F283 | K102 | succeeded |
| cg169-tr2048-65-x8-grow-direct-gb-odds-a | train47 | R43 | 16×4 GB200, CP1 | d2048 | F236 | K104 | succeeded |
| cg169-tr512-16-x1-a | train2 | R06 | 1×8 H100, CP1 | d512 | F120 | K105 | succeeded |
| cg169-tr512-16-x16-a | train2 | R06 | 1×8 H100, CP1 | d512 | F125 | K108 | succeeded |
| cg169-tr512-16-x16-agent-a | train7 | R06 | 1×8 H100, CP1 | d512 | F129 | K110 | succeeded |
| cg169-tr512-16-x16-dist16-a | train5 | R06 | 1×8 H100, CP1 | d512 | F130 | K106 | succeeded |
| cg169-tr512-16-x16-dist4-a | train5 | R06 | 1×8 H100, CP1 | d512 | F131 | K107 | succeeded |
| cg169-tr512-16-x16-grow-a | train4 | R06 | 1×8 H100, CP1 | d512 | F128 | K109 | succeeded |
| cg169-tr512-16-x16-lr2-a | train10 | R06 | 1×8 H100, CP1 | d512 | F132 | K111 | succeeded |
| cg169-tr512-16-x16-replay-a | train11 | R06 | 1×8 H100, CP1 | d512 | F133 | K112 | succeeded |
| cg169-tr512-16-x4-a | train4 | R06 | 1×8 H100, CP1 | d512 | F134 | K115 | succeeded |
| cg169-tr512-16-x4-grow-a | train17 | R06 | 1×8 H100, CP1 | d512 | F135 | K117 | succeeded |
| cg169-tr512-16-x4-grow-lr75-s169-a | train17 | R06 | 1×8 H100, CP1 | d512 | F136 | – | failed |
| cg169-tr512-16-x4-grow-s169-a | train17 | R06 | 1×8 H100, CP1 | d512 | F138 | K116 | succeeded |
| cg169-tr512-16-x4-std-s169-a | train17 | R06 | 1×8 H100, CP1 | d512 | F137 | K114 | succeeded |
| cg169-tr512-16-x4-to1153-a | train13 | R06 | 1×8 H100, CP1 | d512 | F115 | K113 | succeeded |
| cg169-tr512-16-x64-a | train4 | R06 | 1×8 H100, CP1 | d512 | F139 | K119 | succeeded |
| cg169-tr512-262-x16-grow-to33-a | train27 | R06 | 1×8 H100, CP4 | d512 | F150 | K120 | succeeded |
| cg169-tr512-262-x4-to33-a | train27 | R06 | 1×8 H100, CP4 | d512 | F151 | K121 | succeeded |
| cg169-tr512-65-x1-a | train2 | R06 | 1×8 H100, CP1 | d512 | F188 | K122 | succeeded |
| cg169-tr512-65-x16-a | train2 | R06 | 1×8 H100, CP1 | d512 | F189 | K123 | succeeded |
| cg169-tr512-65-x16-grow-a | train4 | R06 | 1×8 H100, CP1 | d512 | F190 | K124 | succeeded |
| cg169-tr512-65-x4-a | train4 | R06 | 1×8 H100, CP1 | d512 | F215 | K125 | succeeded |
| cg169-tr512-65-x4-full-a | train14 | R06 | 1×8 H100, CP1 | d512 | F233 | K126 | succeeded |
| cg169-tr512-65-x4-grow-full-a | train14 | R06 | 1×8 H100, CP1 | d512 | F234 | K127 | succeeded |
| cg169-tr512-65-x64-a | train4 | R06 | 1×8 H100, CP1 | d512 | F226 | K128 | succeeded |
| cg169-tr512-base-a | train1 | R02 | 1×8 H100, CP1 | d512 | F596 | – | failed |
| cg169-tr768-16-x1-a | train2 | R06 | 2×8 H100, CP1 | d768 | F120 | K129 | succeeded |
| cg169-tr768-16-x16-a | train2 | R06 | 2×8 H100, CP1 | d768 | F125 | K130 | succeeded |
| cg169-tr768-16-x16-grow-a | train7 | R06 | 2×8 H100, CP1 | d768 | F128 | K131 | succeeded |
| cg169-tr768-16-x4-a | train7 | R06 | 2×8 H100, CP1 | d768 | F134 | K132 | succeeded |
| cg169-tr768-16-x4-grow-a | train17 | R06 | 2×8 H100, CP1 | d768 | F135 | K133 | succeeded |
| cg169-tr768-262-x16-direct65-chunks65k-to64-a | train55 | R06 | 2×8 H100, CP8 | d768 | F152 | K135 | succeeded |
| cg169-tr768-262-x16-direct65-inherit-to95-a | train53 | R06 | 2×8 H100, CP8 | d768 | F163 | K136 | succeeded |
| cg169-tr768-262-x16-grow-to95-a | train27 | R06 | 2×8 H100, CP8 | d768 | F164 | K137 | succeeded |
| cg169-tr768-262-x16-matched65u32-inherit-a | train61 | R03 | 2×8 H100, CP8 | d768 | F146 | K134 | succeeded |
| cg169-tr768-262-x4-to95-a | train27 | R06 | 2×8 H100, CP8 | d768 | F165 | K138 | succeeded |
| cg169-tr768-65-x1-a | train4 | R06 | 1×8 H100, CP1 | d768 | F188 | K139 | succeeded |
| cg169-tr768-65-x1-to384-a | train8 | R06 | 1×8 H100, CP1 | d768 | F267 | K140 | succeeded |
| cg169-tr768-65-x16-anchored-direct-odds-a | train52 | R03 | 1×8 H100, CP1 | d768 | F241 | K163 | succeeded |
| cg169-tr768-65-x16-choicerestricted-a | train48 | R05 | 1×8 H100, CP1 | d768 | F194 | K143 | succeeded |
| cg169-tr768-65-x16-choiceunrestricted-a | train48 | R05 | 1×8 H100, CP1 | d768 | F195 | K144 | succeeded |
| cg169-tr768-65-x16-cool16-direct-a | train46 | R06 | 1×8 H100, CP1 | d768 | F298 | K145 | succeeded |
| cg169-tr768-65-x16-cool64-direct-a | train45 | R06 | 1×8 H100, CP1 | d768 | F297 | K181 | succeeded |
| cg169-tr768-65-x16-grow-a | train4 | R06 | 1×8 H100, CP1 | d768 | F190 | K159 | succeeded |
| cg169-tr768-65-x16-grow-direct-adam-to256-a | train25 | R06 | 1×8 H100, CP1 | d768 | F242 | K166 | succeeded |
| cg169-tr768-65-x16-grow-direct-all-to256-a | train25 | R06 | 1×8 H100, CP1 | d768 | F249 | K172 | succeeded |
| cg169-tr768-65-x16-grow-direct-bank-to256-a | train25 | R06 | 1×8 H100, CP1 | d768 | F245 | K167 | succeeded |
| cg169-tr768-65-x16-grow-direct-both-to256-a | train25 | R06 | 1×8 H100, CP1 | d768 | F246 | K168 | succeeded |
| cg169-tr768-65-x16-grow-direct-cap1p35-to128-a | train32 | R06 | 1×8 H100, CP1 | d768 | F200 | K141 | succeeded |
| cg169-tr768-65-x16-grow-direct-cap1p5-to128-a | train32 | R06 | 1×8 H100, CP1 | d768 | F202 | K142 | succeeded |
| cg169-tr768-65-x16-grow-direct-dadaptive-to128-a | train30 | R06 | 1×8 H100, CP1 | d768 | F196 | K146 | succeeded |
| cg169-tr768-65-x16-grow-direct-dce-to128-a | train30 | R06 | 1×8 H100, CP1 | d768 | F197 | K147 | succeeded |
| cg169-tr768-65-x16-grow-direct-dconstant-to128-a | train31 | R06 | 1×8 H100, CP1 | d768 | F198 | K148 | succeeded |
| cg169-tr768-65-x16-grow-direct-frozenqb-to128-a | train29 | R06 | 1×8 H100, CP1 | d768 | F213 | K149 | succeeded |
| cg169-tr768-65-x16-grow-direct-gattn0p5-to128-a | train35 | R06 | 1×8 H100, CP1 | d768 | F203 | K150 | succeeded |
| cg169-tr768-65-x16-grow-direct-gattn2-to128-a | train35 | R06 | 1×8 H100, CP1 | d768 | F204 | K151 | succeeded |
| cg169-tr768-65-x16-grow-direct-gattn2-to256-a | train35 | R06 | 1×8 H100, CP1 | d768 | F247 | K169 | succeeded |
| cg169-tr768-65-x16-grow-direct-gattn4-to128-a | train35 | R06 | 1×8 H100, CP1 | d768 | F205 | K152 | succeeded |
| cg169-tr768-65-x16-grow-direct-gattn4-to256-a | train35 | R06 | 1×8 H100, CP1 | d768 | F248 | K170 | succeeded |
| cg169-tr768-65-x16-grow-direct-hgradaligned-to128-a | train39 | R06 | 1×8 H100, CP1 | d768 | F206 | K153 | succeeded |
| cg169-tr768-65-x16-grow-direct-hgradrotated-to128-a | train39 | R06 | 1×8 H100, CP1 | d768 | F207 | K154 | succeeded |
| cg169-tr768-65-x16-grow-direct-qgate0p1-to128-a | train37 | R06 | 1×8 H100, CP1 | d768 | F209 | K155 | succeeded |
| cg169-tr768-65-x16-grow-direct-qgatem0p1-to128-a | train37 | R06 | 1×8 H100, CP1 | d768 | F208 | K156 | succeeded |
| cg169-tr768-65-x16-grow-direct-relabelswap-to128-a | train38 | R06 | 1×8 H100, CP1 | d768 | F210 | K157 | succeeded |
| cg169-tr768-65-x16-grow-direct-relabelweight-to128-a | train38 | R06 | 1×8 H100, CP1 | d768 | F212 | K158 | succeeded |
| cg169-tr768-65-x16-grow-direct-s65537-a | train49 | R03 | 1×8 H100, CP1 | d768 | F243 | K164 | succeeded |
| cg169-tr768-65-x16-grow-direct-s65538-a | train49 | R03 | 1×8 H100, CP1 | d768 | F244 | K165 | succeeded |
| cg169-tr768-65-x16-grow-direct-to768-a | train23 | R06 | 1×8 H100, CP1 | d768 | F295 | K182 | succeeded |
| cg169-tr768-65-x16-grow-intact-u128-a | intact4 | R06 | 1×8 H100, CP1 | d768 | F192 | K160 | succeeded |
| cg169-tr768-65-x16-grow-long-first-u128-256-a | train50 | R03 | 1×8 H100, CP1 | d768 | F299 | K171 | succeeded |
| cg169-tr768-65-x16-grow-matched-a | train57 | R03 | 1×8 H100, CP1 | d768 | F598 | K176 | succeeded |
| cg169-tr768-65-x16-grow-natural-u128-a | intact4 | R06 | 1×8 H100, CP1 | d768 | F193 | K161 | succeeded |
| cg169-tr768-65-x16-grow-p256-to512-a | train22 | R06 | 1×8 H100, CP1 | d768 | F279 | K177 | succeeded |
| cg169-tr768-65-x16-grow-parent128-to640-a | train26 | R06 | 1×8 H100, CP1 | d768 | F293 | K180 | succeeded |
| cg169-tr768-65-x16-grow-row-a | train21 | R06 | 1×8 H100, CP1 | d768 | F191 | K162 | succeeded |
| cg169-tr768-65-x16-grow-short-first-u128-256-a | train50 | R03 | 1×8 H100, CP1 | d768 | F300 | K173 | succeeded |
| cg169-tr768-65-x16-grow-to384-a | train8 | R06 | 1×8 H100, CP1 | d768 | F268 | K175 | succeeded |
| cg169-tr768-65-x16-grow-to534-a | train22 | R06 | 1×8 H100, CP1 | d768 | F289 | K179 | succeeded |
| cg169-tr768-65-x16-reverse32-a | train69 | R03 | 1×8 H100, CP1 | d768 | F304 | K183 | succeeded |
| cg169-tr768-65-x16-to384-a | train10 | R06 | 1×8 H100, CP1 | d768 | F256 | K174 | succeeded |
| cg169-tr768-65-x16-to534-a | train22 | R06 | 1×8 H100, CP1 | d768 | F288 | K178 | succeeded |
| cg169-tr768-65-x32-grow-direct-odds-up-a | train47 | R03 | 1×8 H100, CP1 | d768 | F250 | K184 | succeeded |
| cg169-tr768-65-x4-a | train7 | R06 | 1×8 H100, CP1 | d768 | F215 | K185 | succeeded |
| cg169-tr768-65-x4-direct-to768-a | train23 | R06 | 1×8 H100, CP1 | d768 | F303 | K200 | succeeded |
| cg169-tr768-65-x4-early-a | train13 | R06 | 1×8 H100, CP1 | d768 | F217 | K186 | succeeded |
| cg169-tr768-65-x4-grow-a | train7 | R06 | 1×8 H100, CP1 | d768 | F218 | K187 | succeeded |
| cg169-tr768-65-x4-grow-direct-odds-a | train47 | R03 | 1×8 H100, CP1 | d768 | F251 | K192 | succeeded |
| cg169-tr768-65-x4-grow-pool262144-a | train16 | R06 | 1×8 H100, CP1 | d768 | F220 | K188 | succeeded |
| cg169-tr768-65-x4-grow-prefix4-a | train24 | R06 | 1×8 H100, CP1 | d768 | F221 | K189 | succeeded |
| cg169-tr768-65-x4-grow-row-a | train21 | R06 | 1×8 H100, CP1 | d768 | F219 | K190 | succeeded |
| cg169-tr768-65-x4-grow-seed169-a | train12 | R06 | 1×8 H100, CP1 | d768 | F262 | K195 | succeeded |
| cg169-tr768-65-x4-grow-tail3-a | train12 | R06 | 1×8 H100, CP1 | d768 | F223 | K191 | succeeded |
| cg169-tr768-65-x4-grow-to384-a | train10 | R06 | 1×8 H100, CP1 | d768 | F270 | K196 | succeeded |
| cg169-tr768-65-x4-grow-to534-a | train22 | R06 | 1×8 H100, CP1 | d768 | F290 | K199 | succeeded |
| cg169-tr768-65-x4-p256-to512-a | train22 | R06 | 1×8 H100, CP1 | d768 | F285 | K197 | succeeded |
| cg169-tr768-65-x4-seed169-a | train12 | R06 | 1×8 H100, CP1 | d768 | F261 | K193 | succeeded |
| cg169-tr768-65-x4-to384-a | train8 | R06 | 1×8 H100, CP1 | d768 | F269 | K194 | succeeded |
| cg169-tr768-65-x4-to534-a | train22 | R06 | 1×8 H100, CP1 | d768 | F291 | K198 | succeeded |
| cg169-tr768-65-x8-grow-direct-odds-a | train47 | R03 | 1×8 H100, CP1 | d768 | F252 | K203 | succeeded |
| cg169-tr768-65-x8-grow-direct-s65537-a | train49 | R03 | 1×8 H100, CP1 | d768 | F253 | K202 | succeeded |
| cg169-tr768-65-x8-grow-direct-s65538-a | train49 | R03 | 1×8 H100, CP1 | d768 | F254 | K201 | succeeded |

## Attention fits

| Job | Snapshot | Profile | Cmd | Size | Flags | K/STEP | State |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cg169-ga-fit-d768-high-a | adapter4 | R31 | GT | d768 | F406 | K182/11548 | succeeded |
| cg169-ga-fit-d768-low-a | adapter4 | R31 | GT | d768 | F405 | K182/11548 | succeeded |
| cg169-ga-fit-d768-smoke-a | adapter4 | R31 | GT | d768 | F404 | K182/11548 | succeeded |
| cg169-qa-fit-d768-h-a | adapter2 | R39 | F | d768 | F59 | K187/14897 | succeeded |
| cg169-qa-fit-d768-l-a | adapter2 | R39 | F | d768 | F58 | K187/14897 | succeeded |
| cg169-qa-fit-d768-s-a | adapter2 | R39 | F | d768 | F60 | K187/14897 | succeeded |
| cg169-sb-fit-d2048-4-u512-a | train42 | R19 | BT | d2048 | F403 | K102/223348 | succeeded |
| cg169-sb-fit-d2048-4-u512-cal | train43 | R19 | CT | d2048 | – | K102/223348 | succeeded |
| cg169-sb-fit-d2048-4-u512-knn | train47 | R19 | JT | d2048 | – | K102/223348 | succeeded |
| cg169-sb-fit-d768-16gd4k-u128-a | train42 | R26 | BT | d768 | F322 | K182/11548 | succeeded |
| cg169-sb-fit-d768-16gd4k-u128-cal | train43 | R26 | CT | d768 | F319 | K182/11548 | succeeded |
| cg169-sb-fit-d768-16gd4k-u128-knn | train47 | R26 | JT | d768 | F319 | K182/11548 | succeeded |

## CPU checks

| Job | Snapshot | Profile | Cmd | Size | Flags | State |
| --- | --- | --- | --- | --- | --- | --- |
| cg169-audit-pool-d1024-262-m262144-u64-a | train64 | R01 | P2 | d1024 | F159 | succeeded |
| cg169-audit-pool-d1024-262-m262144-u64-b | train65 | R01 | P2 | d1024 | F159 | succeeded |
| cg169-audit-pool-d1536-262-m262144-u64-a | train64 | R01 | P2 | d1536 | F159 | succeeded |
| cg169-audit-pool-d2048-262-m262144-u64-a | train64 | R01 | P2 | d2048 | F159 | succeeded |
| cg169-audit-pool-d768-262-m262144-u64-a | train64 | R01 | P2 | d768 | F159 | succeeded |
| cg169-audit-pool-d768-a | train17 | R01 | P | d768 | F594 | succeeded |
| cg169-audit-prefix-d768-f4-a | train24 | R15 | A | d768 | F222 | succeeded |
| cg169-audit-relabel-d768-a | train38 | R15 | A | d768 | F211 | succeeded |
| cg169-audit-tail-d768-a | train12 | R15 | A | d768 | F224 | succeeded |
| cg169-icheck-d768-u128-a | intact4 | R01 | I | d768 | F593 | succeeded |
| cg169-natural-s171-2048-a | intact1 | R01 | N | - | F408 | failed |
| cg169-natural-s171-2048-b | intact2 | R01 | N | - | F408 | succeeded |
| cg169-qa-rows-s170-a | adapter1 | R01 | R | d768 | F407 | succeeded |
| cg169-slots-d768-u128-a | intact3 | R01 | H | d768 | F595 | succeeded |

## Evaluation attempts

| Job | Snapshot | Profile | Cmd | Panel | Size | Stage | Flags | K/STEP | State |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cg169-agdev-d1024-65x16gd4k-u128-a | eval12 | R37 | G | D04 | d1024 | ctx65k | F320 | K40/30680 | succeeded |
| cg169-agdev-d1024-65x16gd4kgattn2-u128-a | eval12 | R37 | G | D04 | d1024 | ctx65k | F320 | K20/30680 | succeeded |
| cg169-agdev-d1024-65x16gd4kgattn4-u128-a | eval12 | R37 | G | D04 | d1024 | ctx65k | F320 | K21/30680 | succeeded |
| cg169-agdev-d1024-65x16gd4kpeerhalf-u128-a | train41 | R37 | Z | D04 | d1024 | ctx65k | F88 | K24/30680 | succeeded |
| cg169-agdev-d1024-65x16gd4krelabelswap-u128-a | eval12 | R37 | G | D04 | d1024 | ctx65k | F320 | K24/30680 | succeeded |
| cg169-agdev-d1024-65x16gd4krelabelweight-u128-a | eval12 | R37 | G | D04 | d1024 | ctx65k | F320 | K25/30680 | succeeded |
| cg169-agdev-d1024-65x16gr-u1024-a | eval12 | R30 | G | D04 | d1024 | ctx65k | F344 | K17/40536 | succeeded |
| cg169-agdev-d1024-65x16gr-u128-a | eval12 | R30 | G | D04 | d1024 | ctx65k | F344 | K26/39640 | succeeded |
| cg169-agdev-d1024-65x16gr-u256-a | eval12 | R30 | G | D04 | d1024 | ctx65k | F344 | K17/39768 | succeeded |
| cg169-agdev-d1024-65x16gr-u512-a | eval12 | R30 | G | D04 | d1024 | ctx65k | F344 | K17/40024 | succeeded |
| cg169-agdev-d1024-65x16gsr-u1024-a | eval12 | R30 | G | D04 | d1024 | ctx65k | F344 | K16/40536 | succeeded |
| cg169-agdev-d1024-65x16gsr-u1429-a | eval12 | R30 | G | D04 | d1024 | ctx65k | F344 | K29/40941 | succeeded |
| cg169-agdev-d1024-65x4-u1024-a | eval12 | R30 | G | D04 | d1024 | ctx65k | F16 | K46/40536 | succeeded |
| cg169-agdev-d1024-65x4-u128-a | eval12 | R30 | G | D04 | d1024 | ctx65k | F16 | K48/39640 | succeeded |
| cg169-agdev-d1024-65x4-u256-a | eval12 | R30 | G | D04 | d1024 | ctx65k | F16 | K46/39768 | succeeded |
| cg169-agdev-d1024-65x4-u512-a | eval12 | R30 | G | D04 | d1024 | ctx65k | F16 | K46/40024 | succeeded |
| cg169-agdev-d1024-65x4s-u1024-a | eval12 | R30 | G | D04 | d1024 | ctx65k | F16 | K44/40536 | succeeded |
| cg169-agdev-d1024-65x4s-u1429-a | eval12 | R30 | G | D04 | d1024 | ctx65k | F16 | K51/40941 | succeeded |
| cg169-agdev-d2048-16x16g-u2048-a | eval12 | R19 | G | D04 | d2048 | ctx16k | F308 | K84/222836 | succeeded |
| cg169-agdev-d2048-16x4-u2048-a | eval12 | R19 | G | D04 | d2048 | ctx16k | F15 | K86/222836 | succeeded |
| cg169-agdev-d2048-65x16gd4k-u1024-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F320 | K92/221812 | succeeded |
| cg169-agdev-d2048-65x16gd4k-u128-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F320 | K92/220916 | succeeded |
| cg169-agdev-d2048-65x16gd4k-u2048-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F320 | K92/222836 | succeeded |
| cg169-agdev-d2048-65x16gd4k-u256-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F320 | K92/221044 | succeeded |
| cg169-agdev-d2048-65x16gd4k-u4096-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F320 | K95/224884 | succeeded |
| cg169-agdev-d2048-65x16gd4k-u512-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F320 | K92/221300 | succeeded |
| cg169-agdev-d2048-65x16gr-u1024-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F344 | K94/223860 | succeeded |
| cg169-agdev-d2048-65x16gr-u128-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F344 | K97/222964 | succeeded |
| cg169-agdev-d2048-65x16gr-u2048-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F344 | K94/224884 | succeeded |
| cg169-agdev-d2048-65x16gr-u256-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F344 | K97/223092 | succeeded |
| cg169-agdev-d2048-65x16gr-u512-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F344 | K97/223348 | succeeded |
| cg169-agdev-d2048-65x4-u128-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F16 | K102/222964 | succeeded |
| cg169-agdev-d2048-65x4-u256-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F16 | K102/223092 | succeeded |
| cg169-agdev-d2048-65x4-u512-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F16 | K102/223348 | succeeded |
| cg169-agdev-d768-65x16gd4k-u128-a | eval12 | R37 | G | D04 | d768 | ctx65k | F320 | K182/11548 | succeeded |
| cg169-agdev-d768-65x16gd4kgattn2-u128-a | eval12 | R37 | G | D04 | d768 | ctx65k | F320 | K151/11548 | succeeded |
| cg169-agdev-d768-65x16gd4kgattn4-u128-a | eval12 | R37 | G | D04 | d768 | ctx65k | F320 | K152/11548 | succeeded |
| cg169-agdev-d768-65x16gd4kpeerhalf-u128-a | train41 | R37 | Z | D04 | d768 | ctx65k | F107 | K157/11548 | succeeded |
| cg169-agdev-d768-65x16gd4kpeerwhalf-u128-a | train41 | R37 | Z | D04 | d768 | ctx65k | F113 | K158/11548 | succeeded |
| cg169-agdev-d768-65x16gd4krelabelswap-u128-a | eval12 | R37 | G | D04 | d768 | ctx65k | F320 | K157/11548 | succeeded |
| cg169-agdev-d768-65x16gd4krelabelweight-u128-a | eval12 | R37 | G | D04 | d768 | ctx65k | F320 | K158/11548 | succeeded |
| cg169-agdev-d768-65x16gr-u128-a | eval12 | R37 | G | D04 | d768 | ctx65k | F344 | K159/14897 | succeeded |
| cg169-agdev-d768-65x16gr-u256-a | eval12 | R37 | G | D04 | d768 | ctx65k | F344 | K175/15025 | succeeded |
| cg169-agdev-d768-65x16gr-u512-a | eval12 | R37 | G | D04 | d768 | ctx65k | F344 | K179/15281 | succeeded |
| cg169-agdev-d768-65x4-u128-a | eval12 | R37 | G | D04 | d768 | ctx65k | F16 | K185/14897 | succeeded |
| cg169-agdev-d768-65x4-u256-a | eval12 | R37 | G | D04 | d768 | ctx65k | F16 | K194/15025 | succeeded |
| cg169-agdev-d768-65x4-u512-a | eval12 | R37 | G | D04 | d768 | ctx65k | F16 | K198/15281 | succeeded |
| cg169-agdev-q2b-a | eval12 | R38 | G | D04 | 2B | qwen | F16 | – | succeeded |
| cg169-agdev-q35-a | eval12 | R16 | G | D04 | 35B-A3B | qwen | F16 | – | succeeded |
| cg169-b262-d1024-262-a | eval11 | R39 | M | D13 | d1024 | ctx262k | – | – | succeeded |
| cg169-b262-d1024-262x16chunk-u64-a | train56 | R28 | M | D13 | d1024 | ctx262k | F326 | K08/31128 | succeeded |
| cg169-b262-d1024-262x16chunkmean-u64-a | train56 | R28 | TM | D13 | d1024 | ctx262k | F522 | K08/31128 | succeeded |
| cg169-b262-d1024-262x16dir-u128-a | eval11 | R35 | M | D13 | d1024 | ctx262k | F319 | K05/31192 | succeeded |
| cg169-b262-d1024-262x16dir-u16-a | eval11 | R35 | M | D13 | d1024 | ctx262k | F319 | K05/31080 | succeeded |
| cg169-b262-d1024-262x16dir-u2-a | eval11 | R35 | M | D13 | d1024 | ctx262k | F319 | K05/31066 | succeeded |
| cg169-b262-d1024-262x16dir-u254-a | eval11 | R35 | M | D13 | d1024 | ctx262k | F319 | K05/31318 | succeeded |
| cg169-b262-d1024-262x16dir-u32-a | eval11 | R35 | M | D13 | d1024 | ctx262k | F319 | K05/31096 | succeeded |
| cg169-b262-d1024-262x16dir-u4-a | eval11 | R35 | M | D13 | d1024 | ctx262k | F319 | K05/31068 | succeeded |
| cg169-b262-d1024-262x16dir-u64-a | eval11 | R35 | M | D13 | d1024 | ctx262k | F319 | K05/31128 | succeeded |
| cg169-b262-d1024-262x16dir-u8-a | eval11 | R35 | M | D13 | d1024 | ctx262k | F319 | K05/31072 | succeeded |
| cg169-b262-d1024-262x16dirmean-u254-a | train54 | R28 | TM | D13 | d1024 | ctx262k | F536 | K05/31318 | succeeded |
| cg169-b262-d1024-262x16dirmean-u64-a | train54 | R28 | TM | D13 | d1024 | ctx262k | F522 | K05/31128 | succeeded |
| cg169-b262-d1024-262x16g-u128-a | eval11 | R39 | M | D13 | d1024 | ctx262k | F402 | K06/41069 | succeeded |
| cg169-b262-d1024-262x16g-u16-a | eval11 | R39 | M | D13 | d1024 | ctx262k | F402 | K06/40957 | succeeded |
| cg169-b262-d1024-262x16g-u254-a | eval11 | R39 | M | D13 | d1024 | ctx262k | F402 | K06/41195 | succeeded |
| cg169-b262-d1024-262x16g-u32-a | eval11 | R39 | M | D13 | d1024 | ctx262k | F402 | K06/40973 | succeeded |
| cg169-b262-d1024-262x16g-u4-a | eval11 | R39 | M | D13 | d1024 | ctx262k | F402 | K06/40945 | succeeded |
| cg169-b262-d1024-262x16g-u64-a | eval11 | R39 | M | D13 | d1024 | ctx262k | F402 | K06/41005 | succeeded |
| cg169-b262-d1024-262x16g-u8-a | eval11 | R39 | M | D13 | d1024 | ctx262k | F402 | K06/40949 | succeeded |
| cg169-b262-d1024-262x16glr4-u16-a | eval11 | R25 | M | D13 | d1024 | ctx262k | F402 | K10/40957 | succeeded |
| cg169-b262-d1024-262x16glr4-u32-a | eval11 | R25 | M | D13 | d1024 | ctx262k | F402 | K10/40973 | succeeded |
| cg169-b262-d1024-262x16glr4-u4-a | eval11 | R25 | M | D13 | d1024 | ctx262k | F402 | K10/40945 | succeeded |
| cg169-b262-d1024-262x16glr4-u64-a | eval11 | R25 | M | D13 | d1024 | ctx262k | F402 | K10/41005 | succeeded |
| cg169-b262-d1024-262x16glr4-u8-a | eval11 | R25 | M | D13 | d1024 | ctx262k | F402 | K10/40949 | succeeded |
| cg169-b262-d1024-262x16pool-u64-a | train65 | R28 | M | D13 | d1024 | ctx262k | F326 | K09/31128 | succeeded |
| cg169-b262-d1024-262x16poolmean-u64-a | train65 | R28 | TM | D13 | d1024 | ctx262k | F522 | K09/31128 | succeeded |
| cg169-b262-d1024-262x16reverse-u64-a | train69 | R28 | M | D13 | d1024 | ctx262k | F326 | K42/31181 | succeeded |
| cg169-b262-d1024-262x16reversealignedmean-u64-a | train69 | R28 | TM | D13 | d1024 | ctx262k | F527 | K42/31181 | running |
| cg169-b262-d1024-262x16reversemean-u64-a | train69 | R28 | TM | D13 | d1024 | ctx262k | F539 | K42/31181 | running |
| cg169-b262-d1024-262x16split-u64-a | train61 | R28 | M | D13 | d1024 | ctx262k | F326 | K07/31181 | succeeded |
| cg169-b262-d1024-262x16splitalignedmean-u64-a | train62 | R28 | TM | D13 | d1024 | ctx262k | F530 | K07/31181 | succeeded |
| cg169-b262-d1024-262x16splitmean-u64-a | train61 | R28 | TM | D13 | d1024 | ctx262k | F542 | K07/31181 | succeeded |
| cg169-b262-d1024-262x16transfer-u64-cut-g100-a | train60 | R34 | HT | D13 | d1024 | ctx262k | F516 | K05/31128 | succeeded |
| cg169-b262-d1024-262x16transfer-u64-cut-g50-a | train60 | R34 | HT | D13 | d1024 | ctx262k | F513 | K05/31128 | succeeded |
| cg169-b262-d1024-262x16transfer-u64-matched-g50-a | train60 | R34 | HT | D13 | d1024 | ctx262k | F519 | K05/31128 | succeeded |
| cg169-b262-d1024-262x4-u128-a | eval11 | R39 | M | D13 | d1024 | ctx262k | – | K11/41069 | succeeded |
| cg169-b262-d1024-262x4-u16-a | eval11 | R39 | M | D13 | d1024 | ctx262k | – | K11/40957 | succeeded |
| cg169-b262-d1024-262x4-u254-a | eval11 | R39 | M | D13 | d1024 | ctx262k | – | K11/41195 | succeeded |
| cg169-b262-d1024-262x4-u32-a | eval11 | R39 | M | D13 | d1024 | ctx262k | – | K11/40973 | succeeded |
| cg169-b262-d1024-262x4-u4-a | eval11 | R39 | M | D13 | d1024 | ctx262k | – | K11/40945 | succeeded |
| cg169-b262-d1024-262x4-u64-a | eval11 | R39 | M | D13 | d1024 | ctx262k | – | K11/41005 | succeeded |
| cg169-b262-d1024-262x4-u8-a | eval11 | R39 | M | D13 | d1024 | ctx262k | – | K11/40949 | succeeded |
| cg169-b262-d1024-65-a | eval11 | R39 | M | D13 | d1024 | ctx65k | – | – | succeeded |
| cg169-b262-d1024-65dir-a | eval11 | R35 | M | D13 | d1024 | ctx262k | F319 | K40/31064 | succeeded |
| cg169-b262-d1024-65dir-u1024-a | eval11 | R35 | M | D13 | d1024 | ctx262k | F319 | K15/31576 | succeeded |
| cg169-b262-d1024-65dir-u768-a | eval11 | R35 | M | D13 | d1024 | ctx262k | F319 | K40/31320 | succeeded |
| cg169-b262-d1024-65dir-u896-a | eval11 | R35 | M | D13 | d1024 | ctx262k | F319 | K15/31448 | succeeded |
| cg169-b262-d1024-65l200-a | eval11 | R39 | M | D13 | d1024 | ctx65k | F402 | – | succeeded |
| cg169-b262-d1024-65matched-u64-a | train57 | R28 | M | D13 | d1024 | ctx262k | F326 | K39/31234 | succeeded |
| cg169-b262-d1024-65matchedmean-u64-a | train57 | R28 | TM | D13 | d1024 | ctx262k | F533 | K39/31234 | succeeded |
| cg169-b262-d1024-65pub-a | eval11 | R39 | M | D13 | d1024 | ctx65k | F401 | – | succeeded |
| cg169-b262-d1024-65x16g-u1429-a | eval11 | R31 | M | D13 | d1024 | ctx65k | F319 | K29/40941 | succeeded |
| cg169-b262-d1024-65x4-u1429-a | eval11 | R31 | M | D13 | d1024 | ctx65k | – | K51/40941 | succeeded |
| cg169-b262-d1024-65x4l-u1429-a | eval11 | R31 | M | D13 | d1024 | ctx65k | F79 | K51/40941 | succeeded |
| cg169-b262-d1536-262-a | eval8 | R31 | M | D13 | d1536 | ctx262k | – | – | succeeded |
| cg169-b262-d1536-262x16chunk-u128-a | train56 | R34 | M | D13 | d1536 | ctx262k | F326 | K61/92559 | succeeded |
| cg169-b262-d1536-262x16chunk-u64-a | train56 | R34 | M | D13 | d1536 | ctx262k | F326 | K61/92495 | succeeded |
| cg169-b262-d1536-262x16chunkmean-u128-a | train56 | R34 | TM | D13 | d1536 | ctx262k | F564 | K61/92559 | succeeded |
| cg169-b262-d1536-262x16chunkmean-u64-a | train56 | R34 | TM | D13 | d1536 | ctx262k | F558 | K61/92495 | succeeded |
| cg169-b262-d1536-262x16contrast-u64-g125-a | train58 | R18 | HC | D13 | d1536 | ctx262k | F561 | K65/92495 | succeeded |
| cg169-b262-d1536-262x16dir-u128-a | eval11 | R29 | M | D13 | d1536 | ctx262k | F319 | K65/92559 | succeeded |
| cg169-b262-d1536-262x16dir-u16-a | eval11 | R29 | M | D13 | d1536 | ctx262k | F319 | K65/92447 | succeeded |
| cg169-b262-d1536-262x16dir-u256-a | eval11 | R29 | M | D13 | d1536 | ctx262k | F319 | K65/92687 | succeeded |
| cg169-b262-d1536-262x16dir-u32-a | eval11 | R29 | M | D13 | d1536 | ctx262k | F319 | K65/92463 | succeeded |
| cg169-b262-d1536-262x16dir-u4-a | eval11 | R29 | M | D13 | d1536 | ctx262k | F319 | K65/92435 | succeeded |
| cg169-b262-d1536-262x16dir-u512-a | eval11 | R29 | M | D13 | d1536 | ctx262k | F319 | K65/92943 | succeeded |
| cg169-b262-d1536-262x16dir-u64-a | eval11 | R29 | M | D13 | d1536 | ctx262k | F319 | K65/92495 | succeeded |
| cg169-b262-d1536-262x16dir-u754-a | eval11 | R29 | M | D13 | d1536 | ctx262k | F319 | K65/93185 | succeeded |
| cg169-b262-d1536-262x16dir-u8-a | eval11 | R29 | M | D13 | d1536 | ctx262k | F319 | K65/92439 | succeeded |
| cg169-b262-d1536-262x16dirmean-u128-a | train54 | R34 | TM | D13 | d1536 | ctx262k | F564 | K65/92559 | succeeded |
| cg169-b262-d1536-262x16dirmean-u64-a | train54 | R34 | TM | D13 | d1536 | ctx262k | F558 | K65/92495 | succeeded |
| cg169-b262-d1536-262x16dirmean-u754-a | train54 | R34 | TM | D13 | d1536 | ctx262k | F582 | K65/93185 | succeeded |
| cg169-b262-d1536-262x16g-u128-a | eval11 | R31 | M | D13 | d1536 | ctx262k | F402 | K66/121759 | succeeded |
| cg169-b262-d1536-262x16g-u16-a | eval11 | R31 | M | D13 | d1536 | ctx262k | F402 | K66/121647 | succeeded |
| cg169-b262-d1536-262x16g-u256-a | eval11 | R31 | M | D13 | d1536 | ctx262k | F402 | K66/121887 | succeeded |
| cg169-b262-d1536-262x16g-u32-a | eval11 | R31 | M | D13 | d1536 | ctx262k | F402 | K66/121663 | succeeded |
| cg169-b262-d1536-262x16g-u4-a | eval11 | R31 | M | D13 | d1536 | ctx262k | F402 | K66/121635 | succeeded |
| cg169-b262-d1536-262x16g-u512-a | eval11 | R31 | M | D13 | d1536 | ctx262k | F402 | K66/122143 | succeeded |
| cg169-b262-d1536-262x16g-u64-a | eval11 | R31 | M | D13 | d1536 | ctx262k | F402 | K66/121695 | succeeded |
| cg169-b262-d1536-262x16g-u754-a | eval11 | R31 | M | D13 | d1536 | ctx262k | F402 | K66/122385 | succeeded |
| cg169-b262-d1536-262x16g-u754-e100-a | eval11 | R31 | M | D13 | d1536 | ctx262k | F399 | K66/122385 | succeeded |
| cg169-b262-d1536-262x16g-u8-a | eval11 | R31 | M | D13 | d1536 | ctx262k | F402 | K66/121639 | succeeded |
| cg169-b262-d1536-262x16pool-u64-a | train65 | R34 | M | D13 | d1536 | ctx262k | F326 | K63/92495 | succeeded |
| cg169-b262-d1536-262x16poolmean-u64-a | train65 | R34 | TM | D13 | d1536 | ctx262k | F558 | K63/92495 | succeeded |
| cg169-b262-d1536-262x16split-u128-a | train61 | R34 | M | D13 | d1536 | ctx262k | F326 | K64/92659 | succeeded |
| cg169-b262-d1536-262x16split-u64-a | train61 | R34 | M | D13 | d1536 | ctx262k | F326 | K62/92545 | succeeded |
| cg169-b262-d1536-262x16splitalignedmean-u128-a | train62 | R34 | TM | D13 | d1536 | ctx262k | F573 | K64/92659 | running |
| cg169-b262-d1536-262x16splitalignedmean-u64-a | train62 | R34 | TM | D13 | d1536 | ctx262k | F567 | K62/92545 | succeeded |
| cg169-b262-d1536-262x16splitmean-u128-a | train61 | R34 | TM | D13 | d1536 | ctx262k | F588 | K64/92659 | running |
| cg169-b262-d1536-262x16splitmean-u64-a | train61 | R34 | TM | D13 | d1536 | ctx262k | F579 | K62/92545 | succeeded |
| cg169-b262-d1536-262x16transfer-u64-cut-g100-a | train60 | R18 | HT | D13 | d1536 | ctx262k | F552 | K65/92495 | succeeded |
| cg169-b262-d1536-262x16transfer-u64-cut-g50-a | train60 | R18 | HT | D13 | d1536 | ctx262k | F549 | K65/92495 | succeeded |
| cg169-b262-d1536-262x16transfer-u64-matched-g50-a | train60 | R18 | HT | D13 | d1536 | ctx262k | F555 | K65/92495 | succeeded |
| cg169-b262-d1536-262x4-u128-a | eval11 | R31 | M | D13 | d1536 | ctx262k | – | K67/121759 | succeeded |
| cg169-b262-d1536-262x4-u16-a | eval11 | R31 | M | D13 | d1536 | ctx262k | – | K67/121647 | succeeded |
| cg169-b262-d1536-262x4-u256-a | eval11 | R31 | M | D13 | d1536 | ctx262k | – | K67/121887 | succeeded |
| cg169-b262-d1536-262x4-u32-a | eval11 | R31 | M | D13 | d1536 | ctx262k | – | K67/121663 | succeeded |
| cg169-b262-d1536-262x4-u4-a | eval11 | R31 | M | D13 | d1536 | ctx262k | – | K67/121635 | succeeded |
| cg169-b262-d1536-262x4-u512-a | eval11 | R31 | M | D13 | d1536 | ctx262k | – | K67/122143 | succeeded |
| cg169-b262-d1536-262x4-u64-a | eval11 | R31 | M | D13 | d1536 | ctx262k | – | K67/121695 | succeeded |
| cg169-b262-d1536-262x4-u754-a | eval11 | R31 | M | D13 | d1536 | ctx262k | – | K67/122385 | succeeded |
| cg169-b262-d1536-262x4-u754-e100-a | eval11 | R31 | M | D13 | d1536 | ctx262k | F399 | K67/122385 | succeeded |
| cg169-b262-d1536-262x4-u8-a | eval11 | R31 | M | D13 | d1536 | ctx262k | – | K67/121639 | succeeded |
| cg169-b262-d1536-65-a | eval8 | R31 | M | D13 | d1536 | ctx65k | – | – | succeeded |
| cg169-b262-d1536-65dir-a | eval11 | R29 | M | D13 | d1536 | ctx262k | F319 | K71/92431 | succeeded |
| cg169-b262-d1536-65dir-u1792-a | eval11 | R29 | M | D13 | d1536 | ctx262k | F319 | K71/92559 | succeeded |
| cg169-b262-d1536-65dir-u2048-a | eval11 | R29 | M | D13 | d1536 | ctx262k | F319 | K71/92815 | succeeded |
| cg169-b262-d1536-65dir-u2304-a | eval11 | R29 | M | D13 | d1536 | ctx262k | F319 | K71/93071 | succeeded |
| cg169-b262-d1536-65dir-u2560-a | eval11 | R29 | M | D13 | d1536 | ctx262k | F319 | K71/93327 | succeeded |
| cg169-b262-d1536-65e100-a | eval11 | R31 | M | D13 | d1536 | ctx65k | F399 | – | succeeded |
| cg169-b262-d1536-65l200-a | eval8 | R31 | M | D13 | d1536 | ctx65k | F79 | – | succeeded |
| cg169-b262-d1536-65matched-u128-a | train57 | R34 | M | D13 | d1536 | ctx262k | F326 | K70/92758 | succeeded |
| cg169-b262-d1536-65matched-u64-a | train57 | R34 | M | D13 | d1536 | ctx262k | F326 | K70/92595 | succeeded |
| cg169-b262-d1536-65matchedmean-u128-a | train57 | R34 | TM | D13 | d1536 | ctx262k | F576 | K70/92758 | succeeded |
| cg169-b262-d1536-65matchedmean-u64-a | train57 | R34 | TM | D13 | d1536 | ctx262k | F570 | K70/92595 | succeeded |
| cg169-b262-d1536-65pub-a | eval11 | R31 | M | D13 | d1536 | ctx65k | F401 | – | succeeded |
| cg169-b262-d2048-262x16g-u32-a | eval11 | R20 | M | D13 | d2048 | ctx262k | F402 | K89/224916 | succeeded |
| cg169-b262-d2048-262x16g-u32-ih-a | eval11 | R20 | M | D13 | d2048 | ctx262k | F319 | K89/224916 | succeeded |
| cg169-b262-d2048-262x16ih-u128-a | eval11 | R20 | M | D13 | d2048 | ctx262k | F319 | K87/225012 | succeeded |
| cg169-b262-d2048-262x16ih-u16-a | eval11 | R20 | M | D13 | d2048 | ctx262k | F319 | K90/224900 | succeeded |
| cg169-b262-d2048-262x16ih-u32-a | eval11 | R20 | M | D13 | d2048 | ctx262k | F319 | K90/224916 | succeeded |
| cg169-b262-d2048-262x16ih-u64-a | eval11 | R20 | M | D13 | d2048 | ctx262k | F319 | K87/224948 | succeeded |
| cg169-b262-d2048-262x16ih-u8-a | eval11 | R20 | M | D13 | d2048 | ctx262k | F319 | K90/224892 | succeeded |
| cg169-b262-d2048-262x16ihmean-u128-a | train54 | R18 | TM | D13 | d2048 | ctx262k | F494 | K87/225012 | succeeded |
| cg169-b262-d2048-262x16q-u128-a | eval11 | R20 | M | D13 | d2048 | ctx262k | F319 | K88/225012 | succeeded |
| cg169-b262-d2048-262x16q-u16-a | eval11 | R20 | M | D13 | d2048 | ctx262k | F319 | K88/224900 | succeeded |
| cg169-b262-d2048-262x16q-u256-a | eval11 | R20 | M | D13 | d2048 | ctx262k | F319 | K88/225140 | succeeded |
| cg169-b262-d2048-262x16q-u32-a | eval11 | R20 | M | D13 | d2048 | ctx262k | F319 | K88/224916 | succeeded |
| cg169-b262-d2048-262x16q-u64-a | eval11 | R20 | M | D13 | d2048 | ctx262k | F319 | K88/224948 | succeeded |
| cg169-b262-d2048-262x16q-u8-a | eval11 | R20 | M | D13 | d2048 | ctx262k | F319 | K88/224892 | succeeded |
| cg169-b262-d2048-262x4-u32-a | eval11 | R20 | M | D13 | d2048 | ctx262k | – | K91/224916 | succeeded |
| cg169-b262-d2048-262x4-u32-ih-a | eval11 | R20 | M | D13 | d2048 | ctx262k | F319 | K91/224916 | succeeded |
| cg169-b262-d2048-65dir-a | eval11 | R18 | M | D13 | d2048 | ctx262k | F319 | K95/224884 | succeeded |
| cg169-b262-d2048-65dir-u4352-a | eval11 | R18 | M | D13 | d2048 | ctx262k | F319 | K98/225140 | succeeded |
| cg169-b262-d2048-65dir-u4608-a | eval11 | R18 | M | D13 | d2048 | ctx262k | F319 | K98/225396 | succeeded |
| cg169-b262-d2048-65er-a | eval11 | R20 | M | D13 | d2048 | ctx262k | F343 | K94/224884 | succeeded |
| cg169-b262-d2048-65ih-a | eval11 | R20 | M | D13 | d2048 | ctx262k | F319 | K94/224884 | succeeded |
| cg169-b262-d2048-65ih-recentn125-a | train34 | R20 | M | D13 | d2048 | ctx262k | F323 | K94/224884 | succeeded |
| cg169-b262-d2048-65ih-recentp125-a | train34 | R20 | M | D13 | d2048 | ctx262k | F324 | K94/224884 | succeeded |
| cg169-b262-d2048-65ih-slope0-a | eval20 | R20 | M | D13 | d2048 | ctx262k | F340 | K94/224884 | succeeded |
| cg169-b262-d2048-65ih-slope100-a | eval20 | R20 | M | D13 | d2048 | ctx262k | F341 | K94/224884 | succeeded |
| cg169-b262-d2048-65ih-slope300-a | eval20 | R20 | M | D13 | d2048 | ctx262k | F342 | K94/224884 | succeeded |
| cg169-b262-d2048-65l200-a | eval11 | R20 | M | D13 | d2048 | ctx262k | F402 | K94/224884 | succeeded |
| cg169-b262-d2048-65pub-a | eval11 | R20 | M | D13 | d2048 | ctx262k | F401 | K94/224884 | succeeded |
| cg169-b262-d2048-65x16g-u512-a | eval11 | R20 | M | D13 | d2048 | ctx65k | F319 | K97/223348 | succeeded |
| cg169-b262-d2048-65x4-u512-a | eval11 | R20 | M | D13 | d2048 | ctx65k | – | K102/223348 | succeeded |
| cg169-b262-d2048-65x4l-u512-a | eval11 | R20 | M | D13 | d2048 | ctx65k | F79 | K102/223348 | succeeded |
| cg169-b262-d512-262-a | eval11 | R39 | M | D13 | d512 | ctx262k | – | – | succeeded |
| cg169-b262-d512-262x16g-u16-a | eval11 | R39 | M | D13 | d512 | ctx262k | F402 | K120/5283 | succeeded |
| cg169-b262-d512-262x16g-u32-a | eval11 | R39 | M | D13 | d512 | ctx262k | F402 | K120/5299 | succeeded |
| cg169-b262-d512-262x16g-u33-a | eval11 | R39 | M | D13 | d512 | ctx262k | F402 | K120/5300 | succeeded |
| cg169-b262-d512-262x16g-u4-a | eval11 | R39 | M | D13 | d512 | ctx262k | F402 | K120/5271 | succeeded |
| cg169-b262-d512-262x16g-u8-a | eval11 | R39 | M | D13 | d512 | ctx262k | F402 | K120/5275 | succeeded |
| cg169-b262-d512-262x4-u16-a | eval11 | R39 | M | D13 | d512 | ctx262k | – | K121/5283 | succeeded |
| cg169-b262-d512-262x4-u32-a | eval11 | R39 | M | D13 | d512 | ctx262k | – | K121/5299 | succeeded |
| cg169-b262-d512-262x4-u33-a | eval11 | R39 | M | D13 | d512 | ctx262k | – | K121/5300 | succeeded |
| cg169-b262-d512-262x4-u4-a | eval11 | R39 | M | D13 | d512 | ctx262k | – | K121/5271 | succeeded |
| cg169-b262-d512-262x4-u8-a | eval11 | R39 | M | D13 | d512 | ctx262k | – | K121/5275 | succeeded |
| cg169-b262-d512-65-a | eval11 | R39 | M | D13 | d512 | ctx65k | – | – | succeeded |
| cg169-b262-d512-65l200-a | eval11 | R39 | M | D13 | d512 | ctx65k | F402 | – | succeeded |
| cg169-b262-d512-65pub-a | eval11 | R39 | M | D13 | d512 | ctx65k | F401 | – | succeeded |
| cg169-b262-d768-262-a | eval11 | R39 | M | D13 | d768 | ctx262k | – | – | succeeded |
| cg169-b262-d768-262x16chunk-u64-a | train56 | R24 | M | D13 | d768 | ctx262k | F326 | K135/11740 | succeeded |
| cg169-b262-d768-262x16chunkmean-u64-a | train56 | R24 | TM | D13 | d768 | ctx262k | F461 | K135/11740 | succeeded |
| cg169-b262-d768-262x16contrast-u64-g125-a | train58 | R28 | HC | D13 | d768 | ctx262k | F465 | K136/11740 | succeeded |
| cg169-b262-d768-262x16contrast-u64-g150-a | train58 | R28 | HC | D13 | d768 | ctx262k | F468 | K136/11740 | succeeded |
| cg169-b262-d768-262x16contrast-u64-g200-a | train58 | R28 | HC | D13 | d768 | ctx262k | F470 | K136/11740 | succeeded |
| cg169-b262-d768-262x16contrast-u64-g50-a | train58 | R28 | HC | D13 | d768 | ctx262k | F463 | K136/11740 | succeeded |
| cg169-b262-d768-262x16dir-u1-a | eval11 | R35 | M | D13 | d768 | ctx262k | F319 | K136/11677 | succeeded |
| cg169-b262-d768-262x16dir-u16-a | eval11 | R35 | M | D13 | d768 | ctx262k | F319 | K136/11692 | succeeded |
| cg169-b262-d768-262x16dir-u2-a | eval11 | R35 | M | D13 | d768 | ctx262k | F319 | K136/11678 | succeeded |
| cg169-b262-d768-262x16dir-u32-a | eval11 | R35 | M | D13 | d768 | ctx262k | F319 | K136/11708 | succeeded |
| cg169-b262-d768-262x16dir-u4-a | eval11 | R35 | M | D13 | d768 | ctx262k | F319 | K136/11680 | succeeded |
| cg169-b262-d768-262x16dir-u64-a | eval11 | R35 | M | D13 | d768 | ctx262k | F319 | K136/11740 | succeeded |
| cg169-b262-d768-262x16dir-u8-a | eval11 | R35 | M | D13 | d768 | ctx262k | F319 | K136/11684 | succeeded |
| cg169-b262-d768-262x16dir-u95-a | eval11 | R35 | M | D13 | d768 | ctx262k | F319 | K136/11771 | succeeded |
| cg169-b262-d768-262x16dirmean-u64-a | train54 | R24 | TM | D13 | d768 | ctx262k | F461 | K136/11740 | succeeded |
| cg169-b262-d768-262x16g-u16-a | eval11 | R39 | M | D13 | d768 | ctx262k | F402 | K137/15319 | succeeded |
| cg169-b262-d768-262x16g-u32-a | eval11 | R39 | M | D13 | d768 | ctx262k | F402 | K137/15335 | succeeded |
| cg169-b262-d768-262x16g-u4-a | eval11 | R39 | M | D13 | d768 | ctx262k | F402 | K137/15307 | succeeded |
| cg169-b262-d768-262x16g-u64-a | eval11 | R39 | M | D13 | d768 | ctx262k | F402 | K137/15367 | succeeded |
| cg169-b262-d768-262x16g-u8-a | eval11 | R39 | M | D13 | d768 | ctx262k | F402 | K137/15311 | succeeded |
| cg169-b262-d768-262x16g-u95-a | eval11 | R39 | M | D13 | d768 | ctx262k | F402 | K137/15398 | succeeded |
| cg169-b262-d768-262x16reverse-u64-a | train69 | R24 | M | D13 | d768 | ctx262k | F326 | K183/11791 | succeeded |
| cg169-b262-d768-262x16reversealignedmean-u64-a | train69 | R24 | TM | D13 | d768 | ctx262k | F472 | K183/11791 | succeeded |
| cg169-b262-d768-262x16reversemean-u64-a | train69 | R24 | TM | D13 | d768 | ctx262k | F483 | K183/11791 | succeeded |
| cg169-b262-d768-262x16split-u64-a | train61 | R24 | M | D13 | d768 | ctx262k | F326 | K134/11791 | succeeded |
| cg169-b262-d768-262x16splitalignedmean-u64-a | train62 | R24 | TM | D13 | d768 | ctx262k | F477 | K134/11791 | succeeded |
| cg169-b262-d768-262x16splitmean-u64-a | train61 | R24 | TM | D13 | d768 | ctx262k | F486 | K134/11791 | succeeded |
| cg169-b262-d768-262x16transfer-u64-cut-g100-a | train60 | R28 | HT | D13 | d768 | ctx262k | F455 | K136/11740 | succeeded |
| cg169-b262-d768-262x16transfer-u64-cut-g50-a | train60 | R28 | HT | D13 | d768 | ctx262k | F452 | K136/11740 | succeeded |
| cg169-b262-d768-262x16transfer-u64-matched-g50-a | train60 | R28 | HT | D13 | d768 | ctx262k | F458 | K136/11740 | succeeded |
| cg169-b262-d768-262x4-u16-a | eval11 | R39 | M | D13 | d768 | ctx262k | – | K138/15319 | succeeded |
| cg169-b262-d768-262x4-u32-a | eval11 | R39 | M | D13 | d768 | ctx262k | – | K138/15335 | succeeded |
| cg169-b262-d768-262x4-u4-a | eval11 | R39 | M | D13 | d768 | ctx262k | – | K138/15307 | succeeded |
| cg169-b262-d768-262x4-u64-a | eval11 | R39 | M | D13 | d768 | ctx262k | – | K138/15367 | succeeded |
| cg169-b262-d768-262x4-u8-a | eval11 | R39 | M | D13 | d768 | ctx262k | – | K138/15311 | succeeded |
| cg169-b262-d768-262x4-u95-a | eval11 | R39 | M | D13 | d768 | ctx262k | – | K138/15398 | succeeded |
| cg169-b262-d768-65-a | eval11 | R39 | M | D13 | d768 | ctx65k | – | – | succeeded |
| cg169-b262-d768-65dir-a | eval11 | R35 | M | D13 | d768 | ctx262k | F319 | K182/11676 | succeeded |
| cg169-b262-d768-65dir-u384-a | eval11 | R35 | M | D13 | d768 | ctx262k | F319 | K182/11804 | succeeded |
| cg169-b262-d768-65dir-u512-a | eval11 | R35 | M | D13 | d768 | ctx262k | F319 | K182/11932 | succeeded |
| cg169-b262-d768-65dir-u768-a | eval11 | R35 | M | D13 | d768 | ctx262k | F319 | K182/12188 | succeeded |
| cg169-b262-d768-65l200-a | eval11 | R39 | M | D13 | d768 | ctx65k | F402 | – | succeeded |
| cg169-b262-d768-65matched-u64-a | train57 | R24 | M | D13 | d768 | ctx262k | F326 | K176/11842 | succeeded |
| cg169-b262-d768-65matchedmean-u64-a | train57 | R24 | TM | D13 | d768 | ctx262k | F480 | K176/11842 | succeeded |
| cg169-b262-d768-65pub-a | eval11 | R39 | M | D13 | d768 | ctx65k | F401 | – | succeeded |
| cg169-b262-q2b-tok | eval19 | R40 | M | D13 | 2B | qwen | F416 | – | succeeded |
| cg169-b262-q35-a | eval11 | R17 | M | D13 | 35B-A3B | qwen | F09 | – | failed |
| cg169-b262-q35-b | eval19 | R17 | M | D13 | 35B-A3B | qwen | F09 | – | succeeded |
| cg169-bias65-d1024-65x16gr-u1024-a | bias1 | R39 | B | D02 | d1024 | ctx65k | F359 | K17/40536 | succeeded |
| cg169-bias65-d2048-65x16gr-u512-a | bias1 | R20 | B | D02 | d2048 | ctx65k | F359 | K97/223348 | succeeded |
| cg169-bias65-d2048-65x4-u512-a | bias1 | R20 | B | D02 | d2048 | ctx65k | F420 | K102/223348 | succeeded |
| cg169-bias65-d768-65x4gr-u128-a | bias1 | R39 | B | D02 | d768 | ctx65k | F359 | K187/14897 | succeeded |
| cg169-biasa65-d2048-65x16gr-u512-a | bias1 | R20 | B | D03 | d2048 | ctx65k | F351 | K97/223348 | succeeded |
| cg169-biasa65-d2048-65x4-u512-a | bias1 | R20 | B | D03 | d2048 | ctx65k | F410 | K102/223348 | succeeded |
| cg169-c16-d1536-16-a | eval8 | R31 | C | D05 | d1536 | ctx16k | – | – | succeeded |
| cg169-c16-d1536-262-a | eval8 | R31 | C | D05 | d1536 | ctx262k | – | – | succeeded |
| cg169-c16-d1536-4-a | eval8 | R31 | C | D05 | d1536 | ctx4k | – | – | succeeded |
| cg169-c16-d1536-65-a | eval8 | R31 | C | D05 | d1536 | ctx65k | – | – | succeeded |
| cg169-c16-q08-a | eval8 | R40 | C | D05 | 0.8B | qwen | – | – | succeeded |
| cg169-c16-q2b-a | eval8 | R40 | C | D05 | 2B | qwen | – | – | succeeded |
| cg169-c65-d1536-16-a | eval8 | R31 | C | D06 | d1536 | ctx16k | – | – | succeeded |
| cg169-c65-d1536-16l200-a | eval8 | R31 | C | D06 | d1536 | ctx16k | F69 | – | succeeded |
| cg169-c65-d1536-262-a | eval8 | R31 | C | D06 | d1536 | ctx262k | – | – | succeeded |
| cg169-c65-d1536-65-a | eval8 | R31 | C | D06 | d1536 | ctx65k | – | – | succeeded |
| cg169-c65-q08-a | eval8 | R40 | C | D06 | 0.8B | qwen | – | – | succeeded |
| cg169-c65-q2b-a | eval8 | R40 | C | D06 | 2B | qwen | – | – | succeeded |
| cg169-cache65-d1024-65x16gr-u1024-a | cache3 | R39 | M | D02 | d1024 | ctx65k | F349 | K17/40536 | succeeded |
| cg169-cache65-d1024-65x4-u1024-a | cache3 | R39 | M | D02 | d1024 | ctx65k | F26 | K46/40536 | succeeded |
| cg169-cache65-d2048-65x16gr-u512-a | cache3 | R20 | M | D02 | d2048 | ctx65k | F349 | K97/223348 | succeeded |
| cg169-cache65-d2048-65x4-u512-a | cache3 | R20 | M | D02 | d2048 | ctx65k | F26 | K102/223348 | succeeded |
| cg169-cache65-d768-65x4gr-u128-a | cache1 | R39 | M | D02 | d768 | ctx65k | F349 | K187/14897 | failed |
| cg169-cache65-d768-65x4gr-u128-b | cache2 | R39 | M | D02 | d768 | ctx65k | F349 | K187/14897 | failed |
| cg169-cache65-d768-65x4gr-u128-c | cache3 | R39 | M | D02 | d768 | ctx65k | F349 | K187/14897 | succeeded |
| cg169-checkbias65-d1024-65x16gr-u1024-a | bias2 | R39 | V | D02 | d1024 | ctx65k | F358 | K17/40536 | succeeded |
| cg169-checkbias65-d2048-65x16gr-u512-a | bias2 | R20 | V | D02 | d2048 | ctx65k | F358 | K97/223348 | succeeded |
| cg169-checkbias65-d768-65x4gr-u128-a | bias2 | R39 | V | D02 | d768 | ctx65k | F358 | K187/14897 | succeeded |
| cg169-checkbiasc65-d1024-65x16gr-u1024-fg0 | bias6 | R39 | Y | D02 | d1024 | ctx65k | F375 | K17/40536 | succeeded |
| cg169-checkbiasc65-d2048-65x16gr-u512-fg0 | bias6 | R20 | Y | D02 | d2048 | ctx65k | F375 | K97/223348 | succeeded |
| cg169-checkbiasc65-d2048-65x16gr-u512-g0 | bias5 | R20 | Y | D02 | d2048 | ctx65k | F375 | K97/223348 | succeeded |
| cg169-checkbiasc65-d768-65x4gr-u128-fg0 | bias6 | R39 | Y | D02 | d768 | ctx65k | F375 | K187/14897 | succeeded |
| cg169-checkbiasc65-d768-65x4gr-u128-g0 | bias5 | R39 | Y | D02 | d768 | ctx65k | F375 | K187/14897 | failed |
| cg169-checkcache-d2048-16gr-u512-a | cache4 | R20 | K | D02 | d2048 | ctx65k | F358 | K97/223348 | succeeded |
| cg169-checkcache-d768-4gr-u128-a | cache4 | R39 | K | D02 | d768 | ctx65k | F358 | K187/14897 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-a | bias3 | R39 | D | D02 | d1024 | ctx65k | F359 | K17/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-fg0 | bias6 | R39 | D | D02 | d1024 | ctx65k | F360 | K17/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-g0 | bias4 | R39 | D | D02 | d1024 | ctx65k | F360 | K17/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-g4 | bias4 | R39 | D | D02 | d1024 | ctx65k | F372 | K17/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-t32 | bias4 | R39 | D | D02 | d1024 | ctx65k | F373 | K17/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-t8 | bias4 | R39 | D | D02 | d1024 | ctx65k | F374 | K17/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-tok | bias7 | R39 | D | D02 | d1024 | ctx65k | F362 | K17/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u128-tok | bias7 | R39 | D | D02 | d1024 | ctx65k | F362 | K26/39640 | succeeded |
| cg169-cond65-d1024-65x16gr-u256-tok | bias7 | R39 | D | D02 | d1024 | ctx65k | F362 | K17/39768 | succeeded |
| cg169-cond65-d1024-65x16gr-u512-tok | bias7 | R39 | D | D02 | d1024 | ctx65k | F362 | K17/40024 | succeeded |
| cg169-cond65-d1024-65x16gsr-u1429-tok | bias6 | R39 | D | D02 | d1024 | ctx65k | F362 | K29/40941 | succeeded |
| cg169-cond65-d1024-65x4s-u1429-tok | bias7 | R39 | D | D02 | d1024 | ctx65k | F423 | K51/40941 | succeeded |
| cg169-cond65-d2048-65x16g-u1024-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F333 | K94/223860 | succeeded |
| cg169-cond65-d2048-65x16g-u2048-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F333 | K94/224884 | succeeded |
| cg169-cond65-d2048-65x16g-u512-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F333 | K97/223348 | succeeded |
| cg169-cond65-d2048-65x16gd4k-u1024-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F333 | K92/221812 | succeeded |
| cg169-cond65-d2048-65x16gd4k-u1850-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F333 | K92/222638 | succeeded |
| cg169-cond65-d2048-65x16gd4k-u2048-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F333 | K92/222836 | succeeded |
| cg169-cond65-d2048-65x16gd4k-u2362-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F333 | K95/223150 | succeeded |
| cg169-cond65-d2048-65x16gd4k-u3072-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F333 | K95/223860 | succeeded |
| cg169-cond65-d2048-65x16gd4k-u3386-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F333 | K95/224174 | succeeded |
| cg169-cond65-d2048-65x16gd4k-u4096-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F333 | K95/224884 | succeeded |
| cg169-cond65-d2048-65x16gd4k-u512-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F333 | K92/221300 | succeeded |
| cg169-cond65-d2048-65x16gr-u1024-tok | bias7 | R20 | D | D02 | d2048 | ctx65k | F362 | K94/223860 | succeeded |
| cg169-cond65-d2048-65x16gr-u128-tok | bias7 | R20 | D | D02 | d2048 | ctx65k | F362 | K97/222964 | succeeded |
| cg169-cond65-d2048-65x16gr-u2048-tok | bias7 | R20 | D | D02 | d2048 | ctx65k | F362 | K94/224884 | succeeded |
| cg169-cond65-d2048-65x16gr-u256-tok | bias7 | R20 | D | D02 | d2048 | ctx65k | F362 | K97/223092 | succeeded |
| cg169-cond65-d2048-65x16gr-u512-a | bias4 | R20 | D | D02 | d2048 | ctx65k | F359 | K97/223348 | succeeded |
| cg169-cond65-d2048-65x16gr-u512-fg0 | bias6 | R20 | D | D02 | d2048 | ctx65k | F360 | K97/223348 | succeeded |
| cg169-cond65-d2048-65x16gr-u512-g0 | bias4 | R20 | D | D02 | d2048 | ctx65k | F360 | K97/223348 | succeeded |
| cg169-cond65-d2048-65x16gr-u512-tok | bias6 | R20 | D | D02 | d2048 | ctx65k | F362 | K97/223348 | succeeded |
| cg169-cond65-d2048-65x4-u1024-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F422 | K101/223860 | succeeded |
| cg169-cond65-d2048-65x4-u2048-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F422 | K101/224884 | succeeded |
| cg169-cond65-d2048-65x4-u512-a | bias4 | R20 | D | D02 | d2048 | ctx65k | F420 | K102/223348 | succeeded |
| cg169-cond65-d2048-65x4-u512-fg0 | bias6 | R20 | D | D02 | d2048 | ctx65k | F421 | K102/223348 | succeeded |
| cg169-cond65-d2048-65x4-u512-g0 | bias4 | R20 | D | D02 | d2048 | ctx65k | F421 | K102/223348 | succeeded |
| cg169-cond65-d2048-65x4-u512-tok | bias6 | R20 | D | D02 | d2048 | ctx65k | F423 | K102/223348 | succeeded |
| cg169-cond65-d768-65x16gr-u128-tok | bias7 | R39 | D | D02 | d768 | ctx65k | F362 | K159/14897 | succeeded |
| cg169-cond65-d768-65x16gr-u256-tok | bias7 | R39 | D | D02 | d768 | ctx65k | F362 | K175/15025 | succeeded |
| cg169-cond65-d768-65x16gr-u512-ent25 | bias9 | R39 | D | D02 | d768 | ctx65k | F361 | K179/15281 | succeeded |
| cg169-cond65-d768-65x16gr-u512-tok | bias7 | R39 | D | D02 | d768 | ctx65k | F362 | K179/15281 | succeeded |
| cg169-cond65-d768-65x16gr-u534-tok | bias6 | R39 | D | D02 | d768 | ctx65k | F362 | K179/15303 | succeeded |
| cg169-cond65-d768-65x4-u534-tok | bias7 | R39 | D | D02 | d768 | ctx65k | F423 | K198/15303 | succeeded |
| cg169-cond65-d768-65x4gr-u128-a | bias3 | R39 | D | D02 | d768 | ctx65k | F359 | K187/14897 | succeeded |
| cg169-cond65-d768-65x4gr-u128-fg0 | bias6 | R39 | D | D02 | d768 | ctx65k | F360 | K187/14897 | succeeded |
| cg169-cond65-d768-65x4gr-u128-g0 | bias4 | R39 | D | D02 | d768 | ctx65k | F360 | K187/14897 | succeeded |
| cg169-cond65-d768-65x4gr-u128-g4 | bias4 | R39 | D | D02 | d768 | ctx65k | F372 | K187/14897 | succeeded |
| cg169-cond65-d768-65x4gr-u128-t32 | bias4 | R39 | D | D02 | d768 | ctx65k | F373 | K187/14897 | succeeded |
| cg169-cond65-d768-65x4gr-u128-t8 | bias4 | R39 | D | D02 | d768 | ctx65k | F374 | K187/14897 | succeeded |
| cg169-condb262-d1536-262x4-u256-a | eval19 | R33 | D | D13 | d1536 | ctx262k | F415 | K67/121887 | succeeded |
| cg169-condb262-d2048-65ih-a | eval19 | R21 | D | D13 | d2048 | ctx262k | F331 | K94/224884 | succeeded |
| cg169-condcrossbooks262-d2048-262x16ih-u128-all62-tok | train51 | R18 | Z | D07 | d2048 | ctx262k | F98 | K87/225012 | succeeded |
| cg169-condcrossbooks262-d2048-262x16ihmean-u128-tok | train54 | R18 | TM | D07 | d2048 | ctx262k | F495 | K87/225012 | succeeded |
| cg169-condcrossbooks262-d2048-65dir-tok | train54 | R18 | D | D07 | d2048 | ctx262k | F327 | K95/224884 | succeeded |
| cg169-condcrossbooks262-d2048-65ih-tok | train34 | R20 | D | D07 | d2048 | ctx262k | F329 | K94/224884 | succeeded |
| cg169-condcrossbooks65-d2048-65x16g-u1024-tok | train34 | R20 | D | D08 | d2048 | ctx65k | F330 | K94/223860 | succeeded |
| cg169-condcrossbooks65-d2048-65x16g-u2048-tok | train34 | R20 | D | D08 | d2048 | ctx65k | F330 | K94/224884 | succeeded |
| cg169-condcrossbooks65-d2048-65x16g-u512-tok | train34 | R20 | D | D08 | d2048 | ctx65k | F330 | K97/223348 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u1850-tok | train34 | R20 | D | D08 | d2048 | ctx65k | F330 | K92/222638 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u2048-tok | train34 | R20 | D | D08 | d2048 | ctx65k | F330 | K92/222836 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u2362-tok | train34 | R20 | D | D08 | d2048 | ctx65k | F330 | K95/223150 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u3072-tok | train34 | R20 | D | D08 | d2048 | ctx65k | F330 | K95/223860 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u3386-tok | train34 | R20 | D | D08 | d2048 | ctx65k | F330 | K95/224174 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u4096-tok | train34 | R20 | D | D08 | d2048 | ctx65k | F330 | K95/224884 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u4352-tok | train34 | R20 | D | D08 | d2048 | ctx65k | F330 | K98/225140 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u4608-tok | train34 | R20 | D | D08 | d2048 | ctx65k | F330 | K98/225396 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u4864-tok | train34 | R20 | D | D08 | d2048 | ctx65k | F330 | K98/225652 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u512-tok | train34 | R20 | D | D08 | d2048 | ctx65k | F330 | K92/221300 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u5120-tok | train34 | R20 | D | D08 | d2048 | ctx65k | F330 | K98/225908 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u5376-tok | train34 | R20 | D | D08 | d2048 | ctx65k | F330 | K98/226164 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u5632-tok | train34 | R20 | D | D08 | d2048 | ctx65k | F330 | K98/226420 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u5888-tok | train34 | R20 | D | D08 | d2048 | ctx65k | F330 | K98/226676 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u6144-tok | train34 | R20 | D | D08 | d2048 | ctx65k | F330 | K98/226932 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4kmean-u4096-tok | train51 | R18 | TM | D08 | d2048 | ctx65k | F489 | K95/224884 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gr-u1024-tok | train34 | R20 | D | D08 | d2048 | ctx65k | F353 | K94/223860 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gr-u2048-tok | train34 | R20 | D | D08 | d2048 | ctx65k | F353 | K94/224884 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gr-u512-tok | train34 | R20 | D | D08 | d2048 | ctx65k | F353 | K97/223348 | succeeded |
| cg169-condcrossbooks65-d2048-65x4-u1024-tok | train34 | R20 | D | D08 | d2048 | ctx65k | F414 | K101/223860 | succeeded |
| cg169-condcrossbooks65-d2048-65x4-u2048-tok | train34 | R20 | D | D08 | d2048 | ctx65k | F414 | K101/224884 | succeeded |
| cg169-condcrossbooks65-d2048-65x4-u512-tok | train34 | R20 | D | D08 | d2048 | ctx65k | F414 | K102/223348 | succeeded |
| cg169-condfresh262-d2048-262x16ih-u128-all62-tok | train51 | R18 | Z | D09 | d2048 | ctx262k | F99 | K87/225012 | succeeded |
| cg169-condfresh262-d2048-262x16ihmean-u128-tok | train54 | R18 | TM | D09 | d2048 | ctx262k | F496 | K87/225012 | succeeded |
| cg169-condfresh262-d2048-65dir-tok | train54 | R18 | D | D09 | d2048 | ctx262k | F335 | K95/224884 | succeeded |
| cg169-condfresh262-d2048-65ih-tok | train51 | R18 | D | D09 | d2048 | ctx262k | F338 | K94/224884 | succeeded |
| cg169-condfresh65-d2048-65x16gd4k-u4096-tok | train51 | R18 | D | D10 | d2048 | ctx65k | F339 | K95/224884 | succeeded |
| cg169-condfresh65-d2048-65x16gd4k-u4608-tok | train56 | R18 | D | D10 | d2048 | ctx65k | F339 | K98/225396 | succeeded |
| cg169-condfresh65-d2048-65x16gd4k-u5120-tok | train56 | R18 | D | D10 | d2048 | ctx65k | F339 | K98/225908 | succeeded |
| cg169-condfresh65-d2048-65x16gd4k-u5632-tok | train56 | R18 | D | D10 | d2048 | ctx65k | F339 | K98/226420 | succeeded |
| cg169-condfresh65-d2048-65x16gd4k-u6144-tok | train56 | R18 | D | D10 | d2048 | ctx65k | F339 | K98/226932 | succeeded |
| cg169-condfresh65-d2048-65x16gd4kmean-u4096-tok | train51 | R18 | TM | D10 | d2048 | ctx65k | F492 | K95/224884 | succeeded |
| cg169-condfresh65-d2048-65x16gd4kmean-u5120-tok | train56 | R18 | TM | D10 | d2048 | ctx65k | F502 | K98/225908 | succeeded |
| cg169-condfresh65-d2048-65x16gd4kmean-u6144-tok | train56 | R18 | TM | D10 | d2048 | ctx65k | F508 | K98/226932 | succeeded |
| cg169-condh65-d1024-65x16gsr-u1429-tok | bias7 | R39 | D | D12 | d1024 | ctx65k | F355 | K29/40941 | succeeded |
| cg169-condh65-d1024-65x4s-u1429-tok | bias7 | R39 | D | D12 | d1024 | ctx65k | F418 | K51/40941 | succeeded |
| cg169-condh65-d2048-65x16gr-u1024-tok | bias7 | R20 | D | D12 | d2048 | ctx65k | F355 | K94/223860 | succeeded |
| cg169-condh65-d2048-65x16gr-u128-tok | bias7 | R20 | D | D12 | d2048 | ctx65k | F355 | K97/222964 | succeeded |
| cg169-condh65-d2048-65x16gr-u2048-tok | bias7 | R20 | D | D12 | d2048 | ctx65k | F355 | K94/224884 | succeeded |
| cg169-condh65-d2048-65x16gr-u512-tok | bias7 | R20 | D | D12 | d2048 | ctx65k | F355 | K97/223348 | succeeded |
| cg169-condh65-d2048-65x4-u512-tok | bias7 | R20 | D | D12 | d2048 | ctx65k | F418 | K102/223348 | succeeded |
| cg169-condh65-d768-65x16gr-u534-tok | bias7 | R39 | D | D12 | d768 | ctx65k | F355 | K179/15303 | succeeded |
| cg169-condh65-d768-65x4-u534-tok | bias7 | R39 | D | D12 | d768 | ctx65k | F418 | K198/15303 | succeeded |
| cg169-condnewbooks262-d2048-262x16ih-u128-all62-tok | train51 | R18 | Z | D14 | d2048 | ctx262k | F98 | K87/225012 | succeeded |
| cg169-condnewbooks262-d2048-262x16ihmean-u128-tok | train54 | R18 | TM | D14 | d2048 | ctx262k | F495 | K87/225012 | succeeded |
| cg169-condnewbooks262-d2048-65dir-tok | train54 | R18 | D | D14 | d2048 | ctx262k | F327 | K95/224884 | succeeded |
| cg169-condnewbooks262-d2048-65ih-tok | train51 | R18 | D | D14 | d2048 | ctx262k | F329 | K94/224884 | succeeded |
| cg169-condnewbooks65-d2048-65x16gd4k-u4096-tok | train51 | R18 | D | D15 | d2048 | ctx65k | F330 | K95/224884 | succeeded |
| cg169-condnewbooks65-d2048-65x16gd4k-u4608-tok | train56 | R18 | D | D15 | d2048 | ctx65k | F330 | K98/225396 | succeeded |
| cg169-condnewbooks65-d2048-65x16gd4k-u5120-tok | train56 | R18 | D | D15 | d2048 | ctx65k | F330 | K98/225908 | succeeded |
| cg169-condnewbooks65-d2048-65x16gd4k-u5632-tok | train56 | R18 | D | D15 | d2048 | ctx65k | F330 | K98/226420 | succeeded |
| cg169-condnewbooks65-d2048-65x16gd4k-u6144-tok | train56 | R18 | D | D15 | d2048 | ctx65k | F330 | K98/226932 | succeeded |
| cg169-condnewbooks65-d2048-65x16gd4kmean-u4096-tok | train51 | R18 | TM | D15 | d2048 | ctx65k | F489 | K95/224884 | succeeded |
| cg169-condnewbooks65-d2048-65x16gd4kmean-u5120-tok | train56 | R18 | TM | D15 | d2048 | ctx65k | F499 | K98/225908 | succeeded |
| cg169-condnewbooks65-d2048-65x16gd4kmean-u6144-tok | train56 | R18 | TM | D15 | d2048 | ctx65k | F505 | K98/226932 | succeeded |
| cg169-condp65-d1024-65x16gsr-u1429-tok | bias7 | R39 | D | D19 | d1024 | ctx65k | F393 | K29/40941 | succeeded |
| cg169-condp65-d1024-65x4s-u1429-tok | bias7 | R39 | D | D19 | d1024 | ctx65k | F444 | K51/40941 | succeeded |
| cg169-condp65-d2048-65x16gr-u1024-tok | bias7 | R20 | D | D19 | d2048 | ctx65k | F393 | K94/223860 | succeeded |
| cg169-condp65-d2048-65x16gr-u128-tok | bias7 | R20 | D | D19 | d2048 | ctx65k | F393 | K97/222964 | succeeded |
| cg169-condp65-d2048-65x16gr-u2048-tok | bias7 | R20 | D | D19 | d2048 | ctx65k | F393 | K94/224884 | succeeded |
| cg169-condp65-d2048-65x16gr-u512-tok | bias7 | R20 | D | D19 | d2048 | ctx65k | F393 | K97/223348 | succeeded |
| cg169-condp65-d2048-65x4-u512-tok | bias7 | R20 | D | D19 | d2048 | ctx65k | F444 | K102/223348 | succeeded |
| cg169-condp65-d768-65x16gr-u534-tok | bias7 | R39 | D | D19 | d768 | ctx65k | F393 | K179/15303 | succeeded |
| cg169-condp65-d768-65x4-u534-tok | bias7 | R39 | D | D19 | d768 | ctx65k | F444 | K198/15303 | succeeded |
| cg169-condproject262-d2048-262x16ih-u128-all62-tok | train51 | R18 | Z | D20 | d2048 | ctx262k | F99 | K87/225012 | succeeded |
| cg169-condproject262-d2048-262x16ihmean-u128-tok | train54 | R18 | TM | D20 | d2048 | ctx262k | F496 | K87/225012 | succeeded |
| cg169-condproject262-d2048-65dir-tok | train54 | R18 | D | D20 | d2048 | ctx262k | F335 | K95/224884 | succeeded |
| cg169-condproject262-d2048-65ih-tok | train34 | R20 | D | D20 | d2048 | ctx262k | F338 | K94/224884 | succeeded |
| cg169-condproject65-d2048-65x16g-u1024-tok | train34 | R20 | D | D21 | d2048 | ctx65k | F339 | K94/223860 | succeeded |
| cg169-condproject65-d2048-65x16g-u2048-tok | train34 | R20 | D | D21 | d2048 | ctx65k | F339 | K94/224884 | succeeded |
| cg169-condproject65-d2048-65x16g-u512-tok | train34 | R20 | D | D21 | d2048 | ctx65k | F339 | K97/223348 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u1850-tok | train34 | R20 | D | D21 | d2048 | ctx65k | F339 | K92/222638 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u2048-tok | train34 | R20 | D | D21 | d2048 | ctx65k | F339 | K92/222836 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u2362-tok | train34 | R20 | D | D21 | d2048 | ctx65k | F339 | K95/223150 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u3072-tok | train34 | R20 | D | D21 | d2048 | ctx65k | F339 | K95/223860 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u3386-tok | train34 | R20 | D | D21 | d2048 | ctx65k | F339 | K95/224174 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u4096-tok | train34 | R20 | D | D21 | d2048 | ctx65k | F339 | K95/224884 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u4352-tok | train34 | R20 | D | D21 | d2048 | ctx65k | F339 | K98/225140 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u4608-tok | train34 | R20 | D | D21 | d2048 | ctx65k | F339 | K98/225396 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u4864-tok | train34 | R20 | D | D21 | d2048 | ctx65k | F339 | K98/225652 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u512-tok | train34 | R20 | D | D21 | d2048 | ctx65k | F339 | K92/221300 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u5120-tok | train34 | R20 | D | D21 | d2048 | ctx65k | F339 | K98/225908 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u5376-tok | train34 | R20 | D | D21 | d2048 | ctx65k | F339 | K98/226164 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u5632-tok | train34 | R20 | D | D21 | d2048 | ctx65k | F339 | K98/226420 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u5888-tok | train34 | R20 | D | D21 | d2048 | ctx65k | F339 | K98/226676 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u6144-tok | train34 | R20 | D | D21 | d2048 | ctx65k | F339 | K98/226932 | succeeded |
| cg169-condproject65-d2048-65x16gd4kmean-u4096-tok | train51 | R18 | TM | D21 | d2048 | ctx65k | F492 | K95/224884 | succeeded |
| cg169-condproject65-d2048-65x16gr-u1024-tok | train34 | R20 | D | D21 | d2048 | ctx65k | F396 | K94/223860 | succeeded |
| cg169-condproject65-d2048-65x16gr-u2048-tok | train34 | R20 | D | D21 | d2048 | ctx65k | F396 | K94/224884 | succeeded |
| cg169-condproject65-d2048-65x16gr-u512-tok | train34 | R20 | D | D21 | d2048 | ctx65k | F396 | K97/223348 | succeeded |
| cg169-condproject65-d2048-65x4-u1024-tok | train34 | R20 | D | D21 | d2048 | ctx65k | F446 | K101/223860 | succeeded |
| cg169-condproject65-d2048-65x4-u2048-tok | train34 | R20 | D | D21 | d2048 | ctx65k | F446 | K101/224884 | succeeded |
| cg169-condproject65-d2048-65x4-u512-tok | train34 | R20 | D | D21 | d2048 | ctx65k | F446 | K102/223348 | succeeded |
| cg169-condrb262-d2048-65ih-a | eval19 | R21 | D | D22 | d2048 | ctx262k | F329 | K94/224884 | succeeded |
| cg169-cost-d2048-65x16gr-u512-a | train25 | R20 | W | D02 | d2048 | ctx65k | F345 | K97/223348 | succeeded |
| cg169-crossbooks262-d1024-262x16chunk-u64-a | train56 | R28 | M | D07 | d1024 | ctx262k | F325 | K08/31128 | succeeded |
| cg169-crossbooks262-d1024-262x16chunkmean-u64-a | train56 | R28 | TM | D07 | d1024 | ctx262k | F521 | K08/31128 | succeeded |
| cg169-crossbooks262-d1024-262x16contrast-u64-g125-a | train58 | R34 | HC | D07 | d1024 | ctx262k | F524 | K05/31128 | succeeded |
| cg169-crossbooks262-d1024-262x16dir-u128-a | train54 | R28 | M | D07 | d1024 | ctx262k | F325 | K05/31192 | succeeded |
| cg169-crossbooks262-d1024-262x16dir-u16-a | train54 | R28 | M | D07 | d1024 | ctx262k | F325 | K05/31080 | succeeded |
| cg169-crossbooks262-d1024-262x16dir-u2-a | train54 | R28 | M | D07 | d1024 | ctx262k | F325 | K05/31066 | succeeded |
| cg169-crossbooks262-d1024-262x16dir-u254-a | train54 | R28 | M | D07 | d1024 | ctx262k | F325 | K05/31318 | succeeded |
| cg169-crossbooks262-d1024-262x16dir-u32-a | train54 | R28 | M | D07 | d1024 | ctx262k | F325 | K05/31096 | succeeded |
| cg169-crossbooks262-d1024-262x16dir-u4-a | train54 | R28 | M | D07 | d1024 | ctx262k | F325 | K05/31068 | succeeded |
| cg169-crossbooks262-d1024-262x16dir-u64-a | train54 | R28 | M | D07 | d1024 | ctx262k | F325 | K05/31128 | succeeded |
| cg169-crossbooks262-d1024-262x16dir-u8-a | train54 | R28 | M | D07 | d1024 | ctx262k | F325 | K05/31072 | succeeded |
| cg169-crossbooks262-d1024-262x16dirmean-u254-a | train54 | R28 | TM | D07 | d1024 | ctx262k | F535 | K05/31318 | succeeded |
| cg169-crossbooks262-d1024-262x16dirmean-u64-a | train54 | R28 | TM | D07 | d1024 | ctx262k | F521 | K05/31128 | succeeded |
| cg169-crossbooks262-d1024-262x16pool-u64-a | train65 | R28 | M | D07 | d1024 | ctx262k | F325 | K09/31128 | succeeded |
| cg169-crossbooks262-d1024-262x16poolmean-u64-a | train65 | R28 | TM | D07 | d1024 | ctx262k | F521 | K09/31128 | succeeded |
| cg169-crossbooks262-d1024-262x16reverse-u64-a | train69 | R28 | M | D07 | d1024 | ctx262k | F325 | K42/31181 | running |
| cg169-crossbooks262-d1024-262x16reversealignedmean-u64-a | train69 | R28 | TM | D07 | d1024 | ctx262k | F526 | K42/31181 | running |
| cg169-crossbooks262-d1024-262x16reversemean-u64-a | train69 | R28 | TM | D07 | d1024 | ctx262k | F538 | K42/31181 | running |
| cg169-crossbooks262-d1024-262x16split-u64-a | train61 | R28 | M | D07 | d1024 | ctx262k | F325 | K07/31181 | succeeded |
| cg169-crossbooks262-d1024-262x16splitalignedmean-u64-a | train62 | R28 | TM | D07 | d1024 | ctx262k | F529 | K07/31181 | succeeded |
| cg169-crossbooks262-d1024-262x16splitmean-u64-a | train61 | R28 | TM | D07 | d1024 | ctx262k | F541 | K07/31181 | succeeded |
| cg169-crossbooks262-d1024-262x16transfer-u64-cut-g100-a | train60 | R34 | HT | D07 | d1024 | ctx262k | F515 | K05/31128 | succeeded |
| cg169-crossbooks262-d1024-262x16transfer-u64-cut-g50-a | train60 | R34 | HT | D07 | d1024 | ctx262k | F512 | K05/31128 | succeeded |
| cg169-crossbooks262-d1024-262x16transfer-u64-matched-g50-a | train60 | R34 | HT | D07 | d1024 | ctx262k | F518 | K05/31128 | succeeded |
| cg169-crossbooks262-d1024-65dir-a | train54 | R28 | M | D07 | d1024 | ctx262k | F325 | K40/31064 | succeeded |
| cg169-crossbooks262-d1024-65dir-u768-a | train54 | R28 | M | D07 | d1024 | ctx262k | F325 | K40/31320 | succeeded |
| cg169-crossbooks262-d1024-65matched-u64-a | train57 | R28 | M | D07 | d1024 | ctx262k | F325 | K39/31234 | succeeded |
| cg169-crossbooks262-d1024-65matchedmean-u64-a | train57 | R28 | TM | D07 | d1024 | ctx262k | F532 | K39/31234 | succeeded |
| cg169-crossbooks262-d1536-262x16chunk-u128-a | train56 | R34 | M | D07 | d1536 | ctx262k | F325 | K61/92559 | succeeded |
| cg169-crossbooks262-d1536-262x16chunk-u64-a | train56 | R34 | M | D07 | d1536 | ctx262k | F325 | K61/92495 | succeeded |
| cg169-crossbooks262-d1536-262x16chunkmean-u128-a | train56 | R34 | TM | D07 | d1536 | ctx262k | F563 | K61/92559 | succeeded |
| cg169-crossbooks262-d1536-262x16chunkmean-u64-a | train56 | R34 | TM | D07 | d1536 | ctx262k | F557 | K61/92495 | succeeded |
| cg169-crossbooks262-d1536-262x16contrast-u64-g125-a | train58 | R18 | HC | D07 | d1536 | ctx262k | F560 | K65/92495 | succeeded |
| cg169-crossbooks262-d1536-262x16dir-u128-a | train54 | R34 | M | D07 | d1536 | ctx262k | F325 | K65/92559 | succeeded |
| cg169-crossbooks262-d1536-262x16dir-u16-a | train54 | R34 | M | D07 | d1536 | ctx262k | F325 | K65/92447 | succeeded |
| cg169-crossbooks262-d1536-262x16dir-u256-a | train54 | R34 | M | D07 | d1536 | ctx262k | F325 | K65/92687 | succeeded |
| cg169-crossbooks262-d1536-262x16dir-u32-a | train54 | R34 | M | D07 | d1536 | ctx262k | F325 | K65/92463 | succeeded |
| cg169-crossbooks262-d1536-262x16dir-u4-a | train54 | R34 | M | D07 | d1536 | ctx262k | F325 | K65/92435 | succeeded |
| cg169-crossbooks262-d1536-262x16dir-u512-a | train54 | R34 | M | D07 | d1536 | ctx262k | F325 | K65/92943 | succeeded |
| cg169-crossbooks262-d1536-262x16dir-u64-a | train54 | R34 | M | D07 | d1536 | ctx262k | F325 | K65/92495 | succeeded |
| cg169-crossbooks262-d1536-262x16dir-u754-a | train54 | R34 | M | D07 | d1536 | ctx262k | F325 | K65/93185 | succeeded |
| cg169-crossbooks262-d1536-262x16dir-u8-a | train54 | R34 | M | D07 | d1536 | ctx262k | F325 | K65/92439 | succeeded |
| cg169-crossbooks262-d1536-262x16dirmean-u128-a | train54 | R34 | TM | D07 | d1536 | ctx262k | F563 | K65/92559 | succeeded |
| cg169-crossbooks262-d1536-262x16dirmean-u64-a | train54 | R34 | TM | D07 | d1536 | ctx262k | F557 | K65/92495 | succeeded |
| cg169-crossbooks262-d1536-262x16dirmean-u754-a | train54 | R34 | TM | D07 | d1536 | ctx262k | F581 | K65/93185 | running |
| cg169-crossbooks262-d1536-262x16pool-u64-a | train65 | R34 | M | D07 | d1536 | ctx262k | F325 | K63/92495 | running |
| cg169-crossbooks262-d1536-262x16poolmean-u64-a | train65 | R34 | TM | D07 | d1536 | ctx262k | F557 | K63/92495 | running |
| cg169-crossbooks262-d1536-262x16split-u128-a | train61 | R34 | M | D07 | d1536 | ctx262k | F325 | K64/92659 | running |
| cg169-crossbooks262-d1536-262x16split-u64-a | train61 | R34 | M | D07 | d1536 | ctx262k | F325 | K62/92545 | succeeded |
| cg169-crossbooks262-d1536-262x16splitalignedmean-u128-a | train62 | R34 | TM | D07 | d1536 | ctx262k | F572 | K64/92659 | running |
| cg169-crossbooks262-d1536-262x16splitalignedmean-u64-a | train62 | R34 | TM | D07 | d1536 | ctx262k | F566 | K62/92545 | succeeded |
| cg169-crossbooks262-d1536-262x16splitmean-u128-a | train61 | R34 | TM | D07 | d1536 | ctx262k | F587 | K64/92659 | running |
| cg169-crossbooks262-d1536-262x16splitmean-u64-a | train61 | R34 | TM | D07 | d1536 | ctx262k | F578 | K62/92545 | succeeded |
| cg169-crossbooks262-d1536-262x16transfer-u64-cut-g100-a | train60 | R18 | HT | D07 | d1536 | ctx262k | F551 | K65/92495 | succeeded |
| cg169-crossbooks262-d1536-262x16transfer-u64-cut-g50-a | train60 | R18 | HT | D07 | d1536 | ctx262k | F548 | K65/92495 | succeeded |
| cg169-crossbooks262-d1536-262x16transfer-u64-matched-g50-a | train60 | R18 | HT | D07 | d1536 | ctx262k | F554 | K65/92495 | succeeded |
| cg169-crossbooks262-d1536-65dir-a | train54 | R34 | M | D07 | d1536 | ctx262k | F325 | K71/92431 | succeeded |
| cg169-crossbooks262-d1536-65dir-u1792-a | train54 | R34 | M | D07 | d1536 | ctx262k | F325 | K71/92559 | succeeded |
| cg169-crossbooks262-d1536-65dir-u2048-a | train54 | R34 | M | D07 | d1536 | ctx262k | F325 | K71/92815 | succeeded |
| cg169-crossbooks262-d1536-65matched-u128-a | train57 | R34 | M | D07 | d1536 | ctx262k | F325 | K70/92758 | succeeded |
| cg169-crossbooks262-d1536-65matched-u64-a | train57 | R34 | M | D07 | d1536 | ctx262k | F325 | K70/92595 | succeeded |
| cg169-crossbooks262-d1536-65matchedmean-u128-a | train57 | R34 | TM | D07 | d1536 | ctx262k | F575 | K70/92758 | succeeded |
| cg169-crossbooks262-d1536-65matchedmean-u64-a | train57 | R34 | TM | D07 | d1536 | ctx262k | F569 | K70/92595 | succeeded |
| cg169-crossbooks262-d2048-262x16ih-u128-a | eval11 | R20 | M | D07 | d2048 | ctx262k | F319 | K87/225012 | succeeded |
| cg169-crossbooks262-d2048-262x16ih-u32-a | eval11 | R20 | M | D07 | d2048 | ctx262k | F319 | K90/224916 | succeeded |
| cg169-crossbooks262-d768-262x16chunk-u64-a | train56 | R24 | M | D07 | d768 | ctx262k | F325 | K135/11740 | succeeded |
| cg169-crossbooks262-d768-262x16chunkmean-u64-a | train56 | R24 | TM | D07 | d768 | ctx262k | F460 | K135/11740 | succeeded |
| cg169-crossbooks262-d768-262x16contrast-u64-g125-a | train58 | R28 | HC | D07 | d768 | ctx262k | F464 | K136/11740 | succeeded |
| cg169-crossbooks262-d768-262x16contrast-u64-g150-a | train58 | R28 | HC | D07 | d768 | ctx262k | F467 | K136/11740 | succeeded |
| cg169-crossbooks262-d768-262x16dir-u1-a | train54 | R24 | M | D07 | d768 | ctx262k | F325 | K136/11677 | succeeded |
| cg169-crossbooks262-d768-262x16dir-u16-a | train54 | R24 | M | D07 | d768 | ctx262k | F325 | K136/11692 | succeeded |
| cg169-crossbooks262-d768-262x16dir-u2-a | train54 | R24 | M | D07 | d768 | ctx262k | F325 | K136/11678 | succeeded |
| cg169-crossbooks262-d768-262x16dir-u32-a | train54 | R24 | M | D07 | d768 | ctx262k | F325 | K136/11708 | succeeded |
| cg169-crossbooks262-d768-262x16dir-u4-a | train54 | R24 | M | D07 | d768 | ctx262k | F325 | K136/11680 | succeeded |
| cg169-crossbooks262-d768-262x16dir-u64-a | train54 | R24 | M | D07 | d768 | ctx262k | F325 | K136/11740 | succeeded |
| cg169-crossbooks262-d768-262x16dir-u8-a | train54 | R24 | M | D07 | d768 | ctx262k | F325 | K136/11684 | succeeded |
| cg169-crossbooks262-d768-262x16dir-u95-a | train54 | R24 | M | D07 | d768 | ctx262k | F325 | K136/11771 | succeeded |
| cg169-crossbooks262-d768-262x16dirmean-u64-a | train54 | R24 | TM | D07 | d768 | ctx262k | F460 | K136/11740 | succeeded |
| cg169-crossbooks262-d768-262x16dirmean-u95-a | train54 | R24 | TM | D07 | d768 | ctx262k | F474 | K136/11771 | succeeded |
| cg169-crossbooks262-d768-262x16reverse-u64-a | train69 | R24 | M | D07 | d768 | ctx262k | F325 | K183/11791 | succeeded |
| cg169-crossbooks262-d768-262x16reversealignedmean-u64-a | train69 | R24 | TM | D07 | d768 | ctx262k | F471 | K183/11791 | succeeded |
| cg169-crossbooks262-d768-262x16reversemean-u64-a | train69 | R24 | TM | D07 | d768 | ctx262k | F482 | K183/11791 | succeeded |
| cg169-crossbooks262-d768-262x16split-u64-a | train61 | R24 | M | D07 | d768 | ctx262k | F325 | K134/11791 | succeeded |
| cg169-crossbooks262-d768-262x16splitalignedmean-u64-a | train62 | R24 | TM | D07 | d768 | ctx262k | F476 | K134/11791 | succeeded |
| cg169-crossbooks262-d768-262x16splitmean-u64-a | train61 | R24 | TM | D07 | d768 | ctx262k | F485 | K134/11791 | succeeded |
| cg169-crossbooks262-d768-262x16transfer-u64-cut-g100-a | train60 | R28 | HT | D07 | d768 | ctx262k | F454 | K136/11740 | succeeded |
| cg169-crossbooks262-d768-262x16transfer-u64-cut-g50-a | train60 | R28 | HT | D07 | d768 | ctx262k | F451 | K136/11740 | succeeded |
| cg169-crossbooks262-d768-262x16transfer-u64-matched-g50-a | train60 | R28 | HT | D07 | d768 | ctx262k | F457 | K136/11740 | succeeded |
| cg169-crossbooks262-d768-65dir-a | train54 | R24 | M | D07 | d768 | ctx262k | F325 | K182/11676 | succeeded |
| cg169-crossbooks262-d768-65dir-u384-a | train54 | R24 | M | D07 | d768 | ctx262k | F325 | K182/11804 | succeeded |
| cg169-crossbooks262-d768-65dir-u512-a | train54 | R24 | M | D07 | d768 | ctx262k | F325 | K182/11932 | succeeded |
| cg169-crossbooks262-d768-65matched-u64-a | train57 | R24 | M | D07 | d768 | ctx262k | F325 | K176/11842 | succeeded |
| cg169-crossbooks262-d768-65matchedmean-u64-a | train57 | R24 | TM | D07 | d768 | ctx262k | F479 | K176/11842 | succeeded |
| cg169-crossbooks262-q08-tok | eval19 | R40 | M | D07 | 0.8B | qwen | F411 | – | succeeded |
| cg169-crossbooks262-q2b-tok | eval19 | R40 | M | D07 | 2B | qwen | F412 | – | succeeded |
| cg169-crossbooks262-q35-tok | eval19 | R17 | M | D07 | 35B-A3B | qwen | F411 | – | succeeded |
| cg169-crossbooks65-q2b-tok | eval19 | R40 | M | D08 | 2B | qwen | F413 | – | succeeded |
| cg169-e16-d1024-16-a | eval1 | R39 | M | D01 | d1024 | ctx16k | – | – | failed |
| cg169-e16-d1024-16-b | eval2 | R39 | M | D01 | d1024 | ctx16k | F12 | – | succeeded |
| cg169-e16-d1024-262-a | eval1 | R39 | M | D01 | d1024 | ctx262k | – | – | failed |
| cg169-e16-d1024-262-b | eval2 | R39 | M | D01 | d1024 | ctx262k | F12 | – | succeeded |
| cg169-e16-d1024-4-a | eval1 | R39 | M | D01 | d1024 | ctx4k | – | – | failed |
| cg169-e16-d1024-4-b | eval2 | R39 | M | D01 | d1024 | ctx4k | F12 | – | succeeded |
| cg169-e16-d1024-4q148-a | eval1 | R39 | M | D01 | d1024 | ctx4k | F316 | – | failed |
| cg169-e16-d1024-4q148-b | eval2 | R39 | M | D01 | d1024 | ctx4k | F317 | – | succeeded |
| cg169-e16-d1024-65-a | eval1 | R39 | M | D01 | d1024 | ctx65k | – | – | failed |
| cg169-e16-d1024-65-b | eval2 | R39 | M | D01 | d1024 | ctx65k | F12 | – | succeeded |
| cg169-e16-d1536-16-a | eval5 | R31 | M | D01 | d1536 | ctx16k | F12 | – | succeeded |
| cg169-e16-d1536-262-a | eval5 | R31 | M | D01 | d1536 | ctx262k | F12 | – | succeeded |
| cg169-e16-d1536-4-a | eval3 | R31 | M | D01 | d1536 | ctx4k | F12 | – | succeeded |
| cg169-e16-d1536-4q148-a | eval3 | R31 | M | D01 | d1536 | ctx4k | F317 | – | succeeded |
| cg169-e16-d1536-65-a | eval5 | R31 | M | D01 | d1536 | ctx65k | F12 | – | succeeded |
| cg169-e16-d2048-4-a | eval3 | R20 | M | D01 | d2048 | ctx4k | – | – | succeeded |
| cg169-e16-d2048-4q148-a | eval6 | R20 | M | D01 | d2048 | ctx4k | F316 | – | succeeded |
| cg169-e16-d512-16-a | eval1 | R39 | M | D01 | d512 | ctx16k | – | – | succeeded |
| cg169-e16-d512-262-a | eval1 | R39 | M | D01 | d512 | ctx262k | – | – | succeeded |
| cg169-e16-d512-4-a | eval1 | R39 | M | D01 | d512 | ctx4k | – | – | succeeded |
| cg169-e16-d512-4q148-a | eval1 | R39 | M | D01 | d512 | ctx4k | F316 | – | succeeded |
| cg169-e16-d512-65-a | eval1 | R39 | M | D01 | d512 | ctx65k | – | – | succeeded |
| cg169-e16-d768-16-a | eval1 | R39 | M | D01 | d768 | ctx16k | – | – | succeeded |
| cg169-e16-d768-262-a | eval1 | R39 | M | D01 | d768 | ctx262k | – | – | succeeded |
| cg169-e16-d768-4-a | eval1 | R39 | M | D01 | d768 | ctx4k | – | – | succeeded |
| cg169-e16-d768-4q148-a | eval1 | R39 | M | D01 | d768 | ctx4k | F316 | – | succeeded |
| cg169-e16-d768-65-a | eval1 | R39 | M | D01 | d768 | ctx65k | – | – | succeeded |
| cg169-e16-q08-a | eval1 | R41 | M | D01 | 0.8B | qwen | – | – | failed |
| cg169-e16-q08-b | eval1 | R40 | M | D01 | 0.8B | qwen | – | – | failed |
| cg169-e16-q08-c | eval2 | R40 | M | D01 | 0.8B | qwen | – | – | succeeded |
| cg169-e16-q2b-a | eval2 | R27 | M | D01 | 2B | qwen | – | – | succeeded |
| cg169-e16-q35-a | eval7 | R16 | M | D01 | 35B-A3B | qwen | F08 | – | succeeded |
| cg169-e16-q9b-a | eval2 | R27 | M | D01 | 9B | qwen | – | – | succeeded |
| cg169-e65-d1024-16-a | eval4 | R39 | M | D02 | d1024 | ctx16k | F428 | – | succeeded |
| cg169-e65-d1024-262-a | eval4 | R39 | M | D02 | d1024 | ctx262k | F428 | – | succeeded |
| cg169-e65-d1024-4-a | eval4 | R39 | M | D02 | d1024 | ctx4k | F428 | – | succeeded |
| cg169-e65-d1024-65-a | eval4 | R39 | M | D02 | d1024 | ctx65k | F428 | – | succeeded |
| cg169-e65-d1536-16-a | eval5 | R31 | M | D02 | d1536 | ctx16k | F428 | – | succeeded |
| cg169-e65-d1536-262-a | eval5 | R31 | M | D02 | d1536 | ctx262k | F428 | – | succeeded |
| cg169-e65-d1536-4-a | eval4 | R31 | M | D02 | d1536 | ctx4k | F428 | – | succeeded |
| cg169-e65-d1536-65-a | eval5 | R31 | M | D02 | d1536 | ctx65k | F428 | – | succeeded |
| cg169-e65-d2048-4-a | eval4 | R20 | M | D02 | d2048 | ctx4k | F428 | – | succeeded |
| cg169-e65-d512-16-a | eval2 | R39 | M | D02 | d512 | ctx16k | F428 | – | succeeded |
| cg169-e65-d512-262-a | eval2 | R39 | M | D02 | d512 | ctx262k | F428 | – | succeeded |
| cg169-e65-d512-4-a | eval2 | R39 | M | D02 | d512 | ctx4k | F428 | – | succeeded |
| cg169-e65-d512-65-a | eval2 | R39 | M | D02 | d512 | ctx65k | F428 | – | succeeded |
| cg169-e65-d768-16-a | eval2 | R39 | M | D02 | d768 | ctx16k | F428 | – | succeeded |
| cg169-e65-d768-262-a | eval2 | R39 | M | D02 | d768 | ctx262k | F428 | – | succeeded |
| cg169-e65-d768-4-a | eval2 | R39 | M | D02 | d768 | ctx4k | F428 | – | succeeded |
| cg169-e65-d768-65-a | eval2 | R39 | M | D02 | d768 | ctx65k | F428 | – | succeeded |
| cg169-e65-q08-a | eval2 | R40 | M | D02 | 0.8B | qwen | F428 | – | failed |
| cg169-e65-q08-b | eval5 | R40 | M | D02 | 0.8B | qwen | F428 | – | succeeded |
| cg169-e65-q2b-a | eval2 | R40 | M | D02 | 2B | qwen | F428 | – | failed |
| cg169-e65-q2b-b | eval5 | R40 | M | D02 | 2B | qwen | F428 | – | succeeded |
| cg169-e65-q2b-tok | eval11 | R40 | M | D02 | 2B | qwen | F426 | – | succeeded |
| cg169-e65-q35-a | eval11 | R16 | M | D02 | 35B-A3B | qwen | F10 | – | succeeded |
| cg169-e65-q35-tok | eval11 | R16 | M | D02 | 35B-A3B | qwen | F426 | – | succeeded |
| cg169-eB262-q2b-a | eval8 | R40 | M | D13 | 2B | qwen | – | – | succeeded |
| cg169-eH16-d2048-16x16g-u2048-a | eval11 | R20 | M | D11 | d2048 | ctx16k | F309 | K84/222836 | succeeded |
| cg169-eH16-d2048-16x16g-u256-a | eval11 | R20 | M | D11 | d2048 | ctx16k | F309 | K84/221044 | succeeded |
| cg169-eH16-d2048-16x4-u2048-a | eval11 | R20 | M | D11 | d2048 | ctx16k | F427 | K86/222836 | succeeded |
| cg169-eH16-d2048-16x4-u256-a | eval11 | R20 | M | D11 | d2048 | ctx16k | F427 | K86/221044 | succeeded |
| cg169-eH16-q2b-a | eval11 | R40 | M | D11 | 2B | qwen | F427 | – | succeeded |
| cg169-eH16-q35-a | eval11 | R16 | M | D11 | 35B-A3B | qwen | F427 | – | succeeded |
| cg169-eH65-q08-a | eval6 | R40 | M | D12 | 0.8B | qwen | – | – | succeeded |
| cg169-eH65-q2b-a | eval6 | R40 | M | D12 | 2B | qwen | – | – | succeeded |
| cg169-ea65-d1024-16-a | eval5 | R39 | M | D03 | d1024 | ctx16k | – | – | succeeded |
| cg169-ea65-d1024-262-a | eval5 | R39 | M | D03 | d1024 | ctx262k | – | – | succeeded |
| cg169-ea65-d1024-4-a | eval5 | R39 | M | D03 | d1024 | ctx4k | – | – | succeeded |
| cg169-ea65-d1024-65-a | eval5 | R39 | M | D03 | d1024 | ctx65k | – | – | succeeded |
| cg169-ea65-d1536-16-a | eval5 | R31 | M | D03 | d1536 | ctx16k | – | – | succeeded |
| cg169-ea65-d1536-262-a | eval5 | R31 | M | D03 | d1536 | ctx262k | – | – | succeeded |
| cg169-ea65-d1536-4-a | eval5 | R31 | M | D03 | d1536 | ctx4k | – | – | succeeded |
| cg169-ea65-d1536-65-a | eval5 | R31 | M | D03 | d1536 | ctx65k | – | – | succeeded |
| cg169-ea65-d512-16-a | eval5 | R39 | M | D03 | d512 | ctx16k | – | – | succeeded |
| cg169-ea65-d512-262-a | eval5 | R39 | M | D03 | d512 | ctx262k | – | – | succeeded |
| cg169-ea65-d512-4-a | eval5 | R39 | M | D03 | d512 | ctx4k | – | – | succeeded |
| cg169-ea65-d512-65-a | eval5 | R39 | M | D03 | d512 | ctx65k | – | – | succeeded |
| cg169-ea65-d768-16-a | eval5 | R39 | M | D03 | d768 | ctx16k | – | – | succeeded |
| cg169-ea65-d768-262-a | eval5 | R39 | M | D03 | d768 | ctx262k | – | – | succeeded |
| cg169-ea65-d768-4-a | eval5 | R39 | M | D03 | d768 | ctx4k | – | – | succeeded |
| cg169-ea65-d768-65-a | eval5 | R39 | M | D03 | d768 | ctx65k | – | – | succeeded |
| cg169-ea65-q08-a | eval5 | R40 | M | D03 | 0.8B | qwen | – | – | succeeded |
| cg169-ea65-q2b-a | eval5 | R40 | M | D03 | 2B | qwen | – | – | succeeded |
| cg169-eh65-d1024-65x16gd4k-u128-a | eval11 | R39 | M | D12 | d1024 | ctx65k | F332 | K40/30680 | succeeded |
| cg169-eh65-d1024-65x16gd4kcap1p15m-u128-a | eval11 | R39 | M | D12 | d1024 | ctx65k | F332 | K23/30680 | succeeded |
| cg169-eh65-d1024-65x16gd4kcap1p35m-u128-a | eval11 | R39 | M | D12 | d1024 | ctx65k | F332 | K18/30680 | succeeded |
| cg169-eh65-d1024-65x16gd4kgattn2-u128-a | eval11 | R39 | M | D12 | d1024 | ctx65k | F332 | K20/30680 | succeeded |
| cg169-eh65-d1024-65x16gd4kgattn4-u128-a | eval11 | R39 | M | D12 | d1024 | ctx65k | F332 | K21/30680 | succeeded |
| cg169-eh65-d1024-65x16gd4kpeerhalf-u128-a | train40 | R39 | Z | D12 | d1024 | ctx65k | F85 | K24/30680 | succeeded |
| cg169-eh65-d1024-65x16gd4kqb-u128-a | eval11 | R39 | M | D12 | d1024 | ctx65k | F332 | K19/30680 | succeeded |
| cg169-eh65-d768-65x16gd4k-u128-a | eval11 | R39 | M | D12 | d768 | ctx65k | F332 | K182/11548 | succeeded |
| cg169-eh65-d768-65x16gd4kcap1p35-u128-a | eval11 | R39 | M | D12 | d768 | ctx65k | F332 | K141/11548 | succeeded |
| cg169-eh65-d768-65x16gd4kgattn2-u128-a | eval11 | R39 | M | D12 | d768 | ctx65k | F332 | K151/11548 | succeeded |
| cg169-eh65-d768-65x16gd4kgattn4-u128-a | eval11 | R39 | M | D12 | d768 | ctx65k | F332 | K152/11548 | succeeded |
| cg169-eh65-d768-65x16gd4kpeerhalf-u128-a | train40 | R39 | Z | D12 | d768 | ctx65k | F104 | K157/11548 | succeeded |
| cg169-eh65-d768-65x16gd4kqb-u128-a | eval11 | R39 | M | D12 | d768 | ctx65k | F332 | K149/11548 | succeeded |
| cg169-eh65-q2b-tok | eval11 | R40 | M | D12 | 2B | qwen | F419 | – | succeeded |
| cg169-eh65-q35-tok | eval11 | R16 | M | D12 | 35B-A3B | qwen | F419 | – | succeeded |
| cg169-ep65-d1024-65x16gd4k-u128-a | eval11 | R39 | M | D19 | d1024 | ctx65k | F336 | K40/30680 | succeeded |
| cg169-ep65-d1024-65x16gd4kcap1p15m-u128-a | eval11 | R39 | M | D19 | d1024 | ctx65k | F336 | K23/30680 | succeeded |
| cg169-ep65-d1024-65x16gd4kcap1p35m-u128-a | eval11 | R39 | M | D19 | d1024 | ctx65k | F336 | K18/30680 | succeeded |
| cg169-ep65-d1024-65x16gd4kgattn2-u128-a | eval11 | R39 | M | D19 | d1024 | ctx65k | F336 | K20/30680 | succeeded |
| cg169-ep65-d1024-65x16gd4kgattn4-u128-a | eval11 | R39 | M | D19 | d1024 | ctx65k | F336 | K21/30680 | succeeded |
| cg169-ep65-d1024-65x16gd4kpeerhalf-u128-a | train40 | R39 | Z | D19 | d1024 | ctx65k | F87 | K24/30680 | succeeded |
| cg169-ep65-d1024-65x16gd4kqb-u128-a | eval11 | R39 | M | D19 | d1024 | ctx65k | F336 | K19/30680 | succeeded |
| cg169-ep65-d768-65x16gd4k-u128-a | eval11 | R39 | M | D19 | d768 | ctx65k | F336 | K182/11548 | succeeded |
| cg169-ep65-d768-65x16gd4kcap1p35-u128-a | eval11 | R39 | M | D19 | d768 | ctx65k | F336 | K141/11548 | succeeded |
| cg169-ep65-d768-65x16gd4kgattn2-u128-a | eval11 | R39 | M | D19 | d768 | ctx65k | F336 | K151/11548 | succeeded |
| cg169-ep65-d768-65x16gd4kgattn4-u128-a | eval11 | R39 | M | D19 | d768 | ctx65k | F336 | K152/11548 | succeeded |
| cg169-ep65-d768-65x16gd4kpeerhalf-u128-a | train40 | R39 | Z | D19 | d768 | ctx65k | F106 | K157/11548 | succeeded |
| cg169-ep65-d768-65x16gd4kqb-u128-a | eval11 | R39 | M | D19 | d768 | ctx65k | F336 | K149/11548 | succeeded |
| cg169-ep65-q2b-tok | eval11 | R40 | M | D19 | 2B | qwen | F445 | – | succeeded |
| cg169-ep65-q35-tok | eval11 | R16 | M | D19 | 35B-A3B | qwen | F445 | – | succeeded |
| cg169-fresh262-d1536-262x16chunkmean-u64-a | train56 | R34 | TM | D09 | d1536 | ctx262k | F559 | K61/92495 | succeeded |
| cg169-fresh262-d1536-262x16dirmean-u64-a | train54 | R34 | TM | D09 | d1536 | ctx262k | F559 | K65/92495 | succeeded |
| cg169-fresh262-d1536-262x16transfer-u64-cut-g50-a | train60 | R18 | HT | D09 | d1536 | ctx262k | F550 | K65/92495 | succeeded |
| cg169-fresh262-d1536-65dir-a | train54 | R34 | M | D09 | d1536 | ctx262k | F334 | K71/92431 | succeeded |
| cg169-fresh262-d1536-65matchedmean-u64-a | train57 | R34 | TM | D09 | d1536 | ctx262k | F571 | K70/92595 | succeeded |
| cg169-fresh262-q2b-tok | eval19 | R36 | M | D09 | 2B | qwen | F443 | – | succeeded |
| cg169-fresh65-q2b-tok | eval19 | R36 | M | D10 | 2B | qwen | F445 | – | succeeded |
| cg169-ga65-d768-high-u128-a | adapter4 | R31 | GS | D02 | d768 | ctx65k | F01 | K182/11548 | succeeded |
| cg169-ga65-d768-high-u32-a | adapter4 | R31 | GS | D02 | d768 | ctx65k | F02 | K182/11548 | succeeded |
| cg169-ga65-d768-high-u512-a | adapter4 | R31 | GS | D02 | d768 | ctx65k | F03 | K182/11548 | succeeded |
| cg169-ga65-d768-low-u0-a | adapter4 | R31 | GS | D02 | d768 | ctx65k | F04 | K182/11548 | succeeded |
| cg169-ga65-d768-low-u128-a | adapter4 | R31 | GS | D02 | d768 | ctx65k | F05 | K182/11548 | succeeded |
| cg169-ga65-d768-low-u32-a | adapter4 | R31 | GS | D02 | d768 | ctx65k | F06 | K182/11548 | succeeded |
| cg169-ga65-d768-low-u512-a | adapter4 | R31 | GS | D02 | d768 | ctx65k | F07 | K182/11548 | succeeded |
| cg169-h65-d1536-16-a | eval6 | R31 | M | D12 | d1536 | ctx16k | – | – | succeeded |
| cg169-h65-d1536-16l200-a | eval6 | R31 | M | D12 | d1536 | ctx16k | F65 | – | succeeded |
| cg169-h65-d1536-65-a | eval6 | R31 | M | D12 | d1536 | ctx65k | – | – | succeeded |
| cg169-head65-d1024-65x16gr-u1024-a | head1 | R39 | J | D02 | d1024 | ctx65k | F371 | K17/40536 | succeeded |
| cg169-head65-d2048-65x16gr-u512-a | head1 | R20 | J | D02 | d2048 | ctx65k | F371 | K97/223348 | succeeded |
| cg169-head65-d768-65x4gr-u128-a | head1 | R39 | J | D02 | d768 | ctx65k | F371 | K187/14897 | succeeded |
| cg169-ib262-d1024-262x4-u254-all25-a | eval16 | R31 | Z | D13 | d1024 | ctx262k | F31 | K11/41195 | succeeded |
| cg169-ib262-d1024-262x4-u254-all50-a | eval16 | R31 | Z | D13 | d1024 | ctx262k | F32 | K11/41195 | succeeded |
| cg169-ib262-d1024-262x4-u254-all75-a | eval16 | R31 | Z | D13 | d1024 | ctx262k | F33 | K11/41195 | succeeded |
| cg169-ib262-d1024-262x4-u254-all75e100-a | eval16 | R31 | Z | D13 | d1024 | ctx262k | F34 | K11/41195 | succeeded |
| cg169-ib262-d1024-262x4-u254-all75l150-a | eval16 | R31 | Z | D13 | d1024 | ctx262k | F37 | K11/41195 | succeeded |
| cg169-ib262-d1536-262x16g-u754-all75-a | eval16 | R31 | Z | D13 | d1536 | ctx262k | F35 | K66/122385 | succeeded |
| cg169-ib262-d1536-262x16g-u754-all75e100-a | eval16 | R31 | Z | D13 | d1536 | ctx262k | F34 | K66/122385 | succeeded |
| cg169-ib262-d1536-262x4-u128-all75-a | eval16 | R31 | Z | D13 | d1536 | ctx262k | F33 | K67/121759 | succeeded |
| cg169-ib262-d1536-262x4-u256-all75-a | eval16 | R31 | Z | D13 | d1536 | ctx262k | F33 | K67/121887 | succeeded |
| cg169-ib262-d1536-262x4-u256-all75e100-a | eval16 | R31 | Z | D13 | d1536 | ctx262k | F34 | K67/121887 | succeeded |
| cg169-ib262-d1536-262x4-u256-all75l150-a | eval16 | R31 | Z | D13 | d1536 | ctx262k | F37 | K67/121887 | succeeded |
| cg169-ib262-d1536-262x4-u512-all75-a | eval16 | R31 | Z | D13 | d1536 | ctx262k | F33 | K67/122143 | succeeded |
| cg169-ib262-d1536-262x4-u754-all75-a | eval16 | R31 | Z | D13 | d1536 | ctx262k | F33 | K67/122385 | succeeded |
| cg169-ib262-d1536-262x4-u754-all75e100-a | eval16 | R31 | Z | D13 | d1536 | ctx262k | F34 | K67/122385 | succeeded |
| cg169-ib262-d2048-262x16ih-u128-all75-a | train41 | R20 | Z | D13 | d2048 | ctx262k | F100 | K87/225012 | succeeded |
| cg169-ib262-d2048-262x16ih-u32-all75-a | train41 | R20 | Z | D13 | d2048 | ctx262k | F100 | K90/224916 | succeeded |
| cg169-ib262-d768-262x4-u95-all50-a | eval16 | R39 | Z | D13 | d768 | ctx262k | F32 | K138/15398 | succeeded |
| cg169-ib262-d768-262x4-u95-all75-a | eval16 | R39 | Z | D13 | d768 | ctx262k | F33 | K138/15398 | succeeded |
| cg169-ib262-d768-262x4-u95-all75e100-a | eval16 | R39 | Z | D13 | d768 | ctx262k | F34 | K138/15398 | succeeded |
| cg169-ib262-d768-262x4-u95-all75l100-a | eval16 | R39 | Z | D13 | d768 | ctx262k | F36 | K138/15398 | succeeded |
| cg169-ib262-d768-262x4-u95-all75l150-a | eval16 | R39 | Z | D13 | d768 | ctx262k | F37 | K138/15398 | succeeded |
| cg169-ib262-d768-262x4-u95-all75l200-a | eval16 | R39 | Z | D13 | d768 | ctx262k | F38 | K138/15398 | succeeded |
| cg169-ib262-d768-262x4-u95-attention100-a | eval16 | R39 | Z | D13 | d768 | ctx262k | F39 | K138/15398 | succeeded |
| cg169-icrossbooks262-d2048-262x16ih-u128-all62-a | train41 | R20 | Z | D07 | d2048 | ctx262k | F97 | K87/225012 | succeeded |
| cg169-icrossbooks262-d2048-262x16ih-u128-all75-a | train41 | R20 | Z | D07 | d2048 | ctx262k | F100 | K87/225012 | succeeded |
| cg169-iproject262-d2048-262x16ih-u128-all62-a | train41 | R20 | Z | D20 | d2048 | ctx262k | F97 | K87/225012 | succeeded |
| cg169-iproject262-d2048-262x16ih-u128-all75-a | train41 | R20 | Z | D20 | d2048 | ctx262k | F100 | K87/225012 | succeeded |
| cg169-irb262-d1024-262x4-u254-all25-a | eval16 | R31 | Z | D22 | d1024 | ctx262k | F31 | K11/41195 | succeeded |
| cg169-irb262-d1024-262x4-u254-all75-a | eval16 | R31 | Z | D22 | d1024 | ctx262k | F33 | K11/41195 | succeeded |
| cg169-irb262-d1024-262x4-u254-all75e100-a | eval16 | R31 | Z | D22 | d1024 | ctx262k | F34 | K11/41195 | succeeded |
| cg169-irb262-d1024-262x4-u254-all75l150-a | eval16 | R31 | Z | D22 | d1024 | ctx262k | F37 | K11/41195 | succeeded |
| cg169-irb262-d1536-262x16g-u754-all75-a | eval16 | R31 | Z | D22 | d1536 | ctx262k | F35 | K66/122385 | succeeded |
| cg169-irb262-d1536-262x16g-u754-all75e100-a | eval16 | R31 | Z | D22 | d1536 | ctx262k | F34 | K66/122385 | succeeded |
| cg169-irb262-d1536-262x4-u128-all75-a | eval16 | R31 | Z | D22 | d1536 | ctx262k | F33 | K67/121759 | succeeded |
| cg169-irb262-d1536-262x4-u256-all75-a | eval16 | R31 | Z | D22 | d1536 | ctx262k | F33 | K67/121887 | succeeded |
| cg169-irb262-d1536-262x4-u256-all75e100-a | eval16 | R31 | Z | D22 | d1536 | ctx262k | F34 | K67/121887 | succeeded |
| cg169-irb262-d1536-262x4-u256-all75l150-a | eval16 | R31 | Z | D22 | d1536 | ctx262k | F37 | K67/121887 | succeeded |
| cg169-irb262-d1536-262x4-u754-all75-a | eval16 | R31 | Z | D22 | d1536 | ctx262k | F33 | K67/122385 | succeeded |
| cg169-irb262-d1536-262x4-u754-all75e100-a | eval16 | R31 | Z | D22 | d1536 | ctx262k | F34 | K67/122385 | succeeded |
| cg169-irb262-d2048-262x16ih-u128-all75-a | train41 | R20 | Z | D22 | d2048 | ctx262k | F100 | K87/225012 | succeeded |
| cg169-irb262-d768-262x4-u95-all75-a | eval16 | R39 | Z | D22 | d768 | ctx262k | F33 | K138/15398 | succeeded |
| cg169-irb262-d768-262x4-u95-all75e100-a | eval16 | R39 | Z | D22 | d768 | ctx262k | F34 | K138/15398 | succeeded |
| cg169-irb262-d768-262x4-u95-all75l150-a | eval16 | R39 | Z | D22 | d768 | ctx262k | F37 | K138/15398 | succeeded |
| cg169-kv65-d1024-4k-clone-a | train33 | R39 | M | D02 | d1024 | ctx65k | F425 | K204/30552 | succeeded |
| cg169-kv65-d1024-4k-tied-a | train33 | R39 | M | D02 | d1024 | ctx65k | F424 | K204/30552 | succeeded |
| cg169-l16-d1024-16f4608a100-a | eval6 | R31 | M | D01 | d1024 | ctx16k | F72 | – | succeeded |
| cg169-l16-d1024-16x16-u256-a | eval11 | R39 | M | D01 | d1024 | ctx16k | F17 | K02/30808 | succeeded |
| cg169-l16-d1024-4f4608a200-a | eval6 | R39 | M | D01 | d1024 | ctx4k | F74 | – | succeeded |
| cg169-l16-d1024-4f4608a300-a | eval6 | R39 | M | D01 | d1024 | ctx4k | F76 | – | succeeded |
| cg169-l16-d1536-16f4608a100-a | eval6 | R31 | M | D01 | d1536 | ctx16k | F72 | – | succeeded |
| cg169-l16-d1536-16f8192a140-a | eval8 | R31 | M | D01 | d1536 | ctx16k | F13 | – | succeeded |
| cg169-l16-d1536-4f4608a200-a | eval6 | R31 | M | D01 | d1536 | ctx4k | F74 | – | succeeded |
| cg169-l16-d1536-4f4608a300-a | eval6 | R31 | M | D01 | d1536 | ctx4k | F76 | – | succeeded |
| cg169-l16-d2048-16x16-u256-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F18 | K85/221044 | succeeded |
| cg169-l16-d2048-4f4608a200-a | eval6 | R20 | M | D01 | d2048 | ctx4k | F73 | – | succeeded |
| cg169-l16-d2048-4f4608a300-a | eval6 | R20 | M | D01 | d2048 | ctx4k | F75 | – | succeeded |
| cg169-l16-d2048-4f4608a400-a | eval8 | R20 | M | D01 | d2048 | ctx4k | F77 | – | succeeded |
| cg169-l16-d512-16f4608a100-a | eval6 | R39 | M | D01 | d512 | ctx16k | F71 | – | succeeded |
| cg169-l16-d512-16f4608a200-a | eval6 | R39 | M | D01 | d512 | ctx16k | F73 | – | succeeded |
| cg169-l16-d512-16f4608a50-a | eval6 | R39 | M | D01 | d512 | ctx16k | F70 | – | succeeded |
| cg169-l16-d512-16x16-u256-a | eval11 | R39 | M | D01 | d512 | ctx16k | F17 | K108/4186 | succeeded |
| cg169-l16-d512-4f4608a100-a | eval6 | R39 | M | D01 | d512 | ctx4k | F71 | – | succeeded |
| cg169-l16-d512-4f4608a200-a | eval6 | R39 | M | D01 | d512 | ctx4k | F73 | – | succeeded |
| cg169-l16-d512-4f4608a50-a | eval6 | R39 | M | D01 | d512 | ctx4k | F70 | – | succeeded |
| cg169-l16-d768-16f4608a100-a | eval6 | R39 | M | D01 | d768 | ctx16k | F71 | – | succeeded |
| cg169-l16-d768-16f4608a200-a | eval6 | R39 | M | D01 | d768 | ctx16k | F73 | – | succeeded |
| cg169-l16-d768-4f4608a100-a | eval6 | R39 | M | D01 | d768 | ctx4k | F71 | – | succeeded |
| cg169-l16-d768-4f4608a200-a | eval6 | R39 | M | D01 | d768 | ctx4k | F73 | – | succeeded |
| cg169-l65-d1024-16f16384a200-a | eval6 | R39 | M | D02 | d1024 | ctx16k | F61 | – | succeeded |
| cg169-l65-d1536-16f16384a100-a | eval6 | R31 | M | D02 | d1536 | ctx16k | F63 | – | succeeded |
| cg169-l65-d1536-16f16384a150-a | eval6 | R31 | M | D02 | d1536 | ctx16k | F64 | – | succeeded |
| cg169-l65-d1536-16f16384a200-a | eval6 | R31 | M | D02 | d1536 | ctx16k | F68 | – | succeeded |
| cg169-l65-d1536-16f16384a50-a | eval6 | R31 | M | D02 | d1536 | ctx16k | F62 | – | succeeded |
| cg169-l65-d2048-16x4-u2048-a0-a | eval11 | R20 | M | D02 | d2048 | ctx16k | F428 | K86/222836 | succeeded |
| cg169-l65-d2048-16x4-u2048-a20-a | eval11 | R20 | M | D02 | d2048 | ctx16k | F429 | K86/222836 | succeeded |
| cg169-l65-d2048-16x4-u256-a0-a | eval11 | R20 | M | D02 | d2048 | ctx16k | F428 | K86/221044 | succeeded |
| cg169-l65-d2048-16x4-u256-a20-a | eval11 | R20 | M | D02 | d2048 | ctx16k | F429 | K86/221044 | succeeded |
| cg169-l65-d512-16f16384a200-a | eval6 | R39 | M | D02 | d512 | ctx16k | F61 | – | succeeded |
| cg169-l65-d768-16f16384a200-a | eval6 | R39 | M | D02 | d768 | ctx16k | F61 | – | succeeded |
| cg169-la65-d1536-16f16384a200-a | eval6 | R31 | M | D03 | d1536 | ctx16k | F69 | – | succeeded |
| cg169-lcrossbooks65-d1024-65x16ad4k-u128-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F311 | K33/30680 | succeeded |
| cg169-lcrossbooks65-d1024-65x16ad4k-u256-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F311 | K33/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x16ad4k-u32-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F311 | K33/30584 | succeeded |
| cg169-lcrossbooks65-d1024-65x16ad4k-u384-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F311 | K33/30936 | succeeded |
| cg169-lcrossbooks65-d1024-65x16ad4k-u64-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F311 | K33/30616 | succeeded |
| cg169-lcrossbooks65-d1024-65x16ad4k-u8-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F311 | K33/30560 | succeeded |
| cg169-lcrossbooks65-d1024-65x16ad4kqg-u256-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K33/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u1024-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K15/31576 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u128-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K40/30680 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u256-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K40/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u32-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K40/30584 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u384-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K40/30936 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u512-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K40/31064 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u64-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K40/30616 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u768-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K40/31320 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u8-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K40/30560 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u896-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K15/31448 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4kcool-u256-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K30/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4kcool-u768-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K41/31320 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4klf128-u256-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K31/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4kmean-u768-a | train49 | R28 | TM | D08 | d1024 | ctx65k | F509 | K40/31320 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4kqa-u256-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F311 | K40/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ks65537-u128-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K35/30680 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ks65537-u256-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K35/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ks65537-u32-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K35/30584 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ks65537-u384-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K35/30936 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ks65537-u64-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K35/30616 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ks65537-u8-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K35/30560 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ks65538-u128-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K34/30680 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ks65538-u256-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K34/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ks65538-u32-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K34/30584 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ks65538-u384-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K34/30936 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ks65538-u64-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K34/30616 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ks65538-u8-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K34/30560 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ksf128-u256-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K32/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x32gd4k-u128-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K43/30680 | succeeded |
| cg169-lcrossbooks65-d1024-65x32gd4k-u256-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K43/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x32gd4k-u32-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K43/30584 | succeeded |
| cg169-lcrossbooks65-d1024-65x32gd4k-u384-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K43/30936 | succeeded |
| cg169-lcrossbooks65-d1024-65x32gd4k-u64-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K43/30616 | succeeded |
| cg169-lcrossbooks65-d1024-65x32gd4k-u8-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K43/30560 | succeeded |
| cg169-lcrossbooks65-d1024-65x4gd4k-u128-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K53/30680 | succeeded |
| cg169-lcrossbooks65-d1024-65x4gd4k-u256-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K53/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x4gd4k-u32-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K53/30584 | succeeded |
| cg169-lcrossbooks65-d1024-65x4gd4k-u384-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K53/30936 | succeeded |
| cg169-lcrossbooks65-d1024-65x4gd4k-u64-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K53/30616 | succeeded |
| cg169-lcrossbooks65-d1024-65x4gd4k-u8-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K53/30560 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4k-u128-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K56/30680 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4k-u256-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K56/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4k-u32-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K56/30584 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4k-u384-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K56/30936 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4k-u64-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K56/30616 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4k-u8-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K56/30560 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4ks65537-u128-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K58/30680 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4ks65537-u256-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K58/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4ks65537-u32-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K58/30584 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4ks65537-u384-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K58/30936 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4ks65537-u64-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K58/30616 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4ks65537-u8-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K58/30560 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4ks65538-u128-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K57/30680 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4ks65538-u256-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K57/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4ks65538-u32-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K57/30584 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4ks65538-u384-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K57/30936 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4ks65538-u64-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K57/30616 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4ks65538-u8-a | eval11 | R22 | M | D08 | d1024 | ctx65k | F328 | K57/30560 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u1024-a | eval11 | R32 | M | D08 | d1536 | ctx65k | F328 | K71/91791 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u128-a | eval11 | R32 | M | D08 | d1536 | ctx65k | F328 | K74/90895 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u1280-a | eval11 | R32 | M | D08 | d1536 | ctx65k | F328 | K71/92047 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u1536-a | eval11 | R32 | M | D08 | d1536 | ctx65k | F328 | K71/92303 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u1664-a | eval11 | R32 | M | D08 | d1536 | ctx65k | F328 | K71/92431 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u1792-a | eval11 | R32 | M | D08 | d1536 | ctx65k | F328 | K71/92559 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u2048-a | eval11 | R32 | M | D08 | d1536 | ctx65k | F328 | K71/92815 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u2304-a | eval11 | R32 | M | D08 | d1536 | ctx65k | F328 | K71/93071 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u256-a | eval11 | R32 | M | D08 | d1536 | ctx65k | F328 | K74/91023 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u2560-a | eval11 | R32 | M | D08 | d1536 | ctx65k | F328 | K71/93327 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u32-a | eval11 | R32 | M | D08 | d1536 | ctx65k | F328 | K74/90799 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u384-a | eval11 | R32 | M | D08 | d1536 | ctx65k | F328 | K74/91151 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u512-a | eval11 | R32 | M | D08 | d1536 | ctx65k | F328 | K74/91279 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u64-a | eval11 | R32 | M | D08 | d1536 | ctx65k | F328 | K74/90831 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u768-a | eval11 | R32 | M | D08 | d1536 | ctx65k | F328 | K74/91535 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u8-a | eval11 | R32 | M | D08 | d1536 | ctx65k | F328 | K74/90775 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4kcool-u768-a | eval11 | R32 | M | D08 | d1536 | ctx65k | F328 | K75/91535 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4kmean-u2048-a | train49 | R34 | TM | D08 | d1536 | ctx65k | F545 | K71/92815 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4kmean-u2560-a | train49 | R34 | TM | D08 | d1536 | ctx65k | F584 | K71/93327 | succeeded |
| cg169-lcrossbooks65-d1536-65x32gd4k-u1024-a | eval11 | R32 | M | D08 | d1536 | ctx65k | F328 | K76/91791 | succeeded |
| cg169-lcrossbooks65-d1536-65x32gd4k-u128-a | eval11 | R32 | M | D08 | d1536 | ctx65k | F328 | K76/90895 | succeeded |
| cg169-lcrossbooks65-d1536-65x32gd4k-u256-a | eval11 | R32 | M | D08 | d1536 | ctx65k | F328 | K76/91023 | succeeded |
| cg169-lcrossbooks65-d1536-65x32gd4k-u512-a | eval11 | R32 | M | D08 | d1536 | ctx65k | F328 | K76/91279 | succeeded |
| cg169-lcrossbooks65-d1536-65x32gd4k-u768-a | eval11 | R32 | M | D08 | d1536 | ctx65k | F328 | K76/91535 | succeeded |
| cg169-lcrossbooks65-d1536-65x4gd4k-u1024-a | eval11 | R32 | M | D08 | d1536 | ctx65k | F328 | K77/91791 | succeeded |
| cg169-lcrossbooks65-d1536-65x4gd4k-u128-a | eval11 | R32 | M | D08 | d1536 | ctx65k | F328 | K77/90895 | succeeded |
| cg169-lcrossbooks65-d1536-65x4gd4k-u256-a | eval11 | R32 | M | D08 | d1536 | ctx65k | F328 | K77/91023 | succeeded |
| cg169-lcrossbooks65-d1536-65x4gd4k-u512-a | eval11 | R32 | M | D08 | d1536 | ctx65k | F328 | K77/91279 | succeeded |
| cg169-lcrossbooks65-d1536-65x4gd4k-u768-a | eval11 | R32 | M | D08 | d1536 | ctx65k | F328 | K77/91535 | succeeded |
| cg169-lcrossbooks65-d1536-65x8gd4k-u1024-a | eval11 | R32 | M | D08 | d1536 | ctx65k | F328 | K82/91791 | succeeded |
| cg169-lcrossbooks65-d1536-65x8gd4k-u128-a | eval11 | R32 | M | D08 | d1536 | ctx65k | F328 | K82/90895 | succeeded |
| cg169-lcrossbooks65-d1536-65x8gd4k-u256-a | eval11 | R32 | M | D08 | d1536 | ctx65k | F328 | K82/91023 | succeeded |
| cg169-lcrossbooks65-d1536-65x8gd4k-u512-a | eval11 | R32 | M | D08 | d1536 | ctx65k | F328 | K82/91279 | succeeded |
| cg169-lcrossbooks65-d1536-65x8gd4k-u768-a | eval11 | R32 | M | D08 | d1536 | ctx65k | F328 | K82/91535 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4k-u1024-a | eval11 | R20 | M | D08 | d2048 | ctx65k | F328 | K92/221812 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4k-u128-a | eval11 | R20 | M | D08 | d2048 | ctx65k | F328 | K92/220916 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4k-u1536-a | eval11 | R20 | M | D08 | d2048 | ctx65k | F328 | K92/222324 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4k-u256-a | eval11 | R20 | M | D08 | d2048 | ctx65k | F328 | K92/221044 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4k-u32-a | eval11 | R20 | M | D08 | d2048 | ctx65k | F328 | K92/220820 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4k-u64-a | eval11 | R20 | M | D08 | d2048 | ctx65k | F328 | K92/220852 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4k-u768-a | eval11 | R20 | M | D08 | d2048 | ctx65k | F328 | K92/221556 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4kcool-u2048-a | eval11 | R20 | M | D08 | d2048 | ctx65k | F328 | K93/222836 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4kmean-u4096-a | train49 | R18 | TM | D08 | d2048 | ctx65k | F488 | K95/224884 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4kmean-u5120-a | train49 | R18 | TM | D08 | d2048 | ctx65k | F498 | K98/225908 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4kmean-u6144-a | train49 | R18 | TM | D08 | d2048 | ctx65k | F504 | K98/226932 | succeeded |
| cg169-lcrossbooks65-d2048-65x4gd4k-u1024-a | eval11 | R20 | M | D08 | d2048 | ctx65k | F328 | K100/221812 | running |
| cg169-lcrossbooks65-d2048-65x4gd4k-u512-a | eval11 | R20 | M | D08 | d2048 | ctx65k | F328 | K100/221300 | succeeded |
| cg169-lcrossbooks65-d2048-65x8gd4k-u1024-a | eval11 | R20 | M | D08 | d2048 | ctx65k | F328 | K104/221812 | succeeded |
| cg169-lcrossbooks65-d2048-65x8gd4k-u1850-a | eval11 | R20 | M | D08 | d2048 | ctx65k | F328 | K104/222638 | succeeded |
| cg169-lcrossbooks65-d2048-65x8gd4k-u2048-a | eval11 | R20 | M | D08 | d2048 | ctx65k | F328 | K104/222836 | succeeded |
| cg169-lcrossbooks65-d2048-65x8gd4k-u512-a | eval11 | R20 | M | D08 | d2048 | ctx65k | F328 | K104/221300 | succeeded |
| cg169-lcrossbooks65-d768-65x16ad4k-u128-a | eval11 | R22 | M | D08 | d768 | ctx65k | F311 | K163/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x16ad4k-u256-a | eval11 | R22 | M | D08 | d768 | ctx65k | F311 | K163/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x16ad4k-u32-a | eval11 | R22 | M | D08 | d768 | ctx65k | F311 | K163/11452 | succeeded |
| cg169-lcrossbooks65-d768-65x16ad4k-u64-a | eval11 | R22 | M | D08 | d768 | ctx65k | F311 | K163/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x16ad4k-u8-a | eval11 | R22 | M | D08 | d768 | ctx65k | F311 | K163/11428 | succeeded |
| cg169-lcrossbooks65-d768-65x16ad4kqg-u256-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K163/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4k-u128-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K182/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4k-u256-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K182/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4k-u32-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K182/11452 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4k-u384-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K182/11804 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4k-u512-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K182/11932 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4k-u64-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K182/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4k-u768-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K182/12188 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4k-u8-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K182/11428 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4kchoicerestricted-u128-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K143/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4kchoicerestricted-u64-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K143/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4kchoiceunrestricted-u128-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K144/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4kchoiceunrestricted-u64-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K144/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4kcool-u128-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K145/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4kcool-u768-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K181/12188 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4klf128-u256-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K171/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4kmean-u256-a | train49 | R24 | TM | D08 | d768 | ctx65k | F447 | K182/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4kqa-u256-a | eval11 | R22 | M | D08 | d768 | ctx65k | F311 | K182/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4ks65537-u128-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K164/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4ks65537-u256-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K164/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4ks65537-u32-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K164/11452 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4ks65537-u64-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K164/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4ks65537-u8-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K164/11428 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4ks65538-u128-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K165/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4ks65538-u256-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K165/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4ks65538-u32-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K165/11452 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4ks65538-u64-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K165/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4ks65538-u8-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K165/11428 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4ksf128-u256-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K173/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x32gd4k-u128-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K184/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x32gd4k-u256-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K184/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x32gd4k-u32-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K184/11452 | succeeded |
| cg169-lcrossbooks65-d768-65x32gd4k-u64-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K184/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x32gd4k-u8-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K184/11428 | succeeded |
| cg169-lcrossbooks65-d768-65x4gd4k-u128-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K192/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x4gd4k-u256-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K192/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x4gd4k-u32-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K192/11452 | succeeded |
| cg169-lcrossbooks65-d768-65x4gd4k-u64-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K192/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x4gd4k-u8-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K192/11428 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4k-u128-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K203/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4k-u256-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K203/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4k-u32-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K203/11452 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4k-u64-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K203/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4k-u8-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K203/11428 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4ks65537-u128-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K202/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4ks65537-u256-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K202/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4ks65537-u32-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K202/11452 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4ks65537-u64-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K202/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4ks65537-u8-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K202/11428 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4ks65538-u128-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K201/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4ks65538-u256-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K201/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4ks65538-u32-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K201/11452 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4ks65538-u64-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K201/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4ks65538-u8-a | eval11 | R22 | M | D08 | d768 | ctx65k | F328 | K201/11428 | succeeded |
| cg169-lfresh65-d2048-65x16gd4k-u1536-a | eval11 | R20 | M | D10 | d2048 | ctx65k | F337 | K92/222324 | succeeded |
| cg169-lfresh65-d2048-65x16gd4k-u1850-a | eval11 | R20 | M | D10 | d2048 | ctx65k | F337 | K92/222638 | succeeded |
| cg169-lfresh65-d2048-65x16gd4k-u2048-a | eval11 | R20 | M | D10 | d2048 | ctx65k | F337 | K92/222836 | succeeded |
| cg169-lfresh65-d2048-65x8gd4k-u2048-a | eval11 | R20 | M | D10 | d2048 | ctx65k | F337 | K104/222836 | succeeded |
| cg169-lnewbooks65-d2048-65x16gd4k-u1536-a | eval11 | R20 | M | D15 | d2048 | ctx65k | F328 | K92/222324 | succeeded |
| cg169-lnewbooks65-d2048-65x16gd4k-u1850-a | eval11 | R20 | M | D15 | d2048 | ctx65k | F328 | K92/222638 | succeeded |
| cg169-lnewbooks65-d2048-65x16gd4k-u2048-a | eval11 | R20 | M | D15 | d2048 | ctx65k | F328 | K92/222836 | succeeded |
| cg169-lnewbooks65-d2048-65x8gd4k-u2048-a | eval11 | R20 | M | D15 | d2048 | ctx65k | F328 | K104/222836 | succeeded |
| cg169-lproject65-d1024-65x16ad4k-u128-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F312 | K33/30680 | succeeded |
| cg169-lproject65-d1024-65x16ad4k-u256-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F312 | K33/30808 | succeeded |
| cg169-lproject65-d1024-65x16ad4k-u32-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F312 | K33/30584 | succeeded |
| cg169-lproject65-d1024-65x16ad4k-u384-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F312 | K33/30936 | succeeded |
| cg169-lproject65-d1024-65x16ad4k-u64-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F312 | K33/30616 | succeeded |
| cg169-lproject65-d1024-65x16ad4k-u8-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F312 | K33/30560 | succeeded |
| cg169-lproject65-d1024-65x16ad4kqg-u256-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K33/30808 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u1024-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K15/31576 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u128-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K40/30680 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u256-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K40/30808 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u32-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K40/30584 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u384-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K40/30936 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u512-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K40/31064 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u64-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K40/30616 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u768-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K40/31320 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u8-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K40/30560 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u896-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K15/31448 | succeeded |
| cg169-lproject65-d1024-65x16gd4kcool-u256-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K30/30808 | succeeded |
| cg169-lproject65-d1024-65x16gd4kcool-u768-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K41/31320 | succeeded |
| cg169-lproject65-d1024-65x16gd4klf128-u256-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K31/30808 | succeeded |
| cg169-lproject65-d1024-65x16gd4kmean-u768-a | train49 | R28 | TM | D21 | d1024 | ctx65k | F511 | K40/31320 | succeeded |
| cg169-lproject65-d1024-65x16gd4kqa-u256-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F312 | K40/30808 | succeeded |
| cg169-lproject65-d1024-65x16gd4ks65537-u128-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K35/30680 | succeeded |
| cg169-lproject65-d1024-65x16gd4ks65537-u256-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K35/30808 | succeeded |
| cg169-lproject65-d1024-65x16gd4ks65537-u32-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K35/30584 | succeeded |
| cg169-lproject65-d1024-65x16gd4ks65537-u384-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K35/30936 | succeeded |
| cg169-lproject65-d1024-65x16gd4ks65537-u64-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K35/30616 | succeeded |
| cg169-lproject65-d1024-65x16gd4ks65537-u8-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K35/30560 | succeeded |
| cg169-lproject65-d1024-65x16gd4ks65538-u128-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K34/30680 | succeeded |
| cg169-lproject65-d1024-65x16gd4ks65538-u256-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K34/30808 | succeeded |
| cg169-lproject65-d1024-65x16gd4ks65538-u32-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K34/30584 | succeeded |
| cg169-lproject65-d1024-65x16gd4ks65538-u384-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K34/30936 | succeeded |
| cg169-lproject65-d1024-65x16gd4ks65538-u64-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K34/30616 | succeeded |
| cg169-lproject65-d1024-65x16gd4ks65538-u8-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K34/30560 | succeeded |
| cg169-lproject65-d1024-65x16gd4ksf128-u256-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K32/30808 | succeeded |
| cg169-lproject65-d1024-65x32gd4k-u128-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K43/30680 | succeeded |
| cg169-lproject65-d1024-65x32gd4k-u256-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K43/30808 | succeeded |
| cg169-lproject65-d1024-65x32gd4k-u32-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K43/30584 | succeeded |
| cg169-lproject65-d1024-65x32gd4k-u384-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K43/30936 | succeeded |
| cg169-lproject65-d1024-65x32gd4k-u64-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K43/30616 | succeeded |
| cg169-lproject65-d1024-65x32gd4k-u8-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K43/30560 | succeeded |
| cg169-lproject65-d1024-65x4gd4k-u128-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K53/30680 | succeeded |
| cg169-lproject65-d1024-65x4gd4k-u256-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K53/30808 | succeeded |
| cg169-lproject65-d1024-65x4gd4k-u32-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K53/30584 | succeeded |
| cg169-lproject65-d1024-65x4gd4k-u384-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K53/30936 | succeeded |
| cg169-lproject65-d1024-65x4gd4k-u64-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K53/30616 | succeeded |
| cg169-lproject65-d1024-65x4gd4k-u8-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K53/30560 | succeeded |
| cg169-lproject65-d1024-65x8gd4k-u128-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K56/30680 | succeeded |
| cg169-lproject65-d1024-65x8gd4k-u256-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K56/30808 | succeeded |
| cg169-lproject65-d1024-65x8gd4k-u32-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K56/30584 | succeeded |
| cg169-lproject65-d1024-65x8gd4k-u384-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K56/30936 | succeeded |
| cg169-lproject65-d1024-65x8gd4k-u64-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K56/30616 | succeeded |
| cg169-lproject65-d1024-65x8gd4k-u8-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K56/30560 | succeeded |
| cg169-lproject65-d1024-65x8gd4ks65537-u128-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K58/30680 | succeeded |
| cg169-lproject65-d1024-65x8gd4ks65537-u256-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K58/30808 | succeeded |
| cg169-lproject65-d1024-65x8gd4ks65537-u32-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K58/30584 | succeeded |
| cg169-lproject65-d1024-65x8gd4ks65537-u384-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K58/30936 | succeeded |
| cg169-lproject65-d1024-65x8gd4ks65537-u64-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K58/30616 | succeeded |
| cg169-lproject65-d1024-65x8gd4ks65537-u8-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K58/30560 | succeeded |
| cg169-lproject65-d1024-65x8gd4ks65538-u128-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K57/30680 | succeeded |
| cg169-lproject65-d1024-65x8gd4ks65538-u256-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K57/30808 | succeeded |
| cg169-lproject65-d1024-65x8gd4ks65538-u32-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K57/30584 | succeeded |
| cg169-lproject65-d1024-65x8gd4ks65538-u384-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K57/30936 | succeeded |
| cg169-lproject65-d1024-65x8gd4ks65538-u64-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K57/30616 | succeeded |
| cg169-lproject65-d1024-65x8gd4ks65538-u8-a | eval11 | R22 | M | D21 | d1024 | ctx65k | F337 | K57/30560 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u1024-a | eval11 | R32 | M | D21 | d1536 | ctx65k | F337 | K71/91791 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u128-a | eval11 | R32 | M | D21 | d1536 | ctx65k | F337 | K74/90895 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u1280-a | eval11 | R32 | M | D21 | d1536 | ctx65k | F337 | K71/92047 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u1536-a | eval11 | R32 | M | D21 | d1536 | ctx65k | F337 | K71/92303 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u1664-a | eval11 | R32 | M | D21 | d1536 | ctx65k | F337 | K71/92431 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u1792-a | eval11 | R32 | M | D21 | d1536 | ctx65k | F337 | K71/92559 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u2048-a | eval11 | R32 | M | D21 | d1536 | ctx65k | F337 | K71/92815 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u2304-a | eval11 | R32 | M | D21 | d1536 | ctx65k | F337 | K71/93071 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u256-a | eval11 | R32 | M | D21 | d1536 | ctx65k | F337 | K74/91023 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u2560-a | eval11 | R32 | M | D21 | d1536 | ctx65k | F337 | K71/93327 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u32-a | eval11 | R32 | M | D21 | d1536 | ctx65k | F337 | K74/90799 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u384-a | eval11 | R32 | M | D21 | d1536 | ctx65k | F337 | K74/91151 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u512-a | eval11 | R32 | M | D21 | d1536 | ctx65k | F337 | K74/91279 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u64-a | eval11 | R32 | M | D21 | d1536 | ctx65k | F337 | K74/90831 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u768-a | eval11 | R32 | M | D21 | d1536 | ctx65k | F337 | K74/91535 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u8-a | eval11 | R32 | M | D21 | d1536 | ctx65k | F337 | K74/90775 | succeeded |
| cg169-lproject65-d1536-65x16gd4kcool-u768-a | eval11 | R32 | M | D21 | d1536 | ctx65k | F337 | K75/91535 | succeeded |
| cg169-lproject65-d1536-65x16gd4kmean-u2048-a | train49 | R34 | TM | D21 | d1536 | ctx65k | F547 | K71/92815 | succeeded |
| cg169-lproject65-d1536-65x16gd4kmean-u2560-a | train49 | R34 | TM | D21 | d1536 | ctx65k | F586 | K71/93327 | succeeded |
| cg169-lproject65-d1536-65x32gd4k-u1024-a | eval11 | R32 | M | D21 | d1536 | ctx65k | F337 | K76/91791 | succeeded |
| cg169-lproject65-d1536-65x32gd4k-u128-a | eval11 | R32 | M | D21 | d1536 | ctx65k | F337 | K76/90895 | succeeded |
| cg169-lproject65-d1536-65x32gd4k-u256-a | eval11 | R32 | M | D21 | d1536 | ctx65k | F337 | K76/91023 | succeeded |
| cg169-lproject65-d1536-65x32gd4k-u512-a | eval11 | R32 | M | D21 | d1536 | ctx65k | F337 | K76/91279 | succeeded |
| cg169-lproject65-d1536-65x32gd4k-u768-a | eval11 | R32 | M | D21 | d1536 | ctx65k | F337 | K76/91535 | succeeded |
| cg169-lproject65-d1536-65x4gd4k-u1024-a | eval11 | R32 | M | D21 | d1536 | ctx65k | F337 | K77/91791 | succeeded |
| cg169-lproject65-d1536-65x4gd4k-u128-a | eval11 | R32 | M | D21 | d1536 | ctx65k | F337 | K77/90895 | succeeded |
| cg169-lproject65-d1536-65x4gd4k-u256-a | eval11 | R32 | M | D21 | d1536 | ctx65k | F337 | K77/91023 | succeeded |
| cg169-lproject65-d1536-65x4gd4k-u512-a | eval11 | R32 | M | D21 | d1536 | ctx65k | F337 | K77/91279 | succeeded |
| cg169-lproject65-d1536-65x4gd4k-u768-a | eval11 | R32 | M | D21 | d1536 | ctx65k | F337 | K77/91535 | succeeded |
| cg169-lproject65-d1536-65x8gd4k-u1024-a | eval11 | R32 | M | D21 | d1536 | ctx65k | F337 | K82/91791 | succeeded |
| cg169-lproject65-d1536-65x8gd4k-u128-a | eval11 | R32 | M | D21 | d1536 | ctx65k | F337 | K82/90895 | succeeded |
| cg169-lproject65-d1536-65x8gd4k-u256-a | eval11 | R32 | M | D21 | d1536 | ctx65k | F337 | K82/91023 | succeeded |
| cg169-lproject65-d1536-65x8gd4k-u512-a | eval11 | R32 | M | D21 | d1536 | ctx65k | F337 | K82/91279 | succeeded |
| cg169-lproject65-d1536-65x8gd4k-u768-a | eval11 | R32 | M | D21 | d1536 | ctx65k | F337 | K82/91535 | succeeded |
| cg169-lproject65-d2048-65x16gd4k-u1024-a | eval11 | R20 | M | D21 | d2048 | ctx65k | F337 | K92/221812 | succeeded |
| cg169-lproject65-d2048-65x16gd4k-u128-a | eval11 | R20 | M | D21 | d2048 | ctx65k | F337 | K92/220916 | succeeded |
| cg169-lproject65-d2048-65x16gd4k-u1536-a | eval11 | R20 | M | D21 | d2048 | ctx65k | F337 | K92/222324 | succeeded |
| cg169-lproject65-d2048-65x16gd4k-u256-a | eval11 | R20 | M | D21 | d2048 | ctx65k | F337 | K92/221044 | succeeded |
| cg169-lproject65-d2048-65x16gd4k-u32-a | eval11 | R20 | M | D21 | d2048 | ctx65k | F337 | K92/220820 | succeeded |
| cg169-lproject65-d2048-65x16gd4k-u64-a | eval11 | R20 | M | D21 | d2048 | ctx65k | F337 | K92/220852 | succeeded |
| cg169-lproject65-d2048-65x16gd4k-u768-a | eval11 | R20 | M | D21 | d2048 | ctx65k | F337 | K92/221556 | succeeded |
| cg169-lproject65-d2048-65x16gd4kcool-u2048-a | eval11 | R20 | M | D21 | d2048 | ctx65k | F337 | K93/222836 | succeeded |
| cg169-lproject65-d2048-65x16gd4kmean-u4096-a | train49 | R18 | TM | D21 | d2048 | ctx65k | F491 | K95/224884 | succeeded |
| cg169-lproject65-d2048-65x16gd4kmean-u5120-a | train49 | R18 | TM | D21 | d2048 | ctx65k | F501 | K98/225908 | succeeded |
| cg169-lproject65-d2048-65x16gd4kmean-u6144-a | train49 | R18 | TM | D21 | d2048 | ctx65k | F507 | K98/226932 | succeeded |
| cg169-lproject65-d2048-65x4gd4k-u1024-a | eval11 | R20 | M | D21 | d2048 | ctx65k | F337 | K100/221812 | running |
| cg169-lproject65-d2048-65x4gd4k-u512-a | eval11 | R20 | M | D21 | d2048 | ctx65k | F337 | K100/221300 | succeeded |
| cg169-lproject65-d2048-65x8gd4k-u1024-a | eval11 | R20 | M | D21 | d2048 | ctx65k | F337 | K104/221812 | succeeded |
| cg169-lproject65-d2048-65x8gd4k-u1850-a | eval11 | R20 | M | D21 | d2048 | ctx65k | F337 | K104/222638 | succeeded |
| cg169-lproject65-d2048-65x8gd4k-u2048-a | eval11 | R20 | M | D21 | d2048 | ctx65k | F337 | K104/222836 | succeeded |
| cg169-lproject65-d2048-65x8gd4k-u512-a | eval11 | R20 | M | D21 | d2048 | ctx65k | F337 | K104/221300 | succeeded |
| cg169-lproject65-d768-65x16ad4k-u128-a | eval11 | R22 | M | D21 | d768 | ctx65k | F312 | K163/11548 | succeeded |
| cg169-lproject65-d768-65x16ad4k-u256-a | eval11 | R22 | M | D21 | d768 | ctx65k | F312 | K163/11676 | succeeded |
| cg169-lproject65-d768-65x16ad4k-u32-a | eval11 | R22 | M | D21 | d768 | ctx65k | F312 | K163/11452 | succeeded |
| cg169-lproject65-d768-65x16ad4k-u64-a | eval11 | R22 | M | D21 | d768 | ctx65k | F312 | K163/11484 | succeeded |
| cg169-lproject65-d768-65x16ad4k-u8-a | eval11 | R22 | M | D21 | d768 | ctx65k | F312 | K163/11428 | succeeded |
| cg169-lproject65-d768-65x16ad4kqg-u256-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K163/11676 | succeeded |
| cg169-lproject65-d768-65x16gd4k-u128-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K182/11548 | succeeded |
| cg169-lproject65-d768-65x16gd4k-u256-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K182/11676 | succeeded |
| cg169-lproject65-d768-65x16gd4k-u32-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K182/11452 | succeeded |
| cg169-lproject65-d768-65x16gd4k-u384-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K182/11804 | succeeded |
| cg169-lproject65-d768-65x16gd4k-u512-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K182/11932 | succeeded |
| cg169-lproject65-d768-65x16gd4k-u64-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K182/11484 | succeeded |
| cg169-lproject65-d768-65x16gd4k-u768-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K182/12188 | succeeded |
| cg169-lproject65-d768-65x16gd4k-u8-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K182/11428 | succeeded |
| cg169-lproject65-d768-65x16gd4kchoicerestricted-u128-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K143/11548 | succeeded |
| cg169-lproject65-d768-65x16gd4kchoicerestricted-u64-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K143/11484 | succeeded |
| cg169-lproject65-d768-65x16gd4kchoiceunrestricted-u128-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K144/11548 | succeeded |
| cg169-lproject65-d768-65x16gd4kchoiceunrestricted-u64-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K144/11484 | succeeded |
| cg169-lproject65-d768-65x16gd4kcool-u128-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K145/11548 | succeeded |
| cg169-lproject65-d768-65x16gd4kcool-u768-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K181/12188 | succeeded |
| cg169-lproject65-d768-65x16gd4klf128-u256-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K171/11676 | succeeded |
| cg169-lproject65-d768-65x16gd4kmean-u256-a | train49 | R24 | TM | D21 | d768 | ctx65k | F449 | K182/11676 | succeeded |
| cg169-lproject65-d768-65x16gd4kqa-u256-a | eval11 | R22 | M | D21 | d768 | ctx65k | F312 | K182/11676 | succeeded |
| cg169-lproject65-d768-65x16gd4ks65537-u128-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K164/11548 | succeeded |
| cg169-lproject65-d768-65x16gd4ks65537-u256-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K164/11676 | succeeded |
| cg169-lproject65-d768-65x16gd4ks65537-u32-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K164/11452 | succeeded |
| cg169-lproject65-d768-65x16gd4ks65537-u64-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K164/11484 | succeeded |
| cg169-lproject65-d768-65x16gd4ks65537-u8-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K164/11428 | succeeded |
| cg169-lproject65-d768-65x16gd4ks65538-u128-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K165/11548 | succeeded |
| cg169-lproject65-d768-65x16gd4ks65538-u256-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K165/11676 | succeeded |
| cg169-lproject65-d768-65x16gd4ks65538-u32-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K165/11452 | succeeded |
| cg169-lproject65-d768-65x16gd4ks65538-u64-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K165/11484 | succeeded |
| cg169-lproject65-d768-65x16gd4ks65538-u8-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K165/11428 | succeeded |
| cg169-lproject65-d768-65x16gd4ksf128-u256-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K173/11676 | succeeded |
| cg169-lproject65-d768-65x32gd4k-u128-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K184/11548 | succeeded |
| cg169-lproject65-d768-65x32gd4k-u256-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K184/11676 | succeeded |
| cg169-lproject65-d768-65x32gd4k-u32-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K184/11452 | succeeded |
| cg169-lproject65-d768-65x32gd4k-u64-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K184/11484 | succeeded |
| cg169-lproject65-d768-65x32gd4k-u8-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K184/11428 | succeeded |
| cg169-lproject65-d768-65x4gd4k-u128-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K192/11548 | succeeded |
| cg169-lproject65-d768-65x4gd4k-u256-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K192/11676 | succeeded |
| cg169-lproject65-d768-65x4gd4k-u32-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K192/11452 | succeeded |
| cg169-lproject65-d768-65x4gd4k-u64-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K192/11484 | succeeded |
| cg169-lproject65-d768-65x4gd4k-u8-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K192/11428 | succeeded |
| cg169-lproject65-d768-65x8gd4k-u128-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K203/11548 | succeeded |
| cg169-lproject65-d768-65x8gd4k-u256-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K203/11676 | succeeded |
| cg169-lproject65-d768-65x8gd4k-u32-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K203/11452 | succeeded |
| cg169-lproject65-d768-65x8gd4k-u64-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K203/11484 | succeeded |
| cg169-lproject65-d768-65x8gd4k-u8-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K203/11428 | succeeded |
| cg169-lproject65-d768-65x8gd4ks65537-u128-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K202/11548 | succeeded |
| cg169-lproject65-d768-65x8gd4ks65537-u256-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K202/11676 | succeeded |
| cg169-lproject65-d768-65x8gd4ks65537-u32-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K202/11452 | succeeded |
| cg169-lproject65-d768-65x8gd4ks65537-u64-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K202/11484 | succeeded |
| cg169-lproject65-d768-65x8gd4ks65537-u8-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K202/11428 | succeeded |
| cg169-lproject65-d768-65x8gd4ks65538-u128-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K201/11548 | succeeded |
| cg169-lproject65-d768-65x8gd4ks65538-u256-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K201/11676 | succeeded |
| cg169-lproject65-d768-65x8gd4ks65538-u32-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K201/11452 | succeeded |
| cg169-lproject65-d768-65x8gd4ks65538-u64-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K201/11484 | succeeded |
| cg169-lproject65-d768-65x8gd4ks65538-u8-a | eval11 | R22 | M | D21 | d768 | ctx65k | F337 | K201/11428 | succeeded |
| cg169-ml65-d768-65x16gr-u512-recent1-tok | train36 | R39 | ML | D02 | d768 | ctx65k | F366 | K179/15281 | succeeded |
| cg169-ml65-d768-65x16gr-u512-recent4-tok | train36 | R39 | ML | D02 | d768 | ctx65k | F368 | K179/15281 | succeeded |
| cg169-ml65-d768-65x16gr-u512-spread0-tok | train36 | R39 | ML | D02 | d768 | ctx65k | F365 | K179/15281 | succeeded |
| cg169-ml65-d768-65x16gr-u512-spread1-tok | train36 | R39 | ML | D02 | d768 | ctx65k | F367 | K179/15281 | succeeded |
| cg169-ml65-d768-65x16gr-u512-spread16-tok | train36 | R39 | ML | D02 | d768 | ctx65k | F370 | K179/15281 | succeeded |
| cg169-ml65-d768-65x16gr-u512-spread4-tok | train36 | R39 | ML | D02 | d768 | ctx65k | F369 | K179/15281 | succeeded |
| cg169-newbooks262-d1536-262x16chunkmean-u64-a | train56 | R34 | TM | D14 | d1536 | ctx262k | F557 | K61/92495 | succeeded |
| cg169-newbooks262-d1536-262x16dirmean-u64-a | train54 | R34 | TM | D14 | d1536 | ctx262k | F557 | K65/92495 | succeeded |
| cg169-newbooks262-d1536-262x16transfer-u64-cut-g50-a | train60 | R18 | HT | D14 | d1536 | ctx262k | F548 | K65/92495 | succeeded |
| cg169-newbooks262-d1536-65dir-a | train54 | R34 | M | D14 | d1536 | ctx262k | F325 | K71/92431 | succeeded |
| cg169-newbooks262-d1536-65matchedmean-u64-a | train57 | R34 | TM | D14 | d1536 | ctx262k | F569 | K70/92595 | succeeded |
| cg169-newbooks262-q2b-tok | eval19 | R36 | M | D14 | 2B | qwen | F412 | – | succeeded |
| cg169-newbooks65-q2b-tok | eval19 | R36 | M | D15 | 2B | qwen | F413 | – | succeeded |
| cg169-newton65-d1024-65x16gr-u512-a | eval18 | R31 | NW | D02 | d1024 | ctx65k | F364 | K17/40024 | succeeded |
| cg169-newton65-d2048-65x16gr-u512-a | eval18 | R20 | NW | D02 | d2048 | ctx65k | F363 | K97/223348 | succeeded |
| cg169-newton65-d768-65x16gr-u512-a | eval17 | R39 | NW | D02 | d768 | ctx65k | F364 | K179/15281 | failed |
| cg169-newton65-d768-65x16gr-u512-b | eval18 | R39 | NW | D02 | d768 | ctx65k | F364 | K179/15281 | succeeded |
| cg169-newtonh65-d1024-65x16gsr-u1429-a | eval18 | R31 | NW | D12 | d1024 | ctx65k | F357 | K29/40941 | succeeded |
| cg169-newtonh65-d2048-65x16gr-u512-a | eval18 | R20 | NW | D12 | d2048 | ctx65k | F356 | K97/223348 | succeeded |
| cg169-newtonh65-d768-65x16gr-u534-a | eval18 | R39 | NW | D12 | d768 | ctx65k | F357 | K179/15303 | succeeded |
| cg169-newtonp65-d1024-65x16gsr-u1429-a | eval18 | R31 | NW | D19 | d1024 | ctx65k | F395 | K29/40941 | succeeded |
| cg169-newtonp65-d2048-65x16gr-u512-a | eval18 | R20 | NW | D19 | d2048 | ctx65k | F394 | K97/223348 | succeeded |
| cg169-newtonp65-d768-65x16gr-u534-a | eval18 | R39 | NW | D19 | d768 | ctx65k | F395 | K179/15303 | succeeded |
| cg169-o16-d1536-16-a | eval6 | R31 | M | D16 | d1536 | ctx16k | F12 | – | succeeded |
| cg169-o16-d1536-4-a | eval6 | R31 | M | D16 | d1536 | ctx4k | F12 | – | succeeded |
| cg169-o16-d2048-16x16g-u2048-a | eval11 | R20 | M | D16 | d2048 | ctx16k | F307 | K84/222836 | succeeded |
| cg169-o16-d2048-16x4-u2048-a | eval11 | R20 | M | D16 | d2048 | ctx16k | – | K86/222836 | succeeded |
| cg169-o16-q08-a | eval6 | R40 | M | D16 | 0.8B | qwen | – | – | succeeded |
| cg169-o16-q2b-a | eval6 | R40 | M | D16 | 2B | qwen | – | – | succeeded |
| cg169-o262-d1024-65x16g-u1429-a | eval11 | R31 | M | D17 | d1024 | ctx65k | F319 | K29/40941 | succeeded |
| cg169-o262-d1024-65x4-u1429-a | eval11 | R31 | M | D17 | d1024 | ctx65k | – | K51/40941 | succeeded |
| cg169-o262-d1024-65x4l-u1429-a | eval11 | R31 | M | D17 | d1024 | ctx65k | F79 | K51/40941 | succeeded |
| cg169-o262-d1536-262-a | eval6 | R31 | M | D17 | d1536 | ctx262k | – | – | succeeded |
| cg169-o262-d1536-65-a | eval6 | R31 | M | D17 | d1536 | ctx65k | – | – | succeeded |
| cg169-o262-d1536-65l200-a | eval6 | R31 | M | D17 | d1536 | ctx65k | F79 | – | succeeded |
| cg169-o262-d2048-262x16ih-u128-a | eval11 | R20 | M | D17 | d2048 | ctx262k | F319 | K87/225012 | succeeded |
| cg169-o262-d2048-65ih-a | eval11 | R20 | M | D17 | d2048 | ctx262k | F319 | K94/224884 | succeeded |
| cg169-o262-d2048-65x16g-u512-a | eval11 | R20 | M | D17 | d2048 | ctx65k | F319 | K97/223348 | succeeded |
| cg169-o262-d2048-65x4-u512-a | eval11 | R20 | M | D17 | d2048 | ctx65k | – | K102/223348 | succeeded |
| cg169-o262-d2048-65x4l-u512-a | eval11 | R20 | M | D17 | d2048 | ctx65k | F79 | K102/223348 | succeeded |
| cg169-o262-q2b-a | eval11 | R40 | M | D17 | 2B | qwen | – | – | succeeded |
| cg169-o65-d1024-65x16gsr-u1024-a | eval11 | R39 | M | D18 | d1024 | ctx65k | F343 | K16/40536 | succeeded |
| cg169-o65-d1024-65x16gsr-u1429-a | eval11 | R39 | M | D18 | d1024 | ctx65k | F343 | K29/40941 | succeeded |
| cg169-o65-d1024-65x4s-u1024-a | eval11 | R39 | M | D18 | d1024 | ctx65k | – | K44/40536 | succeeded |
| cg169-o65-d1024-65x4s-u1429-a | eval11 | R39 | M | D18 | d1024 | ctx65k | – | K51/40941 | succeeded |
| cg169-o65-d1536-16-a | eval6 | R31 | M | D18 | d1536 | ctx16k | – | – | succeeded |
| cg169-o65-d1536-16l200-a | eval6 | R31 | M | D18 | d1536 | ctx16k | F65 | – | succeeded |
| cg169-o65-d1536-262-a | eval6 | R31 | M | D18 | d1536 | ctx262k | – | – | succeeded |
| cg169-o65-d1536-4-a | eval6 | R31 | M | D18 | d1536 | ctx4k | – | – | succeeded |
| cg169-o65-d1536-65-a | eval6 | R31 | M | D18 | d1536 | ctx65k | – | – | succeeded |
| cg169-o65-d2048-65x16gr-u1024-a | eval11 | R20 | M | D18 | d2048 | ctx65k | F343 | K94/223860 | succeeded |
| cg169-o65-d2048-65x16gr-u2048-a | eval11 | R20 | M | D18 | d2048 | ctx65k | F343 | K94/224884 | succeeded |
| cg169-o65-d2048-65x16gr-u512-a | eval11 | R20 | M | D18 | d2048 | ctx65k | F343 | K97/223348 | succeeded |
| cg169-o65-d2048-65x4-u512-a | eval11 | R20 | M | D18 | d2048 | ctx65k | – | K102/223348 | succeeded |
| cg169-o65-q08-a | eval6 | R40 | M | D18 | 0.8B | qwen | – | – | succeeded |
| cg169-o65-q2b-a | eval6 | R40 | M | D18 | 2B | qwen | – | – | succeeded |
| cg169-p16-d1024-16x1-u128-a | eval4 | R39 | M | D01 | d1024 | ctx16k | F12 | K01/30680 | succeeded |
| cg169-p16-d1024-16x1-u256-a | eval4 | R39 | M | D01 | d1024 | ctx16k | F12 | K01/30808 | succeeded |
| cg169-p16-d1024-16x1-u32-a | eval4 | R39 | M | D01 | d1024 | ctx16k | F12 | K01/30584 | succeeded |
| cg169-p16-d1024-16x1-u8-a | eval4 | R39 | M | D01 | d1024 | ctx16k | F12 | K01/30560 | succeeded |
| cg169-p16-d1024-16x16-u128-a | eval4 | R39 | M | D01 | d1024 | ctx16k | F12 | K02/30680 | succeeded |
| cg169-p16-d1024-16x16-u256-a | eval4 | R39 | M | D01 | d1024 | ctx16k | F12 | K02/30808 | succeeded |
| cg169-p16-d1024-16x16-u32-a | eval4 | R39 | M | D01 | d1024 | ctx16k | F12 | K02/30584 | succeeded |
| cg169-p16-d1024-16x16-u8-a | eval4 | R39 | M | D01 | d1024 | ctx16k | F12 | K02/30560 | succeeded |
| cg169-p16-d1024-16x16g-u128-a | eval8 | R39 | M | D01 | d1024 | ctx16k | F14 | K03/30680 | succeeded |
| cg169-p16-d1024-16x16g-u256-a | eval8 | R39 | M | D01 | d1024 | ctx16k | F14 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16g-u32-a | eval8 | R39 | M | D01 | d1024 | ctx16k | F14 | K03/30584 | succeeded |
| cg169-p16-d1024-16x16g-u8-a | eval8 | R39 | M | D01 | d1024 | ctx16k | F14 | K03/30560 | succeeded |
| cg169-p16-d1024-16x16ge-u256-a | eval11 | R39 | M | D01 | d1024 | ctx16k | F313 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16gf-u256-a | eval11 | R39 | M | D01 | d1024 | ctx16k | F398 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16gm-u256-a | eval11 | R39 | M | D01 | d1024 | ctx16k | F315 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16gx-u256-a | eval11 | R39 | M | D01 | d1024 | ctx16k | F317 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16tail-u256-a | eval8 | R39 | M | D01 | d1024 | ctx16k | F81 | K02/30808 | succeeded |
| cg169-p16-d1024-16x4-u128-a | eval8 | R39 | M | D01 | d1024 | ctx16k | F12 | K04/30680 | succeeded |
| cg169-p16-d1024-16x4-u256-a | eval8 | R39 | M | D01 | d1024 | ctx16k | F12 | K04/30808 | succeeded |
| cg169-p16-d1024-16x4-u32-a | eval8 | R39 | M | D01 | d1024 | ctx16k | F12 | K04/30584 | succeeded |
| cg169-p16-d1024-16x4-u8-a | eval8 | R39 | M | D01 | d1024 | ctx16k | F12 | K04/30560 | succeeded |
| cg169-p16-d1536-16x1-u128-a | eval8 | R31 | M | D01 | d1536 | ctx16k | F12 | K59/90895 | succeeded |
| cg169-p16-d1536-16x1-u256-a | eval8 | R31 | M | D01 | d1536 | ctx16k | F12 | K59/91023 | succeeded |
| cg169-p16-d1536-16x1-u32-a | eval8 | R31 | M | D01 | d1536 | ctx16k | F12 | K59/90799 | succeeded |
| cg169-p16-d1536-16x1-u8-a | eval8 | R31 | M | D01 | d1536 | ctx16k | F12 | K59/90775 | succeeded |
| cg169-p16-d1536-16x16-u128-a | eval8 | R31 | M | D01 | d1536 | ctx16k | F12 | K60/90895 | succeeded |
| cg169-p16-d1536-16x16-u256-a | eval8 | R31 | M | D01 | d1536 | ctx16k | F12 | K60/91023 | succeeded |
| cg169-p16-d1536-16x16-u32-a | eval8 | R31 | M | D01 | d1536 | ctx16k | F12 | K60/90799 | succeeded |
| cg169-p16-d1536-16x16-u8-a | eval8 | R31 | M | D01 | d1536 | ctx16k | F12 | K60/90775 | succeeded |
| cg169-p16-d2048-16x1-u128-a | eval8 | R20 | M | D01 | d2048 | ctx16k | – | K83/220916 | succeeded |
| cg169-p16-d2048-16x1-u256-a | eval8 | R20 | M | D01 | d2048 | ctx16k | – | K83/221044 | succeeded |
| cg169-p16-d2048-16x1-u32-a | eval8 | R20 | M | D01 | d2048 | ctx16k | – | K83/220820 | succeeded |
| cg169-p16-d2048-16x1-u8-a | eval8 | R20 | M | D01 | d2048 | ctx16k | – | K83/220796 | succeeded |
| cg169-p16-d2048-16x16-u128-a | eval8 | R20 | M | D01 | d2048 | ctx16k | – | K85/220916 | succeeded |
| cg169-p16-d2048-16x16-u256-a | eval8 | R20 | M | D01 | d2048 | ctx16k | – | K85/221044 | succeeded |
| cg169-p16-d2048-16x16-u32-a | eval8 | R20 | M | D01 | d2048 | ctx16k | – | K85/220820 | succeeded |
| cg169-p16-d2048-16x16-u8-a | eval8 | R20 | M | D01 | d2048 | ctx16k | – | K85/220796 | succeeded |
| cg169-p16-d2048-16x16g-u1024-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F310 | K84/221812 | succeeded |
| cg169-p16-d2048-16x16g-u128-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F310 | K84/220916 | succeeded |
| cg169-p16-d2048-16x16g-u2048-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F310 | K84/222836 | succeeded |
| cg169-p16-d2048-16x16g-u256-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F310 | K84/221044 | succeeded |
| cg169-p16-d2048-16x16g-u32-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F310 | K84/220820 | succeeded |
| cg169-p16-d2048-16x16g-u512-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F310 | K84/221300 | succeeded |
| cg169-p16-d2048-16x16g-u8-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F310 | K84/220796 | succeeded |
| cg169-p16-d2048-16x4-u1024-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F590 | K86/221812 | succeeded |
| cg169-p16-d2048-16x4-u128-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F590 | K86/220916 | succeeded |
| cg169-p16-d2048-16x4-u2048-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F590 | K86/222836 | succeeded |
| cg169-p16-d2048-16x4-u256-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F590 | K86/221044 | succeeded |
| cg169-p16-d2048-16x4-u32-a | eval8 | R20 | M | D01 | d2048 | ctx16k | – | K86/220820 | succeeded |
| cg169-p16-d2048-16x4-u512-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F590 | K86/221300 | succeeded |
| cg169-p16-d2048-16x4-u8-a | eval8 | R20 | M | D01 | d2048 | ctx16k | – | K86/220796 | succeeded |
| cg169-p16-d512-16x1-u128-a | eval4 | R39 | M | D01 | d512 | ctx16k | F08 | K105/4058 | succeeded |
| cg169-p16-d512-16x1-u256-a | eval4 | R39 | M | D01 | d512 | ctx16k | F08 | K105/4186 | succeeded |
| cg169-p16-d512-16x1-u32-a | eval4 | R39 | M | D01 | d512 | ctx16k | F08 | K105/3962 | succeeded |
| cg169-p16-d512-16x1-u8-a | eval4 | R39 | M | D01 | d512 | ctx16k | F08 | K105/3938 | succeeded |
| cg169-p16-d512-16x16-u128-a | eval4 | R39 | M | D01 | d512 | ctx16k | F08 | K108/4058 | succeeded |
| cg169-p16-d512-16x16-u256-a | eval4 | R39 | M | D01 | d512 | ctx16k | F08 | K108/4186 | succeeded |
| cg169-p16-d512-16x16-u32-a | eval4 | R39 | M | D01 | d512 | ctx16k | F08 | K108/3962 | succeeded |
| cg169-p16-d512-16x16-u8-a | eval4 | R39 | M | D01 | d512 | ctx16k | F08 | K108/3938 | succeeded |
| cg169-p16-d512-16x16d16-u128-a | eval8 | R39 | M | D01 | d512 | ctx16k | – | K106/4058 | succeeded |
| cg169-p16-d512-16x16d16-u256-a | eval8 | R39 | M | D01 | d512 | ctx16k | – | K106/4186 | succeeded |
| cg169-p16-d512-16x16d16-u32-a | eval8 | R39 | M | D01 | d512 | ctx16k | – | K106/3962 | succeeded |
| cg169-p16-d512-16x16d16-u8-a | eval8 | R39 | M | D01 | d512 | ctx16k | – | K106/3938 | succeeded |
| cg169-p16-d512-16x16d4-u128-a | eval8 | R39 | M | D01 | d512 | ctx16k | – | K107/4058 | succeeded |
| cg169-p16-d512-16x16d4-u256-a | eval8 | R39 | M | D01 | d512 | ctx16k | – | K107/4186 | succeeded |
| cg169-p16-d512-16x16d4-u32-a | eval8 | R39 | M | D01 | d512 | ctx16k | – | K107/3962 | succeeded |
| cg169-p16-d512-16x16d4-u8-a | eval8 | R39 | M | D01 | d512 | ctx16k | – | K107/3938 | succeeded |
| cg169-p16-d512-16x16g-u128-a | eval6 | R39 | M | D01 | d512 | ctx16k | F306 | K109/4058 | succeeded |
| cg169-p16-d512-16x16g-u256-a | eval6 | R39 | M | D01 | d512 | ctx16k | F306 | K109/4186 | succeeded |
| cg169-p16-d512-16x16g-u32-a | eval6 | R39 | M | D01 | d512 | ctx16k | F306 | K109/3962 | succeeded |
| cg169-p16-d512-16x16g-u8-a | eval6 | R39 | M | D01 | d512 | ctx16k | F306 | K109/3938 | succeeded |
| cg169-p16-d512-16x16ga-u128-a | eval8 | R39 | M | D01 | d512 | ctx16k | F314 | K110/4058 | succeeded |
| cg169-p16-d512-16x16ga-u256-a | eval8 | R39 | M | D01 | d512 | ctx16k | F314 | K110/4186 | succeeded |
| cg169-p16-d512-16x16ga-u32-a | eval8 | R39 | M | D01 | d512 | ctx16k | F314 | K110/3962 | succeeded |
| cg169-p16-d512-16x16ga-u8-a | eval8 | R39 | M | D01 | d512 | ctx16k | F314 | K110/3938 | succeeded |
| cg169-p16-d512-16x16gs-u256-a | eval6 | R39 | M | D01 | d512 | ctx16k | – | K109/4186 | succeeded |
| cg169-p16-d512-16x16lr-u128-a | eval11 | R39 | M | D01 | d512 | ctx16k | – | K111/4058 | succeeded |
| cg169-p16-d512-16x16lr-u256-a | eval11 | R39 | M | D01 | d512 | ctx16k | – | K111/4186 | succeeded |
| cg169-p16-d512-16x16lr-u32-a | eval11 | R39 | M | D01 | d512 | ctx16k | – | K111/3962 | succeeded |
| cg169-p16-d512-16x16lr-u8-a | eval11 | R39 | M | D01 | d512 | ctx16k | – | K111/3938 | succeeded |
| cg169-p16-d512-16x16replay-u128-a | eval11 | R39 | M | D01 | d512 | ctx16k | – | K112/4058 | succeeded |
| cg169-p16-d512-16x16replay-u256-a | eval11 | R39 | M | D01 | d512 | ctx16k | – | K112/4186 | succeeded |
| cg169-p16-d512-16x16replay-u32-a | eval11 | R39 | M | D01 | d512 | ctx16k | – | K112/3962 | succeeded |
| cg169-p16-d512-16x16replay-u8-a | eval11 | R39 | M | D01 | d512 | ctx16k | – | K112/3938 | succeeded |
| cg169-p16-d512-16x16sg-u256-a | eval6 | R39 | M | D01 | d512 | ctx16k | F306 | K108/4186 | succeeded |
| cg169-p16-d512-16x16tail-u256-a | eval8 | R39 | M | D01 | d512 | ctx16k | F80 | K108/4186 | succeeded |
| cg169-p16-d512-16x4-u1024-a | eval11 | R39 | M | D01 | d512 | ctx16k | – | K113/4954 | succeeded |
| cg169-p16-d512-16x4-u1153-a | eval11 | R39 | M | D01 | d512 | ctx16k | – | K113/5083 | succeeded |
| cg169-p16-d512-16x4-u128-a | eval11 | R39 | M | D01 | d512 | ctx16k | – | K115/4058 | succeeded |
| cg169-p16-d512-16x4-u256-a | eval8 | R39 | M | D01 | d512 | ctx16k | – | K115/4186 | succeeded |
| cg169-p16-d512-16x4-u32-a | eval11 | R39 | M | D01 | d512 | ctx16k | – | K115/3962 | succeeded |
| cg169-p16-d512-16x4-u512-a | eval11 | R39 | M | D01 | d512 | ctx16k | – | K113/4442 | succeeded |
| cg169-p16-d512-16x4-u8-a | eval11 | R39 | M | D01 | d512 | ctx16k | – | K115/3938 | succeeded |
| cg169-p16-d512-16x4g-u128-a | eval11 | R39 | M | D01 | d512 | ctx16k | F314 | K117/4058 | succeeded |
| cg169-p16-d512-16x4g-u256-a | eval11 | R39 | M | D01 | d512 | ctx16k | F314 | K117/4186 | succeeded |
| cg169-p16-d512-16x4g-u32-a | eval11 | R39 | M | D01 | d512 | ctx16k | F314 | K117/3962 | succeeded |
| cg169-p16-d512-16x4g-u8-a | eval11 | R39 | M | D01 | d512 | ctx16k | F314 | K117/3938 | succeeded |
| cg169-p16-d512-16x4gs-u128-a | eval11 | R39 | M | D01 | d512 | ctx16k | F314 | K116/4058 | succeeded |
| cg169-p16-d512-16x4gs-u256-a | eval11 | R39 | M | D01 | d512 | ctx16k | F314 | K116/4186 | succeeded |
| cg169-p16-d512-16x4gs-u32-a | eval11 | R39 | M | D01 | d512 | ctx16k | F314 | K116/3962 | succeeded |
| cg169-p16-d512-16x4gs-u8-a | eval11 | R39 | M | D01 | d512 | ctx16k | F314 | K116/3938 | succeeded |
| cg169-p16-d512-16x4gs75-u32-a | eval11 | R39 | M | D01 | d512 | ctx16k | F314 | K118/3962 | succeeded |
| cg169-p16-d512-16x4gs75-u8-a | eval11 | R39 | M | D01 | d512 | ctx16k | F314 | K118/3938 | succeeded |
| cg169-p16-d512-16x4s-u128-a | eval11 | R39 | M | D01 | d512 | ctx16k | – | K114/4058 | succeeded |
| cg169-p16-d512-16x4s-u256-a | eval11 | R39 | M | D01 | d512 | ctx16k | – | K114/4186 | succeeded |
| cg169-p16-d512-16x4s-u32-a | eval11 | R39 | M | D01 | d512 | ctx16k | – | K114/3962 | succeeded |
| cg169-p16-d512-16x4s-u8-a | eval11 | R39 | M | D01 | d512 | ctx16k | – | K114/3938 | succeeded |
| cg169-p16-d512-16x4tail-u256-a | eval8 | R39 | M | D01 | d512 | ctx16k | F80 | K115/4186 | succeeded |
| cg169-p16-d512-16x64-u256-a | eval8 | R39 | M | D01 | d512 | ctx16k | – | K119/4186 | succeeded |
| cg169-p16-d768-16x1-u128-a | eval4 | R39 | M | D01 | d768 | ctx16k | F08 | K129/11548 | succeeded |
| cg169-p16-d768-16x1-u256-a | eval4 | R39 | M | D01 | d768 | ctx16k | – | K129/11676 | succeeded |
| cg169-p16-d768-16x1-u32-a | eval4 | R39 | M | D01 | d768 | ctx16k | F08 | K129/11452 | succeeded |
| cg169-p16-d768-16x1-u8-a | eval4 | R39 | M | D01 | d768 | ctx16k | F08 | K129/11428 | succeeded |
| cg169-p16-d768-16x16-u128-a | eval4 | R39 | M | D01 | d768 | ctx16k | F08 | K130/11548 | succeeded |
| cg169-p16-d768-16x16-u256-a | eval4 | R39 | M | D01 | d768 | ctx16k | – | K130/11676 | succeeded |
| cg169-p16-d768-16x16-u32-a | eval4 | R39 | M | D01 | d768 | ctx16k | F08 | K130/11452 | succeeded |
| cg169-p16-d768-16x16-u8-a | eval4 | R39 | M | D01 | d768 | ctx16k | F08 | K130/11428 | succeeded |
| cg169-p16-d768-16x16g-u128-a | eval8 | R39 | M | D01 | d768 | ctx16k | F307 | K131/11548 | succeeded |
| cg169-p16-d768-16x16g-u256-a | eval8 | R39 | M | D01 | d768 | ctx16k | F307 | K131/11676 | succeeded |
| cg169-p16-d768-16x16g-u32-a | eval8 | R39 | M | D01 | d768 | ctx16k | F307 | K131/11452 | succeeded |
| cg169-p16-d768-16x16g-u8-a | eval8 | R39 | M | D01 | d768 | ctx16k | F307 | K131/11428 | succeeded |
| cg169-p16-d768-16x16tail-u256-a | eval8 | R39 | M | D01 | d768 | ctx16k | F80 | K130/11676 | succeeded |
| cg169-p16-d768-16x4-u128-a | eval8 | R39 | M | D01 | d768 | ctx16k | – | K132/11548 | succeeded |
| cg169-p16-d768-16x4-u256-a | eval8 | R39 | M | D01 | d768 | ctx16k | – | K132/11676 | succeeded |
| cg169-p16-d768-16x4-u32-a | eval8 | R39 | M | D01 | d768 | ctx16k | – | K132/11452 | succeeded |
| cg169-p16-d768-16x4-u8-a | eval8 | R39 | M | D01 | d768 | ctx16k | – | K132/11428 | succeeded |
| cg169-p16-d768-16x4g-u128-a | eval11 | R39 | M | D01 | d768 | ctx16k | F314 | K133/11548 | succeeded |
| cg169-p16-d768-16x4g-u256-a | eval11 | R39 | M | D01 | d768 | ctx16k | F314 | K133/11676 | succeeded |
| cg169-p16-d768-16x4g-u32-a | eval11 | R39 | M | D01 | d768 | ctx16k | F314 | K133/11452 | succeeded |
| cg169-p16-d768-16x4g-u8-a | eval11 | R39 | M | D01 | d768 | ctx16k | F314 | K133/11428 | succeeded |
| cg169-p65-d1024-65x1-u1024-a | eval8 | R39 | M | D02 | d1024 | ctx65k | F428 | K12/40536 | succeeded |
| cg169-p65-d1024-65x1-u128-a | eval8 | R39 | M | D02 | d1024 | ctx65k | F428 | K13/39640 | succeeded |
| cg169-p65-d1024-65x1-u256-a | eval8 | R39 | M | D02 | d1024 | ctx65k | F428 | K12/39768 | succeeded |
| cg169-p65-d1024-65x1-u32-a | eval8 | R39 | M | D02 | d1024 | ctx65k | F428 | K13/39544 | succeeded |
| cg169-p65-d1024-65x1-u512-a | eval8 | R39 | M | D02 | d1024 | ctx65k | F428 | K12/40024 | succeeded |
| cg169-p65-d1024-65x1-u64-a | eval8 | R39 | M | D02 | d1024 | ctx65k | F428 | K13/39576 | succeeded |
| cg169-p65-d1024-65x1-u8-a | eval8 | R39 | M | D02 | d1024 | ctx65k | F428 | K13/39520 | succeeded |
| cg169-p65-d1024-65x16-u1024-a | eval8 | R39 | M | D02 | d1024 | ctx65k | F428 | K14/40536 | succeeded |
| cg169-p65-d1024-65x16-u128-a | eval8 | R39 | M | D02 | d1024 | ctx65k | F428 | K14/39640 | succeeded |
| cg169-p65-d1024-65x16-u1429-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F441 | K27/40941 | succeeded |
| cg169-p65-d1024-65x16-u256-a | eval8 | R39 | M | D02 | d1024 | ctx65k | F428 | K14/39768 | succeeded |
| cg169-p65-d1024-65x16-u32-a | eval8 | R39 | M | D02 | d1024 | ctx65k | F428 | K14/39544 | succeeded |
| cg169-p65-d1024-65x16-u512-a | eval8 | R39 | M | D02 | d1024 | ctx65k | F428 | K14/40024 | succeeded |
| cg169-p65-d1024-65x16-u64-a | eval8 | R39 | M | D02 | d1024 | ctx65k | F428 | K14/39576 | succeeded |
| cg169-p65-d1024-65x16-u8-a | eval8 | R39 | M | D02 | d1024 | ctx65k | F428 | K14/39520 | succeeded |
| cg169-p65-d1024-65x16ad4k-u128-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F430 | K33/30680 | succeeded |
| cg169-p65-d1024-65x16ad4k-u256-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F430 | K33/30808 | succeeded |
| cg169-p65-d1024-65x16ad4k-u32-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F430 | K33/30584 | succeeded |
| cg169-p65-d1024-65x16ad4k-u384-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F430 | K33/30936 | succeeded |
| cg169-p65-d1024-65x16ad4k-u64-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F430 | K33/30616 | succeeded |
| cg169-p65-d1024-65x16ad4k-u8-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F430 | K33/30560 | succeeded |
| cg169-p65-d1024-65x16ad4kqg-u256-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K33/30808 | succeeded |
| cg169-p65-d1024-65x16g-u1024-a | eval8 | R39 | M | D02 | d1024 | ctx65k | F432 | K17/40536 | succeeded |
| cg169-p65-d1024-65x16g-u128-a | eval8 | R39 | M | D02 | d1024 | ctx65k | F432 | K26/39640 | succeeded |
| cg169-p65-d1024-65x16g-u1429-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K28/40941 | succeeded |
| cg169-p65-d1024-65x16g-u256-a | eval8 | R39 | M | D02 | d1024 | ctx65k | F432 | K17/39768 | succeeded |
| cg169-p65-d1024-65x16g-u32-a | eval8 | R39 | M | D02 | d1024 | ctx65k | F432 | K26/39544 | succeeded |
| cg169-p65-d1024-65x16g-u512-a | eval8 | R39 | M | D02 | d1024 | ctx65k | F432 | K17/40024 | succeeded |
| cg169-p65-d1024-65x16g-u64-a | eval8 | R39 | M | D02 | d1024 | ctx65k | F432 | K26/39576 | succeeded |
| cg169-p65-d1024-65x16g-u8-a | eval8 | R39 | M | D02 | d1024 | ctx65k | F432 | K26/39520 | succeeded |
| cg169-p65-d1024-65x16gavg-u128-a | train41 | R39 | Z | D02 | d1024 | ctx65k | F89 | K16/39640 | succeeded |
| cg169-p65-d1024-65x16gavg-u256-a | train41 | R39 | Z | D02 | d1024 | ctx65k | F82 | K16/39768 | succeeded |
| cg169-p65-d1024-65x16gavg-u512-a | train41 | R39 | Z | D02 | d1024 | ctx65k | F83 | K16/40024 | succeeded |
| cg169-p65-d1024-65x16gd4k-u1024-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K15/31576 | succeeded |
| cg169-p65-d1024-65x16gd4k-u128-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K40/30680 | succeeded |
| cg169-p65-d1024-65x16gd4k-u256-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K40/30808 | succeeded |
| cg169-p65-d1024-65x16gd4k-u32-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K40/30584 | succeeded |
| cg169-p65-d1024-65x16gd4k-u384-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K40/30936 | succeeded |
| cg169-p65-d1024-65x16gd4k-u512-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K40/31064 | succeeded |
| cg169-p65-d1024-65x16gd4k-u64-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K40/30616 | succeeded |
| cg169-p65-d1024-65x16gd4k-u768-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K40/31320 | succeeded |
| cg169-p65-d1024-65x16gd4k-u8-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K40/30560 | succeeded |
| cg169-p65-d1024-65x16gd4k-u896-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K15/31448 | succeeded |
| cg169-p65-d1024-65x16gd4kcap1p15m-u128-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K23/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kcap1p15m-u32-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K23/30584 | succeeded |
| cg169-p65-d1024-65x16gd4kcap1p15m-u64-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K23/30616 | succeeded |
| cg169-p65-d1024-65x16gd4kcap1p15m-u8-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K23/30560 | succeeded |
| cg169-p65-d1024-65x16gd4kcap1p35m-u128-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K18/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kcap1p35m-u32-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K18/30584 | succeeded |
| cg169-p65-d1024-65x16gd4kcap1p35m-u64-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K18/30616 | succeeded |
| cg169-p65-d1024-65x16gd4kcap1p35m-u8-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K18/30560 | succeeded |
| cg169-p65-d1024-65x16gd4kcool-u256-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K30/30808 | succeeded |
| cg169-p65-d1024-65x16gd4kcool-u768-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K41/31320 | succeeded |
| cg169-p65-d1024-65x16gd4kgattn2-u128-a | train35 | R39 | M | D02 | d1024 | ctx65k | F433 | K20/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kgattn2-u32-a | train35 | R39 | M | D02 | d1024 | ctx65k | F433 | K20/30584 | succeeded |
| cg169-p65-d1024-65x16gd4kgattn2-u64-a | train35 | R39 | M | D02 | d1024 | ctx65k | F433 | K20/30616 | succeeded |
| cg169-p65-d1024-65x16gd4kgattn2-u8-a | train35 | R39 | M | D02 | d1024 | ctx65k | F433 | K20/30560 | succeeded |
| cg169-p65-d1024-65x16gd4kgattn4-u128-a | train35 | R39 | M | D02 | d1024 | ctx65k | F433 | K21/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kgattn4-u32-a | train35 | R39 | M | D02 | d1024 | ctx65k | F433 | K21/30584 | succeeded |
| cg169-p65-d1024-65x16gd4kgattn4-u64-a | train35 | R39 | M | D02 | d1024 | ctx65k | F433 | K21/30616 | succeeded |
| cg169-p65-d1024-65x16gd4kgattn4-u8-a | train35 | R39 | M | D02 | d1024 | ctx65k | F433 | K21/30560 | succeeded |
| cg169-p65-d1024-65x16gd4kkv1-u128-a | train33 | R39 | M | D02 | d1024 | ctx65k | F434 | K22/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kkv1-u256-a | train33 | R39 | M | D02 | d1024 | ctx65k | F434 | K36/30808 | succeeded |
| cg169-p65-d1024-65x16gd4kkv1-u32-a | train33 | R39 | M | D02 | d1024 | ctx65k | F434 | K22/30584 | succeeded |
| cg169-p65-d1024-65x16gd4kkv1-u384-a | train33 | R39 | M | D02 | d1024 | ctx65k | F434 | K36/30936 | succeeded |
| cg169-p65-d1024-65x16gd4kkv1-u512-a | train33 | R39 | M | D02 | d1024 | ctx65k | F434 | K36/31064 | succeeded |
| cg169-p65-d1024-65x16gd4kkv1-u64-a | train33 | R39 | M | D02 | d1024 | ctx65k | F434 | K22/30616 | succeeded |
| cg169-p65-d1024-65x16gd4kkv1-u8-a | train33 | R39 | M | D02 | d1024 | ctx65k | F434 | K22/30560 | succeeded |
| cg169-p65-d1024-65x16gd4klf128-u256-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K31/30808 | succeeded |
| cg169-p65-d1024-65x16gd4kmean-u768-a | train49 | R28 | TM | D02 | d1024 | ctx65k | F510 | K40/31320 | succeeded |
| cg169-p65-d1024-65x16gd4kmean128f50-u256-a | train44 | R23 | Z | D02 | d1024 | ctx65k | F90 | K40/30808 | succeeded |
| cg169-p65-d1024-65x16gd4kmean512f50-u768-a | train44 | R23 | Z | D02 | d1024 | ctx65k | F91 | K40/31320 | succeeded |
| cg169-p65-d1024-65x16gd4kpeerhalf-u128-a | train40 | R39 | Z | D02 | d1024 | ctx65k | F86 | K24/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kqa-u256-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F430 | K40/30808 | succeeded |
| cg169-p65-d1024-65x16gd4kqb-u128-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K19/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kqb-u32-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K19/30584 | succeeded |
| cg169-p65-d1024-65x16gd4kqb-u64-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K19/30616 | succeeded |
| cg169-p65-d1024-65x16gd4kqb-u8-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K19/30560 | succeeded |
| cg169-p65-d1024-65x16gd4kqbtoreg-u128-a | eval20 | R39 | QB | D02 | d1024 | ctx65k | F28 | K19/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kr-u128-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F397 | K40/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kr-u256-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F397 | K40/30808 | succeeded |
| cg169-p65-d1024-65x16gd4kr-u384-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F397 | K40/30936 | succeeded |
| cg169-p65-d1024-65x16gd4kr-u512-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F397 | K40/31064 | succeeded |
| cg169-p65-d1024-65x16gd4kr-u768-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F397 | K40/31320 | succeeded |
| cg169-p65-d1024-65x16gd4kregtoqb-u128-a | eval20 | R39 | QB | D02 | d1024 | ctx65k | F27 | K40/30680 | succeeded |
| cg169-p65-d1024-65x16gd4krelabelswap-u128-a | train38 | R39 | M | D02 | d1024 | ctx65k | F433 | K24/30680 | succeeded |
| cg169-p65-d1024-65x16gd4krelabelswap-u32-a | train38 | R39 | M | D02 | d1024 | ctx65k | F433 | K24/30584 | succeeded |
| cg169-p65-d1024-65x16gd4krelabelswap-u64-a | train38 | R39 | M | D02 | d1024 | ctx65k | F433 | K24/30616 | succeeded |
| cg169-p65-d1024-65x16gd4krelabelswap-u8-a | train38 | R39 | M | D02 | d1024 | ctx65k | F433 | K24/30560 | succeeded |
| cg169-p65-d1024-65x16gd4krelabelweight-u128-a | train38 | R39 | M | D02 | d1024 | ctx65k | F433 | K25/30680 | succeeded |
| cg169-p65-d1024-65x16gd4krelabelweight-u32-a | train38 | R39 | M | D02 | d1024 | ctx65k | F433 | K25/30584 | succeeded |
| cg169-p65-d1024-65x16gd4krelabelweight-u64-a | train38 | R39 | M | D02 | d1024 | ctx65k | F433 | K25/30616 | succeeded |
| cg169-p65-d1024-65x16gd4krelabelweight-u8-a | train38 | R39 | M | D02 | d1024 | ctx65k | F433 | K25/30560 | succeeded |
| cg169-p65-d1024-65x16gd4ks65537-u128-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K35/30680 | succeeded |
| cg169-p65-d1024-65x16gd4ks65537-u256-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K35/30808 | succeeded |
| cg169-p65-d1024-65x16gd4ks65537-u32-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K35/30584 | succeeded |
| cg169-p65-d1024-65x16gd4ks65537-u384-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K35/30936 | succeeded |
| cg169-p65-d1024-65x16gd4ks65537-u64-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K35/30616 | succeeded |
| cg169-p65-d1024-65x16gd4ks65537-u8-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K35/30560 | succeeded |
| cg169-p65-d1024-65x16gd4ks65538-u128-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K34/30680 | succeeded |
| cg169-p65-d1024-65x16gd4ks65538-u256-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K34/30808 | succeeded |
| cg169-p65-d1024-65x16gd4ks65538-u32-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K34/30584 | succeeded |
| cg169-p65-d1024-65x16gd4ks65538-u384-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K34/30936 | succeeded |
| cg169-p65-d1024-65x16gd4ks65538-u64-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K34/30616 | succeeded |
| cg169-p65-d1024-65x16gd4ks65538-u8-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K34/30560 | succeeded |
| cg169-p65-d1024-65x16gd4ksf128-u256-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K32/30808 | succeeded |
| cg169-p65-d1024-65x16gp128-u128-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K38/30808 | succeeded |
| cg169-p65-d1024-65x16gp128-u256-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K38/30936 | succeeded |
| cg169-p65-d1024-65x16gp128-u32-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K38/30712 | succeeded |
| cg169-p65-d1024-65x16gp128-u384-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K38/31064 | succeeded |
| cg169-p65-d1024-65x16gp128-u512-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K38/31192 | succeeded |
| cg169-p65-d1024-65x16gp128-u64-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K38/30744 | succeeded |
| cg169-p65-d1024-65x16gp128-u640-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K38/31320 | succeeded |
| cg169-p65-d1024-65x16gp128-u8-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K38/30688 | succeeded |
| cg169-p65-d1024-65x16gp128r-u256-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F397 | K38/30936 | succeeded |
| cg169-p65-d1024-65x16gp128r-u384-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F397 | K38/31064 | succeeded |
| cg169-p65-d1024-65x16gp128r-u512-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F397 | K38/31192 | succeeded |
| cg169-p65-d1024-65x16gp128r-u640-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F397 | K38/31320 | succeeded |
| cg169-p65-d1024-65x16gp256-u128-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K37/30936 | succeeded |
| cg169-p65-d1024-65x16gp256-u256-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K37/31064 | succeeded |
| cg169-p65-d1024-65x16gp256-u32-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K37/30840 | succeeded |
| cg169-p65-d1024-65x16gp256-u512-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K37/31320 | succeeded |
| cg169-p65-d1024-65x16gp256-u64-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K37/30872 | succeeded |
| cg169-p65-d1024-65x16gp256-u8-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K37/30816 | succeeded |
| cg169-p65-d1024-65x16gp256r-u128-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F397 | K37/30936 | succeeded |
| cg169-p65-d1024-65x16gp256r-u256-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F397 | K37/31064 | succeeded |
| cg169-p65-d1024-65x16gp256r-u512-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F397 | K37/31320 | succeeded |
| cg169-p65-d1024-65x16gr-u1024-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F376 | K17/40536 | succeeded |
| cg169-p65-d1024-65x16gr-u128-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F397 | K26/39640 | succeeded |
| cg169-p65-d1024-65x16gr-u1429-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F440 | K28/40941 | succeeded |
| cg169-p65-d1024-65x16gr-u256-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F376 | K17/39768 | succeeded |
| cg169-p65-d1024-65x16gr-u512-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F376 | K17/40024 | succeeded |
| cg169-p65-d1024-65x16grdm-u1024-a | eval13 | R39 | M | D02 | d1024 | ctx65k | F377 | K17/40536 | succeeded |
| cg169-p65-d1024-65x16grdp-u1024-a | eval13 | R39 | M | D02 | d1024 | ctx65k | F378 | K17/40536 | succeeded |
| cg169-p65-d1024-65x16grum-u1024-a | eval13 | R39 | M | D02 | d1024 | ctx65k | F390 | K17/40536 | succeeded |
| cg169-p65-d1024-65x16grup-u1024-a | eval13 | R39 | M | D02 | d1024 | ctx65k | F391 | K17/40536 | succeeded |
| cg169-p65-d1024-65x16gs-u1024-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F432 | K16/40536 | succeeded |
| cg169-p65-d1024-65x16gs-u128-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F432 | K16/39640 | succeeded |
| cg169-p65-d1024-65x16gs-u1429-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K29/40941 | succeeded |
| cg169-p65-d1024-65x16gs-u256-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F432 | K16/39768 | succeeded |
| cg169-p65-d1024-65x16gs-u32-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F432 | K16/39544 | succeeded |
| cg169-p65-d1024-65x16gs-u512-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F432 | K16/40024 | succeeded |
| cg169-p65-d1024-65x16gs-u64-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F432 | K16/39576 | succeeded |
| cg169-p65-d1024-65x16gs-u8-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F432 | K16/39520 | succeeded |
| cg169-p65-d1024-65x16gsr-u1024-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F376 | K16/40536 | succeeded |
| cg169-p65-d1024-65x16gsr-u1429-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F440 | K29/40941 | succeeded |
| cg169-p65-d1024-65x32gd4k-u128-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K43/30680 | succeeded |
| cg169-p65-d1024-65x32gd4k-u256-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K43/30808 | succeeded |
| cg169-p65-d1024-65x32gd4k-u32-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K43/30584 | succeeded |
| cg169-p65-d1024-65x32gd4k-u384-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K43/30936 | succeeded |
| cg169-p65-d1024-65x32gd4k-u64-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K43/30616 | succeeded |
| cg169-p65-d1024-65x32gd4k-u8-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K43/30560 | succeeded |
| cg169-p65-d1024-65x4-u1024-a | eval8 | R39 | M | D02 | d1024 | ctx65k | F428 | K46/40536 | succeeded |
| cg169-p65-d1024-65x4-u128-a | eval8 | R39 | M | D02 | d1024 | ctx65k | F428 | K48/39640 | succeeded |
| cg169-p65-d1024-65x4-u1429-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F441 | K50/40941 | succeeded |
| cg169-p65-d1024-65x4-u256-a | eval8 | R39 | M | D02 | d1024 | ctx65k | F428 | K46/39768 | succeeded |
| cg169-p65-d1024-65x4-u32-a | eval8 | R39 | M | D02 | d1024 | ctx65k | F428 | K48/39544 | succeeded |
| cg169-p65-d1024-65x4-u512-a | eval8 | R39 | M | D02 | d1024 | ctx65k | F428 | K46/40024 | succeeded |
| cg169-p65-d1024-65x4-u64-a | eval8 | R39 | M | D02 | d1024 | ctx65k | F428 | K48/39576 | succeeded |
| cg169-p65-d1024-65x4-u8-a | eval8 | R39 | M | D02 | d1024 | ctx65k | F428 | K48/39520 | succeeded |
| cg169-p65-d1024-65x4a10-u128-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F63 | K48/39640 | succeeded |
| cg169-p65-d1024-65x4avg-u128-a | train41 | R39 | Z | D02 | d1024 | ctx65k | F94 | K44/39640 | succeeded |
| cg169-p65-d1024-65x4avg-u256-a | train41 | R39 | Z | D02 | d1024 | ctx65k | F92 | K44/39768 | succeeded |
| cg169-p65-d1024-65x4avg-u512-a | train41 | R39 | Z | D02 | d1024 | ctx65k | F93 | K44/40024 | succeeded |
| cg169-p65-d1024-65x4d4k-u128-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F441 | K55/30680 | succeeded |
| cg169-p65-d1024-65x4d4k-u256-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F441 | K55/30808 | succeeded |
| cg169-p65-d1024-65x4d4k-u32-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F441 | K55/30584 | succeeded |
| cg169-p65-d1024-65x4d4k-u384-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F441 | K55/30936 | succeeded |
| cg169-p65-d1024-65x4d4k-u512-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F441 | K55/31064 | succeeded |
| cg169-p65-d1024-65x4d4k-u64-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F441 | K55/30616 | succeeded |
| cg169-p65-d1024-65x4d4k-u768-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F441 | K55/31320 | succeeded |
| cg169-p65-d1024-65x4d4k-u8-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F441 | K55/30560 | succeeded |
| cg169-p65-d1024-65x4e-u1024-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F439 | K45/40536 | succeeded |
| cg169-p65-d1024-65x4e-u128-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F439 | K49/39640 | succeeded |
| cg169-p65-d1024-65x4e-u256-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F439 | K45/39768 | succeeded |
| cg169-p65-d1024-65x4e-u32-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F439 | K49/39544 | succeeded |
| cg169-p65-d1024-65x4e-u512-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F439 | K45/40024 | succeeded |
| cg169-p65-d1024-65x4e-u64-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F439 | K49/39576 | succeeded |
| cg169-p65-d1024-65x4e-u8-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F439 | K49/39520 | succeeded |
| cg169-p65-d1024-65x4g-u1024-a | eval8 | R39 | M | D02 | d1024 | ctx65k | F432 | K47/40536 | succeeded |
| cg169-p65-d1024-65x4g-u128-a | eval8 | R39 | M | D02 | d1024 | ctx65k | F432 | K47/39640 | succeeded |
| cg169-p65-d1024-65x4g-u1429-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K52/40941 | succeeded |
| cg169-p65-d1024-65x4g-u256-a | eval8 | R39 | M | D02 | d1024 | ctx65k | F432 | K47/39768 | succeeded |
| cg169-p65-d1024-65x4g-u32-a | eval8 | R39 | M | D02 | d1024 | ctx65k | F432 | K47/39544 | succeeded |
| cg169-p65-d1024-65x4g-u512-a | eval8 | R39 | M | D02 | d1024 | ctx65k | F432 | K47/40024 | succeeded |
| cg169-p65-d1024-65x4g-u64-a | eval8 | R39 | M | D02 | d1024 | ctx65k | F432 | K47/39576 | succeeded |
| cg169-p65-d1024-65x4g-u8-a | eval8 | R39 | M | D02 | d1024 | ctx65k | F432 | K47/39520 | succeeded |
| cg169-p65-d1024-65x4gd4k-u128-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K53/30680 | succeeded |
| cg169-p65-d1024-65x4gd4k-u256-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K53/30808 | succeeded |
| cg169-p65-d1024-65x4gd4k-u32-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K53/30584 | succeeded |
| cg169-p65-d1024-65x4gd4k-u384-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K53/30936 | succeeded |
| cg169-p65-d1024-65x4gd4k-u64-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K53/30616 | succeeded |
| cg169-p65-d1024-65x4gd4k-u8-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K53/30560 | succeeded |
| cg169-p65-d1024-65x4gr-u1024-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F376 | K47/40536 | succeeded |
| cg169-p65-d1024-65x4gr-u128-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F376 | K47/39640 | succeeded |
| cg169-p65-d1024-65x4gr-u1429-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F440 | K52/40941 | succeeded |
| cg169-p65-d1024-65x4gr-u256-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F376 | K47/39768 | succeeded |
| cg169-p65-d1024-65x4h-u128-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F441 | K54/30936 | succeeded |
| cg169-p65-d1024-65x4h-u256-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F441 | K54/31064 | succeeded |
| cg169-p65-d1024-65x4h-u32-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F441 | K54/30840 | succeeded |
| cg169-p65-d1024-65x4h-u512-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F441 | K54/31320 | succeeded |
| cg169-p65-d1024-65x4h-u64-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F441 | K54/30872 | succeeded |
| cg169-p65-d1024-65x4h-u8-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F441 | K54/30816 | succeeded |
| cg169-p65-d1024-65x4l2025-u128-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F400 | K48/39640 | succeeded |
| cg169-p65-d1024-65x4s-u1024-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F428 | K44/40536 | succeeded |
| cg169-p65-d1024-65x4s-u128-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F428 | K44/39640 | succeeded |
| cg169-p65-d1024-65x4s-u1429-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F441 | K51/40941 | succeeded |
| cg169-p65-d1024-65x4s-u256-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F428 | K44/39768 | succeeded |
| cg169-p65-d1024-65x4s-u32-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F428 | K44/39544 | succeeded |
| cg169-p65-d1024-65x4s-u512-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F428 | K44/40024 | succeeded |
| cg169-p65-d1024-65x4s-u64-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F428 | K44/39576 | succeeded |
| cg169-p65-d1024-65x4s-u8-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F428 | K44/39520 | succeeded |
| cg169-p65-d1024-65x8gd4k-u128-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K56/30680 | succeeded |
| cg169-p65-d1024-65x8gd4k-u256-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K56/30808 | succeeded |
| cg169-p65-d1024-65x8gd4k-u32-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K56/30584 | succeeded |
| cg169-p65-d1024-65x8gd4k-u384-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K56/30936 | succeeded |
| cg169-p65-d1024-65x8gd4k-u64-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K56/30616 | succeeded |
| cg169-p65-d1024-65x8gd4k-u8-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K56/30560 | succeeded |
| cg169-p65-d1024-65x8gd4ks65537-u128-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K58/30680 | succeeded |
| cg169-p65-d1024-65x8gd4ks65537-u256-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K58/30808 | succeeded |
| cg169-p65-d1024-65x8gd4ks65537-u32-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K58/30584 | succeeded |
| cg169-p65-d1024-65x8gd4ks65537-u384-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K58/30936 | succeeded |
| cg169-p65-d1024-65x8gd4ks65537-u64-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K58/30616 | succeeded |
| cg169-p65-d1024-65x8gd4ks65537-u8-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K58/30560 | succeeded |
| cg169-p65-d1024-65x8gd4ks65538-u128-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K57/30680 | succeeded |
| cg169-p65-d1024-65x8gd4ks65538-u256-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K57/30808 | succeeded |
| cg169-p65-d1024-65x8gd4ks65538-u32-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K57/30584 | succeeded |
| cg169-p65-d1024-65x8gd4ks65538-u384-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K57/30936 | succeeded |
| cg169-p65-d1024-65x8gd4ks65538-u64-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K57/30616 | succeeded |
| cg169-p65-d1024-65x8gd4ks65538-u8-a | eval11 | R39 | M | D02 | d1024 | ctx65k | F433 | K57/30560 | succeeded |
| cg169-p65-d1536-65x16-u1024-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F441 | K68/118410 | succeeded |
| cg169-p65-d1536-65x16-u128-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F428 | K69/117514 | succeeded |
| cg169-p65-d1536-65x16-u256-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F441 | K68/117642 | succeeded |
| cg169-p65-d1536-65x16-u32-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F428 | K69/117418 | succeeded |
| cg169-p65-d1536-65x16-u512-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F441 | K68/117898 | succeeded |
| cg169-p65-d1536-65x16-u64-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F428 | K69/117450 | succeeded |
| cg169-p65-d1536-65x16-u8-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F428 | K69/117394 | succeeded |
| cg169-p65-d1536-65x16cp4-u128-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F441 | K73/117514 | succeeded |
| cg169-p65-d1536-65x16cp4-u256-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F441 | K73/117642 | succeeded |
| cg169-p65-d1536-65x16cp4-u32-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F441 | K73/117418 | succeeded |
| cg169-p65-d1536-65x16cp4-u512-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F441 | K73/117898 | succeeded |
| cg169-p65-d1536-65x16cp4-u64-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F441 | K73/117450 | succeeded |
| cg169-p65-d1536-65x16cp4-u8-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F441 | K73/117394 | succeeded |
| cg169-p65-d1536-65x16g-u128-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K72/117514 | succeeded |
| cg169-p65-d1536-65x16g-u256-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K72/117642 | succeeded |
| cg169-p65-d1536-65x16g-u32-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K72/117418 | succeeded |
| cg169-p65-d1536-65x16g-u512-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K72/117898 | succeeded |
| cg169-p65-d1536-65x16g-u64-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K72/117450 | succeeded |
| cg169-p65-d1536-65x16g-u8-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K72/117394 | succeeded |
| cg169-p65-d1536-65x16gd4k-u1024-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K71/91791 | succeeded |
| cg169-p65-d1536-65x16gd4k-u128-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K74/90895 | succeeded |
| cg169-p65-d1536-65x16gd4k-u1280-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K71/92047 | succeeded |
| cg169-p65-d1536-65x16gd4k-u1536-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K71/92303 | succeeded |
| cg169-p65-d1536-65x16gd4k-u1664-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K71/92431 | succeeded |
| cg169-p65-d1536-65x16gd4k-u1792-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K71/92559 | succeeded |
| cg169-p65-d1536-65x16gd4k-u2048-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K71/92815 | succeeded |
| cg169-p65-d1536-65x16gd4k-u2304-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K71/93071 | succeeded |
| cg169-p65-d1536-65x16gd4k-u256-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K74/91023 | succeeded |
| cg169-p65-d1536-65x16gd4k-u2560-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K71/93327 | succeeded |
| cg169-p65-d1536-65x16gd4k-u32-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K74/90799 | succeeded |
| cg169-p65-d1536-65x16gd4k-u384-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K74/91151 | succeeded |
| cg169-p65-d1536-65x16gd4k-u512-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K74/91279 | succeeded |
| cg169-p65-d1536-65x16gd4k-u64-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K74/90831 | succeeded |
| cg169-p65-d1536-65x16gd4k-u768-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K74/91535 | succeeded |
| cg169-p65-d1536-65x16gd4k-u8-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K74/90775 | succeeded |
| cg169-p65-d1536-65x16gd4kcool-u768-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K75/91535 | succeeded |
| cg169-p65-d1536-65x16gd4kmean-u2048-a | train49 | R34 | TM | D02 | d1536 | ctx65k | F546 | K71/92815 | succeeded |
| cg169-p65-d1536-65x16gd4kmean-u2560-a | train49 | R34 | TM | D02 | d1536 | ctx65k | F585 | K71/93327 | succeeded |
| cg169-p65-d1536-65x16gd4kmean-u768-a | train49 | R34 | TM | D02 | d1536 | ctx65k | F544 | K74/91535 | succeeded |
| cg169-p65-d1536-65x32gd4k-u1024-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K76/91791 | succeeded |
| cg169-p65-d1536-65x32gd4k-u128-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K76/90895 | succeeded |
| cg169-p65-d1536-65x32gd4k-u256-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K76/91023 | succeeded |
| cg169-p65-d1536-65x32gd4k-u512-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K76/91279 | succeeded |
| cg169-p65-d1536-65x32gd4k-u768-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K76/91535 | succeeded |
| cg169-p65-d1536-65x4-u1024-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F441 | K78/118410 | succeeded |
| cg169-p65-d1536-65x4-u128-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F428 | K79/117514 | succeeded |
| cg169-p65-d1536-65x4-u256-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F441 | K78/117642 | succeeded |
| cg169-p65-d1536-65x4-u32-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F428 | K79/117418 | succeeded |
| cg169-p65-d1536-65x4-u512-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F441 | K78/117898 | succeeded |
| cg169-p65-d1536-65x4-u64-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F428 | K79/117450 | succeeded |
| cg169-p65-d1536-65x4-u8-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F428 | K79/117394 | succeeded |
| cg169-p65-d1536-65x4a10-u128-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F63 | K79/117514 | succeeded |
| cg169-p65-d1536-65x4cp4-u128-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F441 | K81/117514 | succeeded |
| cg169-p65-d1536-65x4cp4-u256-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F441 | K81/117642 | succeeded |
| cg169-p65-d1536-65x4cp4-u32-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F441 | K81/117418 | succeeded |
| cg169-p65-d1536-65x4cp4-u512-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F441 | K81/117898 | succeeded |
| cg169-p65-d1536-65x4cp4-u64-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F441 | K81/117450 | succeeded |
| cg169-p65-d1536-65x4cp4-u8-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F441 | K81/117394 | succeeded |
| cg169-p65-d1536-65x4g-u128-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K80/117514 | succeeded |
| cg169-p65-d1536-65x4g-u256-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K80/117642 | succeeded |
| cg169-p65-d1536-65x4g-u32-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K80/117418 | succeeded |
| cg169-p65-d1536-65x4g-u512-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K80/117898 | succeeded |
| cg169-p65-d1536-65x4g-u64-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K80/117450 | succeeded |
| cg169-p65-d1536-65x4g-u8-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K80/117394 | succeeded |
| cg169-p65-d1536-65x4gd4k-u1024-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K77/91791 | succeeded |
| cg169-p65-d1536-65x4gd4k-u128-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K77/90895 | succeeded |
| cg169-p65-d1536-65x4gd4k-u256-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K77/91023 | succeeded |
| cg169-p65-d1536-65x4gd4k-u512-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K77/91279 | succeeded |
| cg169-p65-d1536-65x4gd4k-u768-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K77/91535 | succeeded |
| cg169-p65-d1536-65x8gd4k-u1024-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K82/91791 | succeeded |
| cg169-p65-d1536-65x8gd4k-u128-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K82/90895 | succeeded |
| cg169-p65-d1536-65x8gd4k-u256-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K82/91023 | succeeded |
| cg169-p65-d1536-65x8gd4k-u512-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K82/91279 | succeeded |
| cg169-p65-d1536-65x8gd4k-u768-a | eval11 | R31 | M | D02 | d1536 | ctx65k | F433 | K82/91535 | succeeded |
| cg169-p65-d2048-65x16-u128-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F441 | K96/222964 | succeeded |
| cg169-p65-d2048-65x16-u256-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F441 | K96/223092 | succeeded |
| cg169-p65-d2048-65x16-u32-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F428 | K96/222868 | succeeded |
| cg169-p65-d2048-65x16-u512-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F441 | K96/223348 | succeeded |
| cg169-p65-d2048-65x16-u64-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F428 | K96/222900 | succeeded |
| cg169-p65-d2048-65x16-u8-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F428 | K96/222844 | succeeded |
| cg169-p65-d2048-65x16g-u1024-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K94/223860 | succeeded |
| cg169-p65-d2048-65x16g-u128-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K97/222964 | succeeded |
| cg169-p65-d2048-65x16g-u2048-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K94/224884 | succeeded |
| cg169-p65-d2048-65x16g-u256-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K97/223092 | succeeded |
| cg169-p65-d2048-65x16g-u32-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K97/222868 | succeeded |
| cg169-p65-d2048-65x16g-u512-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K97/223348 | succeeded |
| cg169-p65-d2048-65x16g-u64-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K97/222900 | succeeded |
| cg169-p65-d2048-65x16g-u8-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K97/222844 | succeeded |
| cg169-p65-d2048-65x16gd4k-u1024-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K92/221812 | succeeded |
| cg169-p65-d2048-65x16gd4k-u128-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K92/220916 | succeeded |
| cg169-p65-d2048-65x16gd4k-u1466-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K92/222254 | succeeded |
| cg169-p65-d2048-65x16gd4k-u1536-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K92/222324 | succeeded |
| cg169-p65-d2048-65x16gd4k-u1594-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K92/222382 | succeeded |
| cg169-p65-d2048-65x16gd4k-u1850-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K92/222638 | succeeded |
| cg169-p65-d2048-65x16gd4k-u2048-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K92/222836 | succeeded |
| cg169-p65-d2048-65x16gd4k-u2048-recentn125-a | train34 | R20 | M | D02 | d2048 | ctx65k | F437 | K92/222836 | succeeded |
| cg169-p65-d2048-65x16gd4k-u2048-recentp125-a | train34 | R20 | M | D02 | d2048 | ctx65k | F438 | K92/222836 | succeeded |
| cg169-p65-d2048-65x16gd4k-u2176-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K95/222964 | succeeded |
| cg169-p65-d2048-65x16gd4k-u2304-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K95/223092 | succeeded |
| cg169-p65-d2048-65x16gd4k-u2362-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K95/223150 | succeeded |
| cg169-p65-d2048-65x16gd4k-u256-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K92/221044 | succeeded |
| cg169-p65-d2048-65x16gd4k-u2560-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K95/223348 | succeeded |
| cg169-p65-d2048-65x16gd4k-u3072-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K95/223860 | succeeded |
| cg169-p65-d2048-65x16gd4k-u32-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K92/220820 | succeeded |
| cg169-p65-d2048-65x16gd4k-u3386-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K95/224174 | succeeded |
| cg169-p65-d2048-65x16gd4k-u3584-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K95/224372 | succeeded |
| cg169-p65-d2048-65x16gd4k-u384-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K92/221172 | succeeded |
| cg169-p65-d2048-65x16gd4k-u4096-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K95/224884 | succeeded |
| cg169-p65-d2048-65x16gd4k-u4352-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K98/225140 | succeeded |
| cg169-p65-d2048-65x16gd4k-u4608-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K98/225396 | succeeded |
| cg169-p65-d2048-65x16gd4k-u4864-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K98/225652 | succeeded |
| cg169-p65-d2048-65x16gd4k-u512-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K92/221300 | succeeded |
| cg169-p65-d2048-65x16gd4k-u5120-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K98/225908 | succeeded |
| cg169-p65-d2048-65x16gd4k-u5376-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K98/226164 | succeeded |
| cg169-p65-d2048-65x16gd4k-u5632-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K98/226420 | succeeded |
| cg169-p65-d2048-65x16gd4k-u5888-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K98/226676 | succeeded |
| cg169-p65-d2048-65x16gd4k-u6144-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K98/226932 | succeeded |
| cg169-p65-d2048-65x16gd4k-u64-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K92/220852 | succeeded |
| cg169-p65-d2048-65x16gd4k-u768-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K92/221556 | succeeded |
| cg169-p65-d2048-65x16gd4k-u8-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K92/220796 | succeeded |
| cg169-p65-d2048-65x16gd4kcool-u2048-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K93/222836 | succeeded |
| cg169-p65-d2048-65x16gd4kmean-u4096-a | train49 | R18 | TM | D02 | d2048 | ctx65k | F490 | K95/224884 | succeeded |
| cg169-p65-d2048-65x16gd4kmean-u5120-a | train49 | R18 | TM | D02 | d2048 | ctx65k | F500 | K98/225908 | succeeded |
| cg169-p65-d2048-65x16gd4kmean-u6144-a | train49 | R18 | TM | D02 | d2048 | ctx65k | F506 | K98/226932 | succeeded |
| cg169-p65-d2048-65x16gd4kmean1536f50-u2048-a | train44 | R20 | Z | D02 | d2048 | ctx65k | F95 | K92/222836 | succeeded |
| cg169-p65-d2048-65x16gd4kmean1850f50-u2048-a | train44 | R20 | Z | D02 | d2048 | ctx65k | F96 | K92/222836 | succeeded |
| cg169-p65-d2048-65x16gd4kr-u1024-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F397 | K92/221812 | succeeded |
| cg169-p65-d2048-65x16gd4kr-u2048-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F397 | K92/222836 | succeeded |
| cg169-p65-d2048-65x16gd4kr-u512-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F397 | K92/221300 | succeeded |
| cg169-p65-d2048-65x16gr-u1024-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F397 | K94/223860 | succeeded |
| cg169-p65-d2048-65x16gr-u128-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F376 | K97/222964 | succeeded |
| cg169-p65-d2048-65x16gr-u2048-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F397 | K94/224884 | succeeded |
| cg169-p65-d2048-65x16gr-u256-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F376 | K97/223092 | succeeded |
| cg169-p65-d2048-65x16gr-u512-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F440 | K97/223348 | succeeded |
| cg169-p65-d2048-65x4-u1024-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F441 | K101/223860 | succeeded |
| cg169-p65-d2048-65x4-u128-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F441 | K102/222964 | succeeded |
| cg169-p65-d2048-65x4-u2048-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F441 | K101/224884 | succeeded |
| cg169-p65-d2048-65x4-u256-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F441 | K102/223092 | succeeded |
| cg169-p65-d2048-65x4-u32-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F441 | K102/222868 | succeeded |
| cg169-p65-d2048-65x4-u512-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F441 | K102/223348 | succeeded |
| cg169-p65-d2048-65x4-u64-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F441 | K102/222900 | succeeded |
| cg169-p65-d2048-65x4-u8-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F441 | K102/222844 | succeeded |
| cg169-p65-d2048-65x4a10-u512-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F63 | K102/223348 | succeeded |
| cg169-p65-d2048-65x4g-u128-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K103/222964 | succeeded |
| cg169-p65-d2048-65x4g-u256-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K103/223092 | succeeded |
| cg169-p65-d2048-65x4g-u32-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F432 | K103/222868 | succeeded |
| cg169-p65-d2048-65x4g-u512-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K103/223348 | succeeded |
| cg169-p65-d2048-65x4g-u64-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F432 | K103/222900 | succeeded |
| cg169-p65-d2048-65x4g-u8-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F432 | K103/222844 | succeeded |
| cg169-p65-d2048-65x4gd4k-u1024-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K100/221812 | running |
| cg169-p65-d2048-65x4gd4k-u512-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K100/221300 | succeeded |
| cg169-p65-d2048-65x4gr-u128-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F376 | K103/222964 | succeeded |
| cg169-p65-d2048-65x4gr-u256-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F376 | K103/223092 | succeeded |
| cg169-p65-d2048-65x4gr-u512-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F376 | K103/223348 | succeeded |
| cg169-p65-d2048-65x4lr-u128-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F441 | K99/222964 | succeeded |
| cg169-p65-d2048-65x4lr-u32-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F441 | K99/222868 | succeeded |
| cg169-p65-d2048-65x4lr-u64-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F441 | K99/222900 | succeeded |
| cg169-p65-d2048-65x4lr-u8-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F441 | K99/222844 | succeeded |
| cg169-p65-d2048-65x8gd4k-u1024-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K104/221812 | succeeded |
| cg169-p65-d2048-65x8gd4k-u1850-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K104/222638 | succeeded |
| cg169-p65-d2048-65x8gd4k-u2048-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K104/222836 | succeeded |
| cg169-p65-d2048-65x8gd4k-u512-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F433 | K104/221300 | succeeded |
| cg169-p65-d512-65x1-u128-a | eval4 | R39 | M | D02 | d512 | ctx65k | F428 | K122/5211 | succeeded |
| cg169-p65-d512-65x1-u32-a | eval4 | R39 | M | D02 | d512 | ctx65k | F428 | K122/5115 | succeeded |
| cg169-p65-d512-65x1-u64-a | eval4 | R39 | M | D02 | d512 | ctx65k | F428 | K122/5147 | succeeded |
| cg169-p65-d512-65x1-u8-a | eval4 | R39 | M | D02 | d512 | ctx65k | F428 | K122/5091 | succeeded |
| cg169-p65-d512-65x16-u128-a | eval4 | R39 | M | D02 | d512 | ctx65k | F428 | K123/5211 | succeeded |
| cg169-p65-d512-65x16-u32-a | eval4 | R39 | M | D02 | d512 | ctx65k | F428 | K123/5115 | succeeded |
| cg169-p65-d512-65x16-u64-a | eval4 | R39 | M | D02 | d512 | ctx65k | F428 | K123/5147 | succeeded |
| cg169-p65-d512-65x16-u8-a | eval4 | R39 | M | D02 | d512 | ctx65k | F428 | K123/5091 | succeeded |
| cg169-p65-d512-65x16g-u128-a | eval6 | R39 | M | D02 | d512 | ctx65k | F318 | K124/5211 | succeeded |
| cg169-p65-d512-65x16g-u32-a | eval6 | R39 | M | D02 | d512 | ctx65k | F318 | K124/5115 | succeeded |
| cg169-p65-d512-65x16g-u64-a | eval6 | R39 | M | D02 | d512 | ctx65k | F318 | K124/5147 | succeeded |
| cg169-p65-d512-65x16g-u8-a | eval6 | R39 | M | D02 | d512 | ctx65k | F318 | K124/5091 | succeeded |
| cg169-p65-d512-65x16gs-u128-a | eval6 | R39 | M | D02 | d512 | ctx65k | F428 | K124/5211 | succeeded |
| cg169-p65-d512-65x16sg-u128-a | eval6 | R39 | M | D02 | d512 | ctx65k | F431 | K123/5211 | succeeded |
| cg169-p65-d512-65x4-u128-a | eval8 | R39 | M | D02 | d512 | ctx65k | F428 | K125/5211 | succeeded |
| cg169-p65-d512-65x4f-u128-a | eval11 | R39 | M | D02 | d512 | ctx65k | F428 | K126/5211 | succeeded |
| cg169-p65-d512-65x4f-u184-a | eval11 | R39 | M | D02 | d512 | ctx65k | F428 | K126/5267 | succeeded |
| cg169-p65-d512-65x4f-u32-a | eval11 | R39 | M | D02 | d512 | ctx65k | F428 | K126/5115 | succeeded |
| cg169-p65-d512-65x4f-u64-a | eval11 | R39 | M | D02 | d512 | ctx65k | F428 | K126/5147 | succeeded |
| cg169-p65-d512-65x4f-u8-a | eval11 | R39 | M | D02 | d512 | ctx65k | F428 | K126/5091 | succeeded |
| cg169-p65-d512-65x4fg-u128-a | eval11 | R39 | M | D02 | d512 | ctx65k | F432 | K127/5211 | succeeded |
| cg169-p65-d512-65x4fg-u184-a | eval11 | R39 | M | D02 | d512 | ctx65k | F432 | K127/5267 | succeeded |
| cg169-p65-d512-65x4fg-u32-a | eval11 | R39 | M | D02 | d512 | ctx65k | F432 | K127/5115 | succeeded |
| cg169-p65-d512-65x4fg-u64-a | eval11 | R39 | M | D02 | d512 | ctx65k | F432 | K127/5147 | succeeded |
| cg169-p65-d512-65x4fg-u8-a | eval11 | R39 | M | D02 | d512 | ctx65k | F432 | K127/5091 | succeeded |
| cg169-p65-d512-65x4fgr-u128-a | eval11 | R39 | M | D02 | d512 | ctx65k | F376 | K127/5211 | succeeded |
| cg169-p65-d512-65x4fgr-u184-a | eval11 | R39 | M | D02 | d512 | ctx65k | F376 | K127/5267 | succeeded |
| cg169-p65-d512-65x64-u128-a | eval8 | R39 | M | D02 | d512 | ctx65k | F428 | K128/5211 | succeeded |
| cg169-p65-d768-65x1-u128-a | eval8 | R39 | M | D02 | d768 | ctx65k | F428 | K139/14897 | succeeded |
| cg169-p65-d768-65x1-u256-a | eval8 | R39 | M | D02 | d768 | ctx65k | F428 | K140/15025 | succeeded |
| cg169-p65-d768-65x1-u32-a | eval8 | R39 | M | D02 | d768 | ctx65k | F428 | K139/14801 | succeeded |
| cg169-p65-d768-65x1-u384-a | eval8 | R39 | M | D02 | d768 | ctx65k | F428 | K140/15153 | succeeded |
| cg169-p65-d768-65x1-u64-a | eval8 | R39 | M | D02 | d768 | ctx65k | F428 | K139/14833 | succeeded |
| cg169-p65-d768-65x1-u8-a | eval8 | R39 | M | D02 | d768 | ctx65k | F428 | K139/14777 | succeeded |
| cg169-p65-d768-65x16-u128-a | eval8 | R39 | M | D02 | d768 | ctx65k | F428 | K174/14897 | succeeded |
| cg169-p65-d768-65x16-u256-a | eval8 | R39 | M | D02 | d768 | ctx65k | F428 | K174/15025 | succeeded |
| cg169-p65-d768-65x16-u32-a | eval8 | R39 | M | D02 | d768 | ctx65k | F428 | K174/14801 | succeeded |
| cg169-p65-d768-65x16-u384-a | eval8 | R39 | M | D02 | d768 | ctx65k | F428 | K174/15153 | succeeded |
| cg169-p65-d768-65x16-u512-a | eval11 | R39 | M | D02 | d768 | ctx65k | F441 | K178/15281 | succeeded |
| cg169-p65-d768-65x16-u534-a | eval11 | R39 | M | D02 | d768 | ctx65k | F441 | K178/15303 | succeeded |
| cg169-p65-d768-65x16-u64-a | eval8 | R39 | M | D02 | d768 | ctx65k | F428 | K174/14833 | succeeded |
| cg169-p65-d768-65x16-u8-a | eval8 | R39 | M | D02 | d768 | ctx65k | F428 | K174/14777 | succeeded |
| cg169-p65-d768-65x16ad4k-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F430 | K163/11548 | succeeded |
| cg169-p65-d768-65x16ad4k-u256-a | eval11 | R39 | M | D02 | d768 | ctx65k | F430 | K163/11676 | succeeded |
| cg169-p65-d768-65x16ad4k-u32-a | eval11 | R39 | M | D02 | d768 | ctx65k | F430 | K163/11452 | succeeded |
| cg169-p65-d768-65x16ad4k-u64-a | eval11 | R39 | M | D02 | d768 | ctx65k | F430 | K163/11484 | succeeded |
| cg169-p65-d768-65x16ad4k-u8-a | eval11 | R39 | M | D02 | d768 | ctx65k | F430 | K163/11428 | succeeded |
| cg169-p65-d768-65x16ad4kqg-u256-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K163/11676 | succeeded |
| cg169-p65-d768-65x16g-u128-a | eval8 | R39 | M | D02 | d768 | ctx65k | F432 | K159/14897 | succeeded |
| cg169-p65-d768-65x16g-u256-a | eval8 | R39 | M | D02 | d768 | ctx65k | F432 | K175/15025 | succeeded |
| cg169-p65-d768-65x16g-u32-a | eval8 | R39 | M | D02 | d768 | ctx65k | F432 | K159/14801 | succeeded |
| cg169-p65-d768-65x16g-u384-a | eval8 | R39 | M | D02 | d768 | ctx65k | F432 | K175/15153 | succeeded |
| cg169-p65-d768-65x16g-u512-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K179/15281 | succeeded |
| cg169-p65-d768-65x16g-u534-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K179/15303 | succeeded |
| cg169-p65-d768-65x16g-u64-a | eval8 | R39 | M | D02 | d768 | ctx65k | F432 | K159/14833 | succeeded |
| cg169-p65-d768-65x16g-u8-a | eval8 | R39 | M | D02 | d768 | ctx65k | F432 | K159/14777 | succeeded |
| cg169-p65-d768-65x16gd4k-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K182/11548 | succeeded |
| cg169-p65-d768-65x16gd4k-u256-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K182/11676 | succeeded |
| cg169-p65-d768-65x16gd4k-u32-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K182/11452 | succeeded |
| cg169-p65-d768-65x16gd4k-u384-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K182/11804 | succeeded |
| cg169-p65-d768-65x16gd4k-u512-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K182/11932 | succeeded |
| cg169-p65-d768-65x16gd4k-u64-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K182/11484 | succeeded |
| cg169-p65-d768-65x16gd4k-u768-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K182/12188 | succeeded |
| cg169-p65-d768-65x16gd4k-u8-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K182/11428 | succeeded |
| cg169-p65-d768-65x16gd4kadam-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K166/11548 | succeeded |
| cg169-p65-d768-65x16gd4kadam-u256-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K166/11676 | succeeded |
| cg169-p65-d768-65x16gd4kadam-u32-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K166/11452 | succeeded |
| cg169-p65-d768-65x16gd4kadam-u64-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K166/11484 | succeeded |
| cg169-p65-d768-65x16gd4kadam-u8-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K166/11428 | succeeded |
| cg169-p65-d768-65x16gd4kadamr-u256-a | eval11 | R39 | M | D02 | d768 | ctx65k | F397 | K166/11676 | succeeded |
| cg169-p65-d768-65x16gd4kall-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K172/11548 | succeeded |
| cg169-p65-d768-65x16gd4kall-u256-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K172/11676 | succeeded |
| cg169-p65-d768-65x16gd4kall-u32-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K172/11452 | succeeded |
| cg169-p65-d768-65x16gd4kall-u64-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K172/11484 | succeeded |
| cg169-p65-d768-65x16gd4kall-u8-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K172/11428 | succeeded |
| cg169-p65-d768-65x16gd4kallr-u256-a | eval11 | R39 | M | D02 | d768 | ctx65k | F397 | K172/11676 | succeeded |
| cg169-p65-d768-65x16gd4kbank-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K167/11548 | succeeded |
| cg169-p65-d768-65x16gd4kbank-u256-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K167/11676 | succeeded |
| cg169-p65-d768-65x16gd4kbank-u32-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K167/11452 | succeeded |
| cg169-p65-d768-65x16gd4kbank-u64-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K167/11484 | succeeded |
| cg169-p65-d768-65x16gd4kbank-u8-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K167/11428 | succeeded |
| cg169-p65-d768-65x16gd4kbankr-u256-a | eval11 | R39 | M | D02 | d768 | ctx65k | F397 | K167/11676 | succeeded |
| cg169-p65-d768-65x16gd4kboth-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K168/11548 | succeeded |
| cg169-p65-d768-65x16gd4kboth-u256-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K168/11676 | succeeded |
| cg169-p65-d768-65x16gd4kboth-u32-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K168/11452 | succeeded |
| cg169-p65-d768-65x16gd4kboth-u64-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K168/11484 | succeeded |
| cg169-p65-d768-65x16gd4kboth-u8-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K168/11428 | succeeded |
| cg169-p65-d768-65x16gd4kbothr-u256-a | eval11 | R39 | M | D02 | d768 | ctx65k | F397 | K168/11676 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p35-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K141/11548 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p35-u32-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K141/11452 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p35-u64-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K141/11484 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p35-u8-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K141/11428 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p5-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K142/11548 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p5-u32-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K142/11452 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p5-u64-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K142/11484 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p5-u8-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K142/11428 | succeeded |
| cg169-p65-d768-65x16gd4kchoicerestricted-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K143/11548 | succeeded |
| cg169-p65-d768-65x16gd4kchoicerestricted-u64-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K143/11484 | succeeded |
| cg169-p65-d768-65x16gd4kchoiceunrestricted-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K144/11548 | succeeded |
| cg169-p65-d768-65x16gd4kchoiceunrestricted-u64-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K144/11484 | succeeded |
| cg169-p65-d768-65x16gd4kcool-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K145/11548 | succeeded |
| cg169-p65-d768-65x16gd4kcool-u768-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K181/12188 | succeeded |
| cg169-p65-d768-65x16gd4kdstadaptive-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K146/11548 | succeeded |
| cg169-p65-d768-65x16gd4kdstadaptive-u32-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K146/11452 | succeeded |
| cg169-p65-d768-65x16gd4kdstadaptive-u64-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K146/11484 | succeeded |
| cg169-p65-d768-65x16gd4kdstadaptive-u8-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K146/11428 | succeeded |
| cg169-p65-d768-65x16gd4kdstce-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K147/11548 | succeeded |
| cg169-p65-d768-65x16gd4kdstce-u32-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K147/11452 | succeeded |
| cg169-p65-d768-65x16gd4kdstce-u64-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K147/11484 | succeeded |
| cg169-p65-d768-65x16gd4kdstce-u8-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K147/11428 | succeeded |
| cg169-p65-d768-65x16gd4kdstconstant-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K148/11548 | succeeded |
| cg169-p65-d768-65x16gd4kdstconstant-u32-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K148/11452 | succeeded |
| cg169-p65-d768-65x16gd4kdstconstant-u64-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K148/11484 | succeeded |
| cg169-p65-d768-65x16gd4kdstconstant-u8-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K148/11428 | succeeded |
| cg169-p65-d768-65x16gd4kgattn0p5-u128-a | train35 | R39 | M | D02 | d768 | ctx65k | F433 | K150/11548 | succeeded |
| cg169-p65-d768-65x16gd4kgattn0p5-u32-a | train35 | R39 | M | D02 | d768 | ctx65k | F433 | K150/11452 | succeeded |
| cg169-p65-d768-65x16gd4kgattn0p5-u64-a | train35 | R39 | M | D02 | d768 | ctx65k | F433 | K150/11484 | succeeded |
| cg169-p65-d768-65x16gd4kgattn0p5-u8-a | train35 | R39 | M | D02 | d768 | ctx65k | F433 | K150/11428 | succeeded |
| cg169-p65-d768-65x16gd4kgattn2-u128-a | train35 | R39 | M | D02 | d768 | ctx65k | F433 | K151/11548 | succeeded |
| cg169-p65-d768-65x16gd4kgattn2-u256-a | train35 | R39 | M | D02 | d768 | ctx65k | F433 | K169/11676 | succeeded |
| cg169-p65-d768-65x16gd4kgattn2-u32-a | train35 | R39 | M | D02 | d768 | ctx65k | F433 | K151/11452 | succeeded |
| cg169-p65-d768-65x16gd4kgattn2-u64-a | train35 | R39 | M | D02 | d768 | ctx65k | F433 | K151/11484 | succeeded |
| cg169-p65-d768-65x16gd4kgattn2-u8-a | train35 | R39 | M | D02 | d768 | ctx65k | F433 | K151/11428 | succeeded |
| cg169-p65-d768-65x16gd4kgattn4-u128-a | train35 | R39 | M | D02 | d768 | ctx65k | F433 | K152/11548 | succeeded |
| cg169-p65-d768-65x16gd4kgattn4-u256-a | train35 | R39 | M | D02 | d768 | ctx65k | F433 | K170/11676 | succeeded |
| cg169-p65-d768-65x16gd4kgattn4-u32-a | train35 | R39 | M | D02 | d768 | ctx65k | F433 | K152/11452 | succeeded |
| cg169-p65-d768-65x16gd4kgattn4-u64-a | train35 | R39 | M | D02 | d768 | ctx65k | F433 | K152/11484 | succeeded |
| cg169-p65-d768-65x16gd4kgattn4-u8-a | train35 | R39 | M | D02 | d768 | ctx65k | F433 | K152/11428 | succeeded |
| cg169-p65-d768-65x16gd4khgradaligned-u128-a | train39 | R39 | M | D02 | d768 | ctx65k | F433 | K153/11548 | succeeded |
| cg169-p65-d768-65x16gd4khgradaligned-u32-a | train39 | R39 | M | D02 | d768 | ctx65k | F433 | K153/11452 | succeeded |
| cg169-p65-d768-65x16gd4khgradaligned-u64-a | train39 | R39 | M | D02 | d768 | ctx65k | F433 | K153/11484 | succeeded |
| cg169-p65-d768-65x16gd4khgradaligned-u8-a | train39 | R39 | M | D02 | d768 | ctx65k | F433 | K153/11428 | succeeded |
| cg169-p65-d768-65x16gd4khgradrotated-u128-a | train39 | R39 | M | D02 | d768 | ctx65k | F433 | K154/11548 | succeeded |
| cg169-p65-d768-65x16gd4khgradrotated-u32-a | train39 | R39 | M | D02 | d768 | ctx65k | F433 | K154/11452 | succeeded |
| cg169-p65-d768-65x16gd4khgradrotated-u64-a | train39 | R39 | M | D02 | d768 | ctx65k | F433 | K154/11484 | succeeded |
| cg169-p65-d768-65x16gd4khgradrotated-u8-a | train39 | R39 | M | D02 | d768 | ctx65k | F433 | K154/11428 | succeeded |
| cg169-p65-d768-65x16gd4klf128-u256-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K171/11676 | succeeded |
| cg169-p65-d768-65x16gd4kmean-u256-a | train49 | R24 | TM | D02 | d768 | ctx65k | F448 | K182/11676 | succeeded |
| cg169-p65-d768-65x16gd4kmean-u768-a | train49 | R24 | TM | D02 | d768 | ctx65k | F450 | K182/12188 | succeeded |
| cg169-p65-d768-65x16gd4kmean128f50-u256-a | train44 | R23 | Z | D02 | d768 | ctx65k | F110 | K182/11676 | succeeded |
| cg169-p65-d768-65x16gd4kmean512f50-u768-a | train44 | R23 | Z | D02 | d768 | ctx65k | F114 | K182/12188 | succeeded |
| cg169-p65-d768-65x16gd4kpeerhalf-u128-a | train40 | R39 | Z | D02 | d768 | ctx65k | F105 | K157/11548 | succeeded |
| cg169-p65-d768-65x16gd4kpeersa-u128-a | train40 | R39 | Z | D02 | d768 | ctx65k | F109 | K157/11548 | succeeded |
| cg169-p65-d768-65x16gd4kpeerwa-u128-a | train40 | R39 | Z | D02 | d768 | ctx65k | F102 | K158/11548 | succeeded |
| cg169-p65-d768-65x16gd4kpeerwhalf-u128-a | train40 | R39 | Z | D02 | d768 | ctx65k | F112 | K158/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqa-u256-a | eval11 | R39 | M | D02 | d768 | ctx65k | F430 | K182/11676 | succeeded |
| cg169-p65-d768-65x16gd4kqb-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K149/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqb-u32-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K149/11452 | succeeded |
| cg169-p65-d768-65x16gd4kqb-u64-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K149/11484 | succeeded |
| cg169-p65-d768-65x16gd4kqb-u8-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K149/11428 | succeeded |
| cg169-p65-d768-65x16gd4kqbself-u128-a | eval20 | R39 | QB | D02 | d768 | ctx65k | F30 | K182/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqbtoreg-u128-a | eval20 | R39 | QB | D02 | d768 | ctx65k | F30 | K149/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqgate0p1-u128-a | train37 | R39 | M | D02 | d768 | ctx65k | F436 | K155/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqgate0p1-u32-a | train37 | R39 | M | D02 | d768 | ctx65k | F436 | K155/11452 | succeeded |
| cg169-p65-d768-65x16gd4kqgate0p1-u64-a | train37 | R39 | M | D02 | d768 | ctx65k | F436 | K155/11484 | succeeded |
| cg169-p65-d768-65x16gd4kqgate0p1-u8-a | train37 | R39 | M | D02 | d768 | ctx65k | F436 | K155/11428 | succeeded |
| cg169-p65-d768-65x16gd4kqgate0p1base-u128-a | train37 | R39 | M | D02 | d768 | ctx65k | F436 | K182/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqgate0p1off-u128-a | train37 | R39 | M | D02 | d768 | ctx65k | F433 | K155/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqgatem0p1-u128-a | train37 | R39 | M | D02 | d768 | ctx65k | F435 | K156/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqgatem0p1-u32-a | train37 | R39 | M | D02 | d768 | ctx65k | F435 | K156/11452 | succeeded |
| cg169-p65-d768-65x16gd4kqgatem0p1-u64-a | train37 | R39 | M | D02 | d768 | ctx65k | F435 | K156/11484 | succeeded |
| cg169-p65-d768-65x16gd4kqgatem0p1-u8-a | train37 | R39 | M | D02 | d768 | ctx65k | F435 | K156/11428 | succeeded |
| cg169-p65-d768-65x16gd4kqgatem0p1base-u128-a | train37 | R39 | M | D02 | d768 | ctx65k | F435 | K182/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqgatem0p1off-u128-a | train37 | R39 | M | D02 | d768 | ctx65k | F433 | K156/11548 | succeeded |
| cg169-p65-d768-65x16gd4kr-u256-a | eval11 | R39 | M | D02 | d768 | ctx65k | F397 | K182/11676 | succeeded |
| cg169-p65-d768-65x16gd4kr-u384-a | eval11 | R39 | M | D02 | d768 | ctx65k | F397 | K182/11804 | succeeded |
| cg169-p65-d768-65x16gd4kr-u512-a | eval11 | R39 | M | D02 | d768 | ctx65k | F397 | K182/11932 | succeeded |
| cg169-p65-d768-65x16gd4kr-u768-a | eval11 | R39 | M | D02 | d768 | ctx65k | F397 | K182/12188 | succeeded |
| cg169-p65-d768-65x16gd4kregtoqb-u128-a | eval20 | R39 | QB | D02 | d768 | ctx65k | F29 | K182/11548 | succeeded |
| cg169-p65-d768-65x16gd4krelabelswap-u128-a | train38 | R39 | M | D02 | d768 | ctx65k | F433 | K157/11548 | succeeded |
| cg169-p65-d768-65x16gd4krelabelswap-u32-a | train38 | R39 | M | D02 | d768 | ctx65k | F433 | K157/11452 | succeeded |
| cg169-p65-d768-65x16gd4krelabelswap-u64-a | train38 | R39 | M | D02 | d768 | ctx65k | F433 | K157/11484 | succeeded |
| cg169-p65-d768-65x16gd4krelabelswap-u8-a | train38 | R39 | M | D02 | d768 | ctx65k | F433 | K157/11428 | succeeded |
| cg169-p65-d768-65x16gd4krelabelweight-u128-a | train38 | R39 | M | D02 | d768 | ctx65k | F433 | K158/11548 | succeeded |
| cg169-p65-d768-65x16gd4krelabelweight-u32-a | train38 | R39 | M | D02 | d768 | ctx65k | F433 | K158/11452 | succeeded |
| cg169-p65-d768-65x16gd4krelabelweight-u64-a | train38 | R39 | M | D02 | d768 | ctx65k | F433 | K158/11484 | succeeded |
| cg169-p65-d768-65x16gd4krelabelweight-u8-a | train38 | R39 | M | D02 | d768 | ctx65k | F433 | K158/11428 | succeeded |
| cg169-p65-d768-65x16gd4ks65537-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K164/11548 | succeeded |
| cg169-p65-d768-65x16gd4ks65537-u256-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K164/11676 | succeeded |
| cg169-p65-d768-65x16gd4ks65537-u32-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K164/11452 | succeeded |
| cg169-p65-d768-65x16gd4ks65537-u64-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K164/11484 | succeeded |
| cg169-p65-d768-65x16gd4ks65537-u8-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K164/11428 | succeeded |
| cg169-p65-d768-65x16gd4ks65538-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K165/11548 | succeeded |
| cg169-p65-d768-65x16gd4ks65538-u256-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K165/11676 | succeeded |
| cg169-p65-d768-65x16gd4ks65538-u32-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K165/11452 | succeeded |
| cg169-p65-d768-65x16gd4ks65538-u64-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K165/11484 | succeeded |
| cg169-p65-d768-65x16gd4ks65538-u8-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K165/11428 | succeeded |
| cg169-p65-d768-65x16gd4ksf128-u256-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K173/11676 | succeeded |
| cg169-p65-d768-65x16gh-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F432 | K160/14897 | succeeded |
| cg169-p65-d768-65x16gh-u32-a | eval11 | R39 | M | D02 | d768 | ctx65k | F432 | K160/14801 | succeeded |
| cg169-p65-d768-65x16gh-u64-a | eval11 | R39 | M | D02 | d768 | ctx65k | F432 | K160/14833 | succeeded |
| cg169-p65-d768-65x16gh-u8-a | eval11 | R39 | M | D02 | d768 | ctx65k | F432 | K160/14777 | succeeded |
| cg169-p65-d768-65x16ghr-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F439 | K160/14897 | succeeded |
| cg169-p65-d768-65x16gn-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F432 | K161/14897 | succeeded |
| cg169-p65-d768-65x16gn-u32-a | eval11 | R39 | M | D02 | d768 | ctx65k | F432 | K161/14801 | succeeded |
| cg169-p65-d768-65x16gn-u64-a | eval11 | R39 | M | D02 | d768 | ctx65k | F432 | K161/14833 | succeeded |
| cg169-p65-d768-65x16gn-u8-a | eval11 | R39 | M | D02 | d768 | ctx65k | F432 | K161/14777 | succeeded |
| cg169-p65-d768-65x16gnr-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F439 | K161/14897 | succeeded |
| cg169-p65-d768-65x16gp128-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K180/11676 | succeeded |
| cg169-p65-d768-65x16gp128-u256-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K180/11804 | succeeded |
| cg169-p65-d768-65x16gp128-u32-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K180/11580 | succeeded |
| cg169-p65-d768-65x16gp128-u384-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K180/11932 | succeeded |
| cg169-p65-d768-65x16gp128-u512-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K180/12060 | succeeded |
| cg169-p65-d768-65x16gp128-u64-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K180/11612 | succeeded |
| cg169-p65-d768-65x16gp128-u640-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K180/12188 | succeeded |
| cg169-p65-d768-65x16gp128-u8-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K180/11556 | succeeded |
| cg169-p65-d768-65x16gp128r-u256-a | eval11 | R39 | M | D02 | d768 | ctx65k | F397 | K180/11804 | succeeded |
| cg169-p65-d768-65x16gp128r-u384-a | eval11 | R39 | M | D02 | d768 | ctx65k | F397 | K180/11932 | succeeded |
| cg169-p65-d768-65x16gp256-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K177/11804 | succeeded |
| cg169-p65-d768-65x16gp256-u256-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K177/11932 | succeeded |
| cg169-p65-d768-65x16gp256-u32-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K177/11708 | succeeded |
| cg169-p65-d768-65x16gp256-u512-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K177/12188 | succeeded |
| cg169-p65-d768-65x16gp256-u64-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K177/11740 | succeeded |
| cg169-p65-d768-65x16gp256-u8-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K177/11684 | succeeded |
| cg169-p65-d768-65x16gr-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F376 | K159/14897 | succeeded |
| cg169-p65-d768-65x16gr-u256-a | eval11 | R39 | M | D02 | d768 | ctx65k | F397 | K175/15025 | succeeded |
| cg169-p65-d768-65x16gr-u512-a | eval11 | R39 | M | D02 | d768 | ctx65k | F397 | K179/15281 | succeeded |
| cg169-p65-d768-65x16gr-u534-a | eval11 | R39 | M | D02 | d768 | ctx65k | F440 | K179/15303 | succeeded |
| cg169-p65-d768-65x16gw-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F432 | K162/14897 | succeeded |
| cg169-p65-d768-65x16gw-u32-a | eval11 | R39 | M | D02 | d768 | ctx65k | F432 | K162/14801 | succeeded |
| cg169-p65-d768-65x16gw-u64-a | eval11 | R39 | M | D02 | d768 | ctx65k | F432 | K162/14833 | succeeded |
| cg169-p65-d768-65x16gw-u8-a | eval11 | R39 | M | D02 | d768 | ctx65k | F432 | K162/14777 | succeeded |
| cg169-p65-d768-65x16gwr-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F439 | K162/14897 | succeeded |
| cg169-p65-d768-65x32gd4k-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K184/11548 | succeeded |
| cg169-p65-d768-65x32gd4k-u256-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K184/11676 | succeeded |
| cg169-p65-d768-65x32gd4k-u32-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K184/11452 | succeeded |
| cg169-p65-d768-65x32gd4k-u64-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K184/11484 | succeeded |
| cg169-p65-d768-65x32gd4k-u8-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K184/11428 | succeeded |
| cg169-p65-d768-65x4-u128-a | eval8 | R39 | M | D02 | d768 | ctx65k | F428 | K185/14897 | succeeded |
| cg169-p65-d768-65x4-u256-a | eval8 | R39 | M | D02 | d768 | ctx65k | F428 | K194/15025 | succeeded |
| cg169-p65-d768-65x4-u32-a | eval8 | R39 | M | D02 | d768 | ctx65k | F428 | K185/14801 | succeeded |
| cg169-p65-d768-65x4-u384-a | eval8 | R39 | M | D02 | d768 | ctx65k | F428 | K194/15153 | succeeded |
| cg169-p65-d768-65x4-u512-a | eval11 | R39 | M | D02 | d768 | ctx65k | F441 | K198/15281 | succeeded |
| cg169-p65-d768-65x4-u534-a | eval11 | R39 | M | D02 | d768 | ctx65k | F441 | K198/15303 | succeeded |
| cg169-p65-d768-65x4-u64-a | eval8 | R39 | M | D02 | d768 | ctx65k | F428 | K185/14833 | succeeded |
| cg169-p65-d768-65x4-u8-a | eval8 | R39 | M | D02 | d768 | ctx65k | F428 | K185/14777 | succeeded |
| cg169-p65-d768-65x4a10-u256-a | eval11 | R39 | M | D02 | d768 | ctx65k | F63 | K194/15025 | succeeded |
| cg169-p65-d768-65x4a5-u256-a | eval11 | R39 | M | D02 | d768 | ctx65k | F62 | K194/15025 | succeeded |
| cg169-p65-d768-65x4d4k-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F441 | K200/11548 | succeeded |
| cg169-p65-d768-65x4d4k-u256-a | eval11 | R39 | M | D02 | d768 | ctx65k | F441 | K200/11676 | succeeded |
| cg169-p65-d768-65x4d4k-u32-a | eval11 | R39 | M | D02 | d768 | ctx65k | F441 | K200/11452 | succeeded |
| cg169-p65-d768-65x4d4k-u384-a | eval11 | R39 | M | D02 | d768 | ctx65k | F441 | K200/11804 | succeeded |
| cg169-p65-d768-65x4d4k-u512-a | eval11 | R39 | M | D02 | d768 | ctx65k | F441 | K200/11932 | succeeded |
| cg169-p65-d768-65x4d4k-u64-a | eval11 | R39 | M | D02 | d768 | ctx65k | F441 | K200/11484 | succeeded |
| cg169-p65-d768-65x4d4k-u768-a | eval11 | R39 | M | D02 | d768 | ctx65k | F441 | K200/12188 | succeeded |
| cg169-p65-d768-65x4d4k-u8-a | eval11 | R39 | M | D02 | d768 | ctx65k | F441 | K200/11428 | succeeded |
| cg169-p65-d768-65x4e-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F439 | K186/14897 | succeeded |
| cg169-p65-d768-65x4e-u32-a | eval11 | R39 | M | D02 | d768 | ctx65k | F439 | K186/14801 | succeeded |
| cg169-p65-d768-65x4e-u64-a | eval11 | R39 | M | D02 | d768 | ctx65k | F439 | K186/14833 | succeeded |
| cg169-p65-d768-65x4e-u8-a | eval11 | R39 | M | D02 | d768 | ctx65k | F439 | K186/14777 | succeeded |
| cg169-p65-d768-65x4g-u128-a | eval8 | R39 | M | D02 | d768 | ctx65k | F432 | K187/14897 | succeeded |
| cg169-p65-d768-65x4g-u256-a | eval8 | R39 | M | D02 | d768 | ctx65k | F432 | K196/15025 | succeeded |
| cg169-p65-d768-65x4g-u32-a | eval8 | R39 | M | D02 | d768 | ctx65k | F432 | K187/14801 | succeeded |
| cg169-p65-d768-65x4g-u384-a | eval8 | R39 | M | D02 | d768 | ctx65k | F432 | K196/15153 | succeeded |
| cg169-p65-d768-65x4g-u512-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K199/15281 | succeeded |
| cg169-p65-d768-65x4g-u534-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K199/15303 | succeeded |
| cg169-p65-d768-65x4g-u64-a | eval8 | R39 | M | D02 | d768 | ctx65k | F432 | K187/14833 | succeeded |
| cg169-p65-d768-65x4g-u8-a | eval8 | R39 | M | D02 | d768 | ctx65k | F432 | K187/14777 | succeeded |
| cg169-p65-d768-65x4gd4k-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K192/11548 | succeeded |
| cg169-p65-d768-65x4gd4k-u256-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K192/11676 | succeeded |
| cg169-p65-d768-65x4gd4k-u32-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K192/11452 | succeeded |
| cg169-p65-d768-65x4gd4k-u64-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K192/11484 | succeeded |
| cg169-p65-d768-65x4gd4k-u8-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K192/11428 | succeeded |
| cg169-p65-d768-65x4gp-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F432 | K188/14897 | succeeded |
| cg169-p65-d768-65x4gp-u32-a | eval11 | R39 | M | D02 | d768 | ctx65k | F432 | K188/14801 | succeeded |
| cg169-p65-d768-65x4gp-u64-a | eval11 | R39 | M | D02 | d768 | ctx65k | F432 | K188/14833 | succeeded |
| cg169-p65-d768-65x4gp-u8-a | eval11 | R39 | M | D02 | d768 | ctx65k | F432 | K188/14777 | succeeded |
| cg169-p65-d768-65x4gpr-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F376 | K188/14897 | succeeded |
| cg169-p65-d768-65x4gpre4-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K189/14897 | succeeded |
| cg169-p65-d768-65x4gpre4-u32-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K189/14801 | succeeded |
| cg169-p65-d768-65x4gpre4-u64-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K189/14833 | succeeded |
| cg169-p65-d768-65x4gpre4-u8-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K189/14777 | succeeded |
| cg169-p65-d768-65x4gpre4r-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F440 | K189/14897 | succeeded |
| cg169-p65-d768-65x4gr-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F376 | K187/14897 | succeeded |
| cg169-p65-d768-65x4gr-u256-a | eval11 | R39 | M | D02 | d768 | ctx65k | F376 | K196/15025 | succeeded |
| cg169-p65-d768-65x4gr-u384-a | eval11 | R39 | M | D02 | d768 | ctx65k | F376 | K196/15153 | succeeded |
| cg169-p65-d768-65x4gr-u534-a | eval11 | R39 | M | D02 | d768 | ctx65k | F440 | K199/15303 | succeeded |
| cg169-p65-d768-65x4grdm-u128-a | eval13 | R39 | M | D02 | d768 | ctx65k | F377 | K187/14897 | succeeded |
| cg169-p65-d768-65x4grdp-u128-a | eval13 | R39 | M | D02 | d768 | ctx65k | F378 | K187/14897 | succeeded |
| cg169-p65-d768-65x4grqh0-u128-a | adapter2 | R39 | M | D02 | d768 | ctx65k | F379 | K187/14897 | succeeded |
| cg169-p65-d768-65x4grqh128-u128-a | adapter2 | R39 | M | D02 | d768 | ctx65k | F380 | K187/14897 | succeeded |
| cg169-p65-d768-65x4grqh32-u128-a | adapter2 | R39 | M | D02 | d768 | ctx65k | F381 | K187/14897 | succeeded |
| cg169-p65-d768-65x4grqh512-u128-a | adapter2 | R39 | M | D02 | d768 | ctx65k | F382 | K187/14897 | succeeded |
| cg169-p65-d768-65x4grql128-u128-a | adapter2 | R39 | M | D02 | d768 | ctx65k | F383 | K187/14897 | succeeded |
| cg169-p65-d768-65x4grql32-u128-a | adapter2 | R39 | M | D02 | d768 | ctx65k | F384 | K187/14897 | succeeded |
| cg169-p65-d768-65x4grql512-u128-a | adapter2 | R39 | M | D02 | d768 | ctx65k | F385 | K187/14897 | succeeded |
| cg169-p65-d768-65x4grqs0-u128-a | adapter2 | R39 | M | D02 | d768 | ctx65k | F386 | K187/14897 | succeeded |
| cg169-p65-d768-65x4grqs128-u128-a | adapter2 | R39 | M | D02 | d768 | ctx65k | F387 | K187/14897 | succeeded |
| cg169-p65-d768-65x4grqs32-u128-a | adapter2 | R39 | M | D02 | d768 | ctx65k | F388 | K187/14897 | succeeded |
| cg169-p65-d768-65x4grqs512-u128-a | adapter2 | R39 | M | D02 | d768 | ctx65k | F389 | K187/14897 | succeeded |
| cg169-p65-d768-65x4grum-u128-a | eval13 | R39 | M | D02 | d768 | ctx65k | F390 | K187/14897 | succeeded |
| cg169-p65-d768-65x4grup-u128-a | eval13 | R39 | M | D02 | d768 | ctx65k | F391 | K187/14897 | succeeded |
| cg169-p65-d768-65x4grzh0-u128-a | adapter3 | R39 | M | D02 | d768 | ctx65k | F379 | K187/14897 | succeeded |
| cg169-p65-d768-65x4grzh128-u128-a | adapter3 | R39 | M | D02 | d768 | ctx65k | F380 | K187/14897 | succeeded |
| cg169-p65-d768-65x4grzh32-u128-a | adapter3 | R39 | M | D02 | d768 | ctx65k | F381 | K187/14897 | succeeded |
| cg169-p65-d768-65x4grzh512-u128-a | adapter3 | R39 | M | D02 | d768 | ctx65k | F382 | K187/14897 | succeeded |
| cg169-p65-d768-65x4grzl128-u128-a | adapter3 | R39 | M | D02 | d768 | ctx65k | F383 | K187/14897 | succeeded |
| cg169-p65-d768-65x4grzl32-u128-a | adapter3 | R39 | M | D02 | d768 | ctx65k | F384 | K187/14897 | succeeded |
| cg169-p65-d768-65x4grzl512-u128-a | adapter3 | R39 | M | D02 | d768 | ctx65k | F385 | K187/14897 | succeeded |
| cg169-p65-d768-65x4grzs0-u128-a | adapter3 | R39 | M | D02 | d768 | ctx65k | F386 | K187/14897 | succeeded |
| cg169-p65-d768-65x4grzs128-u128-a | adapter3 | R39 | M | D02 | d768 | ctx65k | F387 | K187/14897 | succeeded |
| cg169-p65-d768-65x4grzs32-u128-a | adapter3 | R39 | M | D02 | d768 | ctx65k | F388 | K187/14897 | succeeded |
| cg169-p65-d768-65x4grzs512-u128-a | adapter3 | R39 | M | D02 | d768 | ctx65k | F389 | K187/14897 | succeeded |
| cg169-p65-d768-65x4gs-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F432 | K195/14897 | succeeded |
| cg169-p65-d768-65x4gs-u384-a | eval11 | R39 | M | D02 | d768 | ctx65k | F432 | K195/15153 | succeeded |
| cg169-p65-d768-65x4gsr-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F376 | K195/14897 | succeeded |
| cg169-p65-d768-65x4gsr-u384-a | eval11 | R39 | M | D02 | d768 | ctx65k | F376 | K195/15153 | succeeded |
| cg169-p65-d768-65x4gt-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F432 | K191/14897 | succeeded |
| cg169-p65-d768-65x4gt-u32-a | eval11 | R39 | M | D02 | d768 | ctx65k | F432 | K191/14801 | succeeded |
| cg169-p65-d768-65x4gt-u64-a | eval11 | R39 | M | D02 | d768 | ctx65k | F432 | K191/14833 | succeeded |
| cg169-p65-d768-65x4gt-u8-a | eval11 | R39 | M | D02 | d768 | ctx65k | F432 | K191/14777 | succeeded |
| cg169-p65-d768-65x4gw-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F432 | K190/14897 | succeeded |
| cg169-p65-d768-65x4gw-u32-a | eval11 | R39 | M | D02 | d768 | ctx65k | F432 | K190/14801 | succeeded |
| cg169-p65-d768-65x4gw-u64-a | eval11 | R39 | M | D02 | d768 | ctx65k | F432 | K190/14833 | succeeded |
| cg169-p65-d768-65x4gw-u8-a | eval11 | R39 | M | D02 | d768 | ctx65k | F432 | K190/14777 | succeeded |
| cg169-p65-d768-65x4gwr-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F439 | K190/14897 | succeeded |
| cg169-p65-d768-65x4h-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F441 | K197/11804 | succeeded |
| cg169-p65-d768-65x4h-u256-a | eval11 | R39 | M | D02 | d768 | ctx65k | F441 | K197/11932 | succeeded |
| cg169-p65-d768-65x4h-u32-a | eval11 | R39 | M | D02 | d768 | ctx65k | F441 | K197/11708 | succeeded |
| cg169-p65-d768-65x4h-u512-a | eval11 | R39 | M | D02 | d768 | ctx65k | F441 | K197/12188 | succeeded |
| cg169-p65-d768-65x4h-u64-a | eval11 | R39 | M | D02 | d768 | ctx65k | F441 | K197/11740 | succeeded |
| cg169-p65-d768-65x4h-u8-a | eval11 | R39 | M | D02 | d768 | ctx65k | F441 | K197/11684 | succeeded |
| cg169-p65-d768-65x4l2025-u256-a | eval11 | R39 | M | D02 | d768 | ctx65k | F400 | K194/15025 | succeeded |
| cg169-p65-d768-65x4r-u256-a | eval11 | R39 | M | D02 | d768 | ctx65k | F376 | K194/15025 | succeeded |
| cg169-p65-d768-65x4s-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F428 | K193/14897 | succeeded |
| cg169-p65-d768-65x4s-u384-a | eval11 | R39 | M | D02 | d768 | ctx65k | F428 | K193/15153 | succeeded |
| cg169-p65-d768-65x8gd4k-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K203/11548 | succeeded |
| cg169-p65-d768-65x8gd4k-u256-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K203/11676 | succeeded |
| cg169-p65-d768-65x8gd4k-u32-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K203/11452 | succeeded |
| cg169-p65-d768-65x8gd4k-u64-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K203/11484 | succeeded |
| cg169-p65-d768-65x8gd4k-u8-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K203/11428 | succeeded |
| cg169-p65-d768-65x8gd4ks65537-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K202/11548 | succeeded |
| cg169-p65-d768-65x8gd4ks65537-u256-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K202/11676 | succeeded |
| cg169-p65-d768-65x8gd4ks65537-u32-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K202/11452 | succeeded |
| cg169-p65-d768-65x8gd4ks65537-u64-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K202/11484 | succeeded |
| cg169-p65-d768-65x8gd4ks65537-u8-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K202/11428 | succeeded |
| cg169-p65-d768-65x8gd4ks65538-u128-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K201/11548 | succeeded |
| cg169-p65-d768-65x8gd4ks65538-u256-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K201/11676 | succeeded |
| cg169-p65-d768-65x8gd4ks65538-u32-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K201/11452 | succeeded |
| cg169-p65-d768-65x8gd4ks65538-u64-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K201/11484 | succeeded |
| cg169-p65-d768-65x8gd4ks65538-u8-a | eval11 | R39 | M | D02 | d768 | ctx65k | F433 | K201/11428 | succeeded |
| cg169-pa65-d1024-65x16gr-u1024-a | eval11 | R39 | M | D03 | d1024 | ctx65k | F350 | K17/40536 | succeeded |
| cg169-pa65-d1024-65x16gr-u256-a | eval11 | R39 | M | D03 | d1024 | ctx65k | F350 | K17/39768 | succeeded |
| cg169-pa65-d1024-65x16gsr-u1024-a | eval11 | R39 | M | D03 | d1024 | ctx65k | F350 | K16/40536 | succeeded |
| cg169-pa65-d1024-65x16gsr-u1429-a | eval11 | R39 | M | D03 | d1024 | ctx65k | F350 | K29/40941 | succeeded |
| cg169-pa65-d1024-65x4-u1024-a | eval11 | R39 | M | D03 | d1024 | ctx65k | F409 | K46/40536 | succeeded |
| cg169-pa65-d1024-65x4-u256-a | eval11 | R39 | M | D03 | d1024 | ctx65k | F409 | K46/39768 | succeeded |
| cg169-pa65-d1024-65x4gr-u256-a | eval11 | R39 | M | D03 | d1024 | ctx65k | F350 | K47/39768 | succeeded |
| cg169-pa65-d1024-65x4s-u1024-a | eval11 | R39 | M | D03 | d1024 | ctx65k | F409 | K44/40536 | succeeded |
| cg169-pa65-d1024-65x4s-u1429-a | eval11 | R39 | M | D03 | d1024 | ctx65k | F409 | K51/40941 | succeeded |
| cg169-pa65-d2048-16x4-u2048-a0-a | eval11 | R20 | M | D03 | d2048 | ctx16k | F409 | K86/222836 | succeeded |
| cg169-pa65-d2048-16x4-u2048-a20-a | eval11 | R20 | M | D03 | d2048 | ctx16k | F67 | K86/222836 | succeeded |
| cg169-pa65-d2048-65x16-u512-a | eval11 | R20 | M | D03 | d2048 | ctx65k | F409 | K96/223348 | succeeded |
| cg169-pa65-d2048-65x16gr-u1024-a | eval11 | R20 | M | D03 | d2048 | ctx65k | F350 | K94/223860 | succeeded |
| cg169-pa65-d2048-65x16gr-u2048-a | eval11 | R20 | M | D03 | d2048 | ctx65k | F350 | K94/224884 | succeeded |
| cg169-pa65-d2048-65x16gr-u512-a | eval11 | R20 | M | D03 | d2048 | ctx65k | F350 | K97/223348 | succeeded |
| cg169-pa65-d2048-65x4-u128-a | eval11 | R20 | M | D03 | d2048 | ctx65k | F409 | K102/222964 | succeeded |
| cg169-pa65-d2048-65x4-u512-a | eval11 | R20 | M | D03 | d2048 | ctx65k | F409 | K102/223348 | succeeded |
| cg169-pa65-d2048-65x4gr-u512-a | eval11 | R20 | M | D03 | d2048 | ctx65k | F350 | K103/223348 | succeeded |
| cg169-pa65-d768-65x4-u128-a | eval11 | R39 | M | D03 | d768 | ctx65k | F409 | K185/14897 | succeeded |
| cg169-pa65-d768-65x4e-u128-a | eval11 | R39 | M | D03 | d768 | ctx65k | F350 | K186/14897 | succeeded |
| cg169-pa65-d768-65x4gr-u128-a | eval11 | R39 | M | D03 | d768 | ctx65k | F350 | K187/14897 | succeeded |
| cg169-project262-d1024-262x16chunk-u64-a | train56 | R28 | M | D20 | d1024 | ctx262k | F334 | K08/31128 | succeeded |
| cg169-project262-d1024-262x16chunkmean-u64-a | train56 | R28 | TM | D20 | d1024 | ctx262k | F523 | K08/31128 | succeeded |
| cg169-project262-d1024-262x16contrast-u64-g125-a | train58 | R34 | HC | D20 | d1024 | ctx262k | F525 | K05/31128 | succeeded |
| cg169-project262-d1024-262x16dir-u128-a | train54 | R28 | M | D20 | d1024 | ctx262k | F334 | K05/31192 | succeeded |
| cg169-project262-d1024-262x16dir-u16-a | train54 | R28 | M | D20 | d1024 | ctx262k | F334 | K05/31080 | succeeded |
| cg169-project262-d1024-262x16dir-u2-a | train54 | R28 | M | D20 | d1024 | ctx262k | F334 | K05/31066 | succeeded |
| cg169-project262-d1024-262x16dir-u254-a | train54 | R28 | M | D20 | d1024 | ctx262k | F334 | K05/31318 | succeeded |
| cg169-project262-d1024-262x16dir-u32-a | train54 | R28 | M | D20 | d1024 | ctx262k | F334 | K05/31096 | succeeded |
| cg169-project262-d1024-262x16dir-u4-a | train54 | R28 | M | D20 | d1024 | ctx262k | F334 | K05/31068 | succeeded |
| cg169-project262-d1024-262x16dir-u64-a | train54 | R28 | M | D20 | d1024 | ctx262k | F334 | K05/31128 | succeeded |
| cg169-project262-d1024-262x16dir-u8-a | train54 | R28 | M | D20 | d1024 | ctx262k | F334 | K05/31072 | succeeded |
| cg169-project262-d1024-262x16dirmean-u254-a | train54 | R28 | TM | D20 | d1024 | ctx262k | F537 | K05/31318 | succeeded |
| cg169-project262-d1024-262x16dirmean-u64-a | train54 | R28 | TM | D20 | d1024 | ctx262k | F523 | K05/31128 | succeeded |
| cg169-project262-d1024-262x16pool-u64-a | train65 | R28 | M | D20 | d1024 | ctx262k | F334 | K09/31128 | succeeded |
| cg169-project262-d1024-262x16poolmean-u64-a | train65 | R28 | TM | D20 | d1024 | ctx262k | F523 | K09/31128 | succeeded |
| cg169-project262-d1024-262x16reverse-u64-a | train69 | R28 | M | D20 | d1024 | ctx262k | F334 | K42/31181 | running |
| cg169-project262-d1024-262x16reversealignedmean-u64-a | train69 | R28 | TM | D20 | d1024 | ctx262k | F528 | K42/31181 | running |
| cg169-project262-d1024-262x16reversemean-u64-a | train69 | R28 | TM | D20 | d1024 | ctx262k | F540 | K42/31181 | running |
| cg169-project262-d1024-262x16split-u64-a | train61 | R28 | M | D20 | d1024 | ctx262k | F334 | K07/31181 | succeeded |
| cg169-project262-d1024-262x16splitalignedmean-u64-a | train62 | R28 | TM | D20 | d1024 | ctx262k | F531 | K07/31181 | succeeded |
| cg169-project262-d1024-262x16splitmean-u64-a | train61 | R28 | TM | D20 | d1024 | ctx262k | F543 | K07/31181 | succeeded |
| cg169-project262-d1024-262x16transfer-u64-cut-g100-a | train60 | R34 | HT | D20 | d1024 | ctx262k | F517 | K05/31128 | succeeded |
| cg169-project262-d1024-262x16transfer-u64-cut-g50-a | train60 | R34 | HT | D20 | d1024 | ctx262k | F514 | K05/31128 | succeeded |
| cg169-project262-d1024-262x16transfer-u64-matched-g50-a | train60 | R34 | HT | D20 | d1024 | ctx262k | F520 | K05/31128 | succeeded |
| cg169-project262-d1024-65dir-a | train54 | R28 | M | D20 | d1024 | ctx262k | F334 | K40/31064 | succeeded |
| cg169-project262-d1024-65dir-u768-a | train54 | R28 | M | D20 | d1024 | ctx262k | F334 | K40/31320 | succeeded |
| cg169-project262-d1024-65matched-u64-a | train57 | R28 | M | D20 | d1024 | ctx262k | F334 | K39/31234 | succeeded |
| cg169-project262-d1024-65matchedmean-u64-a | train57 | R28 | TM | D20 | d1024 | ctx262k | F534 | K39/31234 | succeeded |
| cg169-project262-d1536-262x16chunk-u128-a | train56 | R34 | M | D20 | d1536 | ctx262k | F334 | K61/92559 | succeeded |
| cg169-project262-d1536-262x16chunk-u64-a | train56 | R34 | M | D20 | d1536 | ctx262k | F334 | K61/92495 | succeeded |
| cg169-project262-d1536-262x16chunkmean-u128-a | train56 | R34 | TM | D20 | d1536 | ctx262k | F565 | K61/92559 | succeeded |
| cg169-project262-d1536-262x16chunkmean-u64-a | train56 | R34 | TM | D20 | d1536 | ctx262k | F559 | K61/92495 | succeeded |
| cg169-project262-d1536-262x16contrast-u64-g125-a | train58 | R18 | HC | D20 | d1536 | ctx262k | F562 | K65/92495 | succeeded |
| cg169-project262-d1536-262x16dir-u128-a | train54 | R34 | M | D20 | d1536 | ctx262k | F334 | K65/92559 | succeeded |
| cg169-project262-d1536-262x16dir-u16-a | train54 | R34 | M | D20 | d1536 | ctx262k | F334 | K65/92447 | succeeded |
| cg169-project262-d1536-262x16dir-u256-a | train54 | R34 | M | D20 | d1536 | ctx262k | F334 | K65/92687 | succeeded |
| cg169-project262-d1536-262x16dir-u32-a | train54 | R34 | M | D20 | d1536 | ctx262k | F334 | K65/92463 | succeeded |
| cg169-project262-d1536-262x16dir-u4-a | train54 | R34 | M | D20 | d1536 | ctx262k | F334 | K65/92435 | succeeded |
| cg169-project262-d1536-262x16dir-u512-a | train54 | R34 | M | D20 | d1536 | ctx262k | F334 | K65/92943 | succeeded |
| cg169-project262-d1536-262x16dir-u64-a | train54 | R34 | M | D20 | d1536 | ctx262k | F334 | K65/92495 | succeeded |
| cg169-project262-d1536-262x16dir-u754-a | train54 | R34 | M | D20 | d1536 | ctx262k | F334 | K65/93185 | succeeded |
| cg169-project262-d1536-262x16dir-u8-a | train54 | R34 | M | D20 | d1536 | ctx262k | F334 | K65/92439 | succeeded |
| cg169-project262-d1536-262x16dirmean-u128-a | train54 | R34 | TM | D20 | d1536 | ctx262k | F565 | K65/92559 | succeeded |
| cg169-project262-d1536-262x16dirmean-u64-a | train54 | R34 | TM | D20 | d1536 | ctx262k | F559 | K65/92495 | succeeded |
| cg169-project262-d1536-262x16dirmean-u754-a | train54 | R34 | TM | D20 | d1536 | ctx262k | F583 | K65/93185 | running |
| cg169-project262-d1536-262x16pool-u64-a | train65 | R34 | M | D20 | d1536 | ctx262k | F334 | K63/92495 | succeeded |
| cg169-project262-d1536-262x16poolmean-u64-a | train65 | R34 | TM | D20 | d1536 | ctx262k | F559 | K63/92495 | succeeded |
| cg169-project262-d1536-262x16split-u128-a | train61 | R34 | M | D20 | d1536 | ctx262k | F334 | K64/92659 | running |
| cg169-project262-d1536-262x16split-u64-a | train61 | R34 | M | D20 | d1536 | ctx262k | F334 | K62/92545 | succeeded |
| cg169-project262-d1536-262x16splitalignedmean-u128-a | train62 | R34 | TM | D20 | d1536 | ctx262k | F574 | K64/92659 | running |
| cg169-project262-d1536-262x16splitalignedmean-u64-a | train62 | R34 | TM | D20 | d1536 | ctx262k | F568 | K62/92545 | succeeded |
| cg169-project262-d1536-262x16splitmean-u128-a | train61 | R34 | TM | D20 | d1536 | ctx262k | F589 | K64/92659 | running |
| cg169-project262-d1536-262x16splitmean-u64-a | train61 | R34 | TM | D20 | d1536 | ctx262k | F580 | K62/92545 | succeeded |
| cg169-project262-d1536-262x16transfer-u64-cut-g100-a | train60 | R18 | HT | D20 | d1536 | ctx262k | F553 | K65/92495 | succeeded |
| cg169-project262-d1536-262x16transfer-u64-cut-g50-a | train60 | R18 | HT | D20 | d1536 | ctx262k | F550 | K65/92495 | succeeded |
| cg169-project262-d1536-262x16transfer-u64-matched-g50-a | train60 | R18 | HT | D20 | d1536 | ctx262k | F556 | K65/92495 | succeeded |
| cg169-project262-d1536-65dir-a | train54 | R34 | M | D20 | d1536 | ctx262k | F334 | K71/92431 | succeeded |
| cg169-project262-d1536-65dir-u1792-a | train54 | R34 | M | D20 | d1536 | ctx262k | F334 | K71/92559 | succeeded |
| cg169-project262-d1536-65dir-u2048-a | train54 | R34 | M | D20 | d1536 | ctx262k | F334 | K71/92815 | succeeded |
| cg169-project262-d1536-65matched-u128-a | train57 | R34 | M | D20 | d1536 | ctx262k | F334 | K70/92758 | succeeded |
| cg169-project262-d1536-65matched-u64-a | train57 | R34 | M | D20 | d1536 | ctx262k | F334 | K70/92595 | succeeded |
| cg169-project262-d1536-65matchedmean-u128-a | train57 | R34 | TM | D20 | d1536 | ctx262k | F577 | K70/92758 | succeeded |
| cg169-project262-d1536-65matchedmean-u64-a | train57 | R34 | TM | D20 | d1536 | ctx262k | F571 | K70/92595 | succeeded |
| cg169-project262-d2048-262x16ih-u128-a | eval11 | R20 | M | D20 | d2048 | ctx262k | F319 | K87/225012 | succeeded |
| cg169-project262-d2048-262x16ih-u32-a | eval11 | R20 | M | D20 | d2048 | ctx262k | F319 | K90/224916 | succeeded |
| cg169-project262-d768-262x16chunk-u64-a | train56 | R24 | M | D20 | d768 | ctx262k | F334 | K135/11740 | succeeded |
| cg169-project262-d768-262x16chunkmean-u64-a | train56 | R24 | TM | D20 | d768 | ctx262k | F462 | K135/11740 | succeeded |
| cg169-project262-d768-262x16contrast-u64-g125-a | train58 | R28 | HC | D20 | d768 | ctx262k | F466 | K136/11740 | succeeded |
| cg169-project262-d768-262x16contrast-u64-g150-a | train58 | R28 | HC | D20 | d768 | ctx262k | F469 | K136/11740 | succeeded |
| cg169-project262-d768-262x16dir-u1-a | train54 | R24 | M | D20 | d768 | ctx262k | F334 | K136/11677 | succeeded |
| cg169-project262-d768-262x16dir-u16-a | train54 | R24 | M | D20 | d768 | ctx262k | F334 | K136/11692 | succeeded |
| cg169-project262-d768-262x16dir-u2-a | train54 | R24 | M | D20 | d768 | ctx262k | F334 | K136/11678 | succeeded |
| cg169-project262-d768-262x16dir-u32-a | train54 | R24 | M | D20 | d768 | ctx262k | F334 | K136/11708 | succeeded |
| cg169-project262-d768-262x16dir-u4-a | train54 | R24 | M | D20 | d768 | ctx262k | F334 | K136/11680 | succeeded |
| cg169-project262-d768-262x16dir-u64-a | train54 | R24 | M | D20 | d768 | ctx262k | F334 | K136/11740 | succeeded |
| cg169-project262-d768-262x16dir-u8-a | train54 | R24 | M | D20 | d768 | ctx262k | F334 | K136/11684 | succeeded |
| cg169-project262-d768-262x16dir-u95-a | train54 | R24 | M | D20 | d768 | ctx262k | F334 | K136/11771 | succeeded |
| cg169-project262-d768-262x16dirmean-u64-a | train54 | R24 | TM | D20 | d768 | ctx262k | F462 | K136/11740 | succeeded |
| cg169-project262-d768-262x16dirmean-u95-a | train54 | R24 | TM | D20 | d768 | ctx262k | F475 | K136/11771 | succeeded |
| cg169-project262-d768-262x16reverse-u64-a | train69 | R24 | M | D20 | d768 | ctx262k | F334 | K183/11791 | succeeded |
| cg169-project262-d768-262x16reversealignedmean-u64-a | train69 | R24 | TM | D20 | d768 | ctx262k | F473 | K183/11791 | succeeded |
| cg169-project262-d768-262x16reversemean-u64-a | train69 | R24 | TM | D20 | d768 | ctx262k | F484 | K183/11791 | succeeded |
| cg169-project262-d768-262x16split-u64-a | train61 | R24 | M | D20 | d768 | ctx262k | F334 | K134/11791 | succeeded |
| cg169-project262-d768-262x16splitalignedmean-u64-a | train62 | R24 | TM | D20 | d768 | ctx262k | F478 | K134/11791 | succeeded |
| cg169-project262-d768-262x16splitmean-u64-a | train61 | R24 | TM | D20 | d768 | ctx262k | F487 | K134/11791 | succeeded |
| cg169-project262-d768-262x16transfer-u64-cut-g100-a | train60 | R28 | HT | D20 | d768 | ctx262k | F456 | K136/11740 | succeeded |
| cg169-project262-d768-262x16transfer-u64-cut-g50-a | train60 | R28 | HT | D20 | d768 | ctx262k | F453 | K136/11740 | succeeded |
| cg169-project262-d768-262x16transfer-u64-matched-g50-a | train60 | R28 | HT | D20 | d768 | ctx262k | F459 | K136/11740 | succeeded |
| cg169-project262-d768-65dir-a | train54 | R24 | M | D20 | d768 | ctx262k | F334 | K182/11676 | succeeded |
| cg169-project262-d768-65dir-u384-a | train54 | R24 | M | D20 | d768 | ctx262k | F334 | K182/11804 | succeeded |
| cg169-project262-d768-65dir-u512-a | train54 | R24 | M | D20 | d768 | ctx262k | F334 | K182/11932 | succeeded |
| cg169-project262-d768-65matched-u64-a | train57 | R24 | M | D20 | d768 | ctx262k | F334 | K176/11842 | succeeded |
| cg169-project262-d768-65matchedmean-u64-a | train57 | R24 | TM | D20 | d768 | ctx262k | F481 | K176/11842 | succeeded |
| cg169-project262-q08-tok | eval19 | R40 | M | D20 | 0.8B | qwen | F442 | – | succeeded |
| cg169-project262-q2b-tok | eval19 | R40 | M | D20 | 2B | qwen | F443 | – | succeeded |
| cg169-project262-q35-tok | eval19 | R17 | M | D20 | 35B-A3B | qwen | F442 | – | succeeded |
| cg169-project65-q2b-tok | eval19 | R40 | M | D21 | 2B | qwen | F445 | – | succeeded |
| cg169-r16-d1536-16-a | eval9 | R31 | C | D25 | d1536 | ctx16k | – | – | succeeded |
| cg169-r16-d1536-262-a | eval9 | R31 | C | D25 | d1536 | ctx262k | – | – | succeeded |
| cg169-r16-d1536-4-a | eval9 | R31 | C | D25 | d1536 | ctx4k | – | – | succeeded |
| cg169-r16-d1536-65-a | eval9 | R31 | C | D25 | d1536 | ctx65k | – | – | succeeded |
| cg169-r16-q08-a | eval9 | R40 | C | D25 | 0.8B | qwen | – | – | succeeded |
| cg169-r16-q2b-a | eval9 | R40 | C | D25 | 2B | qwen | – | – | succeeded |
| cg169-r65-d1024-65x16gd4k-u128-a | eval11 | R39 | M | D24 | d1024 | ctx65k | F319 | K40/30680 | succeeded |
| cg169-r65-d1024-65x16gd4kpeerhalf-u128-a | train40 | R39 | Z | D24 | d1024 | ctx65k | F84 | K24/30680 | succeeded |
| cg169-r65-d1024-65x16gd4krelabelswap-u128-a | eval11 | R39 | M | D24 | d1024 | ctx65k | F319 | K24/30680 | succeeded |
| cg169-r65-d1024-65x16gd4krelabelweight-u128-a | eval11 | R39 | M | D24 | d1024 | ctx65k | F319 | K25/30680 | succeeded |
| cg169-r65-d1024-65x16gr-u1024-a | eval11 | R39 | M | D24 | d1024 | ctx65k | F343 | K17/40536 | succeeded |
| cg169-r65-d1024-65x16gr-u128-a | eval11 | R39 | M | D24 | d1024 | ctx65k | F343 | K26/39640 | succeeded |
| cg169-r65-d1024-65x16gr-u256-a | eval11 | R39 | M | D24 | d1024 | ctx65k | F343 | K17/39768 | succeeded |
| cg169-r65-d1024-65x16gr-u512-a | eval11 | R39 | M | D24 | d1024 | ctx65k | F343 | K17/40024 | succeeded |
| cg169-r65-d1536-16-a | eval9 | R31 | C | D26 | d1536 | ctx16k | – | – | succeeded |
| cg169-r65-d1536-16l200-a | eval9 | R31 | C | D26 | d1536 | ctx16k | F69 | – | succeeded |
| cg169-r65-d1536-262-a | eval9 | R31 | C | D26 | d1536 | ctx262k | – | – | succeeded |
| cg169-r65-d1536-65-a | eval9 | R31 | C | D26 | d1536 | ctx65k | – | – | succeeded |
| cg169-r65-d2048-65x16gd4k-u1024-a | eval11 | R20 | M | D24 | d2048 | ctx65k | F319 | K92/221812 | succeeded |
| cg169-r65-d2048-65x16gd4k-u128-a | eval11 | R20 | M | D24 | d2048 | ctx65k | F319 | K92/220916 | succeeded |
| cg169-r65-d2048-65x16gd4k-u2048-a | eval11 | R20 | M | D24 | d2048 | ctx65k | F319 | K92/222836 | succeeded |
| cg169-r65-d2048-65x16gd4k-u256-a | eval11 | R20 | M | D24 | d2048 | ctx65k | F319 | K92/221044 | succeeded |
| cg169-r65-d2048-65x16gd4k-u4096-a | eval11 | R20 | M | D24 | d2048 | ctx65k | F319 | K95/224884 | succeeded |
| cg169-r65-d2048-65x16gd4k-u512-a | eval11 | R20 | M | D24 | d2048 | ctx65k | F319 | K92/221300 | succeeded |
| cg169-r65-d2048-65x16gd4k-u5632-a | train57 | R18 | M | D24 | d2048 | ctx65k | F319 | K98/226420 | succeeded |
| cg169-r65-d2048-65x16gd4k-u6144-a | train57 | R18 | M | D24 | d2048 | ctx65k | F319 | K98/226932 | succeeded |
| cg169-r65-d2048-65x16gd4kmean-u5120-a | train57 | R18 | TM | D24 | d2048 | ctx65k | F497 | K98/225908 | succeeded |
| cg169-r65-d2048-65x16gd4kmean-u6144-a | train57 | R18 | TM | D24 | d2048 | ctx65k | F503 | K98/226932 | succeeded |
| cg169-r65-d2048-65x16gr-u1024-a | eval11 | R20 | M | D24 | d2048 | ctx65k | F343 | K94/223860 | succeeded |
| cg169-r65-d2048-65x16gr-u128-a | eval11 | R20 | M | D24 | d2048 | ctx65k | F343 | K97/222964 | succeeded |
| cg169-r65-d2048-65x16gr-u2048-a | eval11 | R20 | M | D24 | d2048 | ctx65k | F343 | K94/224884 | succeeded |
| cg169-r65-d2048-65x16gr-u256-a | eval11 | R20 | M | D24 | d2048 | ctx65k | F343 | K97/223092 | succeeded |
| cg169-r65-d2048-65x16gr-u512-a | eval11 | R20 | M | D24 | d2048 | ctx65k | F343 | K97/223348 | succeeded |
| cg169-r65-d2048-65x4-u512-a | eval11 | R20 | M | D24 | d2048 | ctx65k | – | K102/223348 | succeeded |
| cg169-r65-d768-65x16gd4k-u128-a | eval11 | R39 | M | D24 | d768 | ctx65k | F319 | K182/11548 | succeeded |
| cg169-r65-d768-65x16gd4kpeerhalf-u128-a | train40 | R39 | Z | D24 | d768 | ctx65k | F103 | K157/11548 | succeeded |
| cg169-r65-d768-65x16gd4kpeersa-u128-a | train40 | R39 | Z | D24 | d768 | ctx65k | F108 | K157/11548 | succeeded |
| cg169-r65-d768-65x16gd4kpeerwa-u128-a | train40 | R39 | Z | D24 | d768 | ctx65k | F101 | K158/11548 | succeeded |
| cg169-r65-d768-65x16gd4kpeerwhalf-u128-a | train40 | R39 | Z | D24 | d768 | ctx65k | F111 | K158/11548 | succeeded |
| cg169-r65-d768-65x16gd4krelabelswap-u128-a | eval11 | R39 | M | D24 | d768 | ctx65k | F319 | K157/11548 | succeeded |
| cg169-r65-d768-65x16gd4krelabelweight-u128-a | eval11 | R39 | M | D24 | d768 | ctx65k | F319 | K158/11548 | succeeded |
| cg169-r65-d768-65x16gr-u128-a | eval11 | R39 | M | D24 | d768 | ctx65k | F343 | K159/14897 | succeeded |
| cg169-r65-d768-65x16gr-u256-a | eval11 | R39 | M | D24 | d768 | ctx65k | F343 | K175/15025 | succeeded |
| cg169-r65-d768-65x16gr-u512-a | eval11 | R39 | M | D24 | d768 | ctx65k | F343 | K179/15281 | succeeded |
| cg169-r65-q08-a | eval9 | R40 | C | D26 | 0.8B | qwen | – | – | succeeded |
| cg169-r65-q2b-a | eval9 | R40 | C | D26 | 2B | qwen | – | – | succeeded |
| cg169-r65-q2b-repl | eval11 | R40 | M | D24 | 2B | qwen | – | – | succeeded |
| cg169-rb262-d1024-262-a | eval11 | R39 | M | D22 | d1024 | ctx262k | – | – | succeeded |
| cg169-rb262-d1024-262x4-u254-a | eval11 | R39 | M | D22 | d1024 | ctx262k | – | K11/41195 | succeeded |
| cg169-rb262-d1024-65-a | eval11 | R31 | M | D22 | d1024 | ctx65k | – | – | succeeded |
| cg169-rb262-d1024-65pub-a | eval11 | R39 | M | D22 | d1024 | ctx65k | F401 | – | succeeded |
| cg169-rb262-d1536-262-a | eval11 | R31 | M | D22 | d1536 | ctx262k | – | – | succeeded |
| cg169-rb262-d1536-262x16g-u256-a | eval11 | R31 | M | D22 | d1536 | ctx262k | F402 | K66/121887 | succeeded |
| cg169-rb262-d1536-262x16g-u512-a | eval11 | R31 | M | D22 | d1536 | ctx262k | F402 | K66/122143 | succeeded |
| cg169-rb262-d1536-262x16g-u754-a | eval11 | R31 | M | D22 | d1536 | ctx262k | F402 | K66/122385 | succeeded |
| cg169-rb262-d1536-262x16g-u754-e100-a | eval11 | R31 | M | D22 | d1536 | ctx262k | F399 | K66/122385 | succeeded |
| cg169-rb262-d1536-262x4-u128-a | eval11 | R31 | M | D22 | d1536 | ctx262k | – | K67/121759 | succeeded |
| cg169-rb262-d1536-262x4-u256-a | eval11 | R31 | M | D22 | d1536 | ctx262k | – | K67/121887 | succeeded |
| cg169-rb262-d1536-262x4-u754-a | eval11 | R31 | M | D22 | d1536 | ctx262k | – | K67/122385 | succeeded |
| cg169-rb262-d1536-262x4-u754-e100-a | eval11 | R31 | M | D22 | d1536 | ctx262k | F399 | K67/122385 | succeeded |
| cg169-rb262-d1536-65-a | eval11 | R31 | M | D22 | d1536 | ctx65k | – | – | succeeded |
| cg169-rb262-d1536-65e100-a | eval11 | R31 | M | D22 | d1536 | ctx65k | F399 | – | succeeded |
| cg169-rb262-d1536-65l200-a | eval11 | R31 | M | D22 | d1536 | ctx65k | F78 | – | succeeded |
| cg169-rb262-d1536-65pub-a | eval11 | R31 | M | D22 | d1536 | ctx65k | F401 | – | succeeded |
| cg169-rb262-d2048-262x16ih-u128-a | eval11 | R20 | M | D22 | d2048 | ctx262k | F319 | K87/225012 | succeeded |
| cg169-rb262-d2048-262x16ih-u32-a | eval11 | R20 | M | D22 | d2048 | ctx262k | F319 | K90/224916 | succeeded |
| cg169-rb262-d2048-65ih-a | eval11 | R20 | M | D22 | d2048 | ctx262k | F319 | K94/224884 | succeeded |
| cg169-rb262-d2048-65pub-a | eval11 | R20 | M | D22 | d2048 | ctx262k | F401 | K94/224884 | succeeded |
| cg169-rb262-d768-262-a | eval11 | R39 | M | D22 | d768 | ctx262k | – | – | succeeded |
| cg169-rb262-d768-262x4-u95-a | eval11 | R39 | M | D22 | d768 | ctx262k | – | K138/15398 | succeeded |
| cg169-rb262-d768-65-a | eval11 | R31 | M | D22 | d768 | ctx65k | – | – | succeeded |
| cg169-rb262-d768-65pub-a | eval11 | R39 | M | D22 | d768 | ctx65k | F401 | – | succeeded |
| cg169-rb262-q2b-a | eval11 | R40 | M | D22 | 2B | qwen | – | – | succeeded |
| cg169-rb262-q2b-tok | eval19 | R40 | M | D22 | 2B | qwen | F416 | – | succeeded |
| cg169-rb262-q35-a | eval19 | R17 | M | D22 | 35B-A3B | qwen | F09 | – | succeeded |
| cg169-repl262-d2048-262x16ih-u128-a | eval11 | R18 | M | D23 | d2048 | ctx262k | F319 | K87/225012 | succeeded |
| cg169-repl262-d2048-262x16ih-u128-all62-a | train51 | R18 | Z | D23 | d2048 | ctx262k | F97 | K87/225012 | succeeded |
| cg169-repl262-d2048-262x16ihmean-u128-a | train63 | R18 | TM | D23 | d2048 | ctx262k | F493 | K87/225012 | succeeded |
| cg169-repl262-d2048-65ih-a | eval11 | R18 | M | D23 | d2048 | ctx262k | F319 | K94/224884 | succeeded |
| cg169-repl262-q2b-a | eval11 | R36 | M | D23 | 2B | qwen | – | – | succeeded |
| cg169-rv65-d1024-65x16gr-u512-a | eval15 | R39 | U | D02 | d1024 | ctx65k | F358 | K17/40024 | succeeded |
| cg169-rv65-d2048-65x16gr-u512-a | eval15 | R20 | L | D02 | d2048 | ctx65k | F358 | K97/223348 | succeeded |
| cg169-rv65-d768-65x16gr-u512-a | eval15 | R39 | L | D02 | d768 | ctx65k | F358 | K179/15281 | succeeded |
| cg169-rvh65-d2048-65x16gr-u512-a | eval15 | R20 | U | D12 | d2048 | ctx65k | F352 | K97/223348 | succeeded |
| cg169-rvp65-d2048-65x16gr-u512-a | eval15 | R20 | U | D19 | d2048 | ctx65k | F392 | K97/223348 | succeeded |
| cg169-s16-d1024-16x1-u128-a | eval8 | R39 | M | D31 | d1024 | ctx16k | F20 | K01/30680 | succeeded |
| cg169-s16-d1024-16x1-u256-a | eval8 | R39 | M | D31 | d1024 | ctx16k | F20 | K01/30808 | succeeded |
| cg169-s16-d1024-16x1-u32-a | eval8 | R39 | M | D31 | d1024 | ctx16k | F20 | K01/30584 | succeeded |
| cg169-s16-d1024-16x1-u8-a | eval8 | R39 | M | D31 | d1024 | ctx16k | F20 | K01/30560 | succeeded |
| cg169-s16-d1024-16x16-u128-a | eval8 | R39 | M | D31 | d1024 | ctx16k | F20 | K02/30680 | succeeded |
| cg169-s16-d1024-16x16-u256-a | eval8 | R39 | M | D31 | d1024 | ctx16k | F20 | K02/30808 | succeeded |
| cg169-s16-d1024-16x16-u32-a | eval8 | R39 | M | D31 | d1024 | ctx16k | F20 | K02/30584 | succeeded |
| cg169-s16-d1024-16x16-u8-a | eval8 | R39 | M | D31 | d1024 | ctx16k | F20 | K02/30560 | succeeded |
| cg169-s16-d1024-4q148-a | eval8 | R31 | M | D31 | d1024 | ctx4k | F22 | – | succeeded |
| cg169-s16-d1536-16-a | eval8 | R31 | M | D31 | d1536 | ctx16k | F19 | – | succeeded |
| cg169-s16-d1536-16x1-u128-a | eval8 | R31 | M | D31 | d1536 | ctx16k | F20 | K59/90895 | succeeded |
| cg169-s16-d1536-16x1-u256-a | eval8 | R31 | M | D31 | d1536 | ctx16k | F20 | K59/91023 | succeeded |
| cg169-s16-d1536-16x1-u32-a | eval8 | R31 | M | D31 | d1536 | ctx16k | F20 | K59/90799 | succeeded |
| cg169-s16-d1536-16x1-u8-a | eval8 | R31 | M | D31 | d1536 | ctx16k | F20 | K59/90775 | succeeded |
| cg169-s16-d1536-16x16-u128-a | eval8 | R31 | M | D31 | d1536 | ctx16k | F20 | K60/90895 | succeeded |
| cg169-s16-d1536-16x16-u256-a | eval8 | R31 | M | D31 | d1536 | ctx16k | F20 | K60/91023 | succeeded |
| cg169-s16-d1536-16x16-u32-a | eval8 | R31 | M | D31 | d1536 | ctx16k | F20 | K60/90799 | succeeded |
| cg169-s16-d1536-16x16-u8-a | eval8 | R31 | M | D31 | d1536 | ctx16k | F20 | K60/90775 | succeeded |
| cg169-s16-d1536-4-a | eval8 | R31 | M | D31 | d1536 | ctx4k | F19 | – | succeeded |
| cg169-s16-d1536-4q148-a | eval8 | R31 | M | D31 | d1536 | ctx4k | F22 | – | succeeded |
| cg169-s16-d1536-65-a | eval8 | R31 | M | D31 | d1536 | ctx65k | F19 | – | succeeded |
| cg169-s16-d2048-16x1-u128-a | eval8 | R20 | M | D31 | d2048 | ctx16k | F19 | K83/220916 | succeeded |
| cg169-s16-d2048-16x1-u256-a | eval8 | R20 | M | D31 | d2048 | ctx16k | F19 | K83/221044 | succeeded |
| cg169-s16-d2048-16x1-u32-a | eval8 | R20 | M | D31 | d2048 | ctx16k | F19 | K83/220820 | succeeded |
| cg169-s16-d2048-16x1-u8-a | eval8 | R20 | M | D31 | d2048 | ctx16k | F19 | K83/220796 | succeeded |
| cg169-s16-d2048-16x16-u128-a | eval8 | R20 | M | D31 | d2048 | ctx16k | F19 | K85/220916 | succeeded |
| cg169-s16-d2048-16x16-u256-a | eval8 | R20 | M | D31 | d2048 | ctx16k | F19 | K85/221044 | succeeded |
| cg169-s16-d2048-16x16-u32-a | eval8 | R20 | M | D31 | d2048 | ctx16k | F19 | K85/220820 | succeeded |
| cg169-s16-d2048-16x16-u8-a | eval8 | R20 | M | D31 | d2048 | ctx16k | F19 | K85/220796 | succeeded |
| cg169-s16-d2048-16x4-u2048-a | eval8 | R20 | M | D31 | d2048 | ctx16k | F19 | K86/222836 | succeeded |
| cg169-s16-d2048-16x4-u256-a | eval8 | R20 | M | D31 | d2048 | ctx16k | F19 | K86/221044 | succeeded |
| cg169-s16-d2048-16x4-u32-a | eval8 | R20 | M | D31 | d2048 | ctx16k | F19 | K86/220820 | succeeded |
| cg169-s16-d2048-4q148-a | eval8 | R20 | M | D31 | d2048 | ctx4k | F21 | – | succeeded |
| cg169-s16-d512-16x1-u128-a | eval8 | R39 | M | D31 | d512 | ctx16k | F19 | K105/4058 | succeeded |
| cg169-s16-d512-16x1-u256-a | eval8 | R39 | M | D31 | d512 | ctx16k | F19 | K105/4186 | succeeded |
| cg169-s16-d512-16x1-u32-a | eval8 | R39 | M | D31 | d512 | ctx16k | F19 | K105/3962 | succeeded |
| cg169-s16-d512-16x1-u8-a | eval8 | R39 | M | D31 | d512 | ctx16k | F19 | K105/3938 | succeeded |
| cg169-s16-d512-16x16-u128-a | eval8 | R39 | M | D31 | d512 | ctx16k | F19 | K108/4058 | succeeded |
| cg169-s16-d512-16x16-u256-a | eval8 | R39 | M | D31 | d512 | ctx16k | F19 | K108/4186 | succeeded |
| cg169-s16-d512-16x16-u32-a | eval8 | R39 | M | D31 | d512 | ctx16k | F19 | K108/3962 | succeeded |
| cg169-s16-d512-16x16-u8-a | eval8 | R39 | M | D31 | d512 | ctx16k | F19 | K108/3938 | succeeded |
| cg169-s16-d512-4q148-a | eval8 | R31 | M | D31 | d512 | ctx4k | F21 | – | succeeded |
| cg169-s16-d768-16x1-u128-a | eval8 | R39 | M | D31 | d768 | ctx16k | F19 | K129/11548 | succeeded |
| cg169-s16-d768-16x1-u256-a | eval8 | R39 | M | D31 | d768 | ctx16k | F19 | K129/11676 | succeeded |
| cg169-s16-d768-16x1-u32-a | eval8 | R39 | M | D31 | d768 | ctx16k | F19 | K129/11452 | succeeded |
| cg169-s16-d768-16x1-u8-a | eval8 | R39 | M | D31 | d768 | ctx16k | F19 | K129/11428 | succeeded |
| cg169-s16-d768-16x16-u128-a | eval8 | R39 | M | D31 | d768 | ctx16k | F19 | K130/11548 | succeeded |
| cg169-s16-d768-16x16-u256-a | eval8 | R39 | M | D31 | d768 | ctx16k | F19 | K130/11676 | succeeded |
| cg169-s16-d768-16x16-u32-a | eval8 | R39 | M | D31 | d768 | ctx16k | F19 | K130/11452 | succeeded |
| cg169-s16-d768-16x16-u8-a | eval8 | R39 | M | D31 | d768 | ctx16k | F19 | K130/11428 | succeeded |
| cg169-s16-d768-4q148-a | eval8 | R31 | M | D31 | d768 | ctx4k | F21 | – | succeeded |
| cg169-s16-q08-a | eval8 | R40 | M | D32 | 0.8B | qwen | F19 | – | succeeded |
| cg169-s16-q2b-a | eval8 | R40 | M | D32 | 2B | qwen | F19 | – | succeeded |
| cg169-s65-d1024-65x16gr-u1024-a | eval11 | R39 | M | D33 | d1024 | ctx65k | F347 | K17/40536 | succeeded |
| cg169-s65-d1024-65x16gr-u256-a | eval11 | R39 | M | D33 | d1024 | ctx65k | F347 | K17/39768 | succeeded |
| cg169-s65-d1024-65x16gsr-u1024-a | eval11 | R39 | M | D33 | d1024 | ctx65k | F347 | K16/40536 | succeeded |
| cg169-s65-d1024-65x16gsr-u1429-a | eval11 | R39 | M | D33 | d1024 | ctx65k | F347 | K29/40941 | succeeded |
| cg169-s65-d1024-65x4-u1024-a | eval11 | R39 | M | D33 | d1024 | ctx65k | F24 | K46/40536 | succeeded |
| cg169-s65-d1024-65x4-u256-a | eval11 | R39 | M | D33 | d1024 | ctx65k | F24 | K46/39768 | succeeded |
| cg169-s65-d1024-65x4gr-u256-a | eval11 | R39 | M | D33 | d1024 | ctx65k | F347 | K47/39768 | succeeded |
| cg169-s65-d1024-65x4s-u1024-a | eval11 | R39 | M | D33 | d1024 | ctx65k | F24 | K44/40536 | succeeded |
| cg169-s65-d1024-65x4s-u1429-a | eval11 | R39 | M | D33 | d1024 | ctx65k | F24 | K51/40941 | succeeded |
| cg169-s65-d1536-16-a | eval11 | R31 | M | D33 | d1536 | ctx16k | F24 | – | succeeded |
| cg169-s65-d1536-16f16384a200-a | eval11 | R31 | M | D33 | d1536 | ctx16k | F66 | – | succeeded |
| cg169-s65-d1536-65-a | eval11 | R31 | M | D33 | d1536 | ctx65k | F24 | – | succeeded |
| cg169-s65-d2048-16x4-u2048-a0-a | eval11 | R20 | M | D33 | d2048 | ctx16k | F24 | K86/222836 | succeeded |
| cg169-s65-d2048-16x4-u2048-a20-a | eval11 | R20 | M | D33 | d2048 | ctx16k | F66 | K86/222836 | succeeded |
| cg169-s65-d2048-65x16gr-u1024-a | eval11 | R20 | M | D33 | d2048 | ctx65k | F347 | K94/223860 | succeeded |
| cg169-s65-d2048-65x16gr-u2048-a | eval11 | R20 | M | D33 | d2048 | ctx65k | F347 | K94/224884 | succeeded |
| cg169-s65-d2048-65x16gr-u512-a | eval11 | R20 | M | D33 | d2048 | ctx65k | F347 | K97/223348 | succeeded |
| cg169-s65-d2048-65x4-u128-a | eval11 | R20 | M | D33 | d2048 | ctx65k | F24 | K102/222964 | succeeded |
| cg169-s65-d2048-65x4-u512-a | eval11 | R20 | M | D33 | d2048 | ctx65k | F24 | K102/223348 | succeeded |
| cg169-s65-d768-65x4-u128-a | eval11 | R39 | M | D33 | d768 | ctx65k | F24 | K185/14897 | succeeded |
| cg169-s65-d768-65x4e-u128-a | eval11 | R39 | M | D33 | d768 | ctx65k | F347 | K186/14897 | succeeded |
| cg169-s65-d768-65x4g-u128-a | eval11 | R39 | M | D33 | d768 | ctx65k | F321 | K187/14897 | succeeded |
| cg169-s65-d768-65x4gr-u128-a | eval11 | R39 | M | D33 | d768 | ctx65k | F347 | K187/14897 | succeeded |
| cg169-s65-q2b-a | eval11 | R40 | M | D34 | 2B | qwen | F24 | – | succeeded |
| cg169-sb-eval-d2048-crossbooks-4-u512-cal | train43 | R19 | CS | D08 | d2048 | ctx65k | F41 | – | succeeded |
| cg169-sb-eval-d2048-crossbooks-4-u512-knn | train47 | R19 | JS | D08 | d2048 | ctx65k | F44 | – | succeeded |
| cg169-sb-eval-d2048-dev-4-u512-a | train42 | R19 | BS | D02 | d2048 | ctx65k | F40 | – | succeeded |
| cg169-sb-eval-d2048-dev-4-u512-cal | train43 | R19 | CS | D02 | d2048 | ctx65k | F42 | – | succeeded |
| cg169-sb-eval-d2048-dev-4-u512-knn | train47 | R19 | JS | D02 | d2048 | ctx65k | F45 | – | succeeded |
| cg169-sb-eval-d2048-project-4-u512-cal | train43 | R19 | CS | D21 | d2048 | ctx65k | F43 | – | succeeded |
| cg169-sb-eval-d2048-project-4-u512-knn | train47 | R19 | JS | D21 | d2048 | ctx65k | F46 | – | succeeded |
| cg169-sb-eval-d768-crossbooks-16gd4k-u128-a | train42 | R26 | BS | D08 | d768 | ctx65k | F47 | – | succeeded |
| cg169-sb-eval-d768-crossbooks-16gd4k-u128-cal | train43 | R26 | CS | D08 | d768 | ctx65k | F51 | – | succeeded |
| cg169-sb-eval-d768-crossbooks-16gd4k-u128-knn | train47 | R26 | JS | D08 | d768 | ctx65k | F55 | – | succeeded |
| cg169-sb-eval-d768-dev-16gd4k-u128-a | train42 | R26 | BS | D02 | d768 | ctx65k | F49 | – | succeeded |
| cg169-sb-eval-d768-dev-16gd4k-u128-cal | train43 | R26 | CS | D02 | d768 | ctx65k | F53 | – | succeeded |
| cg169-sb-eval-d768-dev-16gd4k-u128-knn | train47 | R26 | JS | D02 | d768 | ctx65k | F56 | – | succeeded |
| cg169-sb-eval-d768-h-16gd4k-u128-a | train42 | R26 | BS | D12 | d768 | ctx65k | F48 | – | succeeded |
| cg169-sb-eval-d768-h-16gd4k-u128-cal | train43 | R26 | CS | D12 | d768 | ctx65k | F52 | – | succeeded |
| cg169-sb-eval-d768-p-16gd4k-u128-a | train42 | R26 | BS | D19 | d768 | ctx65k | F50 | – | succeeded |
| cg169-sb-eval-d768-p-16gd4k-u128-cal | train43 | R26 | CS | D19 | d768 | ctx65k | F54 | – | succeeded |
| cg169-sb-eval-d768-project-16gd4k-u128-a | train42 | R26 | BS | D21 | d768 | ctx65k | F50 | – | succeeded |
| cg169-sb-eval-d768-project-16gd4k-u128-cal | train43 | R26 | CS | D21 | d768 | ctx65k | F54 | – | succeeded |
| cg169-sb-eval-d768-project-16gd4k-u128-knn | train47 | R26 | JS | D21 | d768 | ctx65k | F57 | – | succeeded |
| cg169-sp4crossbooks65-d2048-65x16gr-u2048-a | eval11 | R20 | M | D27 | d2048 | ctx65k | F346 | K94/224884 | succeeded |
| cg169-sp4crossbooks65-d2048-65x4-u512-a | eval11 | R20 | M | D27 | d2048 | ctx65k | F23 | K102/223348 | succeeded |
| cg169-sp4crossbooks65-q2b-a | eval11 | R40 | M | D28 | 2B | qwen | F23 | – | succeeded |
| cg169-sp4project65-d2048-65x16gr-u2048-a | eval11 | R20 | M | D29 | d2048 | ctx65k | F348 | K94/224884 | succeeded |
| cg169-sp4project65-d2048-65x4-u512-a | eval11 | R20 | M | D29 | d2048 | ctx65k | F25 | K102/223348 | succeeded |
| cg169-sp4project65-q2b-a | eval11 | R40 | M | D30 | 2B | qwen | F25 | – | succeeded |
| cg169-t16-d1024-16x16-u256-a | eval10 | R39 | M | D01 | d1024 | ctx16k | F592 | K02/30808 | succeeded |
| cg169-t16-d2048-16x1-u256-a | eval10 | R20 | M | D01 | d2048 | ctx16k | F591 | K83/221044 | succeeded |
| cg169-t16-d512-16x16-u256-a | eval10 | R39 | M | D01 | d512 | ctx16k | F591 | K108/4186 | succeeded |
| cg169-t16-q2b-a | eval10 | R40 | M | D01 | 2B | qwen | F591 | – | succeeded |
| cg169-t16-q35-a | eval10 | R16 | M | D01 | 35B-A3B | qwen | F11 | – | succeeded |
| cg169-th65-d1024-65x16gr-u1024-a | eval11 | R39 | M | D12 | d1024 | ctx65k | F354 | K17/40536 | succeeded |
| cg169-th65-d1024-65x16gsr-u1024-a | eval11 | R39 | M | D12 | d1024 | ctx65k | F354 | K16/40536 | succeeded |
| cg169-th65-d1024-65x4-u1024-a | eval11 | R39 | M | D12 | d1024 | ctx65k | F417 | K46/40536 | succeeded |
| cg169-th65-d1024-65x4s-u1024-a | eval11 | R39 | M | D12 | d1024 | ctx65k | F417 | K44/40536 | succeeded |
