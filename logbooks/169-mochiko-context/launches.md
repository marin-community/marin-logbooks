# Mochiko context launch manifest

This index covers 2777 of 2777 scripted attempts. Monitoring states through 2026-12-24 10:33 UTC include 18 failed, 20 killed, 13 running, 2726 succeeded. Each job ID identifies a separate launch, including failed attempts and retries. The machine columns describe requested capacity. A coordinator can fail before its workers start.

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
PA python -m logbooks.169-mochiko-context.return_audit --size SIZE FLAGS --corpus (the seven P2 panels)
P2 python -m logbooks.169-mochiko-context.pool_audit --size SIZE FLAGS --corpus longbooks262-v1-b66d08cb.jsonl.gz repbooks262-312582f6.jsonl.gz crossbooks262-3158ebe1.jsonl.gz project262-43940ef8.jsonl.gz repl262-508bd0d0.jsonl.gz newbooks262-09e9d7f3.jsonl.gz fresh262-0fcffc4b.jsonl.gz
A  python -m logbooks.169-mochiko-context.train --version 2026.12.23 --size SIZE FLAGS
G  python -m logbooks.169-mochiko-context.agent_score --corpus PANEL --size SIZE --stage STAGE --out JOB.jsonl FLAGS
M  python -m logbooks.169-mochiko-context.measure --corpus PANEL --size SIZE --stage STAGE --out JOB.jsonl FLAGS
HC python -m logbooks.169-mochiko-context.history_contrast (use M arguments, add strength times the full − cut change to the four-save cut mean)
HT python -m logbooks.169-mochiko-context.history_transfer (use M arguments, add strength times the full − anchor change to the four-save compute-matched mean)
SW python -m logbooks.169-mochiko-context.switch_weight (use TM arguments with weights 1/4, 1/4, 3/8 and 1/8)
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
| train71 | `6ae637cc51aec69e55e6c6e7b5b618080c81fdd5` |
| train72 | `cd759a1aea1b76115cfa428dab9cc5159b6e88b2` |
| train74 | `cfa694feab435938efe708fc6cbacac3ca271e74` |
| train75 | `d293858f16f90cf3a70b681e51f3ffef9415aced` |
| train76 | `da4b564e9437815460c613dc9652c8ee6051963a` |
| train78 | `1167fdb05e6ae1c4014f963c363400f91877a5d5` |
| train79 | `259a0917b209cf602801d9f65b182252e395ff06` |
| train8 | `2ead7642e8098ed1fa9eba625b3588d01e48367b` |
| train81 | `794b6886cad7f8adde2684574bfaf70e0d4568fc` |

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
| D08 | `crossbooks262s64m-4545c333.jsonl.gz` | `4545c3334d508f27596c3ebfa548abd455f9a748a5c85efc040e0b612675f95d` |
| D09 | `crossbooks262s64q-cb57ca7d.jsonl.gz` | `cb57ca7dff5fd4051b84ddd4fddba7aeddccd041a6b67be221a09fc6eafb67b0` |
| D10 | `crossbooks65-fd4e86c8.jsonl.gz` | `fd4e86c88bd785837860b9f48c93040ba5678811936416348dd6514c793f9248` |
| D11 | `fresh262-0fcffc4b.jsonl.gz` | `0fcffc4b54d056332abbf236fec425e372844ae25dfecacfdf3f3ba1572d9a46` |
| D12 | `fresh65-7ebabde0.jsonl.gz` | `7ebabde074f5e2570af09c6dce996212de6e7ccd0b8b1feb24e9a434b0fe603f` |
| D13 | `holdout16k-c9e353ec.jsonl.gz` | `c9e353ecf6557bd25e39620e082fbbd6eb08a1cecacbdb6fe41036ade3a8fc6d` |
| D14 | `holdout65k-11bd92f4.jsonl.gz` | `11bd92f413ac9fc6f8c8db24b3ca1971d5c4fcd9ffaf6c979dd960064ccd0909` |
| D15 | `longbooks262-v1-b66d08cb.jsonl.gz` | `b66d08cb50418f47747d99d40fb5782b42547de449bae97a071df47aa71b25f9` |
| D16 | `newbooks262-09e9d7f3.jsonl.gz` | `09e9d7f3abe3c00a8896ef90c7bd07f3268e3e9b88e77ec2da82c7fe6d86926e` |
| D17 | `newbooks65-82632202.jsonl.gz` | `826322026ede187f189984e420d0a09cf42253c8af73b49670c66a76ac9af7dd` |
| D18 | `oracle16k-bdbfd7f8.jsonl.gz` | `bdbfd7f8c38d7dc91a2d15207a93225543c2259db7baf634f67e4c03d1731682` |
| D19 | `oracle262k-2c9f33d5.jsonl.gz` | `2c9f33d52985843faa7e21074193ab43f4ba723f398844c9b79835fdc344115c` |
| D20 | `oracle65k-530ffa48.jsonl.gz` | `530ffa48e5ebaf5d9563eb10df48ba0e3bd38c5ecd4bb93639b7b04330bda02e` |
| D21 | `package65k-a0a5bc20.jsonl.gz` | `a0a5bc20e79281e3c035e0031176cd7118ad54a3acb6ccf17e8fafedae05541b` |
| D22 | `project262-43940ef8.jsonl.gz` | `43940ef867d12111cdefff8bac6781171254e9968eef6b5b298a6e5aed375b25` |
| D23 | `project262s64m-6df44d33.jsonl.gz` | `6df44d337116b37d6ced94907d0d91305e7fcce852df4e4196a19e3be258e1a2` |
| D24 | `project262s64q-57dda138.jsonl.gz` | `57dda138c4415d2e62f36f84393bb77aba068c73d0b5928e877d3f49e204b9bc` |
| D25 | `project65-e8f4b56a.jsonl.gz` | `e8f4b56a7cd94fbb42e7a6c117afdcce4b59efbde898eca828dbc1a923314c01` |
| D26 | `repbooks262-312582f6.jsonl.gz` | `312582f6add594ae03b30fde4545f164001fa0381647de5f8fbfbc0db6c59e4c` |
| D27 | `repl262-508bd0d0.jsonl.gz` | `508bd0d040f72daa19e1898460f2f3acce8e0ed670862e45c09024cf3890484c` |
| D28 | `replication65k-16998f77.jsonl.gz` | `16998f778c3f64e0565c21bcf77c3e4e3f40d19e67de43c7d08902d9056fc198` |
| D29 | `reverse16-620933b8.jsonl.gz` | `620933b83c10e88ee90278c7c7034836dabf7ecc81e97b187276c5d6b7de43ac` |
| D30 | `reverse65-6919b8e7.jsonl.gz` | `6919b8e76163d4a0433a1b3cd099db2048ba703e24456cb357db8eadf8a25513` |
| D31 | `sp4crossbooks65-marin-be2e75dd.jsonl.gz` | `be2e75ddbaaa22382c3c88d66f0010f928e5a144cd17227807081aee26a9b6a3` |
| D32 | `sp4crossbooks65-qwen-b8843ead.jsonl.gz` | `b8843eadc688bc766d71f544efdbcfc3727077f8aab8c9605165ecf3e2e69dd5` |
| D33 | `sp4project65-marin-3781780b.jsonl.gz` | `3781780b9e766d6fbcdb01497e8508ed0237a5383500224178118b484a5758e9` |
| D34 | `sp4project65-qwen-63e394eb.jsonl.gz` | `63e394eb8000e857eefa1970807bf2f3b0a8cfad40530fef7f993530ce05c55a` |
| D35 | `swap16-marin-2d0c5308.jsonl.gz` | `2d0c53083644ee39f1bba60e36f6c4b4a3e1c33c171ea47fd65a095ce491721f` |
| D36 | `swap16-qwen-81fdb28f.jsonl.gz` | `81fdb28f4b6266fc154f43b2c931d227f0118a58abf942910e2f6c459682890a` |
| D37 | `swap65k-marin-1ca4df03.jsonl.gz` | `1ca4df033f3f2fa7bf8c3cc2c89bb9dec07130dd680b310eab0cca17a9db5501` |
| D38 | `swap65k-qwen-63dfaa2c.jsonl.gz` | `63dfaa2c6c8a5285d0f31cb268285ca2242c4b4ee187300767829299a7f40938` |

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
| R29 | us-east-02a | gpu | 8 | 178GB | 128GB | H100x1 | 10800 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R30 | us-east-02a | gpu | 8 | 180GB | 128GB | H100x1 | 10800 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R31 | us-east-02a | gpu | 8 | 180GB | 128GB | H100x1 | 12600 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R32 | us-east-02a | gpu | 8 | 180GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R33 | us-east-02a | gpu | 8 | 180GB | 128GB | H100x1 | 8000 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R34 | us-east-02a | gpu | 8 | 180GB | 128GB | H100x1 | 9600 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R35 | us-east-02a | gpu | 8 | 218GB | 128GB | H100x1 | 10800 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R36 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 10800 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R37 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 10800 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`TRITON_CACHE_DIR=/tmp/marin-triton-cache`<br>`TRITON_HOME=/tmp/cg-triton`<br>`uv pip install --target /tmp/cg-fla --no-deps fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R38 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 12600 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R39 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 18000 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`TRITON_CACHE_DIR=/tmp/marin-triton-cache`<br>`TRITON_HOME=/tmp/cg-triton`<br>`uv pip install --target /tmp/cg-fla --no-deps fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R40 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1` |
| R41 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`TRITON_CACHE_DIR=/tmp/marin-triton-cache`<br>`TRITON_HOME=/tmp/cg-triton`<br>`uv pip install --target /tmp/cg-fla --no-deps fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R42 | us-east-02a | gpu | 8 | 96GB | 128GB | H100x1 | 5400 | `TOKENIZERS_PARALLELISM=false`<br>`PYTHONUNBUFFERED=1`<br>`uv pip install --target /tmp/cg-fla --no-deps fla-core==0.6.2 flash-linear-attention==0.6.2` |
| R43 | us-east-08a | cpu | 4 | 14GB | 40GB | none | 14400 | `XLA_FLAGS='--xla_gpu_shard_autotuning=false --xla_gpu_disable_async_collectives=ALLCOLLECTIVES --xla_gpu_experimental_parallel_collective_overlap_limit=1'` |
| R44 | us-east-08a | cpu | 4 | 14GB | 40GB | none | 14400 | `XLA_FLAGS=--xla_gpu_shard_autotuning=false` |
| R45 | us-east-08a | cpu | 4 | 14GB | 40GB | none | 28800 | `XLA_FLAGS=--xla_gpu_shard_autotuning=false` |
| R46 | us-east-08a | cpu | 4 | 14GB | 40GB | none | 43200 | `XLA_FLAGS=--xla_gpu_shard_autotuning=false` |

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
| F82 | `--match density` |
| F83 | `--parent-checkpoint ROOT/grug/cg169-d1024-65k-x16-1024-growing-from128-0c8289fc/2026.12.23/checkpoints/step-39768 --fraction .5 --scope all --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F84 | `--parent-checkpoint ROOT/grug/cg169-d1024-65k-x16-1024-growing-from128-0c8289fc/2026.12.23/checkpoints/step-40024 --fraction .5 --scope all --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F85 | `--parent-checkpoint ROOT/grug/cg169-d1024-65k-x16-128-direct4k-growing-relabelweight-b9e40ecf/2026.12.23/checkpoints/step-30680 --scope all --fraction 0.5 --qk 1.48 --log-scale 16384 .20 1` |
| F86 | `--parent-checkpoint ROOT/grug/cg169-d1024-65k-x16-128-direct4k-growing-relabelweight-b9e40ecf/2026.12.23/checkpoints/step-30680 --scope all --fraction 0.5 --qk 1.48 --log-scale 16384 .20 1 --sources book agent --conditions 4k 16k 32k full --token-losses` |
| F87 | `--parent-checkpoint ROOT/grug/cg169-d1024-65k-x16-128-direct4k-growing-relabelweight-b9e40ecf/2026.12.23/checkpoints/step-30680 --scope all --fraction 0.5 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F88 | `--parent-checkpoint ROOT/grug/cg169-d1024-65k-x16-128-direct4k-growing-relabelweight-b9e40ecf/2026.12.23/checkpoints/step-30680 --scope all --fraction 0.5 --qk 1.48 --log-scale 16384 .20 1 --sources code --conditions 4k 16k 32k full --token-losses` |
| F89 | `--parent-checkpoint ROOT/grug/cg169-d1024-65k-x16-128-direct4k-growing-relabelweight-b9e40ecf/2026.12.23/checkpoints/step-30680 --scope all --fraction 0.5 --qk 1.48 --log-scale 16384 .20 1 --tool-arguments --conditions 4k 16k 65k --batch-tokens 32768` |
| F90 | `--parent-checkpoint ROOT/grug/cg169-d1024-65k-x16-128-growing-98f75f67/2026.12.23/checkpoints/step-39640 --fraction .5 --scope all --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F91 | `--parent-checkpoint ROOT/grug/cg169-d1024-65k-x16-768-direct4k-growing-c986e1cf/2026.12.23/checkpoints/step-30680 --fraction 0.5 --scope all --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F92 | `--parent-checkpoint ROOT/grug/cg169-d1024-65k-x16-768-direct4k-growing-c986e1cf/2026.12.23/checkpoints/step-31064 --fraction 0.5 --scope all --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F93 | `--parent-checkpoint ROOT/grug/cg169-d1024-65k-x4-1024-from128-024c8e0d/2026.12.23/checkpoints/step-39768 --fraction .5 --scope all --sources book code lookup mrcr --token-losses` |
| F94 | `--parent-checkpoint ROOT/grug/cg169-d1024-65k-x4-1024-from128-024c8e0d/2026.12.23/checkpoints/step-40024 --fraction .5 --scope all --sources book code lookup mrcr --token-losses` |
| F95 | `--parent-checkpoint ROOT/grug/cg169-d1024-65k-x4-128-54fd1d59/2026.12.23/checkpoints/step-39640 --fraction .5 --scope all --sources book code lookup mrcr --token-losses` |
| F96 | `--parent-checkpoint ROOT/grug/cg169-d2048-65k-x16-2048-direct4k-growing-gb200-b696bd7f/2026.12.23/checkpoints/step-222324 --fraction 0.5 --scope all --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F97 | `--parent-checkpoint ROOT/grug/cg169-d2048-65k-x16-2048-direct4k-growing-gb200-b696bd7f/2026.12.23/checkpoints/step-222638 --fraction 0.5 --scope all --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F98 | `--parent-checkpoint ROOT/grug/cg169-d2048-65k-x16-2048-p2048-growing-gb200-from512-6cf90148/2026.12.23/checkpoints/step-224884 --fraction 0.62 --scope all --qk 1.48 --log-scale 16384 .20 1` |
| F99 | `--parent-checkpoint ROOT/grug/cg169-d2048-65k-x16-2048-p2048-growing-gb200-from512-6cf90148/2026.12.23/checkpoints/step-224884 --fraction 0.62 --scope all --qk 1.48 --log-scale 16384 .20 1 --sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F100 | `--parent-checkpoint ROOT/grug/cg169-d2048-65k-x16-2048-p2048-growing-gb200-from512-6cf90148/2026.12.23/checkpoints/step-224884 --fraction 0.62 --scope all --qk 1.48 --log-scale 16384 .20 1 --sources code --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F101 | `--parent-checkpoint ROOT/grug/cg169-d2048-65k-x16-2048-p2048-growing-gb200-from512-6cf90148/2026.12.23/checkpoints/step-224884 --fraction 0.75 --scope all --qk 1.48 --log-scale 16384 .20 1` |
| F102 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-128-direct4k-growing-relabelswap-e688949b/2026.12.23/checkpoints/step-11548 --scope attention --fraction 1 --qk 1.48 --log-scale 16384 .20 1` |
| F103 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-128-direct4k-growing-relabelswap-e688949b/2026.12.23/checkpoints/step-11548 --scope attention --fraction 1 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F104 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-128-direct4k-growing-relabelweight-75a69cd1/2026.12.23/checkpoints/step-11548 --scope all --fraction 0.5 --qk 1.48 --log-scale 16384 .20 1` |
| F105 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-128-direct4k-growing-relabelweight-75a69cd1/2026.12.23/checkpoints/step-11548 --scope all --fraction 0.5 --qk 1.48 --log-scale 16384 .20 1 --sources book agent --conditions 4k 16k 32k full --token-losses` |
| F106 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-128-direct4k-growing-relabelweight-75a69cd1/2026.12.23/checkpoints/step-11548 --scope all --fraction 0.5 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F107 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-128-direct4k-growing-relabelweight-75a69cd1/2026.12.23/checkpoints/step-11548 --scope all --fraction 0.5 --qk 1.48 --log-scale 16384 .20 1 --sources code --conditions 4k 16k 32k full --token-losses` |
| F108 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-128-direct4k-growing-relabelweight-75a69cd1/2026.12.23/checkpoints/step-11548 --scope all --fraction 0.5 --qk 1.48 --log-scale 16384 .20 1 --tool-arguments --conditions 4k 16k 65k --batch-tokens 32768` |
| F109 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-128-direct4k-growing-relabelweight-75a69cd1/2026.12.23/checkpoints/step-11548 --scope attention --fraction 1 --qk 1.48 --log-scale 16384 .20 1` |
| F110 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-128-direct4k-growing-relabelweight-75a69cd1/2026.12.23/checkpoints/step-11548 --scope attention --fraction 1 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F111 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-768-direct4k-growing-f72c2318/2026.12.23/checkpoints/step-11548 --fraction 0.5 --scope all --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F112 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-768-direct4k-growing-f72c2318/2026.12.23/checkpoints/step-11548 --scope all --fraction 0.5 --qk 1.48 --log-scale 16384 .20 1` |
| F113 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-768-direct4k-growing-f72c2318/2026.12.23/checkpoints/step-11548 --scope all --fraction 0.5 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F114 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-768-direct4k-growing-f72c2318/2026.12.23/checkpoints/step-11548 --scope all --fraction 0.5 --qk 1.48 --log-scale 16384 .20 1 --tool-arguments --conditions 4k 16k 65k --batch-tokens 32768` |
| F115 | `--parent-checkpoint ROOT/grug/cg169-d768-65k-x16-768-direct4k-growing-f72c2318/2026.12.23/checkpoints/step-11932 --fraction 0.5 --scope all --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F116 | `--phase 16k --updates 1153 --at-update 8 --at-update 32 --at-update 128 --at-update 512 --at-update 1024 --long-weight 4 --wandb-mode offline --continue-after 256` |
| F117 | `--phase 16k --updates 2048 --at-update 8 --at-update 32 --at-update 128 --at-update 256 --at-update 512 --at-update 1024 --long-weight 16 --wandb-mode offline --accelerator GB200 --attention growing` |
| F118 | `--phase 16k --updates 2048 --at-update 8 --at-update 32 --at-update 128 --at-update 256 --at-update 512 --at-update 1024 --long-weight 4 --wandb-mode offline --accelerator GB200` |
| F119 | `--phase 16k --updates 256 --at-update 8 --at-update 16 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --mesh 4 1` |
| F120 | `--phase 16k --updates 256 --at-update 8 --at-update 16 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --mesh 4 1` |
| F121 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline` |
| F122 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --accelerator GB200` |
| F123 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --accelerator GB200 --mesh 4 1` |
| F124 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --mesh 4 1` |
| F125 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --mesh 4 4` |
| F126 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline` |
| F127 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --accelerator GB200` |
| F128 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 4 1` |
| F129 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --attention growing` |
| F130 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --attention growing --agent-weight 3 --code-weight 1.17` |
| F131 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --distant-factor 16` |
| F132 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --distant-factor 4` |
| F133 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --lr-multiplier 2` |
| F134 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 16 --wandb-mode offline --replay-fraction 0.02` |
| F135 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 4 --wandb-mode offline` |
| F136 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 4 --wandb-mode offline --attention growing` |
| F137 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 4 --wandb-mode offline --attention growing --data-seed 169 --lr-multiplier .75` |
| F138 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 4 --wandb-mode offline --data-seed 169` |
| F139 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 4 --wandb-mode offline --data-seed 169 --attention growing` |
| F140 | `--phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 64 --wandb-mode offline` |
| F141 | `--phase 262k --updates 128 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --from-direct-65k --attention inherit --history chunks65k` |
| F142 | `--phase 262k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-65k-16g --attention inherit --continue-after 32` |
| F143 | `--phase 262k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-direct-65k --attention inherit` |
| F144 | `--phase 262k --updates 254 --at-update 2 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --from-direct-65k --attention inherit` |
| F145 | `--phase 262k --updates 254 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --attention growing` |
| F146 | `--phase 262k --updates 254 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 128 --long-weight 4 --wandb-mode offline` |
| F147 | `--phase 262k --updates 256 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-65k-16g --attention inherit --lr-multiplier 0.25` |
| F148 | `--phase 262k --updates 32 --at-update 4 --at-update 8 --at-update 16 --long-weight 16 --wandb-mode offline --attention inherit --from-matched-65k 32` |
| F149 | `--phase 262k --updates 32 --at-update 8 --at-update 16 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-65k-16g --attention growing` |
| F150 | `--phase 262k --updates 32 --at-update 8 --at-update 16 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-65k-16g --attention inherit` |
| F151 | `--phase 262k --updates 32 --at-update 8 --at-update 16 --long-weight 4 --wandb-mode offline --accelerator GB200 --from-65k-16g` |
| F152 | `--phase 262k --updates 33 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --long-weight 16 --wandb-mode offline --attention growing` |
| F153 | `--phase 262k --updates 33 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --long-weight 4 --wandb-mode offline` |
| F154 | `--phase 262k --updates 64 --at-update 1 --at-update 2 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --long-weight 16 --wandb-mode offline --from-direct-65k --attention inherit --history chunks65k` |
| F155 | `--phase 262k --updates 64 --at-update 2 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --long-weight 16 --wandb-mode offline --from-direct-65k --attention inherit --history chunks65k` |
| F156 | `--phase 262k --updates 64 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --long-weight 16 --wandb-mode offline --attention growing --lr-multiplier 4` |
| F157 | `--phase 262k --updates 64 --at-update 8 --at-update 16 --at-update 32 --long-weight 16 --wandb-mode offline --attention inherit --from-matched-65k 64` |
| F158 | `--phase 262k --updates 64 --at-update 8 --at-update 16 --at-update 32 --long-weight 16 --wandb-mode offline --attention inherit --from-matched-65k 64 --history chunks65k` |
| F159 | `--phase 262k --updates 64 --at-update 8 --at-update 16 --at-update 32 --long-weight 16 --wandb-mode offline --from-direct-65k --attention inherit --long-pool-min 262144` |
| F160 | `--phase 262k --updates 64 --at-update 8 --at-update 16 --at-update 32 --long-weight 16 --wandb-mode offline --from-direct-65k --attention inherit --lr-multiplier .5` |
| F161 | `--phase 262k --updates 64 --at-update 8 --at-update 16 --at-update 32 --long-weight 16 --wandb-mode offline --from-direct-65k --attention inherit --lr-multiplier .5 --global-attention-lr-multiplier 2` |
| F162 | `--phase 262k --updates 64 --long-weight 16 --long-pool-min 262144` |
| F163 | `--phase 262k --updates 754 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --attention growing` |
| F164 | `--phase 262k --updates 754 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --from-direct-65k --attention inherit` |
| F165 | `--phase 262k --updates 754 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline` |
| F166 | `--phase 262k --updates 95 --at-update 1 --at-update 2 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --from-direct-65k --attention inherit` |
| F167 | `--phase 262k --updates 95 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --attention growing` |
| F168 | `--phase 262k --updates 95 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline` |
| F169 | `--phase 65k --updates 1024 --at-update 128 --at-update 256 --at-update 512 --at-update 768 --long-weight 32 --wandb-mode offline --mesh 4 4 --direct-from-4k --attention growing` |
| F170 | `--phase 65k --updates 1024 --at-update 128 --at-update 256 --at-update 512 --at-update 768 --long-weight 4 --wandb-mode offline --mesh 4 4 --direct-from-4k --attention growing` |
| F171 | `--phase 65k --updates 1024 --at-update 128 --at-update 256 --at-update 512 --at-update 768 --long-weight 8 --wandb-mode offline --mesh 4 4 --direct-from-4k --attention growing` |
| F172 | `--phase 65k --updates 1024 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --mesh 4 1 --continue-after 128` |
| F173 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --at-update 768 --at-update 896 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --continue-after 768` |
| F174 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline` |
| F175 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --data-seed 169 --attention growing` |
| F176 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --attention early --continue-after 128` |
| F177 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --attention growing` |
| F178 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --data-seed 169` |
| F179 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 1 --wandb-mode offline --continue-after 128` |
| F180 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --continue-after 128 --attention growing` |
| F181 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --mesh 4 1 --continue-after 128` |
| F182 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --continue-after 128` |
| F183 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 112 --long-weight 16 --wandb-mode offline --mesh 4 1 --attention growing` |
| F184 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 80 --at-update 96 --long-weight 16 --wandb-mode offline --mesh 4 1 --attention growing` |
| F185 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 96 --long-weight 16 --wandb-mode offline --mesh 4 1 --attention growing` |
| F186 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --mesh 1 1 --attention growing` |
| F187 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --mesh 4 1 --attention growing` |
| F188 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --mesh 4 1` |
| F189 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --at-update 96 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expert-capacity 1.15 --mesh 2 1` |
| F190 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --at-update 96 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expert-capacity 1.35 --mesh 2 1` |
| F191 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 1 --wandb-mode offline` |
| F192 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline` |
| F193 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --attention growing` |
| F194 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --attention growing --history row` |
| F195 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --attention growing --intact-plan slots-d768-u128-a.npz e865366848e0521e2c86aa969a37344c69c9d38b0006a47cd81f3c7242c36b53` |
| F196 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --attention growing --intact-plan slots-d768-u128-a.npz e865366848e0521e2c86aa969a37344c69c9d38b0006a47cd81f3c7242c36b53 --intact-source natural-s171-2048-b.npz b75b3a286f41ff743b01eb3da84944a8ade431617c70041fa41fccb8761b9834` |
| F197 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --distant-choice restricted` |
| F198 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --distant-choice unrestricted` |
| F199 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --distill adaptive` |
| F200 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --distill ce` |
| F201 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --distill constant` |
| F202 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expand-global-kv` |
| F203 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expert-capacity 1.35` |
| F204 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expert-capacity 1.35 --mesh 2 1` |
| F205 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expert-capacity 1.5` |
| F206 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --global-attention-lr-multiplier 0.5` |
| F207 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --global-attention-lr-multiplier 2` |
| F208 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --global-attention-lr-multiplier 4` |
| F209 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --history-gradient aligned` |
| F210 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --history-gradient rotated` |
| F211 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --query-gate-scale -0.1` |
| F212 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --query-gate-scale 0.1` |
| F213 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --relabel swap` |
| F214 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --relabel swap --audit-tail-rows 128` |
| F215 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --relabel weight` |
| F216 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --router-bias frozen` |
| F217 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --mesh 4 1` |
| F218 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline` |
| F219 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024 --lr-multiplier .31648` |
| F220 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention early` |
| F221 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing` |
| F222 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --history row` |
| F223 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --long-pool-min 262144` |
| F224 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --prefix-factor 4` |
| F225 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --prefix-factor 4 --audit-tail-rows 128` |
| F226 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --tail-factor 3` |
| F227 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --tail-factor 3 --audit-tail-rows 128` |
| F228 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --mesh 4 1` |
| F229 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 64 --wandb-mode offline` |
| F230 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --continue-after 1024` |
| F231 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --data-seed 169 --attention growing --continue-after 1024` |
| F232 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --attention growing --continue-after 1024` |
| F233 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --data-seed 169 --continue-after 1024` |
| F234 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --attention growing --continue-after 128 --continue-after 1024` |
| F235 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --continue-after 128 --continue-after 1024` |
| F236 | `--phase 65k --updates 184 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 4 --wandb-mode offline --from-16k 4 1153 --from-16k-continue-after 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 512 --from-16k-at-update 1024` |
| F237 | `--phase 65k --updates 184 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 4 --wandb-mode offline --from-16k 4 1153 --from-16k-continue-after 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 512 --from-16k-at-update 1024 --attention growing` |
| F238 | `--phase 65k --updates 2048 --at-update 512 --at-update 1024 --at-update 1850 --long-weight 4 --wandb-mode offline --accelerator GB200 --direct-from-4k --attention growing` |
| F239 | `--phase 65k --updates 2048 --at-update 512 --at-update 1024 --at-update 1850 --long-weight 8 --wandb-mode offline --accelerator GB200 --direct-from-4k --attention growing` |
| F240 | `--phase 65k --updates 2048 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --at-update 768 --at-update 1024 --at-update 1466 --at-update 1536 --at-update 1594 --at-update 1850 --long-weight 16 --wandb-mode offline --accelerator GB200 --direct-from-4k --attention growing` |
| F241 | `--phase 65k --updates 2048 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --at-update 768 --at-update 1024 --at-update 1466 --at-update 1536 --at-update 1594 --at-update 1850 --long-weight 16 --wandb-mode offline --accelerator GB200 --direct-from-4k --attention growing --cooldown 1850 192 .0155` |
| F242 | `--phase 65k --updates 2048 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --at-update 1024 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024 --attention growing --continue-after 512` |
| F243 | `--phase 65k --updates 2048 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --at-update 1024 --long-weight 4 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024 --continue-after 512` |
| F244 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention anchored` |
| F245 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --adam-lr-multiplier .25` |
| F246 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --data-seed 65537` |
| F247 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --data-seed 65538` |
| F248 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expert-bank-lr-multiplier .25` |
| F249 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expert-bank-lr-multiplier .25 --adam-lr-multiplier .25` |
| F250 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --global-attention-lr-multiplier 2 --continue-after 128` |
| F251 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --global-attention-lr-multiplier 4 --continue-after 128` |
| F252 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --lr-multiplier .25` |
| F253 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 32 --wandb-mode offline --direct-from-4k --attention growing` |
| F254 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 4 --wandb-mode offline --direct-from-4k --attention growing` |
| F255 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 8 --wandb-mode offline --direct-from-4k --attention growing` |
| F256 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 8 --wandb-mode offline --direct-from-4k --attention growing --data-seed 65537` |
| F257 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 8 --wandb-mode offline --direct-from-4k --attention growing --data-seed 65538` |
| F258 | `--phase 65k --updates 2560 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --at-update 768 --at-update 1024 --at-update 1280 --at-update 1536 --at-update 1664 --at-update 1792 --at-update 2048 --at-update 2304 --long-weight 16 --wandb-mode offline --mesh 4 4 --direct-from-4k --attention growing --continue-after 768` |
| F259 | `--phase 65k --updates 305 --at-update 19 --at-update 38 --at-update 76 --at-update 153 --long-weight 16 --wandb-mode offline --accelerator GB200 --direct-from-4k --attention growing --resume-control` |
| F260 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline` |
| F261 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --direct-from-4k --attention anchored` |
| F262 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --data-seed 65537` |
| F263 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --data-seed 65538` |
| F264 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 32 --wandb-mode offline --direct-from-4k --attention growing` |
| F265 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --data-seed 169` |
| F266 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --data-seed 169 --attention growing` |
| F267 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --direct-from-4k --attention growing` |
| F268 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 8 --wandb-mode offline --direct-from-4k --attention growing` |
| F269 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 8 --wandb-mode offline --direct-from-4k --attention growing --data-seed 65537` |
| F270 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 8 --wandb-mode offline --direct-from-4k --attention growing --data-seed 65538` |
| F271 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 1 --wandb-mode offline --continue-after 128` |
| F272 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 16 --wandb-mode offline --continue-after 128 --attention growing` |
| F273 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 4 --wandb-mode offline --continue-after 128` |
| F274 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 4 --wandb-mode offline --continue-after 128 --attention growing` |
| F275 | `--phase 65k --updates 4096 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --at-update 768 --at-update 1024 --at-update 1466 --at-update 1536 --at-update 1594 --at-update 1850 --at-update 2048 --at-update 2176 --at-update 2304 --at-update 2362 --at-update 2560 --at-update 3072 --at-update 3386 --at-update 3584 --long-weight 16 --wandb-mode offline --accelerator GB200 --direct-from-4k --attention growing --continue-after 2048` |
| F276 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expand-global-kv --continue-after 128` |
| F277 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024` |
| F278 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024 --attention growing` |
| F279 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 1 1 --attention growing` |
| F280 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 2 1 --attention growing` |
| F281 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 2 1 --step-diagnostic --attention growing` |
| F282 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 2 1 --step-diagnostic --attention growing --gram-product dense` |
| F283 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --from-16k 4 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --attention growing` |
| F284 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --mesh 4 2 --attention growing` |
| F285 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --mesh 4 4` |
| F286 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --mesh 4 4 --attention growing` |
| F287 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024` |
| F288 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024 --attention growing` |
| F289 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --from-16k 4 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128` |
| F290 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --mesh 4 4` |
| F291 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --mesh 4 4 --attention growing` |
| F292 | `--phase 65k --updates 534 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --continue-after 384` |
| F293 | `--phase 65k --updates 534 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --attention growing --continue-after 128 --continue-after 384` |
| F294 | `--phase 65k --updates 534 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --attention growing --continue-after 128 --continue-after 384` |
| F295 | `--phase 65k --updates 534 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --continue-after 128 --continue-after 384` |
| F296 | `--phase 65k --updates 6144 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --at-update 768 --at-update 1024 --at-update 1466 --at-update 1536 --at-update 1594 --at-update 1850 --at-update 2048 --at-update 2176 --at-update 2304 --at-update 2362 --at-update 2560 --at-update 3072 --at-update 3386 --at-update 3584 --at-update 4096 --at-update 4352 --at-update 4608 --at-update 4864 --at-update 5120 --at-update 5376 --at-update 5632 --at-update 5888 --long-weight 16 --wandb-mode offline --accelerator GB200 --direct-from-4k --attention growing --continue-after 2048 --continue-after 4096` |
| F297 | `--phase 65k --updates 640 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --from-16k 4 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-restore-update 128 --attention growing` |
| F298 | `--phase 65k --updates 768 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --mesh 4 4 --direct-from-4k --attention growing --data-seed 65537` |
| F299 | `--phase 65k --updates 768 --at-update 128 --at-update 256 --at-update 512 --long-weight 8 --wandb-mode offline --mesh 4 4 --direct-from-4k --attention growing --data-seed 65537` |
| F300 | `--phase 65k --updates 768 --at-update 128 --at-update 256 --at-update 512 --long-weight 8 --wandb-mode offline --mesh 4 4 --direct-from-4k --attention growing --data-seed 65538` |
| F301 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing` |
| F302 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --cooldown 128 32 .0155 --cool-to-update 256` |
| F303 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --cooldown 512 64 .0155` |
| F304 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --cooldown 64 16 .0155 --cool-to-update 128` |
| F305 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --curriculum long-first 128 256` |
| F306 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --curriculum short-first 128 256` |
| F307 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --mesh 4 4 --direct-from-4k --attention growing` |
| F308 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --mesh 4 4 --direct-from-4k --attention growing --cooldown 512 64 .0155` |
| F309 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 4 --wandb-mode offline --direct-from-4k` |
| F310 | `--phase 65k --updates 82 --at-update 10 --at-update 20 --at-update 41 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --from-direct-262k 32 --mesh 4 4` |
| F311 | `--phase 65k --updates 83 --at-update 10 --at-update 21 --at-update 42 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --from-direct-262k 32` |
| F312 | `--phase 65k --updates 85 --at-update 11 --at-update 21 --at-update 42 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --from-direct-262k 32` |
| F313 | `--qk 1.3 --log-scale 4608 .2 1` |
| F314 | `--qk 1.3 --log-scale 4608 .20 1` |
| F315 | `--qk 1.3 --log-scale 4608 .20 1 --conditions 4k 16k --batch-tokens 32768` |
| F316 | `--qk 1.3 --log-scale 4608 .20 1 --sources book code agent` |
| F317 | `--qk 1.3 --log-scale 4608 .20 1 --token-losses` |
| F318 | `--qk 1.3 --log-scale 4608 0.17105210486051683 1 --sources book --conditions 4k 16k full --batch-tokens 16384` |
| F319 | `--qk 1.3 --log-scale 4608 0.17105210486051683 1 --sources code --conditions 4k 16k full --batch-tokens 16384` |
| F320 | `--qk 1.30 --log-scale 1536 0.105 1 --batch-tokens 32768` |
| F321 | `--qk 1.30 --log-scale 4608 .20 1` |
| F322 | `--qk 1.38 --log-scale 4608 0.14 1 --batch-tokens 32768` |
| F323 | `--qk 1.48` |
| F324 | `--qk 1.48 --batch-tokens 32768` |
| F325 | `--qk 1.48 --log-scale 16384 .2 1 --sources book code lookup mrcr` |
| F326 | `--qk 1.48 --log-scale 16384 .20 1` |
| F327 | `--qk 1.48 --log-scale 16384 .20 1 --batch-tokens 16384 --sources book --conditions swapped` |
| F328 | `--qk 1.48 --log-scale 16384 .20 1 --batch-tokens 16384 --sources book --conditions swapped --length-matched-swap` |
| F329 | `--qk 1.48 --log-scale 16384 .20 1 --batch-tokens 16384 --sources code --conditions swapped` |
| F330 | `--qk 1.48 --log-scale 16384 .20 1 --batch-tokens 16384 --sources code --conditions swapped --length-matched-swap` |
| F331 | `--qk 1.48 --log-scale 16384 .20 1 --conditions 4k 16k 65k --batch-tokens 32768` |
| F332 | `--qk 1.48 --log-scale 16384 .20 1 --conditions swapped --sources book code` |
| F333 | `--qk 1.48 --log-scale 16384 .20 1 --queries 512` |
| F334 | `--qk 1.48 --log-scale 16384 .20 1 --recent-beta -0.125` |
| F335 | `--qk 1.48 --log-scale 16384 .20 1 --recent-beta 0.125` |
| F336 | `--qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F337 | `--qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F338 | `--qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions swapped --length-matched-swap` |
| F339 | `--qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --history-guard 0 --similarity-scale 16 --token-losses --conditions 4k 16k 32k 64k 128k full` |
| F340 | `--qk 1.48 --log-scale 16384 .20 1 --sources book --conditions 4k 16k full --batch-tokens 16384` |
| F341 | `--qk 1.48 --log-scale 16384 .20 1 --sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F342 | `--qk 1.48 --log-scale 16384 .20 1 --sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F343 | `--qk 1.48 --log-scale 16384 .20 1 --sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 64k full` |
| F344 | `--qk 1.48 --log-scale 16384 .20 1 --sources book agent --conditions 4k 16k 32k full --token-losses` |
| F345 | `--qk 1.48 --log-scale 16384 .20 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --similarity-scale 16 --token-losses` |
| F346 | `--qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F347 | `--qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions swapped --length-matched-swap` |
| F348 | `--qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --history-guard 0 --similarity-scale 16 --token-losses --conditions 4k 16k 32k 64k 128k full` |
| F349 | `--qk 1.48 --log-scale 16384 .20 1 --sources code --conditions 4k 16k 32k full --token-losses` |
| F350 | `--qk 1.48 --log-scale 16384 .20 1 --sources code --conditions 4k 16k full --batch-tokens 16384` |
| F351 | `--qk 1.48 --log-scale 16384 .20 1 --sources code --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F352 | `--qk 1.48 --log-scale 16384 .20 1 --sources code --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F353 | `--qk 1.48 --log-scale 16384 .20 1 --tail-slope 0` |
| F354 | `--qk 1.48 --log-scale 16384 .20 1 --tail-slope 0.1` |
| F355 | `--qk 1.48 --log-scale 16384 .20 1 --tail-slope 0.3` |
| F356 | `--qk 1.48 --log-scale 5632 .113 1` |
| F357 | `--qk 1.48 --log-scale 5632 .113 1 --conditions 4k 16k 65k --batch-tokens 32768` |
| F358 | `--qk 1.48 --log-scale 5632 .113 1 --conditions 4k full --sources book code --per-source 8 --batch-tokens 16384 --history-guard 0 --similarity-scale 16 --arm blend_0125 --repeats 3` |
| F359 | `--qk 1.48 --log-scale 5632 .113 1 --conditions swapped --sources book` |
| F360 | `--qk 1.48 --log-scale 5632 .113 1 --conditions swapped --sources book code` |
| F361 | `--qk 1.48 --log-scale 5632 .113 1 --conditions swapped --sources code` |
| F362 | `--qk 1.48 --log-scale 5632 .113 1 --continuous-cache --sources book code --conditions 4k 16k full` |
| F363 | `--qk 1.48 --log-scale 5632 .113 1 --sources agent` |
| F364 | `--qk 1.48 --log-scale 5632 .113 1 --sources agent --conditions 4k 16k 32k full` |
| F365 | `--qk 1.48 --log-scale 5632 .113 1 --sources book` |
| F366 | `--qk 1.48 --log-scale 5632 .113 1 --sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F367 | `--qk 1.48 --log-scale 5632 .113 1 --sources book agent` |
| F368 | `--qk 1.48 --log-scale 5632 .113 1 --sources book agent --conditions 4k 16k 32k full --history-guard 0 --token-losses` |
| F369 | `--qk 1.48 --log-scale 5632 .113 1 --sources book agent --conditions 4k 16k 32k full --history-guard 0 --token-losses --batch-tokens 16384 --coefficient .125` |
| F370 | `--qk 1.48 --log-scale 5632 .113 1 --sources book agent --conditions 4k 16k 32k full --history-guard 0 --token-losses --batch-tokens 16384 --coefficient .25` |
| F371 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code` |
| F372 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full` |
| F373 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0` |
| F374 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --similarity-scale 16 --token-losses --entropy-coefficient .25` |
| F375 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses` |
| F376 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses --batch-tokens 16384 --coefficient .125` |
| F377 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses --batch-tokens 16384 --coefficient .25` |
| F378 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses --rate 0 --sampling spread` |
| F379 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses --rate 0.001 --sampling recent` |
| F380 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses --rate 0.001 --sampling spread` |
| F381 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses --rate 0.004 --sampling recent` |
| F382 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses --rate 0.004 --sampling spread` |
| F383 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses --rate 0.016 --sampling spread` |
| F384 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 16384` |
| F385 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 4096` |
| F386 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --similarity-scale 32` |
| F387 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --similarity-scale 8` |
| F388 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions full --history-guard 0` |
| F389 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr` |
| F390 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --depth-ramp -.08` |
| F391 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --depth-ramp .08` |
| F392 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-h-a-0.npz` |
| F393 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-h-a-128.npz` |
| F394 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-h-a-32.npz` |
| F395 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-h-a-512.npz` |
| F396 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-l-a-128.npz` |
| F397 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-l-a-32.npz` |
| F398 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-l-a-512.npz` |
| F399 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-s-a-0.npz` |
| F400 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-s-a-128.npz` |
| F401 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-s-a-32.npz` |
| F402 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-s-a-512.npz` |
| F403 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --uniform-ramp -.08` |
| F404 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --uniform-ramp .08` |
| F405 | `--qk 1.48 --log-scale 5632 .113 1 --sources code` |
| F406 | `--qk 1.48 --log-scale 5632 .113 1 --sources code --conditions 4k 16k 32k full --history-guard 0 --token-losses` |
| F407 | `--qk 1.48 --log-scale 5632 .113 1 --sources code --conditions 4k 16k 32k full --history-guard 0 --token-losses --batch-tokens 16384 --coefficient .125` |
| F408 | `--qk 1.48 --log-scale 5632 .113 1 --sources code --conditions 4k 16k 32k full --history-guard 0 --token-losses --batch-tokens 16384 --coefficient .25` |
| F409 | `--qk 1.48 --log-scale 5632 .113 1 --sources code --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F410 | `--qk 1.48 --log-scale 5632 .113 1 --token-losses --sources book code lookup mrcr` |
| F411 | `--qk 1.48 --log-scale 8192 0.14 1 --batch-tokens 32768` |
| F412 | `--qk 1.66 --log-scale 32768 .10 1` |
| F413 | `--qk 1.66 --log-scale 32768 0.2025 1 --sources book code lookup mrcr` |
| F414 | `--qk 1.66 --log-scale 65536 .1 2` |
| F415 | `--qk 1.66 --log-scale 65536 .20 1` |
| F416 | `--queries 512` |
| F417 | `--rate .003 --save 0 1 --smoke` |
| F418 | `--rate .003 --save 0 32 128 512` |
| F419 | `--rate .01 --save 0 32 128 512` |
| F420 | `--seed 170 --rows 512` |
| F421 | `--seed 171 --rows 2048` |
| F422 | `--sources agent` |
| F423 | `--sources agent --conditions 4k 16k 32k full` |
| F424 | `--sources book --batch-tokens 16384 --token-losses` |
| F425 | `--sources book --conditions 4k 16k 32k 64k 128k full --token-losses` |
| F426 | `--sources book --conditions 4k 16k 32k full --token-losses` |
| F427 | `--sources book --conditions swapped` |
| F428 | `--sources book --conditions swapped --length-matched-swap` |
| F429 | `--sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F430 | `--sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 64k full` |
| F431 | `--sources book --token-losses` |
| F432 | `--sources book agent` |
| F433 | `--sources book agent --conditions 4k 16k 32k full --history-guard 0 --token-losses` |
| F434 | `--sources book agent --conditions 4k 16k 32k full --token-losses` |
| F435 | `--sources book code --conditions 4k 16k 32k full` |
| F436 | `--sources book code --conditions 4k 16k 32k full --history-guard 0` |
| F437 | `--sources book code --conditions 4k 16k 32k full --history-guard 0 --similarity-scale 16 --token-losses` |
| F438 | `--sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses` |
| F439 | `--sources book code --conditions 4k 16k full --per-source 1 --qk 1.48 --log-scale 16384 .20 1 --token-losses` |
| F440 | `--sources book code --conditions 4k 16k full --per-source 1 --qk 1.48 --log-scale 16384 .20 1 --token-losses --global-kv clone` |
| F441 | `--sources book code --token-losses` |
| F442 | `--sources book code agent` |
| F443 | `--sources book code lookup mrcr` |
| F444 | `--sources book code lookup mrcr --log-scale 16384 0.2 1` |
| F445 | `--sources book code lookup mrcr --qk 1.3 --log-scale 4608 0.17105210486051683 1 --token-losses` |
| F446 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .2 1` |
| F447 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1` |
| F448 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1 --token-losses` |
| F449 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1 --token-losses --global-kv expanded` |
| F450 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1 --token-losses --query-gate-scale -0.1` |
| F451 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1 --token-losses --query-gate-scale 0.1` |
| F452 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1 --token-losses --recent-beta -0.125` |
| F453 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1 --token-losses --recent-beta 0.125` |
| F454 | `--sources book code lookup mrcr --qk 1.48 --log-scale 5632 .113 1` |
| F455 | `--sources book code lookup mrcr --qk 1.48 --log-scale 5632 .113 1 --token-losses` |
| F456 | `--sources book code lookup mrcr --token-losses` |
| F457 | `--sources code --batch-tokens 16384 --token-losses` |
| F458 | `--sources code --conditions 4k 16k 32k 64k 128k full --token-losses` |
| F459 | `--sources code --conditions 4k 16k 32k full --history-guard 0 --token-losses` |
| F460 | `--sources code --conditions 4k 16k 32k full --token-losses` |
| F461 | `--sources code --conditions swapped` |
| F462 | `--sources code --conditions swapped --length-matched-swap` |
| F463 | `--sources code --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F464 | `--steps 11452 11484 11548 11676 --qk 1.48 --log-scale 16384 .20 1 --sources book --conditions 4k 16k full --batch-tokens 16384` |
| F465 | `--steps 11452 11484 11548 11676 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F466 | `--steps 11452 11484 11548 11676 --qk 1.48 --log-scale 16384 .20 1 --sources code --conditions 4k 16k full --batch-tokens 16384` |
| F467 | `--steps 11676 11804 11932 12188 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F468 | `--steps 11681 11686 11697 11705 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F469 | `--steps 11681 11686 11697 11705 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions swapped --length-matched-swap` |
| F470 | `--steps 11681 11686 11697 11705 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F471 | `--steps 11681 11686 11697 11705 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions swapped --length-matched-swap` |
| F472 | `--steps 11681 11686 11697 11718 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F473 | `--steps 11681 11686 11697 11718 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F474 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F475 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F476 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 0.5 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F477 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F478 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F479 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F480 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --anchor matched --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F481 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --anchor matched --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F482 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --anchor matched --strength 0.5 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F483 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F484 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F485 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F486 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F487 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --strength 1.25 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F488 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --strength 1.25 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F489 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --strength 1.25 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F490 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --strength 1.5 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F491 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --strength 1.5 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F492 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --strength 1.5 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F493 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --strength 2 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F494 | `--steps 11684 11692 11708 11791 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F495 | `--steps 11684 11692 11708 11791 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F496 | `--steps 11684 11692 11708 11791 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F497 | `--steps 11692 11708 11740 11771 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F498 | `--steps 11692 11708 11740 11771 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F499 | `--steps 11697 11718 11759 11791 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F500 | `--steps 11697 11718 11759 11791 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F501 | `--steps 11697 11718 11759 11791 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F502 | `--steps 11697 11718 11759 11842 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F503 | `--steps 11697 11718 11759 11842 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F504 | `--steps 11697 11718 11759 11842 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F505 | `--steps 11718 11729 11750 11791 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F506 | `--steps 11718 11729 11750 11791 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F507 | `--steps 11718 11729 11750 11791 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F508 | `--steps 11763 11767 11775 11791 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F509 | `--steps 11763 11767 11775 11791 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F510 | `--steps 11763 11767 11775 11791 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F511 | `--steps 223860 224174 224372 224884 --qk 1.48 --log-scale 16384 .20 1 --sources book --conditions 4k 16k full --batch-tokens 16384` |
| F512 | `--steps 223860 224174 224372 224884 --qk 1.48 --log-scale 16384 .20 1 --sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F513 | `--steps 223860 224174 224372 224884 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F514 | `--steps 223860 224174 224372 224884 --qk 1.48 --log-scale 16384 .20 1 --sources code --conditions 4k 16k full --batch-tokens 16384` |
| F515 | `--steps 223860 224174 224372 224884 --qk 1.48 --log-scale 16384 .20 1 --sources code --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F516 | `--steps 224892 224900 224916 224948 --qk 1.48 --log-scale 16384 .20 1` |
| F517 | `--steps 224892 224900 224916 224948 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F518 | `--steps 224892 224900 224916 224948 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --history-guard 0 --similarity-scale 16 --token-losses --conditions 4k 16k 32k 64k 128k full` |
| F519 | `--steps 224892 224900 224916 224948 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --history-guard 0 --similarity-scale 16 --token-losses --conditions 4k 16k 32k 64k 128k full` |
| F520 | `--steps 224900 224916 224948 225012 --qk 1.48 --log-scale 16384 .20 1` |
| F521 | `--steps 224900 224916 224948 225012 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F522 | `--steps 224900 224916 224948 225012 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --history-guard 0 --similarity-scale 16 --token-losses --conditions 4k 16k 32k 64k 128k full` |
| F523 | `--steps 224900 224916 224948 225012 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --history-guard 0 --similarity-scale 16 --token-losses --conditions 4k 16k 32k 64k 128k full` |
| F524 | `--steps 225140 225396 225652 225908 --qk 1.48 --log-scale 16384 .20 1` |
| F525 | `--steps 225140 225396 225652 225908 --qk 1.48 --log-scale 16384 .20 1 --sources book --conditions 4k 16k full --batch-tokens 16384` |
| F526 | `--steps 225140 225396 225652 225908 --qk 1.48 --log-scale 16384 .20 1 --sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F527 | `--steps 225140 225396 225652 225908 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F528 | `--steps 225140 225396 225652 225908 --qk 1.48 --log-scale 16384 .20 1 --sources code --conditions 4k 16k full --batch-tokens 16384` |
| F529 | `--steps 225140 225396 225652 225908 --qk 1.48 --log-scale 16384 .20 1 --sources code --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F530 | `--steps 226164 226420 226676 226932 --qk 1.48 --log-scale 16384 .20 1` |
| F531 | `--steps 226164 226420 226676 226932 --qk 1.48 --log-scale 16384 .20 1 --sources book --conditions 4k 16k full --batch-tokens 16384` |
| F532 | `--steps 226164 226420 226676 226932 --qk 1.48 --log-scale 16384 .20 1 --sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F533 | `--steps 226164 226420 226676 226932 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F534 | `--steps 226164 226420 226676 226932 --qk 1.48 --log-scale 16384 .20 1 --sources code --conditions 4k 16k full --batch-tokens 16384` |
| F535 | `--steps 226164 226420 226676 226932 --qk 1.48 --log-scale 16384 .20 1 --sources code --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F536 | `--steps 30808 30936 31064 31320 --qk 1.48 --log-scale 16384 .20 1 --sources book --conditions 4k 16k full --batch-tokens 16384` |
| F537 | `--steps 30808 30936 31064 31320 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F538 | `--steps 30808 30936 31064 31320 --qk 1.48 --log-scale 16384 .20 1 --sources code --conditions 4k 16k full --batch-tokens 16384` |
| F539 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F540 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F541 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 0.5 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F542 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F543 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F544 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F545 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --anchor matched --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F546 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --anchor matched --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F547 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --anchor matched --strength 0.5 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F548 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F549 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F550 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F551 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --strength 1.25 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F552 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --strength 1.25 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F553 | `--steps 31072 31080 31096 31181 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F554 | `--steps 31072 31080 31096 31181 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F555 | `--steps 31072 31080 31096 31181 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F556 | `--steps 31079 31093 31122 31144 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F557 | `--steps 31079 31093 31122 31144 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions swapped --length-matched-swap` |
| F558 | `--steps 31079 31093 31122 31144 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F559 | `--steps 31079 31093 31122 31144 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions swapped --length-matched-swap` |
| F560 | `--steps 31079 31093 31122 31181 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F561 | `--steps 31079 31093 31122 31181 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F562 | `--steps 31085 31106 31149 31181 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F563 | `--steps 31085 31106 31149 31181 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F564 | `--steps 31085 31106 31149 31181 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F565 | `--steps 31085 31106 31149 31234 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F566 | `--steps 31085 31106 31149 31234 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F567 | `--steps 31085 31106 31149 31234 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F568 | `--steps 31096 31128 31192 31318 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F569 | `--steps 31096 31128 31192 31318 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F570 | `--steps 31096 31128 31192 31318 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F571 | `--steps 31107 31117 31138 31181 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F572 | `--steps 31107 31117 31138 31181 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F573 | `--steps 31107 31117 31138 31181 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F574 | `--steps 31153 31157 31165 31181 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F575 | `--steps 31153 31157 31165 31181 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F576 | `--steps 31153 31157 31165 31181 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F577 | `--steps 91023 91151 91279 91535 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F578 | `--steps 92047 92303 92559 92815 --qk 1.48 --log-scale 16384 .20 1 --sources book --conditions 4k 16k full --batch-tokens 16384` |
| F579 | `--steps 92047 92303 92559 92815 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F580 | `--steps 92047 92303 92559 92815 --qk 1.48 --log-scale 16384 .20 1 --sources code --conditions 4k 16k full --batch-tokens 16384` |
| F581 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1` |
| F582 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 0.5` |
| F583 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 0.5 --batch-tokens 16384 --sources book --conditions swapped` |
| F584 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 0.5 --batch-tokens 16384 --sources book --conditions swapped --length-matched-swap` |
| F585 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 0.5 --batch-tokens 16384 --sources code --conditions swapped` |
| F586 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 0.5 --batch-tokens 16384 --sources code --conditions swapped --length-matched-swap` |
| F587 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F588 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F589 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 0.5 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F590 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F591 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F592 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F593 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --anchor matched --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F594 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --anchor matched --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F595 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --anchor matched --strength 0.5 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F596 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --batch-tokens 16384 --sources book --conditions swapped` |
| F597 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --batch-tokens 16384 --sources book --conditions swapped --length-matched-swap` |
| F598 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --batch-tokens 16384 --sources code --conditions swapped` |
| F599 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --batch-tokens 16384 --sources code --conditions swapped --length-matched-swap` |
| F600 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F601 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F602 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F603 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --strength 1.25 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F604 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --strength 1.25 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F605 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --strength 1.25 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F606 | `--steps 92439 92447 92463 92545 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F607 | `--steps 92439 92447 92463 92545 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F608 | `--steps 92439 92447 92463 92545 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F609 | `--steps 92447 92463 92495 92559 --qk 1.48 --log-scale 16384 .20 1` |
| F610 | `--steps 92447 92463 92495 92559 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F611 | `--steps 92447 92463 92495 92559 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F612 | `--steps 92447 92463 92495 92559 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F613 | `--steps 92451 92472 92513 92545 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F614 | `--steps 92451 92472 92513 92545 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F615 | `--steps 92451 92472 92513 92545 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F616 | `--steps 92451 92472 92513 92595 --qk 1.48 --log-scale 16384 .20 1` |
| F617 | `--steps 92451 92472 92513 92595 --qk 1.48 --log-scale 16384 .20 1 --batch-tokens 16384 --sources book --conditions swapped` |
| F618 | `--steps 92451 92472 92513 92595 --qk 1.48 --log-scale 16384 .20 1 --batch-tokens 16384 --sources book --conditions swapped --length-matched-swap` |
| F619 | `--steps 92451 92472 92513 92595 --qk 1.48 --log-scale 16384 .20 1 --batch-tokens 16384 --sources code --conditions swapped` |
| F620 | `--steps 92451 92472 92513 92595 --qk 1.48 --log-scale 16384 .20 1 --batch-tokens 16384 --sources code --conditions swapped --length-matched-swap` |
| F621 | `--steps 92451 92472 92513 92595 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F622 | `--steps 92451 92472 92513 92595 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F623 | `--steps 92451 92472 92513 92595 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F624 | `--steps 92472 92513 92595 92659 --qk 1.48 --log-scale 16384 .20 1` |
| F625 | `--steps 92472 92513 92595 92659 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F626 | `--steps 92472 92513 92595 92659 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F627 | `--steps 92472 92513 92595 92659 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions swapped --length-matched-swap` |
| F628 | `--steps 92472 92513 92595 92659 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F629 | `--steps 92472 92513 92595 92659 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions swapped --length-matched-swap` |
| F630 | `--steps 92472 92513 92595 92758 --qk 1.48 --log-scale 16384 .20 1` |
| F631 | `--steps 92472 92513 92595 92758 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F632 | `--steps 92472 92513 92595 92758 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F633 | `--steps 92472 92513 92595 92758 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F634 | `--steps 92473 92483 92504 92545 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F635 | `--steps 92473 92483 92504 92545 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F636 | `--steps 92473 92483 92504 92545 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F637 | `--steps 92517 92521 92529 92545 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F638 | `--steps 92517 92521 92529 92545 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F639 | `--steps 92517 92521 92529 92545 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F640 | `--steps 92559 92687 92943 93185 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F641 | `--steps 92559 92687 92943 93185 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F642 | `--steps 92559 92687 92943 93185 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F643 | `--steps 92559 92815 93071 93327 --qk 1.48 --log-scale 16384 .20 1 --sources book --conditions 4k 16k full --batch-tokens 16384` |
| F644 | `--steps 92559 92815 93071 93327 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F645 | `--steps 92559 92815 93071 93327 --qk 1.48 --log-scale 16384 .20 1 --sources code --conditions 4k 16k full --batch-tokens 16384` |
| F646 | `--steps 92603 92611 92627 92659 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F647 | `--steps 92603 92611 92627 92659 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F648 | `--steps 92603 92611 92627 92659 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F649 | `--token-losses` |
| F650 | `--token-losses --conditions 4k full --sources book code agent` |
| F651 | `--token-losses --conditions 4k full --sources book code agent --batch-tokens 32768` |
| F652 | `--updates 128 --intact-plan slots-d768-u128-a.npz e865366848e0521e2c86aa969a37344c69c9d38b0006a47cd81f3c7242c36b53 --intact-source natural-s171-2048-b.npz b75b3a286f41ff743b01eb3da84944a8ade431617c70041fa41fccb8761b9834` |
| F653 | `--updates 128 --long-weight 4 --long-pool-min 262144` |
| F654 | `--updates 128 --max-pairs 1024` |
| F655 | `--updates 256 --at-update 32 --at-update 128` |
| F656 | `--wandb-mode offline --mesh 4 4 --phase 65k --direct-from-4k --long-weight 16 --attention growing --resume-control --at-update 20 --at-update 41 --at-update 82 --at-update 164 --updates 327` |
| F657 | `--wandb-mode offline --phase 262k --long-weight 16 --attention inherit --from-fractional-65k --updates 22` |
| F658 | `--wandb-mode offline --phase 262k --long-weight 16 --attention inherit --from-fractional-65k --updates 22 --history chunks65k` |
| F659 | `--wandb-mode offline --phase 262k --long-weight 16 --attention inherit --from-fractional-65k --updates 8` |
| F660 | `--wandb-mode offline --phase 262k --long-weight 16 --attention inherit --from-fractional-65k --updates 8 --history chunks65k` |
| F661 | `--wandb-mode offline --phase 65k --direct-from-4k --long-weight 16 --attention growing --resume-control --at-update 15 --at-update 29 --at-update 58 --updates 117` |
| F662 | `--wandb-mode offline --phase 65k --direct-from-4k --long-weight 16 --attention growing --resume-control --at-update 21 --at-update 42 --at-update 83 --updates 166` |
| F663 | `--wandb-mode offline --phase 65k --direct-from-4k --long-weight 16 --attention growing --resume-control --at-update 21 --at-update 42 --at-update 85 --updates 170` |
| F664 | `--wandb-mode offline --phase 65k --direct-from-4k --long-weight 16 --attention growing --resume-control --at-update 5 --at-update 10 --at-update 21 --updates 42` |

## Training artifacts

| ID | RUN |
| --- | --- |
| K01 | `cg169-d1024-16k-x1-256-f6559370` |
| K02 | `cg169-d1024-16k-x16-256-f49dfb37` |
| K03 | `cg169-d1024-16k-x16-256-growing-20bde503` |
| K04 | `cg169-d1024-16k-x4-256-951ae02a` |
| K05 | `cg169-d1024-262k-x16-22-fraction65u22-inherit-chunks65k-931a850c` |
| K06 | `cg169-d1024-262k-x16-22-fraction65u22-inherit-eb6cdc81` |
| K07 | `cg169-d1024-262k-x16-254-direct65-inherit-fc00ac45` |
| K08 | `cg169-d1024-262k-x16-254-growing-a6a97892` |
| K09 | `cg169-d1024-262k-x16-32-matched65u32-inherit-dcb7813a` |
| K10 | `cg169-d1024-262k-x16-64-direct65-inherit-chunks65k-82502152` |
| K11 | `cg169-d1024-262k-x16-64-direct65-inherit-lr0p5-ad5ba633` |
| K12 | `cg169-d1024-262k-x16-64-direct65-inherit-lr0p5-gattn2-c5c0bdba` |
| K13 | `cg169-d1024-262k-x16-64-direct65-inherit-pool262144-13143d37` |
| K14 | `cg169-d1024-262k-x16-64-growing-lr4-fb20a7f7` |
| K15 | `cg169-d1024-262k-x4-254-7e088017` |
| K16 | `cg169-d1024-65k-x1-1024-from128-dd50aa45` |
| K17 | `cg169-d1024-65k-x1-128-de778bdb` |
| K18 | `cg169-d1024-65k-x16-1024-bda4cc68` |
| K19 | `cg169-d1024-65k-x16-1024-direct4k-growing-from768-9b88341f` |
| K20 | `cg169-d1024-65k-x16-1024-growing-5abc5475` |
| K21 | `cg169-d1024-65k-x16-1024-growing-from128-0c8289fc` |
| K22 | `cg169-d1024-65k-x16-128-direct4k-growing-cap1p35-n2cp1-967d3c38` |
| K23 | `cg169-d1024-65k-x16-128-direct4k-growing-frozenqb-d1c8cc99` |
| K24 | `cg169-d1024-65k-x16-128-direct4k-growing-gattn2-09097dc9` |
| K25 | `cg169-d1024-65k-x16-128-direct4k-growing-gattn4-981f2b40` |
| K26 | `cg169-d1024-65k-x16-128-direct4k-growing-kv1to2-87583140` |
| K27 | `cg169-d1024-65k-x16-128-direct4k-growing-n2cp1-2dea36e3` |
| K28 | `cg169-d1024-65k-x16-128-direct4k-growing-relabelswap-20dfc3d0` |
| K29 | `cg169-d1024-65k-x16-128-direct4k-growing-relabelweight-b9e40ecf` |
| K30 | `cg169-d1024-65k-x16-128-growing-98f75f67` |
| K31 | `cg169-d1024-65k-x16-1429-from1024-9b5263c5` |
| K32 | `cg169-d1024-65k-x16-1429-growing-from1024-444c3823` |
| K33 | `cg169-d1024-65k-x16-1429-growing-from1024-79fa758e` |
| K34 | `cg169-d1024-65k-x16-256-direct4k-growing-cool32-from128-fb8f3edf` |
| K35 | `cg169-d1024-65k-x16-256-direct4k-growing-long-first-from128-aa2dcf63` |
| K36 | `cg169-d1024-65k-x16-256-direct4k-growing-short-first-from128-d6979709` |
| K37 | `cg169-d1024-65k-x16-384-direct4k-anchored-6f26ec80` |
| K38 | `cg169-d1024-65k-x16-384-direct4k-growing-283eb797` |
| K39 | `cg169-d1024-65k-x16-384-direct4k-growing-566a3a62` |
| K40 | `cg169-d1024-65k-x16-512-direct4k-growing-kv1to2-from128-172282fd` |
| K41 | `cg169-d1024-65k-x16-512-p256-growing-319fb8f5` |
| K42 | `cg169-d1024-65k-x16-629-direct4k-growing-matched-from512-222c09e1` |
| K43 | `cg169-d1024-65k-x16-640-p128-growing-693ae728` |
| K44 | `cg169-d1024-65k-x16-682-direct4k-growing-matched-from512-547a8914` |
| K45 | `cg169-d1024-65k-x16-768-direct4k-growing-c986e1cf` |
| K46 | `cg169-d1024-65k-x16-768-direct4k-growing-cool64-from512-34d9c64f` |
| K47 | `cg169-d1024-65k-x16-85-direct262u32-growing-cdd85e3e` |
| K48 | `cg169-d1024-65k-x32-384-direct4k-growing-c91d6455` |
| K49 | `cg169-d1024-65k-x4-1024-4c4963ec` |
| K50 | `cg169-d1024-65k-x4-1024-early-from128-0e73abfd` |
| K51 | `cg169-d1024-65k-x4-1024-from128-024c8e0d` |
| K52 | `cg169-d1024-65k-x4-1024-growing-5c6482fa` |
| K53 | `cg169-d1024-65k-x4-128-54fd1d59` |
| K54 | `cg169-d1024-65k-x4-128-early-8e15024e` |
| K55 | `cg169-d1024-65k-x4-1429-from1024-07280659` |
| K56 | `cg169-d1024-65k-x4-1429-from1024-84038fb2` |
| K57 | `cg169-d1024-65k-x4-1429-growing-from1024-618e7204` |
| K58 | `cg169-d1024-65k-x4-384-direct4k-growing-593fc808` |
| K59 | `cg169-d1024-65k-x4-512-p256-202ed4a0` |
| K60 | `cg169-d1024-65k-x4-768-direct4k-a6b153fd` |
| K61 | `cg169-d1024-65k-x8-384-direct4k-growing-0b945e4e` |
| K62 | `cg169-d1024-65k-x8-384-direct4k-growing-aa13be90` |
| K63 | `cg169-d1024-65k-x8-384-direct4k-growing-e143041f` |
| K64 | `cg169-d1536-16k-x1-256-n4cp1-186af3c0` |
| K65 | `cg169-d1536-16k-x16-256-n4cp1-25f40583` |
| K66 | `cg169-d1536-262k-x16-128-direct65-inherit-chunks65k-dff1d52d` |
| K67 | `cg169-d1536-262k-x16-32-matched65u32-inherit-6a7232e0` |
| K68 | `cg169-d1536-262k-x16-64-direct65-inherit-pool262144-cfb37f0f` |
| K69 | `cg169-d1536-262k-x16-64-matched65u64-inherit-7a60cf02` |
| K70 | `cg169-d1536-262k-x16-754-direct65-inherit-18aeecf6` |
| K71 | `cg169-d1536-262k-x16-754-growing-8b776e41` |
| K72 | `cg169-d1536-262k-x4-754-6d8e74c6` |
| K73 | `cg169-d1536-65k-x16-1024-n4cp1-from128-4e41a03b` |
| K74 | `cg169-d1536-65k-x16-128-n4cp1-bf01be3f` |
| K75 | `cg169-d1536-65k-x16-1991-direct4k-growing-n4cp4-matched-from1664-36cfc5ce` |
| K76 | `cg169-d1536-65k-x16-2560-direct4k-growing-n4cp4-from768-28e69004` |
| K77 | `cg169-d1536-65k-x16-512-growing-n4cp4-3939bd67` |
| K78 | `cg169-d1536-65k-x16-512-n4cp4-7ad5d3af` |
| K79 | `cg169-d1536-65k-x16-768-direct4k-growing-n4cp4-0ac666d2` |
| K80 | `cg169-d1536-65k-x16-768-direct4k-growing-n4cp4-cool64-from512-ba9e81e4` |
| K81 | `cg169-d1536-65k-x16-768-direct4k-growing-n4cp4-e92ea023` |
| K82 | `cg169-d1536-65k-x16-82-direct262u32-growing-n4cp4-d11a3f89` |
| K83 | `cg169-d1536-65k-x32-1024-direct4k-growing-n4cp4-30edcb34` |
| K84 | `cg169-d1536-65k-x4-1024-direct4k-growing-n4cp4-286a4a74` |
| K85 | `cg169-d1536-65k-x4-1024-n4cp1-from128-21875b89` |
| K86 | `cg169-d1536-65k-x4-128-n4cp1-4cd795a8` |
| K87 | `cg169-d1536-65k-x4-512-growing-n4cp4-6c1067e3` |
| K88 | `cg169-d1536-65k-x4-512-n4cp4-3b448820` |
| K89 | `cg169-d1536-65k-x8-1024-direct4k-growing-n4cp4-6b7ba32f` |
| K90 | `cg169-d1536-65k-x8-768-direct4k-growing-n4cp4-8bb8a118` |
| K91 | `cg169-d2048-16k-x1-256-gb200-4b5203ca` |
| K92 | `cg169-d2048-16k-x16-2048-growing-gb200-990270aa` |
| K93 | `cg169-d2048-16k-x16-256-gb200-e20d4b0d` |
| K94 | `cg169-d2048-16k-x4-2048-gb200-486cb765` |
| K95 | `cg169-d2048-262k-x16-128-direct65-inherit-gb200-c0005085` |
| K96 | `cg169-d2048-262k-x16-128-s224884-inherit-gb200-from32-74b57db0` |
| K97 | `cg169-d2048-262k-x16-256-s224884-inherit-lr0p25-gb200-b135d21a` |
| K98 | `cg169-d2048-262k-x16-32-s224884-growing-gb200-869f8c8e` |
| K99 | `cg169-d2048-262k-x16-32-s224884-inherit-gb200-e06c562e` |
| K100 | `cg169-d2048-262k-x4-32-s224884-gb200-cd10bd4f` |
| K101 | `cg169-d2048-65k-x16-2048-direct4k-growing-gb200-b696bd7f` |
| K102 | `cg169-d2048-65k-x16-2048-direct4k-growing-gb200-cool192-from1850-b7c950f1` |
| K103 | `cg169-d2048-65k-x16-2048-p2048-growing-gb200-from512-6cf90148` |
| K104 | `cg169-d2048-65k-x16-4096-direct4k-growing-gb200-from2048-8d8ebbf4` |
| K105 | `cg169-d2048-65k-x16-512-p2048-gb200-13e81c70` |
| K106 | `cg169-d2048-65k-x16-512-p2048-growing-gb200-629d81bb` |
| K107 | `cg169-d2048-65k-x16-6144-direct4k-growing-gb200-from4096-d3b77102` |
| K108 | `cg169-d2048-65k-x4-128-p2048-lr0p31648-gb200-e1b29a07` |
| K109 | `cg169-d2048-65k-x4-2048-direct4k-growing-gb200-a8f693b2` |
| K110 | `cg169-d2048-65k-x4-2048-p2048-gb200-from512-76afebe7` |
| K111 | `cg169-d2048-65k-x4-512-p2048-gb200-3a5e25c1` |
| K112 | `cg169-d2048-65k-x4-512-p2048-growing-gb200-bfcdf408` |
| K113 | `cg169-d2048-65k-x8-2048-direct4k-growing-gb200-8008b133` |
| K114 | `cg169-d512-16k-x1-256-f6559370` |
| K115 | `cg169-d512-16k-x16-256-distant16-3da4ce0c` |
| K116 | `cg169-d512-16k-x16-256-distant4-81f5ab19` |
| K117 | `cg169-d512-16k-x16-256-f49dfb37` |
| K118 | `cg169-d512-16k-x16-256-growing-20bde503` |
| K119 | `cg169-d512-16k-x16-256-growing-54b8d883` |
| K120 | `cg169-d512-16k-x16-256-lr2-31bbe88a` |
| K121 | `cg169-d512-16k-x16-256-replay0p02-3697b212` |
| K122 | `cg169-d512-16k-x4-1153-from256-4824810c` |
| K123 | `cg169-d512-16k-x4-256-50ec29f7` |
| K124 | `cg169-d512-16k-x4-256-951ae02a` |
| K125 | `cg169-d512-16k-x4-256-growing-e2ea021b` |
| K126 | `cg169-d512-16k-x4-256-growing-e47430a8` |
| K127 | `cg169-d512-16k-x4-256-growing-lr0p75-aa6905db` |
| K128 | `cg169-d512-16k-x64-256-9bdbc3d5` |
| K129 | `cg169-d512-262k-x16-33-growing-73bb272f` |
| K130 | `cg169-d512-262k-x4-33-2ebd5969` |
| K131 | `cg169-d512-65k-x1-128-de778bdb` |
| K132 | `cg169-d512-65k-x16-128-0f9db6a4` |
| K133 | `cg169-d512-65k-x16-128-growing-98f75f67` |
| K134 | `cg169-d512-65k-x4-128-54fd1d59` |
| K135 | `cg169-d512-65k-x4-184-p1153-a5c2447e` |
| K136 | `cg169-d512-65k-x4-184-p1153-growing-ed0cdeae` |
| K137 | `cg169-d512-65k-x64-128-98bff48f` |
| K138 | `cg169-d768-16k-x1-256-f6559370` |
| K139 | `cg169-d768-16k-x16-256-f49dfb37` |
| K140 | `cg169-d768-16k-x16-256-growing-20bde503` |
| K141 | `cg169-d768-16k-x4-256-951ae02a` |
| K142 | `cg169-d768-16k-x4-256-growing-e47430a8` |
| K143 | `cg169-d768-262k-x16-32-matched65u32-inherit-3c4539a5` |
| K144 | `cg169-d768-262k-x16-64-direct65-inherit-chunks65k-9506cf60` |
| K145 | `cg169-d768-262k-x16-8-fraction65u8-inherit-bab1a6fd` |
| K146 | `cg169-d768-262k-x16-8-fraction65u8-inherit-chunks65k-eaa9a373` |
| K147 | `cg169-d768-262k-x16-95-direct65-inherit-f5196a23` |
| K148 | `cg169-d768-262k-x16-95-growing-0beff900` |
| K149 | `cg169-d768-262k-x4-95-73a1bcf6` |
| K150 | `cg169-d768-65k-x1-128-de778bdb` |
| K151 | `cg169-d768-65k-x1-384-from128-77837f35` |
| K152 | `cg169-d768-65k-x16-128-direct4k-growing-cap1p35-8116130b` |
| K153 | `cg169-d768-65k-x16-128-direct4k-growing-cap1p5-e0c21905` |
| K154 | `cg169-d768-65k-x16-128-direct4k-growing-choicerestricted-0780f186` |
| K155 | `cg169-d768-65k-x16-128-direct4k-growing-choiceunrestricted-e2edaee2` |
| K156 | `cg169-d768-65k-x16-128-direct4k-growing-cool16-from64-1f69d044` |
| K157 | `cg169-d768-65k-x16-128-direct4k-growing-distilladaptive-20e2160e` |
| K158 | `cg169-d768-65k-x16-128-direct4k-growing-distillce-cdd66793` |
| K159 | `cg169-d768-65k-x16-128-direct4k-growing-distillconstant-a2c14c33` |
| K160 | `cg169-d768-65k-x16-128-direct4k-growing-frozenqb-9a2b82ff` |
| K161 | `cg169-d768-65k-x16-128-direct4k-growing-gattn0p5-8491d2ae` |
| K162 | `cg169-d768-65k-x16-128-direct4k-growing-gattn2-d3246fa6` |
| K163 | `cg169-d768-65k-x16-128-direct4k-growing-gattn4-064fdf3e` |
| K164 | `cg169-d768-65k-x16-128-direct4k-growing-hgradaligned-c5306fcc` |
| K165 | `cg169-d768-65k-x16-128-direct4k-growing-hgradrotated-95db044c` |
| K166 | `cg169-d768-65k-x16-128-direct4k-growing-qgate0p1-96f01e9b` |
| K167 | `cg169-d768-65k-x16-128-direct4k-growing-qgatem0p1-8c36539e` |
| K168 | `cg169-d768-65k-x16-128-direct4k-growing-relabelswap-e688949b` |
| K169 | `cg169-d768-65k-x16-128-direct4k-growing-relabelweight-75a69cd1` |
| K170 | `cg169-d768-65k-x16-128-growing-98f75f67` |
| K171 | `cg169-d768-65k-x16-128-growing-intact-08130c98` |
| K172 | `cg169-d768-65k-x16-128-growing-natural-3f0d7bcc` |
| K173 | `cg169-d768-65k-x16-128-growing-row-9012cd0f` |
| K174 | `cg169-d768-65k-x16-256-direct4k-anchored-fff6175f` |
| K175 | `cg169-d768-65k-x16-256-direct4k-growing-5c9011ed` |
| K176 | `cg169-d768-65k-x16-256-direct4k-growing-7bdfe500` |
| K177 | `cg169-d768-65k-x16-256-direct4k-growing-adam0p25-1a63a3ba` |
| K178 | `cg169-d768-65k-x16-256-direct4k-growing-bank0p25-8091303d` |
| K179 | `cg169-d768-65k-x16-256-direct4k-growing-bank0p25-adam0p25-9bca3e0c` |
| K180 | `cg169-d768-65k-x16-256-direct4k-growing-gattn2-from128-7e564366` |
| K181 | `cg169-d768-65k-x16-256-direct4k-growing-gattn4-from128-675b5ed0` |
| K182 | `cg169-d768-65k-x16-256-direct4k-growing-long-first-from128-0cd9a842` |
| K183 | `cg169-d768-65k-x16-256-direct4k-growing-lr0p25-28c3d59c` |
| K184 | `cg169-d768-65k-x16-256-direct4k-growing-short-first-from128-2ce41459` |
| K185 | `cg169-d768-65k-x16-298-direct4k-growing-matched-from256-618769e6` |
| K186 | `cg169-d768-65k-x16-384-76c8b9cb` |
| K187 | `cg169-d768-65k-x16-384-growing-from128-adf862dd` |
| K188 | `cg169-d768-65k-x16-422-direct4k-growing-matched-from256-4b70e260` |
| K189 | `cg169-d768-65k-x16-512-p256-growing-069beaa2` |
| K190 | `cg169-d768-65k-x16-534-from384-6a03547f` |
| K191 | `cg169-d768-65k-x16-534-growing-from384-4186e0ed` |
| K192 | `cg169-d768-65k-x16-640-p128-growing-f819934c` |
| K193 | `cg169-d768-65k-x16-768-direct4k-growing-cool64-from512-177bf895` |
| K194 | `cg169-d768-65k-x16-768-direct4k-growing-f72c2318` |
| K195 | `cg169-d768-65k-x16-83-direct262u32-growing-622265fb` |
| K196 | `cg169-d768-65k-x32-256-direct4k-growing-fc77569f` |
| K197 | `cg169-d768-65k-x4-128-54fd1d59` |
| K198 | `cg169-d768-65k-x4-128-early-8e15024e` |
| K199 | `cg169-d768-65k-x4-128-growing-d1f511ff` |
| K200 | `cg169-d768-65k-x4-128-growing-pool262144-16679cbc` |
| K201 | `cg169-d768-65k-x4-128-growing-prefix4-86555cc4` |
| K202 | `cg169-d768-65k-x4-128-growing-row-6c5eb72b` |
| K203 | `cg169-d768-65k-x4-128-growing-tail3-f2831894` |
| K204 | `cg169-d768-65k-x4-256-direct4k-growing-51b941fa` |
| K205 | `cg169-d768-65k-x4-384-bd2fc568` |
| K206 | `cg169-d768-65k-x4-384-from128-82189c0f` |
| K207 | `cg169-d768-65k-x4-384-growing-7e3fe02f` |
| K208 | `cg169-d768-65k-x4-384-growing-from128-5e1ee3ab` |
| K209 | `cg169-d768-65k-x4-512-p256-3971053a` |
| K210 | `cg169-d768-65k-x4-534-from384-91165031` |
| K211 | `cg169-d768-65k-x4-534-growing-from384-59d2cffa` |
| K212 | `cg169-d768-65k-x4-768-direct4k-ea09aa31` |
| K213 | `cg169-d768-65k-x8-256-direct4k-growing-56414960` |
| K214 | `cg169-d768-65k-x8-256-direct4k-growing-a67c0350` |
| K215 | `cg169-d768-65k-x8-256-direct4k-growing-d08783fd` |
| K216 | `mochiko-d1024-ctx4k` |

## Training attempts

| Job | Snapshot | Profile | Workers | Size | Flags | Artifact | State |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cg169-tr1024-16-x1-a | train2 | R06 | 4×8 H100, CP1 | d1024 | F121 | K01 | succeeded |
| cg169-tr1024-16-x16-a | train2 | R06 | 4×8 H100, CP1 | d1024 | F126 | K02 | succeeded |
| cg169-tr1024-16-x16-grow-a | train7 | R06 | 4×8 H100, CP1 | d1024 | F129 | K03 | succeeded |
| cg169-tr1024-16-x4-a | train7 | R06 | 4×8 H100, CP1 | d1024 | F135 | K04 | succeeded |
| cg169-tr1024-262-x16-direct65-chunks65k-to64-a | train55 | R06 | 2×8 H100, CP8 | d1024 | F155 | K10 | succeeded |
| cg169-tr1024-262-x16-direct65-inherit-focus-a | train70 | R06 | 2×8 H100, CP8 | d1024 | F161 | K12 | succeeded |
| cg169-tr1024-262-x16-direct65-inherit-half-a | train70 | R06 | 2×8 H100, CP8 | d1024 | F160 | K11 | succeeded |
| cg169-tr1024-262-x16-direct65-inherit-pool262144-a | train64 | R04 | 2×8 H100, CP8 | d1024 | F159 | K13 | succeeded |
| cg169-tr1024-262-x16-direct65-inherit-to254-a | train53 | R06 | 2×8 H100, CP8 | d1024 | F144 | K07 | succeeded |
| cg169-tr1024-262-x16-fraction65u22-inherit-a | train75 | R03 | 2×8 H100, CP8 | d1024 | F657 | K06 | succeeded |
| cg169-tr1024-262-x16-fraction65u22-inherit-cut-a | train78 | R03 | 2×8 H100, CP8 | d1024 | F658 | K05 | succeeded |
| cg169-tr1024-262-x16-grow-lr4-to64-a | train27 | R06 | 2×8 H100, CP8 | d1024 | F156 | K14 | succeeded |
| cg169-tr1024-262-x16-grow-to254-a | train27 | R06 | 2×8 H100, CP8 | d1024 | F145 | K08 | succeeded |
| cg169-tr1024-262-x16-matched65u32-inherit-a | train61 | R03 | 2×8 H100, CP8 | d1024 | F148 | K09 | succeeded |
| cg169-tr1024-262-x4-to254-a | train27 | R06 | 2×8 H100, CP8 | d1024 | F146 | K15 | succeeded |
| cg169-tr1024-65-x1-a | train4 | R06 | 1×8 H100, CP1 | d1024 | F191 | K17 | succeeded |
| cg169-tr1024-65-x1-to1024-a | train8 | R14 | 1×8 H100, CP1 | d1024 | F179 | K16 | succeeded |
| cg169-tr1024-65-x16-anchored-direct-odds-a | train52 | R03 | 1×8 H100, CP1 | d1024 | F261 | K37 | succeeded |
| cg169-tr1024-65-x16-cool32-direct-a | train46 | R06 | 1×8 H100, CP1 | d1024 | F302 | K34 | succeeded |
| cg169-tr1024-65-x16-cool64-direct-a | train45 | R06 | 1×8 H100, CP1 | d1024 | F303 | K46 | succeeded |
| cg169-tr1024-65-x16-grow-a | train4 | R06 | 1×8 H100, CP1 | d1024 | F193 | K30 | succeeded |
| cg169-tr1024-65-x16-grow-direct-cap1p15-n2cp1-to128-b | train34 | R10 | 2×8 H100, CP1 | d1024 | F189 | K27 | succeeded |
| cg169-tr1024-65-x16-grow-direct-cap1p35-n2cp1-to128-a | train32 | R06 | 2×8 H100, CP1 | d1024 | F204 | – | killed |
| cg169-tr1024-65-x16-grow-direct-cap1p35-n2cp1-to128-b | train34 | R10 | 2×8 H100, CP1 | d1024 | F190 | K22 | succeeded |
| cg169-tr1024-65-x16-grow-direct-cap1p35-to128-a | train32 | R06 | 1×8 H100, CP1 | d1024 | F203 | – | failed |
| cg169-tr1024-65-x16-grow-direct-frozenqb-to128-a | train29 | R06 | 1×8 H100, CP1 | d1024 | F216 | K23 | succeeded |
| cg169-tr1024-65-x16-grow-direct-gattn2-to128-a | train35 | R06 | 1×8 H100, CP1 | d1024 | F207 | K24 | succeeded |
| cg169-tr1024-65-x16-grow-direct-gattn4-to128-a | train35 | R06 | 1×8 H100, CP1 | d1024 | F208 | K25 | succeeded |
| cg169-tr1024-65-x16-grow-direct-kv-to128-a | train33 | R06 | 1×8 H100, CP1 | d1024 | F202 | K26 | succeeded |
| cg169-tr1024-65-x16-grow-direct-kv-to512-a | train33 | R06 | 1×8 H100, CP1 | d1024 | F276 | K40 | succeeded |
| cg169-tr1024-65-x16-grow-direct-relabelswap-to128-a | train38 | R06 | 1×8 H100, CP1 | d1024 | F213 | K28 | succeeded |
| cg169-tr1024-65-x16-grow-direct-relabelweight-to128-a | train38 | R06 | 1×8 H100, CP1 | d1024 | F215 | K29 | succeeded |
| cg169-tr1024-65-x16-grow-direct-s65537-a | train49 | R03 | 1×8 H100, CP1 | d1024 | F262 | K39 | succeeded |
| cg169-tr1024-65-x16-grow-direct-s65538-a | train49 | R03 | 1×8 H100, CP1 | d1024 | F263 | K38 | succeeded |
| cg169-tr1024-65-x16-grow-direct-to1024-a | train47 | R06 | 1×8 H100, CP1 | d1024 | F173 | K19 | succeeded |
| cg169-tr1024-65-x16-grow-direct-to768-a | train23 | R06 | 1×8 H100, CP1 | d1024 | F301 | K45 | succeeded |
| cg169-tr1024-65-x16-grow-frac-a | train74 | R03 | 1×8 H100, CP1 | d1024 | F661 | K42 | succeeded |
| cg169-tr1024-65-x16-grow-long-first-u128-256-a | train50 | R03 | 1×8 H100, CP1 | d1024 | F305 | K35 | succeeded |
| cg169-tr1024-65-x16-grow-matched-a | train57 | R03 | 1×8 H100, CP1 | d1024 | F663 | K44 | succeeded |
| cg169-tr1024-65-x16-grow-p256-to512-a | train22 | R06 | 1×8 H100, CP1 | d1024 | F283 | K41 | succeeded |
| cg169-tr1024-65-x16-grow-parent128-to640-a | train26 | R06 | 1×8 H100, CP1 | d1024 | F297 | K43 | succeeded |
| cg169-tr1024-65-x16-grow-seed169-to1024-a | train17 | R06 | 1×8 H100, CP1 | d1024 | F175 | K20 | succeeded |
| cg169-tr1024-65-x16-grow-seed169-to1429-a | train22 | R06 | 1×8 H100, CP1 | d1024 | F231 | K33 | succeeded |
| cg169-tr1024-65-x16-grow-short-first-u128-256-a | train50 | R03 | 1×8 H100, CP1 | d1024 | F306 | K36 | succeeded |
| cg169-tr1024-65-x16-grow-to1024-a | train8 | R14 | 1×8 H100, CP1 | d1024 | F180 | K21 | succeeded |
| cg169-tr1024-65-x16-grow-to1429-a | train22 | R06 | 1×8 H100, CP1 | d1024 | F234 | K32 | succeeded |
| cg169-tr1024-65-x16-reverse32-a | train69 | R03 | 1×8 H100, CP1 | d1024 | F312 | K47 | succeeded |
| cg169-tr1024-65-x16-std-to1024-a | train10 | R06 | 1×8 H100, CP1 | d1024 | F174 | K18 | succeeded |
| cg169-tr1024-65-x16-to1429-a | train22 | R06 | 1×8 H100, CP1 | d1024 | F230 | K31 | succeeded |
| cg169-tr1024-65-x32-grow-direct-odds-up-a | train47 | R03 | 1×8 H100, CP1 | d1024 | F264 | K48 | succeeded |
| cg169-tr1024-65-x4-a | train7 | R06 | 1×8 H100, CP1 | d1024 | F218 | K53 | succeeded |
| cg169-tr1024-65-x4-direct-to768-a | train23 | R06 | 1×8 H100, CP1 | d1024 | F309 | K60 | succeeded |
| cg169-tr1024-65-x4-early-a | train13 | R06 | 1×8 H100, CP1 | d1024 | F220 | K54 | succeeded |
| cg169-tr1024-65-x4-early-to1024-a | train14 | R06 | 1×8 H100, CP1 | d1024 | F176 | K50 | succeeded |
| cg169-tr1024-65-x4-grow-direct-odds-a | train47 | R03 | 1×8 H100, CP1 | d1024 | F267 | K58 | succeeded |
| cg169-tr1024-65-x4-grow-to1024-a | train10 | R06 | 1×8 H100, CP1 | d1024 | F177 | K52 | succeeded |
| cg169-tr1024-65-x4-grow-to1429-a | train22 | R06 | 1×8 H100, CP1 | d1024 | F232 | K57 | succeeded |
| cg169-tr1024-65-x4-p256-to512-a | train22 | R06 | 1×8 H100, CP1 | d1024 | F289 | K59 | succeeded |
| cg169-tr1024-65-x4-seed169-to1024-a | train17 | R06 | 1×8 H100, CP1 | d1024 | F178 | K49 | succeeded |
| cg169-tr1024-65-x4-seed169-to1429-a | train22 | R06 | 1×8 H100, CP1 | d1024 | F233 | K56 | succeeded |
| cg169-tr1024-65-x4-to1024-a | train8 | R14 | 1×8 H100, CP1 | d1024 | F182 | K51 | succeeded |
| cg169-tr1024-65-x4-to1429-a | train22 | R06 | 1×8 H100, CP1 | d1024 | F235 | K55 | succeeded |
| cg169-tr1024-65-x8-grow-direct-odds-a | train47 | R03 | 1×8 H100, CP1 | d1024 | F268 | K61 | succeeded |
| cg169-tr1024-65-x8-grow-direct-s65537-a | train49 | R03 | 1×8 H100, CP1 | d1024 | F269 | K63 | succeeded |
| cg169-tr1024-65-x8-grow-direct-s65538-a | train49 | R03 | 1×8 H100, CP1 | d1024 | F270 | K62 | succeeded |
| cg169-tr1536-16-x1-a | train2 | R06 | 8×8 H100, CP1 | d1536 | F121 | – | killed |
| cg169-tr1536-16-x1-b | train2 | R10 | 8×8 H100, CP1 | d1536 | F121 | – | killed |
| cg169-tr1536-16-x1-block-a | train7 | R11 | 4×8 H100, CP1 | d1536 | F119 | K64 | succeeded |
| cg169-tr1536-16-x1-c | train6 | R10 | 4×8 H100, CP1 | d1536 | F124 | – | killed |
| cg169-tr1536-16-x1-cp4-a | train7 | R10 | 4×8 H100, CP4 | d1536 | F125 | – | killed |
| cg169-tr1536-16-x1-d | train6 | R09 | 4×8 H100, CP1 | d1536 | F124 | – | killed |
| cg169-tr1536-16-x1-gb-a | train7 | R44 | 8×4 GB200, CP1 | d1536 | F123 | – | killed |
| cg169-tr1536-16-x16-block-a | train7 | R11 | 4×8 H100, CP1 | d1536 | F120 | K65 | succeeded |
| cg169-tr1536-16-x16-gb-a | train7 | R44 | 8×4 GB200, CP1 | d1536 | F128 | – | killed |
| cg169-tr1536-262-x16-direct65-chunks65k-to128-a | train60 | R14 | 4×8 H100, CP4 | d1536 | F141 | K66 | succeeded |
| cg169-tr1536-262-x16-direct65-inherit-pool262144-a | train64 | R04 | 4×8 H100, CP4 | d1536 | F159 | K68 | succeeded |
| cg169-tr1536-262-x16-direct65-inherit-to754-a | train53 | R14 | 4×8 H100, CP4 | d1536 | F164 | K70 | succeeded |
| cg169-tr1536-262-x16-grow-to754-a | train27 | R06 | 4×8 H100, CP4 | d1536 | F163 | K71 | succeeded |
| cg169-tr1536-262-x16-matched65u32-inherit-a | train61 | R03 | 4×8 H100, CP4 | d1536 | F148 | K67 | succeeded |
| cg169-tr1536-262-x16-matched65u64-inherit-a | train61 | R03 | 4×8 H100, CP4 | d1536 | F157 | K69 | succeeded |
| cg169-tr1536-262-x16-matched65u64-inherit-cut-a | train78 | R03 | 4×8 H100, CP4 | d1536 | F158 | – | running |
| cg169-tr1536-262-x4-to754-a | train27 | R06 | 4×8 H100, CP4 | d1536 | F165 | K72 | succeeded |
| cg169-tr1536-65-x16-cool64-direct-a | train45 | R06 | 4×8 H100, CP4 | d1536 | F308 | K80 | succeeded |
| cg169-tr1536-65-x16-grow-cp2-a | train17 | R11 | 4×8 H100, CP2 | d1536 | F284 | – | killed |
| cg169-tr1536-65-x16-grow-cp4-a | train38 | R06 | 4×8 H100, CP4 | d1536 | F286 | K77 | succeeded |
| cg169-tr1536-65-x16-grow-dense-gb-a | train20 | R44 | 4×4 GB200, CP1 | d1536 | F282 | – | killed |
| cg169-tr1536-65-x16-grow-diag-gb-a | train18 | R44 | 4×4 GB200, CP1 | d1536 | F281 | – | killed |
| cg169-tr1536-65-x16-grow-direct-cp4-a | train38 | R06 | 4×8 H100, CP4 | d1536 | F307 | K79 | succeeded |
| cg169-tr1536-65-x16-grow-direct-s65537-a | train49 | R12 | 4×8 H100, CP4 | d1536 | F298 | K81 | succeeded |
| cg169-tr1536-65-x16-grow-direct-to2560-cp4-a | train47 | R13 | 4×8 H100, CP4 | d1536 | F258 | K76 | succeeded |
| cg169-tr1536-65-x16-grow-matched-a | train57 | R12 | 4×8 H100, CP4 | d1536 | F656 | K75 | succeeded |
| cg169-tr1536-65-x16-grow-n1-gb-a | train15 | R44 | 2×4 GB200, CP1 | d1536 | F279 | – | killed |
| cg169-tr1536-65-x16-grow-n2-gb-a | train15 | R44 | 4×4 GB200, CP1 | d1536 | F280 | – | killed |
| cg169-tr1536-65-x16-grow-nolt-cp1-a | train15 | R08 | 4×8 H100, CP1 | d1536 | F183 | – | killed |
| cg169-tr1536-65-x16-grow-serial-cp1-b | train15 | R43 | 4×8 H100, CP1 | d1536 | F185 | – | killed |
| cg169-tr1536-65-x16-grow-serial-cp1-c | train15 | R07 | 4×8 H100, CP1 | d1536 | F184 | – | killed |
| cg169-tr1536-65-x16-grow-serial-cp1-n1-a | train15 | R07 | 1×8 H100, CP1 | d1536 | F186 | – | killed |
| cg169-tr1536-65-x16-grow-sync-cp1-a | train15 | R11 | 4×8 H100, CP1 | d1536 | F187 | – | killed |
| cg169-tr1536-65-x16-reverse32-a | train69 | R03 | 4×8 H100, CP4 | d1536 | F310 | K82 | succeeded |
| cg169-tr1536-65-x16-std-cp1-a | train15 | R11 | 4×8 H100, CP1 | d1536 | F217 | K74 | succeeded |
| cg169-tr1536-65-x16-std-cp4-a | train38 | R06 | 4×8 H100, CP4 | d1536 | F285 | K78 | succeeded |
| cg169-tr1536-65-x16-to1024-sync-cp1-a | train15 | R11 | 4×8 H100, CP1 | d1536 | F181 | K73 | succeeded |
| cg169-tr1536-65-x32-grow-direct-odds-up-a | train47 | R12 | 4×8 H100, CP4 | d1536 | F169 | K83 | succeeded |
| cg169-tr1536-65-x4-block-a | train7 | R11 | 4×8 H100, CP4 | d1536 | F218 | – | killed |
| cg169-tr1536-65-x4-cp1-a | train13 | R11 | 4×8 H100, CP1 | d1536 | F228 | – | killed |
| cg169-tr1536-65-x4-grow-cp4-a | train38 | R06 | 4×8 H100, CP4 | d1536 | F291 | K87 | succeeded |
| cg169-tr1536-65-x4-grow-direct-odds-a | train47 | R12 | 4×8 H100, CP4 | d1536 | F170 | K84 | succeeded |
| cg169-tr1536-65-x4-std-cp4-a | train38 | R06 | 4×8 H100, CP4 | d1536 | F290 | K88 | succeeded |
| cg169-tr1536-65-x4-sync-cp1-a | train15 | R11 | 4×8 H100, CP1 | d1536 | F188 | K86 | succeeded |
| cg169-tr1536-65-x4-to1024-sync-cp1-a | train15 | R11 | 4×8 H100, CP1 | d1536 | F172 | K85 | succeeded |
| cg169-tr1536-65-x8-grow-direct-odds-a | train47 | R12 | 4×8 H100, CP4 | d1536 | F171 | K89 | succeeded |
| cg169-tr1536-65-x8-grow-direct-s65537-a | train49 | R12 | 4×8 H100, CP4 | d1536 | F299 | K90 | succeeded |
| cg169-tr1536-65-x8-grow-direct-s65538-a | train49 | R12 | 4×8 H100, CP4 | d1536 | F300 | – | running |
| cg169-tr2048-16-x1-gb-a | train7 | R44 | 16×4 GB200, CP1 | d2048 | F122 | K91 | succeeded |
| cg169-tr2048-16-x16-gb-a | train7 | R44 | 16×4 GB200, CP1 | d2048 | F127 | K93 | succeeded |
| cg169-tr2048-16-x16-grow-to2048-gb-a | train8 | R45 | 16×4 GB200, CP1 | d2048 | F117 | K92 | succeeded |
| cg169-tr2048-16-x4-to2048-gb-a | train8 | R45 | 16×4 GB200, CP1 | d2048 | F118 | K94 | succeeded |
| cg169-tr2048-262-x16-direct65-inherit-to128-gb-a | train53 | R46 | 16×4 GB200, CP4 | d2048 | F143 | K95 | succeeded |
| cg169-tr2048-262-x16-growing-to32-gb-a | train28 | R44 | 16×4 GB200, CP4 | d2048 | F149 | K98 | succeeded |
| cg169-tr2048-262-x16-inherit-quarter-to256-gb-a | train28 | R44 | 16×4 GB200, CP4 | d2048 | F147 | K97 | succeeded |
| cg169-tr2048-262-x16-inherit-to128-gb-a | train28 | R44 | 16×4 GB200, CP4 | d2048 | F142 | K96 | succeeded |
| cg169-tr2048-262-x16-inherit-to32-gb-a | train28 | R44 | 16×4 GB200, CP4 | d2048 | F150 | K99 | succeeded |
| cg169-tr2048-262-x4-standard-to32-gb-a | train28 | R44 | 16×4 GB200, CP4 | d2048 | F151 | K100 | succeeded |
| cg169-tr2048-65-x16-cool192-direct-gb-a | train45 | R44 | 16×4 GB200, CP1 | d2048 | F241 | K102 | succeeded |
| cg169-tr2048-65-x16-grow-direct-to2048-gb-a | train26 | R44 | 16×4 GB200, CP1 | d2048 | F240 | K101 | succeeded |
| cg169-tr2048-65-x16-grow-direct-to4096-gb-a | train26 | R44 | 16×4 GB200, CP1 | d2048 | F275 | K104 | succeeded |
| cg169-tr2048-65-x16-grow-direct-to6144-gb-a | train47 | R44 | 16×4 GB200, CP1 | d2048 | F296 | K107 | succeeded |
| cg169-tr2048-65-x16-grow-matched-gb-a | train57 | R46 | 16×4 GB200, CP1 | d2048 | F259 | – | running |
| cg169-tr2048-65-x16-grow-to2048-gb-a | train10 | R44 | 16×4 GB200, CP1 | d2048 | F242 | K103 | succeeded |
| cg169-tr2048-65-x16-grow-to512-gb-a | train10 | R44 | 16×4 GB200, CP1 | d2048 | F278 | K106 | succeeded |
| cg169-tr2048-65-x16-to512-gb-a | train10 | R44 | 16×4 GB200, CP1 | d2048 | F277 | K105 | succeeded |
| cg169-tr2048-65-x4-grow-direct-gb-odds-a | train47 | R46 | 16×4 GB200, CP1 | d2048 | F238 | K109 | succeeded |
| cg169-tr2048-65-x4-grow-to512-gb-a | train10 | R44 | 16×4 GB200, CP1 | d2048 | F288 | K112 | succeeded |
| cg169-tr2048-65-x4-lr316-gb-a | train10 | R44 | 16×4 GB200, CP1 | d2048 | F219 | K108 | succeeded |
| cg169-tr2048-65-x4-to2048-gb-a | train10 | R44 | 16×4 GB200, CP1 | d2048 | F243 | K110 | succeeded |
| cg169-tr2048-65-x4-to512-gb-a | train10 | R44 | 16×4 GB200, CP1 | d2048 | F287 | K111 | succeeded |
| cg169-tr2048-65-x8-grow-direct-gb-odds-a | train47 | R44 | 16×4 GB200, CP1 | d2048 | F239 | K113 | succeeded |
| cg169-tr512-16-x1-a | train2 | R06 | 1×8 H100, CP1 | d512 | F121 | K114 | succeeded |
| cg169-tr512-16-x16-a | train2 | R06 | 1×8 H100, CP1 | d512 | F126 | K117 | succeeded |
| cg169-tr512-16-x16-agent-a | train7 | R06 | 1×8 H100, CP1 | d512 | F130 | K119 | succeeded |
| cg169-tr512-16-x16-dist16-a | train5 | R06 | 1×8 H100, CP1 | d512 | F131 | K115 | succeeded |
| cg169-tr512-16-x16-dist4-a | train5 | R06 | 1×8 H100, CP1 | d512 | F132 | K116 | succeeded |
| cg169-tr512-16-x16-grow-a | train4 | R06 | 1×8 H100, CP1 | d512 | F129 | K118 | succeeded |
| cg169-tr512-16-x16-lr2-a | train10 | R06 | 1×8 H100, CP1 | d512 | F133 | K120 | succeeded |
| cg169-tr512-16-x16-replay-a | train11 | R06 | 1×8 H100, CP1 | d512 | F134 | K121 | succeeded |
| cg169-tr512-16-x4-a | train4 | R06 | 1×8 H100, CP1 | d512 | F135 | K124 | succeeded |
| cg169-tr512-16-x4-grow-a | train17 | R06 | 1×8 H100, CP1 | d512 | F136 | K126 | succeeded |
| cg169-tr512-16-x4-grow-lr75-s169-a | train17 | R06 | 1×8 H100, CP1 | d512 | F137 | – | failed |
| cg169-tr512-16-x4-grow-s169-a | train17 | R06 | 1×8 H100, CP1 | d512 | F139 | K125 | succeeded |
| cg169-tr512-16-x4-std-s169-a | train17 | R06 | 1×8 H100, CP1 | d512 | F138 | K123 | succeeded |
| cg169-tr512-16-x4-to1153-a | train13 | R06 | 1×8 H100, CP1 | d512 | F116 | K122 | succeeded |
| cg169-tr512-16-x64-a | train4 | R06 | 1×8 H100, CP1 | d512 | F140 | K128 | succeeded |
| cg169-tr512-262-x16-grow-to33-a | train27 | R06 | 1×8 H100, CP4 | d512 | F152 | K129 | succeeded |
| cg169-tr512-262-x4-to33-a | train27 | R06 | 1×8 H100, CP4 | d512 | F153 | K130 | succeeded |
| cg169-tr512-65-x1-a | train2 | R06 | 1×8 H100, CP1 | d512 | F191 | K131 | succeeded |
| cg169-tr512-65-x16-a | train2 | R06 | 1×8 H100, CP1 | d512 | F192 | K132 | succeeded |
| cg169-tr512-65-x16-grow-a | train4 | R06 | 1×8 H100, CP1 | d512 | F193 | K133 | succeeded |
| cg169-tr512-65-x4-a | train4 | R06 | 1×8 H100, CP1 | d512 | F218 | K134 | succeeded |
| cg169-tr512-65-x4-full-a | train14 | R06 | 1×8 H100, CP1 | d512 | F236 | K135 | succeeded |
| cg169-tr512-65-x4-grow-full-a | train14 | R06 | 1×8 H100, CP1 | d512 | F237 | K136 | succeeded |
| cg169-tr512-65-x64-a | train4 | R06 | 1×8 H100, CP1 | d512 | F229 | K137 | succeeded |
| cg169-tr512-base-a | train1 | R02 | 1×8 H100, CP1 | d512 | F655 | – | failed |
| cg169-tr768-16-x1-a | train2 | R06 | 2×8 H100, CP1 | d768 | F121 | K138 | succeeded |
| cg169-tr768-16-x16-a | train2 | R06 | 2×8 H100, CP1 | d768 | F126 | K139 | succeeded |
| cg169-tr768-16-x16-grow-a | train7 | R06 | 2×8 H100, CP1 | d768 | F129 | K140 | succeeded |
| cg169-tr768-16-x4-a | train7 | R06 | 2×8 H100, CP1 | d768 | F135 | K141 | succeeded |
| cg169-tr768-16-x4-grow-a | train17 | R06 | 2×8 H100, CP1 | d768 | F136 | K142 | succeeded |
| cg169-tr768-262-x16-direct65-chunks65k-to64-a | train55 | R06 | 2×8 H100, CP8 | d768 | F154 | K144 | succeeded |
| cg169-tr768-262-x16-direct65-inherit-to95-a | train53 | R06 | 2×8 H100, CP8 | d768 | F166 | K147 | succeeded |
| cg169-tr768-262-x16-fraction65u8-inherit-a | train75 | R03 | 2×8 H100, CP8 | d768 | F659 | K145 | succeeded |
| cg169-tr768-262-x16-fraction65u8-inherit-cut-a | train78 | R03 | 2×8 H100, CP8 | d768 | F660 | K146 | succeeded |
| cg169-tr768-262-x16-grow-to95-a | train27 | R06 | 2×8 H100, CP8 | d768 | F167 | K148 | succeeded |
| cg169-tr768-262-x16-matched65u32-inherit-a | train61 | R03 | 2×8 H100, CP8 | d768 | F148 | K143 | succeeded |
| cg169-tr768-262-x4-to95-a | train27 | R06 | 2×8 H100, CP8 | d768 | F168 | K149 | succeeded |
| cg169-tr768-65-x1-a | train4 | R06 | 1×8 H100, CP1 | d768 | F191 | K150 | succeeded |
| cg169-tr768-65-x1-to384-a | train8 | R06 | 1×8 H100, CP1 | d768 | F271 | K151 | succeeded |
| cg169-tr768-65-x16-anchored-direct-odds-a | train52 | R03 | 1×8 H100, CP1 | d768 | F244 | K174 | succeeded |
| cg169-tr768-65-x16-choicerestricted-a | train48 | R05 | 1×8 H100, CP1 | d768 | F197 | K154 | succeeded |
| cg169-tr768-65-x16-choiceunrestricted-a | train48 | R05 | 1×8 H100, CP1 | d768 | F198 | K155 | succeeded |
| cg169-tr768-65-x16-cool16-direct-a | train46 | R06 | 1×8 H100, CP1 | d768 | F304 | K156 | succeeded |
| cg169-tr768-65-x16-cool64-direct-a | train45 | R06 | 1×8 H100, CP1 | d768 | F303 | K193 | succeeded |
| cg169-tr768-65-x16-grow-a | train4 | R06 | 1×8 H100, CP1 | d768 | F193 | K170 | succeeded |
| cg169-tr768-65-x16-grow-direct-adam-to256-a | train25 | R06 | 1×8 H100, CP1 | d768 | F245 | K177 | succeeded |
| cg169-tr768-65-x16-grow-direct-all-to256-a | train25 | R06 | 1×8 H100, CP1 | d768 | F252 | K183 | succeeded |
| cg169-tr768-65-x16-grow-direct-bank-to256-a | train25 | R06 | 1×8 H100, CP1 | d768 | F248 | K178 | succeeded |
| cg169-tr768-65-x16-grow-direct-both-to256-a | train25 | R06 | 1×8 H100, CP1 | d768 | F249 | K179 | succeeded |
| cg169-tr768-65-x16-grow-direct-cap1p35-to128-a | train32 | R06 | 1×8 H100, CP1 | d768 | F203 | K152 | succeeded |
| cg169-tr768-65-x16-grow-direct-cap1p5-to128-a | train32 | R06 | 1×8 H100, CP1 | d768 | F205 | K153 | succeeded |
| cg169-tr768-65-x16-grow-direct-dadaptive-to128-a | train30 | R06 | 1×8 H100, CP1 | d768 | F199 | K157 | succeeded |
| cg169-tr768-65-x16-grow-direct-dce-to128-a | train30 | R06 | 1×8 H100, CP1 | d768 | F200 | K158 | succeeded |
| cg169-tr768-65-x16-grow-direct-dconstant-to128-a | train31 | R06 | 1×8 H100, CP1 | d768 | F201 | K159 | succeeded |
| cg169-tr768-65-x16-grow-direct-frozenqb-to128-a | train29 | R06 | 1×8 H100, CP1 | d768 | F216 | K160 | succeeded |
| cg169-tr768-65-x16-grow-direct-gattn0p5-to128-a | train35 | R06 | 1×8 H100, CP1 | d768 | F206 | K161 | succeeded |
| cg169-tr768-65-x16-grow-direct-gattn2-to128-a | train35 | R06 | 1×8 H100, CP1 | d768 | F207 | K162 | succeeded |
| cg169-tr768-65-x16-grow-direct-gattn2-to256-a | train35 | R06 | 1×8 H100, CP1 | d768 | F250 | K180 | succeeded |
| cg169-tr768-65-x16-grow-direct-gattn4-to128-a | train35 | R06 | 1×8 H100, CP1 | d768 | F208 | K163 | succeeded |
| cg169-tr768-65-x16-grow-direct-gattn4-to256-a | train35 | R06 | 1×8 H100, CP1 | d768 | F251 | K181 | succeeded |
| cg169-tr768-65-x16-grow-direct-hgradaligned-to128-a | train39 | R06 | 1×8 H100, CP1 | d768 | F209 | K164 | succeeded |
| cg169-tr768-65-x16-grow-direct-hgradrotated-to128-a | train39 | R06 | 1×8 H100, CP1 | d768 | F210 | K165 | succeeded |
| cg169-tr768-65-x16-grow-direct-qgate0p1-to128-a | train37 | R06 | 1×8 H100, CP1 | d768 | F212 | K166 | succeeded |
| cg169-tr768-65-x16-grow-direct-qgatem0p1-to128-a | train37 | R06 | 1×8 H100, CP1 | d768 | F211 | K167 | succeeded |
| cg169-tr768-65-x16-grow-direct-relabelswap-to128-a | train38 | R06 | 1×8 H100, CP1 | d768 | F213 | K168 | succeeded |
| cg169-tr768-65-x16-grow-direct-relabelweight-to128-a | train38 | R06 | 1×8 H100, CP1 | d768 | F215 | K169 | succeeded |
| cg169-tr768-65-x16-grow-direct-s65537-a | train49 | R03 | 1×8 H100, CP1 | d768 | F246 | K175 | succeeded |
| cg169-tr768-65-x16-grow-direct-s65538-a | train49 | R03 | 1×8 H100, CP1 | d768 | F247 | K176 | succeeded |
| cg169-tr768-65-x16-grow-direct-to768-a | train23 | R06 | 1×8 H100, CP1 | d768 | F301 | K194 | succeeded |
| cg169-tr768-65-x16-grow-frac-a | train74 | R03 | 1×8 H100, CP1 | d768 | F664 | K185 | succeeded |
| cg169-tr768-65-x16-grow-intact-u128-a | intact4 | R06 | 1×8 H100, CP1 | d768 | F195 | K171 | succeeded |
| cg169-tr768-65-x16-grow-long-first-u128-256-a | train50 | R03 | 1×8 H100, CP1 | d768 | F305 | K182 | succeeded |
| cg169-tr768-65-x16-grow-matched-a | train57 | R03 | 1×8 H100, CP1 | d768 | F662 | K188 | succeeded |
| cg169-tr768-65-x16-grow-natural-u128-a | intact4 | R06 | 1×8 H100, CP1 | d768 | F196 | K172 | succeeded |
| cg169-tr768-65-x16-grow-p256-to512-a | train22 | R06 | 1×8 H100, CP1 | d768 | F283 | K189 | succeeded |
| cg169-tr768-65-x16-grow-parent128-to640-a | train26 | R06 | 1×8 H100, CP1 | d768 | F297 | K192 | succeeded |
| cg169-tr768-65-x16-grow-row-a | train21 | R06 | 1×8 H100, CP1 | d768 | F194 | K173 | succeeded |
| cg169-tr768-65-x16-grow-short-first-u128-256-a | train50 | R03 | 1×8 H100, CP1 | d768 | F306 | K184 | succeeded |
| cg169-tr768-65-x16-grow-to384-a | train8 | R06 | 1×8 H100, CP1 | d768 | F272 | K187 | succeeded |
| cg169-tr768-65-x16-grow-to534-a | train22 | R06 | 1×8 H100, CP1 | d768 | F293 | K191 | succeeded |
| cg169-tr768-65-x16-reverse32-a | train69 | R03 | 1×8 H100, CP1 | d768 | F311 | K195 | succeeded |
| cg169-tr768-65-x16-to384-a | train10 | R06 | 1×8 H100, CP1 | d768 | F260 | K186 | succeeded |
| cg169-tr768-65-x16-to534-a | train22 | R06 | 1×8 H100, CP1 | d768 | F292 | K190 | succeeded |
| cg169-tr768-65-x32-grow-direct-odds-up-a | train47 | R03 | 1×8 H100, CP1 | d768 | F253 | K196 | succeeded |
| cg169-tr768-65-x4-a | train7 | R06 | 1×8 H100, CP1 | d768 | F218 | K197 | succeeded |
| cg169-tr768-65-x4-direct-to768-a | train23 | R06 | 1×8 H100, CP1 | d768 | F309 | K212 | succeeded |
| cg169-tr768-65-x4-early-a | train13 | R06 | 1×8 H100, CP1 | d768 | F220 | K198 | succeeded |
| cg169-tr768-65-x4-grow-a | train7 | R06 | 1×8 H100, CP1 | d768 | F221 | K199 | succeeded |
| cg169-tr768-65-x4-grow-direct-odds-a | train47 | R03 | 1×8 H100, CP1 | d768 | F254 | K204 | succeeded |
| cg169-tr768-65-x4-grow-pool262144-a | train16 | R06 | 1×8 H100, CP1 | d768 | F223 | K200 | succeeded |
| cg169-tr768-65-x4-grow-prefix4-a | train24 | R06 | 1×8 H100, CP1 | d768 | F224 | K201 | succeeded |
| cg169-tr768-65-x4-grow-row-a | train21 | R06 | 1×8 H100, CP1 | d768 | F222 | K202 | succeeded |
| cg169-tr768-65-x4-grow-seed169-a | train12 | R06 | 1×8 H100, CP1 | d768 | F266 | K207 | succeeded |
| cg169-tr768-65-x4-grow-tail3-a | train12 | R06 | 1×8 H100, CP1 | d768 | F226 | K203 | succeeded |
| cg169-tr768-65-x4-grow-to384-a | train10 | R06 | 1×8 H100, CP1 | d768 | F274 | K208 | succeeded |
| cg169-tr768-65-x4-grow-to534-a | train22 | R06 | 1×8 H100, CP1 | d768 | F294 | K211 | succeeded |
| cg169-tr768-65-x4-p256-to512-a | train22 | R06 | 1×8 H100, CP1 | d768 | F289 | K209 | succeeded |
| cg169-tr768-65-x4-seed169-a | train12 | R06 | 1×8 H100, CP1 | d768 | F265 | K205 | succeeded |
| cg169-tr768-65-x4-to384-a | train8 | R06 | 1×8 H100, CP1 | d768 | F273 | K206 | succeeded |
| cg169-tr768-65-x4-to534-a | train22 | R06 | 1×8 H100, CP1 | d768 | F295 | K210 | succeeded |
| cg169-tr768-65-x8-grow-direct-odds-a | train47 | R03 | 1×8 H100, CP1 | d768 | F255 | K215 | succeeded |
| cg169-tr768-65-x8-grow-direct-s65537-a | train49 | R03 | 1×8 H100, CP1 | d768 | F256 | K214 | succeeded |
| cg169-tr768-65-x8-grow-direct-s65538-a | train49 | R03 | 1×8 H100, CP1 | d768 | F257 | K213 | succeeded |

## Attention fits

| Job | Snapshot | Profile | Cmd | Size | Flags | K/STEP | State |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cg169-ga-fit-d768-high-a | adapter4 | R32 | GT | d768 | F419 | K194/11548 | succeeded |
| cg169-ga-fit-d768-low-a | adapter4 | R32 | GT | d768 | F418 | K194/11548 | succeeded |
| cg169-ga-fit-d768-smoke-a | adapter4 | R32 | GT | d768 | F417 | K194/11548 | succeeded |
| cg169-qa-fit-d768-h-a | adapter2 | R40 | F | d768 | F59 | K199/14897 | succeeded |
| cg169-qa-fit-d768-l-a | adapter2 | R40 | F | d768 | F58 | K199/14897 | succeeded |
| cg169-qa-fit-d768-s-a | adapter2 | R40 | F | d768 | F60 | K199/14897 | succeeded |
| cg169-sb-fit-d2048-4-u512-a | train42 | R19 | BT | d2048 | F416 | K111/223348 | succeeded |
| cg169-sb-fit-d2048-4-u512-cal | train43 | R19 | CT | d2048 | – | K111/223348 | succeeded |
| cg169-sb-fit-d2048-4-u512-knn | train47 | R19 | JT | d2048 | – | K111/223348 | succeeded |
| cg169-sb-fit-d768-16gd4k-u128-a | train42 | R26 | BT | d768 | F333 | K194/11548 | succeeded |
| cg169-sb-fit-d768-16gd4k-u128-cal | train43 | R26 | CT | d768 | F326 | K194/11548 | succeeded |
| cg169-sb-fit-d768-16gd4k-u128-knn | train47 | R26 | JT | d768 | F326 | K194/11548 | succeeded |

## CPU checks

| Job | Snapshot | Profile | Cmd | Size | Flags | State |
| --- | --- | --- | --- | --- | --- | --- |
| cg169-audit-pool-d1024-262-m262144-u64-a | train64 | R01 | P2 | d1024 | F162 | succeeded |
| cg169-audit-pool-d1024-262-m262144-u64-b | train65 | R01 | P2 | d1024 | F162 | succeeded |
| cg169-audit-pool-d1536-262-m262144-u64-a | train64 | R01 | P2 | d1536 | F162 | succeeded |
| cg169-audit-pool-d2048-262-m262144-u64-a | train64 | R01 | P2 | d2048 | F162 | succeeded |
| cg169-audit-pool-d768-262-m262144-u64-a | train64 | R01 | P2 | d768 | F162 | succeeded |
| cg169-audit-pool-d768-a | train17 | R01 | P | d768 | F653 | succeeded |
| cg169-audit-prefix-d768-f4-a | train24 | R15 | A | d768 | F225 | succeeded |
| cg169-audit-relabel-d768-a | train38 | R15 | A | d768 | F214 | succeeded |
| cg169-audit-return-d1024-262-u64-a | train79 | R01 | PA | d1024 | – | succeeded |
| cg169-audit-return-d1536-262-u64-a | train79 | R01 | PA | d1536 | – | succeeded |
| cg169-audit-return-dense-d1024-262-u64-a | train81 | R01 | PA | d1024 | F82 | succeeded |
| cg169-audit-return-dense-d1536-262-u64-a | train81 | R01 | PA | d1536 | F82 | succeeded |
| cg169-audit-tail-d768-a | train12 | R15 | A | d768 | F227 | succeeded |
| cg169-icheck-d768-u128-a | intact4 | R01 | I | d768 | F652 | succeeded |
| cg169-natural-s171-2048-a | intact1 | R01 | N | - | F421 | failed |
| cg169-natural-s171-2048-b | intact2 | R01 | N | - | F421 | succeeded |
| cg169-qa-rows-s170-a | adapter1 | R01 | R | d768 | F420 | succeeded |
| cg169-slots-d768-u128-a | intact3 | R01 | H | d768 | F654 | succeeded |

## Evaluation attempts

| Job | Snapshot | Profile | Cmd | Panel | Size | Stage | Flags | K/STEP | State |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cg169-agdev-d1024-65x16gd4k-u128-a | eval12 | R38 | G | D04 | d1024 | ctx65k | F331 | K45/30680 | succeeded |
| cg169-agdev-d1024-65x16gd4kgattn2-u128-a | eval12 | R38 | G | D04 | d1024 | ctx65k | F331 | K24/30680 | succeeded |
| cg169-agdev-d1024-65x16gd4kgattn4-u128-a | eval12 | R38 | G | D04 | d1024 | ctx65k | F331 | K25/30680 | succeeded |
| cg169-agdev-d1024-65x16gd4kpeerhalf-u128-a | train41 | R38 | Z | D04 | d1024 | ctx65k | F89 | K28/30680 | succeeded |
| cg169-agdev-d1024-65x16gd4krelabelswap-u128-a | eval12 | R38 | G | D04 | d1024 | ctx65k | F331 | K28/30680 | succeeded |
| cg169-agdev-d1024-65x16gd4krelabelweight-u128-a | eval12 | R38 | G | D04 | d1024 | ctx65k | F331 | K29/30680 | succeeded |
| cg169-agdev-d1024-65x16gr-u1024-a | eval12 | R31 | G | D04 | d1024 | ctx65k | F357 | K21/40536 | succeeded |
| cg169-agdev-d1024-65x16gr-u128-a | eval12 | R31 | G | D04 | d1024 | ctx65k | F357 | K30/39640 | succeeded |
| cg169-agdev-d1024-65x16gr-u256-a | eval12 | R31 | G | D04 | d1024 | ctx65k | F357 | K21/39768 | succeeded |
| cg169-agdev-d1024-65x16gr-u512-a | eval12 | R31 | G | D04 | d1024 | ctx65k | F357 | K21/40024 | succeeded |
| cg169-agdev-d1024-65x16gsr-u1024-a | eval12 | R31 | G | D04 | d1024 | ctx65k | F357 | K20/40536 | succeeded |
| cg169-agdev-d1024-65x16gsr-u1429-a | eval12 | R31 | G | D04 | d1024 | ctx65k | F357 | K33/40941 | succeeded |
| cg169-agdev-d1024-65x4-u1024-a | eval12 | R31 | G | D04 | d1024 | ctx65k | F16 | K51/40536 | succeeded |
| cg169-agdev-d1024-65x4-u128-a | eval12 | R31 | G | D04 | d1024 | ctx65k | F16 | K53/39640 | succeeded |
| cg169-agdev-d1024-65x4-u256-a | eval12 | R31 | G | D04 | d1024 | ctx65k | F16 | K51/39768 | succeeded |
| cg169-agdev-d1024-65x4-u512-a | eval12 | R31 | G | D04 | d1024 | ctx65k | F16 | K51/40024 | succeeded |
| cg169-agdev-d1024-65x4s-u1024-a | eval12 | R31 | G | D04 | d1024 | ctx65k | F16 | K49/40536 | succeeded |
| cg169-agdev-d1024-65x4s-u1429-a | eval12 | R31 | G | D04 | d1024 | ctx65k | F16 | K56/40941 | succeeded |
| cg169-agdev-d2048-16x16g-u2048-a | eval12 | R19 | G | D04 | d2048 | ctx16k | F315 | K92/222836 | succeeded |
| cg169-agdev-d2048-16x4-u2048-a | eval12 | R19 | G | D04 | d2048 | ctx16k | F15 | K94/222836 | succeeded |
| cg169-agdev-d2048-65x16gd4k-u1024-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F331 | K101/221812 | succeeded |
| cg169-agdev-d2048-65x16gd4k-u128-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F331 | K101/220916 | succeeded |
| cg169-agdev-d2048-65x16gd4k-u2048-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F331 | K101/222836 | succeeded |
| cg169-agdev-d2048-65x16gd4k-u256-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F331 | K101/221044 | succeeded |
| cg169-agdev-d2048-65x16gd4k-u4096-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F331 | K104/224884 | succeeded |
| cg169-agdev-d2048-65x16gd4k-u512-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F331 | K101/221300 | succeeded |
| cg169-agdev-d2048-65x16gr-u1024-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F357 | K103/223860 | succeeded |
| cg169-agdev-d2048-65x16gr-u128-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F357 | K106/222964 | succeeded |
| cg169-agdev-d2048-65x16gr-u2048-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F357 | K103/224884 | succeeded |
| cg169-agdev-d2048-65x16gr-u256-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F357 | K106/223092 | succeeded |
| cg169-agdev-d2048-65x16gr-u512-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F357 | K106/223348 | succeeded |
| cg169-agdev-d2048-65x4-u128-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F16 | K111/222964 | succeeded |
| cg169-agdev-d2048-65x4-u256-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F16 | K111/223092 | succeeded |
| cg169-agdev-d2048-65x4-u512-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F16 | K111/223348 | succeeded |
| cg169-agdev-d768-65x16gd4k-u128-a | eval12 | R38 | G | D04 | d768 | ctx65k | F331 | K194/11548 | succeeded |
| cg169-agdev-d768-65x16gd4kgattn2-u128-a | eval12 | R38 | G | D04 | d768 | ctx65k | F331 | K162/11548 | succeeded |
| cg169-agdev-d768-65x16gd4kgattn4-u128-a | eval12 | R38 | G | D04 | d768 | ctx65k | F331 | K163/11548 | succeeded |
| cg169-agdev-d768-65x16gd4kpeerhalf-u128-a | train41 | R38 | Z | D04 | d768 | ctx65k | F108 | K168/11548 | succeeded |
| cg169-agdev-d768-65x16gd4kpeerwhalf-u128-a | train41 | R38 | Z | D04 | d768 | ctx65k | F114 | K169/11548 | succeeded |
| cg169-agdev-d768-65x16gd4krelabelswap-u128-a | eval12 | R38 | G | D04 | d768 | ctx65k | F331 | K168/11548 | succeeded |
| cg169-agdev-d768-65x16gd4krelabelweight-u128-a | eval12 | R38 | G | D04 | d768 | ctx65k | F331 | K169/11548 | succeeded |
| cg169-agdev-d768-65x16gr-u128-a | eval12 | R38 | G | D04 | d768 | ctx65k | F357 | K170/14897 | succeeded |
| cg169-agdev-d768-65x16gr-u256-a | eval12 | R38 | G | D04 | d768 | ctx65k | F357 | K187/15025 | succeeded |
| cg169-agdev-d768-65x16gr-u512-a | eval12 | R38 | G | D04 | d768 | ctx65k | F357 | K191/15281 | succeeded |
| cg169-agdev-d768-65x4-u128-a | eval12 | R38 | G | D04 | d768 | ctx65k | F16 | K197/14897 | succeeded |
| cg169-agdev-d768-65x4-u256-a | eval12 | R38 | G | D04 | d768 | ctx65k | F16 | K206/15025 | succeeded |
| cg169-agdev-d768-65x4-u512-a | eval12 | R38 | G | D04 | d768 | ctx65k | F16 | K210/15281 | succeeded |
| cg169-agdev-q2b-a | eval12 | R39 | G | D04 | 2B | qwen | F16 | – | succeeded |
| cg169-agdev-q35-a | eval12 | R16 | G | D04 | 35B-A3B | qwen | F16 | – | succeeded |
| cg169-b262-d1024-262-a | eval11 | R40 | M | D15 | d1024 | ctx262k | – | – | succeeded |
| cg169-b262-d1024-262x16chunk-u64-a | train56 | R28 | M | D15 | d1024 | ctx262k | F337 | K10/31128 | succeeded |
| cg169-b262-d1024-262x16chunkmean-u64-a | train56 | R28 | TM | D15 | d1024 | ctx262k | F549 | K10/31128 | succeeded |
| cg169-b262-d1024-262x16dir-u128-a | eval11 | R36 | M | D15 | d1024 | ctx262k | F326 | K07/31192 | succeeded |
| cg169-b262-d1024-262x16dir-u16-a | eval11 | R36 | M | D15 | d1024 | ctx262k | F326 | K07/31080 | succeeded |
| cg169-b262-d1024-262x16dir-u2-a | eval11 | R36 | M | D15 | d1024 | ctx262k | F326 | K07/31066 | succeeded |
| cg169-b262-d1024-262x16dir-u254-a | eval11 | R36 | M | D15 | d1024 | ctx262k | F326 | K07/31318 | succeeded |
| cg169-b262-d1024-262x16dir-u32-a | eval11 | R36 | M | D15 | d1024 | ctx262k | F326 | K07/31096 | succeeded |
| cg169-b262-d1024-262x16dir-u4-a | eval11 | R36 | M | D15 | d1024 | ctx262k | F326 | K07/31068 | succeeded |
| cg169-b262-d1024-262x16dir-u64-a | eval11 | R36 | M | D15 | d1024 | ctx262k | F326 | K07/31128 | succeeded |
| cg169-b262-d1024-262x16dir-u8-a | eval11 | R36 | M | D15 | d1024 | ctx262k | F326 | K07/31072 | succeeded |
| cg169-b262-d1024-262x16dirmean-u254-a | train54 | R28 | TM | D15 | d1024 | ctx262k | F569 | K07/31318 | succeeded |
| cg169-b262-d1024-262x16dirmean-u64-a | train54 | R28 | TM | D15 | d1024 | ctx262k | F549 | K07/31128 | succeeded |
| cg169-b262-d1024-262x16focus-u64-a | train70 | R28 | M | D15 | d1024 | ctx262k | F337 | K12/31128 | succeeded |
| cg169-b262-d1024-262x16focusmean-u64-a | train70 | R28 | TM | D15 | d1024 | ctx262k | F549 | K12/31128 | succeeded |
| cg169-b262-d1024-262x16g-u128-a | eval11 | R40 | M | D15 | d1024 | ctx262k | F415 | K08/41069 | succeeded |
| cg169-b262-d1024-262x16g-u16-a | eval11 | R40 | M | D15 | d1024 | ctx262k | F415 | K08/40957 | succeeded |
| cg169-b262-d1024-262x16g-u254-a | eval11 | R40 | M | D15 | d1024 | ctx262k | F415 | K08/41195 | succeeded |
| cg169-b262-d1024-262x16g-u32-a | eval11 | R40 | M | D15 | d1024 | ctx262k | F415 | K08/40973 | succeeded |
| cg169-b262-d1024-262x16g-u4-a | eval11 | R40 | M | D15 | d1024 | ctx262k | F415 | K08/40945 | succeeded |
| cg169-b262-d1024-262x16g-u64-a | eval11 | R40 | M | D15 | d1024 | ctx262k | F415 | K08/41005 | succeeded |
| cg169-b262-d1024-262x16g-u8-a | eval11 | R40 | M | D15 | d1024 | ctx262k | F415 | K08/40949 | succeeded |
| cg169-b262-d1024-262x16glr4-u16-a | eval11 | R25 | M | D15 | d1024 | ctx262k | F415 | K14/40957 | succeeded |
| cg169-b262-d1024-262x16glr4-u32-a | eval11 | R25 | M | D15 | d1024 | ctx262k | F415 | K14/40973 | succeeded |
| cg169-b262-d1024-262x16glr4-u4-a | eval11 | R25 | M | D15 | d1024 | ctx262k | F415 | K14/40945 | succeeded |
| cg169-b262-d1024-262x16glr4-u64-a | eval11 | R25 | M | D15 | d1024 | ctx262k | F415 | K14/41005 | succeeded |
| cg169-b262-d1024-262x16glr4-u8-a | eval11 | R25 | M | D15 | d1024 | ctx262k | F415 | K14/40949 | succeeded |
| cg169-b262-d1024-262x16half-u64-a | train70 | R28 | M | D15 | d1024 | ctx262k | F337 | K11/31128 | succeeded |
| cg169-b262-d1024-262x16halfmean-u64-a | train70 | R28 | TM | D15 | d1024 | ctx262k | F549 | K11/31128 | succeeded |
| cg169-b262-d1024-262x16pool-u64-a | train65 | R28 | M | D15 | d1024 | ctx262k | F337 | K13/31128 | succeeded |
| cg169-b262-d1024-262x16poolmean-u64-a | train65 | R28 | TM | D15 | d1024 | ctx262k | F549 | K13/31128 | succeeded |
| cg169-b262-d1024-262x16reverse-u64-a | train69 | R28 | M | D15 | d1024 | ctx262k | F337 | K47/31181 | succeeded |
| cg169-b262-d1024-262x16reversealignedmean-u64-a | train69 | R28 | TM | D15 | d1024 | ctx262k | F554 | K47/31181 | succeeded |
| cg169-b262-d1024-262x16reversemean-u64-a | train69 | R28 | TM | D15 | d1024 | ctx262k | F572 | K47/31181 | succeeded |
| cg169-b262-d1024-262x16split-u64-a | train61 | R28 | M | D15 | d1024 | ctx262k | F337 | K09/31181 | succeeded |
| cg169-b262-d1024-262x16splitalignedmean-u64-a | train62 | R28 | TM | D15 | d1024 | ctx262k | F563 | K09/31181 | succeeded |
| cg169-b262-d1024-262x16splitmean-u64-a | train61 | R28 | TM | D15 | d1024 | ctx262k | F575 | K09/31181 | succeeded |
| cg169-b262-d1024-262x16transfer-u64-cut-g100-a | train60 | R35 | HT | D15 | d1024 | ctx262k | F543 | K07/31128 | succeeded |
| cg169-b262-d1024-262x16transfer-u64-cut-g50-a | train60 | R35 | HT | D15 | d1024 | ctx262k | F540 | K07/31128 | succeeded |
| cg169-b262-d1024-262x16transfer-u64-matched-g50-a | train60 | R35 | HT | D15 | d1024 | ctx262k | F546 | K07/31128 | succeeded |
| cg169-b262-d1024-262x4-u128-a | eval11 | R40 | M | D15 | d1024 | ctx262k | – | K15/41069 | succeeded |
| cg169-b262-d1024-262x4-u16-a | eval11 | R40 | M | D15 | d1024 | ctx262k | – | K15/40957 | succeeded |
| cg169-b262-d1024-262x4-u254-a | eval11 | R40 | M | D15 | d1024 | ctx262k | – | K15/41195 | succeeded |
| cg169-b262-d1024-262x4-u32-a | eval11 | R40 | M | D15 | d1024 | ctx262k | – | K15/40973 | succeeded |
| cg169-b262-d1024-262x4-u4-a | eval11 | R40 | M | D15 | d1024 | ctx262k | – | K15/40945 | succeeded |
| cg169-b262-d1024-262x4-u64-a | eval11 | R40 | M | D15 | d1024 | ctx262k | – | K15/41005 | succeeded |
| cg169-b262-d1024-262x4-u8-a | eval11 | R40 | M | D15 | d1024 | ctx262k | – | K15/40949 | succeeded |
| cg169-b262-d1024-65-a | eval11 | R40 | M | D15 | d1024 | ctx65k | – | – | succeeded |
| cg169-b262-d1024-65dir-a | eval11 | R36 | M | D15 | d1024 | ctx262k | F326 | K45/31064 | succeeded |
| cg169-b262-d1024-65dir-u1024-a | eval11 | R36 | M | D15 | d1024 | ctx262k | F326 | K19/31576 | succeeded |
| cg169-b262-d1024-65dir-u768-a | eval11 | R36 | M | D15 | d1024 | ctx262k | F326 | K45/31320 | succeeded |
| cg169-b262-d1024-65dir-u896-a | eval11 | R36 | M | D15 | d1024 | ctx262k | F326 | K19/31448 | succeeded |
| cg169-b262-d1024-65l200-a | eval11 | R40 | M | D15 | d1024 | ctx65k | F415 | – | succeeded |
| cg169-b262-d1024-65matched-u64-a | train57 | R28 | M | D15 | d1024 | ctx262k | F337 | K44/31234 | succeeded |
| cg169-b262-d1024-65matchedmean-u64-a | train57 | R28 | TM | D15 | d1024 | ctx262k | F566 | K44/31234 | succeeded |
| cg169-b262-d1024-65pub-a | eval11 | R40 | M | D15 | d1024 | ctx65k | F414 | – | succeeded |
| cg169-b262-d1024-65x16g-u1429-a | eval11 | R32 | M | D15 | d1024 | ctx65k | F326 | K33/40941 | succeeded |
| cg169-b262-d1024-65x4-u1429-a | eval11 | R32 | M | D15 | d1024 | ctx65k | – | K56/40941 | succeeded |
| cg169-b262-d1024-65x4l-u1429-a | eval11 | R32 | M | D15 | d1024 | ctx65k | F79 | K56/40941 | succeeded |
| cg169-b262-d1536-262-a | eval8 | R32 | M | D15 | d1536 | ctx262k | – | – | succeeded |
| cg169-b262-d1536-262x16chunk-u128-a | train56 | R35 | M | D15 | d1536 | ctx262k | F337 | K66/92559 | succeeded |
| cg169-b262-d1536-262x16chunk-u64-a | train56 | R35 | M | D15 | d1536 | ctx262k | F337 | K66/92495 | succeeded |
| cg169-b262-d1536-262x16chunkmean-u128-a | train56 | R35 | TM | D15 | d1536 | ctx262k | F611 | K66/92559 | succeeded |
| cg169-b262-d1536-262x16chunkmean-u64-a | train56 | R35 | TM | D15 | d1536 | ctx262k | F601 | K66/92495 | succeeded |
| cg169-b262-d1536-262x16contrast-u64-g125-a | train58 | R18 | HC | D15 | d1536 | ctx262k | F604 | K70/92495 | succeeded |
| cg169-b262-d1536-262x16dir-u128-a | eval11 | R30 | M | D15 | d1536 | ctx262k | F326 | K70/92559 | succeeded |
| cg169-b262-d1536-262x16dir-u16-a | eval11 | R30 | M | D15 | d1536 | ctx262k | F326 | K70/92447 | succeeded |
| cg169-b262-d1536-262x16dir-u256-a | eval11 | R30 | M | D15 | d1536 | ctx262k | F326 | K70/92687 | succeeded |
| cg169-b262-d1536-262x16dir-u32-a | eval11 | R30 | M | D15 | d1536 | ctx262k | F326 | K70/92463 | succeeded |
| cg169-b262-d1536-262x16dir-u4-a | eval11 | R30 | M | D15 | d1536 | ctx262k | F326 | K70/92435 | succeeded |
| cg169-b262-d1536-262x16dir-u512-a | eval11 | R30 | M | D15 | d1536 | ctx262k | F326 | K70/92943 | succeeded |
| cg169-b262-d1536-262x16dir-u64-a | eval11 | R30 | M | D15 | d1536 | ctx262k | F326 | K70/92495 | succeeded |
| cg169-b262-d1536-262x16dir-u754-a | eval11 | R30 | M | D15 | d1536 | ctx262k | F326 | K70/93185 | succeeded |
| cg169-b262-d1536-262x16dir-u8-a | eval11 | R30 | M | D15 | d1536 | ctx262k | F326 | K70/92439 | succeeded |
| cg169-b262-d1536-262x16dirmean-u128-a | train54 | R35 | TM | D15 | d1536 | ctx262k | F611 | K70/92559 | succeeded |
| cg169-b262-d1536-262x16dirmean-u64-a | train54 | R35 | TM | D15 | d1536 | ctx262k | F601 | K70/92495 | succeeded |
| cg169-b262-d1536-262x16dirmean-u754-a | train54 | R35 | TM | D15 | d1536 | ctx262k | F641 | K70/93185 | succeeded |
| cg169-b262-d1536-262x16g-u128-a | eval11 | R32 | M | D15 | d1536 | ctx262k | F415 | K71/121759 | succeeded |
| cg169-b262-d1536-262x16g-u16-a | eval11 | R32 | M | D15 | d1536 | ctx262k | F415 | K71/121647 | succeeded |
| cg169-b262-d1536-262x16g-u256-a | eval11 | R32 | M | D15 | d1536 | ctx262k | F415 | K71/121887 | succeeded |
| cg169-b262-d1536-262x16g-u32-a | eval11 | R32 | M | D15 | d1536 | ctx262k | F415 | K71/121663 | succeeded |
| cg169-b262-d1536-262x16g-u4-a | eval11 | R32 | M | D15 | d1536 | ctx262k | F415 | K71/121635 | succeeded |
| cg169-b262-d1536-262x16g-u512-a | eval11 | R32 | M | D15 | d1536 | ctx262k | F415 | K71/122143 | succeeded |
| cg169-b262-d1536-262x16g-u64-a | eval11 | R32 | M | D15 | d1536 | ctx262k | F415 | K71/121695 | succeeded |
| cg169-b262-d1536-262x16g-u754-a | eval11 | R32 | M | D15 | d1536 | ctx262k | F415 | K71/122385 | succeeded |
| cg169-b262-d1536-262x16g-u754-e100-a | eval11 | R32 | M | D15 | d1536 | ctx262k | F412 | K71/122385 | succeeded |
| cg169-b262-d1536-262x16g-u8-a | eval11 | R32 | M | D15 | d1536 | ctx262k | F415 | K71/121639 | succeeded |
| cg169-b262-d1536-262x16pool-u64-a | train65 | R35 | M | D15 | d1536 | ctx262k | F337 | K68/92495 | succeeded |
| cg169-b262-d1536-262x16poolmean-u64-a | train65 | R35 | TM | D15 | d1536 | ctx262k | F601 | K68/92495 | succeeded |
| cg169-b262-d1536-262x16reverse-u64-a | train69 | R35 | M | D15 | d1536 | ctx262k | F337 | K82/92545 | succeeded |
| cg169-b262-d1536-262x16reversealignedmean-u64-a | train69 | R35 | TM | D15 | d1536 | ctx262k | F607 | K82/92545 | succeeded |
| cg169-b262-d1536-262x16reversemean-u64-a | train69 | R35 | TM | D15 | d1536 | ctx262k | F635 | K82/92545 | succeeded |
| cg169-b262-d1536-262x16split-u128-a | train61 | R35 | M | D15 | d1536 | ctx262k | F337 | K69/92659 | succeeded |
| cg169-b262-d1536-262x16split-u64-a | train61 | R35 | M | D15 | d1536 | ctx262k | F337 | K67/92545 | succeeded |
| cg169-b262-d1536-262x16splitalignedmean-u128-a | train62 | R35 | TM | D15 | d1536 | ctx262k | F626 | K69/92659 | succeeded |
| cg169-b262-d1536-262x16splitalignedmean-u64-a | train62 | R35 | TM | D15 | d1536 | ctx262k | F614 | K67/92545 | succeeded |
| cg169-b262-d1536-262x16splitmean-u128-a | train61 | R35 | TM | D15 | d1536 | ctx262k | F647 | K69/92659 | succeeded |
| cg169-b262-d1536-262x16splitmean-u64-a | train61 | R35 | TM | D15 | d1536 | ctx262k | F638 | K67/92545 | succeeded |
| cg169-b262-d1536-262x16transfer-u64-cut-g100-a | train60 | R18 | HT | D15 | d1536 | ctx262k | F591 | K70/92495 | succeeded |
| cg169-b262-d1536-262x16transfer-u64-cut-g50-a | train60 | R18 | HT | D15 | d1536 | ctx262k | F588 | K70/92495 | succeeded |
| cg169-b262-d1536-262x16transfer-u64-matched-g50-a | train60 | R18 | HT | D15 | d1536 | ctx262k | F594 | K70/92495 | succeeded |
| cg169-b262-d1536-262x4-u128-a | eval11 | R32 | M | D15 | d1536 | ctx262k | – | K72/121759 | succeeded |
| cg169-b262-d1536-262x4-u16-a | eval11 | R32 | M | D15 | d1536 | ctx262k | – | K72/121647 | succeeded |
| cg169-b262-d1536-262x4-u256-a | eval11 | R32 | M | D15 | d1536 | ctx262k | – | K72/121887 | succeeded |
| cg169-b262-d1536-262x4-u32-a | eval11 | R32 | M | D15 | d1536 | ctx262k | – | K72/121663 | succeeded |
| cg169-b262-d1536-262x4-u4-a | eval11 | R32 | M | D15 | d1536 | ctx262k | – | K72/121635 | succeeded |
| cg169-b262-d1536-262x4-u512-a | eval11 | R32 | M | D15 | d1536 | ctx262k | – | K72/122143 | succeeded |
| cg169-b262-d1536-262x4-u64-a | eval11 | R32 | M | D15 | d1536 | ctx262k | – | K72/121695 | succeeded |
| cg169-b262-d1536-262x4-u754-a | eval11 | R32 | M | D15 | d1536 | ctx262k | – | K72/122385 | succeeded |
| cg169-b262-d1536-262x4-u754-e100-a | eval11 | R32 | M | D15 | d1536 | ctx262k | F412 | K72/122385 | succeeded |
| cg169-b262-d1536-262x4-u8-a | eval11 | R32 | M | D15 | d1536 | ctx262k | – | K72/121639 | succeeded |
| cg169-b262-d1536-65-a | eval8 | R32 | M | D15 | d1536 | ctx65k | – | – | succeeded |
| cg169-b262-d1536-65dir-a | eval11 | R30 | M | D15 | d1536 | ctx262k | F326 | K76/92431 | succeeded |
| cg169-b262-d1536-65dir-u1792-a | eval11 | R30 | M | D15 | d1536 | ctx262k | F326 | K76/92559 | succeeded |
| cg169-b262-d1536-65dir-u2048-a | eval11 | R30 | M | D15 | d1536 | ctx262k | F326 | K76/92815 | succeeded |
| cg169-b262-d1536-65dir-u2304-a | eval11 | R30 | M | D15 | d1536 | ctx262k | F326 | K76/93071 | succeeded |
| cg169-b262-d1536-65dir-u2560-a | eval11 | R30 | M | D15 | d1536 | ctx262k | F326 | K76/93327 | succeeded |
| cg169-b262-d1536-65e100-a | eval11 | R32 | M | D15 | d1536 | ctx65k | F412 | – | succeeded |
| cg169-b262-d1536-65l200-a | eval8 | R32 | M | D15 | d1536 | ctx65k | F79 | – | succeeded |
| cg169-b262-d1536-65matched-u128-a | train57 | R35 | M | D15 | d1536 | ctx262k | F337 | K75/92758 | succeeded |
| cg169-b262-d1536-65matched-u64-a | train57 | R35 | M | D15 | d1536 | ctx262k | F337 | K75/92595 | succeeded |
| cg169-b262-d1536-65matchedmean-u128-a | train57 | R35 | TM | D15 | d1536 | ctx262k | F632 | K75/92758 | succeeded |
| cg169-b262-d1536-65matchedmean-u64-a | train57 | R35 | TM | D15 | d1536 | ctx262k | F622 | K75/92595 | succeeded |
| cg169-b262-d1536-65pub-a | eval11 | R32 | M | D15 | d1536 | ctx65k | F414 | – | succeeded |
| cg169-b262-d2048-262x16dir-u128-a | eval11 | R18 | M | D15 | d2048 | ctx262k | F326 | K95/225012 | succeeded |
| cg169-b262-d2048-262x16dir-u16-a | eval11 | R18 | M | D15 | d2048 | ctx262k | F326 | K95/224900 | succeeded |
| cg169-b262-d2048-262x16dir-u32-a | eval11 | R18 | M | D15 | d2048 | ctx262k | F326 | K95/224916 | succeeded |
| cg169-b262-d2048-262x16dir-u64-a | eval11 | R18 | M | D15 | d2048 | ctx262k | F326 | K95/224948 | succeeded |
| cg169-b262-d2048-262x16dir-u8-a | eval11 | R18 | M | D15 | d2048 | ctx262k | F326 | K95/224892 | succeeded |
| cg169-b262-d2048-262x16dirmean-u128-a | train54 | R18 | TM | D15 | d2048 | ctx262k | F521 | K95/225012 | running |
| cg169-b262-d2048-262x16dirmean-u64-a | train54 | R18 | TM | D15 | d2048 | ctx262k | F517 | K95/224948 | succeeded |
| cg169-b262-d2048-262x16g-u32-a | eval11 | R20 | M | D15 | d2048 | ctx262k | F415 | K98/224916 | succeeded |
| cg169-b262-d2048-262x16g-u32-ih-a | eval11 | R20 | M | D15 | d2048 | ctx262k | F326 | K98/224916 | succeeded |
| cg169-b262-d2048-262x16ih-u128-a | eval11 | R20 | M | D15 | d2048 | ctx262k | F326 | K96/225012 | succeeded |
| cg169-b262-d2048-262x16ih-u16-a | eval11 | R20 | M | D15 | d2048 | ctx262k | F326 | K99/224900 | succeeded |
| cg169-b262-d2048-262x16ih-u32-a | eval11 | R20 | M | D15 | d2048 | ctx262k | F326 | K99/224916 | succeeded |
| cg169-b262-d2048-262x16ih-u64-a | eval11 | R20 | M | D15 | d2048 | ctx262k | F326 | K96/224948 | succeeded |
| cg169-b262-d2048-262x16ih-u8-a | eval11 | R20 | M | D15 | d2048 | ctx262k | F326 | K99/224892 | succeeded |
| cg169-b262-d2048-262x16ihmean-u128-a | train54 | R18 | TM | D15 | d2048 | ctx262k | F521 | K96/225012 | succeeded |
| cg169-b262-d2048-262x16q-u128-a | eval11 | R20 | M | D15 | d2048 | ctx262k | F326 | K97/225012 | succeeded |
| cg169-b262-d2048-262x16q-u16-a | eval11 | R20 | M | D15 | d2048 | ctx262k | F326 | K97/224900 | succeeded |
| cg169-b262-d2048-262x16q-u256-a | eval11 | R20 | M | D15 | d2048 | ctx262k | F326 | K97/225140 | succeeded |
| cg169-b262-d2048-262x16q-u32-a | eval11 | R20 | M | D15 | d2048 | ctx262k | F326 | K97/224916 | succeeded |
| cg169-b262-d2048-262x16q-u64-a | eval11 | R20 | M | D15 | d2048 | ctx262k | F326 | K97/224948 | succeeded |
| cg169-b262-d2048-262x16q-u8-a | eval11 | R20 | M | D15 | d2048 | ctx262k | F326 | K97/224892 | succeeded |
| cg169-b262-d2048-262x4-u32-a | eval11 | R20 | M | D15 | d2048 | ctx262k | – | K100/224916 | succeeded |
| cg169-b262-d2048-262x4-u32-ih-a | eval11 | R20 | M | D15 | d2048 | ctx262k | F326 | K100/224916 | succeeded |
| cg169-b262-d2048-65dir-a | eval11 | R18 | M | D15 | d2048 | ctx262k | F326 | K104/224884 | succeeded |
| cg169-b262-d2048-65dir-u4352-a | eval11 | R18 | M | D15 | d2048 | ctx262k | F326 | K107/225140 | succeeded |
| cg169-b262-d2048-65dir-u4608-a | eval11 | R18 | M | D15 | d2048 | ctx262k | F326 | K107/225396 | succeeded |
| cg169-b262-d2048-65er-a | eval11 | R20 | M | D15 | d2048 | ctx262k | F356 | K103/224884 | succeeded |
| cg169-b262-d2048-65ih-a | eval11 | R20 | M | D15 | d2048 | ctx262k | F326 | K103/224884 | succeeded |
| cg169-b262-d2048-65ih-recentn125-a | train34 | R20 | M | D15 | d2048 | ctx262k | F334 | K103/224884 | succeeded |
| cg169-b262-d2048-65ih-recentp125-a | train34 | R20 | M | D15 | d2048 | ctx262k | F335 | K103/224884 | succeeded |
| cg169-b262-d2048-65ih-slope0-a | eval20 | R20 | M | D15 | d2048 | ctx262k | F353 | K103/224884 | succeeded |
| cg169-b262-d2048-65ih-slope100-a | eval20 | R20 | M | D15 | d2048 | ctx262k | F354 | K103/224884 | succeeded |
| cg169-b262-d2048-65ih-slope300-a | eval20 | R20 | M | D15 | d2048 | ctx262k | F355 | K103/224884 | succeeded |
| cg169-b262-d2048-65l200-a | eval11 | R20 | M | D15 | d2048 | ctx262k | F415 | K103/224884 | succeeded |
| cg169-b262-d2048-65pub-a | eval11 | R20 | M | D15 | d2048 | ctx262k | F414 | K103/224884 | succeeded |
| cg169-b262-d2048-65x16g-u512-a | eval11 | R20 | M | D15 | d2048 | ctx65k | F326 | K106/223348 | succeeded |
| cg169-b262-d2048-65x4-u512-a | eval11 | R20 | M | D15 | d2048 | ctx65k | – | K111/223348 | succeeded |
| cg169-b262-d2048-65x4l-u512-a | eval11 | R20 | M | D15 | d2048 | ctx65k | F79 | K111/223348 | succeeded |
| cg169-b262-d512-262-a | eval11 | R40 | M | D15 | d512 | ctx262k | – | – | succeeded |
| cg169-b262-d512-262x16g-u16-a | eval11 | R40 | M | D15 | d512 | ctx262k | F415 | K129/5283 | succeeded |
| cg169-b262-d512-262x16g-u32-a | eval11 | R40 | M | D15 | d512 | ctx262k | F415 | K129/5299 | succeeded |
| cg169-b262-d512-262x16g-u33-a | eval11 | R40 | M | D15 | d512 | ctx262k | F415 | K129/5300 | succeeded |
| cg169-b262-d512-262x16g-u4-a | eval11 | R40 | M | D15 | d512 | ctx262k | F415 | K129/5271 | succeeded |
| cg169-b262-d512-262x16g-u8-a | eval11 | R40 | M | D15 | d512 | ctx262k | F415 | K129/5275 | succeeded |
| cg169-b262-d512-262x4-u16-a | eval11 | R40 | M | D15 | d512 | ctx262k | – | K130/5283 | succeeded |
| cg169-b262-d512-262x4-u32-a | eval11 | R40 | M | D15 | d512 | ctx262k | – | K130/5299 | succeeded |
| cg169-b262-d512-262x4-u33-a | eval11 | R40 | M | D15 | d512 | ctx262k | – | K130/5300 | succeeded |
| cg169-b262-d512-262x4-u4-a | eval11 | R40 | M | D15 | d512 | ctx262k | – | K130/5271 | succeeded |
| cg169-b262-d512-262x4-u8-a | eval11 | R40 | M | D15 | d512 | ctx262k | – | K130/5275 | succeeded |
| cg169-b262-d512-65-a | eval11 | R40 | M | D15 | d512 | ctx65k | – | – | succeeded |
| cg169-b262-d512-65l200-a | eval11 | R40 | M | D15 | d512 | ctx65k | F415 | – | succeeded |
| cg169-b262-d512-65pub-a | eval11 | R40 | M | D15 | d512 | ctx65k | F414 | – | succeeded |
| cg169-b262-d768-262-a | eval11 | R40 | M | D15 | d768 | ctx262k | – | – | succeeded |
| cg169-b262-d768-262x16chunk-u64-a | train56 | R24 | M | D15 | d768 | ctx262k | F337 | K144/11740 | succeeded |
| cg169-b262-d768-262x16chunkmean-u64-a | train56 | R24 | TM | D15 | d768 | ctx262k | F484 | K144/11740 | succeeded |
| cg169-b262-d768-262x16contrast-u64-g125-a | train58 | R28 | HC | D15 | d768 | ctx262k | F488 | K147/11740 | succeeded |
| cg169-b262-d768-262x16contrast-u64-g150-a | train58 | R28 | HC | D15 | d768 | ctx262k | F491 | K147/11740 | succeeded |
| cg169-b262-d768-262x16contrast-u64-g200-a | train58 | R28 | HC | D15 | d768 | ctx262k | F493 | K147/11740 | succeeded |
| cg169-b262-d768-262x16contrast-u64-g50-a | train58 | R28 | HC | D15 | d768 | ctx262k | F486 | K147/11740 | succeeded |
| cg169-b262-d768-262x16dir-u1-a | eval11 | R36 | M | D15 | d768 | ctx262k | F326 | K147/11677 | succeeded |
| cg169-b262-d768-262x16dir-u16-a | eval11 | R36 | M | D15 | d768 | ctx262k | F326 | K147/11692 | succeeded |
| cg169-b262-d768-262x16dir-u2-a | eval11 | R36 | M | D15 | d768 | ctx262k | F326 | K147/11678 | succeeded |
| cg169-b262-d768-262x16dir-u32-a | eval11 | R36 | M | D15 | d768 | ctx262k | F326 | K147/11708 | succeeded |
| cg169-b262-d768-262x16dir-u4-a | eval11 | R36 | M | D15 | d768 | ctx262k | F326 | K147/11680 | succeeded |
| cg169-b262-d768-262x16dir-u64-a | eval11 | R36 | M | D15 | d768 | ctx262k | F326 | K147/11740 | succeeded |
| cg169-b262-d768-262x16dir-u8-a | eval11 | R36 | M | D15 | d768 | ctx262k | F326 | K147/11684 | succeeded |
| cg169-b262-d768-262x16dir-u95-a | eval11 | R36 | M | D15 | d768 | ctx262k | F326 | K147/11771 | succeeded |
| cg169-b262-d768-262x16dirmean-u64-a | train54 | R24 | TM | D15 | d768 | ctx262k | F484 | K147/11740 | succeeded |
| cg169-b262-d768-262x16g-u16-a | eval11 | R40 | M | D15 | d768 | ctx262k | F415 | K148/15319 | succeeded |
| cg169-b262-d768-262x16g-u32-a | eval11 | R40 | M | D15 | d768 | ctx262k | F415 | K148/15335 | succeeded |
| cg169-b262-d768-262x16g-u4-a | eval11 | R40 | M | D15 | d768 | ctx262k | F415 | K148/15307 | succeeded |
| cg169-b262-d768-262x16g-u64-a | eval11 | R40 | M | D15 | d768 | ctx262k | F415 | K148/15367 | succeeded |
| cg169-b262-d768-262x16g-u8-a | eval11 | R40 | M | D15 | d768 | ctx262k | F415 | K148/15311 | succeeded |
| cg169-b262-d768-262x16g-u95-a | eval11 | R40 | M | D15 | d768 | ctx262k | F415 | K148/15398 | succeeded |
| cg169-b262-d768-262x16reverse-u64-a | train69 | R24 | M | D15 | d768 | ctx262k | F337 | K195/11791 | succeeded |
| cg169-b262-d768-262x16reversealignedmean-u64-a | train69 | R24 | TM | D15 | d768 | ctx262k | F495 | K195/11791 | succeeded |
| cg169-b262-d768-262x16reversemean-u64-a | train69 | R24 | TM | D15 | d768 | ctx262k | F506 | K195/11791 | succeeded |
| cg169-b262-d768-262x16split-u64-a | train61 | R24 | M | D15 | d768 | ctx262k | F337 | K143/11791 | succeeded |
| cg169-b262-d768-262x16splitalignedmean-u64-a | train62 | R24 | TM | D15 | d768 | ctx262k | F500 | K143/11791 | succeeded |
| cg169-b262-d768-262x16splitmean-u64-a | train61 | R24 | TM | D15 | d768 | ctx262k | F509 | K143/11791 | succeeded |
| cg169-b262-d768-262x16transfer-u64-cut-g100-a | train60 | R28 | HT | D15 | d768 | ctx262k | F478 | K147/11740 | succeeded |
| cg169-b262-d768-262x16transfer-u64-cut-g50-a | train60 | R28 | HT | D15 | d768 | ctx262k | F475 | K147/11740 | succeeded |
| cg169-b262-d768-262x16transfer-u64-matched-g50-a | train60 | R28 | HT | D15 | d768 | ctx262k | F481 | K147/11740 | succeeded |
| cg169-b262-d768-262x4-u16-a | eval11 | R40 | M | D15 | d768 | ctx262k | – | K149/15319 | succeeded |
| cg169-b262-d768-262x4-u32-a | eval11 | R40 | M | D15 | d768 | ctx262k | – | K149/15335 | succeeded |
| cg169-b262-d768-262x4-u4-a | eval11 | R40 | M | D15 | d768 | ctx262k | – | K149/15307 | succeeded |
| cg169-b262-d768-262x4-u64-a | eval11 | R40 | M | D15 | d768 | ctx262k | – | K149/15367 | succeeded |
| cg169-b262-d768-262x4-u8-a | eval11 | R40 | M | D15 | d768 | ctx262k | – | K149/15311 | succeeded |
| cg169-b262-d768-262x4-u95-a | eval11 | R40 | M | D15 | d768 | ctx262k | – | K149/15398 | succeeded |
| cg169-b262-d768-65-a | eval11 | R40 | M | D15 | d768 | ctx65k | – | – | succeeded |
| cg169-b262-d768-65dir-a | eval11 | R36 | M | D15 | d768 | ctx262k | F326 | K194/11676 | succeeded |
| cg169-b262-d768-65dir-u384-a | eval11 | R36 | M | D15 | d768 | ctx262k | F326 | K194/11804 | succeeded |
| cg169-b262-d768-65dir-u512-a | eval11 | R36 | M | D15 | d768 | ctx262k | F326 | K194/11932 | succeeded |
| cg169-b262-d768-65dir-u768-a | eval11 | R36 | M | D15 | d768 | ctx262k | F326 | K194/12188 | succeeded |
| cg169-b262-d768-65l200-a | eval11 | R40 | M | D15 | d768 | ctx65k | F415 | – | succeeded |
| cg169-b262-d768-65matched-u64-a | train57 | R24 | M | D15 | d768 | ctx262k | F337 | K188/11842 | succeeded |
| cg169-b262-d768-65matchedmean-u64-a | train57 | R24 | TM | D15 | d768 | ctx262k | F503 | K188/11842 | succeeded |
| cg169-b262-d768-65pub-a | eval11 | R40 | M | D15 | d768 | ctx65k | F414 | – | succeeded |
| cg169-b262-q2b-tok | eval19 | R41 | M | D15 | 2B | qwen | F431 | – | succeeded |
| cg169-b262-q35-a | eval11 | R17 | M | D15 | 35B-A3B | qwen | F09 | – | failed |
| cg169-b262-q35-b | eval19 | R17 | M | D15 | 35B-A3B | qwen | F09 | – | succeeded |
| cg169-bias65-d1024-65x16gr-u1024-a | bias1 | R40 | B | D02 | d1024 | ctx65k | F372 | K21/40536 | succeeded |
| cg169-bias65-d2048-65x16gr-u512-a | bias1 | R20 | B | D02 | d2048 | ctx65k | F372 | K106/223348 | succeeded |
| cg169-bias65-d2048-65x4-u512-a | bias1 | R20 | B | D02 | d2048 | ctx65k | F435 | K111/223348 | succeeded |
| cg169-bias65-d768-65x4gr-u128-a | bias1 | R40 | B | D02 | d768 | ctx65k | F372 | K199/14897 | succeeded |
| cg169-biasa65-d2048-65x16gr-u512-a | bias1 | R20 | B | D03 | d2048 | ctx65k | F364 | K106/223348 | succeeded |
| cg169-biasa65-d2048-65x4-u512-a | bias1 | R20 | B | D03 | d2048 | ctx65k | F423 | K111/223348 | succeeded |
| cg169-c16-d1536-16-a | eval8 | R32 | C | D05 | d1536 | ctx16k | – | – | succeeded |
| cg169-c16-d1536-262-a | eval8 | R32 | C | D05 | d1536 | ctx262k | – | – | succeeded |
| cg169-c16-d1536-4-a | eval8 | R32 | C | D05 | d1536 | ctx4k | – | – | succeeded |
| cg169-c16-d1536-65-a | eval8 | R32 | C | D05 | d1536 | ctx65k | – | – | succeeded |
| cg169-c16-q08-a | eval8 | R41 | C | D05 | 0.8B | qwen | – | – | succeeded |
| cg169-c16-q2b-a | eval8 | R41 | C | D05 | 2B | qwen | – | – | succeeded |
| cg169-c65-d1536-16-a | eval8 | R32 | C | D06 | d1536 | ctx16k | – | – | succeeded |
| cg169-c65-d1536-16l200-a | eval8 | R32 | C | D06 | d1536 | ctx16k | F69 | – | succeeded |
| cg169-c65-d1536-262-a | eval8 | R32 | C | D06 | d1536 | ctx262k | – | – | succeeded |
| cg169-c65-d1536-65-a | eval8 | R32 | C | D06 | d1536 | ctx65k | – | – | succeeded |
| cg169-c65-q08-a | eval8 | R41 | C | D06 | 0.8B | qwen | – | – | succeeded |
| cg169-c65-q2b-a | eval8 | R41 | C | D06 | 2B | qwen | – | – | succeeded |
| cg169-cache65-d1024-65x16gr-u1024-a | cache3 | R40 | M | D02 | d1024 | ctx65k | F362 | K21/40536 | succeeded |
| cg169-cache65-d1024-65x4-u1024-a | cache3 | R40 | M | D02 | d1024 | ctx65k | F26 | K51/40536 | succeeded |
| cg169-cache65-d2048-65x16gr-u512-a | cache3 | R20 | M | D02 | d2048 | ctx65k | F362 | K106/223348 | succeeded |
| cg169-cache65-d2048-65x4-u512-a | cache3 | R20 | M | D02 | d2048 | ctx65k | F26 | K111/223348 | succeeded |
| cg169-cache65-d768-65x4gr-u128-a | cache1 | R40 | M | D02 | d768 | ctx65k | F362 | K199/14897 | failed |
| cg169-cache65-d768-65x4gr-u128-b | cache2 | R40 | M | D02 | d768 | ctx65k | F362 | K199/14897 | failed |
| cg169-cache65-d768-65x4gr-u128-c | cache3 | R40 | M | D02 | d768 | ctx65k | F362 | K199/14897 | succeeded |
| cg169-checkbias65-d1024-65x16gr-u1024-a | bias2 | R40 | V | D02 | d1024 | ctx65k | F371 | K21/40536 | succeeded |
| cg169-checkbias65-d2048-65x16gr-u512-a | bias2 | R20 | V | D02 | d2048 | ctx65k | F371 | K106/223348 | succeeded |
| cg169-checkbias65-d768-65x4gr-u128-a | bias2 | R40 | V | D02 | d768 | ctx65k | F371 | K199/14897 | succeeded |
| cg169-checkbiasc65-d1024-65x16gr-u1024-fg0 | bias6 | R40 | Y | D02 | d1024 | ctx65k | F388 | K21/40536 | succeeded |
| cg169-checkbiasc65-d2048-65x16gr-u512-fg0 | bias6 | R20 | Y | D02 | d2048 | ctx65k | F388 | K106/223348 | succeeded |
| cg169-checkbiasc65-d2048-65x16gr-u512-g0 | bias5 | R20 | Y | D02 | d2048 | ctx65k | F388 | K106/223348 | succeeded |
| cg169-checkbiasc65-d768-65x4gr-u128-fg0 | bias6 | R40 | Y | D02 | d768 | ctx65k | F388 | K199/14897 | succeeded |
| cg169-checkbiasc65-d768-65x4gr-u128-g0 | bias5 | R40 | Y | D02 | d768 | ctx65k | F388 | K199/14897 | failed |
| cg169-checkcache-d2048-16gr-u512-a | cache4 | R20 | K | D02 | d2048 | ctx65k | F371 | K106/223348 | succeeded |
| cg169-checkcache-d768-4gr-u128-a | cache4 | R40 | K | D02 | d768 | ctx65k | F371 | K199/14897 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-a | bias3 | R40 | D | D02 | d1024 | ctx65k | F372 | K21/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-fg0 | bias6 | R40 | D | D02 | d1024 | ctx65k | F373 | K21/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-g0 | bias4 | R40 | D | D02 | d1024 | ctx65k | F373 | K21/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-g4 | bias4 | R40 | D | D02 | d1024 | ctx65k | F385 | K21/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-t32 | bias4 | R40 | D | D02 | d1024 | ctx65k | F386 | K21/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-t8 | bias4 | R40 | D | D02 | d1024 | ctx65k | F387 | K21/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-tok | bias7 | R40 | D | D02 | d1024 | ctx65k | F375 | K21/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u128-tok | bias7 | R40 | D | D02 | d1024 | ctx65k | F375 | K30/39640 | succeeded |
| cg169-cond65-d1024-65x16gr-u256-tok | bias7 | R40 | D | D02 | d1024 | ctx65k | F375 | K21/39768 | succeeded |
| cg169-cond65-d1024-65x16gr-u512-tok | bias7 | R40 | D | D02 | d1024 | ctx65k | F375 | K21/40024 | succeeded |
| cg169-cond65-d1024-65x16gsr-u1429-tok | bias6 | R40 | D | D02 | d1024 | ctx65k | F375 | K33/40941 | succeeded |
| cg169-cond65-d1024-65x4s-u1429-tok | bias7 | R40 | D | D02 | d1024 | ctx65k | F438 | K56/40941 | succeeded |
| cg169-cond65-d2048-65x16g-u1024-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F345 | K103/223860 | succeeded |
| cg169-cond65-d2048-65x16g-u2048-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F345 | K103/224884 | succeeded |
| cg169-cond65-d2048-65x16g-u512-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F345 | K106/223348 | succeeded |
| cg169-cond65-d2048-65x16gd4k-u1024-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F345 | K101/221812 | succeeded |
| cg169-cond65-d2048-65x16gd4k-u1850-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F345 | K101/222638 | succeeded |
| cg169-cond65-d2048-65x16gd4k-u2048-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F345 | K101/222836 | succeeded |
| cg169-cond65-d2048-65x16gd4k-u2362-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F345 | K104/223150 | succeeded |
| cg169-cond65-d2048-65x16gd4k-u3072-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F345 | K104/223860 | succeeded |
| cg169-cond65-d2048-65x16gd4k-u3386-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F345 | K104/224174 | succeeded |
| cg169-cond65-d2048-65x16gd4k-u4096-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F345 | K104/224884 | succeeded |
| cg169-cond65-d2048-65x16gd4k-u512-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F345 | K101/221300 | succeeded |
| cg169-cond65-d2048-65x16gr-u1024-tok | bias7 | R20 | D | D02 | d2048 | ctx65k | F375 | K103/223860 | succeeded |
| cg169-cond65-d2048-65x16gr-u128-tok | bias7 | R20 | D | D02 | d2048 | ctx65k | F375 | K106/222964 | succeeded |
| cg169-cond65-d2048-65x16gr-u2048-tok | bias7 | R20 | D | D02 | d2048 | ctx65k | F375 | K103/224884 | succeeded |
| cg169-cond65-d2048-65x16gr-u256-tok | bias7 | R20 | D | D02 | d2048 | ctx65k | F375 | K106/223092 | succeeded |
| cg169-cond65-d2048-65x16gr-u512-a | bias4 | R20 | D | D02 | d2048 | ctx65k | F372 | K106/223348 | succeeded |
| cg169-cond65-d2048-65x16gr-u512-fg0 | bias6 | R20 | D | D02 | d2048 | ctx65k | F373 | K106/223348 | succeeded |
| cg169-cond65-d2048-65x16gr-u512-g0 | bias4 | R20 | D | D02 | d2048 | ctx65k | F373 | K106/223348 | succeeded |
| cg169-cond65-d2048-65x16gr-u512-tok | bias6 | R20 | D | D02 | d2048 | ctx65k | F375 | K106/223348 | succeeded |
| cg169-cond65-d2048-65x4-u1024-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F437 | K110/223860 | succeeded |
| cg169-cond65-d2048-65x4-u2048-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F437 | K110/224884 | succeeded |
| cg169-cond65-d2048-65x4-u512-a | bias4 | R20 | D | D02 | d2048 | ctx65k | F435 | K111/223348 | succeeded |
| cg169-cond65-d2048-65x4-u512-fg0 | bias6 | R20 | D | D02 | d2048 | ctx65k | F436 | K111/223348 | succeeded |
| cg169-cond65-d2048-65x4-u512-g0 | bias4 | R20 | D | D02 | d2048 | ctx65k | F436 | K111/223348 | succeeded |
| cg169-cond65-d2048-65x4-u512-tok | bias6 | R20 | D | D02 | d2048 | ctx65k | F438 | K111/223348 | succeeded |
| cg169-cond65-d768-65x16gr-u128-tok | bias7 | R40 | D | D02 | d768 | ctx65k | F375 | K170/14897 | succeeded |
| cg169-cond65-d768-65x16gr-u256-tok | bias7 | R40 | D | D02 | d768 | ctx65k | F375 | K187/15025 | succeeded |
| cg169-cond65-d768-65x16gr-u512-ent25 | bias9 | R40 | D | D02 | d768 | ctx65k | F374 | K191/15281 | succeeded |
| cg169-cond65-d768-65x16gr-u512-tok | bias7 | R40 | D | D02 | d768 | ctx65k | F375 | K191/15281 | succeeded |
| cg169-cond65-d768-65x16gr-u534-tok | bias6 | R40 | D | D02 | d768 | ctx65k | F375 | K191/15303 | succeeded |
| cg169-cond65-d768-65x4-u534-tok | bias7 | R40 | D | D02 | d768 | ctx65k | F438 | K210/15303 | succeeded |
| cg169-cond65-d768-65x4gr-u128-a | bias3 | R40 | D | D02 | d768 | ctx65k | F372 | K199/14897 | succeeded |
| cg169-cond65-d768-65x4gr-u128-fg0 | bias6 | R40 | D | D02 | d768 | ctx65k | F373 | K199/14897 | succeeded |
| cg169-cond65-d768-65x4gr-u128-g0 | bias4 | R40 | D | D02 | d768 | ctx65k | F373 | K199/14897 | succeeded |
| cg169-cond65-d768-65x4gr-u128-g4 | bias4 | R40 | D | D02 | d768 | ctx65k | F385 | K199/14897 | succeeded |
| cg169-cond65-d768-65x4gr-u128-t32 | bias4 | R40 | D | D02 | d768 | ctx65k | F386 | K199/14897 | succeeded |
| cg169-cond65-d768-65x4gr-u128-t8 | bias4 | R40 | D | D02 | d768 | ctx65k | F387 | K199/14897 | succeeded |
| cg169-condb262-d1536-262x4-u256-a | eval19 | R34 | D | D15 | d1536 | ctx262k | F430 | K72/121887 | succeeded |
| cg169-condb262-d2048-65ih-a | eval19 | R21 | D | D15 | d2048 | ctx262k | F343 | K103/224884 | succeeded |
| cg169-condcrossbooks262-d2048-262x16dir-u128-tok | train54 | R18 | D | D07 | d2048 | ctx262k | F339 | K95/225012 | succeeded |
| cg169-condcrossbooks262-d2048-262x16dir-u64-tok | train54 | R18 | D | D07 | d2048 | ctx262k | F339 | K95/224948 | succeeded |
| cg169-condcrossbooks262-d2048-262x16dirmean-u128-tok | train54 | R18 | TM | D07 | d2048 | ctx262k | F522 | K95/225012 | running |
| cg169-condcrossbooks262-d2048-262x16dirmean-u64-tok | train54 | R18 | TM | D07 | d2048 | ctx262k | F518 | K95/224948 | running |
| cg169-condcrossbooks262-d2048-262x16ih-u128-all62-tok | train51 | R18 | Z | D07 | d2048 | ctx262k | F99 | K96/225012 | succeeded |
| cg169-condcrossbooks262-d2048-262x16ihmean-u128-tok | train54 | R18 | TM | D07 | d2048 | ctx262k | F522 | K96/225012 | succeeded |
| cg169-condcrossbooks262-d2048-65dir-tok | train54 | R18 | D | D07 | d2048 | ctx262k | F339 | K104/224884 | succeeded |
| cg169-condcrossbooks262-d2048-65ih-tok | train34 | R20 | D | D07 | d2048 | ctx262k | F341 | K103/224884 | succeeded |
| cg169-condcrossbooks65-d2048-65x16g-u1024-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F342 | K103/223860 | succeeded |
| cg169-condcrossbooks65-d2048-65x16g-u2048-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F342 | K103/224884 | succeeded |
| cg169-condcrossbooks65-d2048-65x16g-u512-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F342 | K106/223348 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u1850-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F342 | K101/222638 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u2048-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F342 | K101/222836 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u2362-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F342 | K104/223150 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u3072-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F342 | K104/223860 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u3386-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F342 | K104/224174 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u4096-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F342 | K104/224884 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u4352-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F342 | K107/225140 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u4608-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F342 | K107/225396 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u4864-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F342 | K107/225652 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u512-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F342 | K101/221300 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u5120-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F342 | K107/225908 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u5376-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F342 | K107/226164 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u5632-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F342 | K107/226420 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u5888-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F342 | K107/226676 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u6144-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F342 | K107/226932 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4kmean-u4096-tok | train51 | R18 | TM | D10 | d2048 | ctx65k | F512 | K104/224884 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gr-u1024-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F366 | K103/223860 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gr-u2048-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F366 | K103/224884 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gr-u512-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F366 | K106/223348 | succeeded |
| cg169-condcrossbooks65-d2048-65x4-u1024-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F429 | K110/223860 | succeeded |
| cg169-condcrossbooks65-d2048-65x4-u2048-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F429 | K110/224884 | succeeded |
| cg169-condcrossbooks65-d2048-65x4-u512-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F429 | K111/223348 | succeeded |
| cg169-condfresh262-d2048-262x16ih-u128-all62-tok | train51 | R18 | Z | D11 | d2048 | ctx262k | F100 | K96/225012 | succeeded |
| cg169-condfresh262-d2048-262x16ihmean-u128-tok | train54 | R18 | TM | D11 | d2048 | ctx262k | F523 | K96/225012 | succeeded |
| cg169-condfresh262-d2048-65dir-tok | train54 | R18 | D | D11 | d2048 | ctx262k | F348 | K104/224884 | succeeded |
| cg169-condfresh262-d2048-65ih-tok | train51 | R18 | D | D11 | d2048 | ctx262k | F351 | K103/224884 | succeeded |
| cg169-condfresh65-d2048-65x16gd4k-u4096-tok | train51 | R18 | D | D12 | d2048 | ctx65k | F352 | K104/224884 | succeeded |
| cg169-condfresh65-d2048-65x16gd4k-u4608-tok | train56 | R18 | D | D12 | d2048 | ctx65k | F352 | K107/225396 | succeeded |
| cg169-condfresh65-d2048-65x16gd4k-u5120-tok | train56 | R18 | D | D12 | d2048 | ctx65k | F352 | K107/225908 | succeeded |
| cg169-condfresh65-d2048-65x16gd4k-u5632-tok | train56 | R18 | D | D12 | d2048 | ctx65k | F352 | K107/226420 | succeeded |
| cg169-condfresh65-d2048-65x16gd4k-u6144-tok | train56 | R18 | D | D12 | d2048 | ctx65k | F352 | K107/226932 | succeeded |
| cg169-condfresh65-d2048-65x16gd4kmean-u4096-tok | train51 | R18 | TM | D12 | d2048 | ctx65k | F515 | K104/224884 | succeeded |
| cg169-condfresh65-d2048-65x16gd4kmean-u5120-tok | train56 | R18 | TM | D12 | d2048 | ctx65k | F529 | K107/225908 | succeeded |
| cg169-condfresh65-d2048-65x16gd4kmean-u6144-tok | train56 | R18 | TM | D12 | d2048 | ctx65k | F535 | K107/226932 | succeeded |
| cg169-condh65-d1024-65x16gsr-u1429-tok | bias7 | R40 | D | D14 | d1024 | ctx65k | F368 | K33/40941 | succeeded |
| cg169-condh65-d1024-65x4s-u1429-tok | bias7 | R40 | D | D14 | d1024 | ctx65k | F433 | K56/40941 | succeeded |
| cg169-condh65-d2048-65x16gr-u1024-tok | bias7 | R20 | D | D14 | d2048 | ctx65k | F368 | K103/223860 | succeeded |
| cg169-condh65-d2048-65x16gr-u128-tok | bias7 | R20 | D | D14 | d2048 | ctx65k | F368 | K106/222964 | succeeded |
| cg169-condh65-d2048-65x16gr-u2048-tok | bias7 | R20 | D | D14 | d2048 | ctx65k | F368 | K103/224884 | succeeded |
| cg169-condh65-d2048-65x16gr-u512-tok | bias7 | R20 | D | D14 | d2048 | ctx65k | F368 | K106/223348 | succeeded |
| cg169-condh65-d2048-65x4-u512-tok | bias7 | R20 | D | D14 | d2048 | ctx65k | F433 | K111/223348 | succeeded |
| cg169-condh65-d768-65x16gr-u534-tok | bias7 | R40 | D | D14 | d768 | ctx65k | F368 | K191/15303 | succeeded |
| cg169-condh65-d768-65x4-u534-tok | bias7 | R40 | D | D14 | d768 | ctx65k | F433 | K210/15303 | succeeded |
| cg169-condnewbooks262-d2048-262x16ih-u128-all62-tok | train51 | R18 | Z | D16 | d2048 | ctx262k | F99 | K96/225012 | succeeded |
| cg169-condnewbooks262-d2048-262x16ihmean-u128-tok | train54 | R18 | TM | D16 | d2048 | ctx262k | F522 | K96/225012 | succeeded |
| cg169-condnewbooks262-d2048-65dir-tok | train54 | R18 | D | D16 | d2048 | ctx262k | F339 | K104/224884 | succeeded |
| cg169-condnewbooks262-d2048-65ih-tok | train51 | R18 | D | D16 | d2048 | ctx262k | F341 | K103/224884 | succeeded |
| cg169-condnewbooks65-d2048-65x16gd4k-u4096-tok | train51 | R18 | D | D17 | d2048 | ctx65k | F342 | K104/224884 | succeeded |
| cg169-condnewbooks65-d2048-65x16gd4k-u4608-tok | train56 | R18 | D | D17 | d2048 | ctx65k | F342 | K107/225396 | succeeded |
| cg169-condnewbooks65-d2048-65x16gd4k-u5120-tok | train56 | R18 | D | D17 | d2048 | ctx65k | F342 | K107/225908 | succeeded |
| cg169-condnewbooks65-d2048-65x16gd4k-u5632-tok | train56 | R18 | D | D17 | d2048 | ctx65k | F342 | K107/226420 | succeeded |
| cg169-condnewbooks65-d2048-65x16gd4k-u6144-tok | train56 | R18 | D | D17 | d2048 | ctx65k | F342 | K107/226932 | succeeded |
| cg169-condnewbooks65-d2048-65x16gd4kmean-u4096-tok | train51 | R18 | TM | D17 | d2048 | ctx65k | F512 | K104/224884 | succeeded |
| cg169-condnewbooks65-d2048-65x16gd4kmean-u5120-tok | train56 | R18 | TM | D17 | d2048 | ctx65k | F526 | K107/225908 | succeeded |
| cg169-condnewbooks65-d2048-65x16gd4kmean-u6144-tok | train56 | R18 | TM | D17 | d2048 | ctx65k | F532 | K107/226932 | succeeded |
| cg169-condp65-d1024-65x16gsr-u1429-tok | bias7 | R40 | D | D21 | d1024 | ctx65k | F406 | K33/40941 | succeeded |
| cg169-condp65-d1024-65x4s-u1429-tok | bias7 | R40 | D | D21 | d1024 | ctx65k | F459 | K56/40941 | succeeded |
| cg169-condp65-d2048-65x16gr-u1024-tok | bias7 | R20 | D | D21 | d2048 | ctx65k | F406 | K103/223860 | succeeded |
| cg169-condp65-d2048-65x16gr-u128-tok | bias7 | R20 | D | D21 | d2048 | ctx65k | F406 | K106/222964 | succeeded |
| cg169-condp65-d2048-65x16gr-u2048-tok | bias7 | R20 | D | D21 | d2048 | ctx65k | F406 | K103/224884 | succeeded |
| cg169-condp65-d2048-65x16gr-u512-tok | bias7 | R20 | D | D21 | d2048 | ctx65k | F406 | K106/223348 | succeeded |
| cg169-condp65-d2048-65x4-u512-tok | bias7 | R20 | D | D21 | d2048 | ctx65k | F459 | K111/223348 | succeeded |
| cg169-condp65-d768-65x16gr-u534-tok | bias7 | R40 | D | D21 | d768 | ctx65k | F406 | K191/15303 | succeeded |
| cg169-condp65-d768-65x4-u534-tok | bias7 | R40 | D | D21 | d768 | ctx65k | F459 | K210/15303 | succeeded |
| cg169-condproject262-d2048-262x16dir-u128-tok | train54 | R18 | D | D22 | d2048 | ctx262k | F348 | K95/225012 | succeeded |
| cg169-condproject262-d2048-262x16dir-u64-tok | train54 | R18 | D | D22 | d2048 | ctx262k | F348 | K95/224948 | succeeded |
| cg169-condproject262-d2048-262x16dirmean-u128-tok | train54 | R18 | TM | D22 | d2048 | ctx262k | F523 | K95/225012 | running |
| cg169-condproject262-d2048-262x16dirmean-u64-tok | train54 | R18 | TM | D22 | d2048 | ctx262k | F519 | K95/224948 | succeeded |
| cg169-condproject262-d2048-262x16ih-u128-all62-tok | train51 | R18 | Z | D22 | d2048 | ctx262k | F100 | K96/225012 | succeeded |
| cg169-condproject262-d2048-262x16ihmean-u128-tok | train54 | R18 | TM | D22 | d2048 | ctx262k | F523 | K96/225012 | succeeded |
| cg169-condproject262-d2048-65dir-tok | train54 | R18 | D | D22 | d2048 | ctx262k | F348 | K104/224884 | succeeded |
| cg169-condproject262-d2048-65ih-tok | train34 | R20 | D | D22 | d2048 | ctx262k | F351 | K103/224884 | succeeded |
| cg169-condproject65-d2048-65x16g-u1024-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F352 | K103/223860 | succeeded |
| cg169-condproject65-d2048-65x16g-u2048-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F352 | K103/224884 | succeeded |
| cg169-condproject65-d2048-65x16g-u512-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F352 | K106/223348 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u1850-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F352 | K101/222638 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u2048-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F352 | K101/222836 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u2362-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F352 | K104/223150 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u3072-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F352 | K104/223860 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u3386-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F352 | K104/224174 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u4096-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F352 | K104/224884 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u4352-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F352 | K107/225140 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u4608-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F352 | K107/225396 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u4864-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F352 | K107/225652 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u512-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F352 | K101/221300 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u5120-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F352 | K107/225908 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u5376-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F352 | K107/226164 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u5632-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F352 | K107/226420 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u5888-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F352 | K107/226676 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u6144-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F352 | K107/226932 | succeeded |
| cg169-condproject65-d2048-65x16gd4kmean-u4096-tok | train51 | R18 | TM | D25 | d2048 | ctx65k | F515 | K104/224884 | succeeded |
| cg169-condproject65-d2048-65x16gr-u1024-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F409 | K103/223860 | succeeded |
| cg169-condproject65-d2048-65x16gr-u2048-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F409 | K103/224884 | succeeded |
| cg169-condproject65-d2048-65x16gr-u512-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F409 | K106/223348 | succeeded |
| cg169-condproject65-d2048-65x4-u1024-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F463 | K110/223860 | succeeded |
| cg169-condproject65-d2048-65x4-u2048-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F463 | K110/224884 | succeeded |
| cg169-condproject65-d2048-65x4-u512-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F463 | K111/223348 | succeeded |
| cg169-condrb262-d2048-65ih-a | eval19 | R21 | D | D26 | d2048 | ctx262k | F341 | K103/224884 | succeeded |
| cg169-cost-d2048-65x16gr-u512-a | train25 | R20 | W | D02 | d2048 | ctx65k | F358 | K106/223348 | succeeded |
| cg169-crossbooks262-d1024-262x16chunk-u64-a | train56 | R28 | M | D07 | d1024 | ctx262k | F336 | K10/31128 | succeeded |
| cg169-crossbooks262-d1024-262x16chunkmean-u64-a | train56 | R28 | TM | D07 | d1024 | ctx262k | F548 | K10/31128 | succeeded |
| cg169-crossbooks262-d1024-262x16contrast-u64-g125-a | train58 | R35 | HC | D07 | d1024 | ctx262k | F551 | K07/31128 | succeeded |
| cg169-crossbooks262-d1024-262x16dir-u128-a | train54 | R28 | M | D07 | d1024 | ctx262k | F336 | K07/31192 | succeeded |
| cg169-crossbooks262-d1024-262x16dir-u16-a | train54 | R28 | M | D07 | d1024 | ctx262k | F336 | K07/31080 | succeeded |
| cg169-crossbooks262-d1024-262x16dir-u2-a | train54 | R28 | M | D07 | d1024 | ctx262k | F336 | K07/31066 | succeeded |
| cg169-crossbooks262-d1024-262x16dir-u254-a | train54 | R28 | M | D07 | d1024 | ctx262k | F336 | K07/31318 | succeeded |
| cg169-crossbooks262-d1024-262x16dir-u32-a | train54 | R28 | M | D07 | d1024 | ctx262k | F336 | K07/31096 | succeeded |
| cg169-crossbooks262-d1024-262x16dir-u4-a | train54 | R28 | M | D07 | d1024 | ctx262k | F336 | K07/31068 | succeeded |
| cg169-crossbooks262-d1024-262x16dir-u64-a | train54 | R28 | M | D07 | d1024 | ctx262k | F336 | K07/31128 | succeeded |
| cg169-crossbooks262-d1024-262x16dir-u8-a | train54 | R28 | M | D07 | d1024 | ctx262k | F336 | K07/31072 | succeeded |
| cg169-crossbooks262-d1024-262x16dirmean-u254-a | train54 | R28 | TM | D07 | d1024 | ctx262k | F568 | K07/31318 | succeeded |
| cg169-crossbooks262-d1024-262x16dirmean-u64-a | train54 | R28 | TM | D07 | d1024 | ctx262k | F548 | K07/31128 | succeeded |
| cg169-crossbooks262-d1024-262x16focus-u64-a | train70 | R28 | M | D07 | d1024 | ctx262k | F336 | K12/31128 | succeeded |
| cg169-crossbooks262-d1024-262x16focusmean-u64-a | train70 | R28 | TM | D07 | d1024 | ctx262k | F548 | K12/31128 | succeeded |
| cg169-crossbooks262-d1024-262x16half-u64-a | train70 | R28 | M | D07 | d1024 | ctx262k | F336 | K11/31128 | succeeded |
| cg169-crossbooks262-d1024-262x16halfmean-u64-a | train70 | R28 | TM | D07 | d1024 | ctx262k | F548 | K11/31128 | succeeded |
| cg169-crossbooks262-d1024-262x16pool-u64-a | train65 | R28 | M | D07 | d1024 | ctx262k | F336 | K13/31128 | succeeded |
| cg169-crossbooks262-d1024-262x16poolmean-u64-a | train65 | R28 | TM | D07 | d1024 | ctx262k | F548 | K13/31128 | succeeded |
| cg169-crossbooks262-d1024-262x16reverse-u64-a | train69 | R28 | M | D07 | d1024 | ctx262k | F336 | K47/31181 | succeeded |
| cg169-crossbooks262-d1024-262x16reversealignedmean-u64-a | train69 | R28 | TM | D07 | d1024 | ctx262k | F553 | K47/31181 | succeeded |
| cg169-crossbooks262-d1024-262x16reversemean-u64-a | train69 | R28 | TM | D07 | d1024 | ctx262k | F571 | K47/31181 | succeeded |
| cg169-crossbooks262-d1024-262x16split-u64-a | train61 | R28 | M | D07 | d1024 | ctx262k | F336 | K09/31181 | succeeded |
| cg169-crossbooks262-d1024-262x16splitalignedlightmean-u64-a | train76 | R28 | SW | D07 | d1024 | ctx262k | F562 | K09/31181 | succeeded |
| cg169-crossbooks262-d1024-262x16splitalignedmean-u44-a | train75 | R29 | TM | D07 | d1024 | ctx262k | F556 | K06/31144 | succeeded |
| cg169-crossbooks262-d1024-262x16splitalignedmean-u64-a | train62 | R28 | TM | D07 | d1024 | ctx262k | F562 | K09/31181 | succeeded |
| cg169-crossbooks262-d1024-262x16splitcutmean-u44-a | train78 | R29 | TM | D07 | d1024 | ctx262k | F556 | K05/31144 | succeeded |
| cg169-crossbooks262-d1024-262x16splitmean-u64-a | train61 | R28 | TM | D07 | d1024 | ctx262k | F574 | K09/31181 | succeeded |
| cg169-crossbooks262-d1024-262x16transfer-u64-cut-g100-a | train60 | R35 | HT | D07 | d1024 | ctx262k | F542 | K07/31128 | succeeded |
| cg169-crossbooks262-d1024-262x16transfer-u64-cut-g50-a | train60 | R35 | HT | D07 | d1024 | ctx262k | F539 | K07/31128 | succeeded |
| cg169-crossbooks262-d1024-262x16transfer-u64-matched-g50-a | train60 | R35 | HT | D07 | d1024 | ctx262k | F545 | K07/31128 | succeeded |
| cg169-crossbooks262-d1024-65dir-a | train54 | R28 | M | D07 | d1024 | ctx262k | F336 | K45/31064 | succeeded |
| cg169-crossbooks262-d1024-65dir-u768-a | train54 | R28 | M | D07 | d1024 | ctx262k | F336 | K45/31320 | succeeded |
| cg169-crossbooks262-d1024-65matched-u22-a | train78 | R29 | M | D07 | d1024 | ctx262k | F336 | K42/31122 | succeeded |
| cg169-crossbooks262-d1024-65matched-u64-a | train57 | R28 | M | D07 | d1024 | ctx262k | F336 | K44/31234 | succeeded |
| cg169-crossbooks262-d1024-65matchedlightmean-u64-a | train76 | R28 | SW | D07 | d1024 | ctx262k | F565 | K44/31234 | succeeded |
| cg169-crossbooks262-d1024-65matchedmean-u44-a | train75 | R29 | TM | D07 | d1024 | ctx262k | F560 | K42/31181 | succeeded |
| cg169-crossbooks262-d1024-65matchedmean-u64-a | train57 | R28 | TM | D07 | d1024 | ctx262k | F565 | K44/31234 | succeeded |
| cg169-crossbooks262-d1536-262x16chunk-u128-a | train56 | R35 | M | D07 | d1536 | ctx262k | F336 | K66/92559 | succeeded |
| cg169-crossbooks262-d1536-262x16chunk-u64-a | train56 | R35 | M | D07 | d1536 | ctx262k | F336 | K66/92495 | succeeded |
| cg169-crossbooks262-d1536-262x16chunkmean-u128-a | train56 | R35 | TM | D07 | d1536 | ctx262k | F610 | K66/92559 | succeeded |
| cg169-crossbooks262-d1536-262x16chunkmean-u64-a | train56 | R35 | TM | D07 | d1536 | ctx262k | F600 | K66/92495 | succeeded |
| cg169-crossbooks262-d1536-262x16contrast-u64-g125-a | train58 | R18 | HC | D07 | d1536 | ctx262k | F603 | K70/92495 | succeeded |
| cg169-crossbooks262-d1536-262x16dir-u128-a | train54 | R35 | M | D07 | d1536 | ctx262k | F336 | K70/92559 | succeeded |
| cg169-crossbooks262-d1536-262x16dir-u16-a | train54 | R35 | M | D07 | d1536 | ctx262k | F336 | K70/92447 | succeeded |
| cg169-crossbooks262-d1536-262x16dir-u256-a | train54 | R35 | M | D07 | d1536 | ctx262k | F336 | K70/92687 | succeeded |
| cg169-crossbooks262-d1536-262x16dir-u32-a | train54 | R35 | M | D07 | d1536 | ctx262k | F336 | K70/92463 | succeeded |
| cg169-crossbooks262-d1536-262x16dir-u4-a | train54 | R35 | M | D07 | d1536 | ctx262k | F336 | K70/92435 | succeeded |
| cg169-crossbooks262-d1536-262x16dir-u512-a | train54 | R35 | M | D07 | d1536 | ctx262k | F336 | K70/92943 | succeeded |
| cg169-crossbooks262-d1536-262x16dir-u64-a | train54 | R35 | M | D07 | d1536 | ctx262k | F336 | K70/92495 | succeeded |
| cg169-crossbooks262-d1536-262x16dir-u754-a | train54 | R35 | M | D07 | d1536 | ctx262k | F336 | K70/93185 | succeeded |
| cg169-crossbooks262-d1536-262x16dir-u8-a | train54 | R35 | M | D07 | d1536 | ctx262k | F336 | K70/92439 | succeeded |
| cg169-crossbooks262-d1536-262x16dirmean-u128-a | train54 | R35 | TM | D07 | d1536 | ctx262k | F610 | K70/92559 | succeeded |
| cg169-crossbooks262-d1536-262x16dirmean-u64-a | train54 | R35 | TM | D07 | d1536 | ctx262k | F600 | K70/92495 | succeeded |
| cg169-crossbooks262-d1536-262x16dirmean-u754-a | train54 | R35 | TM | D07 | d1536 | ctx262k | F640 | K70/93185 | succeeded |
| cg169-crossbooks262-d1536-262x16pool-u64-a | train65 | R35 | M | D07 | d1536 | ctx262k | F336 | K68/92495 | succeeded |
| cg169-crossbooks262-d1536-262x16poolmean-u64-a | train65 | R35 | TM | D07 | d1536 | ctx262k | F600 | K68/92495 | succeeded |
| cg169-crossbooks262-d1536-262x16reverse-u64-a | train69 | R35 | M | D07 | d1536 | ctx262k | F336 | K82/92545 | succeeded |
| cg169-crossbooks262-d1536-262x16reversealignedmean-u64-a | train69 | R35 | TM | D07 | d1536 | ctx262k | F606 | K82/92545 | succeeded |
| cg169-crossbooks262-d1536-262x16reversemean-u64-a | train69 | R35 | TM | D07 | d1536 | ctx262k | F634 | K82/92545 | succeeded |
| cg169-crossbooks262-d1536-262x16split-u128-a | train61 | R35 | M | D07 | d1536 | ctx262k | F336 | K69/92659 | succeeded |
| cg169-crossbooks262-d1536-262x16split-u64-a | train61 | R35 | M | D07 | d1536 | ctx262k | F336 | K67/92545 | succeeded |
| cg169-crossbooks262-d1536-262x16splitalignedlightmean-u128-a | train76 | R35 | SW | D07 | d1536 | ctx262k | F625 | K69/92659 | succeeded |
| cg169-crossbooks262-d1536-262x16splitalignedmean-u128-a | train62 | R35 | TM | D07 | d1536 | ctx262k | F625 | K69/92659 | succeeded |
| cg169-crossbooks262-d1536-262x16splitalignedmean-u64-a | train62 | R35 | TM | D07 | d1536 | ctx262k | F613 | K67/92545 | succeeded |
| cg169-crossbooks262-d1536-262x16splitmean-u128-a | train61 | R35 | TM | D07 | d1536 | ctx262k | F646 | K69/92659 | succeeded |
| cg169-crossbooks262-d1536-262x16splitmean-u64-a | train61 | R35 | TM | D07 | d1536 | ctx262k | F637 | K67/92545 | succeeded |
| cg169-crossbooks262-d1536-262x16transfer-u64-cut-g100-a | train60 | R18 | HT | D07 | d1536 | ctx262k | F590 | K70/92495 | succeeded |
| cg169-crossbooks262-d1536-262x16transfer-u64-cut-g50-a | train60 | R18 | HT | D07 | d1536 | ctx262k | F587 | K70/92495 | succeeded |
| cg169-crossbooks262-d1536-262x16transfer-u64-matched-g50-a | train60 | R18 | HT | D07 | d1536 | ctx262k | F593 | K70/92495 | succeeded |
| cg169-crossbooks262-d1536-65dir-a | train54 | R35 | M | D07 | d1536 | ctx262k | F336 | K76/92431 | succeeded |
| cg169-crossbooks262-d1536-65dir-u1792-a | train54 | R35 | M | D07 | d1536 | ctx262k | F336 | K76/92559 | succeeded |
| cg169-crossbooks262-d1536-65dir-u2048-a | train54 | R35 | M | D07 | d1536 | ctx262k | F336 | K76/92815 | succeeded |
| cg169-crossbooks262-d1536-65matched-u128-a | train57 | R35 | M | D07 | d1536 | ctx262k | F336 | K75/92758 | succeeded |
| cg169-crossbooks262-d1536-65matched-u64-a | train57 | R35 | M | D07 | d1536 | ctx262k | F336 | K75/92595 | succeeded |
| cg169-crossbooks262-d1536-65matchedlightmean-u128-a | train76 | R35 | SW | D07 | d1536 | ctx262k | F631 | K75/92758 | succeeded |
| cg169-crossbooks262-d1536-65matchedmean-u128-a | train57 | R35 | TM | D07 | d1536 | ctx262k | F631 | K75/92758 | succeeded |
| cg169-crossbooks262-d1536-65matchedmean-u64-a | train57 | R35 | TM | D07 | d1536 | ctx262k | F621 | K75/92595 | succeeded |
| cg169-crossbooks262-d2048-262x16dir-u16-a | train54 | R18 | M | D07 | d2048 | ctx262k | F336 | K95/224900 | succeeded |
| cg169-crossbooks262-d2048-262x16dir-u32-a | train54 | R18 | M | D07 | d2048 | ctx262k | F336 | K95/224916 | succeeded |
| cg169-crossbooks262-d2048-262x16dir-u8-a | train54 | R18 | M | D07 | d2048 | ctx262k | F336 | K95/224892 | succeeded |
| cg169-crossbooks262-d2048-262x16ih-u128-a | eval11 | R20 | M | D07 | d2048 | ctx262k | F326 | K96/225012 | succeeded |
| cg169-crossbooks262-d2048-262x16ih-u32-a | eval11 | R20 | M | D07 | d2048 | ctx262k | F326 | K99/224916 | succeeded |
| cg169-crossbooks262-d768-262x16chunk-u64-a | train56 | R24 | M | D07 | d768 | ctx262k | F336 | K144/11740 | succeeded |
| cg169-crossbooks262-d768-262x16chunkmean-u64-a | train56 | R24 | TM | D07 | d768 | ctx262k | F483 | K144/11740 | succeeded |
| cg169-crossbooks262-d768-262x16contrast-u64-g125-a | train58 | R28 | HC | D07 | d768 | ctx262k | F487 | K147/11740 | succeeded |
| cg169-crossbooks262-d768-262x16contrast-u64-g150-a | train58 | R28 | HC | D07 | d768 | ctx262k | F490 | K147/11740 | succeeded |
| cg169-crossbooks262-d768-262x16dir-u1-a | train54 | R24 | M | D07 | d768 | ctx262k | F336 | K147/11677 | succeeded |
| cg169-crossbooks262-d768-262x16dir-u16-a | train54 | R24 | M | D07 | d768 | ctx262k | F336 | K147/11692 | succeeded |
| cg169-crossbooks262-d768-262x16dir-u2-a | train54 | R24 | M | D07 | d768 | ctx262k | F336 | K147/11678 | succeeded |
| cg169-crossbooks262-d768-262x16dir-u32-a | train54 | R24 | M | D07 | d768 | ctx262k | F336 | K147/11708 | succeeded |
| cg169-crossbooks262-d768-262x16dir-u4-a | train54 | R24 | M | D07 | d768 | ctx262k | F336 | K147/11680 | succeeded |
| cg169-crossbooks262-d768-262x16dir-u64-a | train54 | R24 | M | D07 | d768 | ctx262k | F336 | K147/11740 | succeeded |
| cg169-crossbooks262-d768-262x16dir-u8-a | train54 | R24 | M | D07 | d768 | ctx262k | F336 | K147/11684 | succeeded |
| cg169-crossbooks262-d768-262x16dir-u95-a | train54 | R24 | M | D07 | d768 | ctx262k | F336 | K147/11771 | succeeded |
| cg169-crossbooks262-d768-262x16dirmean-u64-a | train54 | R24 | TM | D07 | d768 | ctx262k | F483 | K147/11740 | succeeded |
| cg169-crossbooks262-d768-262x16dirmean-u95-a | train54 | R24 | TM | D07 | d768 | ctx262k | F497 | K147/11771 | succeeded |
| cg169-crossbooks262-d768-262x16reverse-u64-a | train69 | R24 | M | D07 | d768 | ctx262k | F336 | K195/11791 | succeeded |
| cg169-crossbooks262-d768-262x16reversealignedmean-u64-a | train69 | R24 | TM | D07 | d768 | ctx262k | F494 | K195/11791 | succeeded |
| cg169-crossbooks262-d768-262x16reversemean-u64-a | train69 | R24 | TM | D07 | d768 | ctx262k | F505 | K195/11791 | succeeded |
| cg169-crossbooks262-d768-262x16split-u64-a | train61 | R24 | M | D07 | d768 | ctx262k | F336 | K143/11791 | succeeded |
| cg169-crossbooks262-d768-262x16splitalignedmean-u16-a | train75 | R24 | TM | D07 | d768 | ctx262k | F468 | K145/11705 | succeeded |
| cg169-crossbooks262-d768-262x16splitalignedmean-u64-a | train62 | R24 | TM | D07 | d768 | ctx262k | F499 | K143/11791 | succeeded |
| cg169-crossbooks262-d768-262x16splitcutmean-u16-a | train78 | R24 | TM | D07 | d768 | ctx262k | F468 | K146/11705 | succeeded |
| cg169-crossbooks262-d768-262x16splitmean-u64-a | train61 | R24 | TM | D07 | d768 | ctx262k | F508 | K143/11791 | succeeded |
| cg169-crossbooks262-d768-262x16transfer-u64-cut-g100-a | train60 | R28 | HT | D07 | d768 | ctx262k | F477 | K147/11740 | succeeded |
| cg169-crossbooks262-d768-262x16transfer-u64-cut-g50-a | train60 | R28 | HT | D07 | d768 | ctx262k | F474 | K147/11740 | succeeded |
| cg169-crossbooks262-d768-262x16transfer-u64-matched-g50-a | train60 | R28 | HT | D07 | d768 | ctx262k | F480 | K147/11740 | succeeded |
| cg169-crossbooks262-d768-65dir-a | train54 | R24 | M | D07 | d768 | ctx262k | F336 | K194/11676 | succeeded |
| cg169-crossbooks262-d768-65dir-u384-a | train54 | R24 | M | D07 | d768 | ctx262k | F336 | K194/11804 | succeeded |
| cg169-crossbooks262-d768-65dir-u512-a | train54 | R24 | M | D07 | d768 | ctx262k | F336 | K194/11932 | succeeded |
| cg169-crossbooks262-d768-65matched-u64-a | train57 | R24 | M | D07 | d768 | ctx262k | F336 | K188/11842 | succeeded |
| cg169-crossbooks262-d768-65matched-u8-a | train78 | R24 | M | D07 | d768 | ctx262k | F336 | K185/11697 | succeeded |
| cg169-crossbooks262-d768-65matchedmean-u16-a | train75 | R24 | TM | D07 | d768 | ctx262k | F472 | K185/11718 | succeeded |
| cg169-crossbooks262-d768-65matchedmean-u64-a | train57 | R24 | TM | D07 | d768 | ctx262k | F502 | K188/11842 | succeeded |
| cg169-crossbooks262-q08-tok | eval19 | R41 | M | D07 | 0.8B | qwen | F424 | – | succeeded |
| cg169-crossbooks262-q2b-tok | eval19 | R41 | M | D07 | 2B | qwen | F425 | – | succeeded |
| cg169-crossbooks262-q35-tok | eval19 | R17 | M | D07 | 35B-A3B | qwen | F424 | – | succeeded |
| cg169-crossbooks65-q2b-tok | eval19 | R41 | M | D10 | 2B | qwen | F426 | – | succeeded |
| cg169-e16-d1024-16-a | eval1 | R40 | M | D01 | d1024 | ctx16k | – | – | failed |
| cg169-e16-d1024-16-b | eval2 | R40 | M | D01 | d1024 | ctx16k | F12 | – | succeeded |
| cg169-e16-d1024-262-a | eval1 | R40 | M | D01 | d1024 | ctx262k | – | – | failed |
| cg169-e16-d1024-262-b | eval2 | R40 | M | D01 | d1024 | ctx262k | F12 | – | succeeded |
| cg169-e16-d1024-4-a | eval1 | R40 | M | D01 | d1024 | ctx4k | – | – | failed |
| cg169-e16-d1024-4-b | eval2 | R40 | M | D01 | d1024 | ctx4k | F12 | – | succeeded |
| cg169-e16-d1024-4q148-a | eval1 | R40 | M | D01 | d1024 | ctx4k | F323 | – | failed |
| cg169-e16-d1024-4q148-b | eval2 | R40 | M | D01 | d1024 | ctx4k | F324 | – | succeeded |
| cg169-e16-d1024-65-a | eval1 | R40 | M | D01 | d1024 | ctx65k | – | – | failed |
| cg169-e16-d1024-65-b | eval2 | R40 | M | D01 | d1024 | ctx65k | F12 | – | succeeded |
| cg169-e16-d1536-16-a | eval5 | R32 | M | D01 | d1536 | ctx16k | F12 | – | succeeded |
| cg169-e16-d1536-262-a | eval5 | R32 | M | D01 | d1536 | ctx262k | F12 | – | succeeded |
| cg169-e16-d1536-4-a | eval3 | R32 | M | D01 | d1536 | ctx4k | F12 | – | succeeded |
| cg169-e16-d1536-4q148-a | eval3 | R32 | M | D01 | d1536 | ctx4k | F324 | – | succeeded |
| cg169-e16-d1536-65-a | eval5 | R32 | M | D01 | d1536 | ctx65k | F12 | – | succeeded |
| cg169-e16-d2048-4-a | eval3 | R20 | M | D01 | d2048 | ctx4k | – | – | succeeded |
| cg169-e16-d2048-4q148-a | eval6 | R20 | M | D01 | d2048 | ctx4k | F323 | – | succeeded |
| cg169-e16-d512-16-a | eval1 | R40 | M | D01 | d512 | ctx16k | – | – | succeeded |
| cg169-e16-d512-262-a | eval1 | R40 | M | D01 | d512 | ctx262k | – | – | succeeded |
| cg169-e16-d512-4-a | eval1 | R40 | M | D01 | d512 | ctx4k | – | – | succeeded |
| cg169-e16-d512-4q148-a | eval1 | R40 | M | D01 | d512 | ctx4k | F323 | – | succeeded |
| cg169-e16-d512-65-a | eval1 | R40 | M | D01 | d512 | ctx65k | – | – | succeeded |
| cg169-e16-d768-16-a | eval1 | R40 | M | D01 | d768 | ctx16k | – | – | succeeded |
| cg169-e16-d768-262-a | eval1 | R40 | M | D01 | d768 | ctx262k | – | – | succeeded |
| cg169-e16-d768-4-a | eval1 | R40 | M | D01 | d768 | ctx4k | – | – | succeeded |
| cg169-e16-d768-4q148-a | eval1 | R40 | M | D01 | d768 | ctx4k | F323 | – | succeeded |
| cg169-e16-d768-65-a | eval1 | R40 | M | D01 | d768 | ctx65k | – | – | succeeded |
| cg169-e16-q08-a | eval1 | R42 | M | D01 | 0.8B | qwen | – | – | failed |
| cg169-e16-q08-b | eval1 | R41 | M | D01 | 0.8B | qwen | – | – | failed |
| cg169-e16-q08-c | eval2 | R41 | M | D01 | 0.8B | qwen | – | – | succeeded |
| cg169-e16-q2b-a | eval2 | R27 | M | D01 | 2B | qwen | – | – | succeeded |
| cg169-e16-q35-a | eval7 | R16 | M | D01 | 35B-A3B | qwen | F08 | – | succeeded |
| cg169-e16-q9b-a | eval2 | R27 | M | D01 | 9B | qwen | – | – | succeeded |
| cg169-e65-d1024-16-a | eval4 | R40 | M | D02 | d1024 | ctx16k | F443 | – | succeeded |
| cg169-e65-d1024-262-a | eval4 | R40 | M | D02 | d1024 | ctx262k | F443 | – | succeeded |
| cg169-e65-d1024-4-a | eval4 | R40 | M | D02 | d1024 | ctx4k | F443 | – | succeeded |
| cg169-e65-d1024-65-a | eval4 | R40 | M | D02 | d1024 | ctx65k | F443 | – | succeeded |
| cg169-e65-d1536-16-a | eval5 | R32 | M | D02 | d1536 | ctx16k | F443 | – | succeeded |
| cg169-e65-d1536-262-a | eval5 | R32 | M | D02 | d1536 | ctx262k | F443 | – | succeeded |
| cg169-e65-d1536-4-a | eval4 | R32 | M | D02 | d1536 | ctx4k | F443 | – | succeeded |
| cg169-e65-d1536-65-a | eval5 | R32 | M | D02 | d1536 | ctx65k | F443 | – | succeeded |
| cg169-e65-d2048-4-a | eval4 | R20 | M | D02 | d2048 | ctx4k | F443 | – | succeeded |
| cg169-e65-d512-16-a | eval2 | R40 | M | D02 | d512 | ctx16k | F443 | – | succeeded |
| cg169-e65-d512-262-a | eval2 | R40 | M | D02 | d512 | ctx262k | F443 | – | succeeded |
| cg169-e65-d512-4-a | eval2 | R40 | M | D02 | d512 | ctx4k | F443 | – | succeeded |
| cg169-e65-d512-65-a | eval2 | R40 | M | D02 | d512 | ctx65k | F443 | – | succeeded |
| cg169-e65-d768-16-a | eval2 | R40 | M | D02 | d768 | ctx16k | F443 | – | succeeded |
| cg169-e65-d768-262-a | eval2 | R40 | M | D02 | d768 | ctx262k | F443 | – | succeeded |
| cg169-e65-d768-4-a | eval2 | R40 | M | D02 | d768 | ctx4k | F443 | – | succeeded |
| cg169-e65-d768-65-a | eval2 | R40 | M | D02 | d768 | ctx65k | F443 | – | succeeded |
| cg169-e65-q08-a | eval2 | R41 | M | D02 | 0.8B | qwen | F443 | – | failed |
| cg169-e65-q08-b | eval5 | R41 | M | D02 | 0.8B | qwen | F443 | – | succeeded |
| cg169-e65-q2b-a | eval2 | R41 | M | D02 | 2B | qwen | F443 | – | failed |
| cg169-e65-q2b-b | eval5 | R41 | M | D02 | 2B | qwen | F443 | – | succeeded |
| cg169-e65-q2b-tok | eval11 | R41 | M | D02 | 2B | qwen | F441 | – | succeeded |
| cg169-e65-q35-a | eval11 | R16 | M | D02 | 35B-A3B | qwen | F10 | – | succeeded |
| cg169-e65-q35-tok | eval11 | R16 | M | D02 | 35B-A3B | qwen | F441 | – | succeeded |
| cg169-eB262-q2b-a | eval8 | R41 | M | D15 | 2B | qwen | – | – | succeeded |
| cg169-eH16-d2048-16x16g-u2048-a | eval11 | R20 | M | D13 | d2048 | ctx16k | F316 | K92/222836 | succeeded |
| cg169-eH16-d2048-16x16g-u256-a | eval11 | R20 | M | D13 | d2048 | ctx16k | F316 | K92/221044 | succeeded |
| cg169-eH16-d2048-16x4-u2048-a | eval11 | R20 | M | D13 | d2048 | ctx16k | F442 | K94/222836 | succeeded |
| cg169-eH16-d2048-16x4-u256-a | eval11 | R20 | M | D13 | d2048 | ctx16k | F442 | K94/221044 | succeeded |
| cg169-eH16-q2b-a | eval11 | R41 | M | D13 | 2B | qwen | F442 | – | succeeded |
| cg169-eH16-q35-a | eval11 | R16 | M | D13 | 35B-A3B | qwen | F442 | – | succeeded |
| cg169-eH65-q08-a | eval6 | R41 | M | D14 | 0.8B | qwen | – | – | succeeded |
| cg169-eH65-q2b-a | eval6 | R41 | M | D14 | 2B | qwen | – | – | succeeded |
| cg169-ea65-d1024-16-a | eval5 | R40 | M | D03 | d1024 | ctx16k | – | – | succeeded |
| cg169-ea65-d1024-262-a | eval5 | R40 | M | D03 | d1024 | ctx262k | – | – | succeeded |
| cg169-ea65-d1024-4-a | eval5 | R40 | M | D03 | d1024 | ctx4k | – | – | succeeded |
| cg169-ea65-d1024-65-a | eval5 | R40 | M | D03 | d1024 | ctx65k | – | – | succeeded |
| cg169-ea65-d1536-16-a | eval5 | R32 | M | D03 | d1536 | ctx16k | – | – | succeeded |
| cg169-ea65-d1536-262-a | eval5 | R32 | M | D03 | d1536 | ctx262k | – | – | succeeded |
| cg169-ea65-d1536-4-a | eval5 | R32 | M | D03 | d1536 | ctx4k | – | – | succeeded |
| cg169-ea65-d1536-65-a | eval5 | R32 | M | D03 | d1536 | ctx65k | – | – | succeeded |
| cg169-ea65-d512-16-a | eval5 | R40 | M | D03 | d512 | ctx16k | – | – | succeeded |
| cg169-ea65-d512-262-a | eval5 | R40 | M | D03 | d512 | ctx262k | – | – | succeeded |
| cg169-ea65-d512-4-a | eval5 | R40 | M | D03 | d512 | ctx4k | – | – | succeeded |
| cg169-ea65-d512-65-a | eval5 | R40 | M | D03 | d512 | ctx65k | – | – | succeeded |
| cg169-ea65-d768-16-a | eval5 | R40 | M | D03 | d768 | ctx16k | – | – | succeeded |
| cg169-ea65-d768-262-a | eval5 | R40 | M | D03 | d768 | ctx262k | – | – | succeeded |
| cg169-ea65-d768-4-a | eval5 | R40 | M | D03 | d768 | ctx4k | – | – | succeeded |
| cg169-ea65-d768-65-a | eval5 | R40 | M | D03 | d768 | ctx65k | – | – | succeeded |
| cg169-ea65-q08-a | eval5 | R41 | M | D03 | 0.8B | qwen | – | – | succeeded |
| cg169-ea65-q2b-a | eval5 | R41 | M | D03 | 2B | qwen | – | – | succeeded |
| cg169-eh65-d1024-65x16gd4k-u128-a | eval11 | R40 | M | D14 | d1024 | ctx65k | F344 | K45/30680 | succeeded |
| cg169-eh65-d1024-65x16gd4kcap1p15m-u128-a | eval11 | R40 | M | D14 | d1024 | ctx65k | F344 | K27/30680 | succeeded |
| cg169-eh65-d1024-65x16gd4kcap1p35m-u128-a | eval11 | R40 | M | D14 | d1024 | ctx65k | F344 | K22/30680 | succeeded |
| cg169-eh65-d1024-65x16gd4kgattn2-u128-a | eval11 | R40 | M | D14 | d1024 | ctx65k | F344 | K24/30680 | succeeded |
| cg169-eh65-d1024-65x16gd4kgattn4-u128-a | eval11 | R40 | M | D14 | d1024 | ctx65k | F344 | K25/30680 | succeeded |
| cg169-eh65-d1024-65x16gd4kpeerhalf-u128-a | train40 | R40 | Z | D14 | d1024 | ctx65k | F86 | K28/30680 | succeeded |
| cg169-eh65-d1024-65x16gd4kqb-u128-a | eval11 | R40 | M | D14 | d1024 | ctx65k | F344 | K23/30680 | succeeded |
| cg169-eh65-d768-65x16gd4k-u128-a | eval11 | R40 | M | D14 | d768 | ctx65k | F344 | K194/11548 | succeeded |
| cg169-eh65-d768-65x16gd4kcap1p35-u128-a | eval11 | R40 | M | D14 | d768 | ctx65k | F344 | K152/11548 | succeeded |
| cg169-eh65-d768-65x16gd4kgattn2-u128-a | eval11 | R40 | M | D14 | d768 | ctx65k | F344 | K162/11548 | succeeded |
| cg169-eh65-d768-65x16gd4kgattn4-u128-a | eval11 | R40 | M | D14 | d768 | ctx65k | F344 | K163/11548 | succeeded |
| cg169-eh65-d768-65x16gd4kpeerhalf-u128-a | train40 | R40 | Z | D14 | d768 | ctx65k | F105 | K168/11548 | succeeded |
| cg169-eh65-d768-65x16gd4kqb-u128-a | eval11 | R40 | M | D14 | d768 | ctx65k | F344 | K160/11548 | succeeded |
| cg169-eh65-q2b-tok | eval11 | R41 | M | D14 | 2B | qwen | F434 | – | succeeded |
| cg169-eh65-q35-tok | eval11 | R16 | M | D14 | 35B-A3B | qwen | F434 | – | succeeded |
| cg169-ep65-d1024-65x16gd4k-u128-a | eval11 | R40 | M | D21 | d1024 | ctx65k | F349 | K45/30680 | succeeded |
| cg169-ep65-d1024-65x16gd4kcap1p15m-u128-a | eval11 | R40 | M | D21 | d1024 | ctx65k | F349 | K27/30680 | succeeded |
| cg169-ep65-d1024-65x16gd4kcap1p35m-u128-a | eval11 | R40 | M | D21 | d1024 | ctx65k | F349 | K22/30680 | succeeded |
| cg169-ep65-d1024-65x16gd4kgattn2-u128-a | eval11 | R40 | M | D21 | d1024 | ctx65k | F349 | K24/30680 | succeeded |
| cg169-ep65-d1024-65x16gd4kgattn4-u128-a | eval11 | R40 | M | D21 | d1024 | ctx65k | F349 | K25/30680 | succeeded |
| cg169-ep65-d1024-65x16gd4kpeerhalf-u128-a | train40 | R40 | Z | D21 | d1024 | ctx65k | F88 | K28/30680 | succeeded |
| cg169-ep65-d1024-65x16gd4kqb-u128-a | eval11 | R40 | M | D21 | d1024 | ctx65k | F349 | K23/30680 | succeeded |
| cg169-ep65-d768-65x16gd4k-u128-a | eval11 | R40 | M | D21 | d768 | ctx65k | F349 | K194/11548 | succeeded |
| cg169-ep65-d768-65x16gd4kcap1p35-u128-a | eval11 | R40 | M | D21 | d768 | ctx65k | F349 | K152/11548 | succeeded |
| cg169-ep65-d768-65x16gd4kgattn2-u128-a | eval11 | R40 | M | D21 | d768 | ctx65k | F349 | K162/11548 | succeeded |
| cg169-ep65-d768-65x16gd4kgattn4-u128-a | eval11 | R40 | M | D21 | d768 | ctx65k | F349 | K163/11548 | succeeded |
| cg169-ep65-d768-65x16gd4kpeerhalf-u128-a | train40 | R40 | Z | D21 | d768 | ctx65k | F107 | K168/11548 | succeeded |
| cg169-ep65-d768-65x16gd4kqb-u128-a | eval11 | R40 | M | D21 | d768 | ctx65k | F349 | K160/11548 | succeeded |
| cg169-ep65-q2b-tok | eval11 | R41 | M | D21 | 2B | qwen | F460 | – | succeeded |
| cg169-ep65-q35-tok | eval11 | R16 | M | D21 | 35B-A3B | qwen | F460 | – | succeeded |
| cg169-fresh262-d1536-262x16chunkmean-u64-a | train56 | R35 | TM | D11 | d1536 | ctx262k | F602 | K66/92495 | succeeded |
| cg169-fresh262-d1536-262x16dir-u128-a | train54 | R35 | M | D11 | d1536 | ctx262k | F346 | K70/92559 | succeeded |
| cg169-fresh262-d1536-262x16dir-u64-a | train54 | R35 | M | D11 | d1536 | ctx262k | F346 | K70/92495 | succeeded |
| cg169-fresh262-d1536-262x16dirmean-u128-a | train54 | R35 | TM | D11 | d1536 | ctx262k | F612 | K70/92559 | succeeded |
| cg169-fresh262-d1536-262x16dirmean-u64-a | train54 | R35 | TM | D11 | d1536 | ctx262k | F602 | K70/92495 | succeeded |
| cg169-fresh262-d1536-262x16pool-u64-a | train65 | R35 | M | D11 | d1536 | ctx262k | F346 | K68/92495 | succeeded |
| cg169-fresh262-d1536-262x16poolmean-u64-a | train65 | R35 | TM | D11 | d1536 | ctx262k | F602 | K68/92495 | succeeded |
| cg169-fresh262-d1536-262x16split-u128-a | train61 | R35 | M | D11 | d1536 | ctx262k | F346 | K69/92659 | succeeded |
| cg169-fresh262-d1536-262x16splitalignedlightmean-u128-a | train76 | R35 | SW | D11 | d1536 | ctx262k | F628 | K69/92659 | succeeded |
| cg169-fresh262-d1536-262x16splitalignedmean-u128-a | train62 | R35 | TM | D11 | d1536 | ctx262k | F628 | K69/92659 | succeeded |
| cg169-fresh262-d1536-262x16transfer-u64-cut-g50-a | train60 | R18 | HT | D11 | d1536 | ctx262k | F589 | K70/92495 | succeeded |
| cg169-fresh262-d1536-65dir-a | train54 | R35 | M | D11 | d1536 | ctx262k | F346 | K76/92431 | succeeded |
| cg169-fresh262-d1536-65matched-u128-a | train57 | R35 | M | D11 | d1536 | ctx262k | F346 | K75/92758 | succeeded |
| cg169-fresh262-d1536-65matched-u64-a | train78 | R35 | M | D11 | d1536 | ctx262k | F346 | K75/92595 | running |
| cg169-fresh262-d1536-65matchedlightmean-u128-a | train76 | R35 | SW | D11 | d1536 | ctx262k | F633 | K75/92758 | succeeded |
| cg169-fresh262-d1536-65matchedmean-u128-a | train57 | R35 | TM | D11 | d1536 | ctx262k | F633 | K75/92758 | succeeded |
| cg169-fresh262-d1536-65matchedmean-u64-a | train57 | R35 | TM | D11 | d1536 | ctx262k | F623 | K75/92595 | succeeded |
| cg169-fresh262-q2b-tok | eval19 | R37 | M | D11 | 2B | qwen | F458 | – | succeeded |
| cg169-fresh65-q2b-tok | eval19 | R37 | M | D12 | 2B | qwen | F460 | – | succeeded |
| cg169-ga65-d768-high-u128-a | adapter4 | R32 | GS | D02 | d768 | ctx65k | F01 | K194/11548 | succeeded |
| cg169-ga65-d768-high-u32-a | adapter4 | R32 | GS | D02 | d768 | ctx65k | F02 | K194/11548 | succeeded |
| cg169-ga65-d768-high-u512-a | adapter4 | R32 | GS | D02 | d768 | ctx65k | F03 | K194/11548 | succeeded |
| cg169-ga65-d768-low-u0-a | adapter4 | R32 | GS | D02 | d768 | ctx65k | F04 | K194/11548 | succeeded |
| cg169-ga65-d768-low-u128-a | adapter4 | R32 | GS | D02 | d768 | ctx65k | F05 | K194/11548 | succeeded |
| cg169-ga65-d768-low-u32-a | adapter4 | R32 | GS | D02 | d768 | ctx65k | F06 | K194/11548 | succeeded |
| cg169-ga65-d768-low-u512-a | adapter4 | R32 | GS | D02 | d768 | ctx65k | F07 | K194/11548 | succeeded |
| cg169-h65-d1536-16-a | eval6 | R32 | M | D14 | d1536 | ctx16k | – | – | succeeded |
| cg169-h65-d1536-16l200-a | eval6 | R32 | M | D14 | d1536 | ctx16k | F65 | – | succeeded |
| cg169-h65-d1536-65-a | eval6 | R32 | M | D14 | d1536 | ctx65k | – | – | succeeded |
| cg169-head65-d1024-65x16gr-u1024-a | head1 | R40 | J | D02 | d1024 | ctx65k | F384 | K21/40536 | succeeded |
| cg169-head65-d2048-65x16gr-u512-a | head1 | R20 | J | D02 | d2048 | ctx65k | F384 | K106/223348 | succeeded |
| cg169-head65-d768-65x4gr-u128-a | head1 | R40 | J | D02 | d768 | ctx65k | F384 | K199/14897 | succeeded |
| cg169-ib262-d1024-262x4-u254-all25-a | eval16 | R32 | Z | D15 | d1024 | ctx262k | F31 | K15/41195 | succeeded |
| cg169-ib262-d1024-262x4-u254-all50-a | eval16 | R32 | Z | D15 | d1024 | ctx262k | F32 | K15/41195 | succeeded |
| cg169-ib262-d1024-262x4-u254-all75-a | eval16 | R32 | Z | D15 | d1024 | ctx262k | F33 | K15/41195 | succeeded |
| cg169-ib262-d1024-262x4-u254-all75e100-a | eval16 | R32 | Z | D15 | d1024 | ctx262k | F34 | K15/41195 | succeeded |
| cg169-ib262-d1024-262x4-u254-all75l150-a | eval16 | R32 | Z | D15 | d1024 | ctx262k | F37 | K15/41195 | succeeded |
| cg169-ib262-d1536-262x16g-u754-all75-a | eval16 | R32 | Z | D15 | d1536 | ctx262k | F35 | K71/122385 | succeeded |
| cg169-ib262-d1536-262x16g-u754-all75e100-a | eval16 | R32 | Z | D15 | d1536 | ctx262k | F34 | K71/122385 | succeeded |
| cg169-ib262-d1536-262x4-u128-all75-a | eval16 | R32 | Z | D15 | d1536 | ctx262k | F33 | K72/121759 | succeeded |
| cg169-ib262-d1536-262x4-u256-all75-a | eval16 | R32 | Z | D15 | d1536 | ctx262k | F33 | K72/121887 | succeeded |
| cg169-ib262-d1536-262x4-u256-all75e100-a | eval16 | R32 | Z | D15 | d1536 | ctx262k | F34 | K72/121887 | succeeded |
| cg169-ib262-d1536-262x4-u256-all75l150-a | eval16 | R32 | Z | D15 | d1536 | ctx262k | F37 | K72/121887 | succeeded |
| cg169-ib262-d1536-262x4-u512-all75-a | eval16 | R32 | Z | D15 | d1536 | ctx262k | F33 | K72/122143 | succeeded |
| cg169-ib262-d1536-262x4-u754-all75-a | eval16 | R32 | Z | D15 | d1536 | ctx262k | F33 | K72/122385 | succeeded |
| cg169-ib262-d1536-262x4-u754-all75e100-a | eval16 | R32 | Z | D15 | d1536 | ctx262k | F34 | K72/122385 | succeeded |
| cg169-ib262-d2048-262x16ih-u128-all75-a | train41 | R20 | Z | D15 | d2048 | ctx262k | F101 | K96/225012 | succeeded |
| cg169-ib262-d2048-262x16ih-u32-all75-a | train41 | R20 | Z | D15 | d2048 | ctx262k | F101 | K99/224916 | succeeded |
| cg169-ib262-d768-262x4-u95-all50-a | eval16 | R40 | Z | D15 | d768 | ctx262k | F32 | K149/15398 | succeeded |
| cg169-ib262-d768-262x4-u95-all75-a | eval16 | R40 | Z | D15 | d768 | ctx262k | F33 | K149/15398 | succeeded |
| cg169-ib262-d768-262x4-u95-all75e100-a | eval16 | R40 | Z | D15 | d768 | ctx262k | F34 | K149/15398 | succeeded |
| cg169-ib262-d768-262x4-u95-all75l100-a | eval16 | R40 | Z | D15 | d768 | ctx262k | F36 | K149/15398 | succeeded |
| cg169-ib262-d768-262x4-u95-all75l150-a | eval16 | R40 | Z | D15 | d768 | ctx262k | F37 | K149/15398 | succeeded |
| cg169-ib262-d768-262x4-u95-all75l200-a | eval16 | R40 | Z | D15 | d768 | ctx262k | F38 | K149/15398 | succeeded |
| cg169-ib262-d768-262x4-u95-attention100-a | eval16 | R40 | Z | D15 | d768 | ctx262k | F39 | K149/15398 | succeeded |
| cg169-icrossbooks262-d2048-262x16ih-u128-all62-a | train41 | R20 | Z | D07 | d2048 | ctx262k | F98 | K96/225012 | succeeded |
| cg169-icrossbooks262-d2048-262x16ih-u128-all75-a | train41 | R20 | Z | D07 | d2048 | ctx262k | F101 | K96/225012 | succeeded |
| cg169-iproject262-d2048-262x16ih-u128-all62-a | train41 | R20 | Z | D22 | d2048 | ctx262k | F98 | K96/225012 | succeeded |
| cg169-iproject262-d2048-262x16ih-u128-all75-a | train41 | R20 | Z | D22 | d2048 | ctx262k | F101 | K96/225012 | succeeded |
| cg169-irb262-d1024-262x4-u254-all25-a | eval16 | R32 | Z | D26 | d1024 | ctx262k | F31 | K15/41195 | succeeded |
| cg169-irb262-d1024-262x4-u254-all75-a | eval16 | R32 | Z | D26 | d1024 | ctx262k | F33 | K15/41195 | succeeded |
| cg169-irb262-d1024-262x4-u254-all75e100-a | eval16 | R32 | Z | D26 | d1024 | ctx262k | F34 | K15/41195 | succeeded |
| cg169-irb262-d1024-262x4-u254-all75l150-a | eval16 | R32 | Z | D26 | d1024 | ctx262k | F37 | K15/41195 | succeeded |
| cg169-irb262-d1536-262x16g-u754-all75-a | eval16 | R32 | Z | D26 | d1536 | ctx262k | F35 | K71/122385 | succeeded |
| cg169-irb262-d1536-262x16g-u754-all75e100-a | eval16 | R32 | Z | D26 | d1536 | ctx262k | F34 | K71/122385 | succeeded |
| cg169-irb262-d1536-262x4-u128-all75-a | eval16 | R32 | Z | D26 | d1536 | ctx262k | F33 | K72/121759 | succeeded |
| cg169-irb262-d1536-262x4-u256-all75-a | eval16 | R32 | Z | D26 | d1536 | ctx262k | F33 | K72/121887 | succeeded |
| cg169-irb262-d1536-262x4-u256-all75e100-a | eval16 | R32 | Z | D26 | d1536 | ctx262k | F34 | K72/121887 | succeeded |
| cg169-irb262-d1536-262x4-u256-all75l150-a | eval16 | R32 | Z | D26 | d1536 | ctx262k | F37 | K72/121887 | succeeded |
| cg169-irb262-d1536-262x4-u754-all75-a | eval16 | R32 | Z | D26 | d1536 | ctx262k | F33 | K72/122385 | succeeded |
| cg169-irb262-d1536-262x4-u754-all75e100-a | eval16 | R32 | Z | D26 | d1536 | ctx262k | F34 | K72/122385 | succeeded |
| cg169-irb262-d2048-262x16ih-u128-all75-a | train41 | R20 | Z | D26 | d2048 | ctx262k | F101 | K96/225012 | succeeded |
| cg169-irb262-d768-262x4-u95-all75-a | eval16 | R40 | Z | D26 | d768 | ctx262k | F33 | K149/15398 | succeeded |
| cg169-irb262-d768-262x4-u95-all75e100-a | eval16 | R40 | Z | D26 | d768 | ctx262k | F34 | K149/15398 | succeeded |
| cg169-irb262-d768-262x4-u95-all75l150-a | eval16 | R40 | Z | D26 | d768 | ctx262k | F37 | K149/15398 | succeeded |
| cg169-kv65-d1024-4k-clone-a | train33 | R40 | M | D02 | d1024 | ctx65k | F440 | K216/30552 | succeeded |
| cg169-kv65-d1024-4k-tied-a | train33 | R40 | M | D02 | d1024 | ctx65k | F439 | K216/30552 | succeeded |
| cg169-l16-d1024-16f4608a100-a | eval6 | R32 | M | D01 | d1024 | ctx16k | F72 | – | succeeded |
| cg169-l16-d1024-16x16-u256-a | eval11 | R40 | M | D01 | d1024 | ctx16k | F17 | K02/30808 | succeeded |
| cg169-l16-d1024-4f4608a200-a | eval6 | R40 | M | D01 | d1024 | ctx4k | F74 | – | succeeded |
| cg169-l16-d1024-4f4608a300-a | eval6 | R40 | M | D01 | d1024 | ctx4k | F76 | – | succeeded |
| cg169-l16-d1536-16f4608a100-a | eval6 | R32 | M | D01 | d1536 | ctx16k | F72 | – | succeeded |
| cg169-l16-d1536-16f8192a140-a | eval8 | R32 | M | D01 | d1536 | ctx16k | F13 | – | succeeded |
| cg169-l16-d1536-4f4608a200-a | eval6 | R32 | M | D01 | d1536 | ctx4k | F74 | – | succeeded |
| cg169-l16-d1536-4f4608a300-a | eval6 | R32 | M | D01 | d1536 | ctx4k | F76 | – | succeeded |
| cg169-l16-d2048-16x16-u256-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F18 | K93/221044 | succeeded |
| cg169-l16-d2048-4f4608a200-a | eval6 | R20 | M | D01 | d2048 | ctx4k | F73 | – | succeeded |
| cg169-l16-d2048-4f4608a300-a | eval6 | R20 | M | D01 | d2048 | ctx4k | F75 | – | succeeded |
| cg169-l16-d2048-4f4608a400-a | eval8 | R20 | M | D01 | d2048 | ctx4k | F77 | – | succeeded |
| cg169-l16-d512-16f4608a100-a | eval6 | R40 | M | D01 | d512 | ctx16k | F71 | – | succeeded |
| cg169-l16-d512-16f4608a200-a | eval6 | R40 | M | D01 | d512 | ctx16k | F73 | – | succeeded |
| cg169-l16-d512-16f4608a50-a | eval6 | R40 | M | D01 | d512 | ctx16k | F70 | – | succeeded |
| cg169-l16-d512-16x16-u256-a | eval11 | R40 | M | D01 | d512 | ctx16k | F17 | K117/4186 | succeeded |
| cg169-l16-d512-4f4608a100-a | eval6 | R40 | M | D01 | d512 | ctx4k | F71 | – | succeeded |
| cg169-l16-d512-4f4608a200-a | eval6 | R40 | M | D01 | d512 | ctx4k | F73 | – | succeeded |
| cg169-l16-d512-4f4608a50-a | eval6 | R40 | M | D01 | d512 | ctx4k | F70 | – | succeeded |
| cg169-l16-d768-16f4608a100-a | eval6 | R40 | M | D01 | d768 | ctx16k | F71 | – | succeeded |
| cg169-l16-d768-16f4608a200-a | eval6 | R40 | M | D01 | d768 | ctx16k | F73 | – | succeeded |
| cg169-l16-d768-4f4608a100-a | eval6 | R40 | M | D01 | d768 | ctx4k | F71 | – | succeeded |
| cg169-l16-d768-4f4608a200-a | eval6 | R40 | M | D01 | d768 | ctx4k | F73 | – | succeeded |
| cg169-l65-d1024-16f16384a200-a | eval6 | R40 | M | D02 | d1024 | ctx16k | F61 | – | succeeded |
| cg169-l65-d1536-16f16384a100-a | eval6 | R32 | M | D02 | d1536 | ctx16k | F63 | – | succeeded |
| cg169-l65-d1536-16f16384a150-a | eval6 | R32 | M | D02 | d1536 | ctx16k | F64 | – | succeeded |
| cg169-l65-d1536-16f16384a200-a | eval6 | R32 | M | D02 | d1536 | ctx16k | F68 | – | succeeded |
| cg169-l65-d1536-16f16384a50-a | eval6 | R32 | M | D02 | d1536 | ctx16k | F62 | – | succeeded |
| cg169-l65-d2048-16x4-u2048-a0-a | eval11 | R20 | M | D02 | d2048 | ctx16k | F443 | K94/222836 | succeeded |
| cg169-l65-d2048-16x4-u2048-a20-a | eval11 | R20 | M | D02 | d2048 | ctx16k | F444 | K94/222836 | succeeded |
| cg169-l65-d2048-16x4-u256-a0-a | eval11 | R20 | M | D02 | d2048 | ctx16k | F443 | K94/221044 | succeeded |
| cg169-l65-d2048-16x4-u256-a20-a | eval11 | R20 | M | D02 | d2048 | ctx16k | F444 | K94/221044 | succeeded |
| cg169-l65-d512-16f16384a200-a | eval6 | R40 | M | D02 | d512 | ctx16k | F61 | – | succeeded |
| cg169-l65-d768-16f16384a200-a | eval6 | R40 | M | D02 | d768 | ctx16k | F61 | – | succeeded |
| cg169-la65-d1536-16f16384a200-a | eval6 | R32 | M | D03 | d1536 | ctx16k | F69 | – | succeeded |
| cg169-lcrossbooks65-d1024-65x16ad4k-u128-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F318 | K37/30680 | succeeded |
| cg169-lcrossbooks65-d1024-65x16ad4k-u256-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F318 | K37/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x16ad4k-u32-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F318 | K37/30584 | succeeded |
| cg169-lcrossbooks65-d1024-65x16ad4k-u384-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F318 | K37/30936 | succeeded |
| cg169-lcrossbooks65-d1024-65x16ad4k-u64-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F318 | K37/30616 | succeeded |
| cg169-lcrossbooks65-d1024-65x16ad4k-u8-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F318 | K37/30560 | succeeded |
| cg169-lcrossbooks65-d1024-65x16ad4kqg-u256-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K37/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u1024-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K19/31576 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u128-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K45/30680 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u256-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K45/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u32-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K45/30584 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u384-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K45/30936 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u512-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K45/31064 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u64-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K45/30616 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u768-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K45/31320 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u8-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K45/30560 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u896-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K19/31448 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4kcool-u256-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K34/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4kcool-u768-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K46/31320 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4klf128-u256-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K35/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4kmean-u768-a | train49 | R28 | TM | D10 | d1024 | ctx65k | F536 | K45/31320 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4kqa-u256-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F318 | K45/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ks65537-u128-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K39/30680 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ks65537-u256-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K39/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ks65537-u32-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K39/30584 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ks65537-u384-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K39/30936 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ks65537-u64-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K39/30616 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ks65537-u8-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K39/30560 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ks65538-u128-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K38/30680 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ks65538-u256-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K38/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ks65538-u32-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K38/30584 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ks65538-u384-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K38/30936 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ks65538-u64-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K38/30616 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ks65538-u8-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K38/30560 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ksf128-u256-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K36/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x32gd4k-u128-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K48/30680 | succeeded |
| cg169-lcrossbooks65-d1024-65x32gd4k-u256-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K48/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x32gd4k-u32-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K48/30584 | succeeded |
| cg169-lcrossbooks65-d1024-65x32gd4k-u384-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K48/30936 | succeeded |
| cg169-lcrossbooks65-d1024-65x32gd4k-u64-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K48/30616 | succeeded |
| cg169-lcrossbooks65-d1024-65x32gd4k-u8-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K48/30560 | succeeded |
| cg169-lcrossbooks65-d1024-65x4gd4k-u128-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K58/30680 | succeeded |
| cg169-lcrossbooks65-d1024-65x4gd4k-u256-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K58/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x4gd4k-u32-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K58/30584 | succeeded |
| cg169-lcrossbooks65-d1024-65x4gd4k-u384-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K58/30936 | succeeded |
| cg169-lcrossbooks65-d1024-65x4gd4k-u64-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K58/30616 | succeeded |
| cg169-lcrossbooks65-d1024-65x4gd4k-u8-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K58/30560 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4k-u128-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K61/30680 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4k-u256-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K61/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4k-u32-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K61/30584 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4k-u384-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K61/30936 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4k-u64-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K61/30616 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4k-u8-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K61/30560 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4ks65537-u128-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K63/30680 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4ks65537-u256-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K63/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4ks65537-u32-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K63/30584 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4ks65537-u384-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K63/30936 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4ks65537-u64-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K63/30616 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4ks65537-u8-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K63/30560 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4ks65538-u128-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K62/30680 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4ks65538-u256-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K62/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4ks65538-u32-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K62/30584 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4ks65538-u384-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K62/30936 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4ks65538-u64-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K62/30616 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4ks65538-u8-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F340 | K62/30560 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u1024-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F340 | K76/91791 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u128-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F340 | K79/90895 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u1280-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F340 | K76/92047 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u1536-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F340 | K76/92303 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u1664-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F340 | K76/92431 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u1792-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F340 | K76/92559 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u2048-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F340 | K76/92815 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u2304-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F340 | K76/93071 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u256-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F340 | K79/91023 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u2560-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F340 | K76/93327 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u32-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F340 | K79/90799 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u384-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F340 | K79/91151 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u512-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F340 | K79/91279 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u64-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F340 | K79/90831 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u768-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F340 | K79/91535 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u8-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F340 | K79/90775 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4kcool-u768-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F340 | K80/91535 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4kmean-u2048-a | train49 | R35 | TM | D10 | d1536 | ctx65k | F578 | K76/92815 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4kmean-u2560-a | train49 | R35 | TM | D10 | d1536 | ctx65k | F643 | K76/93327 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4ks65537-u128-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F340 | K81/90895 | succeeded |
| cg169-lcrossbooks65-d1536-65x32gd4k-u1024-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F340 | K83/91791 | succeeded |
| cg169-lcrossbooks65-d1536-65x32gd4k-u128-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F340 | K83/90895 | succeeded |
| cg169-lcrossbooks65-d1536-65x32gd4k-u256-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F340 | K83/91023 | succeeded |
| cg169-lcrossbooks65-d1536-65x32gd4k-u512-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F340 | K83/91279 | succeeded |
| cg169-lcrossbooks65-d1536-65x32gd4k-u768-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F340 | K83/91535 | succeeded |
| cg169-lcrossbooks65-d1536-65x4gd4k-u1024-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F340 | K84/91791 | succeeded |
| cg169-lcrossbooks65-d1536-65x4gd4k-u128-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F340 | K84/90895 | succeeded |
| cg169-lcrossbooks65-d1536-65x4gd4k-u256-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F340 | K84/91023 | succeeded |
| cg169-lcrossbooks65-d1536-65x4gd4k-u512-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F340 | K84/91279 | succeeded |
| cg169-lcrossbooks65-d1536-65x4gd4k-u768-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F340 | K84/91535 | succeeded |
| cg169-lcrossbooks65-d1536-65x8gd4k-u1024-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F340 | K89/91791 | succeeded |
| cg169-lcrossbooks65-d1536-65x8gd4k-u128-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F340 | K89/90895 | succeeded |
| cg169-lcrossbooks65-d1536-65x8gd4k-u256-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F340 | K89/91023 | succeeded |
| cg169-lcrossbooks65-d1536-65x8gd4k-u512-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F340 | K89/91279 | succeeded |
| cg169-lcrossbooks65-d1536-65x8gd4k-u768-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F340 | K89/91535 | succeeded |
| cg169-lcrossbooks65-d1536-65x8gd4ks65537-u128-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F340 | K90/90895 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4k-u1024-a | eval11 | R20 | M | D10 | d2048 | ctx65k | F340 | K101/221812 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4k-u128-a | eval11 | R20 | M | D10 | d2048 | ctx65k | F340 | K101/220916 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4k-u1536-a | eval11 | R20 | M | D10 | d2048 | ctx65k | F340 | K101/222324 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4k-u256-a | eval11 | R20 | M | D10 | d2048 | ctx65k | F340 | K101/221044 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4k-u32-a | eval11 | R20 | M | D10 | d2048 | ctx65k | F340 | K101/220820 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4k-u64-a | eval11 | R20 | M | D10 | d2048 | ctx65k | F340 | K101/220852 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4k-u768-a | eval11 | R20 | M | D10 | d2048 | ctx65k | F340 | K101/221556 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4kcool-u2048-a | eval11 | R20 | M | D10 | d2048 | ctx65k | F340 | K102/222836 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4kmean-u4096-a | train49 | R18 | TM | D10 | d2048 | ctx65k | F511 | K104/224884 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4kmean-u5120-a | train49 | R18 | TM | D10 | d2048 | ctx65k | F525 | K107/225908 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4kmean-u6144-a | train49 | R18 | TM | D10 | d2048 | ctx65k | F531 | K107/226932 | succeeded |
| cg169-lcrossbooks65-d2048-65x4gd4k-u1024-a | eval11 | R20 | M | D10 | d2048 | ctx65k | F340 | K109/221812 | succeeded |
| cg169-lcrossbooks65-d2048-65x4gd4k-u1850-a | eval11 | R20 | M | D10 | d2048 | ctx65k | F340 | K109/222638 | succeeded |
| cg169-lcrossbooks65-d2048-65x4gd4k-u2048-a | eval11 | R20 | M | D10 | d2048 | ctx65k | F340 | K109/222836 | succeeded |
| cg169-lcrossbooks65-d2048-65x4gd4k-u512-a | eval11 | R20 | M | D10 | d2048 | ctx65k | F340 | K109/221300 | succeeded |
| cg169-lcrossbooks65-d2048-65x8gd4k-u1024-a | eval11 | R20 | M | D10 | d2048 | ctx65k | F340 | K113/221812 | succeeded |
| cg169-lcrossbooks65-d2048-65x8gd4k-u1850-a | eval11 | R20 | M | D10 | d2048 | ctx65k | F340 | K113/222638 | succeeded |
| cg169-lcrossbooks65-d2048-65x8gd4k-u2048-a | eval11 | R20 | M | D10 | d2048 | ctx65k | F340 | K113/222836 | succeeded |
| cg169-lcrossbooks65-d2048-65x8gd4k-u512-a | eval11 | R20 | M | D10 | d2048 | ctx65k | F340 | K113/221300 | succeeded |
| cg169-lcrossbooks65-d768-65x16ad4k-u128-a | eval11 | R22 | M | D10 | d768 | ctx65k | F318 | K174/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x16ad4k-u256-a | eval11 | R22 | M | D10 | d768 | ctx65k | F318 | K174/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x16ad4k-u32-a | eval11 | R22 | M | D10 | d768 | ctx65k | F318 | K174/11452 | succeeded |
| cg169-lcrossbooks65-d768-65x16ad4k-u64-a | eval11 | R22 | M | D10 | d768 | ctx65k | F318 | K174/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x16ad4k-u8-a | eval11 | R22 | M | D10 | d768 | ctx65k | F318 | K174/11428 | succeeded |
| cg169-lcrossbooks65-d768-65x16ad4kqg-u256-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K174/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4k-u128-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K194/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4k-u256-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K194/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4k-u32-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K194/11452 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4k-u384-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K194/11804 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4k-u512-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K194/11932 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4k-u64-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K194/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4k-u768-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K194/12188 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4k-u8-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K194/11428 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4kchoicerestricted-u128-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K154/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4kchoicerestricted-u64-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K154/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4kchoiceunrestricted-u128-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K155/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4kchoiceunrestricted-u64-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K155/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4kcool-u128-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K156/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4kcool-u768-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K193/12188 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4klf128-u256-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K182/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4kmean-u256-a | train49 | R24 | TM | D10 | d768 | ctx65k | F464 | K194/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4kqa-u256-a | eval11 | R22 | M | D10 | d768 | ctx65k | F318 | K194/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4ks65537-u128-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K175/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4ks65537-u256-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K175/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4ks65537-u32-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K175/11452 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4ks65537-u64-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K175/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4ks65537-u8-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K175/11428 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4ks65538-u128-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K176/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4ks65538-u256-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K176/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4ks65538-u32-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K176/11452 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4ks65538-u64-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K176/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4ks65538-u8-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K176/11428 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4ksf128-u256-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K184/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x32gd4k-u128-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K196/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x32gd4k-u256-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K196/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x32gd4k-u32-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K196/11452 | succeeded |
| cg169-lcrossbooks65-d768-65x32gd4k-u64-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K196/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x32gd4k-u8-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K196/11428 | succeeded |
| cg169-lcrossbooks65-d768-65x4gd4k-u128-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K204/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x4gd4k-u256-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K204/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x4gd4k-u32-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K204/11452 | succeeded |
| cg169-lcrossbooks65-d768-65x4gd4k-u64-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K204/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x4gd4k-u8-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K204/11428 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4k-u128-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K215/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4k-u256-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K215/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4k-u32-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K215/11452 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4k-u64-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K215/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4k-u8-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K215/11428 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4ks65537-u128-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K214/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4ks65537-u256-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K214/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4ks65537-u32-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K214/11452 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4ks65537-u64-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K214/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4ks65537-u8-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K214/11428 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4ks65538-u128-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K213/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4ks65538-u256-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K213/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4ks65538-u32-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K213/11452 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4ks65538-u64-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K213/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4ks65538-u8-a | eval11 | R22 | M | D10 | d768 | ctx65k | F340 | K213/11428 | succeeded |
| cg169-lfresh65-d2048-65x16gd4k-u1536-a | eval11 | R20 | M | D12 | d2048 | ctx65k | F350 | K101/222324 | succeeded |
| cg169-lfresh65-d2048-65x16gd4k-u1850-a | eval11 | R20 | M | D12 | d2048 | ctx65k | F350 | K101/222638 | succeeded |
| cg169-lfresh65-d2048-65x16gd4k-u2048-a | eval11 | R20 | M | D12 | d2048 | ctx65k | F350 | K101/222836 | succeeded |
| cg169-lfresh65-d2048-65x4gd4k-u2048-a | eval11 | R20 | M | D12 | d2048 | ctx65k | F350 | K109/222836 | succeeded |
| cg169-lfresh65-d2048-65x8gd4k-u2048-a | eval11 | R20 | M | D12 | d2048 | ctx65k | F350 | K113/222836 | succeeded |
| cg169-lnewbooks65-d2048-65x16gd4k-u1536-a | eval11 | R20 | M | D17 | d2048 | ctx65k | F340 | K101/222324 | succeeded |
| cg169-lnewbooks65-d2048-65x16gd4k-u1850-a | eval11 | R20 | M | D17 | d2048 | ctx65k | F340 | K101/222638 | succeeded |
| cg169-lnewbooks65-d2048-65x16gd4k-u2048-a | eval11 | R20 | M | D17 | d2048 | ctx65k | F340 | K101/222836 | succeeded |
| cg169-lnewbooks65-d2048-65x4gd4k-u2048-a | eval11 | R20 | M | D17 | d2048 | ctx65k | F340 | K109/222836 | succeeded |
| cg169-lnewbooks65-d2048-65x8gd4k-u2048-a | eval11 | R20 | M | D17 | d2048 | ctx65k | F340 | K113/222836 | succeeded |
| cg169-lproject65-d1024-65x16ad4k-u128-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F319 | K37/30680 | succeeded |
| cg169-lproject65-d1024-65x16ad4k-u256-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F319 | K37/30808 | succeeded |
| cg169-lproject65-d1024-65x16ad4k-u32-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F319 | K37/30584 | succeeded |
| cg169-lproject65-d1024-65x16ad4k-u384-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F319 | K37/30936 | succeeded |
| cg169-lproject65-d1024-65x16ad4k-u64-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F319 | K37/30616 | succeeded |
| cg169-lproject65-d1024-65x16ad4k-u8-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F319 | K37/30560 | succeeded |
| cg169-lproject65-d1024-65x16ad4kqg-u256-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K37/30808 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u1024-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K19/31576 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u128-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K45/30680 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u256-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K45/30808 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u32-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K45/30584 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u384-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K45/30936 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u512-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K45/31064 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u64-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K45/30616 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u768-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K45/31320 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u8-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K45/30560 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u896-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K19/31448 | succeeded |
| cg169-lproject65-d1024-65x16gd4kcool-u256-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K34/30808 | succeeded |
| cg169-lproject65-d1024-65x16gd4kcool-u768-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K46/31320 | succeeded |
| cg169-lproject65-d1024-65x16gd4klf128-u256-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K35/30808 | succeeded |
| cg169-lproject65-d1024-65x16gd4kmean-u768-a | train49 | R28 | TM | D25 | d1024 | ctx65k | F538 | K45/31320 | succeeded |
| cg169-lproject65-d1024-65x16gd4kqa-u256-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F319 | K45/30808 | succeeded |
| cg169-lproject65-d1024-65x16gd4ks65537-u128-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K39/30680 | succeeded |
| cg169-lproject65-d1024-65x16gd4ks65537-u256-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K39/30808 | succeeded |
| cg169-lproject65-d1024-65x16gd4ks65537-u32-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K39/30584 | succeeded |
| cg169-lproject65-d1024-65x16gd4ks65537-u384-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K39/30936 | succeeded |
| cg169-lproject65-d1024-65x16gd4ks65537-u64-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K39/30616 | succeeded |
| cg169-lproject65-d1024-65x16gd4ks65537-u8-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K39/30560 | succeeded |
| cg169-lproject65-d1024-65x16gd4ks65538-u128-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K38/30680 | succeeded |
| cg169-lproject65-d1024-65x16gd4ks65538-u256-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K38/30808 | succeeded |
| cg169-lproject65-d1024-65x16gd4ks65538-u32-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K38/30584 | succeeded |
| cg169-lproject65-d1024-65x16gd4ks65538-u384-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K38/30936 | succeeded |
| cg169-lproject65-d1024-65x16gd4ks65538-u64-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K38/30616 | succeeded |
| cg169-lproject65-d1024-65x16gd4ks65538-u8-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K38/30560 | succeeded |
| cg169-lproject65-d1024-65x16gd4ksf128-u256-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K36/30808 | succeeded |
| cg169-lproject65-d1024-65x32gd4k-u128-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K48/30680 | succeeded |
| cg169-lproject65-d1024-65x32gd4k-u256-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K48/30808 | succeeded |
| cg169-lproject65-d1024-65x32gd4k-u32-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K48/30584 | succeeded |
| cg169-lproject65-d1024-65x32gd4k-u384-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K48/30936 | succeeded |
| cg169-lproject65-d1024-65x32gd4k-u64-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K48/30616 | succeeded |
| cg169-lproject65-d1024-65x32gd4k-u8-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K48/30560 | succeeded |
| cg169-lproject65-d1024-65x4gd4k-u128-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K58/30680 | succeeded |
| cg169-lproject65-d1024-65x4gd4k-u256-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K58/30808 | succeeded |
| cg169-lproject65-d1024-65x4gd4k-u32-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K58/30584 | succeeded |
| cg169-lproject65-d1024-65x4gd4k-u384-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K58/30936 | succeeded |
| cg169-lproject65-d1024-65x4gd4k-u64-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K58/30616 | succeeded |
| cg169-lproject65-d1024-65x4gd4k-u8-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K58/30560 | succeeded |
| cg169-lproject65-d1024-65x8gd4k-u128-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K61/30680 | succeeded |
| cg169-lproject65-d1024-65x8gd4k-u256-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K61/30808 | succeeded |
| cg169-lproject65-d1024-65x8gd4k-u32-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K61/30584 | succeeded |
| cg169-lproject65-d1024-65x8gd4k-u384-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K61/30936 | succeeded |
| cg169-lproject65-d1024-65x8gd4k-u64-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K61/30616 | succeeded |
| cg169-lproject65-d1024-65x8gd4k-u8-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K61/30560 | succeeded |
| cg169-lproject65-d1024-65x8gd4ks65537-u128-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K63/30680 | succeeded |
| cg169-lproject65-d1024-65x8gd4ks65537-u256-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K63/30808 | succeeded |
| cg169-lproject65-d1024-65x8gd4ks65537-u32-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K63/30584 | succeeded |
| cg169-lproject65-d1024-65x8gd4ks65537-u384-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K63/30936 | succeeded |
| cg169-lproject65-d1024-65x8gd4ks65537-u64-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K63/30616 | succeeded |
| cg169-lproject65-d1024-65x8gd4ks65537-u8-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K63/30560 | succeeded |
| cg169-lproject65-d1024-65x8gd4ks65538-u128-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K62/30680 | succeeded |
| cg169-lproject65-d1024-65x8gd4ks65538-u256-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K62/30808 | succeeded |
| cg169-lproject65-d1024-65x8gd4ks65538-u32-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K62/30584 | succeeded |
| cg169-lproject65-d1024-65x8gd4ks65538-u384-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K62/30936 | succeeded |
| cg169-lproject65-d1024-65x8gd4ks65538-u64-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K62/30616 | succeeded |
| cg169-lproject65-d1024-65x8gd4ks65538-u8-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F350 | K62/30560 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u1024-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F350 | K76/91791 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u128-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F350 | K79/90895 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u1280-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F350 | K76/92047 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u1536-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F350 | K76/92303 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u1664-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F350 | K76/92431 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u1792-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F350 | K76/92559 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u2048-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F350 | K76/92815 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u2304-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F350 | K76/93071 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u256-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F350 | K79/91023 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u2560-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F350 | K76/93327 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u32-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F350 | K79/90799 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u384-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F350 | K79/91151 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u512-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F350 | K79/91279 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u64-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F350 | K79/90831 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u768-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F350 | K79/91535 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u8-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F350 | K79/90775 | succeeded |
| cg169-lproject65-d1536-65x16gd4kcool-u768-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F350 | K80/91535 | succeeded |
| cg169-lproject65-d1536-65x16gd4kmean-u2048-a | train49 | R35 | TM | D25 | d1536 | ctx65k | F580 | K76/92815 | succeeded |
| cg169-lproject65-d1536-65x16gd4kmean-u2560-a | train49 | R35 | TM | D25 | d1536 | ctx65k | F645 | K76/93327 | succeeded |
| cg169-lproject65-d1536-65x16gd4ks65537-u128-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F350 | K81/90895 | succeeded |
| cg169-lproject65-d1536-65x32gd4k-u1024-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F350 | K83/91791 | succeeded |
| cg169-lproject65-d1536-65x32gd4k-u128-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F350 | K83/90895 | succeeded |
| cg169-lproject65-d1536-65x32gd4k-u256-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F350 | K83/91023 | succeeded |
| cg169-lproject65-d1536-65x32gd4k-u512-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F350 | K83/91279 | succeeded |
| cg169-lproject65-d1536-65x32gd4k-u768-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F350 | K83/91535 | succeeded |
| cg169-lproject65-d1536-65x4gd4k-u1024-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F350 | K84/91791 | succeeded |
| cg169-lproject65-d1536-65x4gd4k-u128-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F350 | K84/90895 | succeeded |
| cg169-lproject65-d1536-65x4gd4k-u256-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F350 | K84/91023 | succeeded |
| cg169-lproject65-d1536-65x4gd4k-u512-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F350 | K84/91279 | succeeded |
| cg169-lproject65-d1536-65x4gd4k-u768-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F350 | K84/91535 | succeeded |
| cg169-lproject65-d1536-65x8gd4k-u1024-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F350 | K89/91791 | succeeded |
| cg169-lproject65-d1536-65x8gd4k-u128-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F350 | K89/90895 | succeeded |
| cg169-lproject65-d1536-65x8gd4k-u256-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F350 | K89/91023 | succeeded |
| cg169-lproject65-d1536-65x8gd4k-u512-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F350 | K89/91279 | succeeded |
| cg169-lproject65-d1536-65x8gd4k-u768-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F350 | K89/91535 | succeeded |
| cg169-lproject65-d1536-65x8gd4ks65537-u128-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F350 | K90/90895 | succeeded |
| cg169-lproject65-d2048-65x16gd4k-u1024-a | eval11 | R20 | M | D25 | d2048 | ctx65k | F350 | K101/221812 | succeeded |
| cg169-lproject65-d2048-65x16gd4k-u128-a | eval11 | R20 | M | D25 | d2048 | ctx65k | F350 | K101/220916 | succeeded |
| cg169-lproject65-d2048-65x16gd4k-u1536-a | eval11 | R20 | M | D25 | d2048 | ctx65k | F350 | K101/222324 | succeeded |
| cg169-lproject65-d2048-65x16gd4k-u256-a | eval11 | R20 | M | D25 | d2048 | ctx65k | F350 | K101/221044 | succeeded |
| cg169-lproject65-d2048-65x16gd4k-u32-a | eval11 | R20 | M | D25 | d2048 | ctx65k | F350 | K101/220820 | succeeded |
| cg169-lproject65-d2048-65x16gd4k-u64-a | eval11 | R20 | M | D25 | d2048 | ctx65k | F350 | K101/220852 | succeeded |
| cg169-lproject65-d2048-65x16gd4k-u768-a | eval11 | R20 | M | D25 | d2048 | ctx65k | F350 | K101/221556 | succeeded |
| cg169-lproject65-d2048-65x16gd4kcool-u2048-a | eval11 | R20 | M | D25 | d2048 | ctx65k | F350 | K102/222836 | succeeded |
| cg169-lproject65-d2048-65x16gd4kmean-u4096-a | train49 | R18 | TM | D25 | d2048 | ctx65k | F514 | K104/224884 | succeeded |
| cg169-lproject65-d2048-65x16gd4kmean-u5120-a | train49 | R18 | TM | D25 | d2048 | ctx65k | F528 | K107/225908 | succeeded |
| cg169-lproject65-d2048-65x16gd4kmean-u6144-a | train49 | R18 | TM | D25 | d2048 | ctx65k | F534 | K107/226932 | succeeded |
| cg169-lproject65-d2048-65x4gd4k-u1024-a | eval11 | R20 | M | D25 | d2048 | ctx65k | F350 | K109/221812 | succeeded |
| cg169-lproject65-d2048-65x4gd4k-u1850-a | eval11 | R20 | M | D25 | d2048 | ctx65k | F350 | K109/222638 | succeeded |
| cg169-lproject65-d2048-65x4gd4k-u2048-a | eval11 | R20 | M | D25 | d2048 | ctx65k | F350 | K109/222836 | succeeded |
| cg169-lproject65-d2048-65x4gd4k-u512-a | eval11 | R20 | M | D25 | d2048 | ctx65k | F350 | K109/221300 | succeeded |
| cg169-lproject65-d2048-65x8gd4k-u1024-a | eval11 | R20 | M | D25 | d2048 | ctx65k | F350 | K113/221812 | succeeded |
| cg169-lproject65-d2048-65x8gd4k-u1850-a | eval11 | R20 | M | D25 | d2048 | ctx65k | F350 | K113/222638 | succeeded |
| cg169-lproject65-d2048-65x8gd4k-u2048-a | eval11 | R20 | M | D25 | d2048 | ctx65k | F350 | K113/222836 | succeeded |
| cg169-lproject65-d2048-65x8gd4k-u512-a | eval11 | R20 | M | D25 | d2048 | ctx65k | F350 | K113/221300 | succeeded |
| cg169-lproject65-d768-65x16ad4k-u128-a | eval11 | R22 | M | D25 | d768 | ctx65k | F319 | K174/11548 | succeeded |
| cg169-lproject65-d768-65x16ad4k-u256-a | eval11 | R22 | M | D25 | d768 | ctx65k | F319 | K174/11676 | succeeded |
| cg169-lproject65-d768-65x16ad4k-u32-a | eval11 | R22 | M | D25 | d768 | ctx65k | F319 | K174/11452 | succeeded |
| cg169-lproject65-d768-65x16ad4k-u64-a | eval11 | R22 | M | D25 | d768 | ctx65k | F319 | K174/11484 | succeeded |
| cg169-lproject65-d768-65x16ad4k-u8-a | eval11 | R22 | M | D25 | d768 | ctx65k | F319 | K174/11428 | succeeded |
| cg169-lproject65-d768-65x16ad4kqg-u256-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K174/11676 | succeeded |
| cg169-lproject65-d768-65x16gd4k-u128-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K194/11548 | succeeded |
| cg169-lproject65-d768-65x16gd4k-u256-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K194/11676 | succeeded |
| cg169-lproject65-d768-65x16gd4k-u32-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K194/11452 | succeeded |
| cg169-lproject65-d768-65x16gd4k-u384-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K194/11804 | succeeded |
| cg169-lproject65-d768-65x16gd4k-u512-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K194/11932 | succeeded |
| cg169-lproject65-d768-65x16gd4k-u64-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K194/11484 | succeeded |
| cg169-lproject65-d768-65x16gd4k-u768-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K194/12188 | succeeded |
| cg169-lproject65-d768-65x16gd4k-u8-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K194/11428 | succeeded |
| cg169-lproject65-d768-65x16gd4kchoicerestricted-u128-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K154/11548 | succeeded |
| cg169-lproject65-d768-65x16gd4kchoicerestricted-u64-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K154/11484 | succeeded |
| cg169-lproject65-d768-65x16gd4kchoiceunrestricted-u128-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K155/11548 | succeeded |
| cg169-lproject65-d768-65x16gd4kchoiceunrestricted-u64-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K155/11484 | succeeded |
| cg169-lproject65-d768-65x16gd4kcool-u128-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K156/11548 | succeeded |
| cg169-lproject65-d768-65x16gd4kcool-u768-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K193/12188 | succeeded |
| cg169-lproject65-d768-65x16gd4klf128-u256-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K182/11676 | succeeded |
| cg169-lproject65-d768-65x16gd4kmean-u256-a | train49 | R24 | TM | D25 | d768 | ctx65k | F466 | K194/11676 | succeeded |
| cg169-lproject65-d768-65x16gd4kqa-u256-a | eval11 | R22 | M | D25 | d768 | ctx65k | F319 | K194/11676 | succeeded |
| cg169-lproject65-d768-65x16gd4ks65537-u128-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K175/11548 | succeeded |
| cg169-lproject65-d768-65x16gd4ks65537-u256-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K175/11676 | succeeded |
| cg169-lproject65-d768-65x16gd4ks65537-u32-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K175/11452 | succeeded |
| cg169-lproject65-d768-65x16gd4ks65537-u64-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K175/11484 | succeeded |
| cg169-lproject65-d768-65x16gd4ks65537-u8-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K175/11428 | succeeded |
| cg169-lproject65-d768-65x16gd4ks65538-u128-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K176/11548 | succeeded |
| cg169-lproject65-d768-65x16gd4ks65538-u256-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K176/11676 | succeeded |
| cg169-lproject65-d768-65x16gd4ks65538-u32-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K176/11452 | succeeded |
| cg169-lproject65-d768-65x16gd4ks65538-u64-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K176/11484 | succeeded |
| cg169-lproject65-d768-65x16gd4ks65538-u8-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K176/11428 | succeeded |
| cg169-lproject65-d768-65x16gd4ksf128-u256-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K184/11676 | succeeded |
| cg169-lproject65-d768-65x32gd4k-u128-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K196/11548 | succeeded |
| cg169-lproject65-d768-65x32gd4k-u256-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K196/11676 | succeeded |
| cg169-lproject65-d768-65x32gd4k-u32-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K196/11452 | succeeded |
| cg169-lproject65-d768-65x32gd4k-u64-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K196/11484 | succeeded |
| cg169-lproject65-d768-65x32gd4k-u8-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K196/11428 | succeeded |
| cg169-lproject65-d768-65x4gd4k-u128-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K204/11548 | succeeded |
| cg169-lproject65-d768-65x4gd4k-u256-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K204/11676 | succeeded |
| cg169-lproject65-d768-65x4gd4k-u32-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K204/11452 | succeeded |
| cg169-lproject65-d768-65x4gd4k-u64-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K204/11484 | succeeded |
| cg169-lproject65-d768-65x4gd4k-u8-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K204/11428 | succeeded |
| cg169-lproject65-d768-65x8gd4k-u128-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K215/11548 | succeeded |
| cg169-lproject65-d768-65x8gd4k-u256-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K215/11676 | succeeded |
| cg169-lproject65-d768-65x8gd4k-u32-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K215/11452 | succeeded |
| cg169-lproject65-d768-65x8gd4k-u64-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K215/11484 | succeeded |
| cg169-lproject65-d768-65x8gd4k-u8-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K215/11428 | succeeded |
| cg169-lproject65-d768-65x8gd4ks65537-u128-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K214/11548 | succeeded |
| cg169-lproject65-d768-65x8gd4ks65537-u256-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K214/11676 | succeeded |
| cg169-lproject65-d768-65x8gd4ks65537-u32-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K214/11452 | succeeded |
| cg169-lproject65-d768-65x8gd4ks65537-u64-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K214/11484 | succeeded |
| cg169-lproject65-d768-65x8gd4ks65537-u8-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K214/11428 | succeeded |
| cg169-lproject65-d768-65x8gd4ks65538-u128-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K213/11548 | succeeded |
| cg169-lproject65-d768-65x8gd4ks65538-u256-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K213/11676 | succeeded |
| cg169-lproject65-d768-65x8gd4ks65538-u32-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K213/11452 | succeeded |
| cg169-lproject65-d768-65x8gd4ks65538-u64-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K213/11484 | succeeded |
| cg169-lproject65-d768-65x8gd4ks65538-u8-a | eval11 | R22 | M | D25 | d768 | ctx65k | F350 | K213/11428 | succeeded |
| cg169-m64crossbooks262-d1024-262x16splitalignedmean-u44-a | train78 | R29 | TM | D07 | d1024 | ctx262k | F557 | K06/31144 | succeeded |
| cg169-m64crossbooks262-d1024-262x16splitcutmean-u44-a | train78 | R29 | TM | D07 | d1024 | ctx262k | F557 | K05/31144 | succeeded |
| cg169-m64crossbooks262-d1024-65matched-u22-a | train78 | R29 | M | D07 | d1024 | ctx262k | F338 | K42/31122 | succeeded |
| cg169-m64crossbooks262-d1536-262x16chunkmean-u64-a | train76 | R35 | TM | D07 | d1536 | ctx262k | F597 | K66/92495 | succeeded |
| cg169-m64crossbooks262-d1536-262x16dirmean-u64-a | train76 | R35 | TM | D07 | d1536 | ctx262k | F597 | K70/92495 | succeeded |
| cg169-m64crossbooks262-d1536-262x16splitalignedmean-u128-a | train78 | R35 | TM | D07 | d1536 | ctx262k | F627 | K69/92659 | succeeded |
| cg169-m64crossbooks262-d1536-262x16transfer-u64-cut-g50-a | train76 | R18 | HT | D07 | d1536 | ctx262k | F584 | K70/92495 | succeeded |
| cg169-m64crossbooks262-d1536-65matched-u64-a | train78 | R35 | M | D07 | d1536 | ctx262k | F338 | K75/92595 | succeeded |
| cg169-m64crossbooks262-d1536-65matchedmean-u64-a | train76 | R35 | TM | D07 | d1536 | ctx262k | F618 | K75/92595 | succeeded |
| cg169-m64crossbooks262-d2048-65dir-a | train76 | R18 | M | D07 | d2048 | ctx262k | F328 | K104/224884 | succeeded |
| cg169-m64crossbooks262-d768-262x16splitalignedmean-u16-a | train78 | R24 | TM | D07 | d768 | ctx262k | F469 | K145/11705 | succeeded |
| cg169-m64crossbooks262-d768-262x16splitcutmean-u16-a | train78 | R24 | TM | D07 | d768 | ctx262k | F469 | K146/11705 | succeeded |
| cg169-m64crossbooks262-d768-65matched-u8-a | train78 | R24 | M | D07 | d768 | ctx262k | F338 | K185/11697 | succeeded |
| cg169-m64crossbooks262-q2b-a | train76 | R37 | M | D07 | 2B | qwen | F428 | – | succeeded |
| cg169-m64newbooks262-d1536-262x16splitalignedmean-u128-a | train78 | R35 | TM | D16 | d1536 | ctx262k | F627 | K69/92659 | running |
| cg169-m64newbooks262-d1536-65matched-u64-a | train78 | R35 | M | D16 | d1536 | ctx262k | F338 | K75/92595 | running |
| cg169-m64project262-d1024-262x16splitalignedmean-u44-a | train78 | R29 | TM | D22 | d1024 | ctx262k | F559 | K06/31144 | succeeded |
| cg169-m64project262-d1024-262x16splitcutmean-u44-a | train78 | R29 | TM | D22 | d1024 | ctx262k | F559 | K05/31144 | succeeded |
| cg169-m64project262-d1024-65matched-u22-a | train78 | R29 | M | D22 | d1024 | ctx262k | F347 | K42/31122 | succeeded |
| cg169-m64project262-d1536-262x16chunkmean-u64-a | train76 | R35 | TM | D22 | d1536 | ctx262k | F599 | K66/92495 | succeeded |
| cg169-m64project262-d1536-262x16dirmean-u64-a | train76 | R35 | TM | D22 | d1536 | ctx262k | F599 | K70/92495 | succeeded |
| cg169-m64project262-d1536-262x16splitalignedmean-u128-a | train78 | R35 | TM | D22 | d1536 | ctx262k | F629 | K69/92659 | succeeded |
| cg169-m64project262-d1536-262x16transfer-u64-cut-g50-a | train76 | R18 | HT | D22 | d1536 | ctx262k | F586 | K70/92495 | succeeded |
| cg169-m64project262-d1536-65matched-u64-a | train78 | R35 | M | D22 | d1536 | ctx262k | F347 | K75/92595 | succeeded |
| cg169-m64project262-d1536-65matchedmean-u64-a | train76 | R35 | TM | D22 | d1536 | ctx262k | F620 | K75/92595 | succeeded |
| cg169-m64project262-d2048-65dir-a | train76 | R18 | M | D22 | d2048 | ctx262k | F330 | K104/224884 | succeeded |
| cg169-m64project262-d768-262x16splitalignedmean-u16-a | train78 | R24 | TM | D22 | d768 | ctx262k | F471 | K145/11705 | succeeded |
| cg169-m64project262-d768-262x16splitcutmean-u16-a | train78 | R24 | TM | D22 | d768 | ctx262k | F471 | K146/11705 | succeeded |
| cg169-m64project262-d768-65matched-u8-a | train78 | R24 | M | D22 | d768 | ctx262k | F347 | K185/11697 | succeeded |
| cg169-m64project262-q2b-a | train76 | R37 | M | D22 | 2B | qwen | F462 | – | succeeded |
| cg169-ml65-d768-65x16gr-u512-recent1-tok | train36 | R40 | ML | D02 | d768 | ctx65k | F379 | K191/15281 | succeeded |
| cg169-ml65-d768-65x16gr-u512-recent4-tok | train36 | R40 | ML | D02 | d768 | ctx65k | F381 | K191/15281 | succeeded |
| cg169-ml65-d768-65x16gr-u512-spread0-tok | train36 | R40 | ML | D02 | d768 | ctx65k | F378 | K191/15281 | succeeded |
| cg169-ml65-d768-65x16gr-u512-spread1-tok | train36 | R40 | ML | D02 | d768 | ctx65k | F380 | K191/15281 | succeeded |
| cg169-ml65-d768-65x16gr-u512-spread16-tok | train36 | R40 | ML | D02 | d768 | ctx65k | F383 | K191/15281 | succeeded |
| cg169-ml65-d768-65x16gr-u512-spread4-tok | train36 | R40 | ML | D02 | d768 | ctx65k | F382 | K191/15281 | succeeded |
| cg169-newbooks262-d1536-262x16chunkmean-u64-a | train56 | R35 | TM | D16 | d1536 | ctx262k | F600 | K66/92495 | succeeded |
| cg169-newbooks262-d1536-262x16dir-u128-a | train54 | R35 | M | D16 | d1536 | ctx262k | F336 | K70/92559 | succeeded |
| cg169-newbooks262-d1536-262x16dir-u64-a | train54 | R35 | M | D16 | d1536 | ctx262k | F336 | K70/92495 | succeeded |
| cg169-newbooks262-d1536-262x16dirmean-u128-a | train54 | R35 | TM | D16 | d1536 | ctx262k | F610 | K70/92559 | succeeded |
| cg169-newbooks262-d1536-262x16dirmean-u64-a | train54 | R35 | TM | D16 | d1536 | ctx262k | F600 | K70/92495 | succeeded |
| cg169-newbooks262-d1536-262x16pool-u64-a | train65 | R35 | M | D16 | d1536 | ctx262k | F336 | K68/92495 | succeeded |
| cg169-newbooks262-d1536-262x16poolmean-u64-a | train65 | R35 | TM | D16 | d1536 | ctx262k | F600 | K68/92495 | succeeded |
| cg169-newbooks262-d1536-262x16split-u128-a | train61 | R35 | M | D16 | d1536 | ctx262k | F336 | K69/92659 | succeeded |
| cg169-newbooks262-d1536-262x16splitalignedlightmean-u128-a | train76 | R35 | SW | D16 | d1536 | ctx262k | F625 | K69/92659 | succeeded |
| cg169-newbooks262-d1536-262x16splitalignedmean-u128-a | train62 | R35 | TM | D16 | d1536 | ctx262k | F625 | K69/92659 | succeeded |
| cg169-newbooks262-d1536-262x16transfer-u64-cut-g50-a | train60 | R18 | HT | D16 | d1536 | ctx262k | F587 | K70/92495 | succeeded |
| cg169-newbooks262-d1536-65dir-a | train54 | R35 | M | D16 | d1536 | ctx262k | F336 | K76/92431 | succeeded |
| cg169-newbooks262-d1536-65matched-u128-a | train57 | R35 | M | D16 | d1536 | ctx262k | F336 | K75/92758 | succeeded |
| cg169-newbooks262-d1536-65matched-u64-a | train78 | R35 | M | D16 | d1536 | ctx262k | F336 | K75/92595 | running |
| cg169-newbooks262-d1536-65matchedlightmean-u128-a | train76 | R35 | SW | D16 | d1536 | ctx262k | F631 | K75/92758 | succeeded |
| cg169-newbooks262-d1536-65matchedmean-u128-a | train57 | R35 | TM | D16 | d1536 | ctx262k | F631 | K75/92758 | succeeded |
| cg169-newbooks262-d1536-65matchedmean-u64-a | train57 | R35 | TM | D16 | d1536 | ctx262k | F621 | K75/92595 | succeeded |
| cg169-newbooks262-q2b-tok | eval19 | R37 | M | D16 | 2B | qwen | F425 | – | succeeded |
| cg169-newbooks65-q2b-tok | eval19 | R37 | M | D17 | 2B | qwen | F426 | – | succeeded |
| cg169-newton65-d1024-65x16gr-u512-a | eval18 | R32 | NW | D02 | d1024 | ctx65k | F377 | K21/40024 | succeeded |
| cg169-newton65-d2048-65x16gr-u512-a | eval18 | R20 | NW | D02 | d2048 | ctx65k | F376 | K106/223348 | succeeded |
| cg169-newton65-d768-65x16gr-u512-a | eval17 | R40 | NW | D02 | d768 | ctx65k | F377 | K191/15281 | failed |
| cg169-newton65-d768-65x16gr-u512-b | eval18 | R40 | NW | D02 | d768 | ctx65k | F377 | K191/15281 | succeeded |
| cg169-newtonh65-d1024-65x16gsr-u1429-a | eval18 | R32 | NW | D14 | d1024 | ctx65k | F370 | K33/40941 | succeeded |
| cg169-newtonh65-d2048-65x16gr-u512-a | eval18 | R20 | NW | D14 | d2048 | ctx65k | F369 | K106/223348 | succeeded |
| cg169-newtonh65-d768-65x16gr-u534-a | eval18 | R40 | NW | D14 | d768 | ctx65k | F370 | K191/15303 | succeeded |
| cg169-newtonp65-d1024-65x16gsr-u1429-a | eval18 | R32 | NW | D21 | d1024 | ctx65k | F408 | K33/40941 | succeeded |
| cg169-newtonp65-d2048-65x16gr-u512-a | eval18 | R20 | NW | D21 | d2048 | ctx65k | F407 | K106/223348 | succeeded |
| cg169-newtonp65-d768-65x16gr-u534-a | eval18 | R40 | NW | D21 | d768 | ctx65k | F408 | K191/15303 | succeeded |
| cg169-o16-d1536-16-a | eval6 | R32 | M | D18 | d1536 | ctx16k | F12 | – | succeeded |
| cg169-o16-d1536-4-a | eval6 | R32 | M | D18 | d1536 | ctx4k | F12 | – | succeeded |
| cg169-o16-d2048-16x16g-u2048-a | eval11 | R20 | M | D18 | d2048 | ctx16k | F314 | K92/222836 | succeeded |
| cg169-o16-d2048-16x4-u2048-a | eval11 | R20 | M | D18 | d2048 | ctx16k | – | K94/222836 | succeeded |
| cg169-o16-q08-a | eval6 | R41 | M | D18 | 0.8B | qwen | – | – | succeeded |
| cg169-o16-q2b-a | eval6 | R41 | M | D18 | 2B | qwen | – | – | succeeded |
| cg169-o262-d1024-65x16g-u1429-a | eval11 | R32 | M | D19 | d1024 | ctx65k | F326 | K33/40941 | succeeded |
| cg169-o262-d1024-65x4-u1429-a | eval11 | R32 | M | D19 | d1024 | ctx65k | – | K56/40941 | succeeded |
| cg169-o262-d1024-65x4l-u1429-a | eval11 | R32 | M | D19 | d1024 | ctx65k | F79 | K56/40941 | succeeded |
| cg169-o262-d1536-262-a | eval6 | R32 | M | D19 | d1536 | ctx262k | – | – | succeeded |
| cg169-o262-d1536-65-a | eval6 | R32 | M | D19 | d1536 | ctx65k | – | – | succeeded |
| cg169-o262-d1536-65l200-a | eval6 | R32 | M | D19 | d1536 | ctx65k | F79 | – | succeeded |
| cg169-o262-d2048-262x16ih-u128-a | eval11 | R20 | M | D19 | d2048 | ctx262k | F326 | K96/225012 | succeeded |
| cg169-o262-d2048-65ih-a | eval11 | R20 | M | D19 | d2048 | ctx262k | F326 | K103/224884 | succeeded |
| cg169-o262-d2048-65x16g-u512-a | eval11 | R20 | M | D19 | d2048 | ctx65k | F326 | K106/223348 | succeeded |
| cg169-o262-d2048-65x4-u512-a | eval11 | R20 | M | D19 | d2048 | ctx65k | – | K111/223348 | succeeded |
| cg169-o262-d2048-65x4l-u512-a | eval11 | R20 | M | D19 | d2048 | ctx65k | F79 | K111/223348 | succeeded |
| cg169-o262-q2b-a | eval11 | R41 | M | D19 | 2B | qwen | – | – | succeeded |
| cg169-o65-d1024-65x16gsr-u1024-a | eval11 | R40 | M | D20 | d1024 | ctx65k | F356 | K20/40536 | succeeded |
| cg169-o65-d1024-65x16gsr-u1429-a | eval11 | R40 | M | D20 | d1024 | ctx65k | F356 | K33/40941 | succeeded |
| cg169-o65-d1024-65x4s-u1024-a | eval11 | R40 | M | D20 | d1024 | ctx65k | – | K49/40536 | succeeded |
| cg169-o65-d1024-65x4s-u1429-a | eval11 | R40 | M | D20 | d1024 | ctx65k | – | K56/40941 | succeeded |
| cg169-o65-d1536-16-a | eval6 | R32 | M | D20 | d1536 | ctx16k | – | – | succeeded |
| cg169-o65-d1536-16l200-a | eval6 | R32 | M | D20 | d1536 | ctx16k | F65 | – | succeeded |
| cg169-o65-d1536-262-a | eval6 | R32 | M | D20 | d1536 | ctx262k | – | – | succeeded |
| cg169-o65-d1536-4-a | eval6 | R32 | M | D20 | d1536 | ctx4k | – | – | succeeded |
| cg169-o65-d1536-65-a | eval6 | R32 | M | D20 | d1536 | ctx65k | – | – | succeeded |
| cg169-o65-d2048-65x16gr-u1024-a | eval11 | R20 | M | D20 | d2048 | ctx65k | F356 | K103/223860 | succeeded |
| cg169-o65-d2048-65x16gr-u2048-a | eval11 | R20 | M | D20 | d2048 | ctx65k | F356 | K103/224884 | succeeded |
| cg169-o65-d2048-65x16gr-u512-a | eval11 | R20 | M | D20 | d2048 | ctx65k | F356 | K106/223348 | succeeded |
| cg169-o65-d2048-65x4-u512-a | eval11 | R20 | M | D20 | d2048 | ctx65k | – | K111/223348 | succeeded |
| cg169-o65-q08-a | eval6 | R41 | M | D20 | 0.8B | qwen | – | – | succeeded |
| cg169-o65-q2b-a | eval6 | R41 | M | D20 | 2B | qwen | – | – | succeeded |
| cg169-p16-d1024-16x1-u128-a | eval4 | R40 | M | D01 | d1024 | ctx16k | F12 | K01/30680 | succeeded |
| cg169-p16-d1024-16x1-u256-a | eval4 | R40 | M | D01 | d1024 | ctx16k | F12 | K01/30808 | succeeded |
| cg169-p16-d1024-16x1-u32-a | eval4 | R40 | M | D01 | d1024 | ctx16k | F12 | K01/30584 | succeeded |
| cg169-p16-d1024-16x1-u8-a | eval4 | R40 | M | D01 | d1024 | ctx16k | F12 | K01/30560 | succeeded |
| cg169-p16-d1024-16x16-u128-a | eval4 | R40 | M | D01 | d1024 | ctx16k | F12 | K02/30680 | succeeded |
| cg169-p16-d1024-16x16-u256-a | eval4 | R40 | M | D01 | d1024 | ctx16k | F12 | K02/30808 | succeeded |
| cg169-p16-d1024-16x16-u32-a | eval4 | R40 | M | D01 | d1024 | ctx16k | F12 | K02/30584 | succeeded |
| cg169-p16-d1024-16x16-u8-a | eval4 | R40 | M | D01 | d1024 | ctx16k | F12 | K02/30560 | succeeded |
| cg169-p16-d1024-16x16g-u128-a | eval8 | R40 | M | D01 | d1024 | ctx16k | F14 | K03/30680 | succeeded |
| cg169-p16-d1024-16x16g-u256-a | eval8 | R40 | M | D01 | d1024 | ctx16k | F14 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16g-u32-a | eval8 | R40 | M | D01 | d1024 | ctx16k | F14 | K03/30584 | succeeded |
| cg169-p16-d1024-16x16g-u8-a | eval8 | R40 | M | D01 | d1024 | ctx16k | F14 | K03/30560 | succeeded |
| cg169-p16-d1024-16x16ge-u256-a | eval11 | R40 | M | D01 | d1024 | ctx16k | F320 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16gf-u256-a | eval11 | R40 | M | D01 | d1024 | ctx16k | F411 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16gm-u256-a | eval11 | R40 | M | D01 | d1024 | ctx16k | F322 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16gx-u256-a | eval11 | R40 | M | D01 | d1024 | ctx16k | F324 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16tail-u256-a | eval8 | R40 | M | D01 | d1024 | ctx16k | F81 | K02/30808 | succeeded |
| cg169-p16-d1024-16x4-u128-a | eval8 | R40 | M | D01 | d1024 | ctx16k | F12 | K04/30680 | succeeded |
| cg169-p16-d1024-16x4-u256-a | eval8 | R40 | M | D01 | d1024 | ctx16k | F12 | K04/30808 | succeeded |
| cg169-p16-d1024-16x4-u32-a | eval8 | R40 | M | D01 | d1024 | ctx16k | F12 | K04/30584 | succeeded |
| cg169-p16-d1024-16x4-u8-a | eval8 | R40 | M | D01 | d1024 | ctx16k | F12 | K04/30560 | succeeded |
| cg169-p16-d1536-16x1-u128-a | eval8 | R32 | M | D01 | d1536 | ctx16k | F12 | K64/90895 | succeeded |
| cg169-p16-d1536-16x1-u256-a | eval8 | R32 | M | D01 | d1536 | ctx16k | F12 | K64/91023 | succeeded |
| cg169-p16-d1536-16x1-u32-a | eval8 | R32 | M | D01 | d1536 | ctx16k | F12 | K64/90799 | succeeded |
| cg169-p16-d1536-16x1-u8-a | eval8 | R32 | M | D01 | d1536 | ctx16k | F12 | K64/90775 | succeeded |
| cg169-p16-d1536-16x16-u128-a | eval8 | R32 | M | D01 | d1536 | ctx16k | F12 | K65/90895 | succeeded |
| cg169-p16-d1536-16x16-u256-a | eval8 | R32 | M | D01 | d1536 | ctx16k | F12 | K65/91023 | succeeded |
| cg169-p16-d1536-16x16-u32-a | eval8 | R32 | M | D01 | d1536 | ctx16k | F12 | K65/90799 | succeeded |
| cg169-p16-d1536-16x16-u8-a | eval8 | R32 | M | D01 | d1536 | ctx16k | F12 | K65/90775 | succeeded |
| cg169-p16-d2048-16x1-u128-a | eval8 | R20 | M | D01 | d2048 | ctx16k | – | K91/220916 | succeeded |
| cg169-p16-d2048-16x1-u256-a | eval8 | R20 | M | D01 | d2048 | ctx16k | – | K91/221044 | succeeded |
| cg169-p16-d2048-16x1-u32-a | eval8 | R20 | M | D01 | d2048 | ctx16k | – | K91/220820 | succeeded |
| cg169-p16-d2048-16x1-u8-a | eval8 | R20 | M | D01 | d2048 | ctx16k | – | K91/220796 | succeeded |
| cg169-p16-d2048-16x16-u128-a | eval8 | R20 | M | D01 | d2048 | ctx16k | – | K93/220916 | succeeded |
| cg169-p16-d2048-16x16-u256-a | eval8 | R20 | M | D01 | d2048 | ctx16k | – | K93/221044 | succeeded |
| cg169-p16-d2048-16x16-u32-a | eval8 | R20 | M | D01 | d2048 | ctx16k | – | K93/220820 | succeeded |
| cg169-p16-d2048-16x16-u8-a | eval8 | R20 | M | D01 | d2048 | ctx16k | – | K93/220796 | succeeded |
| cg169-p16-d2048-16x16g-u1024-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F317 | K92/221812 | succeeded |
| cg169-p16-d2048-16x16g-u128-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F317 | K92/220916 | succeeded |
| cg169-p16-d2048-16x16g-u2048-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F317 | K92/222836 | succeeded |
| cg169-p16-d2048-16x16g-u256-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F317 | K92/221044 | succeeded |
| cg169-p16-d2048-16x16g-u32-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F317 | K92/220820 | succeeded |
| cg169-p16-d2048-16x16g-u512-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F317 | K92/221300 | succeeded |
| cg169-p16-d2048-16x16g-u8-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F317 | K92/220796 | succeeded |
| cg169-p16-d2048-16x4-u1024-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F649 | K94/221812 | succeeded |
| cg169-p16-d2048-16x4-u128-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F649 | K94/220916 | succeeded |
| cg169-p16-d2048-16x4-u2048-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F649 | K94/222836 | succeeded |
| cg169-p16-d2048-16x4-u256-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F649 | K94/221044 | succeeded |
| cg169-p16-d2048-16x4-u32-a | eval8 | R20 | M | D01 | d2048 | ctx16k | – | K94/220820 | succeeded |
| cg169-p16-d2048-16x4-u512-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F649 | K94/221300 | succeeded |
| cg169-p16-d2048-16x4-u8-a | eval8 | R20 | M | D01 | d2048 | ctx16k | – | K94/220796 | succeeded |
| cg169-p16-d512-16x1-u128-a | eval4 | R40 | M | D01 | d512 | ctx16k | F08 | K114/4058 | succeeded |
| cg169-p16-d512-16x1-u256-a | eval4 | R40 | M | D01 | d512 | ctx16k | F08 | K114/4186 | succeeded |
| cg169-p16-d512-16x1-u32-a | eval4 | R40 | M | D01 | d512 | ctx16k | F08 | K114/3962 | succeeded |
| cg169-p16-d512-16x1-u8-a | eval4 | R40 | M | D01 | d512 | ctx16k | F08 | K114/3938 | succeeded |
| cg169-p16-d512-16x16-u128-a | eval4 | R40 | M | D01 | d512 | ctx16k | F08 | K117/4058 | succeeded |
| cg169-p16-d512-16x16-u256-a | eval4 | R40 | M | D01 | d512 | ctx16k | F08 | K117/4186 | succeeded |
| cg169-p16-d512-16x16-u32-a | eval4 | R40 | M | D01 | d512 | ctx16k | F08 | K117/3962 | succeeded |
| cg169-p16-d512-16x16-u8-a | eval4 | R40 | M | D01 | d512 | ctx16k | F08 | K117/3938 | succeeded |
| cg169-p16-d512-16x16d16-u128-a | eval8 | R40 | M | D01 | d512 | ctx16k | – | K115/4058 | succeeded |
| cg169-p16-d512-16x16d16-u256-a | eval8 | R40 | M | D01 | d512 | ctx16k | – | K115/4186 | succeeded |
| cg169-p16-d512-16x16d16-u32-a | eval8 | R40 | M | D01 | d512 | ctx16k | – | K115/3962 | succeeded |
| cg169-p16-d512-16x16d16-u8-a | eval8 | R40 | M | D01 | d512 | ctx16k | – | K115/3938 | succeeded |
| cg169-p16-d512-16x16d4-u128-a | eval8 | R40 | M | D01 | d512 | ctx16k | – | K116/4058 | succeeded |
| cg169-p16-d512-16x16d4-u256-a | eval8 | R40 | M | D01 | d512 | ctx16k | – | K116/4186 | succeeded |
| cg169-p16-d512-16x16d4-u32-a | eval8 | R40 | M | D01 | d512 | ctx16k | – | K116/3962 | succeeded |
| cg169-p16-d512-16x16d4-u8-a | eval8 | R40 | M | D01 | d512 | ctx16k | – | K116/3938 | succeeded |
| cg169-p16-d512-16x16g-u128-a | eval6 | R40 | M | D01 | d512 | ctx16k | F313 | K118/4058 | succeeded |
| cg169-p16-d512-16x16g-u256-a | eval6 | R40 | M | D01 | d512 | ctx16k | F313 | K118/4186 | succeeded |
| cg169-p16-d512-16x16g-u32-a | eval6 | R40 | M | D01 | d512 | ctx16k | F313 | K118/3962 | succeeded |
| cg169-p16-d512-16x16g-u8-a | eval6 | R40 | M | D01 | d512 | ctx16k | F313 | K118/3938 | succeeded |
| cg169-p16-d512-16x16ga-u128-a | eval8 | R40 | M | D01 | d512 | ctx16k | F321 | K119/4058 | succeeded |
| cg169-p16-d512-16x16ga-u256-a | eval8 | R40 | M | D01 | d512 | ctx16k | F321 | K119/4186 | succeeded |
| cg169-p16-d512-16x16ga-u32-a | eval8 | R40 | M | D01 | d512 | ctx16k | F321 | K119/3962 | succeeded |
| cg169-p16-d512-16x16ga-u8-a | eval8 | R40 | M | D01 | d512 | ctx16k | F321 | K119/3938 | succeeded |
| cg169-p16-d512-16x16gs-u256-a | eval6 | R40 | M | D01 | d512 | ctx16k | – | K118/4186 | succeeded |
| cg169-p16-d512-16x16lr-u128-a | eval11 | R40 | M | D01 | d512 | ctx16k | – | K120/4058 | succeeded |
| cg169-p16-d512-16x16lr-u256-a | eval11 | R40 | M | D01 | d512 | ctx16k | – | K120/4186 | succeeded |
| cg169-p16-d512-16x16lr-u32-a | eval11 | R40 | M | D01 | d512 | ctx16k | – | K120/3962 | succeeded |
| cg169-p16-d512-16x16lr-u8-a | eval11 | R40 | M | D01 | d512 | ctx16k | – | K120/3938 | succeeded |
| cg169-p16-d512-16x16replay-u128-a | eval11 | R40 | M | D01 | d512 | ctx16k | – | K121/4058 | succeeded |
| cg169-p16-d512-16x16replay-u256-a | eval11 | R40 | M | D01 | d512 | ctx16k | – | K121/4186 | succeeded |
| cg169-p16-d512-16x16replay-u32-a | eval11 | R40 | M | D01 | d512 | ctx16k | – | K121/3962 | succeeded |
| cg169-p16-d512-16x16replay-u8-a | eval11 | R40 | M | D01 | d512 | ctx16k | – | K121/3938 | succeeded |
| cg169-p16-d512-16x16sg-u256-a | eval6 | R40 | M | D01 | d512 | ctx16k | F313 | K117/4186 | succeeded |
| cg169-p16-d512-16x16tail-u256-a | eval8 | R40 | M | D01 | d512 | ctx16k | F80 | K117/4186 | succeeded |
| cg169-p16-d512-16x4-u1024-a | eval11 | R40 | M | D01 | d512 | ctx16k | – | K122/4954 | succeeded |
| cg169-p16-d512-16x4-u1153-a | eval11 | R40 | M | D01 | d512 | ctx16k | – | K122/5083 | succeeded |
| cg169-p16-d512-16x4-u128-a | eval11 | R40 | M | D01 | d512 | ctx16k | – | K124/4058 | succeeded |
| cg169-p16-d512-16x4-u256-a | eval8 | R40 | M | D01 | d512 | ctx16k | – | K124/4186 | succeeded |
| cg169-p16-d512-16x4-u32-a | eval11 | R40 | M | D01 | d512 | ctx16k | – | K124/3962 | succeeded |
| cg169-p16-d512-16x4-u512-a | eval11 | R40 | M | D01 | d512 | ctx16k | – | K122/4442 | succeeded |
| cg169-p16-d512-16x4-u8-a | eval11 | R40 | M | D01 | d512 | ctx16k | – | K124/3938 | succeeded |
| cg169-p16-d512-16x4g-u128-a | eval11 | R40 | M | D01 | d512 | ctx16k | F321 | K126/4058 | succeeded |
| cg169-p16-d512-16x4g-u256-a | eval11 | R40 | M | D01 | d512 | ctx16k | F321 | K126/4186 | succeeded |
| cg169-p16-d512-16x4g-u32-a | eval11 | R40 | M | D01 | d512 | ctx16k | F321 | K126/3962 | succeeded |
| cg169-p16-d512-16x4g-u8-a | eval11 | R40 | M | D01 | d512 | ctx16k | F321 | K126/3938 | succeeded |
| cg169-p16-d512-16x4gs-u128-a | eval11 | R40 | M | D01 | d512 | ctx16k | F321 | K125/4058 | succeeded |
| cg169-p16-d512-16x4gs-u256-a | eval11 | R40 | M | D01 | d512 | ctx16k | F321 | K125/4186 | succeeded |
| cg169-p16-d512-16x4gs-u32-a | eval11 | R40 | M | D01 | d512 | ctx16k | F321 | K125/3962 | succeeded |
| cg169-p16-d512-16x4gs-u8-a | eval11 | R40 | M | D01 | d512 | ctx16k | F321 | K125/3938 | succeeded |
| cg169-p16-d512-16x4gs75-u32-a | eval11 | R40 | M | D01 | d512 | ctx16k | F321 | K127/3962 | succeeded |
| cg169-p16-d512-16x4gs75-u8-a | eval11 | R40 | M | D01 | d512 | ctx16k | F321 | K127/3938 | succeeded |
| cg169-p16-d512-16x4s-u128-a | eval11 | R40 | M | D01 | d512 | ctx16k | – | K123/4058 | succeeded |
| cg169-p16-d512-16x4s-u256-a | eval11 | R40 | M | D01 | d512 | ctx16k | – | K123/4186 | succeeded |
| cg169-p16-d512-16x4s-u32-a | eval11 | R40 | M | D01 | d512 | ctx16k | – | K123/3962 | succeeded |
| cg169-p16-d512-16x4s-u8-a | eval11 | R40 | M | D01 | d512 | ctx16k | – | K123/3938 | succeeded |
| cg169-p16-d512-16x4tail-u256-a | eval8 | R40 | M | D01 | d512 | ctx16k | F80 | K124/4186 | succeeded |
| cg169-p16-d512-16x64-u256-a | eval8 | R40 | M | D01 | d512 | ctx16k | – | K128/4186 | succeeded |
| cg169-p16-d768-16x1-u128-a | eval4 | R40 | M | D01 | d768 | ctx16k | F08 | K138/11548 | succeeded |
| cg169-p16-d768-16x1-u256-a | eval4 | R40 | M | D01 | d768 | ctx16k | – | K138/11676 | succeeded |
| cg169-p16-d768-16x1-u32-a | eval4 | R40 | M | D01 | d768 | ctx16k | F08 | K138/11452 | succeeded |
| cg169-p16-d768-16x1-u8-a | eval4 | R40 | M | D01 | d768 | ctx16k | F08 | K138/11428 | succeeded |
| cg169-p16-d768-16x16-u128-a | eval4 | R40 | M | D01 | d768 | ctx16k | F08 | K139/11548 | succeeded |
| cg169-p16-d768-16x16-u256-a | eval4 | R40 | M | D01 | d768 | ctx16k | – | K139/11676 | succeeded |
| cg169-p16-d768-16x16-u32-a | eval4 | R40 | M | D01 | d768 | ctx16k | F08 | K139/11452 | succeeded |
| cg169-p16-d768-16x16-u8-a | eval4 | R40 | M | D01 | d768 | ctx16k | F08 | K139/11428 | succeeded |
| cg169-p16-d768-16x16g-u128-a | eval8 | R40 | M | D01 | d768 | ctx16k | F314 | K140/11548 | succeeded |
| cg169-p16-d768-16x16g-u256-a | eval8 | R40 | M | D01 | d768 | ctx16k | F314 | K140/11676 | succeeded |
| cg169-p16-d768-16x16g-u32-a | eval8 | R40 | M | D01 | d768 | ctx16k | F314 | K140/11452 | succeeded |
| cg169-p16-d768-16x16g-u8-a | eval8 | R40 | M | D01 | d768 | ctx16k | F314 | K140/11428 | succeeded |
| cg169-p16-d768-16x16tail-u256-a | eval8 | R40 | M | D01 | d768 | ctx16k | F80 | K139/11676 | succeeded |
| cg169-p16-d768-16x4-u128-a | eval8 | R40 | M | D01 | d768 | ctx16k | – | K141/11548 | succeeded |
| cg169-p16-d768-16x4-u256-a | eval8 | R40 | M | D01 | d768 | ctx16k | – | K141/11676 | succeeded |
| cg169-p16-d768-16x4-u32-a | eval8 | R40 | M | D01 | d768 | ctx16k | – | K141/11452 | succeeded |
| cg169-p16-d768-16x4-u8-a | eval8 | R40 | M | D01 | d768 | ctx16k | – | K141/11428 | succeeded |
| cg169-p16-d768-16x4g-u128-a | eval11 | R40 | M | D01 | d768 | ctx16k | F321 | K142/11548 | succeeded |
| cg169-p16-d768-16x4g-u256-a | eval11 | R40 | M | D01 | d768 | ctx16k | F321 | K142/11676 | succeeded |
| cg169-p16-d768-16x4g-u32-a | eval11 | R40 | M | D01 | d768 | ctx16k | F321 | K142/11452 | succeeded |
| cg169-p16-d768-16x4g-u8-a | eval11 | R40 | M | D01 | d768 | ctx16k | F321 | K142/11428 | succeeded |
| cg169-p65-d1024-65x1-u1024-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F443 | K16/40536 | succeeded |
| cg169-p65-d1024-65x1-u128-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F443 | K17/39640 | succeeded |
| cg169-p65-d1024-65x1-u256-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F443 | K16/39768 | succeeded |
| cg169-p65-d1024-65x1-u32-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F443 | K17/39544 | succeeded |
| cg169-p65-d1024-65x1-u512-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F443 | K16/40024 | succeeded |
| cg169-p65-d1024-65x1-u64-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F443 | K17/39576 | succeeded |
| cg169-p65-d1024-65x1-u8-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F443 | K17/39520 | succeeded |
| cg169-p65-d1024-65x16-u1024-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F443 | K18/40536 | succeeded |
| cg169-p65-d1024-65x16-u128-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F443 | K18/39640 | succeeded |
| cg169-p65-d1024-65x16-u1429-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F456 | K31/40941 | succeeded |
| cg169-p65-d1024-65x16-u256-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F443 | K18/39768 | succeeded |
| cg169-p65-d1024-65x16-u32-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F443 | K18/39544 | succeeded |
| cg169-p65-d1024-65x16-u512-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F443 | K18/40024 | succeeded |
| cg169-p65-d1024-65x16-u64-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F443 | K18/39576 | succeeded |
| cg169-p65-d1024-65x16-u8-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F443 | K18/39520 | succeeded |
| cg169-p65-d1024-65x16ad4k-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F445 | K37/30680 | succeeded |
| cg169-p65-d1024-65x16ad4k-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F445 | K37/30808 | succeeded |
| cg169-p65-d1024-65x16ad4k-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F445 | K37/30584 | succeeded |
| cg169-p65-d1024-65x16ad4k-u384-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F445 | K37/30936 | succeeded |
| cg169-p65-d1024-65x16ad4k-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F445 | K37/30616 | succeeded |
| cg169-p65-d1024-65x16ad4k-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F445 | K37/30560 | succeeded |
| cg169-p65-d1024-65x16ad4kqg-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K37/30808 | succeeded |
| cg169-p65-d1024-65x16g-u1024-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F447 | K21/40536 | succeeded |
| cg169-p65-d1024-65x16g-u128-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F447 | K30/39640 | succeeded |
| cg169-p65-d1024-65x16g-u1429-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K32/40941 | succeeded |
| cg169-p65-d1024-65x16g-u256-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F447 | K21/39768 | succeeded |
| cg169-p65-d1024-65x16g-u32-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F447 | K30/39544 | succeeded |
| cg169-p65-d1024-65x16g-u512-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F447 | K21/40024 | succeeded |
| cg169-p65-d1024-65x16g-u64-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F447 | K30/39576 | succeeded |
| cg169-p65-d1024-65x16g-u8-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F447 | K30/39520 | succeeded |
| cg169-p65-d1024-65x16gavg-u128-a | train41 | R40 | Z | D02 | d1024 | ctx65k | F90 | K20/39640 | succeeded |
| cg169-p65-d1024-65x16gavg-u256-a | train41 | R40 | Z | D02 | d1024 | ctx65k | F83 | K20/39768 | succeeded |
| cg169-p65-d1024-65x16gavg-u512-a | train41 | R40 | Z | D02 | d1024 | ctx65k | F84 | K20/40024 | succeeded |
| cg169-p65-d1024-65x16gd4k-u1024-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K19/31576 | succeeded |
| cg169-p65-d1024-65x16gd4k-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K45/30680 | succeeded |
| cg169-p65-d1024-65x16gd4k-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K45/30808 | succeeded |
| cg169-p65-d1024-65x16gd4k-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K45/30584 | succeeded |
| cg169-p65-d1024-65x16gd4k-u384-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K45/30936 | succeeded |
| cg169-p65-d1024-65x16gd4k-u512-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K45/31064 | succeeded |
| cg169-p65-d1024-65x16gd4k-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K45/30616 | succeeded |
| cg169-p65-d1024-65x16gd4k-u768-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K45/31320 | succeeded |
| cg169-p65-d1024-65x16gd4k-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K45/30560 | succeeded |
| cg169-p65-d1024-65x16gd4k-u896-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K19/31448 | succeeded |
| cg169-p65-d1024-65x16gd4kcap1p15m-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K27/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kcap1p15m-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K27/30584 | succeeded |
| cg169-p65-d1024-65x16gd4kcap1p15m-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K27/30616 | succeeded |
| cg169-p65-d1024-65x16gd4kcap1p15m-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K27/30560 | succeeded |
| cg169-p65-d1024-65x16gd4kcap1p35m-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K22/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kcap1p35m-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K22/30584 | succeeded |
| cg169-p65-d1024-65x16gd4kcap1p35m-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K22/30616 | succeeded |
| cg169-p65-d1024-65x16gd4kcap1p35m-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K22/30560 | succeeded |
| cg169-p65-d1024-65x16gd4kcool-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K34/30808 | succeeded |
| cg169-p65-d1024-65x16gd4kcool-u768-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K46/31320 | succeeded |
| cg169-p65-d1024-65x16gd4kgattn2-u128-a | train35 | R40 | M | D02 | d1024 | ctx65k | F448 | K24/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kgattn2-u32-a | train35 | R40 | M | D02 | d1024 | ctx65k | F448 | K24/30584 | succeeded |
| cg169-p65-d1024-65x16gd4kgattn2-u64-a | train35 | R40 | M | D02 | d1024 | ctx65k | F448 | K24/30616 | succeeded |
| cg169-p65-d1024-65x16gd4kgattn2-u8-a | train35 | R40 | M | D02 | d1024 | ctx65k | F448 | K24/30560 | succeeded |
| cg169-p65-d1024-65x16gd4kgattn4-u128-a | train35 | R40 | M | D02 | d1024 | ctx65k | F448 | K25/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kgattn4-u32-a | train35 | R40 | M | D02 | d1024 | ctx65k | F448 | K25/30584 | succeeded |
| cg169-p65-d1024-65x16gd4kgattn4-u64-a | train35 | R40 | M | D02 | d1024 | ctx65k | F448 | K25/30616 | succeeded |
| cg169-p65-d1024-65x16gd4kgattn4-u8-a | train35 | R40 | M | D02 | d1024 | ctx65k | F448 | K25/30560 | succeeded |
| cg169-p65-d1024-65x16gd4kkv1-u128-a | train33 | R40 | M | D02 | d1024 | ctx65k | F449 | K26/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kkv1-u256-a | train33 | R40 | M | D02 | d1024 | ctx65k | F449 | K40/30808 | succeeded |
| cg169-p65-d1024-65x16gd4kkv1-u32-a | train33 | R40 | M | D02 | d1024 | ctx65k | F449 | K26/30584 | succeeded |
| cg169-p65-d1024-65x16gd4kkv1-u384-a | train33 | R40 | M | D02 | d1024 | ctx65k | F449 | K40/30936 | succeeded |
| cg169-p65-d1024-65x16gd4kkv1-u512-a | train33 | R40 | M | D02 | d1024 | ctx65k | F449 | K40/31064 | succeeded |
| cg169-p65-d1024-65x16gd4kkv1-u64-a | train33 | R40 | M | D02 | d1024 | ctx65k | F449 | K26/30616 | succeeded |
| cg169-p65-d1024-65x16gd4kkv1-u8-a | train33 | R40 | M | D02 | d1024 | ctx65k | F449 | K26/30560 | succeeded |
| cg169-p65-d1024-65x16gd4klf128-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K35/30808 | succeeded |
| cg169-p65-d1024-65x16gd4kmean-u768-a | train49 | R28 | TM | D02 | d1024 | ctx65k | F537 | K45/31320 | succeeded |
| cg169-p65-d1024-65x16gd4kmean128f50-u256-a | train44 | R23 | Z | D02 | d1024 | ctx65k | F91 | K45/30808 | succeeded |
| cg169-p65-d1024-65x16gd4kmean512f50-u768-a | train44 | R23 | Z | D02 | d1024 | ctx65k | F92 | K45/31320 | succeeded |
| cg169-p65-d1024-65x16gd4kpeerhalf-u128-a | train40 | R40 | Z | D02 | d1024 | ctx65k | F87 | K28/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kqa-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F445 | K45/30808 | succeeded |
| cg169-p65-d1024-65x16gd4kqb-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K23/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kqb-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K23/30584 | succeeded |
| cg169-p65-d1024-65x16gd4kqb-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K23/30616 | succeeded |
| cg169-p65-d1024-65x16gd4kqb-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K23/30560 | succeeded |
| cg169-p65-d1024-65x16gd4kqbtoreg-u128-a | eval20 | R40 | QB | D02 | d1024 | ctx65k | F28 | K23/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kr-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F410 | K45/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kr-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F410 | K45/30808 | succeeded |
| cg169-p65-d1024-65x16gd4kr-u384-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F410 | K45/30936 | succeeded |
| cg169-p65-d1024-65x16gd4kr-u512-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F410 | K45/31064 | succeeded |
| cg169-p65-d1024-65x16gd4kr-u768-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F410 | K45/31320 | succeeded |
| cg169-p65-d1024-65x16gd4kregtoqb-u128-a | eval20 | R40 | QB | D02 | d1024 | ctx65k | F27 | K45/30680 | succeeded |
| cg169-p65-d1024-65x16gd4krelabelswap-u128-a | train38 | R40 | M | D02 | d1024 | ctx65k | F448 | K28/30680 | succeeded |
| cg169-p65-d1024-65x16gd4krelabelswap-u32-a | train38 | R40 | M | D02 | d1024 | ctx65k | F448 | K28/30584 | succeeded |
| cg169-p65-d1024-65x16gd4krelabelswap-u64-a | train38 | R40 | M | D02 | d1024 | ctx65k | F448 | K28/30616 | succeeded |
| cg169-p65-d1024-65x16gd4krelabelswap-u8-a | train38 | R40 | M | D02 | d1024 | ctx65k | F448 | K28/30560 | succeeded |
| cg169-p65-d1024-65x16gd4krelabelweight-u128-a | train38 | R40 | M | D02 | d1024 | ctx65k | F448 | K29/30680 | succeeded |
| cg169-p65-d1024-65x16gd4krelabelweight-u32-a | train38 | R40 | M | D02 | d1024 | ctx65k | F448 | K29/30584 | succeeded |
| cg169-p65-d1024-65x16gd4krelabelweight-u64-a | train38 | R40 | M | D02 | d1024 | ctx65k | F448 | K29/30616 | succeeded |
| cg169-p65-d1024-65x16gd4krelabelweight-u8-a | train38 | R40 | M | D02 | d1024 | ctx65k | F448 | K29/30560 | succeeded |
| cg169-p65-d1024-65x16gd4ks65537-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K39/30680 | succeeded |
| cg169-p65-d1024-65x16gd4ks65537-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K39/30808 | succeeded |
| cg169-p65-d1024-65x16gd4ks65537-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K39/30584 | succeeded |
| cg169-p65-d1024-65x16gd4ks65537-u384-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K39/30936 | succeeded |
| cg169-p65-d1024-65x16gd4ks65537-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K39/30616 | succeeded |
| cg169-p65-d1024-65x16gd4ks65537-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K39/30560 | succeeded |
| cg169-p65-d1024-65x16gd4ks65538-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K38/30680 | succeeded |
| cg169-p65-d1024-65x16gd4ks65538-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K38/30808 | succeeded |
| cg169-p65-d1024-65x16gd4ks65538-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K38/30584 | succeeded |
| cg169-p65-d1024-65x16gd4ks65538-u384-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K38/30936 | succeeded |
| cg169-p65-d1024-65x16gd4ks65538-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K38/30616 | succeeded |
| cg169-p65-d1024-65x16gd4ks65538-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K38/30560 | succeeded |
| cg169-p65-d1024-65x16gd4ksf128-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K36/30808 | succeeded |
| cg169-p65-d1024-65x16gp128-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K43/30808 | succeeded |
| cg169-p65-d1024-65x16gp128-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K43/30936 | succeeded |
| cg169-p65-d1024-65x16gp128-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K43/30712 | succeeded |
| cg169-p65-d1024-65x16gp128-u384-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K43/31064 | succeeded |
| cg169-p65-d1024-65x16gp128-u512-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K43/31192 | succeeded |
| cg169-p65-d1024-65x16gp128-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K43/30744 | succeeded |
| cg169-p65-d1024-65x16gp128-u640-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K43/31320 | succeeded |
| cg169-p65-d1024-65x16gp128-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K43/30688 | succeeded |
| cg169-p65-d1024-65x16gp128r-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F410 | K43/30936 | succeeded |
| cg169-p65-d1024-65x16gp128r-u384-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F410 | K43/31064 | succeeded |
| cg169-p65-d1024-65x16gp128r-u512-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F410 | K43/31192 | succeeded |
| cg169-p65-d1024-65x16gp128r-u640-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F410 | K43/31320 | succeeded |
| cg169-p65-d1024-65x16gp256-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K41/30936 | succeeded |
| cg169-p65-d1024-65x16gp256-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K41/31064 | succeeded |
| cg169-p65-d1024-65x16gp256-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K41/30840 | succeeded |
| cg169-p65-d1024-65x16gp256-u512-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K41/31320 | succeeded |
| cg169-p65-d1024-65x16gp256-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K41/30872 | succeeded |
| cg169-p65-d1024-65x16gp256-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K41/30816 | succeeded |
| cg169-p65-d1024-65x16gp256r-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F410 | K41/30936 | succeeded |
| cg169-p65-d1024-65x16gp256r-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F410 | K41/31064 | succeeded |
| cg169-p65-d1024-65x16gp256r-u512-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F410 | K41/31320 | succeeded |
| cg169-p65-d1024-65x16gr-u1024-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F389 | K21/40536 | succeeded |
| cg169-p65-d1024-65x16gr-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F410 | K30/39640 | succeeded |
| cg169-p65-d1024-65x16gr-u1429-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F455 | K32/40941 | succeeded |
| cg169-p65-d1024-65x16gr-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F389 | K21/39768 | succeeded |
| cg169-p65-d1024-65x16gr-u512-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F389 | K21/40024 | succeeded |
| cg169-p65-d1024-65x16grdm-u1024-a | eval13 | R40 | M | D02 | d1024 | ctx65k | F390 | K21/40536 | succeeded |
| cg169-p65-d1024-65x16grdp-u1024-a | eval13 | R40 | M | D02 | d1024 | ctx65k | F391 | K21/40536 | succeeded |
| cg169-p65-d1024-65x16grum-u1024-a | eval13 | R40 | M | D02 | d1024 | ctx65k | F403 | K21/40536 | succeeded |
| cg169-p65-d1024-65x16grup-u1024-a | eval13 | R40 | M | D02 | d1024 | ctx65k | F404 | K21/40536 | succeeded |
| cg169-p65-d1024-65x16gs-u1024-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F447 | K20/40536 | succeeded |
| cg169-p65-d1024-65x16gs-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F447 | K20/39640 | succeeded |
| cg169-p65-d1024-65x16gs-u1429-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K33/40941 | succeeded |
| cg169-p65-d1024-65x16gs-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F447 | K20/39768 | succeeded |
| cg169-p65-d1024-65x16gs-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F447 | K20/39544 | succeeded |
| cg169-p65-d1024-65x16gs-u512-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F447 | K20/40024 | succeeded |
| cg169-p65-d1024-65x16gs-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F447 | K20/39576 | succeeded |
| cg169-p65-d1024-65x16gs-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F447 | K20/39520 | succeeded |
| cg169-p65-d1024-65x16gsr-u1024-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F389 | K20/40536 | succeeded |
| cg169-p65-d1024-65x16gsr-u1429-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F455 | K33/40941 | succeeded |
| cg169-p65-d1024-65x32gd4k-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K48/30680 | succeeded |
| cg169-p65-d1024-65x32gd4k-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K48/30808 | succeeded |
| cg169-p65-d1024-65x32gd4k-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K48/30584 | succeeded |
| cg169-p65-d1024-65x32gd4k-u384-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K48/30936 | succeeded |
| cg169-p65-d1024-65x32gd4k-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K48/30616 | succeeded |
| cg169-p65-d1024-65x32gd4k-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K48/30560 | succeeded |
| cg169-p65-d1024-65x4-u1024-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F443 | K51/40536 | succeeded |
| cg169-p65-d1024-65x4-u128-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F443 | K53/39640 | succeeded |
| cg169-p65-d1024-65x4-u1429-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F456 | K55/40941 | succeeded |
| cg169-p65-d1024-65x4-u256-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F443 | K51/39768 | succeeded |
| cg169-p65-d1024-65x4-u32-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F443 | K53/39544 | succeeded |
| cg169-p65-d1024-65x4-u512-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F443 | K51/40024 | succeeded |
| cg169-p65-d1024-65x4-u64-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F443 | K53/39576 | succeeded |
| cg169-p65-d1024-65x4-u8-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F443 | K53/39520 | succeeded |
| cg169-p65-d1024-65x4a10-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F63 | K53/39640 | succeeded |
| cg169-p65-d1024-65x4avg-u128-a | train41 | R40 | Z | D02 | d1024 | ctx65k | F95 | K49/39640 | succeeded |
| cg169-p65-d1024-65x4avg-u256-a | train41 | R40 | Z | D02 | d1024 | ctx65k | F93 | K49/39768 | succeeded |
| cg169-p65-d1024-65x4avg-u512-a | train41 | R40 | Z | D02 | d1024 | ctx65k | F94 | K49/40024 | succeeded |
| cg169-p65-d1024-65x4d4k-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F456 | K60/30680 | succeeded |
| cg169-p65-d1024-65x4d4k-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F456 | K60/30808 | succeeded |
| cg169-p65-d1024-65x4d4k-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F456 | K60/30584 | succeeded |
| cg169-p65-d1024-65x4d4k-u384-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F456 | K60/30936 | succeeded |
| cg169-p65-d1024-65x4d4k-u512-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F456 | K60/31064 | succeeded |
| cg169-p65-d1024-65x4d4k-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F456 | K60/30616 | succeeded |
| cg169-p65-d1024-65x4d4k-u768-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F456 | K60/31320 | succeeded |
| cg169-p65-d1024-65x4d4k-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F456 | K60/30560 | succeeded |
| cg169-p65-d1024-65x4e-u1024-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F454 | K50/40536 | succeeded |
| cg169-p65-d1024-65x4e-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F454 | K54/39640 | succeeded |
| cg169-p65-d1024-65x4e-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F454 | K50/39768 | succeeded |
| cg169-p65-d1024-65x4e-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F454 | K54/39544 | succeeded |
| cg169-p65-d1024-65x4e-u512-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F454 | K50/40024 | succeeded |
| cg169-p65-d1024-65x4e-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F454 | K54/39576 | succeeded |
| cg169-p65-d1024-65x4e-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F454 | K54/39520 | succeeded |
| cg169-p65-d1024-65x4g-u1024-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F447 | K52/40536 | succeeded |
| cg169-p65-d1024-65x4g-u128-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F447 | K52/39640 | succeeded |
| cg169-p65-d1024-65x4g-u1429-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K57/40941 | succeeded |
| cg169-p65-d1024-65x4g-u256-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F447 | K52/39768 | succeeded |
| cg169-p65-d1024-65x4g-u32-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F447 | K52/39544 | succeeded |
| cg169-p65-d1024-65x4g-u512-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F447 | K52/40024 | succeeded |
| cg169-p65-d1024-65x4g-u64-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F447 | K52/39576 | succeeded |
| cg169-p65-d1024-65x4g-u8-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F447 | K52/39520 | succeeded |
| cg169-p65-d1024-65x4gd4k-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K58/30680 | succeeded |
| cg169-p65-d1024-65x4gd4k-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K58/30808 | succeeded |
| cg169-p65-d1024-65x4gd4k-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K58/30584 | succeeded |
| cg169-p65-d1024-65x4gd4k-u384-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K58/30936 | succeeded |
| cg169-p65-d1024-65x4gd4k-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K58/30616 | succeeded |
| cg169-p65-d1024-65x4gd4k-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K58/30560 | succeeded |
| cg169-p65-d1024-65x4gr-u1024-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F389 | K52/40536 | succeeded |
| cg169-p65-d1024-65x4gr-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F389 | K52/39640 | succeeded |
| cg169-p65-d1024-65x4gr-u1429-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F455 | K57/40941 | succeeded |
| cg169-p65-d1024-65x4gr-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F389 | K52/39768 | succeeded |
| cg169-p65-d1024-65x4h-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F456 | K59/30936 | succeeded |
| cg169-p65-d1024-65x4h-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F456 | K59/31064 | succeeded |
| cg169-p65-d1024-65x4h-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F456 | K59/30840 | succeeded |
| cg169-p65-d1024-65x4h-u512-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F456 | K59/31320 | succeeded |
| cg169-p65-d1024-65x4h-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F456 | K59/30872 | succeeded |
| cg169-p65-d1024-65x4h-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F456 | K59/30816 | succeeded |
| cg169-p65-d1024-65x4l2025-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F413 | K53/39640 | succeeded |
| cg169-p65-d1024-65x4s-u1024-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F443 | K49/40536 | succeeded |
| cg169-p65-d1024-65x4s-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F443 | K49/39640 | succeeded |
| cg169-p65-d1024-65x4s-u1429-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F456 | K56/40941 | succeeded |
| cg169-p65-d1024-65x4s-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F443 | K49/39768 | succeeded |
| cg169-p65-d1024-65x4s-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F443 | K49/39544 | succeeded |
| cg169-p65-d1024-65x4s-u512-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F443 | K49/40024 | succeeded |
| cg169-p65-d1024-65x4s-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F443 | K49/39576 | succeeded |
| cg169-p65-d1024-65x4s-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F443 | K49/39520 | succeeded |
| cg169-p65-d1024-65x8gd4k-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K61/30680 | succeeded |
| cg169-p65-d1024-65x8gd4k-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K61/30808 | succeeded |
| cg169-p65-d1024-65x8gd4k-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K61/30584 | succeeded |
| cg169-p65-d1024-65x8gd4k-u384-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K61/30936 | succeeded |
| cg169-p65-d1024-65x8gd4k-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K61/30616 | succeeded |
| cg169-p65-d1024-65x8gd4k-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K61/30560 | succeeded |
| cg169-p65-d1024-65x8gd4ks65537-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K63/30680 | succeeded |
| cg169-p65-d1024-65x8gd4ks65537-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K63/30808 | succeeded |
| cg169-p65-d1024-65x8gd4ks65537-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K63/30584 | succeeded |
| cg169-p65-d1024-65x8gd4ks65537-u384-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K63/30936 | succeeded |
| cg169-p65-d1024-65x8gd4ks65537-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K63/30616 | succeeded |
| cg169-p65-d1024-65x8gd4ks65537-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K63/30560 | succeeded |
| cg169-p65-d1024-65x8gd4ks65538-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K62/30680 | succeeded |
| cg169-p65-d1024-65x8gd4ks65538-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K62/30808 | succeeded |
| cg169-p65-d1024-65x8gd4ks65538-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K62/30584 | succeeded |
| cg169-p65-d1024-65x8gd4ks65538-u384-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K62/30936 | succeeded |
| cg169-p65-d1024-65x8gd4ks65538-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K62/30616 | succeeded |
| cg169-p65-d1024-65x8gd4ks65538-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K62/30560 | succeeded |
| cg169-p65-d1536-65x16-u1024-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F456 | K73/118410 | succeeded |
| cg169-p65-d1536-65x16-u128-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F443 | K74/117514 | succeeded |
| cg169-p65-d1536-65x16-u256-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F456 | K73/117642 | succeeded |
| cg169-p65-d1536-65x16-u32-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F443 | K74/117418 | succeeded |
| cg169-p65-d1536-65x16-u512-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F456 | K73/117898 | succeeded |
| cg169-p65-d1536-65x16-u64-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F443 | K74/117450 | succeeded |
| cg169-p65-d1536-65x16-u8-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F443 | K74/117394 | succeeded |
| cg169-p65-d1536-65x16cp4-u128-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F456 | K78/117514 | succeeded |
| cg169-p65-d1536-65x16cp4-u256-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F456 | K78/117642 | succeeded |
| cg169-p65-d1536-65x16cp4-u32-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F456 | K78/117418 | succeeded |
| cg169-p65-d1536-65x16cp4-u512-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F456 | K78/117898 | succeeded |
| cg169-p65-d1536-65x16cp4-u64-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F456 | K78/117450 | succeeded |
| cg169-p65-d1536-65x16cp4-u8-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F456 | K78/117394 | succeeded |
| cg169-p65-d1536-65x16g-u128-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K77/117514 | succeeded |
| cg169-p65-d1536-65x16g-u256-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K77/117642 | succeeded |
| cg169-p65-d1536-65x16g-u32-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K77/117418 | succeeded |
| cg169-p65-d1536-65x16g-u512-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K77/117898 | succeeded |
| cg169-p65-d1536-65x16g-u64-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K77/117450 | succeeded |
| cg169-p65-d1536-65x16g-u8-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K77/117394 | succeeded |
| cg169-p65-d1536-65x16gd4k-u1024-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K76/91791 | succeeded |
| cg169-p65-d1536-65x16gd4k-u128-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K79/90895 | succeeded |
| cg169-p65-d1536-65x16gd4k-u1280-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K76/92047 | succeeded |
| cg169-p65-d1536-65x16gd4k-u1536-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K76/92303 | succeeded |
| cg169-p65-d1536-65x16gd4k-u1664-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K76/92431 | succeeded |
| cg169-p65-d1536-65x16gd4k-u1792-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K76/92559 | succeeded |
| cg169-p65-d1536-65x16gd4k-u2048-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K76/92815 | succeeded |
| cg169-p65-d1536-65x16gd4k-u2304-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K76/93071 | succeeded |
| cg169-p65-d1536-65x16gd4k-u256-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K79/91023 | succeeded |
| cg169-p65-d1536-65x16gd4k-u2560-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K76/93327 | succeeded |
| cg169-p65-d1536-65x16gd4k-u32-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K79/90799 | succeeded |
| cg169-p65-d1536-65x16gd4k-u384-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K79/91151 | succeeded |
| cg169-p65-d1536-65x16gd4k-u512-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K79/91279 | succeeded |
| cg169-p65-d1536-65x16gd4k-u64-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K79/90831 | succeeded |
| cg169-p65-d1536-65x16gd4k-u768-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K79/91535 | succeeded |
| cg169-p65-d1536-65x16gd4k-u8-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K79/90775 | succeeded |
| cg169-p65-d1536-65x16gd4kcool-u768-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K80/91535 | succeeded |
| cg169-p65-d1536-65x16gd4kmean-u2048-a | train49 | R35 | TM | D02 | d1536 | ctx65k | F579 | K76/92815 | succeeded |
| cg169-p65-d1536-65x16gd4kmean-u2560-a | train49 | R35 | TM | D02 | d1536 | ctx65k | F644 | K76/93327 | succeeded |
| cg169-p65-d1536-65x16gd4kmean-u768-a | train49 | R35 | TM | D02 | d1536 | ctx65k | F577 | K79/91535 | succeeded |
| cg169-p65-d1536-65x16gd4ks65537-u128-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K81/90895 | succeeded |
| cg169-p65-d1536-65x32gd4k-u1024-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K83/91791 | succeeded |
| cg169-p65-d1536-65x32gd4k-u128-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K83/90895 | succeeded |
| cg169-p65-d1536-65x32gd4k-u256-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K83/91023 | succeeded |
| cg169-p65-d1536-65x32gd4k-u512-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K83/91279 | succeeded |
| cg169-p65-d1536-65x32gd4k-u768-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K83/91535 | succeeded |
| cg169-p65-d1536-65x4-u1024-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F456 | K85/118410 | succeeded |
| cg169-p65-d1536-65x4-u128-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F443 | K86/117514 | succeeded |
| cg169-p65-d1536-65x4-u256-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F456 | K85/117642 | succeeded |
| cg169-p65-d1536-65x4-u32-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F443 | K86/117418 | succeeded |
| cg169-p65-d1536-65x4-u512-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F456 | K85/117898 | succeeded |
| cg169-p65-d1536-65x4-u64-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F443 | K86/117450 | succeeded |
| cg169-p65-d1536-65x4-u8-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F443 | K86/117394 | succeeded |
| cg169-p65-d1536-65x4a10-u128-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F63 | K86/117514 | succeeded |
| cg169-p65-d1536-65x4cp4-u128-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F456 | K88/117514 | succeeded |
| cg169-p65-d1536-65x4cp4-u256-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F456 | K88/117642 | succeeded |
| cg169-p65-d1536-65x4cp4-u32-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F456 | K88/117418 | succeeded |
| cg169-p65-d1536-65x4cp4-u512-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F456 | K88/117898 | succeeded |
| cg169-p65-d1536-65x4cp4-u64-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F456 | K88/117450 | succeeded |
| cg169-p65-d1536-65x4cp4-u8-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F456 | K88/117394 | succeeded |
| cg169-p65-d1536-65x4g-u128-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K87/117514 | succeeded |
| cg169-p65-d1536-65x4g-u256-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K87/117642 | succeeded |
| cg169-p65-d1536-65x4g-u32-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K87/117418 | succeeded |
| cg169-p65-d1536-65x4g-u512-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K87/117898 | succeeded |
| cg169-p65-d1536-65x4g-u64-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K87/117450 | succeeded |
| cg169-p65-d1536-65x4g-u8-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K87/117394 | succeeded |
| cg169-p65-d1536-65x4gd4k-u1024-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K84/91791 | succeeded |
| cg169-p65-d1536-65x4gd4k-u128-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K84/90895 | succeeded |
| cg169-p65-d1536-65x4gd4k-u256-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K84/91023 | succeeded |
| cg169-p65-d1536-65x4gd4k-u512-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K84/91279 | succeeded |
| cg169-p65-d1536-65x4gd4k-u768-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K84/91535 | succeeded |
| cg169-p65-d1536-65x8gd4k-u1024-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K89/91791 | succeeded |
| cg169-p65-d1536-65x8gd4k-u128-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K89/90895 | succeeded |
| cg169-p65-d1536-65x8gd4k-u256-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K89/91023 | succeeded |
| cg169-p65-d1536-65x8gd4k-u512-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K89/91279 | succeeded |
| cg169-p65-d1536-65x8gd4k-u768-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K89/91535 | succeeded |
| cg169-p65-d1536-65x8gd4ks65537-u128-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F448 | K90/90895 | succeeded |
| cg169-p65-d2048-65x16-u128-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F456 | K105/222964 | succeeded |
| cg169-p65-d2048-65x16-u256-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F456 | K105/223092 | succeeded |
| cg169-p65-d2048-65x16-u32-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F443 | K105/222868 | succeeded |
| cg169-p65-d2048-65x16-u512-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F456 | K105/223348 | succeeded |
| cg169-p65-d2048-65x16-u64-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F443 | K105/222900 | succeeded |
| cg169-p65-d2048-65x16-u8-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F443 | K105/222844 | succeeded |
| cg169-p65-d2048-65x16g-u1024-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K103/223860 | succeeded |
| cg169-p65-d2048-65x16g-u128-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K106/222964 | succeeded |
| cg169-p65-d2048-65x16g-u2048-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K103/224884 | succeeded |
| cg169-p65-d2048-65x16g-u256-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K106/223092 | succeeded |
| cg169-p65-d2048-65x16g-u32-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K106/222868 | succeeded |
| cg169-p65-d2048-65x16g-u512-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K106/223348 | succeeded |
| cg169-p65-d2048-65x16g-u64-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K106/222900 | succeeded |
| cg169-p65-d2048-65x16g-u8-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K106/222844 | succeeded |
| cg169-p65-d2048-65x16gd4k-u1024-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K101/221812 | succeeded |
| cg169-p65-d2048-65x16gd4k-u128-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K101/220916 | succeeded |
| cg169-p65-d2048-65x16gd4k-u1466-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K101/222254 | succeeded |
| cg169-p65-d2048-65x16gd4k-u1536-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K101/222324 | succeeded |
| cg169-p65-d2048-65x16gd4k-u1594-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K101/222382 | succeeded |
| cg169-p65-d2048-65x16gd4k-u1850-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K101/222638 | succeeded |
| cg169-p65-d2048-65x16gd4k-u2048-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K101/222836 | succeeded |
| cg169-p65-d2048-65x16gd4k-u2048-recentn125-a | train34 | R20 | M | D02 | d2048 | ctx65k | F452 | K101/222836 | succeeded |
| cg169-p65-d2048-65x16gd4k-u2048-recentp125-a | train34 | R20 | M | D02 | d2048 | ctx65k | F453 | K101/222836 | succeeded |
| cg169-p65-d2048-65x16gd4k-u2176-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K104/222964 | succeeded |
| cg169-p65-d2048-65x16gd4k-u2304-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K104/223092 | succeeded |
| cg169-p65-d2048-65x16gd4k-u2362-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K104/223150 | succeeded |
| cg169-p65-d2048-65x16gd4k-u256-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K101/221044 | succeeded |
| cg169-p65-d2048-65x16gd4k-u2560-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K104/223348 | succeeded |
| cg169-p65-d2048-65x16gd4k-u3072-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K104/223860 | succeeded |
| cg169-p65-d2048-65x16gd4k-u32-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K101/220820 | succeeded |
| cg169-p65-d2048-65x16gd4k-u3386-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K104/224174 | succeeded |
| cg169-p65-d2048-65x16gd4k-u3584-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K104/224372 | succeeded |
| cg169-p65-d2048-65x16gd4k-u384-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K101/221172 | succeeded |
| cg169-p65-d2048-65x16gd4k-u4096-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K104/224884 | succeeded |
| cg169-p65-d2048-65x16gd4k-u4352-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K107/225140 | succeeded |
| cg169-p65-d2048-65x16gd4k-u4608-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K107/225396 | succeeded |
| cg169-p65-d2048-65x16gd4k-u4864-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K107/225652 | succeeded |
| cg169-p65-d2048-65x16gd4k-u512-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K101/221300 | succeeded |
| cg169-p65-d2048-65x16gd4k-u5120-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K107/225908 | succeeded |
| cg169-p65-d2048-65x16gd4k-u5376-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K107/226164 | succeeded |
| cg169-p65-d2048-65x16gd4k-u5632-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K107/226420 | succeeded |
| cg169-p65-d2048-65x16gd4k-u5888-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K107/226676 | succeeded |
| cg169-p65-d2048-65x16gd4k-u6144-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K107/226932 | succeeded |
| cg169-p65-d2048-65x16gd4k-u64-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K101/220852 | succeeded |
| cg169-p65-d2048-65x16gd4k-u768-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K101/221556 | succeeded |
| cg169-p65-d2048-65x16gd4k-u8-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K101/220796 | succeeded |
| cg169-p65-d2048-65x16gd4kcool-u2048-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K102/222836 | succeeded |
| cg169-p65-d2048-65x16gd4kmean-u4096-a | train49 | R18 | TM | D02 | d2048 | ctx65k | F513 | K104/224884 | succeeded |
| cg169-p65-d2048-65x16gd4kmean-u5120-a | train49 | R18 | TM | D02 | d2048 | ctx65k | F527 | K107/225908 | succeeded |
| cg169-p65-d2048-65x16gd4kmean-u6144-a | train49 | R18 | TM | D02 | d2048 | ctx65k | F533 | K107/226932 | succeeded |
| cg169-p65-d2048-65x16gd4kmean1536f50-u2048-a | train44 | R20 | Z | D02 | d2048 | ctx65k | F96 | K101/222836 | succeeded |
| cg169-p65-d2048-65x16gd4kmean1850f50-u2048-a | train44 | R20 | Z | D02 | d2048 | ctx65k | F97 | K101/222836 | succeeded |
| cg169-p65-d2048-65x16gd4kr-u1024-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F410 | K101/221812 | succeeded |
| cg169-p65-d2048-65x16gd4kr-u2048-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F410 | K101/222836 | succeeded |
| cg169-p65-d2048-65x16gd4kr-u512-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F410 | K101/221300 | succeeded |
| cg169-p65-d2048-65x16gr-u1024-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F410 | K103/223860 | succeeded |
| cg169-p65-d2048-65x16gr-u128-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F389 | K106/222964 | succeeded |
| cg169-p65-d2048-65x16gr-u2048-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F410 | K103/224884 | succeeded |
| cg169-p65-d2048-65x16gr-u256-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F389 | K106/223092 | succeeded |
| cg169-p65-d2048-65x16gr-u512-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F455 | K106/223348 | succeeded |
| cg169-p65-d2048-65x4-u1024-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F456 | K110/223860 | succeeded |
| cg169-p65-d2048-65x4-u128-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F456 | K111/222964 | succeeded |
| cg169-p65-d2048-65x4-u2048-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F456 | K110/224884 | succeeded |
| cg169-p65-d2048-65x4-u256-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F456 | K111/223092 | succeeded |
| cg169-p65-d2048-65x4-u32-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F456 | K111/222868 | succeeded |
| cg169-p65-d2048-65x4-u512-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F456 | K111/223348 | succeeded |
| cg169-p65-d2048-65x4-u64-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F456 | K111/222900 | succeeded |
| cg169-p65-d2048-65x4-u8-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F456 | K111/222844 | succeeded |
| cg169-p65-d2048-65x4a10-u512-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F63 | K111/223348 | succeeded |
| cg169-p65-d2048-65x4g-u128-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K112/222964 | succeeded |
| cg169-p65-d2048-65x4g-u256-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K112/223092 | succeeded |
| cg169-p65-d2048-65x4g-u32-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F447 | K112/222868 | succeeded |
| cg169-p65-d2048-65x4g-u512-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K112/223348 | succeeded |
| cg169-p65-d2048-65x4g-u64-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F447 | K112/222900 | succeeded |
| cg169-p65-d2048-65x4g-u8-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F447 | K112/222844 | succeeded |
| cg169-p65-d2048-65x4gd4k-u1024-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K109/221812 | succeeded |
| cg169-p65-d2048-65x4gd4k-u1850-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K109/222638 | succeeded |
| cg169-p65-d2048-65x4gd4k-u2048-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K109/222836 | succeeded |
| cg169-p65-d2048-65x4gd4k-u512-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K109/221300 | succeeded |
| cg169-p65-d2048-65x4gr-u128-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F389 | K112/222964 | succeeded |
| cg169-p65-d2048-65x4gr-u256-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F389 | K112/223092 | succeeded |
| cg169-p65-d2048-65x4gr-u512-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F389 | K112/223348 | succeeded |
| cg169-p65-d2048-65x4lr-u128-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F456 | K108/222964 | succeeded |
| cg169-p65-d2048-65x4lr-u32-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F456 | K108/222868 | succeeded |
| cg169-p65-d2048-65x4lr-u64-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F456 | K108/222900 | succeeded |
| cg169-p65-d2048-65x4lr-u8-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F456 | K108/222844 | succeeded |
| cg169-p65-d2048-65x8gd4k-u1024-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K113/221812 | succeeded |
| cg169-p65-d2048-65x8gd4k-u1850-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K113/222638 | succeeded |
| cg169-p65-d2048-65x8gd4k-u2048-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K113/222836 | succeeded |
| cg169-p65-d2048-65x8gd4k-u512-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F448 | K113/221300 | succeeded |
| cg169-p65-d512-65x1-u128-a | eval4 | R40 | M | D02 | d512 | ctx65k | F443 | K131/5211 | succeeded |
| cg169-p65-d512-65x1-u32-a | eval4 | R40 | M | D02 | d512 | ctx65k | F443 | K131/5115 | succeeded |
| cg169-p65-d512-65x1-u64-a | eval4 | R40 | M | D02 | d512 | ctx65k | F443 | K131/5147 | succeeded |
| cg169-p65-d512-65x1-u8-a | eval4 | R40 | M | D02 | d512 | ctx65k | F443 | K131/5091 | succeeded |
| cg169-p65-d512-65x16-u128-a | eval4 | R40 | M | D02 | d512 | ctx65k | F443 | K132/5211 | succeeded |
| cg169-p65-d512-65x16-u32-a | eval4 | R40 | M | D02 | d512 | ctx65k | F443 | K132/5115 | succeeded |
| cg169-p65-d512-65x16-u64-a | eval4 | R40 | M | D02 | d512 | ctx65k | F443 | K132/5147 | succeeded |
| cg169-p65-d512-65x16-u8-a | eval4 | R40 | M | D02 | d512 | ctx65k | F443 | K132/5091 | succeeded |
| cg169-p65-d512-65x16g-u128-a | eval6 | R40 | M | D02 | d512 | ctx65k | F325 | K133/5211 | succeeded |
| cg169-p65-d512-65x16g-u32-a | eval6 | R40 | M | D02 | d512 | ctx65k | F325 | K133/5115 | succeeded |
| cg169-p65-d512-65x16g-u64-a | eval6 | R40 | M | D02 | d512 | ctx65k | F325 | K133/5147 | succeeded |
| cg169-p65-d512-65x16g-u8-a | eval6 | R40 | M | D02 | d512 | ctx65k | F325 | K133/5091 | succeeded |
| cg169-p65-d512-65x16gs-u128-a | eval6 | R40 | M | D02 | d512 | ctx65k | F443 | K133/5211 | succeeded |
| cg169-p65-d512-65x16sg-u128-a | eval6 | R40 | M | D02 | d512 | ctx65k | F446 | K132/5211 | succeeded |
| cg169-p65-d512-65x4-u128-a | eval8 | R40 | M | D02 | d512 | ctx65k | F443 | K134/5211 | succeeded |
| cg169-p65-d512-65x4f-u128-a | eval11 | R40 | M | D02 | d512 | ctx65k | F443 | K135/5211 | succeeded |
| cg169-p65-d512-65x4f-u184-a | eval11 | R40 | M | D02 | d512 | ctx65k | F443 | K135/5267 | succeeded |
| cg169-p65-d512-65x4f-u32-a | eval11 | R40 | M | D02 | d512 | ctx65k | F443 | K135/5115 | succeeded |
| cg169-p65-d512-65x4f-u64-a | eval11 | R40 | M | D02 | d512 | ctx65k | F443 | K135/5147 | succeeded |
| cg169-p65-d512-65x4f-u8-a | eval11 | R40 | M | D02 | d512 | ctx65k | F443 | K135/5091 | succeeded |
| cg169-p65-d512-65x4fg-u128-a | eval11 | R40 | M | D02 | d512 | ctx65k | F447 | K136/5211 | succeeded |
| cg169-p65-d512-65x4fg-u184-a | eval11 | R40 | M | D02 | d512 | ctx65k | F447 | K136/5267 | succeeded |
| cg169-p65-d512-65x4fg-u32-a | eval11 | R40 | M | D02 | d512 | ctx65k | F447 | K136/5115 | succeeded |
| cg169-p65-d512-65x4fg-u64-a | eval11 | R40 | M | D02 | d512 | ctx65k | F447 | K136/5147 | succeeded |
| cg169-p65-d512-65x4fg-u8-a | eval11 | R40 | M | D02 | d512 | ctx65k | F447 | K136/5091 | succeeded |
| cg169-p65-d512-65x4fgr-u128-a | eval11 | R40 | M | D02 | d512 | ctx65k | F389 | K136/5211 | succeeded |
| cg169-p65-d512-65x4fgr-u184-a | eval11 | R40 | M | D02 | d512 | ctx65k | F389 | K136/5267 | succeeded |
| cg169-p65-d512-65x64-u128-a | eval8 | R40 | M | D02 | d512 | ctx65k | F443 | K137/5211 | succeeded |
| cg169-p65-d768-65x1-u128-a | eval8 | R40 | M | D02 | d768 | ctx65k | F443 | K150/14897 | succeeded |
| cg169-p65-d768-65x1-u256-a | eval8 | R40 | M | D02 | d768 | ctx65k | F443 | K151/15025 | succeeded |
| cg169-p65-d768-65x1-u32-a | eval8 | R40 | M | D02 | d768 | ctx65k | F443 | K150/14801 | succeeded |
| cg169-p65-d768-65x1-u384-a | eval8 | R40 | M | D02 | d768 | ctx65k | F443 | K151/15153 | succeeded |
| cg169-p65-d768-65x1-u64-a | eval8 | R40 | M | D02 | d768 | ctx65k | F443 | K150/14833 | succeeded |
| cg169-p65-d768-65x1-u8-a | eval8 | R40 | M | D02 | d768 | ctx65k | F443 | K150/14777 | succeeded |
| cg169-p65-d768-65x16-u128-a | eval8 | R40 | M | D02 | d768 | ctx65k | F443 | K186/14897 | succeeded |
| cg169-p65-d768-65x16-u256-a | eval8 | R40 | M | D02 | d768 | ctx65k | F443 | K186/15025 | succeeded |
| cg169-p65-d768-65x16-u32-a | eval8 | R40 | M | D02 | d768 | ctx65k | F443 | K186/14801 | succeeded |
| cg169-p65-d768-65x16-u384-a | eval8 | R40 | M | D02 | d768 | ctx65k | F443 | K186/15153 | succeeded |
| cg169-p65-d768-65x16-u512-a | eval11 | R40 | M | D02 | d768 | ctx65k | F456 | K190/15281 | succeeded |
| cg169-p65-d768-65x16-u534-a | eval11 | R40 | M | D02 | d768 | ctx65k | F456 | K190/15303 | succeeded |
| cg169-p65-d768-65x16-u64-a | eval8 | R40 | M | D02 | d768 | ctx65k | F443 | K186/14833 | succeeded |
| cg169-p65-d768-65x16-u8-a | eval8 | R40 | M | D02 | d768 | ctx65k | F443 | K186/14777 | succeeded |
| cg169-p65-d768-65x16ad4k-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F445 | K174/11548 | succeeded |
| cg169-p65-d768-65x16ad4k-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F445 | K174/11676 | succeeded |
| cg169-p65-d768-65x16ad4k-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F445 | K174/11452 | succeeded |
| cg169-p65-d768-65x16ad4k-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F445 | K174/11484 | succeeded |
| cg169-p65-d768-65x16ad4k-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F445 | K174/11428 | succeeded |
| cg169-p65-d768-65x16ad4kqg-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K174/11676 | succeeded |
| cg169-p65-d768-65x16g-u128-a | eval8 | R40 | M | D02 | d768 | ctx65k | F447 | K170/14897 | succeeded |
| cg169-p65-d768-65x16g-u256-a | eval8 | R40 | M | D02 | d768 | ctx65k | F447 | K187/15025 | succeeded |
| cg169-p65-d768-65x16g-u32-a | eval8 | R40 | M | D02 | d768 | ctx65k | F447 | K170/14801 | succeeded |
| cg169-p65-d768-65x16g-u384-a | eval8 | R40 | M | D02 | d768 | ctx65k | F447 | K187/15153 | succeeded |
| cg169-p65-d768-65x16g-u512-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K191/15281 | succeeded |
| cg169-p65-d768-65x16g-u534-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K191/15303 | succeeded |
| cg169-p65-d768-65x16g-u64-a | eval8 | R40 | M | D02 | d768 | ctx65k | F447 | K170/14833 | succeeded |
| cg169-p65-d768-65x16g-u8-a | eval8 | R40 | M | D02 | d768 | ctx65k | F447 | K170/14777 | succeeded |
| cg169-p65-d768-65x16gd4k-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K194/11548 | succeeded |
| cg169-p65-d768-65x16gd4k-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K194/11676 | succeeded |
| cg169-p65-d768-65x16gd4k-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K194/11452 | succeeded |
| cg169-p65-d768-65x16gd4k-u384-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K194/11804 | succeeded |
| cg169-p65-d768-65x16gd4k-u512-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K194/11932 | succeeded |
| cg169-p65-d768-65x16gd4k-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K194/11484 | succeeded |
| cg169-p65-d768-65x16gd4k-u768-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K194/12188 | succeeded |
| cg169-p65-d768-65x16gd4k-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K194/11428 | succeeded |
| cg169-p65-d768-65x16gd4kadam-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K177/11548 | succeeded |
| cg169-p65-d768-65x16gd4kadam-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K177/11676 | succeeded |
| cg169-p65-d768-65x16gd4kadam-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K177/11452 | succeeded |
| cg169-p65-d768-65x16gd4kadam-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K177/11484 | succeeded |
| cg169-p65-d768-65x16gd4kadam-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K177/11428 | succeeded |
| cg169-p65-d768-65x16gd4kadamr-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F410 | K177/11676 | succeeded |
| cg169-p65-d768-65x16gd4kall-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K183/11548 | succeeded |
| cg169-p65-d768-65x16gd4kall-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K183/11676 | succeeded |
| cg169-p65-d768-65x16gd4kall-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K183/11452 | succeeded |
| cg169-p65-d768-65x16gd4kall-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K183/11484 | succeeded |
| cg169-p65-d768-65x16gd4kall-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K183/11428 | succeeded |
| cg169-p65-d768-65x16gd4kallr-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F410 | K183/11676 | succeeded |
| cg169-p65-d768-65x16gd4kbank-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K178/11548 | succeeded |
| cg169-p65-d768-65x16gd4kbank-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K178/11676 | succeeded |
| cg169-p65-d768-65x16gd4kbank-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K178/11452 | succeeded |
| cg169-p65-d768-65x16gd4kbank-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K178/11484 | succeeded |
| cg169-p65-d768-65x16gd4kbank-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K178/11428 | succeeded |
| cg169-p65-d768-65x16gd4kbankr-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F410 | K178/11676 | succeeded |
| cg169-p65-d768-65x16gd4kboth-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K179/11548 | succeeded |
| cg169-p65-d768-65x16gd4kboth-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K179/11676 | succeeded |
| cg169-p65-d768-65x16gd4kboth-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K179/11452 | succeeded |
| cg169-p65-d768-65x16gd4kboth-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K179/11484 | succeeded |
| cg169-p65-d768-65x16gd4kboth-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K179/11428 | succeeded |
| cg169-p65-d768-65x16gd4kbothr-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F410 | K179/11676 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p35-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K152/11548 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p35-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K152/11452 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p35-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K152/11484 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p35-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K152/11428 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p5-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K153/11548 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p5-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K153/11452 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p5-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K153/11484 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p5-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K153/11428 | succeeded |
| cg169-p65-d768-65x16gd4kchoicerestricted-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K154/11548 | succeeded |
| cg169-p65-d768-65x16gd4kchoicerestricted-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K154/11484 | succeeded |
| cg169-p65-d768-65x16gd4kchoiceunrestricted-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K155/11548 | succeeded |
| cg169-p65-d768-65x16gd4kchoiceunrestricted-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K155/11484 | succeeded |
| cg169-p65-d768-65x16gd4kcool-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K156/11548 | succeeded |
| cg169-p65-d768-65x16gd4kcool-u768-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K193/12188 | succeeded |
| cg169-p65-d768-65x16gd4kdstadaptive-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K157/11548 | succeeded |
| cg169-p65-d768-65x16gd4kdstadaptive-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K157/11452 | succeeded |
| cg169-p65-d768-65x16gd4kdstadaptive-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K157/11484 | succeeded |
| cg169-p65-d768-65x16gd4kdstadaptive-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K157/11428 | succeeded |
| cg169-p65-d768-65x16gd4kdstce-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K158/11548 | succeeded |
| cg169-p65-d768-65x16gd4kdstce-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K158/11452 | succeeded |
| cg169-p65-d768-65x16gd4kdstce-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K158/11484 | succeeded |
| cg169-p65-d768-65x16gd4kdstce-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K158/11428 | succeeded |
| cg169-p65-d768-65x16gd4kdstconstant-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K159/11548 | succeeded |
| cg169-p65-d768-65x16gd4kdstconstant-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K159/11452 | succeeded |
| cg169-p65-d768-65x16gd4kdstconstant-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K159/11484 | succeeded |
| cg169-p65-d768-65x16gd4kdstconstant-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K159/11428 | succeeded |
| cg169-p65-d768-65x16gd4kgattn0p5-u128-a | train35 | R40 | M | D02 | d768 | ctx65k | F448 | K161/11548 | succeeded |
| cg169-p65-d768-65x16gd4kgattn0p5-u32-a | train35 | R40 | M | D02 | d768 | ctx65k | F448 | K161/11452 | succeeded |
| cg169-p65-d768-65x16gd4kgattn0p5-u64-a | train35 | R40 | M | D02 | d768 | ctx65k | F448 | K161/11484 | succeeded |
| cg169-p65-d768-65x16gd4kgattn0p5-u8-a | train35 | R40 | M | D02 | d768 | ctx65k | F448 | K161/11428 | succeeded |
| cg169-p65-d768-65x16gd4kgattn2-u128-a | train35 | R40 | M | D02 | d768 | ctx65k | F448 | K162/11548 | succeeded |
| cg169-p65-d768-65x16gd4kgattn2-u256-a | train35 | R40 | M | D02 | d768 | ctx65k | F448 | K180/11676 | succeeded |
| cg169-p65-d768-65x16gd4kgattn2-u32-a | train35 | R40 | M | D02 | d768 | ctx65k | F448 | K162/11452 | succeeded |
| cg169-p65-d768-65x16gd4kgattn2-u64-a | train35 | R40 | M | D02 | d768 | ctx65k | F448 | K162/11484 | succeeded |
| cg169-p65-d768-65x16gd4kgattn2-u8-a | train35 | R40 | M | D02 | d768 | ctx65k | F448 | K162/11428 | succeeded |
| cg169-p65-d768-65x16gd4kgattn4-u128-a | train35 | R40 | M | D02 | d768 | ctx65k | F448 | K163/11548 | succeeded |
| cg169-p65-d768-65x16gd4kgattn4-u256-a | train35 | R40 | M | D02 | d768 | ctx65k | F448 | K181/11676 | succeeded |
| cg169-p65-d768-65x16gd4kgattn4-u32-a | train35 | R40 | M | D02 | d768 | ctx65k | F448 | K163/11452 | succeeded |
| cg169-p65-d768-65x16gd4kgattn4-u64-a | train35 | R40 | M | D02 | d768 | ctx65k | F448 | K163/11484 | succeeded |
| cg169-p65-d768-65x16gd4kgattn4-u8-a | train35 | R40 | M | D02 | d768 | ctx65k | F448 | K163/11428 | succeeded |
| cg169-p65-d768-65x16gd4khgradaligned-u128-a | train39 | R40 | M | D02 | d768 | ctx65k | F448 | K164/11548 | succeeded |
| cg169-p65-d768-65x16gd4khgradaligned-u32-a | train39 | R40 | M | D02 | d768 | ctx65k | F448 | K164/11452 | succeeded |
| cg169-p65-d768-65x16gd4khgradaligned-u64-a | train39 | R40 | M | D02 | d768 | ctx65k | F448 | K164/11484 | succeeded |
| cg169-p65-d768-65x16gd4khgradaligned-u8-a | train39 | R40 | M | D02 | d768 | ctx65k | F448 | K164/11428 | succeeded |
| cg169-p65-d768-65x16gd4khgradrotated-u128-a | train39 | R40 | M | D02 | d768 | ctx65k | F448 | K165/11548 | succeeded |
| cg169-p65-d768-65x16gd4khgradrotated-u32-a | train39 | R40 | M | D02 | d768 | ctx65k | F448 | K165/11452 | succeeded |
| cg169-p65-d768-65x16gd4khgradrotated-u64-a | train39 | R40 | M | D02 | d768 | ctx65k | F448 | K165/11484 | succeeded |
| cg169-p65-d768-65x16gd4khgradrotated-u8-a | train39 | R40 | M | D02 | d768 | ctx65k | F448 | K165/11428 | succeeded |
| cg169-p65-d768-65x16gd4klf128-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K182/11676 | succeeded |
| cg169-p65-d768-65x16gd4kmean-u256-a | train49 | R24 | TM | D02 | d768 | ctx65k | F465 | K194/11676 | succeeded |
| cg169-p65-d768-65x16gd4kmean-u768-a | train49 | R24 | TM | D02 | d768 | ctx65k | F467 | K194/12188 | succeeded |
| cg169-p65-d768-65x16gd4kmean128f50-u256-a | train44 | R23 | Z | D02 | d768 | ctx65k | F111 | K194/11676 | succeeded |
| cg169-p65-d768-65x16gd4kmean512f50-u768-a | train44 | R23 | Z | D02 | d768 | ctx65k | F115 | K194/12188 | succeeded |
| cg169-p65-d768-65x16gd4kpeerhalf-u128-a | train40 | R40 | Z | D02 | d768 | ctx65k | F106 | K168/11548 | succeeded |
| cg169-p65-d768-65x16gd4kpeersa-u128-a | train40 | R40 | Z | D02 | d768 | ctx65k | F110 | K168/11548 | succeeded |
| cg169-p65-d768-65x16gd4kpeerwa-u128-a | train40 | R40 | Z | D02 | d768 | ctx65k | F103 | K169/11548 | succeeded |
| cg169-p65-d768-65x16gd4kpeerwhalf-u128-a | train40 | R40 | Z | D02 | d768 | ctx65k | F113 | K169/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqa-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F445 | K194/11676 | succeeded |
| cg169-p65-d768-65x16gd4kqb-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K160/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqb-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K160/11452 | succeeded |
| cg169-p65-d768-65x16gd4kqb-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K160/11484 | succeeded |
| cg169-p65-d768-65x16gd4kqb-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K160/11428 | succeeded |
| cg169-p65-d768-65x16gd4kqbself-u128-a | eval20 | R40 | QB | D02 | d768 | ctx65k | F30 | K194/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqbtoreg-u128-a | eval20 | R40 | QB | D02 | d768 | ctx65k | F30 | K160/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqgate0p1-u128-a | train37 | R40 | M | D02 | d768 | ctx65k | F451 | K166/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqgate0p1-u32-a | train37 | R40 | M | D02 | d768 | ctx65k | F451 | K166/11452 | succeeded |
| cg169-p65-d768-65x16gd4kqgate0p1-u64-a | train37 | R40 | M | D02 | d768 | ctx65k | F451 | K166/11484 | succeeded |
| cg169-p65-d768-65x16gd4kqgate0p1-u8-a | train37 | R40 | M | D02 | d768 | ctx65k | F451 | K166/11428 | succeeded |
| cg169-p65-d768-65x16gd4kqgate0p1base-u128-a | train37 | R40 | M | D02 | d768 | ctx65k | F451 | K194/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqgate0p1off-u128-a | train37 | R40 | M | D02 | d768 | ctx65k | F448 | K166/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqgatem0p1-u128-a | train37 | R40 | M | D02 | d768 | ctx65k | F450 | K167/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqgatem0p1-u32-a | train37 | R40 | M | D02 | d768 | ctx65k | F450 | K167/11452 | succeeded |
| cg169-p65-d768-65x16gd4kqgatem0p1-u64-a | train37 | R40 | M | D02 | d768 | ctx65k | F450 | K167/11484 | succeeded |
| cg169-p65-d768-65x16gd4kqgatem0p1-u8-a | train37 | R40 | M | D02 | d768 | ctx65k | F450 | K167/11428 | succeeded |
| cg169-p65-d768-65x16gd4kqgatem0p1base-u128-a | train37 | R40 | M | D02 | d768 | ctx65k | F450 | K194/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqgatem0p1off-u128-a | train37 | R40 | M | D02 | d768 | ctx65k | F448 | K167/11548 | succeeded |
| cg169-p65-d768-65x16gd4kr-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F410 | K194/11676 | succeeded |
| cg169-p65-d768-65x16gd4kr-u384-a | eval11 | R40 | M | D02 | d768 | ctx65k | F410 | K194/11804 | succeeded |
| cg169-p65-d768-65x16gd4kr-u512-a | eval11 | R40 | M | D02 | d768 | ctx65k | F410 | K194/11932 | succeeded |
| cg169-p65-d768-65x16gd4kr-u768-a | eval11 | R40 | M | D02 | d768 | ctx65k | F410 | K194/12188 | succeeded |
| cg169-p65-d768-65x16gd4kregtoqb-u128-a | eval20 | R40 | QB | D02 | d768 | ctx65k | F29 | K194/11548 | succeeded |
| cg169-p65-d768-65x16gd4krelabelswap-u128-a | train38 | R40 | M | D02 | d768 | ctx65k | F448 | K168/11548 | succeeded |
| cg169-p65-d768-65x16gd4krelabelswap-u32-a | train38 | R40 | M | D02 | d768 | ctx65k | F448 | K168/11452 | succeeded |
| cg169-p65-d768-65x16gd4krelabelswap-u64-a | train38 | R40 | M | D02 | d768 | ctx65k | F448 | K168/11484 | succeeded |
| cg169-p65-d768-65x16gd4krelabelswap-u8-a | train38 | R40 | M | D02 | d768 | ctx65k | F448 | K168/11428 | succeeded |
| cg169-p65-d768-65x16gd4krelabelweight-u128-a | train38 | R40 | M | D02 | d768 | ctx65k | F448 | K169/11548 | succeeded |
| cg169-p65-d768-65x16gd4krelabelweight-u32-a | train38 | R40 | M | D02 | d768 | ctx65k | F448 | K169/11452 | succeeded |
| cg169-p65-d768-65x16gd4krelabelweight-u64-a | train38 | R40 | M | D02 | d768 | ctx65k | F448 | K169/11484 | succeeded |
| cg169-p65-d768-65x16gd4krelabelweight-u8-a | train38 | R40 | M | D02 | d768 | ctx65k | F448 | K169/11428 | succeeded |
| cg169-p65-d768-65x16gd4ks65537-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K175/11548 | succeeded |
| cg169-p65-d768-65x16gd4ks65537-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K175/11676 | succeeded |
| cg169-p65-d768-65x16gd4ks65537-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K175/11452 | succeeded |
| cg169-p65-d768-65x16gd4ks65537-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K175/11484 | succeeded |
| cg169-p65-d768-65x16gd4ks65537-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K175/11428 | succeeded |
| cg169-p65-d768-65x16gd4ks65538-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K176/11548 | succeeded |
| cg169-p65-d768-65x16gd4ks65538-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K176/11676 | succeeded |
| cg169-p65-d768-65x16gd4ks65538-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K176/11452 | succeeded |
| cg169-p65-d768-65x16gd4ks65538-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K176/11484 | succeeded |
| cg169-p65-d768-65x16gd4ks65538-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K176/11428 | succeeded |
| cg169-p65-d768-65x16gd4ksf128-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K184/11676 | succeeded |
| cg169-p65-d768-65x16gh-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F447 | K171/14897 | succeeded |
| cg169-p65-d768-65x16gh-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F447 | K171/14801 | succeeded |
| cg169-p65-d768-65x16gh-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F447 | K171/14833 | succeeded |
| cg169-p65-d768-65x16gh-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F447 | K171/14777 | succeeded |
| cg169-p65-d768-65x16ghr-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F454 | K171/14897 | succeeded |
| cg169-p65-d768-65x16gn-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F447 | K172/14897 | succeeded |
| cg169-p65-d768-65x16gn-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F447 | K172/14801 | succeeded |
| cg169-p65-d768-65x16gn-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F447 | K172/14833 | succeeded |
| cg169-p65-d768-65x16gn-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F447 | K172/14777 | succeeded |
| cg169-p65-d768-65x16gnr-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F454 | K172/14897 | succeeded |
| cg169-p65-d768-65x16gp128-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K192/11676 | succeeded |
| cg169-p65-d768-65x16gp128-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K192/11804 | succeeded |
| cg169-p65-d768-65x16gp128-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K192/11580 | succeeded |
| cg169-p65-d768-65x16gp128-u384-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K192/11932 | succeeded |
| cg169-p65-d768-65x16gp128-u512-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K192/12060 | succeeded |
| cg169-p65-d768-65x16gp128-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K192/11612 | succeeded |
| cg169-p65-d768-65x16gp128-u640-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K192/12188 | succeeded |
| cg169-p65-d768-65x16gp128-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K192/11556 | succeeded |
| cg169-p65-d768-65x16gp128r-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F410 | K192/11804 | succeeded |
| cg169-p65-d768-65x16gp128r-u384-a | eval11 | R40 | M | D02 | d768 | ctx65k | F410 | K192/11932 | succeeded |
| cg169-p65-d768-65x16gp256-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K189/11804 | succeeded |
| cg169-p65-d768-65x16gp256-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K189/11932 | succeeded |
| cg169-p65-d768-65x16gp256-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K189/11708 | succeeded |
| cg169-p65-d768-65x16gp256-u512-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K189/12188 | succeeded |
| cg169-p65-d768-65x16gp256-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K189/11740 | succeeded |
| cg169-p65-d768-65x16gp256-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K189/11684 | succeeded |
| cg169-p65-d768-65x16gr-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F389 | K170/14897 | succeeded |
| cg169-p65-d768-65x16gr-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F410 | K187/15025 | succeeded |
| cg169-p65-d768-65x16gr-u512-a | eval11 | R40 | M | D02 | d768 | ctx65k | F410 | K191/15281 | succeeded |
| cg169-p65-d768-65x16gr-u534-a | eval11 | R40 | M | D02 | d768 | ctx65k | F455 | K191/15303 | succeeded |
| cg169-p65-d768-65x16gw-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F447 | K173/14897 | succeeded |
| cg169-p65-d768-65x16gw-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F447 | K173/14801 | succeeded |
| cg169-p65-d768-65x16gw-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F447 | K173/14833 | succeeded |
| cg169-p65-d768-65x16gw-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F447 | K173/14777 | succeeded |
| cg169-p65-d768-65x16gwr-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F454 | K173/14897 | succeeded |
| cg169-p65-d768-65x32gd4k-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K196/11548 | succeeded |
| cg169-p65-d768-65x32gd4k-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K196/11676 | succeeded |
| cg169-p65-d768-65x32gd4k-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K196/11452 | succeeded |
| cg169-p65-d768-65x32gd4k-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K196/11484 | succeeded |
| cg169-p65-d768-65x32gd4k-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K196/11428 | succeeded |
| cg169-p65-d768-65x4-u128-a | eval8 | R40 | M | D02 | d768 | ctx65k | F443 | K197/14897 | succeeded |
| cg169-p65-d768-65x4-u256-a | eval8 | R40 | M | D02 | d768 | ctx65k | F443 | K206/15025 | succeeded |
| cg169-p65-d768-65x4-u32-a | eval8 | R40 | M | D02 | d768 | ctx65k | F443 | K197/14801 | succeeded |
| cg169-p65-d768-65x4-u384-a | eval8 | R40 | M | D02 | d768 | ctx65k | F443 | K206/15153 | succeeded |
| cg169-p65-d768-65x4-u512-a | eval11 | R40 | M | D02 | d768 | ctx65k | F456 | K210/15281 | succeeded |
| cg169-p65-d768-65x4-u534-a | eval11 | R40 | M | D02 | d768 | ctx65k | F456 | K210/15303 | succeeded |
| cg169-p65-d768-65x4-u64-a | eval8 | R40 | M | D02 | d768 | ctx65k | F443 | K197/14833 | succeeded |
| cg169-p65-d768-65x4-u8-a | eval8 | R40 | M | D02 | d768 | ctx65k | F443 | K197/14777 | succeeded |
| cg169-p65-d768-65x4a10-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F63 | K206/15025 | succeeded |
| cg169-p65-d768-65x4a5-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F62 | K206/15025 | succeeded |
| cg169-p65-d768-65x4d4k-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F456 | K212/11548 | succeeded |
| cg169-p65-d768-65x4d4k-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F456 | K212/11676 | succeeded |
| cg169-p65-d768-65x4d4k-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F456 | K212/11452 | succeeded |
| cg169-p65-d768-65x4d4k-u384-a | eval11 | R40 | M | D02 | d768 | ctx65k | F456 | K212/11804 | succeeded |
| cg169-p65-d768-65x4d4k-u512-a | eval11 | R40 | M | D02 | d768 | ctx65k | F456 | K212/11932 | succeeded |
| cg169-p65-d768-65x4d4k-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F456 | K212/11484 | succeeded |
| cg169-p65-d768-65x4d4k-u768-a | eval11 | R40 | M | D02 | d768 | ctx65k | F456 | K212/12188 | succeeded |
| cg169-p65-d768-65x4d4k-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F456 | K212/11428 | succeeded |
| cg169-p65-d768-65x4e-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F454 | K198/14897 | succeeded |
| cg169-p65-d768-65x4e-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F454 | K198/14801 | succeeded |
| cg169-p65-d768-65x4e-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F454 | K198/14833 | succeeded |
| cg169-p65-d768-65x4e-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F454 | K198/14777 | succeeded |
| cg169-p65-d768-65x4g-u128-a | eval8 | R40 | M | D02 | d768 | ctx65k | F447 | K199/14897 | succeeded |
| cg169-p65-d768-65x4g-u256-a | eval8 | R40 | M | D02 | d768 | ctx65k | F447 | K208/15025 | succeeded |
| cg169-p65-d768-65x4g-u32-a | eval8 | R40 | M | D02 | d768 | ctx65k | F447 | K199/14801 | succeeded |
| cg169-p65-d768-65x4g-u384-a | eval8 | R40 | M | D02 | d768 | ctx65k | F447 | K208/15153 | succeeded |
| cg169-p65-d768-65x4g-u512-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K211/15281 | succeeded |
| cg169-p65-d768-65x4g-u534-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K211/15303 | succeeded |
| cg169-p65-d768-65x4g-u64-a | eval8 | R40 | M | D02 | d768 | ctx65k | F447 | K199/14833 | succeeded |
| cg169-p65-d768-65x4g-u8-a | eval8 | R40 | M | D02 | d768 | ctx65k | F447 | K199/14777 | succeeded |
| cg169-p65-d768-65x4gd4k-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K204/11548 | succeeded |
| cg169-p65-d768-65x4gd4k-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K204/11676 | succeeded |
| cg169-p65-d768-65x4gd4k-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K204/11452 | succeeded |
| cg169-p65-d768-65x4gd4k-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K204/11484 | succeeded |
| cg169-p65-d768-65x4gd4k-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K204/11428 | succeeded |
| cg169-p65-d768-65x4gp-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F447 | K200/14897 | succeeded |
| cg169-p65-d768-65x4gp-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F447 | K200/14801 | succeeded |
| cg169-p65-d768-65x4gp-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F447 | K200/14833 | succeeded |
| cg169-p65-d768-65x4gp-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F447 | K200/14777 | succeeded |
| cg169-p65-d768-65x4gpr-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F389 | K200/14897 | succeeded |
| cg169-p65-d768-65x4gpre4-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K201/14897 | succeeded |
| cg169-p65-d768-65x4gpre4-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K201/14801 | succeeded |
| cg169-p65-d768-65x4gpre4-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K201/14833 | succeeded |
| cg169-p65-d768-65x4gpre4-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K201/14777 | succeeded |
| cg169-p65-d768-65x4gpre4r-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F455 | K201/14897 | succeeded |
| cg169-p65-d768-65x4gr-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F389 | K199/14897 | succeeded |
| cg169-p65-d768-65x4gr-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F389 | K208/15025 | succeeded |
| cg169-p65-d768-65x4gr-u384-a | eval11 | R40 | M | D02 | d768 | ctx65k | F389 | K208/15153 | succeeded |
| cg169-p65-d768-65x4gr-u534-a | eval11 | R40 | M | D02 | d768 | ctx65k | F455 | K211/15303 | succeeded |
| cg169-p65-d768-65x4grdm-u128-a | eval13 | R40 | M | D02 | d768 | ctx65k | F390 | K199/14897 | succeeded |
| cg169-p65-d768-65x4grdp-u128-a | eval13 | R40 | M | D02 | d768 | ctx65k | F391 | K199/14897 | succeeded |
| cg169-p65-d768-65x4grqh0-u128-a | adapter2 | R40 | M | D02 | d768 | ctx65k | F392 | K199/14897 | succeeded |
| cg169-p65-d768-65x4grqh128-u128-a | adapter2 | R40 | M | D02 | d768 | ctx65k | F393 | K199/14897 | succeeded |
| cg169-p65-d768-65x4grqh32-u128-a | adapter2 | R40 | M | D02 | d768 | ctx65k | F394 | K199/14897 | succeeded |
| cg169-p65-d768-65x4grqh512-u128-a | adapter2 | R40 | M | D02 | d768 | ctx65k | F395 | K199/14897 | succeeded |
| cg169-p65-d768-65x4grql128-u128-a | adapter2 | R40 | M | D02 | d768 | ctx65k | F396 | K199/14897 | succeeded |
| cg169-p65-d768-65x4grql32-u128-a | adapter2 | R40 | M | D02 | d768 | ctx65k | F397 | K199/14897 | succeeded |
| cg169-p65-d768-65x4grql512-u128-a | adapter2 | R40 | M | D02 | d768 | ctx65k | F398 | K199/14897 | succeeded |
| cg169-p65-d768-65x4grqs0-u128-a | adapter2 | R40 | M | D02 | d768 | ctx65k | F399 | K199/14897 | succeeded |
| cg169-p65-d768-65x4grqs128-u128-a | adapter2 | R40 | M | D02 | d768 | ctx65k | F400 | K199/14897 | succeeded |
| cg169-p65-d768-65x4grqs32-u128-a | adapter2 | R40 | M | D02 | d768 | ctx65k | F401 | K199/14897 | succeeded |
| cg169-p65-d768-65x4grqs512-u128-a | adapter2 | R40 | M | D02 | d768 | ctx65k | F402 | K199/14897 | succeeded |
| cg169-p65-d768-65x4grum-u128-a | eval13 | R40 | M | D02 | d768 | ctx65k | F403 | K199/14897 | succeeded |
| cg169-p65-d768-65x4grup-u128-a | eval13 | R40 | M | D02 | d768 | ctx65k | F404 | K199/14897 | succeeded |
| cg169-p65-d768-65x4grzh0-u128-a | adapter3 | R40 | M | D02 | d768 | ctx65k | F392 | K199/14897 | succeeded |
| cg169-p65-d768-65x4grzh128-u128-a | adapter3 | R40 | M | D02 | d768 | ctx65k | F393 | K199/14897 | succeeded |
| cg169-p65-d768-65x4grzh32-u128-a | adapter3 | R40 | M | D02 | d768 | ctx65k | F394 | K199/14897 | succeeded |
| cg169-p65-d768-65x4grzh512-u128-a | adapter3 | R40 | M | D02 | d768 | ctx65k | F395 | K199/14897 | succeeded |
| cg169-p65-d768-65x4grzl128-u128-a | adapter3 | R40 | M | D02 | d768 | ctx65k | F396 | K199/14897 | succeeded |
| cg169-p65-d768-65x4grzl32-u128-a | adapter3 | R40 | M | D02 | d768 | ctx65k | F397 | K199/14897 | succeeded |
| cg169-p65-d768-65x4grzl512-u128-a | adapter3 | R40 | M | D02 | d768 | ctx65k | F398 | K199/14897 | succeeded |
| cg169-p65-d768-65x4grzs0-u128-a | adapter3 | R40 | M | D02 | d768 | ctx65k | F399 | K199/14897 | succeeded |
| cg169-p65-d768-65x4grzs128-u128-a | adapter3 | R40 | M | D02 | d768 | ctx65k | F400 | K199/14897 | succeeded |
| cg169-p65-d768-65x4grzs32-u128-a | adapter3 | R40 | M | D02 | d768 | ctx65k | F401 | K199/14897 | succeeded |
| cg169-p65-d768-65x4grzs512-u128-a | adapter3 | R40 | M | D02 | d768 | ctx65k | F402 | K199/14897 | succeeded |
| cg169-p65-d768-65x4gs-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F447 | K207/14897 | succeeded |
| cg169-p65-d768-65x4gs-u384-a | eval11 | R40 | M | D02 | d768 | ctx65k | F447 | K207/15153 | succeeded |
| cg169-p65-d768-65x4gsr-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F389 | K207/14897 | succeeded |
| cg169-p65-d768-65x4gsr-u384-a | eval11 | R40 | M | D02 | d768 | ctx65k | F389 | K207/15153 | succeeded |
| cg169-p65-d768-65x4gt-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F447 | K203/14897 | succeeded |
| cg169-p65-d768-65x4gt-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F447 | K203/14801 | succeeded |
| cg169-p65-d768-65x4gt-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F447 | K203/14833 | succeeded |
| cg169-p65-d768-65x4gt-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F447 | K203/14777 | succeeded |
| cg169-p65-d768-65x4gw-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F447 | K202/14897 | succeeded |
| cg169-p65-d768-65x4gw-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F447 | K202/14801 | succeeded |
| cg169-p65-d768-65x4gw-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F447 | K202/14833 | succeeded |
| cg169-p65-d768-65x4gw-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F447 | K202/14777 | succeeded |
| cg169-p65-d768-65x4gwr-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F454 | K202/14897 | succeeded |
| cg169-p65-d768-65x4h-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F456 | K209/11804 | succeeded |
| cg169-p65-d768-65x4h-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F456 | K209/11932 | succeeded |
| cg169-p65-d768-65x4h-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F456 | K209/11708 | succeeded |
| cg169-p65-d768-65x4h-u512-a | eval11 | R40 | M | D02 | d768 | ctx65k | F456 | K209/12188 | succeeded |
| cg169-p65-d768-65x4h-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F456 | K209/11740 | succeeded |
| cg169-p65-d768-65x4h-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F456 | K209/11684 | succeeded |
| cg169-p65-d768-65x4l2025-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F413 | K206/15025 | succeeded |
| cg169-p65-d768-65x4r-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F389 | K206/15025 | succeeded |
| cg169-p65-d768-65x4s-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F443 | K205/14897 | succeeded |
| cg169-p65-d768-65x4s-u384-a | eval11 | R40 | M | D02 | d768 | ctx65k | F443 | K205/15153 | succeeded |
| cg169-p65-d768-65x8gd4k-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K215/11548 | succeeded |
| cg169-p65-d768-65x8gd4k-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K215/11676 | succeeded |
| cg169-p65-d768-65x8gd4k-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K215/11452 | succeeded |
| cg169-p65-d768-65x8gd4k-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K215/11484 | succeeded |
| cg169-p65-d768-65x8gd4k-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K215/11428 | succeeded |
| cg169-p65-d768-65x8gd4ks65537-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K214/11548 | succeeded |
| cg169-p65-d768-65x8gd4ks65537-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K214/11676 | succeeded |
| cg169-p65-d768-65x8gd4ks65537-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K214/11452 | succeeded |
| cg169-p65-d768-65x8gd4ks65537-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K214/11484 | succeeded |
| cg169-p65-d768-65x8gd4ks65537-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K214/11428 | succeeded |
| cg169-p65-d768-65x8gd4ks65538-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K213/11548 | succeeded |
| cg169-p65-d768-65x8gd4ks65538-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K213/11676 | succeeded |
| cg169-p65-d768-65x8gd4ks65538-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K213/11452 | succeeded |
| cg169-p65-d768-65x8gd4ks65538-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K213/11484 | succeeded |
| cg169-p65-d768-65x8gd4ks65538-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K213/11428 | succeeded |
| cg169-pa65-d1024-65x16gr-u1024-a | eval11 | R40 | M | D03 | d1024 | ctx65k | F363 | K21/40536 | succeeded |
| cg169-pa65-d1024-65x16gr-u256-a | eval11 | R40 | M | D03 | d1024 | ctx65k | F363 | K21/39768 | succeeded |
| cg169-pa65-d1024-65x16gsr-u1024-a | eval11 | R40 | M | D03 | d1024 | ctx65k | F363 | K20/40536 | succeeded |
| cg169-pa65-d1024-65x16gsr-u1429-a | eval11 | R40 | M | D03 | d1024 | ctx65k | F363 | K33/40941 | succeeded |
| cg169-pa65-d1024-65x4-u1024-a | eval11 | R40 | M | D03 | d1024 | ctx65k | F422 | K51/40536 | succeeded |
| cg169-pa65-d1024-65x4-u256-a | eval11 | R40 | M | D03 | d1024 | ctx65k | F422 | K51/39768 | succeeded |
| cg169-pa65-d1024-65x4gr-u256-a | eval11 | R40 | M | D03 | d1024 | ctx65k | F363 | K52/39768 | succeeded |
| cg169-pa65-d1024-65x4s-u1024-a | eval11 | R40 | M | D03 | d1024 | ctx65k | F422 | K49/40536 | succeeded |
| cg169-pa65-d1024-65x4s-u1429-a | eval11 | R40 | M | D03 | d1024 | ctx65k | F422 | K56/40941 | succeeded |
| cg169-pa65-d2048-16x4-u2048-a0-a | eval11 | R20 | M | D03 | d2048 | ctx16k | F422 | K94/222836 | succeeded |
| cg169-pa65-d2048-16x4-u2048-a20-a | eval11 | R20 | M | D03 | d2048 | ctx16k | F67 | K94/222836 | succeeded |
| cg169-pa65-d2048-65x16-u512-a | eval11 | R20 | M | D03 | d2048 | ctx65k | F422 | K105/223348 | succeeded |
| cg169-pa65-d2048-65x16gr-u1024-a | eval11 | R20 | M | D03 | d2048 | ctx65k | F363 | K103/223860 | succeeded |
| cg169-pa65-d2048-65x16gr-u2048-a | eval11 | R20 | M | D03 | d2048 | ctx65k | F363 | K103/224884 | succeeded |
| cg169-pa65-d2048-65x16gr-u512-a | eval11 | R20 | M | D03 | d2048 | ctx65k | F363 | K106/223348 | succeeded |
| cg169-pa65-d2048-65x4-u128-a | eval11 | R20 | M | D03 | d2048 | ctx65k | F422 | K111/222964 | succeeded |
| cg169-pa65-d2048-65x4-u512-a | eval11 | R20 | M | D03 | d2048 | ctx65k | F422 | K111/223348 | succeeded |
| cg169-pa65-d2048-65x4gr-u512-a | eval11 | R20 | M | D03 | d2048 | ctx65k | F363 | K112/223348 | succeeded |
| cg169-pa65-d768-65x4-u128-a | eval11 | R40 | M | D03 | d768 | ctx65k | F422 | K197/14897 | succeeded |
| cg169-pa65-d768-65x4e-u128-a | eval11 | R40 | M | D03 | d768 | ctx65k | F363 | K198/14897 | succeeded |
| cg169-pa65-d768-65x4gr-u128-a | eval11 | R40 | M | D03 | d768 | ctx65k | F363 | K199/14897 | succeeded |
| cg169-project262-d1024-262x16chunk-u64-a | train56 | R28 | M | D22 | d1024 | ctx262k | F346 | K10/31128 | succeeded |
| cg169-project262-d1024-262x16chunkmean-u64-a | train56 | R28 | TM | D22 | d1024 | ctx262k | F550 | K10/31128 | succeeded |
| cg169-project262-d1024-262x16contrast-u64-g125-a | train58 | R35 | HC | D22 | d1024 | ctx262k | F552 | K07/31128 | succeeded |
| cg169-project262-d1024-262x16dir-u128-a | train54 | R28 | M | D22 | d1024 | ctx262k | F346 | K07/31192 | succeeded |
| cg169-project262-d1024-262x16dir-u16-a | train54 | R28 | M | D22 | d1024 | ctx262k | F346 | K07/31080 | succeeded |
| cg169-project262-d1024-262x16dir-u2-a | train54 | R28 | M | D22 | d1024 | ctx262k | F346 | K07/31066 | succeeded |
| cg169-project262-d1024-262x16dir-u254-a | train54 | R28 | M | D22 | d1024 | ctx262k | F346 | K07/31318 | succeeded |
| cg169-project262-d1024-262x16dir-u32-a | train54 | R28 | M | D22 | d1024 | ctx262k | F346 | K07/31096 | succeeded |
| cg169-project262-d1024-262x16dir-u4-a | train54 | R28 | M | D22 | d1024 | ctx262k | F346 | K07/31068 | succeeded |
| cg169-project262-d1024-262x16dir-u64-a | train54 | R28 | M | D22 | d1024 | ctx262k | F346 | K07/31128 | succeeded |
| cg169-project262-d1024-262x16dir-u8-a | train54 | R28 | M | D22 | d1024 | ctx262k | F346 | K07/31072 | succeeded |
| cg169-project262-d1024-262x16dirmean-u254-a | train54 | R28 | TM | D22 | d1024 | ctx262k | F570 | K07/31318 | succeeded |
| cg169-project262-d1024-262x16dirmean-u64-a | train54 | R28 | TM | D22 | d1024 | ctx262k | F550 | K07/31128 | succeeded |
| cg169-project262-d1024-262x16focus-u64-a | train70 | R28 | M | D22 | d1024 | ctx262k | F346 | K12/31128 | succeeded |
| cg169-project262-d1024-262x16focusmean-u64-a | train70 | R28 | TM | D22 | d1024 | ctx262k | F550 | K12/31128 | succeeded |
| cg169-project262-d1024-262x16half-u64-a | train70 | R28 | M | D22 | d1024 | ctx262k | F346 | K11/31128 | succeeded |
| cg169-project262-d1024-262x16halfmean-u64-a | train70 | R28 | TM | D22 | d1024 | ctx262k | F550 | K11/31128 | succeeded |
| cg169-project262-d1024-262x16pool-u64-a | train65 | R28 | M | D22 | d1024 | ctx262k | F346 | K13/31128 | succeeded |
| cg169-project262-d1024-262x16poolmean-u64-a | train65 | R28 | TM | D22 | d1024 | ctx262k | F550 | K13/31128 | succeeded |
| cg169-project262-d1024-262x16reverse-u64-a | train69 | R28 | M | D22 | d1024 | ctx262k | F346 | K47/31181 | succeeded |
| cg169-project262-d1024-262x16reversealignedmean-u64-a | train69 | R28 | TM | D22 | d1024 | ctx262k | F555 | K47/31181 | succeeded |
| cg169-project262-d1024-262x16reversemean-u64-a | train69 | R28 | TM | D22 | d1024 | ctx262k | F573 | K47/31181 | succeeded |
| cg169-project262-d1024-262x16split-u64-a | train61 | R28 | M | D22 | d1024 | ctx262k | F346 | K09/31181 | succeeded |
| cg169-project262-d1024-262x16splitalignedlightmean-u64-a | train76 | R28 | SW | D22 | d1024 | ctx262k | F564 | K09/31181 | succeeded |
| cg169-project262-d1024-262x16splitalignedmean-u44-a | train75 | R29 | TM | D22 | d1024 | ctx262k | F558 | K06/31144 | succeeded |
| cg169-project262-d1024-262x16splitalignedmean-u64-a | train62 | R28 | TM | D22 | d1024 | ctx262k | F564 | K09/31181 | succeeded |
| cg169-project262-d1024-262x16splitcutmean-u44-a | train78 | R29 | TM | D22 | d1024 | ctx262k | F558 | K05/31144 | succeeded |
| cg169-project262-d1024-262x16splitmean-u64-a | train61 | R28 | TM | D22 | d1024 | ctx262k | F576 | K09/31181 | succeeded |
| cg169-project262-d1024-262x16transfer-u64-cut-g100-a | train60 | R35 | HT | D22 | d1024 | ctx262k | F544 | K07/31128 | succeeded |
| cg169-project262-d1024-262x16transfer-u64-cut-g50-a | train60 | R35 | HT | D22 | d1024 | ctx262k | F541 | K07/31128 | succeeded |
| cg169-project262-d1024-262x16transfer-u64-matched-g50-a | train60 | R35 | HT | D22 | d1024 | ctx262k | F547 | K07/31128 | succeeded |
| cg169-project262-d1024-65dir-a | train54 | R28 | M | D22 | d1024 | ctx262k | F346 | K45/31064 | succeeded |
| cg169-project262-d1024-65dir-u768-a | train54 | R28 | M | D22 | d1024 | ctx262k | F346 | K45/31320 | succeeded |
| cg169-project262-d1024-65matched-u22-a | train78 | R29 | M | D22 | d1024 | ctx262k | F346 | K42/31122 | succeeded |
| cg169-project262-d1024-65matched-u64-a | train57 | R28 | M | D22 | d1024 | ctx262k | F346 | K44/31234 | succeeded |
| cg169-project262-d1024-65matchedlightmean-u64-a | train76 | R28 | SW | D22 | d1024 | ctx262k | F567 | K44/31234 | succeeded |
| cg169-project262-d1024-65matchedmean-u44-a | train75 | R29 | TM | D22 | d1024 | ctx262k | F561 | K42/31181 | succeeded |
| cg169-project262-d1024-65matchedmean-u64-a | train57 | R28 | TM | D22 | d1024 | ctx262k | F567 | K44/31234 | succeeded |
| cg169-project262-d1536-262x16chunk-u128-a | train56 | R35 | M | D22 | d1536 | ctx262k | F346 | K66/92559 | succeeded |
| cg169-project262-d1536-262x16chunk-u64-a | train56 | R35 | M | D22 | d1536 | ctx262k | F346 | K66/92495 | succeeded |
| cg169-project262-d1536-262x16chunkmean-u128-a | train56 | R35 | TM | D22 | d1536 | ctx262k | F612 | K66/92559 | succeeded |
| cg169-project262-d1536-262x16chunkmean-u64-a | train56 | R35 | TM | D22 | d1536 | ctx262k | F602 | K66/92495 | succeeded |
| cg169-project262-d1536-262x16contrast-u64-g125-a | train58 | R18 | HC | D22 | d1536 | ctx262k | F605 | K70/92495 | succeeded |
| cg169-project262-d1536-262x16dir-u128-a | train54 | R35 | M | D22 | d1536 | ctx262k | F346 | K70/92559 | succeeded |
| cg169-project262-d1536-262x16dir-u16-a | train54 | R35 | M | D22 | d1536 | ctx262k | F346 | K70/92447 | succeeded |
| cg169-project262-d1536-262x16dir-u256-a | train54 | R35 | M | D22 | d1536 | ctx262k | F346 | K70/92687 | succeeded |
| cg169-project262-d1536-262x16dir-u32-a | train54 | R35 | M | D22 | d1536 | ctx262k | F346 | K70/92463 | succeeded |
| cg169-project262-d1536-262x16dir-u4-a | train54 | R35 | M | D22 | d1536 | ctx262k | F346 | K70/92435 | succeeded |
| cg169-project262-d1536-262x16dir-u512-a | train54 | R35 | M | D22 | d1536 | ctx262k | F346 | K70/92943 | succeeded |
| cg169-project262-d1536-262x16dir-u64-a | train54 | R35 | M | D22 | d1536 | ctx262k | F346 | K70/92495 | succeeded |
| cg169-project262-d1536-262x16dir-u754-a | train54 | R35 | M | D22 | d1536 | ctx262k | F346 | K70/93185 | succeeded |
| cg169-project262-d1536-262x16dir-u8-a | train54 | R35 | M | D22 | d1536 | ctx262k | F346 | K70/92439 | succeeded |
| cg169-project262-d1536-262x16dirmean-u128-a | train54 | R35 | TM | D22 | d1536 | ctx262k | F612 | K70/92559 | succeeded |
| cg169-project262-d1536-262x16dirmean-u64-a | train54 | R35 | TM | D22 | d1536 | ctx262k | F602 | K70/92495 | succeeded |
| cg169-project262-d1536-262x16dirmean-u754-a | train54 | R35 | TM | D22 | d1536 | ctx262k | F642 | K70/93185 | succeeded |
| cg169-project262-d1536-262x16pool-u64-a | train65 | R35 | M | D22 | d1536 | ctx262k | F346 | K68/92495 | succeeded |
| cg169-project262-d1536-262x16poolmean-u64-a | train65 | R35 | TM | D22 | d1536 | ctx262k | F602 | K68/92495 | succeeded |
| cg169-project262-d1536-262x16reverse-u64-a | train69 | R35 | M | D22 | d1536 | ctx262k | F346 | K82/92545 | succeeded |
| cg169-project262-d1536-262x16reversealignedmean-u64-a | train69 | R35 | TM | D22 | d1536 | ctx262k | F608 | K82/92545 | succeeded |
| cg169-project262-d1536-262x16reversemean-u64-a | train69 | R35 | TM | D22 | d1536 | ctx262k | F636 | K82/92545 | succeeded |
| cg169-project262-d1536-262x16split-u128-a | train61 | R35 | M | D22 | d1536 | ctx262k | F346 | K69/92659 | succeeded |
| cg169-project262-d1536-262x16split-u64-a | train61 | R35 | M | D22 | d1536 | ctx262k | F346 | K67/92545 | succeeded |
| cg169-project262-d1536-262x16splitalignedlightmean-u128-a | train76 | R35 | SW | D22 | d1536 | ctx262k | F628 | K69/92659 | succeeded |
| cg169-project262-d1536-262x16splitalignedmean-u128-a | train62 | R35 | TM | D22 | d1536 | ctx262k | F628 | K69/92659 | succeeded |
| cg169-project262-d1536-262x16splitalignedmean-u64-a | train62 | R35 | TM | D22 | d1536 | ctx262k | F615 | K67/92545 | succeeded |
| cg169-project262-d1536-262x16splitmean-u128-a | train61 | R35 | TM | D22 | d1536 | ctx262k | F648 | K69/92659 | succeeded |
| cg169-project262-d1536-262x16splitmean-u64-a | train61 | R35 | TM | D22 | d1536 | ctx262k | F639 | K67/92545 | succeeded |
| cg169-project262-d1536-262x16transfer-u64-cut-g100-a | train60 | R18 | HT | D22 | d1536 | ctx262k | F592 | K70/92495 | succeeded |
| cg169-project262-d1536-262x16transfer-u64-cut-g50-a | train60 | R18 | HT | D22 | d1536 | ctx262k | F589 | K70/92495 | succeeded |
| cg169-project262-d1536-262x16transfer-u64-matched-g50-a | train60 | R18 | HT | D22 | d1536 | ctx262k | F595 | K70/92495 | succeeded |
| cg169-project262-d1536-65dir-a | train54 | R35 | M | D22 | d1536 | ctx262k | F346 | K76/92431 | succeeded |
| cg169-project262-d1536-65dir-u1792-a | train54 | R35 | M | D22 | d1536 | ctx262k | F346 | K76/92559 | succeeded |
| cg169-project262-d1536-65dir-u2048-a | train54 | R35 | M | D22 | d1536 | ctx262k | F346 | K76/92815 | succeeded |
| cg169-project262-d1536-65matched-u128-a | train57 | R35 | M | D22 | d1536 | ctx262k | F346 | K75/92758 | succeeded |
| cg169-project262-d1536-65matched-u64-a | train57 | R35 | M | D22 | d1536 | ctx262k | F346 | K75/92595 | succeeded |
| cg169-project262-d1536-65matchedlightmean-u128-a | train76 | R35 | SW | D22 | d1536 | ctx262k | F633 | K75/92758 | succeeded |
| cg169-project262-d1536-65matchedmean-u128-a | train57 | R35 | TM | D22 | d1536 | ctx262k | F633 | K75/92758 | succeeded |
| cg169-project262-d1536-65matchedmean-u64-a | train57 | R35 | TM | D22 | d1536 | ctx262k | F623 | K75/92595 | succeeded |
| cg169-project262-d2048-262x16dir-u16-a | train54 | R18 | M | D22 | d2048 | ctx262k | F346 | K95/224900 | succeeded |
| cg169-project262-d2048-262x16dir-u32-a | train54 | R18 | M | D22 | d2048 | ctx262k | F346 | K95/224916 | succeeded |
| cg169-project262-d2048-262x16dir-u8-a | train54 | R18 | M | D22 | d2048 | ctx262k | F346 | K95/224892 | succeeded |
| cg169-project262-d2048-262x16ih-u128-a | eval11 | R20 | M | D22 | d2048 | ctx262k | F326 | K96/225012 | succeeded |
| cg169-project262-d2048-262x16ih-u32-a | eval11 | R20 | M | D22 | d2048 | ctx262k | F326 | K99/224916 | succeeded |
| cg169-project262-d768-262x16chunk-u64-a | train56 | R24 | M | D22 | d768 | ctx262k | F346 | K144/11740 | succeeded |
| cg169-project262-d768-262x16chunkmean-u64-a | train56 | R24 | TM | D22 | d768 | ctx262k | F485 | K144/11740 | succeeded |
| cg169-project262-d768-262x16contrast-u64-g125-a | train58 | R28 | HC | D22 | d768 | ctx262k | F489 | K147/11740 | succeeded |
| cg169-project262-d768-262x16contrast-u64-g150-a | train58 | R28 | HC | D22 | d768 | ctx262k | F492 | K147/11740 | succeeded |
| cg169-project262-d768-262x16dir-u1-a | train54 | R24 | M | D22 | d768 | ctx262k | F346 | K147/11677 | succeeded |
| cg169-project262-d768-262x16dir-u16-a | train54 | R24 | M | D22 | d768 | ctx262k | F346 | K147/11692 | succeeded |
| cg169-project262-d768-262x16dir-u2-a | train54 | R24 | M | D22 | d768 | ctx262k | F346 | K147/11678 | succeeded |
| cg169-project262-d768-262x16dir-u32-a | train54 | R24 | M | D22 | d768 | ctx262k | F346 | K147/11708 | succeeded |
| cg169-project262-d768-262x16dir-u4-a | train54 | R24 | M | D22 | d768 | ctx262k | F346 | K147/11680 | succeeded |
| cg169-project262-d768-262x16dir-u64-a | train54 | R24 | M | D22 | d768 | ctx262k | F346 | K147/11740 | succeeded |
| cg169-project262-d768-262x16dir-u8-a | train54 | R24 | M | D22 | d768 | ctx262k | F346 | K147/11684 | succeeded |
| cg169-project262-d768-262x16dir-u95-a | train54 | R24 | M | D22 | d768 | ctx262k | F346 | K147/11771 | succeeded |
| cg169-project262-d768-262x16dirmean-u64-a | train54 | R24 | TM | D22 | d768 | ctx262k | F485 | K147/11740 | succeeded |
| cg169-project262-d768-262x16dirmean-u95-a | train54 | R24 | TM | D22 | d768 | ctx262k | F498 | K147/11771 | succeeded |
| cg169-project262-d768-262x16reverse-u64-a | train69 | R24 | M | D22 | d768 | ctx262k | F346 | K195/11791 | succeeded |
| cg169-project262-d768-262x16reversealignedmean-u64-a | train69 | R24 | TM | D22 | d768 | ctx262k | F496 | K195/11791 | succeeded |
| cg169-project262-d768-262x16reversemean-u64-a | train69 | R24 | TM | D22 | d768 | ctx262k | F507 | K195/11791 | succeeded |
| cg169-project262-d768-262x16split-u64-a | train61 | R24 | M | D22 | d768 | ctx262k | F346 | K143/11791 | succeeded |
| cg169-project262-d768-262x16splitalignedmean-u16-a | train75 | R24 | TM | D22 | d768 | ctx262k | F470 | K145/11705 | succeeded |
| cg169-project262-d768-262x16splitalignedmean-u64-a | train62 | R24 | TM | D22 | d768 | ctx262k | F501 | K143/11791 | succeeded |
| cg169-project262-d768-262x16splitcutmean-u16-a | train78 | R24 | TM | D22 | d768 | ctx262k | F470 | K146/11705 | succeeded |
| cg169-project262-d768-262x16splitmean-u64-a | train61 | R24 | TM | D22 | d768 | ctx262k | F510 | K143/11791 | succeeded |
| cg169-project262-d768-262x16transfer-u64-cut-g100-a | train60 | R28 | HT | D22 | d768 | ctx262k | F479 | K147/11740 | succeeded |
| cg169-project262-d768-262x16transfer-u64-cut-g50-a | train60 | R28 | HT | D22 | d768 | ctx262k | F476 | K147/11740 | succeeded |
| cg169-project262-d768-262x16transfer-u64-matched-g50-a | train60 | R28 | HT | D22 | d768 | ctx262k | F482 | K147/11740 | succeeded |
| cg169-project262-d768-65dir-a | train54 | R24 | M | D22 | d768 | ctx262k | F346 | K194/11676 | succeeded |
| cg169-project262-d768-65dir-u384-a | train54 | R24 | M | D22 | d768 | ctx262k | F346 | K194/11804 | succeeded |
| cg169-project262-d768-65dir-u512-a | train54 | R24 | M | D22 | d768 | ctx262k | F346 | K194/11932 | succeeded |
| cg169-project262-d768-65matched-u64-a | train57 | R24 | M | D22 | d768 | ctx262k | F346 | K188/11842 | succeeded |
| cg169-project262-d768-65matched-u8-a | train78 | R24 | M | D22 | d768 | ctx262k | F346 | K185/11697 | succeeded |
| cg169-project262-d768-65matchedmean-u16-a | train75 | R24 | TM | D22 | d768 | ctx262k | F473 | K185/11718 | succeeded |
| cg169-project262-d768-65matchedmean-u64-a | train57 | R24 | TM | D22 | d768 | ctx262k | F504 | K188/11842 | succeeded |
| cg169-project262-q08-tok | eval19 | R41 | M | D22 | 0.8B | qwen | F457 | – | succeeded |
| cg169-project262-q2b-tok | eval19 | R41 | M | D22 | 2B | qwen | F458 | – | succeeded |
| cg169-project262-q35-tok | eval19 | R17 | M | D22 | 35B-A3B | qwen | F457 | – | succeeded |
| cg169-project65-q2b-tok | eval19 | R41 | M | D25 | 2B | qwen | F460 | – | succeeded |
| cg169-r16-d1536-16-a | eval9 | R32 | C | D29 | d1536 | ctx16k | – | – | succeeded |
| cg169-r16-d1536-262-a | eval9 | R32 | C | D29 | d1536 | ctx262k | – | – | succeeded |
| cg169-r16-d1536-4-a | eval9 | R32 | C | D29 | d1536 | ctx4k | – | – | succeeded |
| cg169-r16-d1536-65-a | eval9 | R32 | C | D29 | d1536 | ctx65k | – | – | succeeded |
| cg169-r16-q08-a | eval9 | R41 | C | D29 | 0.8B | qwen | – | – | succeeded |
| cg169-r16-q2b-a | eval9 | R41 | C | D29 | 2B | qwen | – | – | succeeded |
| cg169-r65-d1024-65x16gd4k-u128-a | eval11 | R40 | M | D28 | d1024 | ctx65k | F326 | K45/30680 | succeeded |
| cg169-r65-d1024-65x16gd4kpeerhalf-u128-a | train40 | R40 | Z | D28 | d1024 | ctx65k | F85 | K28/30680 | succeeded |
| cg169-r65-d1024-65x16gd4krelabelswap-u128-a | eval11 | R40 | M | D28 | d1024 | ctx65k | F326 | K28/30680 | succeeded |
| cg169-r65-d1024-65x16gd4krelabelweight-u128-a | eval11 | R40 | M | D28 | d1024 | ctx65k | F326 | K29/30680 | succeeded |
| cg169-r65-d1024-65x16gr-u1024-a | eval11 | R40 | M | D28 | d1024 | ctx65k | F356 | K21/40536 | succeeded |
| cg169-r65-d1024-65x16gr-u128-a | eval11 | R40 | M | D28 | d1024 | ctx65k | F356 | K30/39640 | succeeded |
| cg169-r65-d1024-65x16gr-u256-a | eval11 | R40 | M | D28 | d1024 | ctx65k | F356 | K21/39768 | succeeded |
| cg169-r65-d1024-65x16gr-u512-a | eval11 | R40 | M | D28 | d1024 | ctx65k | F356 | K21/40024 | succeeded |
| cg169-r65-d1536-16-a | eval9 | R32 | C | D30 | d1536 | ctx16k | – | – | succeeded |
| cg169-r65-d1536-16l200-a | eval9 | R32 | C | D30 | d1536 | ctx16k | F69 | – | succeeded |
| cg169-r65-d1536-262-a | eval9 | R32 | C | D30 | d1536 | ctx262k | – | – | succeeded |
| cg169-r65-d1536-65-a | eval9 | R32 | C | D30 | d1536 | ctx65k | – | – | succeeded |
| cg169-r65-d2048-65x16gd4k-u1024-a | eval11 | R20 | M | D28 | d2048 | ctx65k | F326 | K101/221812 | succeeded |
| cg169-r65-d2048-65x16gd4k-u128-a | eval11 | R20 | M | D28 | d2048 | ctx65k | F326 | K101/220916 | succeeded |
| cg169-r65-d2048-65x16gd4k-u2048-a | eval11 | R20 | M | D28 | d2048 | ctx65k | F326 | K101/222836 | succeeded |
| cg169-r65-d2048-65x16gd4k-u256-a | eval11 | R20 | M | D28 | d2048 | ctx65k | F326 | K101/221044 | succeeded |
| cg169-r65-d2048-65x16gd4k-u4096-a | eval11 | R20 | M | D28 | d2048 | ctx65k | F326 | K104/224884 | succeeded |
| cg169-r65-d2048-65x16gd4k-u512-a | eval11 | R20 | M | D28 | d2048 | ctx65k | F326 | K101/221300 | succeeded |
| cg169-r65-d2048-65x16gd4k-u5632-a | train57 | R18 | M | D28 | d2048 | ctx65k | F326 | K107/226420 | succeeded |
| cg169-r65-d2048-65x16gd4k-u6144-a | train57 | R18 | M | D28 | d2048 | ctx65k | F326 | K107/226932 | succeeded |
| cg169-r65-d2048-65x16gd4kmean-u5120-a | train57 | R18 | TM | D28 | d2048 | ctx65k | F524 | K107/225908 | succeeded |
| cg169-r65-d2048-65x16gd4kmean-u6144-a | train57 | R18 | TM | D28 | d2048 | ctx65k | F530 | K107/226932 | succeeded |
| cg169-r65-d2048-65x16gr-u1024-a | eval11 | R20 | M | D28 | d2048 | ctx65k | F356 | K103/223860 | succeeded |
| cg169-r65-d2048-65x16gr-u128-a | eval11 | R20 | M | D28 | d2048 | ctx65k | F356 | K106/222964 | succeeded |
| cg169-r65-d2048-65x16gr-u2048-a | eval11 | R20 | M | D28 | d2048 | ctx65k | F356 | K103/224884 | succeeded |
| cg169-r65-d2048-65x16gr-u256-a | eval11 | R20 | M | D28 | d2048 | ctx65k | F356 | K106/223092 | succeeded |
| cg169-r65-d2048-65x16gr-u512-a | eval11 | R20 | M | D28 | d2048 | ctx65k | F356 | K106/223348 | succeeded |
| cg169-r65-d2048-65x4-u512-a | eval11 | R20 | M | D28 | d2048 | ctx65k | – | K111/223348 | succeeded |
| cg169-r65-d768-65x16gd4k-u128-a | eval11 | R40 | M | D28 | d768 | ctx65k | F326 | K194/11548 | succeeded |
| cg169-r65-d768-65x16gd4kpeerhalf-u128-a | train40 | R40 | Z | D28 | d768 | ctx65k | F104 | K168/11548 | succeeded |
| cg169-r65-d768-65x16gd4kpeersa-u128-a | train40 | R40 | Z | D28 | d768 | ctx65k | F109 | K168/11548 | succeeded |
| cg169-r65-d768-65x16gd4kpeerwa-u128-a | train40 | R40 | Z | D28 | d768 | ctx65k | F102 | K169/11548 | succeeded |
| cg169-r65-d768-65x16gd4kpeerwhalf-u128-a | train40 | R40 | Z | D28 | d768 | ctx65k | F112 | K169/11548 | succeeded |
| cg169-r65-d768-65x16gd4krelabelswap-u128-a | eval11 | R40 | M | D28 | d768 | ctx65k | F326 | K168/11548 | succeeded |
| cg169-r65-d768-65x16gd4krelabelweight-u128-a | eval11 | R40 | M | D28 | d768 | ctx65k | F326 | K169/11548 | succeeded |
| cg169-r65-d768-65x16gr-u128-a | eval11 | R40 | M | D28 | d768 | ctx65k | F356 | K170/14897 | succeeded |
| cg169-r65-d768-65x16gr-u256-a | eval11 | R40 | M | D28 | d768 | ctx65k | F356 | K187/15025 | succeeded |
| cg169-r65-d768-65x16gr-u512-a | eval11 | R40 | M | D28 | d768 | ctx65k | F356 | K191/15281 | succeeded |
| cg169-r65-q08-a | eval9 | R41 | C | D30 | 0.8B | qwen | – | – | succeeded |
| cg169-r65-q2b-a | eval9 | R41 | C | D30 | 2B | qwen | – | – | succeeded |
| cg169-r65-q2b-repl | eval11 | R41 | M | D28 | 2B | qwen | – | – | succeeded |
| cg169-rb262-d1024-262-a | eval11 | R40 | M | D26 | d1024 | ctx262k | – | – | succeeded |
| cg169-rb262-d1024-262x4-u254-a | eval11 | R40 | M | D26 | d1024 | ctx262k | – | K15/41195 | succeeded |
| cg169-rb262-d1024-65-a | eval11 | R32 | M | D26 | d1024 | ctx65k | – | – | succeeded |
| cg169-rb262-d1024-65pub-a | eval11 | R40 | M | D26 | d1024 | ctx65k | F414 | – | succeeded |
| cg169-rb262-d1536-262-a | eval11 | R32 | M | D26 | d1536 | ctx262k | – | – | succeeded |
| cg169-rb262-d1536-262x16g-u256-a | eval11 | R32 | M | D26 | d1536 | ctx262k | F415 | K71/121887 | succeeded |
| cg169-rb262-d1536-262x16g-u512-a | eval11 | R32 | M | D26 | d1536 | ctx262k | F415 | K71/122143 | succeeded |
| cg169-rb262-d1536-262x16g-u754-a | eval11 | R32 | M | D26 | d1536 | ctx262k | F415 | K71/122385 | succeeded |
| cg169-rb262-d1536-262x16g-u754-e100-a | eval11 | R32 | M | D26 | d1536 | ctx262k | F412 | K71/122385 | succeeded |
| cg169-rb262-d1536-262x4-u128-a | eval11 | R32 | M | D26 | d1536 | ctx262k | – | K72/121759 | succeeded |
| cg169-rb262-d1536-262x4-u256-a | eval11 | R32 | M | D26 | d1536 | ctx262k | – | K72/121887 | succeeded |
| cg169-rb262-d1536-262x4-u754-a | eval11 | R32 | M | D26 | d1536 | ctx262k | – | K72/122385 | succeeded |
| cg169-rb262-d1536-262x4-u754-e100-a | eval11 | R32 | M | D26 | d1536 | ctx262k | F412 | K72/122385 | succeeded |
| cg169-rb262-d1536-65-a | eval11 | R32 | M | D26 | d1536 | ctx65k | – | – | succeeded |
| cg169-rb262-d1536-65e100-a | eval11 | R32 | M | D26 | d1536 | ctx65k | F412 | – | succeeded |
| cg169-rb262-d1536-65l200-a | eval11 | R32 | M | D26 | d1536 | ctx65k | F78 | – | succeeded |
| cg169-rb262-d1536-65pub-a | eval11 | R32 | M | D26 | d1536 | ctx65k | F414 | – | succeeded |
| cg169-rb262-d2048-262x16ih-u128-a | eval11 | R20 | M | D26 | d2048 | ctx262k | F326 | K96/225012 | succeeded |
| cg169-rb262-d2048-262x16ih-u32-a | eval11 | R20 | M | D26 | d2048 | ctx262k | F326 | K99/224916 | succeeded |
| cg169-rb262-d2048-65ih-a | eval11 | R20 | M | D26 | d2048 | ctx262k | F326 | K103/224884 | succeeded |
| cg169-rb262-d2048-65pub-a | eval11 | R20 | M | D26 | d2048 | ctx262k | F414 | K103/224884 | succeeded |
| cg169-rb262-d768-262-a | eval11 | R40 | M | D26 | d768 | ctx262k | – | – | succeeded |
| cg169-rb262-d768-262x4-u95-a | eval11 | R40 | M | D26 | d768 | ctx262k | – | K149/15398 | succeeded |
| cg169-rb262-d768-65-a | eval11 | R32 | M | D26 | d768 | ctx65k | – | – | succeeded |
| cg169-rb262-d768-65pub-a | eval11 | R40 | M | D26 | d768 | ctx65k | F414 | – | succeeded |
| cg169-rb262-q2b-a | eval11 | R41 | M | D26 | 2B | qwen | – | – | succeeded |
| cg169-rb262-q2b-tok | eval19 | R41 | M | D26 | 2B | qwen | F431 | – | succeeded |
| cg169-rb262-q35-a | eval19 | R17 | M | D26 | 35B-A3B | qwen | F09 | – | succeeded |
| cg169-repl262-d1536-262x16chunkmean-u64-a | train71 | R35 | TM | D27 | d1536 | ctx262k | F581 | K66/92495 | succeeded |
| cg169-repl262-d1536-262x16dirmean-u128-a | train74 | R35 | TM | D27 | d1536 | ctx262k | F609 | K70/92559 | succeeded |
| cg169-repl262-d1536-262x16dirmean-u64-a | train71 | R35 | TM | D27 | d1536 | ctx262k | F581 | K70/92495 | succeeded |
| cg169-repl262-d1536-262x16splitalignedmean-u128-a | train74 | R35 | TM | D27 | d1536 | ctx262k | F624 | K69/92659 | succeeded |
| cg169-repl262-d1536-262x16transfer-u64-cut-g50-a | train71 | R18 | HT | D27 | d1536 | ctx262k | F582 | K70/92495 | succeeded |
| cg169-repl262-d1536-65dir-a | train71 | R35 | M | D27 | d1536 | ctx262k | F326 | K76/92431 | succeeded |
| cg169-repl262-d1536-65matchedmean-u128-a | train74 | R35 | TM | D27 | d1536 | ctx262k | F630 | K75/92758 | succeeded |
| cg169-repl262-d1536-65matchedmean-u64-a | train71 | R35 | TM | D27 | d1536 | ctx262k | F616 | K75/92595 | succeeded |
| cg169-repl262-d2048-262x16dirmean-u64-a | train71 | R18 | TM | D27 | d2048 | ctx262k | F516 | K95/224948 | running |
| cg169-repl262-d2048-262x16ih-u128-a | eval11 | R18 | M | D27 | d2048 | ctx262k | F326 | K96/225012 | succeeded |
| cg169-repl262-d2048-262x16ih-u128-all62-a | train51 | R18 | Z | D27 | d2048 | ctx262k | F98 | K96/225012 | succeeded |
| cg169-repl262-d2048-262x16ihmean-u128-a | train63 | R18 | TM | D27 | d2048 | ctx262k | F520 | K96/225012 | succeeded |
| cg169-repl262-d2048-65dir-a | train71 | R18 | M | D27 | d2048 | ctx262k | F326 | K104/224884 | running |
| cg169-repl262-d2048-65ih-a | eval11 | R18 | M | D27 | d2048 | ctx262k | F326 | K103/224884 | succeeded |
| cg169-repl262-q2b-a | eval11 | R37 | M | D27 | 2B | qwen | – | – | succeeded |
| cg169-rv65-d1024-65x16gr-u512-a | eval15 | R40 | U | D02 | d1024 | ctx65k | F371 | K21/40024 | succeeded |
| cg169-rv65-d2048-65x16gr-u512-a | eval15 | R20 | L | D02 | d2048 | ctx65k | F371 | K106/223348 | succeeded |
| cg169-rv65-d768-65x16gr-u512-a | eval15 | R40 | L | D02 | d768 | ctx65k | F371 | K191/15281 | succeeded |
| cg169-rvh65-d2048-65x16gr-u512-a | eval15 | R20 | U | D14 | d2048 | ctx65k | F365 | K106/223348 | succeeded |
| cg169-rvp65-d2048-65x16gr-u512-a | eval15 | R20 | U | D21 | d2048 | ctx65k | F405 | K106/223348 | succeeded |
| cg169-s16-d1024-16x1-u128-a | eval8 | R40 | M | D35 | d1024 | ctx16k | F20 | K01/30680 | succeeded |
| cg169-s16-d1024-16x1-u256-a | eval8 | R40 | M | D35 | d1024 | ctx16k | F20 | K01/30808 | succeeded |
| cg169-s16-d1024-16x1-u32-a | eval8 | R40 | M | D35 | d1024 | ctx16k | F20 | K01/30584 | succeeded |
| cg169-s16-d1024-16x1-u8-a | eval8 | R40 | M | D35 | d1024 | ctx16k | F20 | K01/30560 | succeeded |
| cg169-s16-d1024-16x16-u128-a | eval8 | R40 | M | D35 | d1024 | ctx16k | F20 | K02/30680 | succeeded |
| cg169-s16-d1024-16x16-u256-a | eval8 | R40 | M | D35 | d1024 | ctx16k | F20 | K02/30808 | succeeded |
| cg169-s16-d1024-16x16-u32-a | eval8 | R40 | M | D35 | d1024 | ctx16k | F20 | K02/30584 | succeeded |
| cg169-s16-d1024-16x16-u8-a | eval8 | R40 | M | D35 | d1024 | ctx16k | F20 | K02/30560 | succeeded |
| cg169-s16-d1024-4q148-a | eval8 | R32 | M | D35 | d1024 | ctx4k | F22 | – | succeeded |
| cg169-s16-d1536-16-a | eval8 | R32 | M | D35 | d1536 | ctx16k | F19 | – | succeeded |
| cg169-s16-d1536-16x1-u128-a | eval8 | R32 | M | D35 | d1536 | ctx16k | F20 | K64/90895 | succeeded |
| cg169-s16-d1536-16x1-u256-a | eval8 | R32 | M | D35 | d1536 | ctx16k | F20 | K64/91023 | succeeded |
| cg169-s16-d1536-16x1-u32-a | eval8 | R32 | M | D35 | d1536 | ctx16k | F20 | K64/90799 | succeeded |
| cg169-s16-d1536-16x1-u8-a | eval8 | R32 | M | D35 | d1536 | ctx16k | F20 | K64/90775 | succeeded |
| cg169-s16-d1536-16x16-u128-a | eval8 | R32 | M | D35 | d1536 | ctx16k | F20 | K65/90895 | succeeded |
| cg169-s16-d1536-16x16-u256-a | eval8 | R32 | M | D35 | d1536 | ctx16k | F20 | K65/91023 | succeeded |
| cg169-s16-d1536-16x16-u32-a | eval8 | R32 | M | D35 | d1536 | ctx16k | F20 | K65/90799 | succeeded |
| cg169-s16-d1536-16x16-u8-a | eval8 | R32 | M | D35 | d1536 | ctx16k | F20 | K65/90775 | succeeded |
| cg169-s16-d1536-4-a | eval8 | R32 | M | D35 | d1536 | ctx4k | F19 | – | succeeded |
| cg169-s16-d1536-4q148-a | eval8 | R32 | M | D35 | d1536 | ctx4k | F22 | – | succeeded |
| cg169-s16-d1536-65-a | eval8 | R32 | M | D35 | d1536 | ctx65k | F19 | – | succeeded |
| cg169-s16-d2048-16x1-u128-a | eval8 | R20 | M | D35 | d2048 | ctx16k | F19 | K91/220916 | succeeded |
| cg169-s16-d2048-16x1-u256-a | eval8 | R20 | M | D35 | d2048 | ctx16k | F19 | K91/221044 | succeeded |
| cg169-s16-d2048-16x1-u32-a | eval8 | R20 | M | D35 | d2048 | ctx16k | F19 | K91/220820 | succeeded |
| cg169-s16-d2048-16x1-u8-a | eval8 | R20 | M | D35 | d2048 | ctx16k | F19 | K91/220796 | succeeded |
| cg169-s16-d2048-16x16-u128-a | eval8 | R20 | M | D35 | d2048 | ctx16k | F19 | K93/220916 | succeeded |
| cg169-s16-d2048-16x16-u256-a | eval8 | R20 | M | D35 | d2048 | ctx16k | F19 | K93/221044 | succeeded |
| cg169-s16-d2048-16x16-u32-a | eval8 | R20 | M | D35 | d2048 | ctx16k | F19 | K93/220820 | succeeded |
| cg169-s16-d2048-16x16-u8-a | eval8 | R20 | M | D35 | d2048 | ctx16k | F19 | K93/220796 | succeeded |
| cg169-s16-d2048-16x4-u2048-a | eval8 | R20 | M | D35 | d2048 | ctx16k | F19 | K94/222836 | succeeded |
| cg169-s16-d2048-16x4-u256-a | eval8 | R20 | M | D35 | d2048 | ctx16k | F19 | K94/221044 | succeeded |
| cg169-s16-d2048-16x4-u32-a | eval8 | R20 | M | D35 | d2048 | ctx16k | F19 | K94/220820 | succeeded |
| cg169-s16-d2048-4q148-a | eval8 | R20 | M | D35 | d2048 | ctx4k | F21 | – | succeeded |
| cg169-s16-d512-16x1-u128-a | eval8 | R40 | M | D35 | d512 | ctx16k | F19 | K114/4058 | succeeded |
| cg169-s16-d512-16x1-u256-a | eval8 | R40 | M | D35 | d512 | ctx16k | F19 | K114/4186 | succeeded |
| cg169-s16-d512-16x1-u32-a | eval8 | R40 | M | D35 | d512 | ctx16k | F19 | K114/3962 | succeeded |
| cg169-s16-d512-16x1-u8-a | eval8 | R40 | M | D35 | d512 | ctx16k | F19 | K114/3938 | succeeded |
| cg169-s16-d512-16x16-u128-a | eval8 | R40 | M | D35 | d512 | ctx16k | F19 | K117/4058 | succeeded |
| cg169-s16-d512-16x16-u256-a | eval8 | R40 | M | D35 | d512 | ctx16k | F19 | K117/4186 | succeeded |
| cg169-s16-d512-16x16-u32-a | eval8 | R40 | M | D35 | d512 | ctx16k | F19 | K117/3962 | succeeded |
| cg169-s16-d512-16x16-u8-a | eval8 | R40 | M | D35 | d512 | ctx16k | F19 | K117/3938 | succeeded |
| cg169-s16-d512-4q148-a | eval8 | R32 | M | D35 | d512 | ctx4k | F21 | – | succeeded |
| cg169-s16-d768-16x1-u128-a | eval8 | R40 | M | D35 | d768 | ctx16k | F19 | K138/11548 | succeeded |
| cg169-s16-d768-16x1-u256-a | eval8 | R40 | M | D35 | d768 | ctx16k | F19 | K138/11676 | succeeded |
| cg169-s16-d768-16x1-u32-a | eval8 | R40 | M | D35 | d768 | ctx16k | F19 | K138/11452 | succeeded |
| cg169-s16-d768-16x1-u8-a | eval8 | R40 | M | D35 | d768 | ctx16k | F19 | K138/11428 | succeeded |
| cg169-s16-d768-16x16-u128-a | eval8 | R40 | M | D35 | d768 | ctx16k | F19 | K139/11548 | succeeded |
| cg169-s16-d768-16x16-u256-a | eval8 | R40 | M | D35 | d768 | ctx16k | F19 | K139/11676 | succeeded |
| cg169-s16-d768-16x16-u32-a | eval8 | R40 | M | D35 | d768 | ctx16k | F19 | K139/11452 | succeeded |
| cg169-s16-d768-16x16-u8-a | eval8 | R40 | M | D35 | d768 | ctx16k | F19 | K139/11428 | succeeded |
| cg169-s16-d768-4q148-a | eval8 | R32 | M | D35 | d768 | ctx4k | F21 | – | succeeded |
| cg169-s16-q08-a | eval8 | R41 | M | D36 | 0.8B | qwen | F19 | – | succeeded |
| cg169-s16-q2b-a | eval8 | R41 | M | D36 | 2B | qwen | F19 | – | succeeded |
| cg169-s65-d1024-65x16gr-u1024-a | eval11 | R40 | M | D37 | d1024 | ctx65k | F360 | K21/40536 | succeeded |
| cg169-s65-d1024-65x16gr-u256-a | eval11 | R40 | M | D37 | d1024 | ctx65k | F360 | K21/39768 | succeeded |
| cg169-s65-d1024-65x16gsr-u1024-a | eval11 | R40 | M | D37 | d1024 | ctx65k | F360 | K20/40536 | succeeded |
| cg169-s65-d1024-65x16gsr-u1429-a | eval11 | R40 | M | D37 | d1024 | ctx65k | F360 | K33/40941 | succeeded |
| cg169-s65-d1024-65x4-u1024-a | eval11 | R40 | M | D37 | d1024 | ctx65k | F24 | K51/40536 | succeeded |
| cg169-s65-d1024-65x4-u256-a | eval11 | R40 | M | D37 | d1024 | ctx65k | F24 | K51/39768 | succeeded |
| cg169-s65-d1024-65x4gr-u256-a | eval11 | R40 | M | D37 | d1024 | ctx65k | F360 | K52/39768 | succeeded |
| cg169-s65-d1024-65x4s-u1024-a | eval11 | R40 | M | D37 | d1024 | ctx65k | F24 | K49/40536 | succeeded |
| cg169-s65-d1024-65x4s-u1429-a | eval11 | R40 | M | D37 | d1024 | ctx65k | F24 | K56/40941 | succeeded |
| cg169-s65-d1536-16-a | eval11 | R32 | M | D37 | d1536 | ctx16k | F24 | – | succeeded |
| cg169-s65-d1536-16f16384a200-a | eval11 | R32 | M | D37 | d1536 | ctx16k | F66 | – | succeeded |
| cg169-s65-d1536-65-a | eval11 | R32 | M | D37 | d1536 | ctx65k | F24 | – | succeeded |
| cg169-s65-d2048-16x4-u2048-a0-a | eval11 | R20 | M | D37 | d2048 | ctx16k | F24 | K94/222836 | succeeded |
| cg169-s65-d2048-16x4-u2048-a20-a | eval11 | R20 | M | D37 | d2048 | ctx16k | F66 | K94/222836 | succeeded |
| cg169-s65-d2048-65x16gr-u1024-a | eval11 | R20 | M | D37 | d2048 | ctx65k | F360 | K103/223860 | succeeded |
| cg169-s65-d2048-65x16gr-u2048-a | eval11 | R20 | M | D37 | d2048 | ctx65k | F360 | K103/224884 | succeeded |
| cg169-s65-d2048-65x16gr-u512-a | eval11 | R20 | M | D37 | d2048 | ctx65k | F360 | K106/223348 | succeeded |
| cg169-s65-d2048-65x4-u128-a | eval11 | R20 | M | D37 | d2048 | ctx65k | F24 | K111/222964 | succeeded |
| cg169-s65-d2048-65x4-u512-a | eval11 | R20 | M | D37 | d2048 | ctx65k | F24 | K111/223348 | succeeded |
| cg169-s65-d768-65x4-u128-a | eval11 | R40 | M | D37 | d768 | ctx65k | F24 | K197/14897 | succeeded |
| cg169-s65-d768-65x4e-u128-a | eval11 | R40 | M | D37 | d768 | ctx65k | F360 | K198/14897 | succeeded |
| cg169-s65-d768-65x4g-u128-a | eval11 | R40 | M | D37 | d768 | ctx65k | F332 | K199/14897 | succeeded |
| cg169-s65-d768-65x4gr-u128-a | eval11 | R40 | M | D37 | d768 | ctx65k | F360 | K199/14897 | succeeded |
| cg169-s65-q2b-a | eval11 | R41 | M | D38 | 2B | qwen | F24 | – | succeeded |
| cg169-sb-eval-d2048-crossbooks-4-u512-cal | train43 | R19 | CS | D10 | d2048 | ctx65k | F41 | – | succeeded |
| cg169-sb-eval-d2048-crossbooks-4-u512-knn | train47 | R19 | JS | D10 | d2048 | ctx65k | F44 | – | succeeded |
| cg169-sb-eval-d2048-dev-4-u512-a | train42 | R19 | BS | D02 | d2048 | ctx65k | F40 | – | succeeded |
| cg169-sb-eval-d2048-dev-4-u512-cal | train43 | R19 | CS | D02 | d2048 | ctx65k | F42 | – | succeeded |
| cg169-sb-eval-d2048-dev-4-u512-knn | train47 | R19 | JS | D02 | d2048 | ctx65k | F45 | – | succeeded |
| cg169-sb-eval-d2048-project-4-u512-cal | train43 | R19 | CS | D25 | d2048 | ctx65k | F43 | – | succeeded |
| cg169-sb-eval-d2048-project-4-u512-knn | train47 | R19 | JS | D25 | d2048 | ctx65k | F46 | – | succeeded |
| cg169-sb-eval-d768-crossbooks-16gd4k-u128-a | train42 | R26 | BS | D10 | d768 | ctx65k | F47 | – | succeeded |
| cg169-sb-eval-d768-crossbooks-16gd4k-u128-cal | train43 | R26 | CS | D10 | d768 | ctx65k | F51 | – | succeeded |
| cg169-sb-eval-d768-crossbooks-16gd4k-u128-knn | train47 | R26 | JS | D10 | d768 | ctx65k | F55 | – | succeeded |
| cg169-sb-eval-d768-dev-16gd4k-u128-a | train42 | R26 | BS | D02 | d768 | ctx65k | F49 | – | succeeded |
| cg169-sb-eval-d768-dev-16gd4k-u128-cal | train43 | R26 | CS | D02 | d768 | ctx65k | F53 | – | succeeded |
| cg169-sb-eval-d768-dev-16gd4k-u128-knn | train47 | R26 | JS | D02 | d768 | ctx65k | F56 | – | succeeded |
| cg169-sb-eval-d768-h-16gd4k-u128-a | train42 | R26 | BS | D14 | d768 | ctx65k | F48 | – | succeeded |
| cg169-sb-eval-d768-h-16gd4k-u128-cal | train43 | R26 | CS | D14 | d768 | ctx65k | F52 | – | succeeded |
| cg169-sb-eval-d768-p-16gd4k-u128-a | train42 | R26 | BS | D21 | d768 | ctx65k | F50 | – | succeeded |
| cg169-sb-eval-d768-p-16gd4k-u128-cal | train43 | R26 | CS | D21 | d768 | ctx65k | F54 | – | succeeded |
| cg169-sb-eval-d768-project-16gd4k-u128-a | train42 | R26 | BS | D25 | d768 | ctx65k | F50 | – | succeeded |
| cg169-sb-eval-d768-project-16gd4k-u128-cal | train43 | R26 | CS | D25 | d768 | ctx65k | F54 | – | succeeded |
| cg169-sb-eval-d768-project-16gd4k-u128-knn | train47 | R26 | JS | D25 | d768 | ctx65k | F57 | – | succeeded |
| cg169-sp4crossbooks65-d2048-65x16gr-u2048-a | eval11 | R20 | M | D31 | d2048 | ctx65k | F359 | K103/224884 | succeeded |
| cg169-sp4crossbooks65-d2048-65x4-u512-a | eval11 | R20 | M | D31 | d2048 | ctx65k | F23 | K111/223348 | succeeded |
| cg169-sp4crossbooks65-q2b-a | eval11 | R41 | M | D32 | 2B | qwen | F23 | – | succeeded |
| cg169-sp4project65-d2048-65x16gr-u2048-a | eval11 | R20 | M | D33 | d2048 | ctx65k | F361 | K103/224884 | succeeded |
| cg169-sp4project65-d2048-65x4-u512-a | eval11 | R20 | M | D33 | d2048 | ctx65k | F25 | K111/223348 | succeeded |
| cg169-sp4project65-q2b-a | eval11 | R41 | M | D34 | 2B | qwen | F25 | – | succeeded |
| cg169-t16-d1024-16x16-u256-a | eval10 | R40 | M | D01 | d1024 | ctx16k | F651 | K02/30808 | succeeded |
| cg169-t16-d2048-16x1-u256-a | eval10 | R20 | M | D01 | d2048 | ctx16k | F650 | K91/221044 | succeeded |
| cg169-t16-d512-16x16-u256-a | eval10 | R40 | M | D01 | d512 | ctx16k | F650 | K117/4186 | succeeded |
| cg169-t16-q2b-a | eval10 | R41 | M | D01 | 2B | qwen | F650 | – | succeeded |
| cg169-t16-q35-a | eval10 | R16 | M | D01 | 35B-A3B | qwen | F11 | – | succeeded |
| cg169-th65-d1024-65x16gr-u1024-a | eval11 | R40 | M | D14 | d1024 | ctx65k | F367 | K21/40536 | succeeded |
| cg169-th65-d1024-65x16gsr-u1024-a | eval11 | R40 | M | D14 | d1024 | ctx65k | F367 | K20/40536 | succeeded |
| cg169-th65-d1024-65x4-u1024-a | eval11 | R40 | M | D14 | d1024 | ctx65k | F432 | K51/40536 | succeeded |
| cg169-th65-d1024-65x4s-u1024-a | eval11 | R40 | M | D14 | d1024 | ctx65k | F432 | K49/40536 | succeeded |
| cg169-x64crossbooks262-d1536-262x16chunkmean-u64-a | train72 | R35 | TM | D08 | d1536 | ctx262k | F596 | K66/92495 | succeeded |
| cg169-x64crossbooks262-d1536-262x16dirmean-u64-a | train72 | R35 | TM | D08 | d1536 | ctx262k | F596 | K70/92495 | succeeded |
| cg169-x64crossbooks262-d1536-262x16transfer-u64-cut-g50-a | train72 | R18 | HT | D08 | d1536 | ctx262k | F583 | K70/92495 | succeeded |
| cg169-x64crossbooks262-d1536-65matchedmean-u64-a | train72 | R35 | TM | D08 | d1536 | ctx262k | F617 | K75/92595 | succeeded |
| cg169-x64crossbooks262-d2048-65dir-a | train72 | R18 | M | D08 | d2048 | ctx262k | F327 | K104/224884 | succeeded |
| cg169-x64crossbooks262-q2b-a | train72 | R37 | M | D09 | 2B | qwen | F427 | – | succeeded |
| cg169-x64project262-d1536-262x16chunkmean-u64-a | train72 | R35 | TM | D23 | d1536 | ctx262k | F598 | K66/92495 | succeeded |
| cg169-x64project262-d1536-262x16dirmean-u64-a | train72 | R35 | TM | D23 | d1536 | ctx262k | F598 | K70/92495 | succeeded |
| cg169-x64project262-d1536-262x16transfer-u64-cut-g50-a | train72 | R18 | HT | D23 | d1536 | ctx262k | F585 | K70/92495 | succeeded |
| cg169-x64project262-d1536-65matchedmean-u64-a | train72 | R35 | TM | D23 | d1536 | ctx262k | F619 | K75/92595 | succeeded |
| cg169-x64project262-d2048-65dir-a | train72 | R18 | M | D23 | d2048 | ctx262k | F329 | K104/224884 | succeeded |
| cg169-x64project262-q2b-a | train72 | R37 | M | D24 | 2B | qwen | F461 | – | succeeded |
