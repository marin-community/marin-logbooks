# Mochiko context launch manifest

This index covers 2814 of 2814 scripted attempts. Monitoring states through 2026-12-24 11:04 UTC include 18 failed, 20 killed, 15 running, 2761 succeeded. Each job ID identifies a separate launch, including failed attempts and retries. The machine columns describe requested capacity. A coordinator can fail before its workers start.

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
| train83 | `0817bfa8dc6088eaf25ad438fe49b860d92041f4` |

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
| F144 | `--phase 262k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-direct-65k --attention inherit --history chunks65k` |
| F145 | `--phase 262k --updates 254 --at-update 2 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --from-direct-65k --attention inherit` |
| F146 | `--phase 262k --updates 254 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --attention growing` |
| F147 | `--phase 262k --updates 254 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 128 --long-weight 4 --wandb-mode offline` |
| F148 | `--phase 262k --updates 256 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-65k-16g --attention inherit --lr-multiplier 0.25` |
| F149 | `--phase 262k --updates 32 --at-update 4 --at-update 8 --at-update 16 --long-weight 16 --wandb-mode offline --accelerator GB200 --attention inherit --from-matched-65k 32` |
| F150 | `--phase 262k --updates 32 --at-update 4 --at-update 8 --at-update 16 --long-weight 16 --wandb-mode offline --attention inherit --from-matched-65k 32` |
| F151 | `--phase 262k --updates 32 --at-update 8 --at-update 16 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-65k-16g --attention growing` |
| F152 | `--phase 262k --updates 32 --at-update 8 --at-update 16 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-65k-16g --attention inherit` |
| F153 | `--phase 262k --updates 32 --at-update 8 --at-update 16 --long-weight 4 --wandb-mode offline --accelerator GB200 --from-65k-16g` |
| F154 | `--phase 262k --updates 33 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --long-weight 16 --wandb-mode offline --attention growing` |
| F155 | `--phase 262k --updates 33 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --long-weight 4 --wandb-mode offline` |
| F156 | `--phase 262k --updates 64 --at-update 1 --at-update 2 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --long-weight 16 --wandb-mode offline --from-direct-65k --attention inherit --history chunks65k` |
| F157 | `--phase 262k --updates 64 --at-update 2 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --long-weight 16 --wandb-mode offline --from-direct-65k --attention inherit --history chunks65k` |
| F158 | `--phase 262k --updates 64 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --long-weight 16 --wandb-mode offline --attention growing --lr-multiplier 4` |
| F159 | `--phase 262k --updates 64 --at-update 8 --at-update 16 --at-update 32 --long-weight 16 --wandb-mode offline --attention inherit --from-matched-65k 64` |
| F160 | `--phase 262k --updates 64 --at-update 8 --at-update 16 --at-update 32 --long-weight 16 --wandb-mode offline --attention inherit --from-matched-65k 64 --history chunks65k` |
| F161 | `--phase 262k --updates 64 --at-update 8 --at-update 16 --at-update 32 --long-weight 16 --wandb-mode offline --from-direct-65k --attention inherit --long-pool-min 262144` |
| F162 | `--phase 262k --updates 64 --at-update 8 --at-update 16 --at-update 32 --long-weight 16 --wandb-mode offline --from-direct-65k --attention inherit --lr-multiplier .5` |
| F163 | `--phase 262k --updates 64 --at-update 8 --at-update 16 --at-update 32 --long-weight 16 --wandb-mode offline --from-direct-65k --attention inherit --lr-multiplier .5 --global-attention-lr-multiplier 2` |
| F164 | `--phase 262k --updates 64 --long-weight 16 --long-pool-min 262144` |
| F165 | `--phase 262k --updates 754 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --attention growing` |
| F166 | `--phase 262k --updates 754 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --from-direct-65k --attention inherit` |
| F167 | `--phase 262k --updates 754 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline` |
| F168 | `--phase 262k --updates 95 --at-update 1 --at-update 2 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --from-direct-65k --attention inherit` |
| F169 | `--phase 262k --updates 95 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --attention growing` |
| F170 | `--phase 262k --updates 95 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline` |
| F171 | `--phase 65k --updates 1024 --at-update 128 --at-update 256 --at-update 512 --at-update 768 --long-weight 32 --wandb-mode offline --mesh 4 4 --direct-from-4k --attention growing` |
| F172 | `--phase 65k --updates 1024 --at-update 128 --at-update 256 --at-update 512 --at-update 768 --long-weight 4 --wandb-mode offline --mesh 4 4 --direct-from-4k --attention growing` |
| F173 | `--phase 65k --updates 1024 --at-update 128 --at-update 256 --at-update 512 --at-update 768 --long-weight 8 --wandb-mode offline --mesh 4 4 --direct-from-4k --attention growing` |
| F174 | `--phase 65k --updates 1024 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --mesh 4 1 --continue-after 128` |
| F175 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --at-update 768 --at-update 896 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --continue-after 768` |
| F176 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline` |
| F177 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --data-seed 169 --attention growing` |
| F178 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --attention early --continue-after 128` |
| F179 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --attention growing` |
| F180 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --data-seed 169` |
| F181 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 1 --wandb-mode offline --continue-after 128` |
| F182 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --continue-after 128 --attention growing` |
| F183 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --mesh 4 1 --continue-after 128` |
| F184 | `--phase 65k --updates 1024 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --continue-after 128` |
| F185 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 112 --long-weight 16 --wandb-mode offline --mesh 4 1 --attention growing` |
| F186 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 80 --at-update 96 --long-weight 16 --wandb-mode offline --mesh 4 1 --attention growing` |
| F187 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 96 --long-weight 16 --wandb-mode offline --mesh 4 1 --attention growing` |
| F188 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --mesh 1 1 --attention growing` |
| F189 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --mesh 4 1 --attention growing` |
| F190 | `--phase 65k --updates 128 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --mesh 4 1` |
| F191 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --at-update 96 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expert-capacity 1.15 --mesh 2 1` |
| F192 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --at-update 96 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expert-capacity 1.35 --mesh 2 1` |
| F193 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 1 --wandb-mode offline` |
| F194 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline` |
| F195 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --attention growing` |
| F196 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --attention growing --history row` |
| F197 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --attention growing --intact-plan slots-d768-u128-a.npz e865366848e0521e2c86aa969a37344c69c9d38b0006a47cd81f3c7242c36b53` |
| F198 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --attention growing --intact-plan slots-d768-u128-a.npz e865366848e0521e2c86aa969a37344c69c9d38b0006a47cd81f3c7242c36b53 --intact-source natural-s171-2048-b.npz b75b3a286f41ff743b01eb3da84944a8ade431617c70041fa41fccb8761b9834` |
| F199 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --distant-choice restricted` |
| F200 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --distant-choice unrestricted` |
| F201 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --distill adaptive` |
| F202 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --distill ce` |
| F203 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --distill constant` |
| F204 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expand-global-kv` |
| F205 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expert-capacity 1.35` |
| F206 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expert-capacity 1.35 --mesh 2 1` |
| F207 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expert-capacity 1.5` |
| F208 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --global-attention-lr-multiplier 0.5` |
| F209 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --global-attention-lr-multiplier 2` |
| F210 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --global-attention-lr-multiplier 4` |
| F211 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --history-gradient aligned` |
| F212 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --history-gradient rotated` |
| F213 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --query-gate-scale -0.1` |
| F214 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --query-gate-scale 0.1` |
| F215 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --relabel swap` |
| F216 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --relabel swap --audit-tail-rows 128` |
| F217 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --relabel weight` |
| F218 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --router-bias frozen` |
| F219 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 16 --wandb-mode offline --mesh 4 1` |
| F220 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline` |
| F221 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024 --lr-multiplier .31648` |
| F222 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention early` |
| F223 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing` |
| F224 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --history row` |
| F225 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --long-pool-min 262144` |
| F226 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --prefix-factor 4` |
| F227 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --prefix-factor 4 --audit-tail-rows 128` |
| F228 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --tail-factor 3` |
| F229 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --attention growing --tail-factor 3 --audit-tail-rows 128` |
| F230 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 4 --wandb-mode offline --mesh 4 1` |
| F231 | `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-weight 64 --wandb-mode offline` |
| F232 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --continue-after 1024` |
| F233 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --data-seed 169 --attention growing --continue-after 1024` |
| F234 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --attention growing --continue-after 1024` |
| F235 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --data-seed 169 --continue-after 1024` |
| F236 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --attention growing --continue-after 128 --continue-after 1024` |
| F237 | `--phase 65k --updates 1429 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --continue-after 128 --continue-after 1024` |
| F238 | `--phase 65k --updates 184 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 4 --wandb-mode offline --from-16k 4 1153 --from-16k-continue-after 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 512 --from-16k-at-update 1024` |
| F239 | `--phase 65k --updates 184 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 4 --wandb-mode offline --from-16k 4 1153 --from-16k-continue-after 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 512 --from-16k-at-update 1024 --attention growing` |
| F240 | `--phase 65k --updates 2048 --at-update 512 --at-update 1024 --at-update 1850 --long-weight 4 --wandb-mode offline --accelerator GB200 --direct-from-4k --attention growing` |
| F241 | `--phase 65k --updates 2048 --at-update 512 --at-update 1024 --at-update 1850 --long-weight 8 --wandb-mode offline --accelerator GB200 --direct-from-4k --attention growing` |
| F242 | `--phase 65k --updates 2048 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --at-update 768 --at-update 1024 --at-update 1466 --at-update 1536 --at-update 1594 --at-update 1850 --long-weight 16 --wandb-mode offline --accelerator GB200 --direct-from-4k --attention growing` |
| F243 | `--phase 65k --updates 2048 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --at-update 768 --at-update 1024 --at-update 1466 --at-update 1536 --at-update 1594 --at-update 1850 --long-weight 16 --wandb-mode offline --accelerator GB200 --direct-from-4k --attention growing --cooldown 1850 192 .0155` |
| F244 | `--phase 65k --updates 2048 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --at-update 1024 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024 --attention growing --continue-after 512` |
| F245 | `--phase 65k --updates 2048 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --at-update 1024 --long-weight 4 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024 --continue-after 512` |
| F246 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention anchored` |
| F247 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --adam-lr-multiplier .25` |
| F248 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --data-seed 65537` |
| F249 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --data-seed 65538` |
| F250 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expert-bank-lr-multiplier .25` |
| F251 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expert-bank-lr-multiplier .25 --adam-lr-multiplier .25` |
| F252 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --global-attention-lr-multiplier 2 --continue-after 128` |
| F253 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --global-attention-lr-multiplier 4 --continue-after 128` |
| F254 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --lr-multiplier .25` |
| F255 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 32 --wandb-mode offline --direct-from-4k --attention growing` |
| F256 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 4 --wandb-mode offline --direct-from-4k --attention growing` |
| F257 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 8 --wandb-mode offline --direct-from-4k --attention growing` |
| F258 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 8 --wandb-mode offline --direct-from-4k --attention growing --data-seed 65537` |
| F259 | `--phase 65k --updates 256 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --long-weight 8 --wandb-mode offline --direct-from-4k --attention growing --data-seed 65538` |
| F260 | `--phase 65k --updates 2560 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --at-update 768 --at-update 1024 --at-update 1280 --at-update 1536 --at-update 1664 --at-update 1792 --at-update 2048 --at-update 2304 --long-weight 16 --wandb-mode offline --mesh 4 4 --direct-from-4k --attention growing --continue-after 768` |
| F261 | `--phase 65k --updates 305 --at-update 19 --at-update 38 --at-update 76 --at-update 153 --long-weight 16 --wandb-mode offline --accelerator GB200 --direct-from-4k --attention growing --resume-control` |
| F262 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline` |
| F263 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --direct-from-4k --attention anchored` |
| F264 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --data-seed 65537` |
| F265 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --data-seed 65538` |
| F266 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 32 --wandb-mode offline --direct-from-4k --attention growing` |
| F267 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --data-seed 169` |
| F268 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --data-seed 169 --attention growing` |
| F269 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --direct-from-4k --attention growing` |
| F270 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 8 --wandb-mode offline --direct-from-4k --attention growing` |
| F271 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 8 --wandb-mode offline --direct-from-4k --attention growing --data-seed 65537` |
| F272 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 8 --wandb-mode offline --direct-from-4k --attention growing --data-seed 65538` |
| F273 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 1 --wandb-mode offline --continue-after 128` |
| F274 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 16 --wandb-mode offline --continue-after 128 --attention growing` |
| F275 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 4 --wandb-mode offline --continue-after 128` |
| F276 | `--phase 65k --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --long-weight 4 --wandb-mode offline --continue-after 128 --attention growing` |
| F277 | `--phase 65k --updates 4096 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --at-update 768 --at-update 1024 --at-update 1466 --at-update 1536 --at-update 1594 --at-update 1850 --at-update 2048 --at-update 2176 --at-update 2304 --at-update 2362 --at-update 2560 --at-update 3072 --at-update 3386 --at-update 3584 --long-weight 16 --wandb-mode offline --accelerator GB200 --direct-from-4k --attention growing --continue-after 2048` |
| F278 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --expand-global-kv --continue-after 128` |
| F279 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024` |
| F280 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024 --attention growing` |
| F281 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 1 1 --attention growing` |
| F282 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 2 1 --attention growing` |
| F283 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 2 1 --step-diagnostic --attention growing` |
| F284 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --accelerator GB200 --mesh 2 1 --step-diagnostic --attention growing --gram-product dense` |
| F285 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --from-16k 4 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --attention growing` |
| F286 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --mesh 4 2 --attention growing` |
| F287 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --mesh 4 4` |
| F288 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --wandb-mode offline --mesh 4 4 --attention growing` |
| F289 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024` |
| F290 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --accelerator GB200 --from-16k 4 2048 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 256 --from-16k-at-update 512 --from-16k-at-update 1024 --attention growing` |
| F291 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --from-16k 4 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128` |
| F292 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --mesh 4 4` |
| F293 | `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 4 --wandb-mode offline --mesh 4 4 --attention growing` |
| F294 | `--phase 65k --updates 534 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --continue-after 384` |
| F295 | `--phase 65k --updates 534 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --attention growing --continue-after 128 --continue-after 384` |
| F296 | `--phase 65k --updates 534 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --attention growing --continue-after 128 --continue-after 384` |
| F297 | `--phase 65k --updates 534 --at-update 8 --at-update 32 --at-update 64 --at-update 256 --at-update 512 --long-weight 4 --wandb-mode offline --continue-after 128 --continue-after 384` |
| F298 | `--phase 65k --updates 6144 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --at-update 768 --at-update 1024 --at-update 1466 --at-update 1536 --at-update 1594 --at-update 1850 --at-update 2048 --at-update 2176 --at-update 2304 --at-update 2362 --at-update 2560 --at-update 3072 --at-update 3386 --at-update 3584 --at-update 4096 --at-update 4352 --at-update 4608 --at-update 4864 --at-update 5120 --at-update 5376 --at-update 5632 --at-update 5888 --long-weight 16 --wandb-mode offline --accelerator GB200 --direct-from-4k --attention growing --continue-after 2048 --continue-after 4096` |
| F299 | `--phase 65k --updates 640 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --from-16k 4 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-restore-update 128 --attention growing` |
| F300 | `--phase 65k --updates 768 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --mesh 4 4 --direct-from-4k --attention growing --data-seed 65537` |
| F301 | `--phase 65k --updates 768 --at-update 128 --at-update 256 --at-update 512 --long-weight 16 --wandb-mode offline --mesh 4 4 --direct-from-4k --attention growing --data-seed 65538` |
| F302 | `--phase 65k --updates 768 --at-update 128 --at-update 256 --at-update 512 --long-weight 8 --wandb-mode offline --mesh 4 4 --direct-from-4k --attention growing --data-seed 65537` |
| F303 | `--phase 65k --updates 768 --at-update 128 --at-update 256 --at-update 512 --long-weight 8 --wandb-mode offline --mesh 4 4 --direct-from-4k --attention growing --data-seed 65538` |
| F304 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing` |
| F305 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --cooldown 128 32 .0155 --cool-to-update 256` |
| F306 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --cooldown 512 64 .0155` |
| F307 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --cooldown 64 16 .0155 --cool-to-update 128` |
| F308 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --curriculum long-first 128 256` |
| F309 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --curriculum short-first 128 256` |
| F310 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --mesh 4 4 --direct-from-4k --attention growing` |
| F311 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 16 --wandb-mode offline --mesh 4 4 --direct-from-4k --attention growing --cooldown 512 64 .0155` |
| F312 | `--phase 65k --updates 768 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 384 --at-update 512 --long-weight 4 --wandb-mode offline --direct-from-4k` |
| F313 | `--phase 65k --updates 82 --at-update 10 --at-update 20 --at-update 41 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --from-direct-262k 32 --mesh 4 4` |
| F314 | `--phase 65k --updates 83 --at-update 10 --at-update 21 --at-update 42 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --from-direct-262k 32` |
| F315 | `--phase 65k --updates 85 --at-update 11 --at-update 21 --at-update 42 --long-weight 16 --wandb-mode offline --direct-from-4k --attention growing --from-direct-262k 32` |
| F316 | `--qk 1.3 --log-scale 4608 .2 1` |
| F317 | `--qk 1.3 --log-scale 4608 .20 1` |
| F318 | `--qk 1.3 --log-scale 4608 .20 1 --conditions 4k 16k --batch-tokens 32768` |
| F319 | `--qk 1.3 --log-scale 4608 .20 1 --sources book code agent` |
| F320 | `--qk 1.3 --log-scale 4608 .20 1 --token-losses` |
| F321 | `--qk 1.3 --log-scale 4608 0.17105210486051683 1 --sources book --conditions 4k 16k full --batch-tokens 16384` |
| F322 | `--qk 1.3 --log-scale 4608 0.17105210486051683 1 --sources code --conditions 4k 16k full --batch-tokens 16384` |
| F323 | `--qk 1.30 --log-scale 1536 0.105 1 --batch-tokens 32768` |
| F324 | `--qk 1.30 --log-scale 4608 .20 1` |
| F325 | `--qk 1.38 --log-scale 4608 0.14 1 --batch-tokens 32768` |
| F326 | `--qk 1.48` |
| F327 | `--qk 1.48 --batch-tokens 32768` |
| F328 | `--qk 1.48 --log-scale 16384 .2 1 --sources book code lookup mrcr` |
| F329 | `--qk 1.48 --log-scale 16384 .20 1` |
| F330 | `--qk 1.48 --log-scale 16384 .20 1 --batch-tokens 16384 --sources book --conditions swapped` |
| F331 | `--qk 1.48 --log-scale 16384 .20 1 --batch-tokens 16384 --sources book --conditions swapped --length-matched-swap` |
| F332 | `--qk 1.48 --log-scale 16384 .20 1 --batch-tokens 16384 --sources code --conditions swapped` |
| F333 | `--qk 1.48 --log-scale 16384 .20 1 --batch-tokens 16384 --sources code --conditions swapped --length-matched-swap` |
| F334 | `--qk 1.48 --log-scale 16384 .20 1 --conditions 4k 16k 65k --batch-tokens 32768` |
| F335 | `--qk 1.48 --log-scale 16384 .20 1 --conditions swapped --sources book code` |
| F336 | `--qk 1.48 --log-scale 16384 .20 1 --queries 512` |
| F337 | `--qk 1.48 --log-scale 16384 .20 1 --recent-beta -0.125` |
| F338 | `--qk 1.48 --log-scale 16384 .20 1 --recent-beta 0.125` |
| F339 | `--qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F340 | `--qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F341 | `--qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions swapped --length-matched-swap` |
| F342 | `--qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --history-guard 0 --similarity-scale 16 --token-losses --conditions 4k 16k 32k 64k 128k full` |
| F343 | `--qk 1.48 --log-scale 16384 .20 1 --sources book --conditions 4k 16k full --batch-tokens 16384` |
| F344 | `--qk 1.48 --log-scale 16384 .20 1 --sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F345 | `--qk 1.48 --log-scale 16384 .20 1 --sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F346 | `--qk 1.48 --log-scale 16384 .20 1 --sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 64k full` |
| F347 | `--qk 1.48 --log-scale 16384 .20 1 --sources book agent --conditions 4k 16k 32k full --token-losses` |
| F348 | `--qk 1.48 --log-scale 16384 .20 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --similarity-scale 16 --token-losses` |
| F349 | `--qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F350 | `--qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions swapped --length-matched-swap` |
| F351 | `--qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --history-guard 0 --similarity-scale 16 --token-losses --conditions 4k 16k 32k 64k 128k full` |
| F352 | `--qk 1.48 --log-scale 16384 .20 1 --sources code --conditions 4k 16k 32k full --token-losses` |
| F353 | `--qk 1.48 --log-scale 16384 .20 1 --sources code --conditions 4k 16k full --batch-tokens 16384` |
| F354 | `--qk 1.48 --log-scale 16384 .20 1 --sources code --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F355 | `--qk 1.48 --log-scale 16384 .20 1 --sources code --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F356 | `--qk 1.48 --log-scale 16384 .20 1 --tail-slope 0` |
| F357 | `--qk 1.48 --log-scale 16384 .20 1 --tail-slope 0.1` |
| F358 | `--qk 1.48 --log-scale 16384 .20 1 --tail-slope 0.3` |
| F359 | `--qk 1.48 --log-scale 5632 .113 1` |
| F360 | `--qk 1.48 --log-scale 5632 .113 1 --conditions 4k 16k 65k --batch-tokens 32768` |
| F361 | `--qk 1.48 --log-scale 5632 .113 1 --conditions 4k full --sources book code --per-source 8 --batch-tokens 16384 --history-guard 0 --similarity-scale 16 --arm blend_0125 --repeats 3` |
| F362 | `--qk 1.48 --log-scale 5632 .113 1 --conditions swapped --sources book` |
| F363 | `--qk 1.48 --log-scale 5632 .113 1 --conditions swapped --sources book code` |
| F364 | `--qk 1.48 --log-scale 5632 .113 1 --conditions swapped --sources code` |
| F365 | `--qk 1.48 --log-scale 5632 .113 1 --continuous-cache --sources book code --conditions 4k 16k full` |
| F366 | `--qk 1.48 --log-scale 5632 .113 1 --sources agent` |
| F367 | `--qk 1.48 --log-scale 5632 .113 1 --sources agent --conditions 4k 16k 32k full` |
| F368 | `--qk 1.48 --log-scale 5632 .113 1 --sources book` |
| F369 | `--qk 1.48 --log-scale 5632 .113 1 --sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F370 | `--qk 1.48 --log-scale 5632 .113 1 --sources book agent` |
| F371 | `--qk 1.48 --log-scale 5632 .113 1 --sources book agent --conditions 4k 16k 32k full --history-guard 0 --token-losses` |
| F372 | `--qk 1.48 --log-scale 5632 .113 1 --sources book agent --conditions 4k 16k 32k full --history-guard 0 --token-losses --batch-tokens 16384 --coefficient .125` |
| F373 | `--qk 1.48 --log-scale 5632 .113 1 --sources book agent --conditions 4k 16k 32k full --history-guard 0 --token-losses --batch-tokens 16384 --coefficient .25` |
| F374 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code` |
| F375 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full` |
| F376 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0` |
| F377 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --similarity-scale 16 --token-losses --entropy-coefficient .25` |
| F378 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses` |
| F379 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses --batch-tokens 16384 --coefficient .125` |
| F380 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses --batch-tokens 16384 --coefficient .25` |
| F381 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses --rate 0 --sampling spread` |
| F382 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses --rate 0.001 --sampling recent` |
| F383 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses --rate 0.001 --sampling spread` |
| F384 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses --rate 0.004 --sampling recent` |
| F385 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses --rate 0.004 --sampling spread` |
| F386 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses --rate 0.016 --sampling spread` |
| F387 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 16384` |
| F388 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --history-guard 4096` |
| F389 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --similarity-scale 32` |
| F390 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions 4k 16k 32k full --similarity-scale 8` |
| F391 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code --conditions full --history-guard 0` |
| F392 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr` |
| F393 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --depth-ramp -.08` |
| F394 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --depth-ramp .08` |
| F395 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-h-a-0.npz` |
| F396 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-h-a-128.npz` |
| F397 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-h-a-32.npz` |
| F398 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-h-a-512.npz` |
| F399 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-l-a-128.npz` |
| F400 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-l-a-32.npz` |
| F401 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-l-a-512.npz` |
| F402 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-s-a-0.npz` |
| F403 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-s-a-128.npz` |
| F404 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-s-a-32.npz` |
| F405 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --query-adapter cg169-qa-fit-d768-s-a-512.npz` |
| F406 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --uniform-ramp -.08` |
| F407 | `--qk 1.48 --log-scale 5632 .113 1 --sources book code lookup mrcr --uniform-ramp .08` |
| F408 | `--qk 1.48 --log-scale 5632 .113 1 --sources code` |
| F409 | `--qk 1.48 --log-scale 5632 .113 1 --sources code --conditions 4k 16k 32k full --history-guard 0 --token-losses` |
| F410 | `--qk 1.48 --log-scale 5632 .113 1 --sources code --conditions 4k 16k 32k full --history-guard 0 --token-losses --batch-tokens 16384 --coefficient .125` |
| F411 | `--qk 1.48 --log-scale 5632 .113 1 --sources code --conditions 4k 16k 32k full --history-guard 0 --token-losses --batch-tokens 16384 --coefficient .25` |
| F412 | `--qk 1.48 --log-scale 5632 .113 1 --sources code --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F413 | `--qk 1.48 --log-scale 5632 .113 1 --token-losses --sources book code lookup mrcr` |
| F414 | `--qk 1.48 --log-scale 8192 0.14 1 --batch-tokens 32768` |
| F415 | `--qk 1.66 --log-scale 32768 .10 1` |
| F416 | `--qk 1.66 --log-scale 32768 0.2025 1 --sources book code lookup mrcr` |
| F417 | `--qk 1.66 --log-scale 65536 .1 2` |
| F418 | `--qk 1.66 --log-scale 65536 .20 1` |
| F419 | `--queries 512` |
| F420 | `--rate .003 --save 0 1 --smoke` |
| F421 | `--rate .003 --save 0 32 128 512` |
| F422 | `--rate .01 --save 0 32 128 512` |
| F423 | `--seed 170 --rows 512` |
| F424 | `--seed 171 --rows 2048` |
| F425 | `--sources agent` |
| F426 | `--sources agent --conditions 4k 16k 32k full` |
| F427 | `--sources book --batch-tokens 16384 --token-losses` |
| F428 | `--sources book --conditions 4k 16k 32k 64k 128k full --token-losses` |
| F429 | `--sources book --conditions 4k 16k 32k full --token-losses` |
| F430 | `--sources book --conditions swapped` |
| F431 | `--sources book --conditions swapped --length-matched-swap` |
| F432 | `--sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F433 | `--sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 64k full` |
| F434 | `--sources book --token-losses` |
| F435 | `--sources book agent` |
| F436 | `--sources book agent --conditions 4k 16k 32k full --history-guard 0 --token-losses` |
| F437 | `--sources book agent --conditions 4k 16k 32k full --token-losses` |
| F438 | `--sources book code --conditions 4k 16k 32k full` |
| F439 | `--sources book code --conditions 4k 16k 32k full --history-guard 0` |
| F440 | `--sources book code --conditions 4k 16k 32k full --history-guard 0 --similarity-scale 16 --token-losses` |
| F441 | `--sources book code --conditions 4k 16k 32k full --history-guard 0 --token-losses` |
| F442 | `--sources book code --conditions 4k 16k full --per-source 1 --qk 1.48 --log-scale 16384 .20 1 --token-losses` |
| F443 | `--sources book code --conditions 4k 16k full --per-source 1 --qk 1.48 --log-scale 16384 .20 1 --token-losses --global-kv clone` |
| F444 | `--sources book code --token-losses` |
| F445 | `--sources book code agent` |
| F446 | `--sources book code lookup mrcr` |
| F447 | `--sources book code lookup mrcr --log-scale 16384 0.2 1` |
| F448 | `--sources book code lookup mrcr --qk 1.3 --log-scale 4608 0.17105210486051683 1 --token-losses` |
| F449 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .2 1` |
| F450 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1` |
| F451 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1 --token-losses` |
| F452 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1 --token-losses --global-kv expanded` |
| F453 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1 --token-losses --query-gate-scale -0.1` |
| F454 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1 --token-losses --query-gate-scale 0.1` |
| F455 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1 --token-losses --recent-beta -0.125` |
| F456 | `--sources book code lookup mrcr --qk 1.48 --log-scale 16384 .20 1 --token-losses --recent-beta 0.125` |
| F457 | `--sources book code lookup mrcr --qk 1.48 --log-scale 5632 .113 1` |
| F458 | `--sources book code lookup mrcr --qk 1.48 --log-scale 5632 .113 1 --token-losses` |
| F459 | `--sources book code lookup mrcr --token-losses` |
| F460 | `--sources code --batch-tokens 16384 --token-losses` |
| F461 | `--sources code --conditions 4k 16k 32k 64k 128k full --token-losses` |
| F462 | `--sources code --conditions 4k 16k 32k full --history-guard 0 --token-losses` |
| F463 | `--sources code --conditions 4k 16k 32k full --token-losses` |
| F464 | `--sources code --conditions swapped` |
| F465 | `--sources code --conditions swapped --length-matched-swap` |
| F466 | `--sources code --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F467 | `--steps 11452 11484 11548 11676 --qk 1.48 --log-scale 16384 .20 1 --sources book --conditions 4k 16k full --batch-tokens 16384` |
| F468 | `--steps 11452 11484 11548 11676 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F469 | `--steps 11452 11484 11548 11676 --qk 1.48 --log-scale 16384 .20 1 --sources code --conditions 4k 16k full --batch-tokens 16384` |
| F470 | `--steps 11676 11804 11932 12188 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F471 | `--steps 11681 11686 11697 11705 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F472 | `--steps 11681 11686 11697 11705 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions swapped --length-matched-swap` |
| F473 | `--steps 11681 11686 11697 11705 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F474 | `--steps 11681 11686 11697 11705 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions swapped --length-matched-swap` |
| F475 | `--steps 11681 11686 11697 11718 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F476 | `--steps 11681 11686 11697 11718 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F477 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F478 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F479 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 0.5 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F480 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F481 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F482 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F483 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --anchor matched --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F484 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --anchor matched --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F485 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --anchor matched --strength 0.5 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F486 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F487 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F488 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F489 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F490 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --strength 1.25 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F491 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --strength 1.25 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F492 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --strength 1.25 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F493 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --strength 1.5 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F494 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --strength 1.5 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F495 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --strength 1.5 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F496 | `--steps 11684 11692 11708 11740 --qk 1.48 --log-scale 16384 .20 1 --strength 2 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F497 | `--steps 11684 11692 11708 11791 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F498 | `--steps 11684 11692 11708 11791 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F499 | `--steps 11684 11692 11708 11791 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F500 | `--steps 11692 11708 11740 11771 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F501 | `--steps 11692 11708 11740 11771 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F502 | `--steps 11697 11718 11759 11791 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F503 | `--steps 11697 11718 11759 11791 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F504 | `--steps 11697 11718 11759 11791 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F505 | `--steps 11697 11718 11759 11842 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F506 | `--steps 11697 11718 11759 11842 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F507 | `--steps 11697 11718 11759 11842 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F508 | `--steps 11718 11729 11750 11791 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F509 | `--steps 11718 11729 11750 11791 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F510 | `--steps 11718 11729 11750 11791 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F511 | `--steps 11763 11767 11775 11791 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F512 | `--steps 11763 11767 11775 11791 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F513 | `--steps 11763 11767 11775 11791 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F514 | `--steps 223860 224174 224372 224884 --qk 1.48 --log-scale 16384 .20 1 --sources book --conditions 4k 16k full --batch-tokens 16384` |
| F515 | `--steps 223860 224174 224372 224884 --qk 1.48 --log-scale 16384 .20 1 --sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F516 | `--steps 223860 224174 224372 224884 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F517 | `--steps 223860 224174 224372 224884 --qk 1.48 --log-scale 16384 .20 1 --sources code --conditions 4k 16k full --batch-tokens 16384` |
| F518 | `--steps 223860 224174 224372 224884 --qk 1.48 --log-scale 16384 .20 1 --sources code --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F519 | `--steps 224892 224900 224916 224948 --qk 1.48 --log-scale 16384 .20 1` |
| F520 | `--steps 224892 224900 224916 224948 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F521 | `--steps 224892 224900 224916 224948 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F522 | `--steps 224892 224900 224916 224948 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --history-guard 0 --similarity-scale 16 --token-losses --conditions 4k 16k 32k 64k 128k full` |
| F523 | `--steps 224892 224900 224916 224948 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F524 | `--steps 224892 224900 224916 224948 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --history-guard 0 --similarity-scale 16 --token-losses --conditions 4k 16k 32k 64k 128k full` |
| F525 | `--steps 224900 224916 224948 225012 --qk 1.48 --log-scale 16384 .20 1` |
| F526 | `--steps 224900 224916 224948 225012 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F527 | `--steps 224900 224916 224948 225012 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --history-guard 0 --similarity-scale 16 --token-losses --conditions 4k 16k 32k 64k 128k full` |
| F528 | `--steps 224900 224916 224948 225012 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --history-guard 0 --similarity-scale 16 --token-losses --conditions 4k 16k 32k 64k 128k full` |
| F529 | `--steps 224903 224922 224960 225037 --qk 1.48 --log-scale 16384 .20 1` |
| F530 | `--steps 224903 224922 224960 225037 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F531 | `--steps 224903 224922 224960 225037 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F532 | `--steps 224903 224922 224960 225037 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F533 | `--steps 224922 224960 225037 225189 --qk 1.48 --log-scale 16384 .20 1` |
| F534 | `--steps 224922 224960 225037 225189 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F535 | `--steps 224922 224960 225037 225189 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F536 | `--steps 224922 224960 225037 225189 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F537 | `--steps 225140 225396 225652 225908 --qk 1.48 --log-scale 16384 .20 1` |
| F538 | `--steps 225140 225396 225652 225908 --qk 1.48 --log-scale 16384 .20 1 --sources book --conditions 4k 16k full --batch-tokens 16384` |
| F539 | `--steps 225140 225396 225652 225908 --qk 1.48 --log-scale 16384 .20 1 --sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F540 | `--steps 225140 225396 225652 225908 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F541 | `--steps 225140 225396 225652 225908 --qk 1.48 --log-scale 16384 .20 1 --sources code --conditions 4k 16k full --batch-tokens 16384` |
| F542 | `--steps 225140 225396 225652 225908 --qk 1.48 --log-scale 16384 .20 1 --sources code --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F543 | `--steps 226164 226420 226676 226932 --qk 1.48 --log-scale 16384 .20 1` |
| F544 | `--steps 226164 226420 226676 226932 --qk 1.48 --log-scale 16384 .20 1 --sources book --conditions 4k 16k full --batch-tokens 16384` |
| F545 | `--steps 226164 226420 226676 226932 --qk 1.48 --log-scale 16384 .20 1 --sources book --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F546 | `--steps 226164 226420 226676 226932 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F547 | `--steps 226164 226420 226676 226932 --qk 1.48 --log-scale 16384 .20 1 --sources code --conditions 4k 16k full --batch-tokens 16384` |
| F548 | `--steps 226164 226420 226676 226932 --qk 1.48 --log-scale 16384 .20 1 --sources code --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384 --conditions 4k 16k 32k full` |
| F549 | `--steps 30808 30936 31064 31320 --qk 1.48 --log-scale 16384 .20 1 --sources book --conditions 4k 16k full --batch-tokens 16384` |
| F550 | `--steps 30808 30936 31064 31320 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F551 | `--steps 30808 30936 31064 31320 --qk 1.48 --log-scale 16384 .20 1 --sources code --conditions 4k 16k full --batch-tokens 16384` |
| F552 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F553 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F554 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 0.5 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F555 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F556 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F557 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F558 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --anchor matched --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F559 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --anchor matched --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F560 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --anchor matched --strength 0.5 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F561 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F562 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F563 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F564 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --strength 1.25 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F565 | `--steps 31072 31080 31096 31128 --qk 1.48 --log-scale 16384 .20 1 --strength 1.25 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F566 | `--steps 31072 31080 31096 31181 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F567 | `--steps 31072 31080 31096 31181 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F568 | `--steps 31072 31080 31096 31181 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F569 | `--steps 31079 31093 31122 31144 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F570 | `--steps 31079 31093 31122 31144 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions swapped --length-matched-swap` |
| F571 | `--steps 31079 31093 31122 31144 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F572 | `--steps 31079 31093 31122 31144 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions swapped --length-matched-swap` |
| F573 | `--steps 31079 31093 31122 31181 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F574 | `--steps 31079 31093 31122 31181 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F575 | `--steps 31085 31106 31149 31181 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F576 | `--steps 31085 31106 31149 31181 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F577 | `--steps 31085 31106 31149 31181 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F578 | `--steps 31085 31106 31149 31234 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F579 | `--steps 31085 31106 31149 31234 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F580 | `--steps 31085 31106 31149 31234 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F581 | `--steps 31096 31128 31192 31318 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F582 | `--steps 31096 31128 31192 31318 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F583 | `--steps 31096 31128 31192 31318 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F584 | `--steps 31107 31117 31138 31181 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F585 | `--steps 31107 31117 31138 31181 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F586 | `--steps 31107 31117 31138 31181 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F587 | `--steps 31153 31157 31165 31181 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F588 | `--steps 31153 31157 31165 31181 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F589 | `--steps 31153 31157 31165 31181 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F590 | `--steps 91023 91151 91279 91535 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F591 | `--steps 92047 92303 92559 92815 --qk 1.48 --log-scale 16384 .20 1 --sources book --conditions 4k 16k full --batch-tokens 16384` |
| F592 | `--steps 92047 92303 92559 92815 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F593 | `--steps 92047 92303 92559 92815 --qk 1.48 --log-scale 16384 .20 1 --sources code --conditions 4k 16k full --batch-tokens 16384` |
| F594 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1` |
| F595 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 0.5` |
| F596 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 0.5 --batch-tokens 16384 --sources book --conditions swapped` |
| F597 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 0.5 --batch-tokens 16384 --sources book --conditions swapped --length-matched-swap` |
| F598 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 0.5 --batch-tokens 16384 --sources code --conditions swapped` |
| F599 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 0.5 --batch-tokens 16384 --sources code --conditions swapped --length-matched-swap` |
| F600 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F601 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F602 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 0.5 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F603 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F604 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F605 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --anchor cut --strength 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F606 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --anchor matched --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F607 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --anchor matched --strength 0.5 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F608 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --anchor matched --strength 0.5 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F609 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --batch-tokens 16384 --sources book --conditions swapped` |
| F610 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --batch-tokens 16384 --sources book --conditions swapped --length-matched-swap` |
| F611 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --batch-tokens 16384 --sources code --conditions swapped` |
| F612 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --batch-tokens 16384 --sources code --conditions swapped --length-matched-swap` |
| F613 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F614 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F615 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F616 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --strength 1.25 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F617 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --strength 1.25 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F618 | `--steps 92439 92447 92463 92495 --qk 1.48 --log-scale 16384 .20 1 --strength 1.25 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F619 | `--steps 92439 92447 92463 92545 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F620 | `--steps 92439 92447 92463 92545 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F621 | `--steps 92439 92447 92463 92545 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F622 | `--steps 92447 92463 92495 92559 --qk 1.48 --log-scale 16384 .20 1` |
| F623 | `--steps 92447 92463 92495 92559 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F624 | `--steps 92447 92463 92495 92559 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F625 | `--steps 92447 92463 92495 92559 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F626 | `--steps 92451 92472 92513 92545 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F627 | `--steps 92451 92472 92513 92545 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F628 | `--steps 92451 92472 92513 92545 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F629 | `--steps 92451 92472 92513 92595 --qk 1.48 --log-scale 16384 .20 1` |
| F630 | `--steps 92451 92472 92513 92595 --qk 1.48 --log-scale 16384 .20 1 --batch-tokens 16384 --sources book --conditions swapped` |
| F631 | `--steps 92451 92472 92513 92595 --qk 1.48 --log-scale 16384 .20 1 --batch-tokens 16384 --sources book --conditions swapped --length-matched-swap` |
| F632 | `--steps 92451 92472 92513 92595 --qk 1.48 --log-scale 16384 .20 1 --batch-tokens 16384 --sources code --conditions swapped` |
| F633 | `--steps 92451 92472 92513 92595 --qk 1.48 --log-scale 16384 .20 1 --batch-tokens 16384 --sources code --conditions swapped --length-matched-swap` |
| F634 | `--steps 92451 92472 92513 92595 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F635 | `--steps 92451 92472 92513 92595 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F636 | `--steps 92451 92472 92513 92595 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F637 | `--steps 92472 92513 92595 92659 --qk 1.48 --log-scale 16384 .20 1` |
| F638 | `--steps 92472 92513 92595 92659 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F639 | `--steps 92472 92513 92595 92659 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F640 | `--steps 92472 92513 92595 92659 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions swapped --length-matched-swap` |
| F641 | `--steps 92472 92513 92595 92659 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F642 | `--steps 92472 92513 92595 92659 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions swapped --length-matched-swap` |
| F643 | `--steps 92472 92513 92595 92758 --qk 1.48 --log-scale 16384 .20 1` |
| F644 | `--steps 92472 92513 92595 92758 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F645 | `--steps 92472 92513 92595 92758 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F646 | `--steps 92472 92513 92595 92758 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F647 | `--steps 92473 92483 92504 92545 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F648 | `--steps 92473 92483 92504 92545 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F649 | `--steps 92473 92483 92504 92545 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F650 | `--steps 92517 92521 92529 92545 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F651 | `--steps 92517 92521 92529 92545 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F652 | `--steps 92517 92521 92529 92545 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F653 | `--steps 92559 92687 92943 93185 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F654 | `--steps 92559 92687 92943 93185 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F655 | `--steps 92559 92687 92943 93185 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F656 | `--steps 92559 92815 93071 93327 --qk 1.48 --log-scale 16384 .20 1 --sources book --conditions 4k 16k full --batch-tokens 16384` |
| F657 | `--steps 92559 92815 93071 93327 --qk 1.48 --log-scale 16384 .20 1 --sources book code lookup mrcr --token-losses` |
| F658 | `--steps 92559 92815 93071 93327 --qk 1.48 --log-scale 16384 .20 1 --sources code --conditions 4k 16k full --batch-tokens 16384` |
| F659 | `--steps 92603 92611 92627 92659 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F660 | `--steps 92603 92611 92627 92659 --qk 1.48 --log-scale 16384 .20 1 --sources book --batch-tokens 16384 --conditions 4k 64k full` |
| F661 | `--steps 92603 92611 92627 92659 --qk 1.48 --log-scale 16384 .20 1 --sources code --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full` |
| F662 | `--token-losses` |
| F663 | `--token-losses --conditions 4k full --sources book code agent` |
| F664 | `--token-losses --conditions 4k full --sources book code agent --batch-tokens 32768` |
| F665 | `--updates 128 --intact-plan slots-d768-u128-a.npz e865366848e0521e2c86aa969a37344c69c9d38b0006a47cd81f3c7242c36b53 --intact-source natural-s171-2048-b.npz b75b3a286f41ff743b01eb3da84944a8ade431617c70041fa41fccb8761b9834` |
| F666 | `--updates 128 --long-weight 4 --long-pool-min 262144` |
| F667 | `--updates 128 --max-pairs 1024` |
| F668 | `--updates 256 --at-update 32 --at-update 128` |
| F669 | `--wandb-mode offline --mesh 4 4 --phase 65k --direct-from-4k --long-weight 16 --attention growing --resume-control --at-update 20 --at-update 41 --at-update 82 --at-update 164 --updates 327` |
| F670 | `--wandb-mode offline --phase 262k --long-weight 16 --attention inherit --from-fractional-65k --updates 22` |
| F671 | `--wandb-mode offline --phase 262k --long-weight 16 --attention inherit --from-fractional-65k --updates 22 --history chunks65k` |
| F672 | `--wandb-mode offline --phase 262k --long-weight 16 --attention inherit --from-fractional-65k --updates 8` |
| F673 | `--wandb-mode offline --phase 262k --long-weight 16 --attention inherit --from-fractional-65k --updates 8 --history chunks65k` |
| F674 | `--wandb-mode offline --phase 65k --direct-from-4k --long-weight 16 --attention growing --resume-control --at-update 15 --at-update 29 --at-update 58 --updates 117` |
| F675 | `--wandb-mode offline --phase 65k --direct-from-4k --long-weight 16 --attention growing --resume-control --at-update 21 --at-update 42 --at-update 83 --updates 166` |
| F676 | `--wandb-mode offline --phase 65k --direct-from-4k --long-weight 16 --attention growing --resume-control --at-update 21 --at-update 42 --at-update 85 --updates 170` |
| F677 | `--wandb-mode offline --phase 65k --direct-from-4k --long-weight 16 --attention growing --resume-control --at-update 5 --at-update 10 --at-update 21 --updates 42` |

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
| K70 | `cg169-d1536-262k-x16-64-matched65u64-inherit-chunks65k-4a5d4981` |
| K71 | `cg169-d1536-262k-x16-754-direct65-inherit-18aeecf6` |
| K72 | `cg169-d1536-262k-x16-754-growing-8b776e41` |
| K73 | `cg169-d1536-262k-x4-754-6d8e74c6` |
| K74 | `cg169-d1536-65k-x16-1024-n4cp1-from128-4e41a03b` |
| K75 | `cg169-d1536-65k-x16-128-n4cp1-bf01be3f` |
| K76 | `cg169-d1536-65k-x16-1991-direct4k-growing-n4cp4-matched-from1664-36cfc5ce` |
| K77 | `cg169-d1536-65k-x16-2560-direct4k-growing-n4cp4-from768-28e69004` |
| K78 | `cg169-d1536-65k-x16-512-growing-n4cp4-3939bd67` |
| K79 | `cg169-d1536-65k-x16-512-n4cp4-7ad5d3af` |
| K80 | `cg169-d1536-65k-x16-768-direct4k-growing-n4cp4-06371922` |
| K81 | `cg169-d1536-65k-x16-768-direct4k-growing-n4cp4-0ac666d2` |
| K82 | `cg169-d1536-65k-x16-768-direct4k-growing-n4cp4-cool64-from512-ba9e81e4` |
| K83 | `cg169-d1536-65k-x16-768-direct4k-growing-n4cp4-e92ea023` |
| K84 | `cg169-d1536-65k-x16-82-direct262u32-growing-n4cp4-d11a3f89` |
| K85 | `cg169-d1536-65k-x32-1024-direct4k-growing-n4cp4-30edcb34` |
| K86 | `cg169-d1536-65k-x4-1024-direct4k-growing-n4cp4-286a4a74` |
| K87 | `cg169-d1536-65k-x4-1024-n4cp1-from128-21875b89` |
| K88 | `cg169-d1536-65k-x4-128-n4cp1-4cd795a8` |
| K89 | `cg169-d1536-65k-x4-512-growing-n4cp4-6c1067e3` |
| K90 | `cg169-d1536-65k-x4-512-n4cp4-3b448820` |
| K91 | `cg169-d1536-65k-x8-1024-direct4k-growing-n4cp4-6b7ba32f` |
| K92 | `cg169-d1536-65k-x8-768-direct4k-growing-n4cp4-611292e3` |
| K93 | `cg169-d1536-65k-x8-768-direct4k-growing-n4cp4-8bb8a118` |
| K94 | `cg169-d2048-16k-x1-256-gb200-4b5203ca` |
| K95 | `cg169-d2048-16k-x16-2048-growing-gb200-990270aa` |
| K96 | `cg169-d2048-16k-x16-256-gb200-e20d4b0d` |
| K97 | `cg169-d2048-16k-x4-2048-gb200-486cb765` |
| K98 | `cg169-d2048-262k-x16-128-direct65-inherit-chunks65k-gb200-d6eab949` |
| K99 | `cg169-d2048-262k-x16-128-direct65-inherit-gb200-c0005085` |
| K100 | `cg169-d2048-262k-x16-128-s224884-inherit-gb200-from32-74b57db0` |
| K101 | `cg169-d2048-262k-x16-256-s224884-inherit-lr0p25-gb200-b135d21a` |
| K102 | `cg169-d2048-262k-x16-32-s224884-growing-gb200-869f8c8e` |
| K103 | `cg169-d2048-262k-x16-32-s224884-inherit-gb200-e06c562e` |
| K104 | `cg169-d2048-262k-x4-32-s224884-gb200-cd10bd4f` |
| K105 | `cg169-d2048-65k-x16-2048-direct4k-growing-gb200-b696bd7f` |
| K106 | `cg169-d2048-65k-x16-2048-direct4k-growing-gb200-cool192-from1850-b7c950f1` |
| K107 | `cg169-d2048-65k-x16-2048-p2048-growing-gb200-from512-6cf90148` |
| K108 | `cg169-d2048-65k-x16-4096-direct4k-growing-gb200-from2048-8d8ebbf4` |
| K109 | `cg169-d2048-65k-x16-4401-direct4k-growing-gb200-matched-from4096-bc9ae541` |
| K110 | `cg169-d2048-65k-x16-512-p2048-gb200-13e81c70` |
| K111 | `cg169-d2048-65k-x16-512-p2048-growing-gb200-629d81bb` |
| K112 | `cg169-d2048-65k-x16-6144-direct4k-growing-gb200-from4096-d3b77102` |
| K113 | `cg169-d2048-65k-x4-128-p2048-lr0p31648-gb200-e1b29a07` |
| K114 | `cg169-d2048-65k-x4-2048-direct4k-growing-gb200-a8f693b2` |
| K115 | `cg169-d2048-65k-x4-2048-p2048-gb200-from512-76afebe7` |
| K116 | `cg169-d2048-65k-x4-512-p2048-gb200-3a5e25c1` |
| K117 | `cg169-d2048-65k-x4-512-p2048-growing-gb200-bfcdf408` |
| K118 | `cg169-d2048-65k-x8-2048-direct4k-growing-gb200-8008b133` |
| K119 | `cg169-d512-16k-x1-256-f6559370` |
| K120 | `cg169-d512-16k-x16-256-distant16-3da4ce0c` |
| K121 | `cg169-d512-16k-x16-256-distant4-81f5ab19` |
| K122 | `cg169-d512-16k-x16-256-f49dfb37` |
| K123 | `cg169-d512-16k-x16-256-growing-20bde503` |
| K124 | `cg169-d512-16k-x16-256-growing-54b8d883` |
| K125 | `cg169-d512-16k-x16-256-lr2-31bbe88a` |
| K126 | `cg169-d512-16k-x16-256-replay0p02-3697b212` |
| K127 | `cg169-d512-16k-x4-1153-from256-4824810c` |
| K128 | `cg169-d512-16k-x4-256-50ec29f7` |
| K129 | `cg169-d512-16k-x4-256-951ae02a` |
| K130 | `cg169-d512-16k-x4-256-growing-e2ea021b` |
| K131 | `cg169-d512-16k-x4-256-growing-e47430a8` |
| K132 | `cg169-d512-16k-x4-256-growing-lr0p75-aa6905db` |
| K133 | `cg169-d512-16k-x64-256-9bdbc3d5` |
| K134 | `cg169-d512-262k-x16-33-growing-73bb272f` |
| K135 | `cg169-d512-262k-x4-33-2ebd5969` |
| K136 | `cg169-d512-65k-x1-128-de778bdb` |
| K137 | `cg169-d512-65k-x16-128-0f9db6a4` |
| K138 | `cg169-d512-65k-x16-128-growing-98f75f67` |
| K139 | `cg169-d512-65k-x4-128-54fd1d59` |
| K140 | `cg169-d512-65k-x4-184-p1153-a5c2447e` |
| K141 | `cg169-d512-65k-x4-184-p1153-growing-ed0cdeae` |
| K142 | `cg169-d512-65k-x64-128-98bff48f` |
| K143 | `cg169-d768-16k-x1-256-f6559370` |
| K144 | `cg169-d768-16k-x16-256-f49dfb37` |
| K145 | `cg169-d768-16k-x16-256-growing-20bde503` |
| K146 | `cg169-d768-16k-x4-256-951ae02a` |
| K147 | `cg169-d768-16k-x4-256-growing-e47430a8` |
| K148 | `cg169-d768-262k-x16-32-matched65u32-inherit-3c4539a5` |
| K149 | `cg169-d768-262k-x16-64-direct65-inherit-chunks65k-9506cf60` |
| K150 | `cg169-d768-262k-x16-8-fraction65u8-inherit-bab1a6fd` |
| K151 | `cg169-d768-262k-x16-8-fraction65u8-inherit-chunks65k-eaa9a373` |
| K152 | `cg169-d768-262k-x16-95-direct65-inherit-f5196a23` |
| K153 | `cg169-d768-262k-x16-95-growing-0beff900` |
| K154 | `cg169-d768-262k-x4-95-73a1bcf6` |
| K155 | `cg169-d768-65k-x1-128-de778bdb` |
| K156 | `cg169-d768-65k-x1-384-from128-77837f35` |
| K157 | `cg169-d768-65k-x16-128-direct4k-growing-cap1p35-8116130b` |
| K158 | `cg169-d768-65k-x16-128-direct4k-growing-cap1p5-e0c21905` |
| K159 | `cg169-d768-65k-x16-128-direct4k-growing-choicerestricted-0780f186` |
| K160 | `cg169-d768-65k-x16-128-direct4k-growing-choiceunrestricted-e2edaee2` |
| K161 | `cg169-d768-65k-x16-128-direct4k-growing-cool16-from64-1f69d044` |
| K162 | `cg169-d768-65k-x16-128-direct4k-growing-distilladaptive-20e2160e` |
| K163 | `cg169-d768-65k-x16-128-direct4k-growing-distillce-cdd66793` |
| K164 | `cg169-d768-65k-x16-128-direct4k-growing-distillconstant-a2c14c33` |
| K165 | `cg169-d768-65k-x16-128-direct4k-growing-frozenqb-9a2b82ff` |
| K166 | `cg169-d768-65k-x16-128-direct4k-growing-gattn0p5-8491d2ae` |
| K167 | `cg169-d768-65k-x16-128-direct4k-growing-gattn2-d3246fa6` |
| K168 | `cg169-d768-65k-x16-128-direct4k-growing-gattn4-064fdf3e` |
| K169 | `cg169-d768-65k-x16-128-direct4k-growing-hgradaligned-c5306fcc` |
| K170 | `cg169-d768-65k-x16-128-direct4k-growing-hgradrotated-95db044c` |
| K171 | `cg169-d768-65k-x16-128-direct4k-growing-qgate0p1-96f01e9b` |
| K172 | `cg169-d768-65k-x16-128-direct4k-growing-qgatem0p1-8c36539e` |
| K173 | `cg169-d768-65k-x16-128-direct4k-growing-relabelswap-e688949b` |
| K174 | `cg169-d768-65k-x16-128-direct4k-growing-relabelweight-75a69cd1` |
| K175 | `cg169-d768-65k-x16-128-growing-98f75f67` |
| K176 | `cg169-d768-65k-x16-128-growing-intact-08130c98` |
| K177 | `cg169-d768-65k-x16-128-growing-natural-3f0d7bcc` |
| K178 | `cg169-d768-65k-x16-128-growing-row-9012cd0f` |
| K179 | `cg169-d768-65k-x16-256-direct4k-anchored-fff6175f` |
| K180 | `cg169-d768-65k-x16-256-direct4k-growing-5c9011ed` |
| K181 | `cg169-d768-65k-x16-256-direct4k-growing-7bdfe500` |
| K182 | `cg169-d768-65k-x16-256-direct4k-growing-adam0p25-1a63a3ba` |
| K183 | `cg169-d768-65k-x16-256-direct4k-growing-bank0p25-8091303d` |
| K184 | `cg169-d768-65k-x16-256-direct4k-growing-bank0p25-adam0p25-9bca3e0c` |
| K185 | `cg169-d768-65k-x16-256-direct4k-growing-gattn2-from128-7e564366` |
| K186 | `cg169-d768-65k-x16-256-direct4k-growing-gattn4-from128-675b5ed0` |
| K187 | `cg169-d768-65k-x16-256-direct4k-growing-long-first-from128-0cd9a842` |
| K188 | `cg169-d768-65k-x16-256-direct4k-growing-lr0p25-28c3d59c` |
| K189 | `cg169-d768-65k-x16-256-direct4k-growing-short-first-from128-2ce41459` |
| K190 | `cg169-d768-65k-x16-298-direct4k-growing-matched-from256-618769e6` |
| K191 | `cg169-d768-65k-x16-384-76c8b9cb` |
| K192 | `cg169-d768-65k-x16-384-growing-from128-adf862dd` |
| K193 | `cg169-d768-65k-x16-422-direct4k-growing-matched-from256-4b70e260` |
| K194 | `cg169-d768-65k-x16-512-p256-growing-069beaa2` |
| K195 | `cg169-d768-65k-x16-534-from384-6a03547f` |
| K196 | `cg169-d768-65k-x16-534-growing-from384-4186e0ed` |
| K197 | `cg169-d768-65k-x16-640-p128-growing-f819934c` |
| K198 | `cg169-d768-65k-x16-768-direct4k-growing-cool64-from512-177bf895` |
| K199 | `cg169-d768-65k-x16-768-direct4k-growing-f72c2318` |
| K200 | `cg169-d768-65k-x16-83-direct262u32-growing-622265fb` |
| K201 | `cg169-d768-65k-x32-256-direct4k-growing-fc77569f` |
| K202 | `cg169-d768-65k-x4-128-54fd1d59` |
| K203 | `cg169-d768-65k-x4-128-early-8e15024e` |
| K204 | `cg169-d768-65k-x4-128-growing-d1f511ff` |
| K205 | `cg169-d768-65k-x4-128-growing-pool262144-16679cbc` |
| K206 | `cg169-d768-65k-x4-128-growing-prefix4-86555cc4` |
| K207 | `cg169-d768-65k-x4-128-growing-row-6c5eb72b` |
| K208 | `cg169-d768-65k-x4-128-growing-tail3-f2831894` |
| K209 | `cg169-d768-65k-x4-256-direct4k-growing-51b941fa` |
| K210 | `cg169-d768-65k-x4-384-bd2fc568` |
| K211 | `cg169-d768-65k-x4-384-from128-82189c0f` |
| K212 | `cg169-d768-65k-x4-384-growing-7e3fe02f` |
| K213 | `cg169-d768-65k-x4-384-growing-from128-5e1ee3ab` |
| K214 | `cg169-d768-65k-x4-512-p256-3971053a` |
| K215 | `cg169-d768-65k-x4-534-from384-91165031` |
| K216 | `cg169-d768-65k-x4-534-growing-from384-59d2cffa` |
| K217 | `cg169-d768-65k-x4-768-direct4k-ea09aa31` |
| K218 | `cg169-d768-65k-x8-256-direct4k-growing-56414960` |
| K219 | `cg169-d768-65k-x8-256-direct4k-growing-a67c0350` |
| K220 | `cg169-d768-65k-x8-256-direct4k-growing-d08783fd` |
| K221 | `mochiko-d1024-ctx4k` |

## Training attempts

| Job | Snapshot | Profile | Workers | Size | Flags | Artifact | State |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cg169-tr1024-16-x1-a | train2 | R06 | 4×8 H100, CP1 | d1024 | F121 | K01 | succeeded |
| cg169-tr1024-16-x16-a | train2 | R06 | 4×8 H100, CP1 | d1024 | F126 | K02 | succeeded |
| cg169-tr1024-16-x16-grow-a | train7 | R06 | 4×8 H100, CP1 | d1024 | F129 | K03 | succeeded |
| cg169-tr1024-16-x4-a | train7 | R06 | 4×8 H100, CP1 | d1024 | F135 | K04 | succeeded |
| cg169-tr1024-262-x16-direct65-chunks65k-to64-a | train55 | R06 | 2×8 H100, CP8 | d1024 | F157 | K10 | succeeded |
| cg169-tr1024-262-x16-direct65-inherit-focus-a | train70 | R06 | 2×8 H100, CP8 | d1024 | F163 | K12 | succeeded |
| cg169-tr1024-262-x16-direct65-inherit-half-a | train70 | R06 | 2×8 H100, CP8 | d1024 | F162 | K11 | succeeded |
| cg169-tr1024-262-x16-direct65-inherit-pool262144-a | train64 | R04 | 2×8 H100, CP8 | d1024 | F161 | K13 | succeeded |
| cg169-tr1024-262-x16-direct65-inherit-to254-a | train53 | R06 | 2×8 H100, CP8 | d1024 | F145 | K07 | succeeded |
| cg169-tr1024-262-x16-fraction65u22-inherit-a | train75 | R03 | 2×8 H100, CP8 | d1024 | F670 | K06 | succeeded |
| cg169-tr1024-262-x16-fraction65u22-inherit-cut-a | train78 | R03 | 2×8 H100, CP8 | d1024 | F671 | K05 | succeeded |
| cg169-tr1024-262-x16-grow-lr4-to64-a | train27 | R06 | 2×8 H100, CP8 | d1024 | F158 | K14 | succeeded |
| cg169-tr1024-262-x16-grow-to254-a | train27 | R06 | 2×8 H100, CP8 | d1024 | F146 | K08 | succeeded |
| cg169-tr1024-262-x16-matched65u32-inherit-a | train61 | R03 | 2×8 H100, CP8 | d1024 | F150 | K09 | succeeded |
| cg169-tr1024-262-x4-to254-a | train27 | R06 | 2×8 H100, CP8 | d1024 | F147 | K15 | succeeded |
| cg169-tr1024-65-x1-a | train4 | R06 | 1×8 H100, CP1 | d1024 | F193 | K17 | succeeded |
| cg169-tr1024-65-x1-to1024-a | train8 | R14 | 1×8 H100, CP1 | d1024 | F181 | K16 | succeeded |
| cg169-tr1024-65-x16-anchored-direct-odds-a | train52 | R03 | 1×8 H100, CP1 | d1024 | F263 | K37 | succeeded |
| cg169-tr1024-65-x16-cool32-direct-a | train46 | R06 | 1×8 H100, CP1 | d1024 | F305 | K34 | succeeded |
| cg169-tr1024-65-x16-cool64-direct-a | train45 | R06 | 1×8 H100, CP1 | d1024 | F306 | K46 | succeeded |
| cg169-tr1024-65-x16-grow-a | train4 | R06 | 1×8 H100, CP1 | d1024 | F195 | K30 | succeeded |
| cg169-tr1024-65-x16-grow-direct-cap1p15-n2cp1-to128-b | train34 | R10 | 2×8 H100, CP1 | d1024 | F191 | K27 | succeeded |
| cg169-tr1024-65-x16-grow-direct-cap1p35-n2cp1-to128-a | train32 | R06 | 2×8 H100, CP1 | d1024 | F206 | – | killed |
| cg169-tr1024-65-x16-grow-direct-cap1p35-n2cp1-to128-b | train34 | R10 | 2×8 H100, CP1 | d1024 | F192 | K22 | succeeded |
| cg169-tr1024-65-x16-grow-direct-cap1p35-to128-a | train32 | R06 | 1×8 H100, CP1 | d1024 | F205 | – | failed |
| cg169-tr1024-65-x16-grow-direct-frozenqb-to128-a | train29 | R06 | 1×8 H100, CP1 | d1024 | F218 | K23 | succeeded |
| cg169-tr1024-65-x16-grow-direct-gattn2-to128-a | train35 | R06 | 1×8 H100, CP1 | d1024 | F209 | K24 | succeeded |
| cg169-tr1024-65-x16-grow-direct-gattn4-to128-a | train35 | R06 | 1×8 H100, CP1 | d1024 | F210 | K25 | succeeded |
| cg169-tr1024-65-x16-grow-direct-kv-to128-a | train33 | R06 | 1×8 H100, CP1 | d1024 | F204 | K26 | succeeded |
| cg169-tr1024-65-x16-grow-direct-kv-to512-a | train33 | R06 | 1×8 H100, CP1 | d1024 | F278 | K40 | succeeded |
| cg169-tr1024-65-x16-grow-direct-relabelswap-to128-a | train38 | R06 | 1×8 H100, CP1 | d1024 | F215 | K28 | succeeded |
| cg169-tr1024-65-x16-grow-direct-relabelweight-to128-a | train38 | R06 | 1×8 H100, CP1 | d1024 | F217 | K29 | succeeded |
| cg169-tr1024-65-x16-grow-direct-s65537-a | train49 | R03 | 1×8 H100, CP1 | d1024 | F264 | K39 | succeeded |
| cg169-tr1024-65-x16-grow-direct-s65538-a | train49 | R03 | 1×8 H100, CP1 | d1024 | F265 | K38 | succeeded |
| cg169-tr1024-65-x16-grow-direct-to1024-a | train47 | R06 | 1×8 H100, CP1 | d1024 | F175 | K19 | succeeded |
| cg169-tr1024-65-x16-grow-direct-to768-a | train23 | R06 | 1×8 H100, CP1 | d1024 | F304 | K45 | succeeded |
| cg169-tr1024-65-x16-grow-frac-a | train74 | R03 | 1×8 H100, CP1 | d1024 | F674 | K42 | succeeded |
| cg169-tr1024-65-x16-grow-long-first-u128-256-a | train50 | R03 | 1×8 H100, CP1 | d1024 | F308 | K35 | succeeded |
| cg169-tr1024-65-x16-grow-matched-a | train57 | R03 | 1×8 H100, CP1 | d1024 | F676 | K44 | succeeded |
| cg169-tr1024-65-x16-grow-p256-to512-a | train22 | R06 | 1×8 H100, CP1 | d1024 | F285 | K41 | succeeded |
| cg169-tr1024-65-x16-grow-parent128-to640-a | train26 | R06 | 1×8 H100, CP1 | d1024 | F299 | K43 | succeeded |
| cg169-tr1024-65-x16-grow-seed169-to1024-a | train17 | R06 | 1×8 H100, CP1 | d1024 | F177 | K20 | succeeded |
| cg169-tr1024-65-x16-grow-seed169-to1429-a | train22 | R06 | 1×8 H100, CP1 | d1024 | F233 | K33 | succeeded |
| cg169-tr1024-65-x16-grow-short-first-u128-256-a | train50 | R03 | 1×8 H100, CP1 | d1024 | F309 | K36 | succeeded |
| cg169-tr1024-65-x16-grow-to1024-a | train8 | R14 | 1×8 H100, CP1 | d1024 | F182 | K21 | succeeded |
| cg169-tr1024-65-x16-grow-to1429-a | train22 | R06 | 1×8 H100, CP1 | d1024 | F236 | K32 | succeeded |
| cg169-tr1024-65-x16-reverse32-a | train69 | R03 | 1×8 H100, CP1 | d1024 | F315 | K47 | succeeded |
| cg169-tr1024-65-x16-std-to1024-a | train10 | R06 | 1×8 H100, CP1 | d1024 | F176 | K18 | succeeded |
| cg169-tr1024-65-x16-to1429-a | train22 | R06 | 1×8 H100, CP1 | d1024 | F232 | K31 | succeeded |
| cg169-tr1024-65-x32-grow-direct-odds-up-a | train47 | R03 | 1×8 H100, CP1 | d1024 | F266 | K48 | succeeded |
| cg169-tr1024-65-x4-a | train7 | R06 | 1×8 H100, CP1 | d1024 | F220 | K53 | succeeded |
| cg169-tr1024-65-x4-direct-to768-a | train23 | R06 | 1×8 H100, CP1 | d1024 | F312 | K60 | succeeded |
| cg169-tr1024-65-x4-early-a | train13 | R06 | 1×8 H100, CP1 | d1024 | F222 | K54 | succeeded |
| cg169-tr1024-65-x4-early-to1024-a | train14 | R06 | 1×8 H100, CP1 | d1024 | F178 | K50 | succeeded |
| cg169-tr1024-65-x4-grow-direct-odds-a | train47 | R03 | 1×8 H100, CP1 | d1024 | F269 | K58 | succeeded |
| cg169-tr1024-65-x4-grow-to1024-a | train10 | R06 | 1×8 H100, CP1 | d1024 | F179 | K52 | succeeded |
| cg169-tr1024-65-x4-grow-to1429-a | train22 | R06 | 1×8 H100, CP1 | d1024 | F234 | K57 | succeeded |
| cg169-tr1024-65-x4-p256-to512-a | train22 | R06 | 1×8 H100, CP1 | d1024 | F291 | K59 | succeeded |
| cg169-tr1024-65-x4-seed169-to1024-a | train17 | R06 | 1×8 H100, CP1 | d1024 | F180 | K49 | succeeded |
| cg169-tr1024-65-x4-seed169-to1429-a | train22 | R06 | 1×8 H100, CP1 | d1024 | F235 | K56 | succeeded |
| cg169-tr1024-65-x4-to1024-a | train8 | R14 | 1×8 H100, CP1 | d1024 | F184 | K51 | succeeded |
| cg169-tr1024-65-x4-to1429-a | train22 | R06 | 1×8 H100, CP1 | d1024 | F237 | K55 | succeeded |
| cg169-tr1024-65-x8-grow-direct-odds-a | train47 | R03 | 1×8 H100, CP1 | d1024 | F270 | K61 | succeeded |
| cg169-tr1024-65-x8-grow-direct-s65537-a | train49 | R03 | 1×8 H100, CP1 | d1024 | F271 | K63 | succeeded |
| cg169-tr1024-65-x8-grow-direct-s65538-a | train49 | R03 | 1×8 H100, CP1 | d1024 | F272 | K62 | succeeded |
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
| cg169-tr1536-262-x16-direct65-inherit-pool262144-a | train64 | R04 | 4×8 H100, CP4 | d1536 | F161 | K68 | succeeded |
| cg169-tr1536-262-x16-direct65-inherit-to754-a | train53 | R14 | 4×8 H100, CP4 | d1536 | F166 | K71 | succeeded |
| cg169-tr1536-262-x16-grow-to754-a | train27 | R06 | 4×8 H100, CP4 | d1536 | F165 | K72 | succeeded |
| cg169-tr1536-262-x16-matched65u32-inherit-a | train61 | R03 | 4×8 H100, CP4 | d1536 | F150 | K67 | succeeded |
| cg169-tr1536-262-x16-matched65u64-inherit-a | train61 | R03 | 4×8 H100, CP4 | d1536 | F159 | K69 | succeeded |
| cg169-tr1536-262-x16-matched65u64-inherit-cut-a | train78 | R03 | 4×8 H100, CP4 | d1536 | F160 | K70 | succeeded |
| cg169-tr1536-262-x4-to754-a | train27 | R06 | 4×8 H100, CP4 | d1536 | F167 | K73 | succeeded |
| cg169-tr1536-65-x16-cool64-direct-a | train45 | R06 | 4×8 H100, CP4 | d1536 | F311 | K82 | succeeded |
| cg169-tr1536-65-x16-grow-cp2-a | train17 | R11 | 4×8 H100, CP2 | d1536 | F286 | – | killed |
| cg169-tr1536-65-x16-grow-cp4-a | train38 | R06 | 4×8 H100, CP4 | d1536 | F288 | K78 | succeeded |
| cg169-tr1536-65-x16-grow-dense-gb-a | train20 | R44 | 4×4 GB200, CP1 | d1536 | F284 | – | killed |
| cg169-tr1536-65-x16-grow-diag-gb-a | train18 | R44 | 4×4 GB200, CP1 | d1536 | F283 | – | killed |
| cg169-tr1536-65-x16-grow-direct-cp4-a | train38 | R06 | 4×8 H100, CP4 | d1536 | F310 | K81 | succeeded |
| cg169-tr1536-65-x16-grow-direct-s65537-a | train49 | R12 | 4×8 H100, CP4 | d1536 | F300 | K83 | succeeded |
| cg169-tr1536-65-x16-grow-direct-s65538-a | train49 | R12 | 4×8 H100, CP4 | d1536 | F301 | – | running |
| cg169-tr1536-65-x16-grow-direct-to2560-cp4-a | train47 | R13 | 4×8 H100, CP4 | d1536 | F260 | K77 | succeeded |
| cg169-tr1536-65-x16-grow-matched-a | train57 | R12 | 4×8 H100, CP4 | d1536 | F669 | K76 | succeeded |
| cg169-tr1536-65-x16-grow-n1-gb-a | train15 | R44 | 2×4 GB200, CP1 | d1536 | F281 | – | killed |
| cg169-tr1536-65-x16-grow-n2-gb-a | train15 | R44 | 4×4 GB200, CP1 | d1536 | F282 | – | killed |
| cg169-tr1536-65-x16-grow-nolt-cp1-a | train15 | R08 | 4×8 H100, CP1 | d1536 | F185 | – | killed |
| cg169-tr1536-65-x16-grow-serial-cp1-b | train15 | R43 | 4×8 H100, CP1 | d1536 | F187 | – | killed |
| cg169-tr1536-65-x16-grow-serial-cp1-c | train15 | R07 | 4×8 H100, CP1 | d1536 | F186 | – | killed |
| cg169-tr1536-65-x16-grow-serial-cp1-n1-a | train15 | R07 | 1×8 H100, CP1 | d1536 | F188 | – | killed |
| cg169-tr1536-65-x16-grow-sync-cp1-a | train15 | R11 | 4×8 H100, CP1 | d1536 | F189 | – | killed |
| cg169-tr1536-65-x16-reverse32-a | train69 | R03 | 4×8 H100, CP4 | d1536 | F313 | K84 | succeeded |
| cg169-tr1536-65-x16-std-cp1-a | train15 | R11 | 4×8 H100, CP1 | d1536 | F219 | K75 | succeeded |
| cg169-tr1536-65-x16-std-cp4-a | train38 | R06 | 4×8 H100, CP4 | d1536 | F287 | K79 | succeeded |
| cg169-tr1536-65-x16-to1024-sync-cp1-a | train15 | R11 | 4×8 H100, CP1 | d1536 | F183 | K74 | succeeded |
| cg169-tr1536-65-x32-grow-direct-odds-up-a | train47 | R12 | 4×8 H100, CP4 | d1536 | F171 | K85 | succeeded |
| cg169-tr1536-65-x4-block-a | train7 | R11 | 4×8 H100, CP4 | d1536 | F220 | – | killed |
| cg169-tr1536-65-x4-cp1-a | train13 | R11 | 4×8 H100, CP1 | d1536 | F230 | – | killed |
| cg169-tr1536-65-x4-grow-cp4-a | train38 | R06 | 4×8 H100, CP4 | d1536 | F293 | K89 | succeeded |
| cg169-tr1536-65-x4-grow-direct-odds-a | train47 | R12 | 4×8 H100, CP4 | d1536 | F172 | K86 | succeeded |
| cg169-tr1536-65-x4-std-cp4-a | train38 | R06 | 4×8 H100, CP4 | d1536 | F292 | K90 | succeeded |
| cg169-tr1536-65-x4-sync-cp1-a | train15 | R11 | 4×8 H100, CP1 | d1536 | F190 | K88 | succeeded |
| cg169-tr1536-65-x4-to1024-sync-cp1-a | train15 | R11 | 4×8 H100, CP1 | d1536 | F174 | K87 | succeeded |
| cg169-tr1536-65-x8-grow-direct-odds-a | train47 | R12 | 4×8 H100, CP4 | d1536 | F173 | K91 | succeeded |
| cg169-tr1536-65-x8-grow-direct-s65537-a | train49 | R12 | 4×8 H100, CP4 | d1536 | F302 | K93 | succeeded |
| cg169-tr1536-65-x8-grow-direct-s65538-a | train49 | R12 | 4×8 H100, CP4 | d1536 | F303 | – | running |
| cg169-tr2048-16-x1-gb-a | train7 | R44 | 16×4 GB200, CP1 | d2048 | F122 | K94 | succeeded |
| cg169-tr2048-16-x16-gb-a | train7 | R44 | 16×4 GB200, CP1 | d2048 | F127 | K96 | succeeded |
| cg169-tr2048-16-x16-grow-to2048-gb-a | train8 | R45 | 16×4 GB200, CP1 | d2048 | F117 | K95 | succeeded |
| cg169-tr2048-16-x4-to2048-gb-a | train8 | R45 | 16×4 GB200, CP1 | d2048 | F118 | K97 | succeeded |
| cg169-tr2048-262-x16-direct65-chunks65k-to128-gb-a | train60 | R46 | 16×4 GB200, CP4 | d2048 | F144 | K98 | succeeded |
| cg169-tr2048-262-x16-direct65-inherit-to128-gb-a | train53 | R46 | 16×4 GB200, CP4 | d2048 | F143 | K99 | succeeded |
| cg169-tr2048-262-x16-growing-to32-gb-a | train28 | R44 | 16×4 GB200, CP4 | d2048 | F151 | K102 | succeeded |
| cg169-tr2048-262-x16-inherit-quarter-to256-gb-a | train28 | R44 | 16×4 GB200, CP4 | d2048 | F148 | K101 | succeeded |
| cg169-tr2048-262-x16-inherit-to128-gb-a | train28 | R44 | 16×4 GB200, CP4 | d2048 | F142 | K100 | succeeded |
| cg169-tr2048-262-x16-inherit-to32-gb-a | train28 | R44 | 16×4 GB200, CP4 | d2048 | F152 | K103 | succeeded |
| cg169-tr2048-262-x16-matched65u32-inherit-gb-a | train61 | R46 | 16×4 GB200, CP4 | d2048 | F149 | – | running |
| cg169-tr2048-262-x4-standard-to32-gb-a | train28 | R44 | 16×4 GB200, CP4 | d2048 | F153 | K104 | succeeded |
| cg169-tr2048-65-x16-cool192-direct-gb-a | train45 | R44 | 16×4 GB200, CP1 | d2048 | F243 | K106 | succeeded |
| cg169-tr2048-65-x16-grow-direct-to2048-gb-a | train26 | R44 | 16×4 GB200, CP1 | d2048 | F242 | K105 | succeeded |
| cg169-tr2048-65-x16-grow-direct-to4096-gb-a | train26 | R44 | 16×4 GB200, CP1 | d2048 | F277 | K108 | succeeded |
| cg169-tr2048-65-x16-grow-direct-to6144-gb-a | train47 | R44 | 16×4 GB200, CP1 | d2048 | F298 | K112 | succeeded |
| cg169-tr2048-65-x16-grow-matched-gb-a | train57 | R46 | 16×4 GB200, CP1 | d2048 | F261 | K109 | succeeded |
| cg169-tr2048-65-x16-grow-to2048-gb-a | train10 | R44 | 16×4 GB200, CP1 | d2048 | F244 | K107 | succeeded |
| cg169-tr2048-65-x16-grow-to512-gb-a | train10 | R44 | 16×4 GB200, CP1 | d2048 | F280 | K111 | succeeded |
| cg169-tr2048-65-x16-to512-gb-a | train10 | R44 | 16×4 GB200, CP1 | d2048 | F279 | K110 | succeeded |
| cg169-tr2048-65-x4-grow-direct-gb-odds-a | train47 | R46 | 16×4 GB200, CP1 | d2048 | F240 | K114 | succeeded |
| cg169-tr2048-65-x4-grow-to512-gb-a | train10 | R44 | 16×4 GB200, CP1 | d2048 | F290 | K117 | succeeded |
| cg169-tr2048-65-x4-lr316-gb-a | train10 | R44 | 16×4 GB200, CP1 | d2048 | F221 | K113 | succeeded |
| cg169-tr2048-65-x4-to2048-gb-a | train10 | R44 | 16×4 GB200, CP1 | d2048 | F245 | K115 | succeeded |
| cg169-tr2048-65-x4-to512-gb-a | train10 | R44 | 16×4 GB200, CP1 | d2048 | F289 | K116 | succeeded |
| cg169-tr2048-65-x8-grow-direct-gb-odds-a | train47 | R44 | 16×4 GB200, CP1 | d2048 | F241 | K118 | succeeded |
| cg169-tr512-16-x1-a | train2 | R06 | 1×8 H100, CP1 | d512 | F121 | K119 | succeeded |
| cg169-tr512-16-x16-a | train2 | R06 | 1×8 H100, CP1 | d512 | F126 | K122 | succeeded |
| cg169-tr512-16-x16-agent-a | train7 | R06 | 1×8 H100, CP1 | d512 | F130 | K124 | succeeded |
| cg169-tr512-16-x16-dist16-a | train5 | R06 | 1×8 H100, CP1 | d512 | F131 | K120 | succeeded |
| cg169-tr512-16-x16-dist4-a | train5 | R06 | 1×8 H100, CP1 | d512 | F132 | K121 | succeeded |
| cg169-tr512-16-x16-grow-a | train4 | R06 | 1×8 H100, CP1 | d512 | F129 | K123 | succeeded |
| cg169-tr512-16-x16-lr2-a | train10 | R06 | 1×8 H100, CP1 | d512 | F133 | K125 | succeeded |
| cg169-tr512-16-x16-replay-a | train11 | R06 | 1×8 H100, CP1 | d512 | F134 | K126 | succeeded |
| cg169-tr512-16-x4-a | train4 | R06 | 1×8 H100, CP1 | d512 | F135 | K129 | succeeded |
| cg169-tr512-16-x4-grow-a | train17 | R06 | 1×8 H100, CP1 | d512 | F136 | K131 | succeeded |
| cg169-tr512-16-x4-grow-lr75-s169-a | train17 | R06 | 1×8 H100, CP1 | d512 | F137 | – | failed |
| cg169-tr512-16-x4-grow-s169-a | train17 | R06 | 1×8 H100, CP1 | d512 | F139 | K130 | succeeded |
| cg169-tr512-16-x4-std-s169-a | train17 | R06 | 1×8 H100, CP1 | d512 | F138 | K128 | succeeded |
| cg169-tr512-16-x4-to1153-a | train13 | R06 | 1×8 H100, CP1 | d512 | F116 | K127 | succeeded |
| cg169-tr512-16-x64-a | train4 | R06 | 1×8 H100, CP1 | d512 | F140 | K133 | succeeded |
| cg169-tr512-262-x16-grow-to33-a | train27 | R06 | 1×8 H100, CP4 | d512 | F154 | K134 | succeeded |
| cg169-tr512-262-x4-to33-a | train27 | R06 | 1×8 H100, CP4 | d512 | F155 | K135 | succeeded |
| cg169-tr512-65-x1-a | train2 | R06 | 1×8 H100, CP1 | d512 | F193 | K136 | succeeded |
| cg169-tr512-65-x16-a | train2 | R06 | 1×8 H100, CP1 | d512 | F194 | K137 | succeeded |
| cg169-tr512-65-x16-grow-a | train4 | R06 | 1×8 H100, CP1 | d512 | F195 | K138 | succeeded |
| cg169-tr512-65-x4-a | train4 | R06 | 1×8 H100, CP1 | d512 | F220 | K139 | succeeded |
| cg169-tr512-65-x4-full-a | train14 | R06 | 1×8 H100, CP1 | d512 | F238 | K140 | succeeded |
| cg169-tr512-65-x4-grow-full-a | train14 | R06 | 1×8 H100, CP1 | d512 | F239 | K141 | succeeded |
| cg169-tr512-65-x64-a | train4 | R06 | 1×8 H100, CP1 | d512 | F231 | K142 | succeeded |
| cg169-tr512-base-a | train1 | R02 | 1×8 H100, CP1 | d512 | F668 | – | failed |
| cg169-tr768-16-x1-a | train2 | R06 | 2×8 H100, CP1 | d768 | F121 | K143 | succeeded |
| cg169-tr768-16-x16-a | train2 | R06 | 2×8 H100, CP1 | d768 | F126 | K144 | succeeded |
| cg169-tr768-16-x16-grow-a | train7 | R06 | 2×8 H100, CP1 | d768 | F129 | K145 | succeeded |
| cg169-tr768-16-x4-a | train7 | R06 | 2×8 H100, CP1 | d768 | F135 | K146 | succeeded |
| cg169-tr768-16-x4-grow-a | train17 | R06 | 2×8 H100, CP1 | d768 | F136 | K147 | succeeded |
| cg169-tr768-262-x16-direct65-chunks65k-to64-a | train55 | R06 | 2×8 H100, CP8 | d768 | F156 | K149 | succeeded |
| cg169-tr768-262-x16-direct65-inherit-to95-a | train53 | R06 | 2×8 H100, CP8 | d768 | F168 | K152 | succeeded |
| cg169-tr768-262-x16-fraction65u8-inherit-a | train75 | R03 | 2×8 H100, CP8 | d768 | F672 | K150 | succeeded |
| cg169-tr768-262-x16-fraction65u8-inherit-cut-a | train78 | R03 | 2×8 H100, CP8 | d768 | F673 | K151 | succeeded |
| cg169-tr768-262-x16-grow-to95-a | train27 | R06 | 2×8 H100, CP8 | d768 | F169 | K153 | succeeded |
| cg169-tr768-262-x16-matched65u32-inherit-a | train61 | R03 | 2×8 H100, CP8 | d768 | F150 | K148 | succeeded |
| cg169-tr768-262-x4-to95-a | train27 | R06 | 2×8 H100, CP8 | d768 | F170 | K154 | succeeded |
| cg169-tr768-65-x1-a | train4 | R06 | 1×8 H100, CP1 | d768 | F193 | K155 | succeeded |
| cg169-tr768-65-x1-to384-a | train8 | R06 | 1×8 H100, CP1 | d768 | F273 | K156 | succeeded |
| cg169-tr768-65-x16-anchored-direct-odds-a | train52 | R03 | 1×8 H100, CP1 | d768 | F246 | K179 | succeeded |
| cg169-tr768-65-x16-choicerestricted-a | train48 | R05 | 1×8 H100, CP1 | d768 | F199 | K159 | succeeded |
| cg169-tr768-65-x16-choiceunrestricted-a | train48 | R05 | 1×8 H100, CP1 | d768 | F200 | K160 | succeeded |
| cg169-tr768-65-x16-cool16-direct-a | train46 | R06 | 1×8 H100, CP1 | d768 | F307 | K161 | succeeded |
| cg169-tr768-65-x16-cool64-direct-a | train45 | R06 | 1×8 H100, CP1 | d768 | F306 | K198 | succeeded |
| cg169-tr768-65-x16-grow-a | train4 | R06 | 1×8 H100, CP1 | d768 | F195 | K175 | succeeded |
| cg169-tr768-65-x16-grow-direct-adam-to256-a | train25 | R06 | 1×8 H100, CP1 | d768 | F247 | K182 | succeeded |
| cg169-tr768-65-x16-grow-direct-all-to256-a | train25 | R06 | 1×8 H100, CP1 | d768 | F254 | K188 | succeeded |
| cg169-tr768-65-x16-grow-direct-bank-to256-a | train25 | R06 | 1×8 H100, CP1 | d768 | F250 | K183 | succeeded |
| cg169-tr768-65-x16-grow-direct-both-to256-a | train25 | R06 | 1×8 H100, CP1 | d768 | F251 | K184 | succeeded |
| cg169-tr768-65-x16-grow-direct-cap1p35-to128-a | train32 | R06 | 1×8 H100, CP1 | d768 | F205 | K157 | succeeded |
| cg169-tr768-65-x16-grow-direct-cap1p5-to128-a | train32 | R06 | 1×8 H100, CP1 | d768 | F207 | K158 | succeeded |
| cg169-tr768-65-x16-grow-direct-dadaptive-to128-a | train30 | R06 | 1×8 H100, CP1 | d768 | F201 | K162 | succeeded |
| cg169-tr768-65-x16-grow-direct-dce-to128-a | train30 | R06 | 1×8 H100, CP1 | d768 | F202 | K163 | succeeded |
| cg169-tr768-65-x16-grow-direct-dconstant-to128-a | train31 | R06 | 1×8 H100, CP1 | d768 | F203 | K164 | succeeded |
| cg169-tr768-65-x16-grow-direct-frozenqb-to128-a | train29 | R06 | 1×8 H100, CP1 | d768 | F218 | K165 | succeeded |
| cg169-tr768-65-x16-grow-direct-gattn0p5-to128-a | train35 | R06 | 1×8 H100, CP1 | d768 | F208 | K166 | succeeded |
| cg169-tr768-65-x16-grow-direct-gattn2-to128-a | train35 | R06 | 1×8 H100, CP1 | d768 | F209 | K167 | succeeded |
| cg169-tr768-65-x16-grow-direct-gattn2-to256-a | train35 | R06 | 1×8 H100, CP1 | d768 | F252 | K185 | succeeded |
| cg169-tr768-65-x16-grow-direct-gattn4-to128-a | train35 | R06 | 1×8 H100, CP1 | d768 | F210 | K168 | succeeded |
| cg169-tr768-65-x16-grow-direct-gattn4-to256-a | train35 | R06 | 1×8 H100, CP1 | d768 | F253 | K186 | succeeded |
| cg169-tr768-65-x16-grow-direct-hgradaligned-to128-a | train39 | R06 | 1×8 H100, CP1 | d768 | F211 | K169 | succeeded |
| cg169-tr768-65-x16-grow-direct-hgradrotated-to128-a | train39 | R06 | 1×8 H100, CP1 | d768 | F212 | K170 | succeeded |
| cg169-tr768-65-x16-grow-direct-qgate0p1-to128-a | train37 | R06 | 1×8 H100, CP1 | d768 | F214 | K171 | succeeded |
| cg169-tr768-65-x16-grow-direct-qgatem0p1-to128-a | train37 | R06 | 1×8 H100, CP1 | d768 | F213 | K172 | succeeded |
| cg169-tr768-65-x16-grow-direct-relabelswap-to128-a | train38 | R06 | 1×8 H100, CP1 | d768 | F215 | K173 | succeeded |
| cg169-tr768-65-x16-grow-direct-relabelweight-to128-a | train38 | R06 | 1×8 H100, CP1 | d768 | F217 | K174 | succeeded |
| cg169-tr768-65-x16-grow-direct-s65537-a | train49 | R03 | 1×8 H100, CP1 | d768 | F248 | K180 | succeeded |
| cg169-tr768-65-x16-grow-direct-s65538-a | train49 | R03 | 1×8 H100, CP1 | d768 | F249 | K181 | succeeded |
| cg169-tr768-65-x16-grow-direct-to768-a | train23 | R06 | 1×8 H100, CP1 | d768 | F304 | K199 | succeeded |
| cg169-tr768-65-x16-grow-frac-a | train74 | R03 | 1×8 H100, CP1 | d768 | F677 | K190 | succeeded |
| cg169-tr768-65-x16-grow-intact-u128-a | intact4 | R06 | 1×8 H100, CP1 | d768 | F197 | K176 | succeeded |
| cg169-tr768-65-x16-grow-long-first-u128-256-a | train50 | R03 | 1×8 H100, CP1 | d768 | F308 | K187 | succeeded |
| cg169-tr768-65-x16-grow-matched-a | train57 | R03 | 1×8 H100, CP1 | d768 | F675 | K193 | succeeded |
| cg169-tr768-65-x16-grow-natural-u128-a | intact4 | R06 | 1×8 H100, CP1 | d768 | F198 | K177 | succeeded |
| cg169-tr768-65-x16-grow-p256-to512-a | train22 | R06 | 1×8 H100, CP1 | d768 | F285 | K194 | succeeded |
| cg169-tr768-65-x16-grow-parent128-to640-a | train26 | R06 | 1×8 H100, CP1 | d768 | F299 | K197 | succeeded |
| cg169-tr768-65-x16-grow-row-a | train21 | R06 | 1×8 H100, CP1 | d768 | F196 | K178 | succeeded |
| cg169-tr768-65-x16-grow-short-first-u128-256-a | train50 | R03 | 1×8 H100, CP1 | d768 | F309 | K189 | succeeded |
| cg169-tr768-65-x16-grow-to384-a | train8 | R06 | 1×8 H100, CP1 | d768 | F274 | K192 | succeeded |
| cg169-tr768-65-x16-grow-to534-a | train22 | R06 | 1×8 H100, CP1 | d768 | F295 | K196 | succeeded |
| cg169-tr768-65-x16-reverse32-a | train69 | R03 | 1×8 H100, CP1 | d768 | F314 | K200 | succeeded |
| cg169-tr768-65-x16-to384-a | train10 | R06 | 1×8 H100, CP1 | d768 | F262 | K191 | succeeded |
| cg169-tr768-65-x16-to534-a | train22 | R06 | 1×8 H100, CP1 | d768 | F294 | K195 | succeeded |
| cg169-tr768-65-x32-grow-direct-odds-up-a | train47 | R03 | 1×8 H100, CP1 | d768 | F255 | K201 | succeeded |
| cg169-tr768-65-x4-a | train7 | R06 | 1×8 H100, CP1 | d768 | F220 | K202 | succeeded |
| cg169-tr768-65-x4-direct-to768-a | train23 | R06 | 1×8 H100, CP1 | d768 | F312 | K217 | succeeded |
| cg169-tr768-65-x4-early-a | train13 | R06 | 1×8 H100, CP1 | d768 | F222 | K203 | succeeded |
| cg169-tr768-65-x4-grow-a | train7 | R06 | 1×8 H100, CP1 | d768 | F223 | K204 | succeeded |
| cg169-tr768-65-x4-grow-direct-odds-a | train47 | R03 | 1×8 H100, CP1 | d768 | F256 | K209 | succeeded |
| cg169-tr768-65-x4-grow-pool262144-a | train16 | R06 | 1×8 H100, CP1 | d768 | F225 | K205 | succeeded |
| cg169-tr768-65-x4-grow-prefix4-a | train24 | R06 | 1×8 H100, CP1 | d768 | F226 | K206 | succeeded |
| cg169-tr768-65-x4-grow-row-a | train21 | R06 | 1×8 H100, CP1 | d768 | F224 | K207 | succeeded |
| cg169-tr768-65-x4-grow-seed169-a | train12 | R06 | 1×8 H100, CP1 | d768 | F268 | K212 | succeeded |
| cg169-tr768-65-x4-grow-tail3-a | train12 | R06 | 1×8 H100, CP1 | d768 | F228 | K208 | succeeded |
| cg169-tr768-65-x4-grow-to384-a | train10 | R06 | 1×8 H100, CP1 | d768 | F276 | K213 | succeeded |
| cg169-tr768-65-x4-grow-to534-a | train22 | R06 | 1×8 H100, CP1 | d768 | F296 | K216 | succeeded |
| cg169-tr768-65-x4-p256-to512-a | train22 | R06 | 1×8 H100, CP1 | d768 | F291 | K214 | succeeded |
| cg169-tr768-65-x4-seed169-a | train12 | R06 | 1×8 H100, CP1 | d768 | F267 | K210 | succeeded |
| cg169-tr768-65-x4-to384-a | train8 | R06 | 1×8 H100, CP1 | d768 | F275 | K211 | succeeded |
| cg169-tr768-65-x4-to534-a | train22 | R06 | 1×8 H100, CP1 | d768 | F297 | K215 | succeeded |
| cg169-tr768-65-x8-grow-direct-odds-a | train47 | R03 | 1×8 H100, CP1 | d768 | F257 | K220 | succeeded |
| cg169-tr768-65-x8-grow-direct-s65537-a | train49 | R03 | 1×8 H100, CP1 | d768 | F258 | K219 | succeeded |
| cg169-tr768-65-x8-grow-direct-s65538-a | train49 | R03 | 1×8 H100, CP1 | d768 | F259 | K218 | succeeded |

## Attention fits

| Job | Snapshot | Profile | Cmd | Size | Flags | K/STEP | State |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cg169-ga-fit-d768-high-a | adapter4 | R32 | GT | d768 | F422 | K199/11548 | succeeded |
| cg169-ga-fit-d768-low-a | adapter4 | R32 | GT | d768 | F421 | K199/11548 | succeeded |
| cg169-ga-fit-d768-smoke-a | adapter4 | R32 | GT | d768 | F420 | K199/11548 | succeeded |
| cg169-qa-fit-d768-h-a | adapter2 | R40 | F | d768 | F59 | K204/14897 | succeeded |
| cg169-qa-fit-d768-l-a | adapter2 | R40 | F | d768 | F58 | K204/14897 | succeeded |
| cg169-qa-fit-d768-s-a | adapter2 | R40 | F | d768 | F60 | K204/14897 | succeeded |
| cg169-sb-fit-d2048-4-u512-a | train42 | R19 | BT | d2048 | F419 | K116/223348 | succeeded |
| cg169-sb-fit-d2048-4-u512-cal | train43 | R19 | CT | d2048 | – | K116/223348 | succeeded |
| cg169-sb-fit-d2048-4-u512-knn | train47 | R19 | JT | d2048 | – | K116/223348 | succeeded |
| cg169-sb-fit-d768-16gd4k-u128-a | train42 | R26 | BT | d768 | F336 | K199/11548 | succeeded |
| cg169-sb-fit-d768-16gd4k-u128-cal | train43 | R26 | CT | d768 | F329 | K199/11548 | succeeded |
| cg169-sb-fit-d768-16gd4k-u128-knn | train47 | R26 | JT | d768 | F329 | K199/11548 | succeeded |

## CPU checks

| Job | Snapshot | Profile | Cmd | Size | Flags | State |
| --- | --- | --- | --- | --- | --- | --- |
| cg169-audit-pool-d1024-262-m262144-u64-a | train64 | R01 | P2 | d1024 | F164 | succeeded |
| cg169-audit-pool-d1024-262-m262144-u64-b | train65 | R01 | P2 | d1024 | F164 | succeeded |
| cg169-audit-pool-d1536-262-m262144-u64-a | train64 | R01 | P2 | d1536 | F164 | succeeded |
| cg169-audit-pool-d2048-262-m262144-u64-a | train64 | R01 | P2 | d2048 | F164 | succeeded |
| cg169-audit-pool-d768-262-m262144-u64-a | train64 | R01 | P2 | d768 | F164 | succeeded |
| cg169-audit-pool-d768-a | train17 | R01 | P | d768 | F666 | succeeded |
| cg169-audit-prefix-d768-f4-a | train24 | R15 | A | d768 | F227 | succeeded |
| cg169-audit-relabel-d768-a | train38 | R15 | A | d768 | F216 | succeeded |
| cg169-audit-return-d1024-262-u64-a | train79 | R01 | PA | d1024 | – | succeeded |
| cg169-audit-return-d1536-262-u64-a | train79 | R01 | PA | d1536 | – | succeeded |
| cg169-audit-return-dense-d1024-262-u64-a | train81 | R01 | PA | d1024 | F82 | succeeded |
| cg169-audit-return-dense-d1536-262-u64-a | train81 | R01 | PA | d1536 | F82 | succeeded |
| cg169-audit-tail-d768-a | train12 | R15 | A | d768 | F229 | succeeded |
| cg169-icheck-d768-u128-a | intact4 | R01 | I | d768 | F665 | succeeded |
| cg169-natural-s171-2048-a | intact1 | R01 | N | - | F424 | failed |
| cg169-natural-s171-2048-b | intact2 | R01 | N | - | F424 | succeeded |
| cg169-qa-rows-s170-a | adapter1 | R01 | R | d768 | F423 | succeeded |
| cg169-slots-d768-u128-a | intact3 | R01 | H | d768 | F667 | succeeded |

## Evaluation attempts

| Job | Snapshot | Profile | Cmd | Panel | Size | Stage | Flags | K/STEP | State |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cg169-agdev-d1024-65x16gd4k-u128-a | eval12 | R38 | G | D04 | d1024 | ctx65k | F334 | K45/30680 | succeeded |
| cg169-agdev-d1024-65x16gd4kgattn2-u128-a | eval12 | R38 | G | D04 | d1024 | ctx65k | F334 | K24/30680 | succeeded |
| cg169-agdev-d1024-65x16gd4kgattn4-u128-a | eval12 | R38 | G | D04 | d1024 | ctx65k | F334 | K25/30680 | succeeded |
| cg169-agdev-d1024-65x16gd4kpeerhalf-u128-a | train41 | R38 | Z | D04 | d1024 | ctx65k | F89 | K28/30680 | succeeded |
| cg169-agdev-d1024-65x16gd4krelabelswap-u128-a | eval12 | R38 | G | D04 | d1024 | ctx65k | F334 | K28/30680 | succeeded |
| cg169-agdev-d1024-65x16gd4krelabelweight-u128-a | eval12 | R38 | G | D04 | d1024 | ctx65k | F334 | K29/30680 | succeeded |
| cg169-agdev-d1024-65x16gr-u1024-a | eval12 | R31 | G | D04 | d1024 | ctx65k | F360 | K21/40536 | succeeded |
| cg169-agdev-d1024-65x16gr-u128-a | eval12 | R31 | G | D04 | d1024 | ctx65k | F360 | K30/39640 | succeeded |
| cg169-agdev-d1024-65x16gr-u256-a | eval12 | R31 | G | D04 | d1024 | ctx65k | F360 | K21/39768 | succeeded |
| cg169-agdev-d1024-65x16gr-u512-a | eval12 | R31 | G | D04 | d1024 | ctx65k | F360 | K21/40024 | succeeded |
| cg169-agdev-d1024-65x16gsr-u1024-a | eval12 | R31 | G | D04 | d1024 | ctx65k | F360 | K20/40536 | succeeded |
| cg169-agdev-d1024-65x16gsr-u1429-a | eval12 | R31 | G | D04 | d1024 | ctx65k | F360 | K33/40941 | succeeded |
| cg169-agdev-d1024-65x4-u1024-a | eval12 | R31 | G | D04 | d1024 | ctx65k | F16 | K51/40536 | succeeded |
| cg169-agdev-d1024-65x4-u128-a | eval12 | R31 | G | D04 | d1024 | ctx65k | F16 | K53/39640 | succeeded |
| cg169-agdev-d1024-65x4-u256-a | eval12 | R31 | G | D04 | d1024 | ctx65k | F16 | K51/39768 | succeeded |
| cg169-agdev-d1024-65x4-u512-a | eval12 | R31 | G | D04 | d1024 | ctx65k | F16 | K51/40024 | succeeded |
| cg169-agdev-d1024-65x4s-u1024-a | eval12 | R31 | G | D04 | d1024 | ctx65k | F16 | K49/40536 | succeeded |
| cg169-agdev-d1024-65x4s-u1429-a | eval12 | R31 | G | D04 | d1024 | ctx65k | F16 | K56/40941 | succeeded |
| cg169-agdev-d2048-16x16g-u2048-a | eval12 | R19 | G | D04 | d2048 | ctx16k | F318 | K95/222836 | succeeded |
| cg169-agdev-d2048-16x4-u2048-a | eval12 | R19 | G | D04 | d2048 | ctx16k | F15 | K97/222836 | succeeded |
| cg169-agdev-d2048-65x16gd4k-u1024-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F334 | K105/221812 | succeeded |
| cg169-agdev-d2048-65x16gd4k-u128-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F334 | K105/220916 | succeeded |
| cg169-agdev-d2048-65x16gd4k-u2048-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F334 | K105/222836 | succeeded |
| cg169-agdev-d2048-65x16gd4k-u256-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F334 | K105/221044 | succeeded |
| cg169-agdev-d2048-65x16gd4k-u4096-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F334 | K108/224884 | succeeded |
| cg169-agdev-d2048-65x16gd4k-u512-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F334 | K105/221300 | succeeded |
| cg169-agdev-d2048-65x16gr-u1024-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F360 | K107/223860 | succeeded |
| cg169-agdev-d2048-65x16gr-u128-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F360 | K111/222964 | succeeded |
| cg169-agdev-d2048-65x16gr-u2048-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F360 | K107/224884 | succeeded |
| cg169-agdev-d2048-65x16gr-u256-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F360 | K111/223092 | succeeded |
| cg169-agdev-d2048-65x16gr-u512-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F360 | K111/223348 | succeeded |
| cg169-agdev-d2048-65x4-u128-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F16 | K116/222964 | succeeded |
| cg169-agdev-d2048-65x4-u256-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F16 | K116/223092 | succeeded |
| cg169-agdev-d2048-65x4-u512-a | eval12 | R19 | G | D04 | d2048 | ctx65k | F16 | K116/223348 | succeeded |
| cg169-agdev-d768-65x16gd4k-u128-a | eval12 | R38 | G | D04 | d768 | ctx65k | F334 | K199/11548 | succeeded |
| cg169-agdev-d768-65x16gd4kgattn2-u128-a | eval12 | R38 | G | D04 | d768 | ctx65k | F334 | K167/11548 | succeeded |
| cg169-agdev-d768-65x16gd4kgattn4-u128-a | eval12 | R38 | G | D04 | d768 | ctx65k | F334 | K168/11548 | succeeded |
| cg169-agdev-d768-65x16gd4kpeerhalf-u128-a | train41 | R38 | Z | D04 | d768 | ctx65k | F108 | K173/11548 | succeeded |
| cg169-agdev-d768-65x16gd4kpeerwhalf-u128-a | train41 | R38 | Z | D04 | d768 | ctx65k | F114 | K174/11548 | succeeded |
| cg169-agdev-d768-65x16gd4krelabelswap-u128-a | eval12 | R38 | G | D04 | d768 | ctx65k | F334 | K173/11548 | succeeded |
| cg169-agdev-d768-65x16gd4krelabelweight-u128-a | eval12 | R38 | G | D04 | d768 | ctx65k | F334 | K174/11548 | succeeded |
| cg169-agdev-d768-65x16gr-u128-a | eval12 | R38 | G | D04 | d768 | ctx65k | F360 | K175/14897 | succeeded |
| cg169-agdev-d768-65x16gr-u256-a | eval12 | R38 | G | D04 | d768 | ctx65k | F360 | K192/15025 | succeeded |
| cg169-agdev-d768-65x16gr-u512-a | eval12 | R38 | G | D04 | d768 | ctx65k | F360 | K196/15281 | succeeded |
| cg169-agdev-d768-65x4-u128-a | eval12 | R38 | G | D04 | d768 | ctx65k | F16 | K202/14897 | succeeded |
| cg169-agdev-d768-65x4-u256-a | eval12 | R38 | G | D04 | d768 | ctx65k | F16 | K211/15025 | succeeded |
| cg169-agdev-d768-65x4-u512-a | eval12 | R38 | G | D04 | d768 | ctx65k | F16 | K215/15281 | succeeded |
| cg169-agdev-q2b-a | eval12 | R39 | G | D04 | 2B | qwen | F16 | – | succeeded |
| cg169-agdev-q35-a | eval12 | R16 | G | D04 | 35B-A3B | qwen | F16 | – | succeeded |
| cg169-b262-d1024-262-a | eval11 | R40 | M | D15 | d1024 | ctx262k | – | – | succeeded |
| cg169-b262-d1024-262x16chunk-u64-a | train56 | R28 | M | D15 | d1024 | ctx262k | F340 | K10/31128 | succeeded |
| cg169-b262-d1024-262x16chunkmean-u64-a | train56 | R28 | TM | D15 | d1024 | ctx262k | F562 | K10/31128 | succeeded |
| cg169-b262-d1024-262x16dir-u128-a | eval11 | R36 | M | D15 | d1024 | ctx262k | F329 | K07/31192 | succeeded |
| cg169-b262-d1024-262x16dir-u16-a | eval11 | R36 | M | D15 | d1024 | ctx262k | F329 | K07/31080 | succeeded |
| cg169-b262-d1024-262x16dir-u2-a | eval11 | R36 | M | D15 | d1024 | ctx262k | F329 | K07/31066 | succeeded |
| cg169-b262-d1024-262x16dir-u254-a | eval11 | R36 | M | D15 | d1024 | ctx262k | F329 | K07/31318 | succeeded |
| cg169-b262-d1024-262x16dir-u32-a | eval11 | R36 | M | D15 | d1024 | ctx262k | F329 | K07/31096 | succeeded |
| cg169-b262-d1024-262x16dir-u4-a | eval11 | R36 | M | D15 | d1024 | ctx262k | F329 | K07/31068 | succeeded |
| cg169-b262-d1024-262x16dir-u64-a | eval11 | R36 | M | D15 | d1024 | ctx262k | F329 | K07/31128 | succeeded |
| cg169-b262-d1024-262x16dir-u8-a | eval11 | R36 | M | D15 | d1024 | ctx262k | F329 | K07/31072 | succeeded |
| cg169-b262-d1024-262x16dirmean-u254-a | train54 | R28 | TM | D15 | d1024 | ctx262k | F582 | K07/31318 | succeeded |
| cg169-b262-d1024-262x16dirmean-u64-a | train54 | R28 | TM | D15 | d1024 | ctx262k | F562 | K07/31128 | succeeded |
| cg169-b262-d1024-262x16focus-u64-a | train70 | R28 | M | D15 | d1024 | ctx262k | F340 | K12/31128 | succeeded |
| cg169-b262-d1024-262x16focusmean-u64-a | train70 | R28 | TM | D15 | d1024 | ctx262k | F562 | K12/31128 | succeeded |
| cg169-b262-d1024-262x16g-u128-a | eval11 | R40 | M | D15 | d1024 | ctx262k | F418 | K08/41069 | succeeded |
| cg169-b262-d1024-262x16g-u16-a | eval11 | R40 | M | D15 | d1024 | ctx262k | F418 | K08/40957 | succeeded |
| cg169-b262-d1024-262x16g-u254-a | eval11 | R40 | M | D15 | d1024 | ctx262k | F418 | K08/41195 | succeeded |
| cg169-b262-d1024-262x16g-u32-a | eval11 | R40 | M | D15 | d1024 | ctx262k | F418 | K08/40973 | succeeded |
| cg169-b262-d1024-262x16g-u4-a | eval11 | R40 | M | D15 | d1024 | ctx262k | F418 | K08/40945 | succeeded |
| cg169-b262-d1024-262x16g-u64-a | eval11 | R40 | M | D15 | d1024 | ctx262k | F418 | K08/41005 | succeeded |
| cg169-b262-d1024-262x16g-u8-a | eval11 | R40 | M | D15 | d1024 | ctx262k | F418 | K08/40949 | succeeded |
| cg169-b262-d1024-262x16glr4-u16-a | eval11 | R25 | M | D15 | d1024 | ctx262k | F418 | K14/40957 | succeeded |
| cg169-b262-d1024-262x16glr4-u32-a | eval11 | R25 | M | D15 | d1024 | ctx262k | F418 | K14/40973 | succeeded |
| cg169-b262-d1024-262x16glr4-u4-a | eval11 | R25 | M | D15 | d1024 | ctx262k | F418 | K14/40945 | succeeded |
| cg169-b262-d1024-262x16glr4-u64-a | eval11 | R25 | M | D15 | d1024 | ctx262k | F418 | K14/41005 | succeeded |
| cg169-b262-d1024-262x16glr4-u8-a | eval11 | R25 | M | D15 | d1024 | ctx262k | F418 | K14/40949 | succeeded |
| cg169-b262-d1024-262x16half-u64-a | train70 | R28 | M | D15 | d1024 | ctx262k | F340 | K11/31128 | succeeded |
| cg169-b262-d1024-262x16halfmean-u64-a | train70 | R28 | TM | D15 | d1024 | ctx262k | F562 | K11/31128 | succeeded |
| cg169-b262-d1024-262x16pool-u64-a | train65 | R28 | M | D15 | d1024 | ctx262k | F340 | K13/31128 | succeeded |
| cg169-b262-d1024-262x16poolmean-u64-a | train65 | R28 | TM | D15 | d1024 | ctx262k | F562 | K13/31128 | succeeded |
| cg169-b262-d1024-262x16reverse-u64-a | train69 | R28 | M | D15 | d1024 | ctx262k | F340 | K47/31181 | succeeded |
| cg169-b262-d1024-262x16reversealignedmean-u64-a | train69 | R28 | TM | D15 | d1024 | ctx262k | F567 | K47/31181 | succeeded |
| cg169-b262-d1024-262x16reversemean-u64-a | train69 | R28 | TM | D15 | d1024 | ctx262k | F585 | K47/31181 | succeeded |
| cg169-b262-d1024-262x16split-u64-a | train61 | R28 | M | D15 | d1024 | ctx262k | F340 | K09/31181 | succeeded |
| cg169-b262-d1024-262x16splitalignedmean-u64-a | train62 | R28 | TM | D15 | d1024 | ctx262k | F576 | K09/31181 | succeeded |
| cg169-b262-d1024-262x16splitmean-u64-a | train61 | R28 | TM | D15 | d1024 | ctx262k | F588 | K09/31181 | succeeded |
| cg169-b262-d1024-262x16transfer-u64-cut-g100-a | train60 | R35 | HT | D15 | d1024 | ctx262k | F556 | K07/31128 | succeeded |
| cg169-b262-d1024-262x16transfer-u64-cut-g50-a | train60 | R35 | HT | D15 | d1024 | ctx262k | F553 | K07/31128 | succeeded |
| cg169-b262-d1024-262x16transfer-u64-matched-g50-a | train60 | R35 | HT | D15 | d1024 | ctx262k | F559 | K07/31128 | succeeded |
| cg169-b262-d1024-262x4-u128-a | eval11 | R40 | M | D15 | d1024 | ctx262k | – | K15/41069 | succeeded |
| cg169-b262-d1024-262x4-u16-a | eval11 | R40 | M | D15 | d1024 | ctx262k | – | K15/40957 | succeeded |
| cg169-b262-d1024-262x4-u254-a | eval11 | R40 | M | D15 | d1024 | ctx262k | – | K15/41195 | succeeded |
| cg169-b262-d1024-262x4-u32-a | eval11 | R40 | M | D15 | d1024 | ctx262k | – | K15/40973 | succeeded |
| cg169-b262-d1024-262x4-u4-a | eval11 | R40 | M | D15 | d1024 | ctx262k | – | K15/40945 | succeeded |
| cg169-b262-d1024-262x4-u64-a | eval11 | R40 | M | D15 | d1024 | ctx262k | – | K15/41005 | succeeded |
| cg169-b262-d1024-262x4-u8-a | eval11 | R40 | M | D15 | d1024 | ctx262k | – | K15/40949 | succeeded |
| cg169-b262-d1024-65-a | eval11 | R40 | M | D15 | d1024 | ctx65k | – | – | succeeded |
| cg169-b262-d1024-65dir-a | eval11 | R36 | M | D15 | d1024 | ctx262k | F329 | K45/31064 | succeeded |
| cg169-b262-d1024-65dir-u1024-a | eval11 | R36 | M | D15 | d1024 | ctx262k | F329 | K19/31576 | succeeded |
| cg169-b262-d1024-65dir-u768-a | eval11 | R36 | M | D15 | d1024 | ctx262k | F329 | K45/31320 | succeeded |
| cg169-b262-d1024-65dir-u896-a | eval11 | R36 | M | D15 | d1024 | ctx262k | F329 | K19/31448 | succeeded |
| cg169-b262-d1024-65l200-a | eval11 | R40 | M | D15 | d1024 | ctx65k | F418 | – | succeeded |
| cg169-b262-d1024-65matched-u64-a | train57 | R28 | M | D15 | d1024 | ctx262k | F340 | K44/31234 | succeeded |
| cg169-b262-d1024-65matchedmean-u64-a | train57 | R28 | TM | D15 | d1024 | ctx262k | F579 | K44/31234 | succeeded |
| cg169-b262-d1024-65pub-a | eval11 | R40 | M | D15 | d1024 | ctx65k | F417 | – | succeeded |
| cg169-b262-d1024-65x16g-u1429-a | eval11 | R32 | M | D15 | d1024 | ctx65k | F329 | K33/40941 | succeeded |
| cg169-b262-d1024-65x4-u1429-a | eval11 | R32 | M | D15 | d1024 | ctx65k | – | K56/40941 | succeeded |
| cg169-b262-d1024-65x4l-u1429-a | eval11 | R32 | M | D15 | d1024 | ctx65k | F79 | K56/40941 | succeeded |
| cg169-b262-d1536-262-a | eval8 | R32 | M | D15 | d1536 | ctx262k | – | – | succeeded |
| cg169-b262-d1536-262x16chunk-u128-a | train56 | R35 | M | D15 | d1536 | ctx262k | F340 | K66/92559 | succeeded |
| cg169-b262-d1536-262x16chunk-u64-a | train56 | R35 | M | D15 | d1536 | ctx262k | F340 | K66/92495 | succeeded |
| cg169-b262-d1536-262x16chunkmean-u128-a | train56 | R35 | TM | D15 | d1536 | ctx262k | F624 | K66/92559 | succeeded |
| cg169-b262-d1536-262x16chunkmean-u64-a | train56 | R35 | TM | D15 | d1536 | ctx262k | F614 | K66/92495 | succeeded |
| cg169-b262-d1536-262x16contrast-u64-g125-a | train58 | R18 | HC | D15 | d1536 | ctx262k | F617 | K71/92495 | succeeded |
| cg169-b262-d1536-262x16dir-u128-a | eval11 | R30 | M | D15 | d1536 | ctx262k | F329 | K71/92559 | succeeded |
| cg169-b262-d1536-262x16dir-u16-a | eval11 | R30 | M | D15 | d1536 | ctx262k | F329 | K71/92447 | succeeded |
| cg169-b262-d1536-262x16dir-u256-a | eval11 | R30 | M | D15 | d1536 | ctx262k | F329 | K71/92687 | succeeded |
| cg169-b262-d1536-262x16dir-u32-a | eval11 | R30 | M | D15 | d1536 | ctx262k | F329 | K71/92463 | succeeded |
| cg169-b262-d1536-262x16dir-u4-a | eval11 | R30 | M | D15 | d1536 | ctx262k | F329 | K71/92435 | succeeded |
| cg169-b262-d1536-262x16dir-u512-a | eval11 | R30 | M | D15 | d1536 | ctx262k | F329 | K71/92943 | succeeded |
| cg169-b262-d1536-262x16dir-u64-a | eval11 | R30 | M | D15 | d1536 | ctx262k | F329 | K71/92495 | succeeded |
| cg169-b262-d1536-262x16dir-u754-a | eval11 | R30 | M | D15 | d1536 | ctx262k | F329 | K71/93185 | succeeded |
| cg169-b262-d1536-262x16dir-u8-a | eval11 | R30 | M | D15 | d1536 | ctx262k | F329 | K71/92439 | succeeded |
| cg169-b262-d1536-262x16dirmean-u128-a | train54 | R35 | TM | D15 | d1536 | ctx262k | F624 | K71/92559 | succeeded |
| cg169-b262-d1536-262x16dirmean-u64-a | train54 | R35 | TM | D15 | d1536 | ctx262k | F614 | K71/92495 | succeeded |
| cg169-b262-d1536-262x16dirmean-u754-a | train54 | R35 | TM | D15 | d1536 | ctx262k | F654 | K71/93185 | succeeded |
| cg169-b262-d1536-262x16g-u128-a | eval11 | R32 | M | D15 | d1536 | ctx262k | F418 | K72/121759 | succeeded |
| cg169-b262-d1536-262x16g-u16-a | eval11 | R32 | M | D15 | d1536 | ctx262k | F418 | K72/121647 | succeeded |
| cg169-b262-d1536-262x16g-u256-a | eval11 | R32 | M | D15 | d1536 | ctx262k | F418 | K72/121887 | succeeded |
| cg169-b262-d1536-262x16g-u32-a | eval11 | R32 | M | D15 | d1536 | ctx262k | F418 | K72/121663 | succeeded |
| cg169-b262-d1536-262x16g-u4-a | eval11 | R32 | M | D15 | d1536 | ctx262k | F418 | K72/121635 | succeeded |
| cg169-b262-d1536-262x16g-u512-a | eval11 | R32 | M | D15 | d1536 | ctx262k | F418 | K72/122143 | succeeded |
| cg169-b262-d1536-262x16g-u64-a | eval11 | R32 | M | D15 | d1536 | ctx262k | F418 | K72/121695 | succeeded |
| cg169-b262-d1536-262x16g-u754-a | eval11 | R32 | M | D15 | d1536 | ctx262k | F418 | K72/122385 | succeeded |
| cg169-b262-d1536-262x16g-u754-e100-a | eval11 | R32 | M | D15 | d1536 | ctx262k | F415 | K72/122385 | succeeded |
| cg169-b262-d1536-262x16g-u8-a | eval11 | R32 | M | D15 | d1536 | ctx262k | F418 | K72/121639 | succeeded |
| cg169-b262-d1536-262x16pool-u64-a | train65 | R35 | M | D15 | d1536 | ctx262k | F340 | K68/92495 | succeeded |
| cg169-b262-d1536-262x16poolmean-u64-a | train65 | R35 | TM | D15 | d1536 | ctx262k | F614 | K68/92495 | succeeded |
| cg169-b262-d1536-262x16reverse-u64-a | train69 | R35 | M | D15 | d1536 | ctx262k | F340 | K84/92545 | succeeded |
| cg169-b262-d1536-262x16reversealignedmean-u64-a | train69 | R35 | TM | D15 | d1536 | ctx262k | F620 | K84/92545 | succeeded |
| cg169-b262-d1536-262x16reversemean-u64-a | train69 | R35 | TM | D15 | d1536 | ctx262k | F648 | K84/92545 | succeeded |
| cg169-b262-d1536-262x16split-u128-a | train61 | R35 | M | D15 | d1536 | ctx262k | F340 | K69/92659 | succeeded |
| cg169-b262-d1536-262x16split-u64-a | train61 | R35 | M | D15 | d1536 | ctx262k | F340 | K67/92545 | succeeded |
| cg169-b262-d1536-262x16splitalignedmean-u128-a | train62 | R35 | TM | D15 | d1536 | ctx262k | F639 | K69/92659 | succeeded |
| cg169-b262-d1536-262x16splitalignedmean-u64-a | train62 | R35 | TM | D15 | d1536 | ctx262k | F627 | K67/92545 | succeeded |
| cg169-b262-d1536-262x16splitmean-u128-a | train61 | R35 | TM | D15 | d1536 | ctx262k | F660 | K69/92659 | succeeded |
| cg169-b262-d1536-262x16splitmean-u64-a | train61 | R35 | TM | D15 | d1536 | ctx262k | F651 | K67/92545 | succeeded |
| cg169-b262-d1536-262x16transfer-u64-cut-g100-a | train60 | R18 | HT | D15 | d1536 | ctx262k | F604 | K71/92495 | succeeded |
| cg169-b262-d1536-262x16transfer-u64-cut-g50-a | train60 | R18 | HT | D15 | d1536 | ctx262k | F601 | K71/92495 | succeeded |
| cg169-b262-d1536-262x16transfer-u64-matched-g50-a | train60 | R18 | HT | D15 | d1536 | ctx262k | F607 | K71/92495 | succeeded |
| cg169-b262-d1536-262x4-u128-a | eval11 | R32 | M | D15 | d1536 | ctx262k | – | K73/121759 | succeeded |
| cg169-b262-d1536-262x4-u16-a | eval11 | R32 | M | D15 | d1536 | ctx262k | – | K73/121647 | succeeded |
| cg169-b262-d1536-262x4-u256-a | eval11 | R32 | M | D15 | d1536 | ctx262k | – | K73/121887 | succeeded |
| cg169-b262-d1536-262x4-u32-a | eval11 | R32 | M | D15 | d1536 | ctx262k | – | K73/121663 | succeeded |
| cg169-b262-d1536-262x4-u4-a | eval11 | R32 | M | D15 | d1536 | ctx262k | – | K73/121635 | succeeded |
| cg169-b262-d1536-262x4-u512-a | eval11 | R32 | M | D15 | d1536 | ctx262k | – | K73/122143 | succeeded |
| cg169-b262-d1536-262x4-u64-a | eval11 | R32 | M | D15 | d1536 | ctx262k | – | K73/121695 | succeeded |
| cg169-b262-d1536-262x4-u754-a | eval11 | R32 | M | D15 | d1536 | ctx262k | – | K73/122385 | succeeded |
| cg169-b262-d1536-262x4-u754-e100-a | eval11 | R32 | M | D15 | d1536 | ctx262k | F415 | K73/122385 | succeeded |
| cg169-b262-d1536-262x4-u8-a | eval11 | R32 | M | D15 | d1536 | ctx262k | – | K73/121639 | succeeded |
| cg169-b262-d1536-65-a | eval8 | R32 | M | D15 | d1536 | ctx65k | – | – | succeeded |
| cg169-b262-d1536-65dir-a | eval11 | R30 | M | D15 | d1536 | ctx262k | F329 | K77/92431 | succeeded |
| cg169-b262-d1536-65dir-u1792-a | eval11 | R30 | M | D15 | d1536 | ctx262k | F329 | K77/92559 | succeeded |
| cg169-b262-d1536-65dir-u2048-a | eval11 | R30 | M | D15 | d1536 | ctx262k | F329 | K77/92815 | succeeded |
| cg169-b262-d1536-65dir-u2304-a | eval11 | R30 | M | D15 | d1536 | ctx262k | F329 | K77/93071 | succeeded |
| cg169-b262-d1536-65dir-u2560-a | eval11 | R30 | M | D15 | d1536 | ctx262k | F329 | K77/93327 | succeeded |
| cg169-b262-d1536-65e100-a | eval11 | R32 | M | D15 | d1536 | ctx65k | F415 | – | succeeded |
| cg169-b262-d1536-65l200-a | eval8 | R32 | M | D15 | d1536 | ctx65k | F79 | – | succeeded |
| cg169-b262-d1536-65matched-u128-a | train57 | R35 | M | D15 | d1536 | ctx262k | F340 | K76/92758 | succeeded |
| cg169-b262-d1536-65matched-u64-a | train57 | R35 | M | D15 | d1536 | ctx262k | F340 | K76/92595 | succeeded |
| cg169-b262-d1536-65matchedmean-u128-a | train57 | R35 | TM | D15 | d1536 | ctx262k | F645 | K76/92758 | succeeded |
| cg169-b262-d1536-65matchedmean-u64-a | train57 | R35 | TM | D15 | d1536 | ctx262k | F635 | K76/92595 | succeeded |
| cg169-b262-d1536-65pub-a | eval11 | R32 | M | D15 | d1536 | ctx65k | F417 | – | succeeded |
| cg169-b262-d2048-262x16chunk-u64-a | train60 | R18 | M | D15 | d2048 | ctx262k | F340 | K98/224948 | running |
| cg169-b262-d2048-262x16chunkmean-u64-a | train60 | R18 | TM | D15 | d2048 | ctx262k | F521 | K98/224948 | succeeded |
| cg169-b262-d2048-262x16dir-u128-a | eval11 | R18 | M | D15 | d2048 | ctx262k | F329 | K99/225012 | succeeded |
| cg169-b262-d2048-262x16dir-u16-a | eval11 | R18 | M | D15 | d2048 | ctx262k | F329 | K99/224900 | succeeded |
| cg169-b262-d2048-262x16dir-u32-a | eval11 | R18 | M | D15 | d2048 | ctx262k | F329 | K99/224916 | succeeded |
| cg169-b262-d2048-262x16dir-u64-a | eval11 | R18 | M | D15 | d2048 | ctx262k | F329 | K99/224948 | succeeded |
| cg169-b262-d2048-262x16dir-u8-a | eval11 | R18 | M | D15 | d2048 | ctx262k | F329 | K99/224892 | succeeded |
| cg169-b262-d2048-262x16dirmean-u128-a | train54 | R18 | TM | D15 | d2048 | ctx262k | F526 | K99/225012 | succeeded |
| cg169-b262-d2048-262x16dirmean-u64-a | train54 | R18 | TM | D15 | d2048 | ctx262k | F521 | K99/224948 | succeeded |
| cg169-b262-d2048-262x16g-u32-a | eval11 | R20 | M | D15 | d2048 | ctx262k | F418 | K102/224916 | succeeded |
| cg169-b262-d2048-262x16g-u32-ih-a | eval11 | R20 | M | D15 | d2048 | ctx262k | F329 | K102/224916 | succeeded |
| cg169-b262-d2048-262x16ih-u128-a | eval11 | R20 | M | D15 | d2048 | ctx262k | F329 | K100/225012 | succeeded |
| cg169-b262-d2048-262x16ih-u16-a | eval11 | R20 | M | D15 | d2048 | ctx262k | F329 | K103/224900 | succeeded |
| cg169-b262-d2048-262x16ih-u32-a | eval11 | R20 | M | D15 | d2048 | ctx262k | F329 | K103/224916 | succeeded |
| cg169-b262-d2048-262x16ih-u64-a | eval11 | R20 | M | D15 | d2048 | ctx262k | F329 | K100/224948 | succeeded |
| cg169-b262-d2048-262x16ih-u8-a | eval11 | R20 | M | D15 | d2048 | ctx262k | F329 | K103/224892 | succeeded |
| cg169-b262-d2048-262x16ihmean-u128-a | train54 | R18 | TM | D15 | d2048 | ctx262k | F526 | K100/225012 | succeeded |
| cg169-b262-d2048-262x16q-u128-a | eval11 | R20 | M | D15 | d2048 | ctx262k | F329 | K101/225012 | succeeded |
| cg169-b262-d2048-262x16q-u16-a | eval11 | R20 | M | D15 | d2048 | ctx262k | F329 | K101/224900 | succeeded |
| cg169-b262-d2048-262x16q-u256-a | eval11 | R20 | M | D15 | d2048 | ctx262k | F329 | K101/225140 | succeeded |
| cg169-b262-d2048-262x16q-u32-a | eval11 | R20 | M | D15 | d2048 | ctx262k | F329 | K101/224916 | succeeded |
| cg169-b262-d2048-262x16q-u64-a | eval11 | R20 | M | D15 | d2048 | ctx262k | F329 | K101/224948 | succeeded |
| cg169-b262-d2048-262x16q-u8-a | eval11 | R20 | M | D15 | d2048 | ctx262k | F329 | K101/224892 | succeeded |
| cg169-b262-d2048-262x4-u32-a | eval11 | R20 | M | D15 | d2048 | ctx262k | – | K104/224916 | succeeded |
| cg169-b262-d2048-262x4-u32-ih-a | eval11 | R20 | M | D15 | d2048 | ctx262k | F329 | K104/224916 | succeeded |
| cg169-b262-d2048-65dir-a | eval11 | R18 | M | D15 | d2048 | ctx262k | F329 | K108/224884 | succeeded |
| cg169-b262-d2048-65dir-u4352-a | eval11 | R18 | M | D15 | d2048 | ctx262k | F329 | K112/225140 | succeeded |
| cg169-b262-d2048-65dir-u4608-a | eval11 | R18 | M | D15 | d2048 | ctx262k | F329 | K112/225396 | succeeded |
| cg169-b262-d2048-65er-a | eval11 | R20 | M | D15 | d2048 | ctx262k | F359 | K107/224884 | succeeded |
| cg169-b262-d2048-65ih-a | eval11 | R20 | M | D15 | d2048 | ctx262k | F329 | K107/224884 | succeeded |
| cg169-b262-d2048-65ih-recentn125-a | train34 | R20 | M | D15 | d2048 | ctx262k | F337 | K107/224884 | succeeded |
| cg169-b262-d2048-65ih-recentp125-a | train34 | R20 | M | D15 | d2048 | ctx262k | F338 | K107/224884 | succeeded |
| cg169-b262-d2048-65ih-slope0-a | eval20 | R20 | M | D15 | d2048 | ctx262k | F356 | K107/224884 | succeeded |
| cg169-b262-d2048-65ih-slope100-a | eval20 | R20 | M | D15 | d2048 | ctx262k | F357 | K107/224884 | succeeded |
| cg169-b262-d2048-65ih-slope300-a | eval20 | R20 | M | D15 | d2048 | ctx262k | F358 | K107/224884 | succeeded |
| cg169-b262-d2048-65l200-a | eval11 | R20 | M | D15 | d2048 | ctx262k | F418 | K107/224884 | succeeded |
| cg169-b262-d2048-65matched-u128-a | train57 | R18 | M | D15 | d2048 | ctx262k | F340 | K109/225189 | succeeded |
| cg169-b262-d2048-65matched-u64-a | train57 | R18 | M | D15 | d2048 | ctx262k | F340 | K109/225037 | succeeded |
| cg169-b262-d2048-65matchedmean-u128-a | train57 | R18 | TM | D15 | d2048 | ctx262k | F535 | K109/225189 | succeeded |
| cg169-b262-d2048-65matchedmean-u64-a | train57 | R18 | TM | D15 | d2048 | ctx262k | F531 | K109/225037 | succeeded |
| cg169-b262-d2048-65pub-a | eval11 | R20 | M | D15 | d2048 | ctx262k | F417 | K107/224884 | succeeded |
| cg169-b262-d2048-65x16g-u512-a | eval11 | R20 | M | D15 | d2048 | ctx65k | F329 | K111/223348 | succeeded |
| cg169-b262-d2048-65x4-u512-a | eval11 | R20 | M | D15 | d2048 | ctx65k | – | K116/223348 | succeeded |
| cg169-b262-d2048-65x4l-u512-a | eval11 | R20 | M | D15 | d2048 | ctx65k | F79 | K116/223348 | succeeded |
| cg169-b262-d512-262-a | eval11 | R40 | M | D15 | d512 | ctx262k | – | – | succeeded |
| cg169-b262-d512-262x16g-u16-a | eval11 | R40 | M | D15 | d512 | ctx262k | F418 | K134/5283 | succeeded |
| cg169-b262-d512-262x16g-u32-a | eval11 | R40 | M | D15 | d512 | ctx262k | F418 | K134/5299 | succeeded |
| cg169-b262-d512-262x16g-u33-a | eval11 | R40 | M | D15 | d512 | ctx262k | F418 | K134/5300 | succeeded |
| cg169-b262-d512-262x16g-u4-a | eval11 | R40 | M | D15 | d512 | ctx262k | F418 | K134/5271 | succeeded |
| cg169-b262-d512-262x16g-u8-a | eval11 | R40 | M | D15 | d512 | ctx262k | F418 | K134/5275 | succeeded |
| cg169-b262-d512-262x4-u16-a | eval11 | R40 | M | D15 | d512 | ctx262k | – | K135/5283 | succeeded |
| cg169-b262-d512-262x4-u32-a | eval11 | R40 | M | D15 | d512 | ctx262k | – | K135/5299 | succeeded |
| cg169-b262-d512-262x4-u33-a | eval11 | R40 | M | D15 | d512 | ctx262k | – | K135/5300 | succeeded |
| cg169-b262-d512-262x4-u4-a | eval11 | R40 | M | D15 | d512 | ctx262k | – | K135/5271 | succeeded |
| cg169-b262-d512-262x4-u8-a | eval11 | R40 | M | D15 | d512 | ctx262k | – | K135/5275 | succeeded |
| cg169-b262-d512-65-a | eval11 | R40 | M | D15 | d512 | ctx65k | – | – | succeeded |
| cg169-b262-d512-65l200-a | eval11 | R40 | M | D15 | d512 | ctx65k | F418 | – | succeeded |
| cg169-b262-d512-65pub-a | eval11 | R40 | M | D15 | d512 | ctx65k | F417 | – | succeeded |
| cg169-b262-d768-262-a | eval11 | R40 | M | D15 | d768 | ctx262k | – | – | succeeded |
| cg169-b262-d768-262x16chunk-u64-a | train56 | R24 | M | D15 | d768 | ctx262k | F340 | K149/11740 | succeeded |
| cg169-b262-d768-262x16chunkmean-u64-a | train56 | R24 | TM | D15 | d768 | ctx262k | F487 | K149/11740 | succeeded |
| cg169-b262-d768-262x16contrast-u64-g125-a | train58 | R28 | HC | D15 | d768 | ctx262k | F491 | K152/11740 | succeeded |
| cg169-b262-d768-262x16contrast-u64-g150-a | train58 | R28 | HC | D15 | d768 | ctx262k | F494 | K152/11740 | succeeded |
| cg169-b262-d768-262x16contrast-u64-g200-a | train58 | R28 | HC | D15 | d768 | ctx262k | F496 | K152/11740 | succeeded |
| cg169-b262-d768-262x16contrast-u64-g50-a | train58 | R28 | HC | D15 | d768 | ctx262k | F489 | K152/11740 | succeeded |
| cg169-b262-d768-262x16dir-u1-a | eval11 | R36 | M | D15 | d768 | ctx262k | F329 | K152/11677 | succeeded |
| cg169-b262-d768-262x16dir-u16-a | eval11 | R36 | M | D15 | d768 | ctx262k | F329 | K152/11692 | succeeded |
| cg169-b262-d768-262x16dir-u2-a | eval11 | R36 | M | D15 | d768 | ctx262k | F329 | K152/11678 | succeeded |
| cg169-b262-d768-262x16dir-u32-a | eval11 | R36 | M | D15 | d768 | ctx262k | F329 | K152/11708 | succeeded |
| cg169-b262-d768-262x16dir-u4-a | eval11 | R36 | M | D15 | d768 | ctx262k | F329 | K152/11680 | succeeded |
| cg169-b262-d768-262x16dir-u64-a | eval11 | R36 | M | D15 | d768 | ctx262k | F329 | K152/11740 | succeeded |
| cg169-b262-d768-262x16dir-u8-a | eval11 | R36 | M | D15 | d768 | ctx262k | F329 | K152/11684 | succeeded |
| cg169-b262-d768-262x16dir-u95-a | eval11 | R36 | M | D15 | d768 | ctx262k | F329 | K152/11771 | succeeded |
| cg169-b262-d768-262x16dirmean-u64-a | train54 | R24 | TM | D15 | d768 | ctx262k | F487 | K152/11740 | succeeded |
| cg169-b262-d768-262x16g-u16-a | eval11 | R40 | M | D15 | d768 | ctx262k | F418 | K153/15319 | succeeded |
| cg169-b262-d768-262x16g-u32-a | eval11 | R40 | M | D15 | d768 | ctx262k | F418 | K153/15335 | succeeded |
| cg169-b262-d768-262x16g-u4-a | eval11 | R40 | M | D15 | d768 | ctx262k | F418 | K153/15307 | succeeded |
| cg169-b262-d768-262x16g-u64-a | eval11 | R40 | M | D15 | d768 | ctx262k | F418 | K153/15367 | succeeded |
| cg169-b262-d768-262x16g-u8-a | eval11 | R40 | M | D15 | d768 | ctx262k | F418 | K153/15311 | succeeded |
| cg169-b262-d768-262x16g-u95-a | eval11 | R40 | M | D15 | d768 | ctx262k | F418 | K153/15398 | succeeded |
| cg169-b262-d768-262x16reverse-u64-a | train69 | R24 | M | D15 | d768 | ctx262k | F340 | K200/11791 | succeeded |
| cg169-b262-d768-262x16reversealignedmean-u64-a | train69 | R24 | TM | D15 | d768 | ctx262k | F498 | K200/11791 | succeeded |
| cg169-b262-d768-262x16reversemean-u64-a | train69 | R24 | TM | D15 | d768 | ctx262k | F509 | K200/11791 | succeeded |
| cg169-b262-d768-262x16split-u64-a | train61 | R24 | M | D15 | d768 | ctx262k | F340 | K148/11791 | succeeded |
| cg169-b262-d768-262x16splitalignedmean-u64-a | train62 | R24 | TM | D15 | d768 | ctx262k | F503 | K148/11791 | succeeded |
| cg169-b262-d768-262x16splitmean-u64-a | train61 | R24 | TM | D15 | d768 | ctx262k | F512 | K148/11791 | succeeded |
| cg169-b262-d768-262x16transfer-u64-cut-g100-a | train60 | R28 | HT | D15 | d768 | ctx262k | F481 | K152/11740 | succeeded |
| cg169-b262-d768-262x16transfer-u64-cut-g50-a | train60 | R28 | HT | D15 | d768 | ctx262k | F478 | K152/11740 | succeeded |
| cg169-b262-d768-262x16transfer-u64-matched-g50-a | train60 | R28 | HT | D15 | d768 | ctx262k | F484 | K152/11740 | succeeded |
| cg169-b262-d768-262x4-u16-a | eval11 | R40 | M | D15 | d768 | ctx262k | – | K154/15319 | succeeded |
| cg169-b262-d768-262x4-u32-a | eval11 | R40 | M | D15 | d768 | ctx262k | – | K154/15335 | succeeded |
| cg169-b262-d768-262x4-u4-a | eval11 | R40 | M | D15 | d768 | ctx262k | – | K154/15307 | succeeded |
| cg169-b262-d768-262x4-u64-a | eval11 | R40 | M | D15 | d768 | ctx262k | – | K154/15367 | succeeded |
| cg169-b262-d768-262x4-u8-a | eval11 | R40 | M | D15 | d768 | ctx262k | – | K154/15311 | succeeded |
| cg169-b262-d768-262x4-u95-a | eval11 | R40 | M | D15 | d768 | ctx262k | – | K154/15398 | succeeded |
| cg169-b262-d768-65-a | eval11 | R40 | M | D15 | d768 | ctx65k | – | – | succeeded |
| cg169-b262-d768-65dir-a | eval11 | R36 | M | D15 | d768 | ctx262k | F329 | K199/11676 | succeeded |
| cg169-b262-d768-65dir-u384-a | eval11 | R36 | M | D15 | d768 | ctx262k | F329 | K199/11804 | succeeded |
| cg169-b262-d768-65dir-u512-a | eval11 | R36 | M | D15 | d768 | ctx262k | F329 | K199/11932 | succeeded |
| cg169-b262-d768-65dir-u768-a | eval11 | R36 | M | D15 | d768 | ctx262k | F329 | K199/12188 | succeeded |
| cg169-b262-d768-65l200-a | eval11 | R40 | M | D15 | d768 | ctx65k | F418 | – | succeeded |
| cg169-b262-d768-65matched-u64-a | train57 | R24 | M | D15 | d768 | ctx262k | F340 | K193/11842 | succeeded |
| cg169-b262-d768-65matchedmean-u64-a | train57 | R24 | TM | D15 | d768 | ctx262k | F506 | K193/11842 | succeeded |
| cg169-b262-d768-65pub-a | eval11 | R40 | M | D15 | d768 | ctx65k | F417 | – | succeeded |
| cg169-b262-q2b-tok | eval19 | R41 | M | D15 | 2B | qwen | F434 | – | succeeded |
| cg169-b262-q35-a | eval11 | R17 | M | D15 | 35B-A3B | qwen | F09 | – | failed |
| cg169-b262-q35-b | eval19 | R17 | M | D15 | 35B-A3B | qwen | F09 | – | succeeded |
| cg169-bias65-d1024-65x16gr-u1024-a | bias1 | R40 | B | D02 | d1024 | ctx65k | F375 | K21/40536 | succeeded |
| cg169-bias65-d2048-65x16gr-u512-a | bias1 | R20 | B | D02 | d2048 | ctx65k | F375 | K111/223348 | succeeded |
| cg169-bias65-d2048-65x4-u512-a | bias1 | R20 | B | D02 | d2048 | ctx65k | F438 | K116/223348 | succeeded |
| cg169-bias65-d768-65x4gr-u128-a | bias1 | R40 | B | D02 | d768 | ctx65k | F375 | K204/14897 | succeeded |
| cg169-biasa65-d2048-65x16gr-u512-a | bias1 | R20 | B | D03 | d2048 | ctx65k | F367 | K111/223348 | succeeded |
| cg169-biasa65-d2048-65x4-u512-a | bias1 | R20 | B | D03 | d2048 | ctx65k | F426 | K116/223348 | succeeded |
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
| cg169-cache65-d1024-65x16gr-u1024-a | cache3 | R40 | M | D02 | d1024 | ctx65k | F365 | K21/40536 | succeeded |
| cg169-cache65-d1024-65x4-u1024-a | cache3 | R40 | M | D02 | d1024 | ctx65k | F26 | K51/40536 | succeeded |
| cg169-cache65-d2048-65x16gr-u512-a | cache3 | R20 | M | D02 | d2048 | ctx65k | F365 | K111/223348 | succeeded |
| cg169-cache65-d2048-65x4-u512-a | cache3 | R20 | M | D02 | d2048 | ctx65k | F26 | K116/223348 | succeeded |
| cg169-cache65-d768-65x4gr-u128-a | cache1 | R40 | M | D02 | d768 | ctx65k | F365 | K204/14897 | failed |
| cg169-cache65-d768-65x4gr-u128-b | cache2 | R40 | M | D02 | d768 | ctx65k | F365 | K204/14897 | failed |
| cg169-cache65-d768-65x4gr-u128-c | cache3 | R40 | M | D02 | d768 | ctx65k | F365 | K204/14897 | succeeded |
| cg169-checkbias65-d1024-65x16gr-u1024-a | bias2 | R40 | V | D02 | d1024 | ctx65k | F374 | K21/40536 | succeeded |
| cg169-checkbias65-d2048-65x16gr-u512-a | bias2 | R20 | V | D02 | d2048 | ctx65k | F374 | K111/223348 | succeeded |
| cg169-checkbias65-d768-65x4gr-u128-a | bias2 | R40 | V | D02 | d768 | ctx65k | F374 | K204/14897 | succeeded |
| cg169-checkbiasc65-d1024-65x16gr-u1024-fg0 | bias6 | R40 | Y | D02 | d1024 | ctx65k | F391 | K21/40536 | succeeded |
| cg169-checkbiasc65-d2048-65x16gr-u512-fg0 | bias6 | R20 | Y | D02 | d2048 | ctx65k | F391 | K111/223348 | succeeded |
| cg169-checkbiasc65-d2048-65x16gr-u512-g0 | bias5 | R20 | Y | D02 | d2048 | ctx65k | F391 | K111/223348 | succeeded |
| cg169-checkbiasc65-d768-65x4gr-u128-fg0 | bias6 | R40 | Y | D02 | d768 | ctx65k | F391 | K204/14897 | succeeded |
| cg169-checkbiasc65-d768-65x4gr-u128-g0 | bias5 | R40 | Y | D02 | d768 | ctx65k | F391 | K204/14897 | failed |
| cg169-checkcache-d2048-16gr-u512-a | cache4 | R20 | K | D02 | d2048 | ctx65k | F374 | K111/223348 | succeeded |
| cg169-checkcache-d768-4gr-u128-a | cache4 | R40 | K | D02 | d768 | ctx65k | F374 | K204/14897 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-a | bias3 | R40 | D | D02 | d1024 | ctx65k | F375 | K21/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-fg0 | bias6 | R40 | D | D02 | d1024 | ctx65k | F376 | K21/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-g0 | bias4 | R40 | D | D02 | d1024 | ctx65k | F376 | K21/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-g4 | bias4 | R40 | D | D02 | d1024 | ctx65k | F388 | K21/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-t32 | bias4 | R40 | D | D02 | d1024 | ctx65k | F389 | K21/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-t8 | bias4 | R40 | D | D02 | d1024 | ctx65k | F390 | K21/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u1024-tok | bias7 | R40 | D | D02 | d1024 | ctx65k | F378 | K21/40536 | succeeded |
| cg169-cond65-d1024-65x16gr-u128-tok | bias7 | R40 | D | D02 | d1024 | ctx65k | F378 | K30/39640 | succeeded |
| cg169-cond65-d1024-65x16gr-u256-tok | bias7 | R40 | D | D02 | d1024 | ctx65k | F378 | K21/39768 | succeeded |
| cg169-cond65-d1024-65x16gr-u512-tok | bias7 | R40 | D | D02 | d1024 | ctx65k | F378 | K21/40024 | succeeded |
| cg169-cond65-d1024-65x16gsr-u1429-tok | bias6 | R40 | D | D02 | d1024 | ctx65k | F378 | K33/40941 | succeeded |
| cg169-cond65-d1024-65x4s-u1429-tok | bias7 | R40 | D | D02 | d1024 | ctx65k | F441 | K56/40941 | succeeded |
| cg169-cond65-d2048-65x16g-u1024-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F348 | K107/223860 | succeeded |
| cg169-cond65-d2048-65x16g-u2048-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F348 | K107/224884 | succeeded |
| cg169-cond65-d2048-65x16g-u512-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F348 | K111/223348 | succeeded |
| cg169-cond65-d2048-65x16gd4k-u1024-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F348 | K105/221812 | succeeded |
| cg169-cond65-d2048-65x16gd4k-u1850-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F348 | K105/222638 | succeeded |
| cg169-cond65-d2048-65x16gd4k-u2048-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F348 | K105/222836 | succeeded |
| cg169-cond65-d2048-65x16gd4k-u2362-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F348 | K108/223150 | succeeded |
| cg169-cond65-d2048-65x16gd4k-u3072-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F348 | K108/223860 | succeeded |
| cg169-cond65-d2048-65x16gd4k-u3386-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F348 | K108/224174 | succeeded |
| cg169-cond65-d2048-65x16gd4k-u4096-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F348 | K108/224884 | succeeded |
| cg169-cond65-d2048-65x16gd4k-u512-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F348 | K105/221300 | succeeded |
| cg169-cond65-d2048-65x16gr-u1024-tok | bias7 | R20 | D | D02 | d2048 | ctx65k | F378 | K107/223860 | succeeded |
| cg169-cond65-d2048-65x16gr-u128-tok | bias7 | R20 | D | D02 | d2048 | ctx65k | F378 | K111/222964 | succeeded |
| cg169-cond65-d2048-65x16gr-u2048-tok | bias7 | R20 | D | D02 | d2048 | ctx65k | F378 | K107/224884 | succeeded |
| cg169-cond65-d2048-65x16gr-u256-tok | bias7 | R20 | D | D02 | d2048 | ctx65k | F378 | K111/223092 | succeeded |
| cg169-cond65-d2048-65x16gr-u512-a | bias4 | R20 | D | D02 | d2048 | ctx65k | F375 | K111/223348 | succeeded |
| cg169-cond65-d2048-65x16gr-u512-fg0 | bias6 | R20 | D | D02 | d2048 | ctx65k | F376 | K111/223348 | succeeded |
| cg169-cond65-d2048-65x16gr-u512-g0 | bias4 | R20 | D | D02 | d2048 | ctx65k | F376 | K111/223348 | succeeded |
| cg169-cond65-d2048-65x16gr-u512-tok | bias6 | R20 | D | D02 | d2048 | ctx65k | F378 | K111/223348 | succeeded |
| cg169-cond65-d2048-65x4-u1024-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F440 | K115/223860 | succeeded |
| cg169-cond65-d2048-65x4-u2048-tok | train34 | R20 | D | D02 | d2048 | ctx65k | F440 | K115/224884 | succeeded |
| cg169-cond65-d2048-65x4-u512-a | bias4 | R20 | D | D02 | d2048 | ctx65k | F438 | K116/223348 | succeeded |
| cg169-cond65-d2048-65x4-u512-fg0 | bias6 | R20 | D | D02 | d2048 | ctx65k | F439 | K116/223348 | succeeded |
| cg169-cond65-d2048-65x4-u512-g0 | bias4 | R20 | D | D02 | d2048 | ctx65k | F439 | K116/223348 | succeeded |
| cg169-cond65-d2048-65x4-u512-tok | bias6 | R20 | D | D02 | d2048 | ctx65k | F441 | K116/223348 | succeeded |
| cg169-cond65-d768-65x16gr-u128-tok | bias7 | R40 | D | D02 | d768 | ctx65k | F378 | K175/14897 | succeeded |
| cg169-cond65-d768-65x16gr-u256-tok | bias7 | R40 | D | D02 | d768 | ctx65k | F378 | K192/15025 | succeeded |
| cg169-cond65-d768-65x16gr-u512-ent25 | bias9 | R40 | D | D02 | d768 | ctx65k | F377 | K196/15281 | succeeded |
| cg169-cond65-d768-65x16gr-u512-tok | bias7 | R40 | D | D02 | d768 | ctx65k | F378 | K196/15281 | succeeded |
| cg169-cond65-d768-65x16gr-u534-tok | bias6 | R40 | D | D02 | d768 | ctx65k | F378 | K196/15303 | succeeded |
| cg169-cond65-d768-65x4-u534-tok | bias7 | R40 | D | D02 | d768 | ctx65k | F441 | K215/15303 | succeeded |
| cg169-cond65-d768-65x4gr-u128-a | bias3 | R40 | D | D02 | d768 | ctx65k | F375 | K204/14897 | succeeded |
| cg169-cond65-d768-65x4gr-u128-fg0 | bias6 | R40 | D | D02 | d768 | ctx65k | F376 | K204/14897 | succeeded |
| cg169-cond65-d768-65x4gr-u128-g0 | bias4 | R40 | D | D02 | d768 | ctx65k | F376 | K204/14897 | succeeded |
| cg169-cond65-d768-65x4gr-u128-g4 | bias4 | R40 | D | D02 | d768 | ctx65k | F388 | K204/14897 | succeeded |
| cg169-cond65-d768-65x4gr-u128-t32 | bias4 | R40 | D | D02 | d768 | ctx65k | F389 | K204/14897 | succeeded |
| cg169-cond65-d768-65x4gr-u128-t8 | bias4 | R40 | D | D02 | d768 | ctx65k | F390 | K204/14897 | succeeded |
| cg169-condb262-d1536-262x4-u256-a | eval19 | R34 | D | D15 | d1536 | ctx262k | F433 | K73/121887 | succeeded |
| cg169-condb262-d2048-65ih-a | eval19 | R21 | D | D15 | d2048 | ctx262k | F346 | K107/224884 | succeeded |
| cg169-condcrossbooks262-d2048-262x16dir-u128-tok | train54 | R18 | D | D07 | d2048 | ctx262k | F342 | K99/225012 | succeeded |
| cg169-condcrossbooks262-d2048-262x16dir-u64-tok | train54 | R18 | D | D07 | d2048 | ctx262k | F342 | K99/224948 | succeeded |
| cg169-condcrossbooks262-d2048-262x16dirmean-u128-tok | train54 | R18 | TM | D07 | d2048 | ctx262k | F527 | K99/225012 | succeeded |
| cg169-condcrossbooks262-d2048-262x16dirmean-u64-tok | train54 | R18 | TM | D07 | d2048 | ctx262k | F522 | K99/224948 | succeeded |
| cg169-condcrossbooks262-d2048-262x16ih-u128-all62-tok | train51 | R18 | Z | D07 | d2048 | ctx262k | F99 | K100/225012 | succeeded |
| cg169-condcrossbooks262-d2048-262x16ihmean-u128-tok | train54 | R18 | TM | D07 | d2048 | ctx262k | F527 | K100/225012 | succeeded |
| cg169-condcrossbooks262-d2048-65dir-tok | train54 | R18 | D | D07 | d2048 | ctx262k | F342 | K108/224884 | succeeded |
| cg169-condcrossbooks262-d2048-65ih-tok | train34 | R20 | D | D07 | d2048 | ctx262k | F344 | K107/224884 | succeeded |
| cg169-condcrossbooks65-d2048-65x16g-u1024-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F345 | K107/223860 | succeeded |
| cg169-condcrossbooks65-d2048-65x16g-u2048-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F345 | K107/224884 | succeeded |
| cg169-condcrossbooks65-d2048-65x16g-u512-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F345 | K111/223348 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u1850-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F345 | K105/222638 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u2048-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F345 | K105/222836 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u2362-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F345 | K108/223150 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u3072-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F345 | K108/223860 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u3386-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F345 | K108/224174 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u4096-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F345 | K108/224884 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u4352-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F345 | K112/225140 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u4608-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F345 | K112/225396 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u4864-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F345 | K112/225652 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u512-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F345 | K105/221300 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u5120-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F345 | K112/225908 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u5376-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F345 | K112/226164 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u5632-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F345 | K112/226420 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u5888-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F345 | K112/226676 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4k-u6144-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F345 | K112/226932 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gd4kmean-u4096-tok | train51 | R18 | TM | D10 | d2048 | ctx65k | F515 | K108/224884 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gr-u1024-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F369 | K107/223860 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gr-u2048-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F369 | K107/224884 | succeeded |
| cg169-condcrossbooks65-d2048-65x16gr-u512-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F369 | K111/223348 | succeeded |
| cg169-condcrossbooks65-d2048-65x4-u1024-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F432 | K115/223860 | succeeded |
| cg169-condcrossbooks65-d2048-65x4-u2048-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F432 | K115/224884 | succeeded |
| cg169-condcrossbooks65-d2048-65x4-u512-tok | train34 | R20 | D | D10 | d2048 | ctx65k | F432 | K116/223348 | succeeded |
| cg169-condfresh262-d2048-262x16ih-u128-all62-tok | train51 | R18 | Z | D11 | d2048 | ctx262k | F100 | K100/225012 | succeeded |
| cg169-condfresh262-d2048-262x16ihmean-u128-tok | train54 | R18 | TM | D11 | d2048 | ctx262k | F528 | K100/225012 | succeeded |
| cg169-condfresh262-d2048-65dir-tok | train54 | R18 | D | D11 | d2048 | ctx262k | F351 | K108/224884 | succeeded |
| cg169-condfresh262-d2048-65ih-tok | train51 | R18 | D | D11 | d2048 | ctx262k | F354 | K107/224884 | succeeded |
| cg169-condfresh65-d2048-65x16gd4k-u4096-tok | train51 | R18 | D | D12 | d2048 | ctx65k | F355 | K108/224884 | succeeded |
| cg169-condfresh65-d2048-65x16gd4k-u4608-tok | train56 | R18 | D | D12 | d2048 | ctx65k | F355 | K112/225396 | succeeded |
| cg169-condfresh65-d2048-65x16gd4k-u5120-tok | train56 | R18 | D | D12 | d2048 | ctx65k | F355 | K112/225908 | succeeded |
| cg169-condfresh65-d2048-65x16gd4k-u5632-tok | train56 | R18 | D | D12 | d2048 | ctx65k | F355 | K112/226420 | succeeded |
| cg169-condfresh65-d2048-65x16gd4k-u6144-tok | train56 | R18 | D | D12 | d2048 | ctx65k | F355 | K112/226932 | succeeded |
| cg169-condfresh65-d2048-65x16gd4kmean-u4096-tok | train51 | R18 | TM | D12 | d2048 | ctx65k | F518 | K108/224884 | succeeded |
| cg169-condfresh65-d2048-65x16gd4kmean-u5120-tok | train56 | R18 | TM | D12 | d2048 | ctx65k | F542 | K112/225908 | succeeded |
| cg169-condfresh65-d2048-65x16gd4kmean-u6144-tok | train56 | R18 | TM | D12 | d2048 | ctx65k | F548 | K112/226932 | succeeded |
| cg169-condh65-d1024-65x16gsr-u1429-tok | bias7 | R40 | D | D14 | d1024 | ctx65k | F371 | K33/40941 | succeeded |
| cg169-condh65-d1024-65x4s-u1429-tok | bias7 | R40 | D | D14 | d1024 | ctx65k | F436 | K56/40941 | succeeded |
| cg169-condh65-d2048-65x16gr-u1024-tok | bias7 | R20 | D | D14 | d2048 | ctx65k | F371 | K107/223860 | succeeded |
| cg169-condh65-d2048-65x16gr-u128-tok | bias7 | R20 | D | D14 | d2048 | ctx65k | F371 | K111/222964 | succeeded |
| cg169-condh65-d2048-65x16gr-u2048-tok | bias7 | R20 | D | D14 | d2048 | ctx65k | F371 | K107/224884 | succeeded |
| cg169-condh65-d2048-65x16gr-u512-tok | bias7 | R20 | D | D14 | d2048 | ctx65k | F371 | K111/223348 | succeeded |
| cg169-condh65-d2048-65x4-u512-tok | bias7 | R20 | D | D14 | d2048 | ctx65k | F436 | K116/223348 | succeeded |
| cg169-condh65-d768-65x16gr-u534-tok | bias7 | R40 | D | D14 | d768 | ctx65k | F371 | K196/15303 | succeeded |
| cg169-condh65-d768-65x4-u534-tok | bias7 | R40 | D | D14 | d768 | ctx65k | F436 | K215/15303 | succeeded |
| cg169-condnewbooks262-d2048-262x16ih-u128-all62-tok | train51 | R18 | Z | D16 | d2048 | ctx262k | F99 | K100/225012 | succeeded |
| cg169-condnewbooks262-d2048-262x16ihmean-u128-tok | train54 | R18 | TM | D16 | d2048 | ctx262k | F527 | K100/225012 | succeeded |
| cg169-condnewbooks262-d2048-65dir-tok | train54 | R18 | D | D16 | d2048 | ctx262k | F342 | K108/224884 | succeeded |
| cg169-condnewbooks262-d2048-65ih-tok | train51 | R18 | D | D16 | d2048 | ctx262k | F344 | K107/224884 | succeeded |
| cg169-condnewbooks65-d2048-65x16gd4k-u4096-tok | train51 | R18 | D | D17 | d2048 | ctx65k | F345 | K108/224884 | succeeded |
| cg169-condnewbooks65-d2048-65x16gd4k-u4608-tok | train56 | R18 | D | D17 | d2048 | ctx65k | F345 | K112/225396 | succeeded |
| cg169-condnewbooks65-d2048-65x16gd4k-u5120-tok | train56 | R18 | D | D17 | d2048 | ctx65k | F345 | K112/225908 | succeeded |
| cg169-condnewbooks65-d2048-65x16gd4k-u5632-tok | train56 | R18 | D | D17 | d2048 | ctx65k | F345 | K112/226420 | succeeded |
| cg169-condnewbooks65-d2048-65x16gd4k-u6144-tok | train56 | R18 | D | D17 | d2048 | ctx65k | F345 | K112/226932 | succeeded |
| cg169-condnewbooks65-d2048-65x16gd4kmean-u4096-tok | train51 | R18 | TM | D17 | d2048 | ctx65k | F515 | K108/224884 | succeeded |
| cg169-condnewbooks65-d2048-65x16gd4kmean-u5120-tok | train56 | R18 | TM | D17 | d2048 | ctx65k | F539 | K112/225908 | succeeded |
| cg169-condnewbooks65-d2048-65x16gd4kmean-u6144-tok | train56 | R18 | TM | D17 | d2048 | ctx65k | F545 | K112/226932 | succeeded |
| cg169-condp65-d1024-65x16gsr-u1429-tok | bias7 | R40 | D | D21 | d1024 | ctx65k | F409 | K33/40941 | succeeded |
| cg169-condp65-d1024-65x4s-u1429-tok | bias7 | R40 | D | D21 | d1024 | ctx65k | F462 | K56/40941 | succeeded |
| cg169-condp65-d2048-65x16gr-u1024-tok | bias7 | R20 | D | D21 | d2048 | ctx65k | F409 | K107/223860 | succeeded |
| cg169-condp65-d2048-65x16gr-u128-tok | bias7 | R20 | D | D21 | d2048 | ctx65k | F409 | K111/222964 | succeeded |
| cg169-condp65-d2048-65x16gr-u2048-tok | bias7 | R20 | D | D21 | d2048 | ctx65k | F409 | K107/224884 | succeeded |
| cg169-condp65-d2048-65x16gr-u512-tok | bias7 | R20 | D | D21 | d2048 | ctx65k | F409 | K111/223348 | succeeded |
| cg169-condp65-d2048-65x4-u512-tok | bias7 | R20 | D | D21 | d2048 | ctx65k | F462 | K116/223348 | succeeded |
| cg169-condp65-d768-65x16gr-u534-tok | bias7 | R40 | D | D21 | d768 | ctx65k | F409 | K196/15303 | succeeded |
| cg169-condp65-d768-65x4-u534-tok | bias7 | R40 | D | D21 | d768 | ctx65k | F462 | K215/15303 | succeeded |
| cg169-condproject262-d2048-262x16dir-u128-tok | train54 | R18 | D | D22 | d2048 | ctx262k | F351 | K99/225012 | succeeded |
| cg169-condproject262-d2048-262x16dir-u64-tok | train54 | R18 | D | D22 | d2048 | ctx262k | F351 | K99/224948 | succeeded |
| cg169-condproject262-d2048-262x16dirmean-u128-tok | train54 | R18 | TM | D22 | d2048 | ctx262k | F528 | K99/225012 | succeeded |
| cg169-condproject262-d2048-262x16dirmean-u64-tok | train54 | R18 | TM | D22 | d2048 | ctx262k | F524 | K99/224948 | succeeded |
| cg169-condproject262-d2048-262x16ih-u128-all62-tok | train51 | R18 | Z | D22 | d2048 | ctx262k | F100 | K100/225012 | succeeded |
| cg169-condproject262-d2048-262x16ihmean-u128-tok | train54 | R18 | TM | D22 | d2048 | ctx262k | F528 | K100/225012 | succeeded |
| cg169-condproject262-d2048-65dir-tok | train54 | R18 | D | D22 | d2048 | ctx262k | F351 | K108/224884 | succeeded |
| cg169-condproject262-d2048-65ih-tok | train34 | R20 | D | D22 | d2048 | ctx262k | F354 | K107/224884 | succeeded |
| cg169-condproject65-d2048-65x16g-u1024-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F355 | K107/223860 | succeeded |
| cg169-condproject65-d2048-65x16g-u2048-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F355 | K107/224884 | succeeded |
| cg169-condproject65-d2048-65x16g-u512-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F355 | K111/223348 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u1850-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F355 | K105/222638 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u2048-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F355 | K105/222836 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u2362-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F355 | K108/223150 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u3072-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F355 | K108/223860 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u3386-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F355 | K108/224174 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u4096-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F355 | K108/224884 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u4352-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F355 | K112/225140 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u4608-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F355 | K112/225396 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u4864-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F355 | K112/225652 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u512-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F355 | K105/221300 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u5120-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F355 | K112/225908 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u5376-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F355 | K112/226164 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u5632-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F355 | K112/226420 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u5888-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F355 | K112/226676 | succeeded |
| cg169-condproject65-d2048-65x16gd4k-u6144-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F355 | K112/226932 | succeeded |
| cg169-condproject65-d2048-65x16gd4kmean-u4096-tok | train51 | R18 | TM | D25 | d2048 | ctx65k | F518 | K108/224884 | succeeded |
| cg169-condproject65-d2048-65x16gr-u1024-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F412 | K107/223860 | succeeded |
| cg169-condproject65-d2048-65x16gr-u2048-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F412 | K107/224884 | succeeded |
| cg169-condproject65-d2048-65x16gr-u512-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F412 | K111/223348 | succeeded |
| cg169-condproject65-d2048-65x4-u1024-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F466 | K115/223860 | succeeded |
| cg169-condproject65-d2048-65x4-u2048-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F466 | K115/224884 | succeeded |
| cg169-condproject65-d2048-65x4-u512-tok | train34 | R20 | D | D25 | d2048 | ctx65k | F466 | K116/223348 | succeeded |
| cg169-condrb262-d2048-65ih-a | eval19 | R21 | D | D26 | d2048 | ctx262k | F344 | K107/224884 | succeeded |
| cg169-cost-d2048-65x16gr-u512-a | train25 | R20 | W | D02 | d2048 | ctx65k | F361 | K111/223348 | succeeded |
| cg169-crossbooks262-d1024-262x16chunk-u64-a | train56 | R28 | M | D07 | d1024 | ctx262k | F339 | K10/31128 | succeeded |
| cg169-crossbooks262-d1024-262x16chunkmean-u64-a | train56 | R28 | TM | D07 | d1024 | ctx262k | F561 | K10/31128 | succeeded |
| cg169-crossbooks262-d1024-262x16contrast-u64-g125-a | train58 | R35 | HC | D07 | d1024 | ctx262k | F564 | K07/31128 | succeeded |
| cg169-crossbooks262-d1024-262x16dir-u128-a | train54 | R28 | M | D07 | d1024 | ctx262k | F339 | K07/31192 | succeeded |
| cg169-crossbooks262-d1024-262x16dir-u16-a | train54 | R28 | M | D07 | d1024 | ctx262k | F339 | K07/31080 | succeeded |
| cg169-crossbooks262-d1024-262x16dir-u2-a | train54 | R28 | M | D07 | d1024 | ctx262k | F339 | K07/31066 | succeeded |
| cg169-crossbooks262-d1024-262x16dir-u254-a | train54 | R28 | M | D07 | d1024 | ctx262k | F339 | K07/31318 | succeeded |
| cg169-crossbooks262-d1024-262x16dir-u32-a | train54 | R28 | M | D07 | d1024 | ctx262k | F339 | K07/31096 | succeeded |
| cg169-crossbooks262-d1024-262x16dir-u4-a | train54 | R28 | M | D07 | d1024 | ctx262k | F339 | K07/31068 | succeeded |
| cg169-crossbooks262-d1024-262x16dir-u64-a | train54 | R28 | M | D07 | d1024 | ctx262k | F339 | K07/31128 | succeeded |
| cg169-crossbooks262-d1024-262x16dir-u8-a | train54 | R28 | M | D07 | d1024 | ctx262k | F339 | K07/31072 | succeeded |
| cg169-crossbooks262-d1024-262x16dirmean-u254-a | train54 | R28 | TM | D07 | d1024 | ctx262k | F581 | K07/31318 | succeeded |
| cg169-crossbooks262-d1024-262x16dirmean-u64-a | train54 | R28 | TM | D07 | d1024 | ctx262k | F561 | K07/31128 | succeeded |
| cg169-crossbooks262-d1024-262x16focus-u64-a | train70 | R28 | M | D07 | d1024 | ctx262k | F339 | K12/31128 | succeeded |
| cg169-crossbooks262-d1024-262x16focusmean-u64-a | train70 | R28 | TM | D07 | d1024 | ctx262k | F561 | K12/31128 | succeeded |
| cg169-crossbooks262-d1024-262x16half-u64-a | train70 | R28 | M | D07 | d1024 | ctx262k | F339 | K11/31128 | succeeded |
| cg169-crossbooks262-d1024-262x16halfmean-u64-a | train70 | R28 | TM | D07 | d1024 | ctx262k | F561 | K11/31128 | succeeded |
| cg169-crossbooks262-d1024-262x16pool-u64-a | train65 | R28 | M | D07 | d1024 | ctx262k | F339 | K13/31128 | succeeded |
| cg169-crossbooks262-d1024-262x16poolmean-u64-a | train65 | R28 | TM | D07 | d1024 | ctx262k | F561 | K13/31128 | succeeded |
| cg169-crossbooks262-d1024-262x16reverse-u64-a | train69 | R28 | M | D07 | d1024 | ctx262k | F339 | K47/31181 | succeeded |
| cg169-crossbooks262-d1024-262x16reversealignedmean-u64-a | train69 | R28 | TM | D07 | d1024 | ctx262k | F566 | K47/31181 | succeeded |
| cg169-crossbooks262-d1024-262x16reversemean-u64-a | train69 | R28 | TM | D07 | d1024 | ctx262k | F584 | K47/31181 | succeeded |
| cg169-crossbooks262-d1024-262x16split-u64-a | train61 | R28 | M | D07 | d1024 | ctx262k | F339 | K09/31181 | succeeded |
| cg169-crossbooks262-d1024-262x16splitalignedlightmean-u64-a | train76 | R28 | SW | D07 | d1024 | ctx262k | F575 | K09/31181 | succeeded |
| cg169-crossbooks262-d1024-262x16splitalignedmean-u44-a | train75 | R29 | TM | D07 | d1024 | ctx262k | F569 | K06/31144 | succeeded |
| cg169-crossbooks262-d1024-262x16splitalignedmean-u64-a | train62 | R28 | TM | D07 | d1024 | ctx262k | F575 | K09/31181 | succeeded |
| cg169-crossbooks262-d1024-262x16splitcutmean-u44-a | train78 | R29 | TM | D07 | d1024 | ctx262k | F569 | K05/31144 | succeeded |
| cg169-crossbooks262-d1024-262x16splitmean-u64-a | train61 | R28 | TM | D07 | d1024 | ctx262k | F587 | K09/31181 | succeeded |
| cg169-crossbooks262-d1024-262x16transfer-u64-cut-g100-a | train60 | R35 | HT | D07 | d1024 | ctx262k | F555 | K07/31128 | succeeded |
| cg169-crossbooks262-d1024-262x16transfer-u64-cut-g50-a | train60 | R35 | HT | D07 | d1024 | ctx262k | F552 | K07/31128 | succeeded |
| cg169-crossbooks262-d1024-262x16transfer-u64-matched-g50-a | train60 | R35 | HT | D07 | d1024 | ctx262k | F558 | K07/31128 | succeeded |
| cg169-crossbooks262-d1024-65dir-a | train54 | R28 | M | D07 | d1024 | ctx262k | F339 | K45/31064 | succeeded |
| cg169-crossbooks262-d1024-65dir-u768-a | train54 | R28 | M | D07 | d1024 | ctx262k | F339 | K45/31320 | succeeded |
| cg169-crossbooks262-d1024-65matched-u22-a | train78 | R29 | M | D07 | d1024 | ctx262k | F339 | K42/31122 | succeeded |
| cg169-crossbooks262-d1024-65matched-u64-a | train57 | R28 | M | D07 | d1024 | ctx262k | F339 | K44/31234 | succeeded |
| cg169-crossbooks262-d1024-65matchedlightmean-u64-a | train76 | R28 | SW | D07 | d1024 | ctx262k | F578 | K44/31234 | succeeded |
| cg169-crossbooks262-d1024-65matchedmean-u44-a | train75 | R29 | TM | D07 | d1024 | ctx262k | F573 | K42/31181 | succeeded |
| cg169-crossbooks262-d1024-65matchedmean-u64-a | train57 | R28 | TM | D07 | d1024 | ctx262k | F578 | K44/31234 | succeeded |
| cg169-crossbooks262-d1536-262x16chunk-u128-a | train56 | R35 | M | D07 | d1536 | ctx262k | F339 | K66/92559 | succeeded |
| cg169-crossbooks262-d1536-262x16chunk-u64-a | train56 | R35 | M | D07 | d1536 | ctx262k | F339 | K66/92495 | succeeded |
| cg169-crossbooks262-d1536-262x16chunkmean-u128-a | train56 | R35 | TM | D07 | d1536 | ctx262k | F623 | K66/92559 | succeeded |
| cg169-crossbooks262-d1536-262x16chunkmean-u64-a | train56 | R35 | TM | D07 | d1536 | ctx262k | F613 | K66/92495 | succeeded |
| cg169-crossbooks262-d1536-262x16contrast-u64-g125-a | train58 | R18 | HC | D07 | d1536 | ctx262k | F616 | K71/92495 | succeeded |
| cg169-crossbooks262-d1536-262x16dir-u128-a | train54 | R35 | M | D07 | d1536 | ctx262k | F339 | K71/92559 | succeeded |
| cg169-crossbooks262-d1536-262x16dir-u16-a | train54 | R35 | M | D07 | d1536 | ctx262k | F339 | K71/92447 | succeeded |
| cg169-crossbooks262-d1536-262x16dir-u256-a | train54 | R35 | M | D07 | d1536 | ctx262k | F339 | K71/92687 | succeeded |
| cg169-crossbooks262-d1536-262x16dir-u32-a | train54 | R35 | M | D07 | d1536 | ctx262k | F339 | K71/92463 | succeeded |
| cg169-crossbooks262-d1536-262x16dir-u4-a | train54 | R35 | M | D07 | d1536 | ctx262k | F339 | K71/92435 | succeeded |
| cg169-crossbooks262-d1536-262x16dir-u512-a | train54 | R35 | M | D07 | d1536 | ctx262k | F339 | K71/92943 | succeeded |
| cg169-crossbooks262-d1536-262x16dir-u64-a | train54 | R35 | M | D07 | d1536 | ctx262k | F339 | K71/92495 | succeeded |
| cg169-crossbooks262-d1536-262x16dir-u754-a | train54 | R35 | M | D07 | d1536 | ctx262k | F339 | K71/93185 | succeeded |
| cg169-crossbooks262-d1536-262x16dir-u8-a | train54 | R35 | M | D07 | d1536 | ctx262k | F339 | K71/92439 | succeeded |
| cg169-crossbooks262-d1536-262x16dirmean-u128-a | train54 | R35 | TM | D07 | d1536 | ctx262k | F623 | K71/92559 | succeeded |
| cg169-crossbooks262-d1536-262x16dirmean-u64-a | train54 | R35 | TM | D07 | d1536 | ctx262k | F613 | K71/92495 | succeeded |
| cg169-crossbooks262-d1536-262x16dirmean-u754-a | train54 | R35 | TM | D07 | d1536 | ctx262k | F653 | K71/93185 | succeeded |
| cg169-crossbooks262-d1536-262x16pool-u64-a | train65 | R35 | M | D07 | d1536 | ctx262k | F339 | K68/92495 | succeeded |
| cg169-crossbooks262-d1536-262x16poolmean-u64-a | train65 | R35 | TM | D07 | d1536 | ctx262k | F613 | K68/92495 | succeeded |
| cg169-crossbooks262-d1536-262x16reverse-u64-a | train69 | R35 | M | D07 | d1536 | ctx262k | F339 | K84/92545 | succeeded |
| cg169-crossbooks262-d1536-262x16reversealignedmean-u64-a | train69 | R35 | TM | D07 | d1536 | ctx262k | F619 | K84/92545 | succeeded |
| cg169-crossbooks262-d1536-262x16reversemean-u64-a | train69 | R35 | TM | D07 | d1536 | ctx262k | F647 | K84/92545 | succeeded |
| cg169-crossbooks262-d1536-262x16split-u128-a | train61 | R35 | M | D07 | d1536 | ctx262k | F339 | K69/92659 | succeeded |
| cg169-crossbooks262-d1536-262x16split-u64-a | train61 | R35 | M | D07 | d1536 | ctx262k | F339 | K67/92545 | succeeded |
| cg169-crossbooks262-d1536-262x16splitalignedlightmean-u128-a | train76 | R35 | SW | D07 | d1536 | ctx262k | F638 | K69/92659 | succeeded |
| cg169-crossbooks262-d1536-262x16splitalignedmean-u128-a | train62 | R35 | TM | D07 | d1536 | ctx262k | F638 | K69/92659 | succeeded |
| cg169-crossbooks262-d1536-262x16splitalignedmean-u64-a | train62 | R35 | TM | D07 | d1536 | ctx262k | F626 | K67/92545 | succeeded |
| cg169-crossbooks262-d1536-262x16splitcutmean-u128-a | train78 | R35 | TM | D07 | d1536 | ctx262k | F638 | K70/92659 | succeeded |
| cg169-crossbooks262-d1536-262x16splitmean-u128-a | train61 | R35 | TM | D07 | d1536 | ctx262k | F659 | K69/92659 | succeeded |
| cg169-crossbooks262-d1536-262x16splitmean-u64-a | train61 | R35 | TM | D07 | d1536 | ctx262k | F650 | K67/92545 | succeeded |
| cg169-crossbooks262-d1536-262x16transfer-u64-cut-g100-a | train60 | R18 | HT | D07 | d1536 | ctx262k | F603 | K71/92495 | succeeded |
| cg169-crossbooks262-d1536-262x16transfer-u64-cut-g50-a | train60 | R18 | HT | D07 | d1536 | ctx262k | F600 | K71/92495 | succeeded |
| cg169-crossbooks262-d1536-262x16transfer-u64-matched-g50-a | train60 | R18 | HT | D07 | d1536 | ctx262k | F606 | K71/92495 | succeeded |
| cg169-crossbooks262-d1536-65dir-a | train54 | R35 | M | D07 | d1536 | ctx262k | F339 | K77/92431 | succeeded |
| cg169-crossbooks262-d1536-65dir-u1792-a | train54 | R35 | M | D07 | d1536 | ctx262k | F339 | K77/92559 | succeeded |
| cg169-crossbooks262-d1536-65dir-u2048-a | train54 | R35 | M | D07 | d1536 | ctx262k | F339 | K77/92815 | succeeded |
| cg169-crossbooks262-d1536-65matched-u128-a | train57 | R35 | M | D07 | d1536 | ctx262k | F339 | K76/92758 | succeeded |
| cg169-crossbooks262-d1536-65matched-u64-a | train57 | R35 | M | D07 | d1536 | ctx262k | F339 | K76/92595 | succeeded |
| cg169-crossbooks262-d1536-65matchedlightmean-u128-a | train76 | R35 | SW | D07 | d1536 | ctx262k | F644 | K76/92758 | succeeded |
| cg169-crossbooks262-d1536-65matchedmean-u128-a | train57 | R35 | TM | D07 | d1536 | ctx262k | F644 | K76/92758 | succeeded |
| cg169-crossbooks262-d1536-65matchedmean-u64-a | train57 | R35 | TM | D07 | d1536 | ctx262k | F634 | K76/92595 | succeeded |
| cg169-crossbooks262-d2048-262x16chunk-u64-a | train60 | R18 | M | D07 | d2048 | ctx262k | F339 | K98/224948 | running |
| cg169-crossbooks262-d2048-262x16chunkmean-u64-a | train60 | R18 | TM | D07 | d2048 | ctx262k | F520 | K98/224948 | running |
| cg169-crossbooks262-d2048-262x16dir-u16-a | train54 | R18 | M | D07 | d2048 | ctx262k | F339 | K99/224900 | succeeded |
| cg169-crossbooks262-d2048-262x16dir-u32-a | train54 | R18 | M | D07 | d2048 | ctx262k | F339 | K99/224916 | succeeded |
| cg169-crossbooks262-d2048-262x16dir-u8-a | train54 | R18 | M | D07 | d2048 | ctx262k | F339 | K99/224892 | succeeded |
| cg169-crossbooks262-d2048-262x16ih-u128-a | eval11 | R20 | M | D07 | d2048 | ctx262k | F329 | K100/225012 | succeeded |
| cg169-crossbooks262-d2048-262x16ih-u32-a | eval11 | R20 | M | D07 | d2048 | ctx262k | F329 | K103/224916 | succeeded |
| cg169-crossbooks262-d2048-65matched-u128-a | train57 | R18 | M | D07 | d2048 | ctx262k | F339 | K109/225189 | succeeded |
| cg169-crossbooks262-d2048-65matched-u64-a | train57 | R18 | M | D07 | d2048 | ctx262k | F339 | K109/225037 | succeeded |
| cg169-crossbooks262-d2048-65matchedmean-u128-a | train57 | R18 | TM | D07 | d2048 | ctx262k | F534 | K109/225189 | succeeded |
| cg169-crossbooks262-d2048-65matchedmean-u64-a | train57 | R18 | TM | D07 | d2048 | ctx262k | F530 | K109/225037 | succeeded |
| cg169-crossbooks262-d768-262x16chunk-u64-a | train56 | R24 | M | D07 | d768 | ctx262k | F339 | K149/11740 | succeeded |
| cg169-crossbooks262-d768-262x16chunkmean-u64-a | train56 | R24 | TM | D07 | d768 | ctx262k | F486 | K149/11740 | succeeded |
| cg169-crossbooks262-d768-262x16contrast-u64-g125-a | train58 | R28 | HC | D07 | d768 | ctx262k | F490 | K152/11740 | succeeded |
| cg169-crossbooks262-d768-262x16contrast-u64-g150-a | train58 | R28 | HC | D07 | d768 | ctx262k | F493 | K152/11740 | succeeded |
| cg169-crossbooks262-d768-262x16dir-u1-a | train54 | R24 | M | D07 | d768 | ctx262k | F339 | K152/11677 | succeeded |
| cg169-crossbooks262-d768-262x16dir-u16-a | train54 | R24 | M | D07 | d768 | ctx262k | F339 | K152/11692 | succeeded |
| cg169-crossbooks262-d768-262x16dir-u2-a | train54 | R24 | M | D07 | d768 | ctx262k | F339 | K152/11678 | succeeded |
| cg169-crossbooks262-d768-262x16dir-u32-a | train54 | R24 | M | D07 | d768 | ctx262k | F339 | K152/11708 | succeeded |
| cg169-crossbooks262-d768-262x16dir-u4-a | train54 | R24 | M | D07 | d768 | ctx262k | F339 | K152/11680 | succeeded |
| cg169-crossbooks262-d768-262x16dir-u64-a | train54 | R24 | M | D07 | d768 | ctx262k | F339 | K152/11740 | succeeded |
| cg169-crossbooks262-d768-262x16dir-u8-a | train54 | R24 | M | D07 | d768 | ctx262k | F339 | K152/11684 | succeeded |
| cg169-crossbooks262-d768-262x16dir-u95-a | train54 | R24 | M | D07 | d768 | ctx262k | F339 | K152/11771 | succeeded |
| cg169-crossbooks262-d768-262x16dirmean-u64-a | train54 | R24 | TM | D07 | d768 | ctx262k | F486 | K152/11740 | succeeded |
| cg169-crossbooks262-d768-262x16dirmean-u95-a | train54 | R24 | TM | D07 | d768 | ctx262k | F500 | K152/11771 | succeeded |
| cg169-crossbooks262-d768-262x16reverse-u64-a | train69 | R24 | M | D07 | d768 | ctx262k | F339 | K200/11791 | succeeded |
| cg169-crossbooks262-d768-262x16reversealignedmean-u64-a | train69 | R24 | TM | D07 | d768 | ctx262k | F497 | K200/11791 | succeeded |
| cg169-crossbooks262-d768-262x16reversemean-u64-a | train69 | R24 | TM | D07 | d768 | ctx262k | F508 | K200/11791 | succeeded |
| cg169-crossbooks262-d768-262x16split-u64-a | train61 | R24 | M | D07 | d768 | ctx262k | F339 | K148/11791 | succeeded |
| cg169-crossbooks262-d768-262x16splitalignedmean-u16-a | train75 | R24 | TM | D07 | d768 | ctx262k | F471 | K150/11705 | succeeded |
| cg169-crossbooks262-d768-262x16splitalignedmean-u64-a | train62 | R24 | TM | D07 | d768 | ctx262k | F502 | K148/11791 | succeeded |
| cg169-crossbooks262-d768-262x16splitcutmean-u16-a | train78 | R24 | TM | D07 | d768 | ctx262k | F471 | K151/11705 | succeeded |
| cg169-crossbooks262-d768-262x16splitmean-u64-a | train61 | R24 | TM | D07 | d768 | ctx262k | F511 | K148/11791 | succeeded |
| cg169-crossbooks262-d768-262x16transfer-u64-cut-g100-a | train60 | R28 | HT | D07 | d768 | ctx262k | F480 | K152/11740 | succeeded |
| cg169-crossbooks262-d768-262x16transfer-u64-cut-g50-a | train60 | R28 | HT | D07 | d768 | ctx262k | F477 | K152/11740 | succeeded |
| cg169-crossbooks262-d768-262x16transfer-u64-matched-g50-a | train60 | R28 | HT | D07 | d768 | ctx262k | F483 | K152/11740 | succeeded |
| cg169-crossbooks262-d768-65dir-a | train54 | R24 | M | D07 | d768 | ctx262k | F339 | K199/11676 | succeeded |
| cg169-crossbooks262-d768-65dir-u384-a | train54 | R24 | M | D07 | d768 | ctx262k | F339 | K199/11804 | succeeded |
| cg169-crossbooks262-d768-65dir-u512-a | train54 | R24 | M | D07 | d768 | ctx262k | F339 | K199/11932 | succeeded |
| cg169-crossbooks262-d768-65matched-u64-a | train57 | R24 | M | D07 | d768 | ctx262k | F339 | K193/11842 | succeeded |
| cg169-crossbooks262-d768-65matched-u8-a | train78 | R24 | M | D07 | d768 | ctx262k | F339 | K190/11697 | succeeded |
| cg169-crossbooks262-d768-65matchedmean-u16-a | train75 | R24 | TM | D07 | d768 | ctx262k | F475 | K190/11718 | succeeded |
| cg169-crossbooks262-d768-65matchedmean-u64-a | train57 | R24 | TM | D07 | d768 | ctx262k | F505 | K193/11842 | succeeded |
| cg169-crossbooks262-q08-tok | eval19 | R41 | M | D07 | 0.8B | qwen | F427 | – | succeeded |
| cg169-crossbooks262-q2b-tok | eval19 | R41 | M | D07 | 2B | qwen | F428 | – | succeeded |
| cg169-crossbooks262-q35-tok | eval19 | R17 | M | D07 | 35B-A3B | qwen | F427 | – | succeeded |
| cg169-crossbooks65-q2b-tok | eval19 | R41 | M | D10 | 2B | qwen | F429 | – | succeeded |
| cg169-e16-d1024-16-a | eval1 | R40 | M | D01 | d1024 | ctx16k | – | – | failed |
| cg169-e16-d1024-16-b | eval2 | R40 | M | D01 | d1024 | ctx16k | F12 | – | succeeded |
| cg169-e16-d1024-262-a | eval1 | R40 | M | D01 | d1024 | ctx262k | – | – | failed |
| cg169-e16-d1024-262-b | eval2 | R40 | M | D01 | d1024 | ctx262k | F12 | – | succeeded |
| cg169-e16-d1024-4-a | eval1 | R40 | M | D01 | d1024 | ctx4k | – | – | failed |
| cg169-e16-d1024-4-b | eval2 | R40 | M | D01 | d1024 | ctx4k | F12 | – | succeeded |
| cg169-e16-d1024-4q148-a | eval1 | R40 | M | D01 | d1024 | ctx4k | F326 | – | failed |
| cg169-e16-d1024-4q148-b | eval2 | R40 | M | D01 | d1024 | ctx4k | F327 | – | succeeded |
| cg169-e16-d1024-65-a | eval1 | R40 | M | D01 | d1024 | ctx65k | – | – | failed |
| cg169-e16-d1024-65-b | eval2 | R40 | M | D01 | d1024 | ctx65k | F12 | – | succeeded |
| cg169-e16-d1536-16-a | eval5 | R32 | M | D01 | d1536 | ctx16k | F12 | – | succeeded |
| cg169-e16-d1536-262-a | eval5 | R32 | M | D01 | d1536 | ctx262k | F12 | – | succeeded |
| cg169-e16-d1536-4-a | eval3 | R32 | M | D01 | d1536 | ctx4k | F12 | – | succeeded |
| cg169-e16-d1536-4q148-a | eval3 | R32 | M | D01 | d1536 | ctx4k | F327 | – | succeeded |
| cg169-e16-d1536-65-a | eval5 | R32 | M | D01 | d1536 | ctx65k | F12 | – | succeeded |
| cg169-e16-d2048-4-a | eval3 | R20 | M | D01 | d2048 | ctx4k | – | – | succeeded |
| cg169-e16-d2048-4q148-a | eval6 | R20 | M | D01 | d2048 | ctx4k | F326 | – | succeeded |
| cg169-e16-d512-16-a | eval1 | R40 | M | D01 | d512 | ctx16k | – | – | succeeded |
| cg169-e16-d512-262-a | eval1 | R40 | M | D01 | d512 | ctx262k | – | – | succeeded |
| cg169-e16-d512-4-a | eval1 | R40 | M | D01 | d512 | ctx4k | – | – | succeeded |
| cg169-e16-d512-4q148-a | eval1 | R40 | M | D01 | d512 | ctx4k | F326 | – | succeeded |
| cg169-e16-d512-65-a | eval1 | R40 | M | D01 | d512 | ctx65k | – | – | succeeded |
| cg169-e16-d768-16-a | eval1 | R40 | M | D01 | d768 | ctx16k | – | – | succeeded |
| cg169-e16-d768-262-a | eval1 | R40 | M | D01 | d768 | ctx262k | – | – | succeeded |
| cg169-e16-d768-4-a | eval1 | R40 | M | D01 | d768 | ctx4k | – | – | succeeded |
| cg169-e16-d768-4q148-a | eval1 | R40 | M | D01 | d768 | ctx4k | F326 | – | succeeded |
| cg169-e16-d768-65-a | eval1 | R40 | M | D01 | d768 | ctx65k | – | – | succeeded |
| cg169-e16-q08-a | eval1 | R42 | M | D01 | 0.8B | qwen | – | – | failed |
| cg169-e16-q08-b | eval1 | R41 | M | D01 | 0.8B | qwen | – | – | failed |
| cg169-e16-q08-c | eval2 | R41 | M | D01 | 0.8B | qwen | – | – | succeeded |
| cg169-e16-q2b-a | eval2 | R27 | M | D01 | 2B | qwen | – | – | succeeded |
| cg169-e16-q35-a | eval7 | R16 | M | D01 | 35B-A3B | qwen | F08 | – | succeeded |
| cg169-e16-q9b-a | eval2 | R27 | M | D01 | 9B | qwen | – | – | succeeded |
| cg169-e65-d1024-16-a | eval4 | R40 | M | D02 | d1024 | ctx16k | F446 | – | succeeded |
| cg169-e65-d1024-262-a | eval4 | R40 | M | D02 | d1024 | ctx262k | F446 | – | succeeded |
| cg169-e65-d1024-4-a | eval4 | R40 | M | D02 | d1024 | ctx4k | F446 | – | succeeded |
| cg169-e65-d1024-65-a | eval4 | R40 | M | D02 | d1024 | ctx65k | F446 | – | succeeded |
| cg169-e65-d1536-16-a | eval5 | R32 | M | D02 | d1536 | ctx16k | F446 | – | succeeded |
| cg169-e65-d1536-262-a | eval5 | R32 | M | D02 | d1536 | ctx262k | F446 | – | succeeded |
| cg169-e65-d1536-4-a | eval4 | R32 | M | D02 | d1536 | ctx4k | F446 | – | succeeded |
| cg169-e65-d1536-65-a | eval5 | R32 | M | D02 | d1536 | ctx65k | F446 | – | succeeded |
| cg169-e65-d2048-4-a | eval4 | R20 | M | D02 | d2048 | ctx4k | F446 | – | succeeded |
| cg169-e65-d512-16-a | eval2 | R40 | M | D02 | d512 | ctx16k | F446 | – | succeeded |
| cg169-e65-d512-262-a | eval2 | R40 | M | D02 | d512 | ctx262k | F446 | – | succeeded |
| cg169-e65-d512-4-a | eval2 | R40 | M | D02 | d512 | ctx4k | F446 | – | succeeded |
| cg169-e65-d512-65-a | eval2 | R40 | M | D02 | d512 | ctx65k | F446 | – | succeeded |
| cg169-e65-d768-16-a | eval2 | R40 | M | D02 | d768 | ctx16k | F446 | – | succeeded |
| cg169-e65-d768-262-a | eval2 | R40 | M | D02 | d768 | ctx262k | F446 | – | succeeded |
| cg169-e65-d768-4-a | eval2 | R40 | M | D02 | d768 | ctx4k | F446 | – | succeeded |
| cg169-e65-d768-65-a | eval2 | R40 | M | D02 | d768 | ctx65k | F446 | – | succeeded |
| cg169-e65-q08-a | eval2 | R41 | M | D02 | 0.8B | qwen | F446 | – | failed |
| cg169-e65-q08-b | eval5 | R41 | M | D02 | 0.8B | qwen | F446 | – | succeeded |
| cg169-e65-q2b-a | eval2 | R41 | M | D02 | 2B | qwen | F446 | – | failed |
| cg169-e65-q2b-b | eval5 | R41 | M | D02 | 2B | qwen | F446 | – | succeeded |
| cg169-e65-q2b-tok | eval11 | R41 | M | D02 | 2B | qwen | F444 | – | succeeded |
| cg169-e65-q35-a | eval11 | R16 | M | D02 | 35B-A3B | qwen | F10 | – | succeeded |
| cg169-e65-q35-tok | eval11 | R16 | M | D02 | 35B-A3B | qwen | F444 | – | succeeded |
| cg169-eB262-q2b-a | eval8 | R41 | M | D15 | 2B | qwen | – | – | succeeded |
| cg169-eH16-d2048-16x16g-u2048-a | eval11 | R20 | M | D13 | d2048 | ctx16k | F319 | K95/222836 | succeeded |
| cg169-eH16-d2048-16x16g-u256-a | eval11 | R20 | M | D13 | d2048 | ctx16k | F319 | K95/221044 | succeeded |
| cg169-eH16-d2048-16x4-u2048-a | eval11 | R20 | M | D13 | d2048 | ctx16k | F445 | K97/222836 | succeeded |
| cg169-eH16-d2048-16x4-u256-a | eval11 | R20 | M | D13 | d2048 | ctx16k | F445 | K97/221044 | succeeded |
| cg169-eH16-q2b-a | eval11 | R41 | M | D13 | 2B | qwen | F445 | – | succeeded |
| cg169-eH16-q35-a | eval11 | R16 | M | D13 | 35B-A3B | qwen | F445 | – | succeeded |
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
| cg169-eh65-d1024-65x16gd4k-u128-a | eval11 | R40 | M | D14 | d1024 | ctx65k | F347 | K45/30680 | succeeded |
| cg169-eh65-d1024-65x16gd4kcap1p15m-u128-a | eval11 | R40 | M | D14 | d1024 | ctx65k | F347 | K27/30680 | succeeded |
| cg169-eh65-d1024-65x16gd4kcap1p35m-u128-a | eval11 | R40 | M | D14 | d1024 | ctx65k | F347 | K22/30680 | succeeded |
| cg169-eh65-d1024-65x16gd4kgattn2-u128-a | eval11 | R40 | M | D14 | d1024 | ctx65k | F347 | K24/30680 | succeeded |
| cg169-eh65-d1024-65x16gd4kgattn4-u128-a | eval11 | R40 | M | D14 | d1024 | ctx65k | F347 | K25/30680 | succeeded |
| cg169-eh65-d1024-65x16gd4kpeerhalf-u128-a | train40 | R40 | Z | D14 | d1024 | ctx65k | F86 | K28/30680 | succeeded |
| cg169-eh65-d1024-65x16gd4kqb-u128-a | eval11 | R40 | M | D14 | d1024 | ctx65k | F347 | K23/30680 | succeeded |
| cg169-eh65-d768-65x16gd4k-u128-a | eval11 | R40 | M | D14 | d768 | ctx65k | F347 | K199/11548 | succeeded |
| cg169-eh65-d768-65x16gd4kcap1p35-u128-a | eval11 | R40 | M | D14 | d768 | ctx65k | F347 | K157/11548 | succeeded |
| cg169-eh65-d768-65x16gd4kgattn2-u128-a | eval11 | R40 | M | D14 | d768 | ctx65k | F347 | K167/11548 | succeeded |
| cg169-eh65-d768-65x16gd4kgattn4-u128-a | eval11 | R40 | M | D14 | d768 | ctx65k | F347 | K168/11548 | succeeded |
| cg169-eh65-d768-65x16gd4kpeerhalf-u128-a | train40 | R40 | Z | D14 | d768 | ctx65k | F105 | K173/11548 | succeeded |
| cg169-eh65-d768-65x16gd4kqb-u128-a | eval11 | R40 | M | D14 | d768 | ctx65k | F347 | K165/11548 | succeeded |
| cg169-eh65-q2b-tok | eval11 | R41 | M | D14 | 2B | qwen | F437 | – | succeeded |
| cg169-eh65-q35-tok | eval11 | R16 | M | D14 | 35B-A3B | qwen | F437 | – | succeeded |
| cg169-ep65-d1024-65x16gd4k-u128-a | eval11 | R40 | M | D21 | d1024 | ctx65k | F352 | K45/30680 | succeeded |
| cg169-ep65-d1024-65x16gd4kcap1p15m-u128-a | eval11 | R40 | M | D21 | d1024 | ctx65k | F352 | K27/30680 | succeeded |
| cg169-ep65-d1024-65x16gd4kcap1p35m-u128-a | eval11 | R40 | M | D21 | d1024 | ctx65k | F352 | K22/30680 | succeeded |
| cg169-ep65-d1024-65x16gd4kgattn2-u128-a | eval11 | R40 | M | D21 | d1024 | ctx65k | F352 | K24/30680 | succeeded |
| cg169-ep65-d1024-65x16gd4kgattn4-u128-a | eval11 | R40 | M | D21 | d1024 | ctx65k | F352 | K25/30680 | succeeded |
| cg169-ep65-d1024-65x16gd4kpeerhalf-u128-a | train40 | R40 | Z | D21 | d1024 | ctx65k | F88 | K28/30680 | succeeded |
| cg169-ep65-d1024-65x16gd4kqb-u128-a | eval11 | R40 | M | D21 | d1024 | ctx65k | F352 | K23/30680 | succeeded |
| cg169-ep65-d768-65x16gd4k-u128-a | eval11 | R40 | M | D21 | d768 | ctx65k | F352 | K199/11548 | succeeded |
| cg169-ep65-d768-65x16gd4kcap1p35-u128-a | eval11 | R40 | M | D21 | d768 | ctx65k | F352 | K157/11548 | succeeded |
| cg169-ep65-d768-65x16gd4kgattn2-u128-a | eval11 | R40 | M | D21 | d768 | ctx65k | F352 | K167/11548 | succeeded |
| cg169-ep65-d768-65x16gd4kgattn4-u128-a | eval11 | R40 | M | D21 | d768 | ctx65k | F352 | K168/11548 | succeeded |
| cg169-ep65-d768-65x16gd4kpeerhalf-u128-a | train40 | R40 | Z | D21 | d768 | ctx65k | F107 | K173/11548 | succeeded |
| cg169-ep65-d768-65x16gd4kqb-u128-a | eval11 | R40 | M | D21 | d768 | ctx65k | F352 | K165/11548 | succeeded |
| cg169-ep65-q2b-tok | eval11 | R41 | M | D21 | 2B | qwen | F463 | – | succeeded |
| cg169-ep65-q35-tok | eval11 | R16 | M | D21 | 35B-A3B | qwen | F463 | – | succeeded |
| cg169-fresh262-d1536-262x16chunkmean-u64-a | train56 | R35 | TM | D11 | d1536 | ctx262k | F615 | K66/92495 | succeeded |
| cg169-fresh262-d1536-262x16dir-u128-a | train54 | R35 | M | D11 | d1536 | ctx262k | F349 | K71/92559 | succeeded |
| cg169-fresh262-d1536-262x16dir-u64-a | train54 | R35 | M | D11 | d1536 | ctx262k | F349 | K71/92495 | succeeded |
| cg169-fresh262-d1536-262x16dirmean-u128-a | train54 | R35 | TM | D11 | d1536 | ctx262k | F625 | K71/92559 | succeeded |
| cg169-fresh262-d1536-262x16dirmean-u64-a | train54 | R35 | TM | D11 | d1536 | ctx262k | F615 | K71/92495 | succeeded |
| cg169-fresh262-d1536-262x16pool-u64-a | train65 | R35 | M | D11 | d1536 | ctx262k | F349 | K68/92495 | succeeded |
| cg169-fresh262-d1536-262x16poolmean-u64-a | train65 | R35 | TM | D11 | d1536 | ctx262k | F615 | K68/92495 | succeeded |
| cg169-fresh262-d1536-262x16split-u128-a | train61 | R35 | M | D11 | d1536 | ctx262k | F349 | K69/92659 | succeeded |
| cg169-fresh262-d1536-262x16splitalignedlightmean-u128-a | train76 | R35 | SW | D11 | d1536 | ctx262k | F641 | K69/92659 | succeeded |
| cg169-fresh262-d1536-262x16splitalignedmean-u128-a | train62 | R35 | TM | D11 | d1536 | ctx262k | F641 | K69/92659 | succeeded |
| cg169-fresh262-d1536-262x16transfer-u64-cut-g50-a | train60 | R18 | HT | D11 | d1536 | ctx262k | F602 | K71/92495 | succeeded |
| cg169-fresh262-d1536-65dir-a | train54 | R35 | M | D11 | d1536 | ctx262k | F349 | K77/92431 | succeeded |
| cg169-fresh262-d1536-65matched-u128-a | train57 | R35 | M | D11 | d1536 | ctx262k | F349 | K76/92758 | succeeded |
| cg169-fresh262-d1536-65matched-u64-a | train78 | R35 | M | D11 | d1536 | ctx262k | F349 | K76/92595 | succeeded |
| cg169-fresh262-d1536-65matchedlightmean-u128-a | train76 | R35 | SW | D11 | d1536 | ctx262k | F646 | K76/92758 | succeeded |
| cg169-fresh262-d1536-65matchedmean-u128-a | train57 | R35 | TM | D11 | d1536 | ctx262k | F646 | K76/92758 | succeeded |
| cg169-fresh262-d1536-65matchedmean-u64-a | train57 | R35 | TM | D11 | d1536 | ctx262k | F636 | K76/92595 | succeeded |
| cg169-fresh262-q2b-tok | eval19 | R37 | M | D11 | 2B | qwen | F461 | – | succeeded |
| cg169-fresh65-q2b-tok | eval19 | R37 | M | D12 | 2B | qwen | F463 | – | succeeded |
| cg169-ga65-d768-high-u128-a | adapter4 | R32 | GS | D02 | d768 | ctx65k | F01 | K199/11548 | succeeded |
| cg169-ga65-d768-high-u32-a | adapter4 | R32 | GS | D02 | d768 | ctx65k | F02 | K199/11548 | succeeded |
| cg169-ga65-d768-high-u512-a | adapter4 | R32 | GS | D02 | d768 | ctx65k | F03 | K199/11548 | succeeded |
| cg169-ga65-d768-low-u0-a | adapter4 | R32 | GS | D02 | d768 | ctx65k | F04 | K199/11548 | succeeded |
| cg169-ga65-d768-low-u128-a | adapter4 | R32 | GS | D02 | d768 | ctx65k | F05 | K199/11548 | succeeded |
| cg169-ga65-d768-low-u32-a | adapter4 | R32 | GS | D02 | d768 | ctx65k | F06 | K199/11548 | succeeded |
| cg169-ga65-d768-low-u512-a | adapter4 | R32 | GS | D02 | d768 | ctx65k | F07 | K199/11548 | succeeded |
| cg169-h65-d1536-16-a | eval6 | R32 | M | D14 | d1536 | ctx16k | – | – | succeeded |
| cg169-h65-d1536-16l200-a | eval6 | R32 | M | D14 | d1536 | ctx16k | F65 | – | succeeded |
| cg169-h65-d1536-65-a | eval6 | R32 | M | D14 | d1536 | ctx65k | – | – | succeeded |
| cg169-head65-d1024-65x16gr-u1024-a | head1 | R40 | J | D02 | d1024 | ctx65k | F387 | K21/40536 | succeeded |
| cg169-head65-d2048-65x16gr-u512-a | head1 | R20 | J | D02 | d2048 | ctx65k | F387 | K111/223348 | succeeded |
| cg169-head65-d768-65x4gr-u128-a | head1 | R40 | J | D02 | d768 | ctx65k | F387 | K204/14897 | succeeded |
| cg169-ib262-d1024-262x4-u254-all25-a | eval16 | R32 | Z | D15 | d1024 | ctx262k | F31 | K15/41195 | succeeded |
| cg169-ib262-d1024-262x4-u254-all50-a | eval16 | R32 | Z | D15 | d1024 | ctx262k | F32 | K15/41195 | succeeded |
| cg169-ib262-d1024-262x4-u254-all75-a | eval16 | R32 | Z | D15 | d1024 | ctx262k | F33 | K15/41195 | succeeded |
| cg169-ib262-d1024-262x4-u254-all75e100-a | eval16 | R32 | Z | D15 | d1024 | ctx262k | F34 | K15/41195 | succeeded |
| cg169-ib262-d1024-262x4-u254-all75l150-a | eval16 | R32 | Z | D15 | d1024 | ctx262k | F37 | K15/41195 | succeeded |
| cg169-ib262-d1536-262x16g-u754-all75-a | eval16 | R32 | Z | D15 | d1536 | ctx262k | F35 | K72/122385 | succeeded |
| cg169-ib262-d1536-262x16g-u754-all75e100-a | eval16 | R32 | Z | D15 | d1536 | ctx262k | F34 | K72/122385 | succeeded |
| cg169-ib262-d1536-262x4-u128-all75-a | eval16 | R32 | Z | D15 | d1536 | ctx262k | F33 | K73/121759 | succeeded |
| cg169-ib262-d1536-262x4-u256-all75-a | eval16 | R32 | Z | D15 | d1536 | ctx262k | F33 | K73/121887 | succeeded |
| cg169-ib262-d1536-262x4-u256-all75e100-a | eval16 | R32 | Z | D15 | d1536 | ctx262k | F34 | K73/121887 | succeeded |
| cg169-ib262-d1536-262x4-u256-all75l150-a | eval16 | R32 | Z | D15 | d1536 | ctx262k | F37 | K73/121887 | succeeded |
| cg169-ib262-d1536-262x4-u512-all75-a | eval16 | R32 | Z | D15 | d1536 | ctx262k | F33 | K73/122143 | succeeded |
| cg169-ib262-d1536-262x4-u754-all75-a | eval16 | R32 | Z | D15 | d1536 | ctx262k | F33 | K73/122385 | succeeded |
| cg169-ib262-d1536-262x4-u754-all75e100-a | eval16 | R32 | Z | D15 | d1536 | ctx262k | F34 | K73/122385 | succeeded |
| cg169-ib262-d2048-262x16ih-u128-all75-a | train41 | R20 | Z | D15 | d2048 | ctx262k | F101 | K100/225012 | succeeded |
| cg169-ib262-d2048-262x16ih-u32-all75-a | train41 | R20 | Z | D15 | d2048 | ctx262k | F101 | K103/224916 | succeeded |
| cg169-ib262-d768-262x4-u95-all50-a | eval16 | R40 | Z | D15 | d768 | ctx262k | F32 | K154/15398 | succeeded |
| cg169-ib262-d768-262x4-u95-all75-a | eval16 | R40 | Z | D15 | d768 | ctx262k | F33 | K154/15398 | succeeded |
| cg169-ib262-d768-262x4-u95-all75e100-a | eval16 | R40 | Z | D15 | d768 | ctx262k | F34 | K154/15398 | succeeded |
| cg169-ib262-d768-262x4-u95-all75l100-a | eval16 | R40 | Z | D15 | d768 | ctx262k | F36 | K154/15398 | succeeded |
| cg169-ib262-d768-262x4-u95-all75l150-a | eval16 | R40 | Z | D15 | d768 | ctx262k | F37 | K154/15398 | succeeded |
| cg169-ib262-d768-262x4-u95-all75l200-a | eval16 | R40 | Z | D15 | d768 | ctx262k | F38 | K154/15398 | succeeded |
| cg169-ib262-d768-262x4-u95-attention100-a | eval16 | R40 | Z | D15 | d768 | ctx262k | F39 | K154/15398 | succeeded |
| cg169-icrossbooks262-d2048-262x16ih-u128-all62-a | train41 | R20 | Z | D07 | d2048 | ctx262k | F98 | K100/225012 | succeeded |
| cg169-icrossbooks262-d2048-262x16ih-u128-all75-a | train41 | R20 | Z | D07 | d2048 | ctx262k | F101 | K100/225012 | succeeded |
| cg169-iproject262-d2048-262x16ih-u128-all62-a | train41 | R20 | Z | D22 | d2048 | ctx262k | F98 | K100/225012 | succeeded |
| cg169-iproject262-d2048-262x16ih-u128-all75-a | train41 | R20 | Z | D22 | d2048 | ctx262k | F101 | K100/225012 | succeeded |
| cg169-irb262-d1024-262x4-u254-all25-a | eval16 | R32 | Z | D26 | d1024 | ctx262k | F31 | K15/41195 | succeeded |
| cg169-irb262-d1024-262x4-u254-all75-a | eval16 | R32 | Z | D26 | d1024 | ctx262k | F33 | K15/41195 | succeeded |
| cg169-irb262-d1024-262x4-u254-all75e100-a | eval16 | R32 | Z | D26 | d1024 | ctx262k | F34 | K15/41195 | succeeded |
| cg169-irb262-d1024-262x4-u254-all75l150-a | eval16 | R32 | Z | D26 | d1024 | ctx262k | F37 | K15/41195 | succeeded |
| cg169-irb262-d1536-262x16g-u754-all75-a | eval16 | R32 | Z | D26 | d1536 | ctx262k | F35 | K72/122385 | succeeded |
| cg169-irb262-d1536-262x16g-u754-all75e100-a | eval16 | R32 | Z | D26 | d1536 | ctx262k | F34 | K72/122385 | succeeded |
| cg169-irb262-d1536-262x4-u128-all75-a | eval16 | R32 | Z | D26 | d1536 | ctx262k | F33 | K73/121759 | succeeded |
| cg169-irb262-d1536-262x4-u256-all75-a | eval16 | R32 | Z | D26 | d1536 | ctx262k | F33 | K73/121887 | succeeded |
| cg169-irb262-d1536-262x4-u256-all75e100-a | eval16 | R32 | Z | D26 | d1536 | ctx262k | F34 | K73/121887 | succeeded |
| cg169-irb262-d1536-262x4-u256-all75l150-a | eval16 | R32 | Z | D26 | d1536 | ctx262k | F37 | K73/121887 | succeeded |
| cg169-irb262-d1536-262x4-u754-all75-a | eval16 | R32 | Z | D26 | d1536 | ctx262k | F33 | K73/122385 | succeeded |
| cg169-irb262-d1536-262x4-u754-all75e100-a | eval16 | R32 | Z | D26 | d1536 | ctx262k | F34 | K73/122385 | succeeded |
| cg169-irb262-d2048-262x16ih-u128-all75-a | train41 | R20 | Z | D26 | d2048 | ctx262k | F101 | K100/225012 | succeeded |
| cg169-irb262-d768-262x4-u95-all75-a | eval16 | R40 | Z | D26 | d768 | ctx262k | F33 | K154/15398 | succeeded |
| cg169-irb262-d768-262x4-u95-all75e100-a | eval16 | R40 | Z | D26 | d768 | ctx262k | F34 | K154/15398 | succeeded |
| cg169-irb262-d768-262x4-u95-all75l150-a | eval16 | R40 | Z | D26 | d768 | ctx262k | F37 | K154/15398 | succeeded |
| cg169-kv65-d1024-4k-clone-a | train33 | R40 | M | D02 | d1024 | ctx65k | F443 | K221/30552 | succeeded |
| cg169-kv65-d1024-4k-tied-a | train33 | R40 | M | D02 | d1024 | ctx65k | F442 | K221/30552 | succeeded |
| cg169-l16-d1024-16f4608a100-a | eval6 | R32 | M | D01 | d1024 | ctx16k | F72 | – | succeeded |
| cg169-l16-d1024-16x16-u256-a | eval11 | R40 | M | D01 | d1024 | ctx16k | F17 | K02/30808 | succeeded |
| cg169-l16-d1024-4f4608a200-a | eval6 | R40 | M | D01 | d1024 | ctx4k | F74 | – | succeeded |
| cg169-l16-d1024-4f4608a300-a | eval6 | R40 | M | D01 | d1024 | ctx4k | F76 | – | succeeded |
| cg169-l16-d1536-16f4608a100-a | eval6 | R32 | M | D01 | d1536 | ctx16k | F72 | – | succeeded |
| cg169-l16-d1536-16f8192a140-a | eval8 | R32 | M | D01 | d1536 | ctx16k | F13 | – | succeeded |
| cg169-l16-d1536-4f4608a200-a | eval6 | R32 | M | D01 | d1536 | ctx4k | F74 | – | succeeded |
| cg169-l16-d1536-4f4608a300-a | eval6 | R32 | M | D01 | d1536 | ctx4k | F76 | – | succeeded |
| cg169-l16-d2048-16x16-u256-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F18 | K96/221044 | succeeded |
| cg169-l16-d2048-4f4608a200-a | eval6 | R20 | M | D01 | d2048 | ctx4k | F73 | – | succeeded |
| cg169-l16-d2048-4f4608a300-a | eval6 | R20 | M | D01 | d2048 | ctx4k | F75 | – | succeeded |
| cg169-l16-d2048-4f4608a400-a | eval8 | R20 | M | D01 | d2048 | ctx4k | F77 | – | succeeded |
| cg169-l16-d512-16f4608a100-a | eval6 | R40 | M | D01 | d512 | ctx16k | F71 | – | succeeded |
| cg169-l16-d512-16f4608a200-a | eval6 | R40 | M | D01 | d512 | ctx16k | F73 | – | succeeded |
| cg169-l16-d512-16f4608a50-a | eval6 | R40 | M | D01 | d512 | ctx16k | F70 | – | succeeded |
| cg169-l16-d512-16x16-u256-a | eval11 | R40 | M | D01 | d512 | ctx16k | F17 | K122/4186 | succeeded |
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
| cg169-l65-d2048-16x4-u2048-a0-a | eval11 | R20 | M | D02 | d2048 | ctx16k | F446 | K97/222836 | succeeded |
| cg169-l65-d2048-16x4-u2048-a20-a | eval11 | R20 | M | D02 | d2048 | ctx16k | F447 | K97/222836 | succeeded |
| cg169-l65-d2048-16x4-u256-a0-a | eval11 | R20 | M | D02 | d2048 | ctx16k | F446 | K97/221044 | succeeded |
| cg169-l65-d2048-16x4-u256-a20-a | eval11 | R20 | M | D02 | d2048 | ctx16k | F447 | K97/221044 | succeeded |
| cg169-l65-d512-16f16384a200-a | eval6 | R40 | M | D02 | d512 | ctx16k | F61 | – | succeeded |
| cg169-l65-d768-16f16384a200-a | eval6 | R40 | M | D02 | d768 | ctx16k | F61 | – | succeeded |
| cg169-la65-d1536-16f16384a200-a | eval6 | R32 | M | D03 | d1536 | ctx16k | F69 | – | succeeded |
| cg169-lcrossbooks65-d1024-65x16ad4k-u128-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F321 | K37/30680 | succeeded |
| cg169-lcrossbooks65-d1024-65x16ad4k-u256-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F321 | K37/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x16ad4k-u32-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F321 | K37/30584 | succeeded |
| cg169-lcrossbooks65-d1024-65x16ad4k-u384-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F321 | K37/30936 | succeeded |
| cg169-lcrossbooks65-d1024-65x16ad4k-u64-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F321 | K37/30616 | succeeded |
| cg169-lcrossbooks65-d1024-65x16ad4k-u8-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F321 | K37/30560 | succeeded |
| cg169-lcrossbooks65-d1024-65x16ad4kqg-u256-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K37/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u1024-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K19/31576 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u128-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K45/30680 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u256-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K45/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u32-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K45/30584 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u384-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K45/30936 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u512-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K45/31064 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u64-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K45/30616 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u768-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K45/31320 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u8-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K45/30560 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4k-u896-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K19/31448 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4kcool-u256-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K34/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4kcool-u768-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K46/31320 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4klf128-u256-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K35/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4kmean-u768-a | train49 | R28 | TM | D10 | d1024 | ctx65k | F549 | K45/31320 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4kqa-u256-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F321 | K45/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ks65537-u128-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K39/30680 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ks65537-u256-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K39/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ks65537-u32-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K39/30584 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ks65537-u384-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K39/30936 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ks65537-u64-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K39/30616 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ks65537-u8-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K39/30560 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ks65538-u128-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K38/30680 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ks65538-u256-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K38/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ks65538-u32-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K38/30584 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ks65538-u384-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K38/30936 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ks65538-u64-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K38/30616 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ks65538-u8-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K38/30560 | succeeded |
| cg169-lcrossbooks65-d1024-65x16gd4ksf128-u256-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K36/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x32gd4k-u128-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K48/30680 | succeeded |
| cg169-lcrossbooks65-d1024-65x32gd4k-u256-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K48/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x32gd4k-u32-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K48/30584 | succeeded |
| cg169-lcrossbooks65-d1024-65x32gd4k-u384-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K48/30936 | succeeded |
| cg169-lcrossbooks65-d1024-65x32gd4k-u64-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K48/30616 | succeeded |
| cg169-lcrossbooks65-d1024-65x32gd4k-u8-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K48/30560 | succeeded |
| cg169-lcrossbooks65-d1024-65x4gd4k-u128-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K58/30680 | succeeded |
| cg169-lcrossbooks65-d1024-65x4gd4k-u256-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K58/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x4gd4k-u32-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K58/30584 | succeeded |
| cg169-lcrossbooks65-d1024-65x4gd4k-u384-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K58/30936 | succeeded |
| cg169-lcrossbooks65-d1024-65x4gd4k-u64-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K58/30616 | succeeded |
| cg169-lcrossbooks65-d1024-65x4gd4k-u8-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K58/30560 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4k-u128-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K61/30680 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4k-u256-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K61/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4k-u32-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K61/30584 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4k-u384-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K61/30936 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4k-u64-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K61/30616 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4k-u8-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K61/30560 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4ks65537-u128-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K63/30680 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4ks65537-u256-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K63/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4ks65537-u32-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K63/30584 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4ks65537-u384-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K63/30936 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4ks65537-u64-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K63/30616 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4ks65537-u8-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K63/30560 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4ks65538-u128-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K62/30680 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4ks65538-u256-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K62/30808 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4ks65538-u32-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K62/30584 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4ks65538-u384-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K62/30936 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4ks65538-u64-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K62/30616 | succeeded |
| cg169-lcrossbooks65-d1024-65x8gd4ks65538-u8-a | eval11 | R22 | M | D10 | d1024 | ctx65k | F343 | K62/30560 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u1024-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F343 | K77/91791 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u128-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F343 | K81/90895 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u1280-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F343 | K77/92047 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u1536-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F343 | K77/92303 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u1664-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F343 | K77/92431 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u1792-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F343 | K77/92559 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u2048-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F343 | K77/92815 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u2304-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F343 | K77/93071 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u256-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F343 | K81/91023 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u2560-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F343 | K77/93327 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u32-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F343 | K81/90799 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u384-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F343 | K81/91151 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u512-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F343 | K81/91279 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u64-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F343 | K81/90831 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u768-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F343 | K81/91535 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4k-u8-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F343 | K81/90775 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4kcool-u768-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F343 | K82/91535 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4kmean-u2048-a | train49 | R35 | TM | D10 | d1536 | ctx65k | F591 | K77/92815 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4kmean-u2560-a | train49 | R35 | TM | D10 | d1536 | ctx65k | F656 | K77/93327 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4ks65537-u128-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F343 | K83/90895 | succeeded |
| cg169-lcrossbooks65-d1536-65x16gd4ks65538-u128-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F343 | K80/90895 | running |
| cg169-lcrossbooks65-d1536-65x32gd4k-u1024-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F343 | K85/91791 | succeeded |
| cg169-lcrossbooks65-d1536-65x32gd4k-u128-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F343 | K85/90895 | succeeded |
| cg169-lcrossbooks65-d1536-65x32gd4k-u256-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F343 | K85/91023 | succeeded |
| cg169-lcrossbooks65-d1536-65x32gd4k-u512-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F343 | K85/91279 | succeeded |
| cg169-lcrossbooks65-d1536-65x32gd4k-u768-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F343 | K85/91535 | succeeded |
| cg169-lcrossbooks65-d1536-65x4gd4k-u1024-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F343 | K86/91791 | succeeded |
| cg169-lcrossbooks65-d1536-65x4gd4k-u128-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F343 | K86/90895 | succeeded |
| cg169-lcrossbooks65-d1536-65x4gd4k-u256-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F343 | K86/91023 | succeeded |
| cg169-lcrossbooks65-d1536-65x4gd4k-u512-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F343 | K86/91279 | succeeded |
| cg169-lcrossbooks65-d1536-65x4gd4k-u768-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F343 | K86/91535 | succeeded |
| cg169-lcrossbooks65-d1536-65x8gd4k-u1024-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F343 | K91/91791 | succeeded |
| cg169-lcrossbooks65-d1536-65x8gd4k-u128-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F343 | K91/90895 | succeeded |
| cg169-lcrossbooks65-d1536-65x8gd4k-u256-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F343 | K91/91023 | succeeded |
| cg169-lcrossbooks65-d1536-65x8gd4k-u512-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F343 | K91/91279 | succeeded |
| cg169-lcrossbooks65-d1536-65x8gd4k-u768-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F343 | K91/91535 | succeeded |
| cg169-lcrossbooks65-d1536-65x8gd4ks65537-u128-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F343 | K93/90895 | succeeded |
| cg169-lcrossbooks65-d1536-65x8gd4ks65538-u128-a | eval11 | R33 | M | D10 | d1536 | ctx65k | F343 | K92/90895 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4k-u1024-a | eval11 | R20 | M | D10 | d2048 | ctx65k | F343 | K105/221812 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4k-u128-a | eval11 | R20 | M | D10 | d2048 | ctx65k | F343 | K105/220916 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4k-u1536-a | eval11 | R20 | M | D10 | d2048 | ctx65k | F343 | K105/222324 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4k-u256-a | eval11 | R20 | M | D10 | d2048 | ctx65k | F343 | K105/221044 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4k-u32-a | eval11 | R20 | M | D10 | d2048 | ctx65k | F343 | K105/220820 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4k-u64-a | eval11 | R20 | M | D10 | d2048 | ctx65k | F343 | K105/220852 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4k-u768-a | eval11 | R20 | M | D10 | d2048 | ctx65k | F343 | K105/221556 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4kcool-u2048-a | eval11 | R20 | M | D10 | d2048 | ctx65k | F343 | K106/222836 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4kmean-u4096-a | train49 | R18 | TM | D10 | d2048 | ctx65k | F514 | K108/224884 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4kmean-u5120-a | train49 | R18 | TM | D10 | d2048 | ctx65k | F538 | K112/225908 | succeeded |
| cg169-lcrossbooks65-d2048-65x16gd4kmean-u6144-a | train49 | R18 | TM | D10 | d2048 | ctx65k | F544 | K112/226932 | succeeded |
| cg169-lcrossbooks65-d2048-65x4gd4k-u1024-a | eval11 | R20 | M | D10 | d2048 | ctx65k | F343 | K114/221812 | succeeded |
| cg169-lcrossbooks65-d2048-65x4gd4k-u1850-a | eval11 | R20 | M | D10 | d2048 | ctx65k | F343 | K114/222638 | succeeded |
| cg169-lcrossbooks65-d2048-65x4gd4k-u2048-a | eval11 | R20 | M | D10 | d2048 | ctx65k | F343 | K114/222836 | succeeded |
| cg169-lcrossbooks65-d2048-65x4gd4k-u512-a | eval11 | R20 | M | D10 | d2048 | ctx65k | F343 | K114/221300 | succeeded |
| cg169-lcrossbooks65-d2048-65x8gd4k-u1024-a | eval11 | R20 | M | D10 | d2048 | ctx65k | F343 | K118/221812 | succeeded |
| cg169-lcrossbooks65-d2048-65x8gd4k-u1850-a | eval11 | R20 | M | D10 | d2048 | ctx65k | F343 | K118/222638 | succeeded |
| cg169-lcrossbooks65-d2048-65x8gd4k-u2048-a | eval11 | R20 | M | D10 | d2048 | ctx65k | F343 | K118/222836 | succeeded |
| cg169-lcrossbooks65-d2048-65x8gd4k-u512-a | eval11 | R20 | M | D10 | d2048 | ctx65k | F343 | K118/221300 | succeeded |
| cg169-lcrossbooks65-d768-65x16ad4k-u128-a | eval11 | R22 | M | D10 | d768 | ctx65k | F321 | K179/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x16ad4k-u256-a | eval11 | R22 | M | D10 | d768 | ctx65k | F321 | K179/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x16ad4k-u32-a | eval11 | R22 | M | D10 | d768 | ctx65k | F321 | K179/11452 | succeeded |
| cg169-lcrossbooks65-d768-65x16ad4k-u64-a | eval11 | R22 | M | D10 | d768 | ctx65k | F321 | K179/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x16ad4k-u8-a | eval11 | R22 | M | D10 | d768 | ctx65k | F321 | K179/11428 | succeeded |
| cg169-lcrossbooks65-d768-65x16ad4kqg-u256-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K179/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4k-u128-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K199/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4k-u256-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K199/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4k-u32-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K199/11452 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4k-u384-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K199/11804 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4k-u512-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K199/11932 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4k-u64-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K199/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4k-u768-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K199/12188 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4k-u8-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K199/11428 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4kchoicerestricted-u128-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K159/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4kchoicerestricted-u64-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K159/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4kchoiceunrestricted-u128-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K160/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4kchoiceunrestricted-u64-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K160/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4kcool-u128-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K161/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4kcool-u768-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K198/12188 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4klf128-u256-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K187/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4kmean-u256-a | train49 | R24 | TM | D10 | d768 | ctx65k | F467 | K199/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4kqa-u256-a | eval11 | R22 | M | D10 | d768 | ctx65k | F321 | K199/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4ks65537-u128-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K180/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4ks65537-u256-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K180/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4ks65537-u32-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K180/11452 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4ks65537-u64-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K180/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4ks65537-u8-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K180/11428 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4ks65538-u128-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K181/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4ks65538-u256-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K181/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4ks65538-u32-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K181/11452 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4ks65538-u64-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K181/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4ks65538-u8-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K181/11428 | succeeded |
| cg169-lcrossbooks65-d768-65x16gd4ksf128-u256-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K189/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x32gd4k-u128-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K201/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x32gd4k-u256-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K201/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x32gd4k-u32-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K201/11452 | succeeded |
| cg169-lcrossbooks65-d768-65x32gd4k-u64-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K201/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x32gd4k-u8-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K201/11428 | succeeded |
| cg169-lcrossbooks65-d768-65x4gd4k-u128-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K209/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x4gd4k-u256-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K209/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x4gd4k-u32-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K209/11452 | succeeded |
| cg169-lcrossbooks65-d768-65x4gd4k-u64-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K209/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x4gd4k-u8-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K209/11428 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4k-u128-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K220/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4k-u256-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K220/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4k-u32-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K220/11452 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4k-u64-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K220/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4k-u8-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K220/11428 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4ks65537-u128-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K219/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4ks65537-u256-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K219/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4ks65537-u32-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K219/11452 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4ks65537-u64-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K219/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4ks65537-u8-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K219/11428 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4ks65538-u128-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K218/11548 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4ks65538-u256-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K218/11676 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4ks65538-u32-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K218/11452 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4ks65538-u64-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K218/11484 | succeeded |
| cg169-lcrossbooks65-d768-65x8gd4ks65538-u8-a | eval11 | R22 | M | D10 | d768 | ctx65k | F343 | K218/11428 | succeeded |
| cg169-lfresh65-d2048-65x16gd4k-u1536-a | eval11 | R20 | M | D12 | d2048 | ctx65k | F353 | K105/222324 | succeeded |
| cg169-lfresh65-d2048-65x16gd4k-u1850-a | eval11 | R20 | M | D12 | d2048 | ctx65k | F353 | K105/222638 | succeeded |
| cg169-lfresh65-d2048-65x16gd4k-u2048-a | eval11 | R20 | M | D12 | d2048 | ctx65k | F353 | K105/222836 | succeeded |
| cg169-lfresh65-d2048-65x4gd4k-u2048-a | eval11 | R20 | M | D12 | d2048 | ctx65k | F353 | K114/222836 | succeeded |
| cg169-lfresh65-d2048-65x8gd4k-u2048-a | eval11 | R20 | M | D12 | d2048 | ctx65k | F353 | K118/222836 | succeeded |
| cg169-lnewbooks65-d2048-65x16gd4k-u1536-a | eval11 | R20 | M | D17 | d2048 | ctx65k | F343 | K105/222324 | succeeded |
| cg169-lnewbooks65-d2048-65x16gd4k-u1850-a | eval11 | R20 | M | D17 | d2048 | ctx65k | F343 | K105/222638 | succeeded |
| cg169-lnewbooks65-d2048-65x16gd4k-u2048-a | eval11 | R20 | M | D17 | d2048 | ctx65k | F343 | K105/222836 | succeeded |
| cg169-lnewbooks65-d2048-65x4gd4k-u2048-a | eval11 | R20 | M | D17 | d2048 | ctx65k | F343 | K114/222836 | succeeded |
| cg169-lnewbooks65-d2048-65x8gd4k-u2048-a | eval11 | R20 | M | D17 | d2048 | ctx65k | F343 | K118/222836 | succeeded |
| cg169-lproject65-d1024-65x16ad4k-u128-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F322 | K37/30680 | succeeded |
| cg169-lproject65-d1024-65x16ad4k-u256-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F322 | K37/30808 | succeeded |
| cg169-lproject65-d1024-65x16ad4k-u32-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F322 | K37/30584 | succeeded |
| cg169-lproject65-d1024-65x16ad4k-u384-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F322 | K37/30936 | succeeded |
| cg169-lproject65-d1024-65x16ad4k-u64-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F322 | K37/30616 | succeeded |
| cg169-lproject65-d1024-65x16ad4k-u8-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F322 | K37/30560 | succeeded |
| cg169-lproject65-d1024-65x16ad4kqg-u256-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K37/30808 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u1024-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K19/31576 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u128-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K45/30680 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u256-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K45/30808 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u32-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K45/30584 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u384-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K45/30936 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u512-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K45/31064 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u64-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K45/30616 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u768-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K45/31320 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u8-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K45/30560 | succeeded |
| cg169-lproject65-d1024-65x16gd4k-u896-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K19/31448 | succeeded |
| cg169-lproject65-d1024-65x16gd4kcool-u256-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K34/30808 | succeeded |
| cg169-lproject65-d1024-65x16gd4kcool-u768-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K46/31320 | succeeded |
| cg169-lproject65-d1024-65x16gd4klf128-u256-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K35/30808 | succeeded |
| cg169-lproject65-d1024-65x16gd4kmean-u768-a | train49 | R28 | TM | D25 | d1024 | ctx65k | F551 | K45/31320 | succeeded |
| cg169-lproject65-d1024-65x16gd4kqa-u256-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F322 | K45/30808 | succeeded |
| cg169-lproject65-d1024-65x16gd4ks65537-u128-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K39/30680 | succeeded |
| cg169-lproject65-d1024-65x16gd4ks65537-u256-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K39/30808 | succeeded |
| cg169-lproject65-d1024-65x16gd4ks65537-u32-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K39/30584 | succeeded |
| cg169-lproject65-d1024-65x16gd4ks65537-u384-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K39/30936 | succeeded |
| cg169-lproject65-d1024-65x16gd4ks65537-u64-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K39/30616 | succeeded |
| cg169-lproject65-d1024-65x16gd4ks65537-u8-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K39/30560 | succeeded |
| cg169-lproject65-d1024-65x16gd4ks65538-u128-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K38/30680 | succeeded |
| cg169-lproject65-d1024-65x16gd4ks65538-u256-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K38/30808 | succeeded |
| cg169-lproject65-d1024-65x16gd4ks65538-u32-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K38/30584 | succeeded |
| cg169-lproject65-d1024-65x16gd4ks65538-u384-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K38/30936 | succeeded |
| cg169-lproject65-d1024-65x16gd4ks65538-u64-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K38/30616 | succeeded |
| cg169-lproject65-d1024-65x16gd4ks65538-u8-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K38/30560 | succeeded |
| cg169-lproject65-d1024-65x16gd4ksf128-u256-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K36/30808 | succeeded |
| cg169-lproject65-d1024-65x32gd4k-u128-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K48/30680 | succeeded |
| cg169-lproject65-d1024-65x32gd4k-u256-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K48/30808 | succeeded |
| cg169-lproject65-d1024-65x32gd4k-u32-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K48/30584 | succeeded |
| cg169-lproject65-d1024-65x32gd4k-u384-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K48/30936 | succeeded |
| cg169-lproject65-d1024-65x32gd4k-u64-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K48/30616 | succeeded |
| cg169-lproject65-d1024-65x32gd4k-u8-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K48/30560 | succeeded |
| cg169-lproject65-d1024-65x4gd4k-u128-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K58/30680 | succeeded |
| cg169-lproject65-d1024-65x4gd4k-u256-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K58/30808 | succeeded |
| cg169-lproject65-d1024-65x4gd4k-u32-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K58/30584 | succeeded |
| cg169-lproject65-d1024-65x4gd4k-u384-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K58/30936 | succeeded |
| cg169-lproject65-d1024-65x4gd4k-u64-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K58/30616 | succeeded |
| cg169-lproject65-d1024-65x4gd4k-u8-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K58/30560 | succeeded |
| cg169-lproject65-d1024-65x8gd4k-u128-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K61/30680 | succeeded |
| cg169-lproject65-d1024-65x8gd4k-u256-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K61/30808 | succeeded |
| cg169-lproject65-d1024-65x8gd4k-u32-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K61/30584 | succeeded |
| cg169-lproject65-d1024-65x8gd4k-u384-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K61/30936 | succeeded |
| cg169-lproject65-d1024-65x8gd4k-u64-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K61/30616 | succeeded |
| cg169-lproject65-d1024-65x8gd4k-u8-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K61/30560 | succeeded |
| cg169-lproject65-d1024-65x8gd4ks65537-u128-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K63/30680 | succeeded |
| cg169-lproject65-d1024-65x8gd4ks65537-u256-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K63/30808 | succeeded |
| cg169-lproject65-d1024-65x8gd4ks65537-u32-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K63/30584 | succeeded |
| cg169-lproject65-d1024-65x8gd4ks65537-u384-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K63/30936 | succeeded |
| cg169-lproject65-d1024-65x8gd4ks65537-u64-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K63/30616 | succeeded |
| cg169-lproject65-d1024-65x8gd4ks65537-u8-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K63/30560 | succeeded |
| cg169-lproject65-d1024-65x8gd4ks65538-u128-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K62/30680 | succeeded |
| cg169-lproject65-d1024-65x8gd4ks65538-u256-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K62/30808 | succeeded |
| cg169-lproject65-d1024-65x8gd4ks65538-u32-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K62/30584 | succeeded |
| cg169-lproject65-d1024-65x8gd4ks65538-u384-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K62/30936 | succeeded |
| cg169-lproject65-d1024-65x8gd4ks65538-u64-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K62/30616 | succeeded |
| cg169-lproject65-d1024-65x8gd4ks65538-u8-a | eval11 | R22 | M | D25 | d1024 | ctx65k | F353 | K62/30560 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u1024-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F353 | K77/91791 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u128-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F353 | K81/90895 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u1280-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F353 | K77/92047 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u1536-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F353 | K77/92303 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u1664-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F353 | K77/92431 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u1792-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F353 | K77/92559 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u2048-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F353 | K77/92815 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u2304-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F353 | K77/93071 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u256-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F353 | K81/91023 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u2560-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F353 | K77/93327 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u32-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F353 | K81/90799 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u384-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F353 | K81/91151 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u512-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F353 | K81/91279 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u64-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F353 | K81/90831 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u768-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F353 | K81/91535 | succeeded |
| cg169-lproject65-d1536-65x16gd4k-u8-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F353 | K81/90775 | succeeded |
| cg169-lproject65-d1536-65x16gd4kcool-u768-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F353 | K82/91535 | succeeded |
| cg169-lproject65-d1536-65x16gd4kmean-u2048-a | train49 | R35 | TM | D25 | d1536 | ctx65k | F593 | K77/92815 | succeeded |
| cg169-lproject65-d1536-65x16gd4kmean-u2560-a | train49 | R35 | TM | D25 | d1536 | ctx65k | F658 | K77/93327 | succeeded |
| cg169-lproject65-d1536-65x16gd4ks65537-u128-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F353 | K83/90895 | succeeded |
| cg169-lproject65-d1536-65x16gd4ks65538-u128-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F353 | K80/90895 | running |
| cg169-lproject65-d1536-65x32gd4k-u1024-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F353 | K85/91791 | succeeded |
| cg169-lproject65-d1536-65x32gd4k-u128-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F353 | K85/90895 | succeeded |
| cg169-lproject65-d1536-65x32gd4k-u256-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F353 | K85/91023 | succeeded |
| cg169-lproject65-d1536-65x32gd4k-u512-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F353 | K85/91279 | succeeded |
| cg169-lproject65-d1536-65x32gd4k-u768-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F353 | K85/91535 | succeeded |
| cg169-lproject65-d1536-65x4gd4k-u1024-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F353 | K86/91791 | succeeded |
| cg169-lproject65-d1536-65x4gd4k-u128-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F353 | K86/90895 | succeeded |
| cg169-lproject65-d1536-65x4gd4k-u256-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F353 | K86/91023 | succeeded |
| cg169-lproject65-d1536-65x4gd4k-u512-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F353 | K86/91279 | succeeded |
| cg169-lproject65-d1536-65x4gd4k-u768-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F353 | K86/91535 | succeeded |
| cg169-lproject65-d1536-65x8gd4k-u1024-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F353 | K91/91791 | succeeded |
| cg169-lproject65-d1536-65x8gd4k-u128-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F353 | K91/90895 | succeeded |
| cg169-lproject65-d1536-65x8gd4k-u256-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F353 | K91/91023 | succeeded |
| cg169-lproject65-d1536-65x8gd4k-u512-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F353 | K91/91279 | succeeded |
| cg169-lproject65-d1536-65x8gd4k-u768-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F353 | K91/91535 | succeeded |
| cg169-lproject65-d1536-65x8gd4ks65537-u128-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F353 | K93/90895 | succeeded |
| cg169-lproject65-d1536-65x8gd4ks65538-u128-a | eval11 | R33 | M | D25 | d1536 | ctx65k | F353 | K92/90895 | succeeded |
| cg169-lproject65-d2048-65x16gd4k-u1024-a | eval11 | R20 | M | D25 | d2048 | ctx65k | F353 | K105/221812 | succeeded |
| cg169-lproject65-d2048-65x16gd4k-u128-a | eval11 | R20 | M | D25 | d2048 | ctx65k | F353 | K105/220916 | succeeded |
| cg169-lproject65-d2048-65x16gd4k-u1536-a | eval11 | R20 | M | D25 | d2048 | ctx65k | F353 | K105/222324 | succeeded |
| cg169-lproject65-d2048-65x16gd4k-u256-a | eval11 | R20 | M | D25 | d2048 | ctx65k | F353 | K105/221044 | succeeded |
| cg169-lproject65-d2048-65x16gd4k-u32-a | eval11 | R20 | M | D25 | d2048 | ctx65k | F353 | K105/220820 | succeeded |
| cg169-lproject65-d2048-65x16gd4k-u64-a | eval11 | R20 | M | D25 | d2048 | ctx65k | F353 | K105/220852 | succeeded |
| cg169-lproject65-d2048-65x16gd4k-u768-a | eval11 | R20 | M | D25 | d2048 | ctx65k | F353 | K105/221556 | succeeded |
| cg169-lproject65-d2048-65x16gd4kcool-u2048-a | eval11 | R20 | M | D25 | d2048 | ctx65k | F353 | K106/222836 | succeeded |
| cg169-lproject65-d2048-65x16gd4kmean-u4096-a | train49 | R18 | TM | D25 | d2048 | ctx65k | F517 | K108/224884 | succeeded |
| cg169-lproject65-d2048-65x16gd4kmean-u5120-a | train49 | R18 | TM | D25 | d2048 | ctx65k | F541 | K112/225908 | succeeded |
| cg169-lproject65-d2048-65x16gd4kmean-u6144-a | train49 | R18 | TM | D25 | d2048 | ctx65k | F547 | K112/226932 | succeeded |
| cg169-lproject65-d2048-65x4gd4k-u1024-a | eval11 | R20 | M | D25 | d2048 | ctx65k | F353 | K114/221812 | succeeded |
| cg169-lproject65-d2048-65x4gd4k-u1850-a | eval11 | R20 | M | D25 | d2048 | ctx65k | F353 | K114/222638 | succeeded |
| cg169-lproject65-d2048-65x4gd4k-u2048-a | eval11 | R20 | M | D25 | d2048 | ctx65k | F353 | K114/222836 | succeeded |
| cg169-lproject65-d2048-65x4gd4k-u512-a | eval11 | R20 | M | D25 | d2048 | ctx65k | F353 | K114/221300 | succeeded |
| cg169-lproject65-d2048-65x8gd4k-u1024-a | eval11 | R20 | M | D25 | d2048 | ctx65k | F353 | K118/221812 | succeeded |
| cg169-lproject65-d2048-65x8gd4k-u1850-a | eval11 | R20 | M | D25 | d2048 | ctx65k | F353 | K118/222638 | succeeded |
| cg169-lproject65-d2048-65x8gd4k-u2048-a | eval11 | R20 | M | D25 | d2048 | ctx65k | F353 | K118/222836 | succeeded |
| cg169-lproject65-d2048-65x8gd4k-u512-a | eval11 | R20 | M | D25 | d2048 | ctx65k | F353 | K118/221300 | succeeded |
| cg169-lproject65-d768-65x16ad4k-u128-a | eval11 | R22 | M | D25 | d768 | ctx65k | F322 | K179/11548 | succeeded |
| cg169-lproject65-d768-65x16ad4k-u256-a | eval11 | R22 | M | D25 | d768 | ctx65k | F322 | K179/11676 | succeeded |
| cg169-lproject65-d768-65x16ad4k-u32-a | eval11 | R22 | M | D25 | d768 | ctx65k | F322 | K179/11452 | succeeded |
| cg169-lproject65-d768-65x16ad4k-u64-a | eval11 | R22 | M | D25 | d768 | ctx65k | F322 | K179/11484 | succeeded |
| cg169-lproject65-d768-65x16ad4k-u8-a | eval11 | R22 | M | D25 | d768 | ctx65k | F322 | K179/11428 | succeeded |
| cg169-lproject65-d768-65x16ad4kqg-u256-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K179/11676 | succeeded |
| cg169-lproject65-d768-65x16gd4k-u128-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K199/11548 | succeeded |
| cg169-lproject65-d768-65x16gd4k-u256-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K199/11676 | succeeded |
| cg169-lproject65-d768-65x16gd4k-u32-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K199/11452 | succeeded |
| cg169-lproject65-d768-65x16gd4k-u384-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K199/11804 | succeeded |
| cg169-lproject65-d768-65x16gd4k-u512-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K199/11932 | succeeded |
| cg169-lproject65-d768-65x16gd4k-u64-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K199/11484 | succeeded |
| cg169-lproject65-d768-65x16gd4k-u768-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K199/12188 | succeeded |
| cg169-lproject65-d768-65x16gd4k-u8-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K199/11428 | succeeded |
| cg169-lproject65-d768-65x16gd4kchoicerestricted-u128-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K159/11548 | succeeded |
| cg169-lproject65-d768-65x16gd4kchoicerestricted-u64-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K159/11484 | succeeded |
| cg169-lproject65-d768-65x16gd4kchoiceunrestricted-u128-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K160/11548 | succeeded |
| cg169-lproject65-d768-65x16gd4kchoiceunrestricted-u64-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K160/11484 | succeeded |
| cg169-lproject65-d768-65x16gd4kcool-u128-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K161/11548 | succeeded |
| cg169-lproject65-d768-65x16gd4kcool-u768-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K198/12188 | succeeded |
| cg169-lproject65-d768-65x16gd4klf128-u256-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K187/11676 | succeeded |
| cg169-lproject65-d768-65x16gd4kmean-u256-a | train49 | R24 | TM | D25 | d768 | ctx65k | F469 | K199/11676 | succeeded |
| cg169-lproject65-d768-65x16gd4kqa-u256-a | eval11 | R22 | M | D25 | d768 | ctx65k | F322 | K199/11676 | succeeded |
| cg169-lproject65-d768-65x16gd4ks65537-u128-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K180/11548 | succeeded |
| cg169-lproject65-d768-65x16gd4ks65537-u256-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K180/11676 | succeeded |
| cg169-lproject65-d768-65x16gd4ks65537-u32-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K180/11452 | succeeded |
| cg169-lproject65-d768-65x16gd4ks65537-u64-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K180/11484 | succeeded |
| cg169-lproject65-d768-65x16gd4ks65537-u8-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K180/11428 | succeeded |
| cg169-lproject65-d768-65x16gd4ks65538-u128-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K181/11548 | succeeded |
| cg169-lproject65-d768-65x16gd4ks65538-u256-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K181/11676 | succeeded |
| cg169-lproject65-d768-65x16gd4ks65538-u32-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K181/11452 | succeeded |
| cg169-lproject65-d768-65x16gd4ks65538-u64-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K181/11484 | succeeded |
| cg169-lproject65-d768-65x16gd4ks65538-u8-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K181/11428 | succeeded |
| cg169-lproject65-d768-65x16gd4ksf128-u256-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K189/11676 | succeeded |
| cg169-lproject65-d768-65x32gd4k-u128-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K201/11548 | succeeded |
| cg169-lproject65-d768-65x32gd4k-u256-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K201/11676 | succeeded |
| cg169-lproject65-d768-65x32gd4k-u32-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K201/11452 | succeeded |
| cg169-lproject65-d768-65x32gd4k-u64-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K201/11484 | succeeded |
| cg169-lproject65-d768-65x32gd4k-u8-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K201/11428 | succeeded |
| cg169-lproject65-d768-65x4gd4k-u128-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K209/11548 | succeeded |
| cg169-lproject65-d768-65x4gd4k-u256-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K209/11676 | succeeded |
| cg169-lproject65-d768-65x4gd4k-u32-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K209/11452 | succeeded |
| cg169-lproject65-d768-65x4gd4k-u64-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K209/11484 | succeeded |
| cg169-lproject65-d768-65x4gd4k-u8-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K209/11428 | succeeded |
| cg169-lproject65-d768-65x8gd4k-u128-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K220/11548 | succeeded |
| cg169-lproject65-d768-65x8gd4k-u256-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K220/11676 | succeeded |
| cg169-lproject65-d768-65x8gd4k-u32-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K220/11452 | succeeded |
| cg169-lproject65-d768-65x8gd4k-u64-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K220/11484 | succeeded |
| cg169-lproject65-d768-65x8gd4k-u8-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K220/11428 | succeeded |
| cg169-lproject65-d768-65x8gd4ks65537-u128-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K219/11548 | succeeded |
| cg169-lproject65-d768-65x8gd4ks65537-u256-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K219/11676 | succeeded |
| cg169-lproject65-d768-65x8gd4ks65537-u32-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K219/11452 | succeeded |
| cg169-lproject65-d768-65x8gd4ks65537-u64-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K219/11484 | succeeded |
| cg169-lproject65-d768-65x8gd4ks65537-u8-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K219/11428 | succeeded |
| cg169-lproject65-d768-65x8gd4ks65538-u128-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K218/11548 | succeeded |
| cg169-lproject65-d768-65x8gd4ks65538-u256-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K218/11676 | succeeded |
| cg169-lproject65-d768-65x8gd4ks65538-u32-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K218/11452 | succeeded |
| cg169-lproject65-d768-65x8gd4ks65538-u64-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K218/11484 | succeeded |
| cg169-lproject65-d768-65x8gd4ks65538-u8-a | eval11 | R22 | M | D25 | d768 | ctx65k | F353 | K218/11428 | succeeded |
| cg169-m64crossbooks262-d1024-262x16splitalignedmean-u44-a | train78 | R29 | TM | D07 | d1024 | ctx262k | F570 | K06/31144 | succeeded |
| cg169-m64crossbooks262-d1024-262x16splitcutmean-u44-a | train78 | R29 | TM | D07 | d1024 | ctx262k | F570 | K05/31144 | succeeded |
| cg169-m64crossbooks262-d1024-65matched-u22-a | train78 | R29 | M | D07 | d1024 | ctx262k | F341 | K42/31122 | succeeded |
| cg169-m64crossbooks262-d1536-262x16chunkmean-u64-a | train76 | R35 | TM | D07 | d1536 | ctx262k | F610 | K66/92495 | succeeded |
| cg169-m64crossbooks262-d1536-262x16dirmean-u64-a | train76 | R35 | TM | D07 | d1536 | ctx262k | F610 | K71/92495 | succeeded |
| cg169-m64crossbooks262-d1536-262x16splitalignedmean-u128-a | train78 | R35 | TM | D07 | d1536 | ctx262k | F640 | K69/92659 | succeeded |
| cg169-m64crossbooks262-d1536-262x16splitcutmean-u128-a | train78 | R35 | TM | D07 | d1536 | ctx262k | F640 | K70/92659 | succeeded |
| cg169-m64crossbooks262-d1536-262x16transfer-u64-cut-g50-a | train76 | R18 | HT | D07 | d1536 | ctx262k | F597 | K71/92495 | succeeded |
| cg169-m64crossbooks262-d1536-65matched-u64-a | train78 | R35 | M | D07 | d1536 | ctx262k | F341 | K76/92595 | succeeded |
| cg169-m64crossbooks262-d1536-65matchedmean-u64-a | train76 | R35 | TM | D07 | d1536 | ctx262k | F631 | K76/92595 | succeeded |
| cg169-m64crossbooks262-d2048-65dir-a | train76 | R18 | M | D07 | d2048 | ctx262k | F331 | K108/224884 | succeeded |
| cg169-m64crossbooks262-d768-262x16splitalignedmean-u16-a | train78 | R24 | TM | D07 | d768 | ctx262k | F472 | K150/11705 | succeeded |
| cg169-m64crossbooks262-d768-262x16splitcutmean-u16-a | train78 | R24 | TM | D07 | d768 | ctx262k | F472 | K151/11705 | succeeded |
| cg169-m64crossbooks262-d768-65matched-u8-a | train78 | R24 | M | D07 | d768 | ctx262k | F341 | K190/11697 | succeeded |
| cg169-m64crossbooks262-q2b-a | train76 | R37 | M | D07 | 2B | qwen | F431 | – | succeeded |
| cg169-m64fresh262-d1536-262x16splitalignedmean-u128-a | train83 | R35 | TM | D11 | d1536 | ctx262k | F642 | K69/92659 | running |
| cg169-m64fresh262-d1536-65matched-u64-a | train83 | R35 | M | D11 | d1536 | ctx262k | F350 | K76/92595 | running |
| cg169-m64newbooks262-d1536-262x16splitalignedmean-u128-a | train78 | R35 | TM | D16 | d1536 | ctx262k | F640 | K69/92659 | succeeded |
| cg169-m64newbooks262-d1536-65matched-u64-a | train78 | R35 | M | D16 | d1536 | ctx262k | F341 | K76/92595 | succeeded |
| cg169-m64project262-d1024-262x16splitalignedmean-u44-a | train78 | R29 | TM | D22 | d1024 | ctx262k | F572 | K06/31144 | succeeded |
| cg169-m64project262-d1024-262x16splitcutmean-u44-a | train78 | R29 | TM | D22 | d1024 | ctx262k | F572 | K05/31144 | succeeded |
| cg169-m64project262-d1024-65matched-u22-a | train78 | R29 | M | D22 | d1024 | ctx262k | F350 | K42/31122 | succeeded |
| cg169-m64project262-d1536-262x16chunkmean-u64-a | train76 | R35 | TM | D22 | d1536 | ctx262k | F612 | K66/92495 | succeeded |
| cg169-m64project262-d1536-262x16dirmean-u64-a | train76 | R35 | TM | D22 | d1536 | ctx262k | F612 | K71/92495 | succeeded |
| cg169-m64project262-d1536-262x16splitalignedmean-u128-a | train78 | R35 | TM | D22 | d1536 | ctx262k | F642 | K69/92659 | succeeded |
| cg169-m64project262-d1536-262x16splitcutmean-u128-a | train78 | R35 | TM | D22 | d1536 | ctx262k | F642 | K70/92659 | succeeded |
| cg169-m64project262-d1536-262x16transfer-u64-cut-g50-a | train76 | R18 | HT | D22 | d1536 | ctx262k | F599 | K71/92495 | succeeded |
| cg169-m64project262-d1536-65matched-u64-a | train78 | R35 | M | D22 | d1536 | ctx262k | F350 | K76/92595 | succeeded |
| cg169-m64project262-d1536-65matchedmean-u64-a | train76 | R35 | TM | D22 | d1536 | ctx262k | F633 | K76/92595 | succeeded |
| cg169-m64project262-d2048-65dir-a | train76 | R18 | M | D22 | d2048 | ctx262k | F333 | K108/224884 | succeeded |
| cg169-m64project262-d768-262x16splitalignedmean-u16-a | train78 | R24 | TM | D22 | d768 | ctx262k | F474 | K150/11705 | succeeded |
| cg169-m64project262-d768-262x16splitcutmean-u16-a | train78 | R24 | TM | D22 | d768 | ctx262k | F474 | K151/11705 | succeeded |
| cg169-m64project262-d768-65matched-u8-a | train78 | R24 | M | D22 | d768 | ctx262k | F350 | K190/11697 | succeeded |
| cg169-m64project262-q2b-a | train76 | R37 | M | D22 | 2B | qwen | F465 | – | succeeded |
| cg169-ml65-d768-65x16gr-u512-recent1-tok | train36 | R40 | ML | D02 | d768 | ctx65k | F382 | K196/15281 | succeeded |
| cg169-ml65-d768-65x16gr-u512-recent4-tok | train36 | R40 | ML | D02 | d768 | ctx65k | F384 | K196/15281 | succeeded |
| cg169-ml65-d768-65x16gr-u512-spread0-tok | train36 | R40 | ML | D02 | d768 | ctx65k | F381 | K196/15281 | succeeded |
| cg169-ml65-d768-65x16gr-u512-spread1-tok | train36 | R40 | ML | D02 | d768 | ctx65k | F383 | K196/15281 | succeeded |
| cg169-ml65-d768-65x16gr-u512-spread16-tok | train36 | R40 | ML | D02 | d768 | ctx65k | F386 | K196/15281 | succeeded |
| cg169-ml65-d768-65x16gr-u512-spread4-tok | train36 | R40 | ML | D02 | d768 | ctx65k | F385 | K196/15281 | succeeded |
| cg169-newbooks262-d1536-262x16chunkmean-u64-a | train56 | R35 | TM | D16 | d1536 | ctx262k | F613 | K66/92495 | succeeded |
| cg169-newbooks262-d1536-262x16dir-u128-a | train54 | R35 | M | D16 | d1536 | ctx262k | F339 | K71/92559 | succeeded |
| cg169-newbooks262-d1536-262x16dir-u64-a | train54 | R35 | M | D16 | d1536 | ctx262k | F339 | K71/92495 | succeeded |
| cg169-newbooks262-d1536-262x16dirmean-u128-a | train54 | R35 | TM | D16 | d1536 | ctx262k | F623 | K71/92559 | succeeded |
| cg169-newbooks262-d1536-262x16dirmean-u64-a | train54 | R35 | TM | D16 | d1536 | ctx262k | F613 | K71/92495 | succeeded |
| cg169-newbooks262-d1536-262x16pool-u64-a | train65 | R35 | M | D16 | d1536 | ctx262k | F339 | K68/92495 | succeeded |
| cg169-newbooks262-d1536-262x16poolmean-u64-a | train65 | R35 | TM | D16 | d1536 | ctx262k | F613 | K68/92495 | succeeded |
| cg169-newbooks262-d1536-262x16split-u128-a | train61 | R35 | M | D16 | d1536 | ctx262k | F339 | K69/92659 | succeeded |
| cg169-newbooks262-d1536-262x16splitalignedlightmean-u128-a | train76 | R35 | SW | D16 | d1536 | ctx262k | F638 | K69/92659 | succeeded |
| cg169-newbooks262-d1536-262x16splitalignedmean-u128-a | train62 | R35 | TM | D16 | d1536 | ctx262k | F638 | K69/92659 | succeeded |
| cg169-newbooks262-d1536-262x16transfer-u64-cut-g50-a | train60 | R18 | HT | D16 | d1536 | ctx262k | F600 | K71/92495 | succeeded |
| cg169-newbooks262-d1536-65dir-a | train54 | R35 | M | D16 | d1536 | ctx262k | F339 | K77/92431 | succeeded |
| cg169-newbooks262-d1536-65matched-u128-a | train57 | R35 | M | D16 | d1536 | ctx262k | F339 | K76/92758 | succeeded |
| cg169-newbooks262-d1536-65matched-u64-a | train78 | R35 | M | D16 | d1536 | ctx262k | F339 | K76/92595 | succeeded |
| cg169-newbooks262-d1536-65matchedlightmean-u128-a | train76 | R35 | SW | D16 | d1536 | ctx262k | F644 | K76/92758 | succeeded |
| cg169-newbooks262-d1536-65matchedmean-u128-a | train57 | R35 | TM | D16 | d1536 | ctx262k | F644 | K76/92758 | succeeded |
| cg169-newbooks262-d1536-65matchedmean-u64-a | train57 | R35 | TM | D16 | d1536 | ctx262k | F634 | K76/92595 | succeeded |
| cg169-newbooks262-q2b-tok | eval19 | R37 | M | D16 | 2B | qwen | F428 | – | succeeded |
| cg169-newbooks65-q2b-tok | eval19 | R37 | M | D17 | 2B | qwen | F429 | – | succeeded |
| cg169-newton65-d1024-65x16gr-u512-a | eval18 | R32 | NW | D02 | d1024 | ctx65k | F380 | K21/40024 | succeeded |
| cg169-newton65-d2048-65x16gr-u512-a | eval18 | R20 | NW | D02 | d2048 | ctx65k | F379 | K111/223348 | succeeded |
| cg169-newton65-d768-65x16gr-u512-a | eval17 | R40 | NW | D02 | d768 | ctx65k | F380 | K196/15281 | failed |
| cg169-newton65-d768-65x16gr-u512-b | eval18 | R40 | NW | D02 | d768 | ctx65k | F380 | K196/15281 | succeeded |
| cg169-newtonh65-d1024-65x16gsr-u1429-a | eval18 | R32 | NW | D14 | d1024 | ctx65k | F373 | K33/40941 | succeeded |
| cg169-newtonh65-d2048-65x16gr-u512-a | eval18 | R20 | NW | D14 | d2048 | ctx65k | F372 | K111/223348 | succeeded |
| cg169-newtonh65-d768-65x16gr-u534-a | eval18 | R40 | NW | D14 | d768 | ctx65k | F373 | K196/15303 | succeeded |
| cg169-newtonp65-d1024-65x16gsr-u1429-a | eval18 | R32 | NW | D21 | d1024 | ctx65k | F411 | K33/40941 | succeeded |
| cg169-newtonp65-d2048-65x16gr-u512-a | eval18 | R20 | NW | D21 | d2048 | ctx65k | F410 | K111/223348 | succeeded |
| cg169-newtonp65-d768-65x16gr-u534-a | eval18 | R40 | NW | D21 | d768 | ctx65k | F411 | K196/15303 | succeeded |
| cg169-o16-d1536-16-a | eval6 | R32 | M | D18 | d1536 | ctx16k | F12 | – | succeeded |
| cg169-o16-d1536-4-a | eval6 | R32 | M | D18 | d1536 | ctx4k | F12 | – | succeeded |
| cg169-o16-d2048-16x16g-u2048-a | eval11 | R20 | M | D18 | d2048 | ctx16k | F317 | K95/222836 | succeeded |
| cg169-o16-d2048-16x4-u2048-a | eval11 | R20 | M | D18 | d2048 | ctx16k | – | K97/222836 | succeeded |
| cg169-o16-q08-a | eval6 | R41 | M | D18 | 0.8B | qwen | – | – | succeeded |
| cg169-o16-q2b-a | eval6 | R41 | M | D18 | 2B | qwen | – | – | succeeded |
| cg169-o262-d1024-65x16g-u1429-a | eval11 | R32 | M | D19 | d1024 | ctx65k | F329 | K33/40941 | succeeded |
| cg169-o262-d1024-65x4-u1429-a | eval11 | R32 | M | D19 | d1024 | ctx65k | – | K56/40941 | succeeded |
| cg169-o262-d1024-65x4l-u1429-a | eval11 | R32 | M | D19 | d1024 | ctx65k | F79 | K56/40941 | succeeded |
| cg169-o262-d1536-262-a | eval6 | R32 | M | D19 | d1536 | ctx262k | – | – | succeeded |
| cg169-o262-d1536-65-a | eval6 | R32 | M | D19 | d1536 | ctx65k | – | – | succeeded |
| cg169-o262-d1536-65l200-a | eval6 | R32 | M | D19 | d1536 | ctx65k | F79 | – | succeeded |
| cg169-o262-d2048-262x16ih-u128-a | eval11 | R20 | M | D19 | d2048 | ctx262k | F329 | K100/225012 | succeeded |
| cg169-o262-d2048-65ih-a | eval11 | R20 | M | D19 | d2048 | ctx262k | F329 | K107/224884 | succeeded |
| cg169-o262-d2048-65x16g-u512-a | eval11 | R20 | M | D19 | d2048 | ctx65k | F329 | K111/223348 | succeeded |
| cg169-o262-d2048-65x4-u512-a | eval11 | R20 | M | D19 | d2048 | ctx65k | – | K116/223348 | succeeded |
| cg169-o262-d2048-65x4l-u512-a | eval11 | R20 | M | D19 | d2048 | ctx65k | F79 | K116/223348 | succeeded |
| cg169-o262-q2b-a | eval11 | R41 | M | D19 | 2B | qwen | – | – | succeeded |
| cg169-o65-d1024-65x16gsr-u1024-a | eval11 | R40 | M | D20 | d1024 | ctx65k | F359 | K20/40536 | succeeded |
| cg169-o65-d1024-65x16gsr-u1429-a | eval11 | R40 | M | D20 | d1024 | ctx65k | F359 | K33/40941 | succeeded |
| cg169-o65-d1024-65x4s-u1024-a | eval11 | R40 | M | D20 | d1024 | ctx65k | – | K49/40536 | succeeded |
| cg169-o65-d1024-65x4s-u1429-a | eval11 | R40 | M | D20 | d1024 | ctx65k | – | K56/40941 | succeeded |
| cg169-o65-d1536-16-a | eval6 | R32 | M | D20 | d1536 | ctx16k | – | – | succeeded |
| cg169-o65-d1536-16l200-a | eval6 | R32 | M | D20 | d1536 | ctx16k | F65 | – | succeeded |
| cg169-o65-d1536-262-a | eval6 | R32 | M | D20 | d1536 | ctx262k | – | – | succeeded |
| cg169-o65-d1536-4-a | eval6 | R32 | M | D20 | d1536 | ctx4k | – | – | succeeded |
| cg169-o65-d1536-65-a | eval6 | R32 | M | D20 | d1536 | ctx65k | – | – | succeeded |
| cg169-o65-d2048-65x16gr-u1024-a | eval11 | R20 | M | D20 | d2048 | ctx65k | F359 | K107/223860 | succeeded |
| cg169-o65-d2048-65x16gr-u2048-a | eval11 | R20 | M | D20 | d2048 | ctx65k | F359 | K107/224884 | succeeded |
| cg169-o65-d2048-65x16gr-u512-a | eval11 | R20 | M | D20 | d2048 | ctx65k | F359 | K111/223348 | succeeded |
| cg169-o65-d2048-65x4-u512-a | eval11 | R20 | M | D20 | d2048 | ctx65k | – | K116/223348 | succeeded |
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
| cg169-p16-d1024-16x16ge-u256-a | eval11 | R40 | M | D01 | d1024 | ctx16k | F323 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16gf-u256-a | eval11 | R40 | M | D01 | d1024 | ctx16k | F414 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16gm-u256-a | eval11 | R40 | M | D01 | d1024 | ctx16k | F325 | K03/30808 | succeeded |
| cg169-p16-d1024-16x16gx-u256-a | eval11 | R40 | M | D01 | d1024 | ctx16k | F327 | K03/30808 | succeeded |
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
| cg169-p16-d2048-16x1-u128-a | eval8 | R20 | M | D01 | d2048 | ctx16k | – | K94/220916 | succeeded |
| cg169-p16-d2048-16x1-u256-a | eval8 | R20 | M | D01 | d2048 | ctx16k | – | K94/221044 | succeeded |
| cg169-p16-d2048-16x1-u32-a | eval8 | R20 | M | D01 | d2048 | ctx16k | – | K94/220820 | succeeded |
| cg169-p16-d2048-16x1-u8-a | eval8 | R20 | M | D01 | d2048 | ctx16k | – | K94/220796 | succeeded |
| cg169-p16-d2048-16x16-u128-a | eval8 | R20 | M | D01 | d2048 | ctx16k | – | K96/220916 | succeeded |
| cg169-p16-d2048-16x16-u256-a | eval8 | R20 | M | D01 | d2048 | ctx16k | – | K96/221044 | succeeded |
| cg169-p16-d2048-16x16-u32-a | eval8 | R20 | M | D01 | d2048 | ctx16k | – | K96/220820 | succeeded |
| cg169-p16-d2048-16x16-u8-a | eval8 | R20 | M | D01 | d2048 | ctx16k | – | K96/220796 | succeeded |
| cg169-p16-d2048-16x16g-u1024-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F320 | K95/221812 | succeeded |
| cg169-p16-d2048-16x16g-u128-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F320 | K95/220916 | succeeded |
| cg169-p16-d2048-16x16g-u2048-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F320 | K95/222836 | succeeded |
| cg169-p16-d2048-16x16g-u256-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F320 | K95/221044 | succeeded |
| cg169-p16-d2048-16x16g-u32-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F320 | K95/220820 | succeeded |
| cg169-p16-d2048-16x16g-u512-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F320 | K95/221300 | succeeded |
| cg169-p16-d2048-16x16g-u8-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F320 | K95/220796 | succeeded |
| cg169-p16-d2048-16x4-u1024-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F662 | K97/221812 | succeeded |
| cg169-p16-d2048-16x4-u128-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F662 | K97/220916 | succeeded |
| cg169-p16-d2048-16x4-u2048-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F662 | K97/222836 | succeeded |
| cg169-p16-d2048-16x4-u256-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F662 | K97/221044 | succeeded |
| cg169-p16-d2048-16x4-u32-a | eval8 | R20 | M | D01 | d2048 | ctx16k | – | K97/220820 | succeeded |
| cg169-p16-d2048-16x4-u512-a | eval11 | R20 | M | D01 | d2048 | ctx16k | F662 | K97/221300 | succeeded |
| cg169-p16-d2048-16x4-u8-a | eval8 | R20 | M | D01 | d2048 | ctx16k | – | K97/220796 | succeeded |
| cg169-p16-d512-16x1-u128-a | eval4 | R40 | M | D01 | d512 | ctx16k | F08 | K119/4058 | succeeded |
| cg169-p16-d512-16x1-u256-a | eval4 | R40 | M | D01 | d512 | ctx16k | F08 | K119/4186 | succeeded |
| cg169-p16-d512-16x1-u32-a | eval4 | R40 | M | D01 | d512 | ctx16k | F08 | K119/3962 | succeeded |
| cg169-p16-d512-16x1-u8-a | eval4 | R40 | M | D01 | d512 | ctx16k | F08 | K119/3938 | succeeded |
| cg169-p16-d512-16x16-u128-a | eval4 | R40 | M | D01 | d512 | ctx16k | F08 | K122/4058 | succeeded |
| cg169-p16-d512-16x16-u256-a | eval4 | R40 | M | D01 | d512 | ctx16k | F08 | K122/4186 | succeeded |
| cg169-p16-d512-16x16-u32-a | eval4 | R40 | M | D01 | d512 | ctx16k | F08 | K122/3962 | succeeded |
| cg169-p16-d512-16x16-u8-a | eval4 | R40 | M | D01 | d512 | ctx16k | F08 | K122/3938 | succeeded |
| cg169-p16-d512-16x16d16-u128-a | eval8 | R40 | M | D01 | d512 | ctx16k | – | K120/4058 | succeeded |
| cg169-p16-d512-16x16d16-u256-a | eval8 | R40 | M | D01 | d512 | ctx16k | – | K120/4186 | succeeded |
| cg169-p16-d512-16x16d16-u32-a | eval8 | R40 | M | D01 | d512 | ctx16k | – | K120/3962 | succeeded |
| cg169-p16-d512-16x16d16-u8-a | eval8 | R40 | M | D01 | d512 | ctx16k | – | K120/3938 | succeeded |
| cg169-p16-d512-16x16d4-u128-a | eval8 | R40 | M | D01 | d512 | ctx16k | – | K121/4058 | succeeded |
| cg169-p16-d512-16x16d4-u256-a | eval8 | R40 | M | D01 | d512 | ctx16k | – | K121/4186 | succeeded |
| cg169-p16-d512-16x16d4-u32-a | eval8 | R40 | M | D01 | d512 | ctx16k | – | K121/3962 | succeeded |
| cg169-p16-d512-16x16d4-u8-a | eval8 | R40 | M | D01 | d512 | ctx16k | – | K121/3938 | succeeded |
| cg169-p16-d512-16x16g-u128-a | eval6 | R40 | M | D01 | d512 | ctx16k | F316 | K123/4058 | succeeded |
| cg169-p16-d512-16x16g-u256-a | eval6 | R40 | M | D01 | d512 | ctx16k | F316 | K123/4186 | succeeded |
| cg169-p16-d512-16x16g-u32-a | eval6 | R40 | M | D01 | d512 | ctx16k | F316 | K123/3962 | succeeded |
| cg169-p16-d512-16x16g-u8-a | eval6 | R40 | M | D01 | d512 | ctx16k | F316 | K123/3938 | succeeded |
| cg169-p16-d512-16x16ga-u128-a | eval8 | R40 | M | D01 | d512 | ctx16k | F324 | K124/4058 | succeeded |
| cg169-p16-d512-16x16ga-u256-a | eval8 | R40 | M | D01 | d512 | ctx16k | F324 | K124/4186 | succeeded |
| cg169-p16-d512-16x16ga-u32-a | eval8 | R40 | M | D01 | d512 | ctx16k | F324 | K124/3962 | succeeded |
| cg169-p16-d512-16x16ga-u8-a | eval8 | R40 | M | D01 | d512 | ctx16k | F324 | K124/3938 | succeeded |
| cg169-p16-d512-16x16gs-u256-a | eval6 | R40 | M | D01 | d512 | ctx16k | – | K123/4186 | succeeded |
| cg169-p16-d512-16x16lr-u128-a | eval11 | R40 | M | D01 | d512 | ctx16k | – | K125/4058 | succeeded |
| cg169-p16-d512-16x16lr-u256-a | eval11 | R40 | M | D01 | d512 | ctx16k | – | K125/4186 | succeeded |
| cg169-p16-d512-16x16lr-u32-a | eval11 | R40 | M | D01 | d512 | ctx16k | – | K125/3962 | succeeded |
| cg169-p16-d512-16x16lr-u8-a | eval11 | R40 | M | D01 | d512 | ctx16k | – | K125/3938 | succeeded |
| cg169-p16-d512-16x16replay-u128-a | eval11 | R40 | M | D01 | d512 | ctx16k | – | K126/4058 | succeeded |
| cg169-p16-d512-16x16replay-u256-a | eval11 | R40 | M | D01 | d512 | ctx16k | – | K126/4186 | succeeded |
| cg169-p16-d512-16x16replay-u32-a | eval11 | R40 | M | D01 | d512 | ctx16k | – | K126/3962 | succeeded |
| cg169-p16-d512-16x16replay-u8-a | eval11 | R40 | M | D01 | d512 | ctx16k | – | K126/3938 | succeeded |
| cg169-p16-d512-16x16sg-u256-a | eval6 | R40 | M | D01 | d512 | ctx16k | F316 | K122/4186 | succeeded |
| cg169-p16-d512-16x16tail-u256-a | eval8 | R40 | M | D01 | d512 | ctx16k | F80 | K122/4186 | succeeded |
| cg169-p16-d512-16x4-u1024-a | eval11 | R40 | M | D01 | d512 | ctx16k | – | K127/4954 | succeeded |
| cg169-p16-d512-16x4-u1153-a | eval11 | R40 | M | D01 | d512 | ctx16k | – | K127/5083 | succeeded |
| cg169-p16-d512-16x4-u128-a | eval11 | R40 | M | D01 | d512 | ctx16k | – | K129/4058 | succeeded |
| cg169-p16-d512-16x4-u256-a | eval8 | R40 | M | D01 | d512 | ctx16k | – | K129/4186 | succeeded |
| cg169-p16-d512-16x4-u32-a | eval11 | R40 | M | D01 | d512 | ctx16k | – | K129/3962 | succeeded |
| cg169-p16-d512-16x4-u512-a | eval11 | R40 | M | D01 | d512 | ctx16k | – | K127/4442 | succeeded |
| cg169-p16-d512-16x4-u8-a | eval11 | R40 | M | D01 | d512 | ctx16k | – | K129/3938 | succeeded |
| cg169-p16-d512-16x4g-u128-a | eval11 | R40 | M | D01 | d512 | ctx16k | F324 | K131/4058 | succeeded |
| cg169-p16-d512-16x4g-u256-a | eval11 | R40 | M | D01 | d512 | ctx16k | F324 | K131/4186 | succeeded |
| cg169-p16-d512-16x4g-u32-a | eval11 | R40 | M | D01 | d512 | ctx16k | F324 | K131/3962 | succeeded |
| cg169-p16-d512-16x4g-u8-a | eval11 | R40 | M | D01 | d512 | ctx16k | F324 | K131/3938 | succeeded |
| cg169-p16-d512-16x4gs-u128-a | eval11 | R40 | M | D01 | d512 | ctx16k | F324 | K130/4058 | succeeded |
| cg169-p16-d512-16x4gs-u256-a | eval11 | R40 | M | D01 | d512 | ctx16k | F324 | K130/4186 | succeeded |
| cg169-p16-d512-16x4gs-u32-a | eval11 | R40 | M | D01 | d512 | ctx16k | F324 | K130/3962 | succeeded |
| cg169-p16-d512-16x4gs-u8-a | eval11 | R40 | M | D01 | d512 | ctx16k | F324 | K130/3938 | succeeded |
| cg169-p16-d512-16x4gs75-u32-a | eval11 | R40 | M | D01 | d512 | ctx16k | F324 | K132/3962 | succeeded |
| cg169-p16-d512-16x4gs75-u8-a | eval11 | R40 | M | D01 | d512 | ctx16k | F324 | K132/3938 | succeeded |
| cg169-p16-d512-16x4s-u128-a | eval11 | R40 | M | D01 | d512 | ctx16k | – | K128/4058 | succeeded |
| cg169-p16-d512-16x4s-u256-a | eval11 | R40 | M | D01 | d512 | ctx16k | – | K128/4186 | succeeded |
| cg169-p16-d512-16x4s-u32-a | eval11 | R40 | M | D01 | d512 | ctx16k | – | K128/3962 | succeeded |
| cg169-p16-d512-16x4s-u8-a | eval11 | R40 | M | D01 | d512 | ctx16k | – | K128/3938 | succeeded |
| cg169-p16-d512-16x4tail-u256-a | eval8 | R40 | M | D01 | d512 | ctx16k | F80 | K129/4186 | succeeded |
| cg169-p16-d512-16x64-u256-a | eval8 | R40 | M | D01 | d512 | ctx16k | – | K133/4186 | succeeded |
| cg169-p16-d768-16x1-u128-a | eval4 | R40 | M | D01 | d768 | ctx16k | F08 | K143/11548 | succeeded |
| cg169-p16-d768-16x1-u256-a | eval4 | R40 | M | D01 | d768 | ctx16k | – | K143/11676 | succeeded |
| cg169-p16-d768-16x1-u32-a | eval4 | R40 | M | D01 | d768 | ctx16k | F08 | K143/11452 | succeeded |
| cg169-p16-d768-16x1-u8-a | eval4 | R40 | M | D01 | d768 | ctx16k | F08 | K143/11428 | succeeded |
| cg169-p16-d768-16x16-u128-a | eval4 | R40 | M | D01 | d768 | ctx16k | F08 | K144/11548 | succeeded |
| cg169-p16-d768-16x16-u256-a | eval4 | R40 | M | D01 | d768 | ctx16k | – | K144/11676 | succeeded |
| cg169-p16-d768-16x16-u32-a | eval4 | R40 | M | D01 | d768 | ctx16k | F08 | K144/11452 | succeeded |
| cg169-p16-d768-16x16-u8-a | eval4 | R40 | M | D01 | d768 | ctx16k | F08 | K144/11428 | succeeded |
| cg169-p16-d768-16x16g-u128-a | eval8 | R40 | M | D01 | d768 | ctx16k | F317 | K145/11548 | succeeded |
| cg169-p16-d768-16x16g-u256-a | eval8 | R40 | M | D01 | d768 | ctx16k | F317 | K145/11676 | succeeded |
| cg169-p16-d768-16x16g-u32-a | eval8 | R40 | M | D01 | d768 | ctx16k | F317 | K145/11452 | succeeded |
| cg169-p16-d768-16x16g-u8-a | eval8 | R40 | M | D01 | d768 | ctx16k | F317 | K145/11428 | succeeded |
| cg169-p16-d768-16x16tail-u256-a | eval8 | R40 | M | D01 | d768 | ctx16k | F80 | K144/11676 | succeeded |
| cg169-p16-d768-16x4-u128-a | eval8 | R40 | M | D01 | d768 | ctx16k | – | K146/11548 | succeeded |
| cg169-p16-d768-16x4-u256-a | eval8 | R40 | M | D01 | d768 | ctx16k | – | K146/11676 | succeeded |
| cg169-p16-d768-16x4-u32-a | eval8 | R40 | M | D01 | d768 | ctx16k | – | K146/11452 | succeeded |
| cg169-p16-d768-16x4-u8-a | eval8 | R40 | M | D01 | d768 | ctx16k | – | K146/11428 | succeeded |
| cg169-p16-d768-16x4g-u128-a | eval11 | R40 | M | D01 | d768 | ctx16k | F324 | K147/11548 | succeeded |
| cg169-p16-d768-16x4g-u256-a | eval11 | R40 | M | D01 | d768 | ctx16k | F324 | K147/11676 | succeeded |
| cg169-p16-d768-16x4g-u32-a | eval11 | R40 | M | D01 | d768 | ctx16k | F324 | K147/11452 | succeeded |
| cg169-p16-d768-16x4g-u8-a | eval11 | R40 | M | D01 | d768 | ctx16k | F324 | K147/11428 | succeeded |
| cg169-p65-d1024-65x1-u1024-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F446 | K16/40536 | succeeded |
| cg169-p65-d1024-65x1-u128-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F446 | K17/39640 | succeeded |
| cg169-p65-d1024-65x1-u256-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F446 | K16/39768 | succeeded |
| cg169-p65-d1024-65x1-u32-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F446 | K17/39544 | succeeded |
| cg169-p65-d1024-65x1-u512-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F446 | K16/40024 | succeeded |
| cg169-p65-d1024-65x1-u64-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F446 | K17/39576 | succeeded |
| cg169-p65-d1024-65x1-u8-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F446 | K17/39520 | succeeded |
| cg169-p65-d1024-65x16-u1024-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F446 | K18/40536 | succeeded |
| cg169-p65-d1024-65x16-u128-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F446 | K18/39640 | succeeded |
| cg169-p65-d1024-65x16-u1429-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F459 | K31/40941 | succeeded |
| cg169-p65-d1024-65x16-u256-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F446 | K18/39768 | succeeded |
| cg169-p65-d1024-65x16-u32-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F446 | K18/39544 | succeeded |
| cg169-p65-d1024-65x16-u512-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F446 | K18/40024 | succeeded |
| cg169-p65-d1024-65x16-u64-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F446 | K18/39576 | succeeded |
| cg169-p65-d1024-65x16-u8-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F446 | K18/39520 | succeeded |
| cg169-p65-d1024-65x16ad4k-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K37/30680 | succeeded |
| cg169-p65-d1024-65x16ad4k-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K37/30808 | succeeded |
| cg169-p65-d1024-65x16ad4k-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K37/30584 | succeeded |
| cg169-p65-d1024-65x16ad4k-u384-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K37/30936 | succeeded |
| cg169-p65-d1024-65x16ad4k-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K37/30616 | succeeded |
| cg169-p65-d1024-65x16ad4k-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K37/30560 | succeeded |
| cg169-p65-d1024-65x16ad4kqg-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K37/30808 | succeeded |
| cg169-p65-d1024-65x16g-u1024-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F450 | K21/40536 | succeeded |
| cg169-p65-d1024-65x16g-u128-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F450 | K30/39640 | succeeded |
| cg169-p65-d1024-65x16g-u1429-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K32/40941 | succeeded |
| cg169-p65-d1024-65x16g-u256-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F450 | K21/39768 | succeeded |
| cg169-p65-d1024-65x16g-u32-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F450 | K30/39544 | succeeded |
| cg169-p65-d1024-65x16g-u512-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F450 | K21/40024 | succeeded |
| cg169-p65-d1024-65x16g-u64-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F450 | K30/39576 | succeeded |
| cg169-p65-d1024-65x16g-u8-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F450 | K30/39520 | succeeded |
| cg169-p65-d1024-65x16gavg-u128-a | train41 | R40 | Z | D02 | d1024 | ctx65k | F90 | K20/39640 | succeeded |
| cg169-p65-d1024-65x16gavg-u256-a | train41 | R40 | Z | D02 | d1024 | ctx65k | F83 | K20/39768 | succeeded |
| cg169-p65-d1024-65x16gavg-u512-a | train41 | R40 | Z | D02 | d1024 | ctx65k | F84 | K20/40024 | succeeded |
| cg169-p65-d1024-65x16gd4k-u1024-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K19/31576 | succeeded |
| cg169-p65-d1024-65x16gd4k-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K45/30680 | succeeded |
| cg169-p65-d1024-65x16gd4k-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K45/30808 | succeeded |
| cg169-p65-d1024-65x16gd4k-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K45/30584 | succeeded |
| cg169-p65-d1024-65x16gd4k-u384-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K45/30936 | succeeded |
| cg169-p65-d1024-65x16gd4k-u512-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K45/31064 | succeeded |
| cg169-p65-d1024-65x16gd4k-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K45/30616 | succeeded |
| cg169-p65-d1024-65x16gd4k-u768-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K45/31320 | succeeded |
| cg169-p65-d1024-65x16gd4k-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K45/30560 | succeeded |
| cg169-p65-d1024-65x16gd4k-u896-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K19/31448 | succeeded |
| cg169-p65-d1024-65x16gd4kcap1p15m-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K27/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kcap1p15m-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K27/30584 | succeeded |
| cg169-p65-d1024-65x16gd4kcap1p15m-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K27/30616 | succeeded |
| cg169-p65-d1024-65x16gd4kcap1p15m-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K27/30560 | succeeded |
| cg169-p65-d1024-65x16gd4kcap1p35m-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K22/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kcap1p35m-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K22/30584 | succeeded |
| cg169-p65-d1024-65x16gd4kcap1p35m-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K22/30616 | succeeded |
| cg169-p65-d1024-65x16gd4kcap1p35m-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K22/30560 | succeeded |
| cg169-p65-d1024-65x16gd4kcool-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K34/30808 | succeeded |
| cg169-p65-d1024-65x16gd4kcool-u768-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K46/31320 | succeeded |
| cg169-p65-d1024-65x16gd4kgattn2-u128-a | train35 | R40 | M | D02 | d1024 | ctx65k | F451 | K24/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kgattn2-u32-a | train35 | R40 | M | D02 | d1024 | ctx65k | F451 | K24/30584 | succeeded |
| cg169-p65-d1024-65x16gd4kgattn2-u64-a | train35 | R40 | M | D02 | d1024 | ctx65k | F451 | K24/30616 | succeeded |
| cg169-p65-d1024-65x16gd4kgattn2-u8-a | train35 | R40 | M | D02 | d1024 | ctx65k | F451 | K24/30560 | succeeded |
| cg169-p65-d1024-65x16gd4kgattn4-u128-a | train35 | R40 | M | D02 | d1024 | ctx65k | F451 | K25/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kgattn4-u32-a | train35 | R40 | M | D02 | d1024 | ctx65k | F451 | K25/30584 | succeeded |
| cg169-p65-d1024-65x16gd4kgattn4-u64-a | train35 | R40 | M | D02 | d1024 | ctx65k | F451 | K25/30616 | succeeded |
| cg169-p65-d1024-65x16gd4kgattn4-u8-a | train35 | R40 | M | D02 | d1024 | ctx65k | F451 | K25/30560 | succeeded |
| cg169-p65-d1024-65x16gd4kkv1-u128-a | train33 | R40 | M | D02 | d1024 | ctx65k | F452 | K26/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kkv1-u256-a | train33 | R40 | M | D02 | d1024 | ctx65k | F452 | K40/30808 | succeeded |
| cg169-p65-d1024-65x16gd4kkv1-u32-a | train33 | R40 | M | D02 | d1024 | ctx65k | F452 | K26/30584 | succeeded |
| cg169-p65-d1024-65x16gd4kkv1-u384-a | train33 | R40 | M | D02 | d1024 | ctx65k | F452 | K40/30936 | succeeded |
| cg169-p65-d1024-65x16gd4kkv1-u512-a | train33 | R40 | M | D02 | d1024 | ctx65k | F452 | K40/31064 | succeeded |
| cg169-p65-d1024-65x16gd4kkv1-u64-a | train33 | R40 | M | D02 | d1024 | ctx65k | F452 | K26/30616 | succeeded |
| cg169-p65-d1024-65x16gd4kkv1-u8-a | train33 | R40 | M | D02 | d1024 | ctx65k | F452 | K26/30560 | succeeded |
| cg169-p65-d1024-65x16gd4klf128-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K35/30808 | succeeded |
| cg169-p65-d1024-65x16gd4kmean-u768-a | train49 | R28 | TM | D02 | d1024 | ctx65k | F550 | K45/31320 | succeeded |
| cg169-p65-d1024-65x16gd4kmean128f50-u256-a | train44 | R23 | Z | D02 | d1024 | ctx65k | F91 | K45/30808 | succeeded |
| cg169-p65-d1024-65x16gd4kmean512f50-u768-a | train44 | R23 | Z | D02 | d1024 | ctx65k | F92 | K45/31320 | succeeded |
| cg169-p65-d1024-65x16gd4kpeerhalf-u128-a | train40 | R40 | Z | D02 | d1024 | ctx65k | F87 | K28/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kqa-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F448 | K45/30808 | succeeded |
| cg169-p65-d1024-65x16gd4kqb-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K23/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kqb-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K23/30584 | succeeded |
| cg169-p65-d1024-65x16gd4kqb-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K23/30616 | succeeded |
| cg169-p65-d1024-65x16gd4kqb-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K23/30560 | succeeded |
| cg169-p65-d1024-65x16gd4kqbtoreg-u128-a | eval20 | R40 | QB | D02 | d1024 | ctx65k | F28 | K23/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kr-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F413 | K45/30680 | succeeded |
| cg169-p65-d1024-65x16gd4kr-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F413 | K45/30808 | succeeded |
| cg169-p65-d1024-65x16gd4kr-u384-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F413 | K45/30936 | succeeded |
| cg169-p65-d1024-65x16gd4kr-u512-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F413 | K45/31064 | succeeded |
| cg169-p65-d1024-65x16gd4kr-u768-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F413 | K45/31320 | succeeded |
| cg169-p65-d1024-65x16gd4kregtoqb-u128-a | eval20 | R40 | QB | D02 | d1024 | ctx65k | F27 | K45/30680 | succeeded |
| cg169-p65-d1024-65x16gd4krelabelswap-u128-a | train38 | R40 | M | D02 | d1024 | ctx65k | F451 | K28/30680 | succeeded |
| cg169-p65-d1024-65x16gd4krelabelswap-u32-a | train38 | R40 | M | D02 | d1024 | ctx65k | F451 | K28/30584 | succeeded |
| cg169-p65-d1024-65x16gd4krelabelswap-u64-a | train38 | R40 | M | D02 | d1024 | ctx65k | F451 | K28/30616 | succeeded |
| cg169-p65-d1024-65x16gd4krelabelswap-u8-a | train38 | R40 | M | D02 | d1024 | ctx65k | F451 | K28/30560 | succeeded |
| cg169-p65-d1024-65x16gd4krelabelweight-u128-a | train38 | R40 | M | D02 | d1024 | ctx65k | F451 | K29/30680 | succeeded |
| cg169-p65-d1024-65x16gd4krelabelweight-u32-a | train38 | R40 | M | D02 | d1024 | ctx65k | F451 | K29/30584 | succeeded |
| cg169-p65-d1024-65x16gd4krelabelweight-u64-a | train38 | R40 | M | D02 | d1024 | ctx65k | F451 | K29/30616 | succeeded |
| cg169-p65-d1024-65x16gd4krelabelweight-u8-a | train38 | R40 | M | D02 | d1024 | ctx65k | F451 | K29/30560 | succeeded |
| cg169-p65-d1024-65x16gd4ks65537-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K39/30680 | succeeded |
| cg169-p65-d1024-65x16gd4ks65537-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K39/30808 | succeeded |
| cg169-p65-d1024-65x16gd4ks65537-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K39/30584 | succeeded |
| cg169-p65-d1024-65x16gd4ks65537-u384-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K39/30936 | succeeded |
| cg169-p65-d1024-65x16gd4ks65537-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K39/30616 | succeeded |
| cg169-p65-d1024-65x16gd4ks65537-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K39/30560 | succeeded |
| cg169-p65-d1024-65x16gd4ks65538-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K38/30680 | succeeded |
| cg169-p65-d1024-65x16gd4ks65538-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K38/30808 | succeeded |
| cg169-p65-d1024-65x16gd4ks65538-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K38/30584 | succeeded |
| cg169-p65-d1024-65x16gd4ks65538-u384-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K38/30936 | succeeded |
| cg169-p65-d1024-65x16gd4ks65538-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K38/30616 | succeeded |
| cg169-p65-d1024-65x16gd4ks65538-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K38/30560 | succeeded |
| cg169-p65-d1024-65x16gd4ksf128-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K36/30808 | succeeded |
| cg169-p65-d1024-65x16gp128-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K43/30808 | succeeded |
| cg169-p65-d1024-65x16gp128-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K43/30936 | succeeded |
| cg169-p65-d1024-65x16gp128-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K43/30712 | succeeded |
| cg169-p65-d1024-65x16gp128-u384-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K43/31064 | succeeded |
| cg169-p65-d1024-65x16gp128-u512-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K43/31192 | succeeded |
| cg169-p65-d1024-65x16gp128-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K43/30744 | succeeded |
| cg169-p65-d1024-65x16gp128-u640-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K43/31320 | succeeded |
| cg169-p65-d1024-65x16gp128-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K43/30688 | succeeded |
| cg169-p65-d1024-65x16gp128r-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F413 | K43/30936 | succeeded |
| cg169-p65-d1024-65x16gp128r-u384-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F413 | K43/31064 | succeeded |
| cg169-p65-d1024-65x16gp128r-u512-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F413 | K43/31192 | succeeded |
| cg169-p65-d1024-65x16gp128r-u640-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F413 | K43/31320 | succeeded |
| cg169-p65-d1024-65x16gp256-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K41/30936 | succeeded |
| cg169-p65-d1024-65x16gp256-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K41/31064 | succeeded |
| cg169-p65-d1024-65x16gp256-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K41/30840 | succeeded |
| cg169-p65-d1024-65x16gp256-u512-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K41/31320 | succeeded |
| cg169-p65-d1024-65x16gp256-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K41/30872 | succeeded |
| cg169-p65-d1024-65x16gp256-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K41/30816 | succeeded |
| cg169-p65-d1024-65x16gp256r-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F413 | K41/30936 | succeeded |
| cg169-p65-d1024-65x16gp256r-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F413 | K41/31064 | succeeded |
| cg169-p65-d1024-65x16gp256r-u512-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F413 | K41/31320 | succeeded |
| cg169-p65-d1024-65x16gr-u1024-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F392 | K21/40536 | succeeded |
| cg169-p65-d1024-65x16gr-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F413 | K30/39640 | succeeded |
| cg169-p65-d1024-65x16gr-u1429-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F458 | K32/40941 | succeeded |
| cg169-p65-d1024-65x16gr-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F392 | K21/39768 | succeeded |
| cg169-p65-d1024-65x16gr-u512-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F392 | K21/40024 | succeeded |
| cg169-p65-d1024-65x16grdm-u1024-a | eval13 | R40 | M | D02 | d1024 | ctx65k | F393 | K21/40536 | succeeded |
| cg169-p65-d1024-65x16grdp-u1024-a | eval13 | R40 | M | D02 | d1024 | ctx65k | F394 | K21/40536 | succeeded |
| cg169-p65-d1024-65x16grum-u1024-a | eval13 | R40 | M | D02 | d1024 | ctx65k | F406 | K21/40536 | succeeded |
| cg169-p65-d1024-65x16grup-u1024-a | eval13 | R40 | M | D02 | d1024 | ctx65k | F407 | K21/40536 | succeeded |
| cg169-p65-d1024-65x16gs-u1024-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F450 | K20/40536 | succeeded |
| cg169-p65-d1024-65x16gs-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F450 | K20/39640 | succeeded |
| cg169-p65-d1024-65x16gs-u1429-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K33/40941 | succeeded |
| cg169-p65-d1024-65x16gs-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F450 | K20/39768 | succeeded |
| cg169-p65-d1024-65x16gs-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F450 | K20/39544 | succeeded |
| cg169-p65-d1024-65x16gs-u512-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F450 | K20/40024 | succeeded |
| cg169-p65-d1024-65x16gs-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F450 | K20/39576 | succeeded |
| cg169-p65-d1024-65x16gs-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F450 | K20/39520 | succeeded |
| cg169-p65-d1024-65x16gsr-u1024-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F392 | K20/40536 | succeeded |
| cg169-p65-d1024-65x16gsr-u1429-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F458 | K33/40941 | succeeded |
| cg169-p65-d1024-65x32gd4k-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K48/30680 | succeeded |
| cg169-p65-d1024-65x32gd4k-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K48/30808 | succeeded |
| cg169-p65-d1024-65x32gd4k-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K48/30584 | succeeded |
| cg169-p65-d1024-65x32gd4k-u384-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K48/30936 | succeeded |
| cg169-p65-d1024-65x32gd4k-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K48/30616 | succeeded |
| cg169-p65-d1024-65x32gd4k-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K48/30560 | succeeded |
| cg169-p65-d1024-65x4-u1024-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F446 | K51/40536 | succeeded |
| cg169-p65-d1024-65x4-u128-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F446 | K53/39640 | succeeded |
| cg169-p65-d1024-65x4-u1429-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F459 | K55/40941 | succeeded |
| cg169-p65-d1024-65x4-u256-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F446 | K51/39768 | succeeded |
| cg169-p65-d1024-65x4-u32-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F446 | K53/39544 | succeeded |
| cg169-p65-d1024-65x4-u512-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F446 | K51/40024 | succeeded |
| cg169-p65-d1024-65x4-u64-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F446 | K53/39576 | succeeded |
| cg169-p65-d1024-65x4-u8-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F446 | K53/39520 | succeeded |
| cg169-p65-d1024-65x4a10-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F63 | K53/39640 | succeeded |
| cg169-p65-d1024-65x4avg-u128-a | train41 | R40 | Z | D02 | d1024 | ctx65k | F95 | K49/39640 | succeeded |
| cg169-p65-d1024-65x4avg-u256-a | train41 | R40 | Z | D02 | d1024 | ctx65k | F93 | K49/39768 | succeeded |
| cg169-p65-d1024-65x4avg-u512-a | train41 | R40 | Z | D02 | d1024 | ctx65k | F94 | K49/40024 | succeeded |
| cg169-p65-d1024-65x4d4k-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F459 | K60/30680 | succeeded |
| cg169-p65-d1024-65x4d4k-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F459 | K60/30808 | succeeded |
| cg169-p65-d1024-65x4d4k-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F459 | K60/30584 | succeeded |
| cg169-p65-d1024-65x4d4k-u384-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F459 | K60/30936 | succeeded |
| cg169-p65-d1024-65x4d4k-u512-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F459 | K60/31064 | succeeded |
| cg169-p65-d1024-65x4d4k-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F459 | K60/30616 | succeeded |
| cg169-p65-d1024-65x4d4k-u768-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F459 | K60/31320 | succeeded |
| cg169-p65-d1024-65x4d4k-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F459 | K60/30560 | succeeded |
| cg169-p65-d1024-65x4e-u1024-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F457 | K50/40536 | succeeded |
| cg169-p65-d1024-65x4e-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F457 | K54/39640 | succeeded |
| cg169-p65-d1024-65x4e-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F457 | K50/39768 | succeeded |
| cg169-p65-d1024-65x4e-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F457 | K54/39544 | succeeded |
| cg169-p65-d1024-65x4e-u512-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F457 | K50/40024 | succeeded |
| cg169-p65-d1024-65x4e-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F457 | K54/39576 | succeeded |
| cg169-p65-d1024-65x4e-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F457 | K54/39520 | succeeded |
| cg169-p65-d1024-65x4g-u1024-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F450 | K52/40536 | succeeded |
| cg169-p65-d1024-65x4g-u128-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F450 | K52/39640 | succeeded |
| cg169-p65-d1024-65x4g-u1429-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K57/40941 | succeeded |
| cg169-p65-d1024-65x4g-u256-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F450 | K52/39768 | succeeded |
| cg169-p65-d1024-65x4g-u32-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F450 | K52/39544 | succeeded |
| cg169-p65-d1024-65x4g-u512-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F450 | K52/40024 | succeeded |
| cg169-p65-d1024-65x4g-u64-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F450 | K52/39576 | succeeded |
| cg169-p65-d1024-65x4g-u8-a | eval8 | R40 | M | D02 | d1024 | ctx65k | F450 | K52/39520 | succeeded |
| cg169-p65-d1024-65x4gd4k-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K58/30680 | succeeded |
| cg169-p65-d1024-65x4gd4k-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K58/30808 | succeeded |
| cg169-p65-d1024-65x4gd4k-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K58/30584 | succeeded |
| cg169-p65-d1024-65x4gd4k-u384-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K58/30936 | succeeded |
| cg169-p65-d1024-65x4gd4k-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K58/30616 | succeeded |
| cg169-p65-d1024-65x4gd4k-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K58/30560 | succeeded |
| cg169-p65-d1024-65x4gr-u1024-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F392 | K52/40536 | succeeded |
| cg169-p65-d1024-65x4gr-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F392 | K52/39640 | succeeded |
| cg169-p65-d1024-65x4gr-u1429-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F458 | K57/40941 | succeeded |
| cg169-p65-d1024-65x4gr-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F392 | K52/39768 | succeeded |
| cg169-p65-d1024-65x4h-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F459 | K59/30936 | succeeded |
| cg169-p65-d1024-65x4h-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F459 | K59/31064 | succeeded |
| cg169-p65-d1024-65x4h-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F459 | K59/30840 | succeeded |
| cg169-p65-d1024-65x4h-u512-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F459 | K59/31320 | succeeded |
| cg169-p65-d1024-65x4h-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F459 | K59/30872 | succeeded |
| cg169-p65-d1024-65x4h-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F459 | K59/30816 | succeeded |
| cg169-p65-d1024-65x4l2025-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F416 | K53/39640 | succeeded |
| cg169-p65-d1024-65x4s-u1024-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F446 | K49/40536 | succeeded |
| cg169-p65-d1024-65x4s-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F446 | K49/39640 | succeeded |
| cg169-p65-d1024-65x4s-u1429-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F459 | K56/40941 | succeeded |
| cg169-p65-d1024-65x4s-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F446 | K49/39768 | succeeded |
| cg169-p65-d1024-65x4s-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F446 | K49/39544 | succeeded |
| cg169-p65-d1024-65x4s-u512-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F446 | K49/40024 | succeeded |
| cg169-p65-d1024-65x4s-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F446 | K49/39576 | succeeded |
| cg169-p65-d1024-65x4s-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F446 | K49/39520 | succeeded |
| cg169-p65-d1024-65x8gd4k-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K61/30680 | succeeded |
| cg169-p65-d1024-65x8gd4k-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K61/30808 | succeeded |
| cg169-p65-d1024-65x8gd4k-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K61/30584 | succeeded |
| cg169-p65-d1024-65x8gd4k-u384-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K61/30936 | succeeded |
| cg169-p65-d1024-65x8gd4k-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K61/30616 | succeeded |
| cg169-p65-d1024-65x8gd4k-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K61/30560 | succeeded |
| cg169-p65-d1024-65x8gd4ks65537-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K63/30680 | succeeded |
| cg169-p65-d1024-65x8gd4ks65537-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K63/30808 | succeeded |
| cg169-p65-d1024-65x8gd4ks65537-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K63/30584 | succeeded |
| cg169-p65-d1024-65x8gd4ks65537-u384-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K63/30936 | succeeded |
| cg169-p65-d1024-65x8gd4ks65537-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K63/30616 | succeeded |
| cg169-p65-d1024-65x8gd4ks65537-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K63/30560 | succeeded |
| cg169-p65-d1024-65x8gd4ks65538-u128-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K62/30680 | succeeded |
| cg169-p65-d1024-65x8gd4ks65538-u256-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K62/30808 | succeeded |
| cg169-p65-d1024-65x8gd4ks65538-u32-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K62/30584 | succeeded |
| cg169-p65-d1024-65x8gd4ks65538-u384-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K62/30936 | succeeded |
| cg169-p65-d1024-65x8gd4ks65538-u64-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K62/30616 | succeeded |
| cg169-p65-d1024-65x8gd4ks65538-u8-a | eval11 | R40 | M | D02 | d1024 | ctx65k | F451 | K62/30560 | succeeded |
| cg169-p65-d1536-65x16-u1024-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F459 | K74/118410 | succeeded |
| cg169-p65-d1536-65x16-u128-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F446 | K75/117514 | succeeded |
| cg169-p65-d1536-65x16-u256-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F459 | K74/117642 | succeeded |
| cg169-p65-d1536-65x16-u32-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F446 | K75/117418 | succeeded |
| cg169-p65-d1536-65x16-u512-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F459 | K74/117898 | succeeded |
| cg169-p65-d1536-65x16-u64-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F446 | K75/117450 | succeeded |
| cg169-p65-d1536-65x16-u8-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F446 | K75/117394 | succeeded |
| cg169-p65-d1536-65x16cp4-u128-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F459 | K79/117514 | succeeded |
| cg169-p65-d1536-65x16cp4-u256-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F459 | K79/117642 | succeeded |
| cg169-p65-d1536-65x16cp4-u32-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F459 | K79/117418 | succeeded |
| cg169-p65-d1536-65x16cp4-u512-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F459 | K79/117898 | succeeded |
| cg169-p65-d1536-65x16cp4-u64-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F459 | K79/117450 | succeeded |
| cg169-p65-d1536-65x16cp4-u8-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F459 | K79/117394 | succeeded |
| cg169-p65-d1536-65x16g-u128-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K78/117514 | succeeded |
| cg169-p65-d1536-65x16g-u256-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K78/117642 | succeeded |
| cg169-p65-d1536-65x16g-u32-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K78/117418 | succeeded |
| cg169-p65-d1536-65x16g-u512-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K78/117898 | succeeded |
| cg169-p65-d1536-65x16g-u64-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K78/117450 | succeeded |
| cg169-p65-d1536-65x16g-u8-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K78/117394 | succeeded |
| cg169-p65-d1536-65x16gd4k-u1024-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K77/91791 | succeeded |
| cg169-p65-d1536-65x16gd4k-u128-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K81/90895 | succeeded |
| cg169-p65-d1536-65x16gd4k-u1280-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K77/92047 | succeeded |
| cg169-p65-d1536-65x16gd4k-u1536-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K77/92303 | succeeded |
| cg169-p65-d1536-65x16gd4k-u1664-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K77/92431 | succeeded |
| cg169-p65-d1536-65x16gd4k-u1792-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K77/92559 | succeeded |
| cg169-p65-d1536-65x16gd4k-u2048-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K77/92815 | succeeded |
| cg169-p65-d1536-65x16gd4k-u2304-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K77/93071 | succeeded |
| cg169-p65-d1536-65x16gd4k-u256-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K81/91023 | succeeded |
| cg169-p65-d1536-65x16gd4k-u2560-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K77/93327 | succeeded |
| cg169-p65-d1536-65x16gd4k-u32-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K81/90799 | succeeded |
| cg169-p65-d1536-65x16gd4k-u384-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K81/91151 | succeeded |
| cg169-p65-d1536-65x16gd4k-u512-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K81/91279 | succeeded |
| cg169-p65-d1536-65x16gd4k-u64-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K81/90831 | succeeded |
| cg169-p65-d1536-65x16gd4k-u768-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K81/91535 | succeeded |
| cg169-p65-d1536-65x16gd4k-u8-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K81/90775 | succeeded |
| cg169-p65-d1536-65x16gd4kcool-u768-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K82/91535 | succeeded |
| cg169-p65-d1536-65x16gd4kmean-u2048-a | train49 | R35 | TM | D02 | d1536 | ctx65k | F592 | K77/92815 | succeeded |
| cg169-p65-d1536-65x16gd4kmean-u2560-a | train49 | R35 | TM | D02 | d1536 | ctx65k | F657 | K77/93327 | succeeded |
| cg169-p65-d1536-65x16gd4kmean-u768-a | train49 | R35 | TM | D02 | d1536 | ctx65k | F590 | K81/91535 | succeeded |
| cg169-p65-d1536-65x16gd4ks65537-u128-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K83/90895 | succeeded |
| cg169-p65-d1536-65x16gd4ks65538-u128-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K80/90895 | running |
| cg169-p65-d1536-65x32gd4k-u1024-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K85/91791 | succeeded |
| cg169-p65-d1536-65x32gd4k-u128-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K85/90895 | succeeded |
| cg169-p65-d1536-65x32gd4k-u256-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K85/91023 | succeeded |
| cg169-p65-d1536-65x32gd4k-u512-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K85/91279 | succeeded |
| cg169-p65-d1536-65x32gd4k-u768-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K85/91535 | succeeded |
| cg169-p65-d1536-65x4-u1024-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F459 | K87/118410 | succeeded |
| cg169-p65-d1536-65x4-u128-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F446 | K88/117514 | succeeded |
| cg169-p65-d1536-65x4-u256-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F459 | K87/117642 | succeeded |
| cg169-p65-d1536-65x4-u32-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F446 | K88/117418 | succeeded |
| cg169-p65-d1536-65x4-u512-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F459 | K87/117898 | succeeded |
| cg169-p65-d1536-65x4-u64-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F446 | K88/117450 | succeeded |
| cg169-p65-d1536-65x4-u8-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F446 | K88/117394 | succeeded |
| cg169-p65-d1536-65x4a10-u128-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F63 | K88/117514 | succeeded |
| cg169-p65-d1536-65x4cp4-u128-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F459 | K90/117514 | succeeded |
| cg169-p65-d1536-65x4cp4-u256-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F459 | K90/117642 | succeeded |
| cg169-p65-d1536-65x4cp4-u32-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F459 | K90/117418 | succeeded |
| cg169-p65-d1536-65x4cp4-u512-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F459 | K90/117898 | succeeded |
| cg169-p65-d1536-65x4cp4-u64-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F459 | K90/117450 | succeeded |
| cg169-p65-d1536-65x4cp4-u8-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F459 | K90/117394 | succeeded |
| cg169-p65-d1536-65x4g-u128-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K89/117514 | succeeded |
| cg169-p65-d1536-65x4g-u256-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K89/117642 | succeeded |
| cg169-p65-d1536-65x4g-u32-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K89/117418 | succeeded |
| cg169-p65-d1536-65x4g-u512-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K89/117898 | succeeded |
| cg169-p65-d1536-65x4g-u64-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K89/117450 | succeeded |
| cg169-p65-d1536-65x4g-u8-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K89/117394 | succeeded |
| cg169-p65-d1536-65x4gd4k-u1024-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K86/91791 | succeeded |
| cg169-p65-d1536-65x4gd4k-u128-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K86/90895 | succeeded |
| cg169-p65-d1536-65x4gd4k-u256-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K86/91023 | succeeded |
| cg169-p65-d1536-65x4gd4k-u512-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K86/91279 | succeeded |
| cg169-p65-d1536-65x4gd4k-u768-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K86/91535 | succeeded |
| cg169-p65-d1536-65x8gd4k-u1024-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K91/91791 | succeeded |
| cg169-p65-d1536-65x8gd4k-u128-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K91/90895 | succeeded |
| cg169-p65-d1536-65x8gd4k-u256-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K91/91023 | succeeded |
| cg169-p65-d1536-65x8gd4k-u512-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K91/91279 | succeeded |
| cg169-p65-d1536-65x8gd4k-u768-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K91/91535 | succeeded |
| cg169-p65-d1536-65x8gd4ks65537-u128-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K93/90895 | succeeded |
| cg169-p65-d1536-65x8gd4ks65538-u128-a | eval11 | R32 | M | D02 | d1536 | ctx65k | F451 | K92/90895 | succeeded |
| cg169-p65-d2048-65x16-u128-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F459 | K110/222964 | succeeded |
| cg169-p65-d2048-65x16-u256-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F459 | K110/223092 | succeeded |
| cg169-p65-d2048-65x16-u32-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F446 | K110/222868 | succeeded |
| cg169-p65-d2048-65x16-u512-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F459 | K110/223348 | succeeded |
| cg169-p65-d2048-65x16-u64-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F446 | K110/222900 | succeeded |
| cg169-p65-d2048-65x16-u8-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F446 | K110/222844 | succeeded |
| cg169-p65-d2048-65x16g-u1024-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K107/223860 | succeeded |
| cg169-p65-d2048-65x16g-u128-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K111/222964 | succeeded |
| cg169-p65-d2048-65x16g-u2048-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K107/224884 | succeeded |
| cg169-p65-d2048-65x16g-u256-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K111/223092 | succeeded |
| cg169-p65-d2048-65x16g-u32-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K111/222868 | succeeded |
| cg169-p65-d2048-65x16g-u512-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K111/223348 | succeeded |
| cg169-p65-d2048-65x16g-u64-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K111/222900 | succeeded |
| cg169-p65-d2048-65x16g-u8-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K111/222844 | succeeded |
| cg169-p65-d2048-65x16gd4k-u1024-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K105/221812 | succeeded |
| cg169-p65-d2048-65x16gd4k-u128-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K105/220916 | succeeded |
| cg169-p65-d2048-65x16gd4k-u1466-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K105/222254 | succeeded |
| cg169-p65-d2048-65x16gd4k-u1536-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K105/222324 | succeeded |
| cg169-p65-d2048-65x16gd4k-u1594-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K105/222382 | succeeded |
| cg169-p65-d2048-65x16gd4k-u1850-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K105/222638 | succeeded |
| cg169-p65-d2048-65x16gd4k-u2048-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K105/222836 | succeeded |
| cg169-p65-d2048-65x16gd4k-u2048-recentn125-a | train34 | R20 | M | D02 | d2048 | ctx65k | F455 | K105/222836 | succeeded |
| cg169-p65-d2048-65x16gd4k-u2048-recentp125-a | train34 | R20 | M | D02 | d2048 | ctx65k | F456 | K105/222836 | succeeded |
| cg169-p65-d2048-65x16gd4k-u2176-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K108/222964 | succeeded |
| cg169-p65-d2048-65x16gd4k-u2304-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K108/223092 | succeeded |
| cg169-p65-d2048-65x16gd4k-u2362-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K108/223150 | succeeded |
| cg169-p65-d2048-65x16gd4k-u256-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K105/221044 | succeeded |
| cg169-p65-d2048-65x16gd4k-u2560-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K108/223348 | succeeded |
| cg169-p65-d2048-65x16gd4k-u3072-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K108/223860 | succeeded |
| cg169-p65-d2048-65x16gd4k-u32-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K105/220820 | succeeded |
| cg169-p65-d2048-65x16gd4k-u3386-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K108/224174 | succeeded |
| cg169-p65-d2048-65x16gd4k-u3584-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K108/224372 | succeeded |
| cg169-p65-d2048-65x16gd4k-u384-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K105/221172 | succeeded |
| cg169-p65-d2048-65x16gd4k-u4096-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K108/224884 | succeeded |
| cg169-p65-d2048-65x16gd4k-u4352-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K112/225140 | succeeded |
| cg169-p65-d2048-65x16gd4k-u4608-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K112/225396 | succeeded |
| cg169-p65-d2048-65x16gd4k-u4864-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K112/225652 | succeeded |
| cg169-p65-d2048-65x16gd4k-u512-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K105/221300 | succeeded |
| cg169-p65-d2048-65x16gd4k-u5120-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K112/225908 | succeeded |
| cg169-p65-d2048-65x16gd4k-u5376-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K112/226164 | succeeded |
| cg169-p65-d2048-65x16gd4k-u5632-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K112/226420 | succeeded |
| cg169-p65-d2048-65x16gd4k-u5888-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K112/226676 | succeeded |
| cg169-p65-d2048-65x16gd4k-u6144-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K112/226932 | succeeded |
| cg169-p65-d2048-65x16gd4k-u64-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K105/220852 | succeeded |
| cg169-p65-d2048-65x16gd4k-u768-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K105/221556 | succeeded |
| cg169-p65-d2048-65x16gd4k-u8-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K105/220796 | succeeded |
| cg169-p65-d2048-65x16gd4kcool-u2048-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K106/222836 | succeeded |
| cg169-p65-d2048-65x16gd4kmean-u4096-a | train49 | R18 | TM | D02 | d2048 | ctx65k | F516 | K108/224884 | succeeded |
| cg169-p65-d2048-65x16gd4kmean-u5120-a | train49 | R18 | TM | D02 | d2048 | ctx65k | F540 | K112/225908 | succeeded |
| cg169-p65-d2048-65x16gd4kmean-u6144-a | train49 | R18 | TM | D02 | d2048 | ctx65k | F546 | K112/226932 | succeeded |
| cg169-p65-d2048-65x16gd4kmean1536f50-u2048-a | train44 | R20 | Z | D02 | d2048 | ctx65k | F96 | K105/222836 | succeeded |
| cg169-p65-d2048-65x16gd4kmean1850f50-u2048-a | train44 | R20 | Z | D02 | d2048 | ctx65k | F97 | K105/222836 | succeeded |
| cg169-p65-d2048-65x16gd4kr-u1024-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F413 | K105/221812 | succeeded |
| cg169-p65-d2048-65x16gd4kr-u2048-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F413 | K105/222836 | succeeded |
| cg169-p65-d2048-65x16gd4kr-u512-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F413 | K105/221300 | succeeded |
| cg169-p65-d2048-65x16gr-u1024-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F413 | K107/223860 | succeeded |
| cg169-p65-d2048-65x16gr-u128-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F392 | K111/222964 | succeeded |
| cg169-p65-d2048-65x16gr-u2048-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F413 | K107/224884 | succeeded |
| cg169-p65-d2048-65x16gr-u256-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F392 | K111/223092 | succeeded |
| cg169-p65-d2048-65x16gr-u512-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F458 | K111/223348 | succeeded |
| cg169-p65-d2048-65x4-u1024-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F459 | K115/223860 | succeeded |
| cg169-p65-d2048-65x4-u128-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F459 | K116/222964 | succeeded |
| cg169-p65-d2048-65x4-u2048-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F459 | K115/224884 | succeeded |
| cg169-p65-d2048-65x4-u256-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F459 | K116/223092 | succeeded |
| cg169-p65-d2048-65x4-u32-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F459 | K116/222868 | succeeded |
| cg169-p65-d2048-65x4-u512-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F459 | K116/223348 | succeeded |
| cg169-p65-d2048-65x4-u64-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F459 | K116/222900 | succeeded |
| cg169-p65-d2048-65x4-u8-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F459 | K116/222844 | succeeded |
| cg169-p65-d2048-65x4a10-u512-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F63 | K116/223348 | succeeded |
| cg169-p65-d2048-65x4g-u128-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K117/222964 | succeeded |
| cg169-p65-d2048-65x4g-u256-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K117/223092 | succeeded |
| cg169-p65-d2048-65x4g-u32-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F450 | K117/222868 | succeeded |
| cg169-p65-d2048-65x4g-u512-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K117/223348 | succeeded |
| cg169-p65-d2048-65x4g-u64-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F450 | K117/222900 | succeeded |
| cg169-p65-d2048-65x4g-u8-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F450 | K117/222844 | succeeded |
| cg169-p65-d2048-65x4gd4k-u1024-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K114/221812 | succeeded |
| cg169-p65-d2048-65x4gd4k-u1850-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K114/222638 | succeeded |
| cg169-p65-d2048-65x4gd4k-u2048-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K114/222836 | succeeded |
| cg169-p65-d2048-65x4gd4k-u512-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K114/221300 | succeeded |
| cg169-p65-d2048-65x4gr-u128-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F392 | K117/222964 | succeeded |
| cg169-p65-d2048-65x4gr-u256-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F392 | K117/223092 | succeeded |
| cg169-p65-d2048-65x4gr-u512-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F392 | K117/223348 | succeeded |
| cg169-p65-d2048-65x4lr-u128-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F459 | K113/222964 | succeeded |
| cg169-p65-d2048-65x4lr-u32-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F459 | K113/222868 | succeeded |
| cg169-p65-d2048-65x4lr-u64-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F459 | K113/222900 | succeeded |
| cg169-p65-d2048-65x4lr-u8-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F459 | K113/222844 | succeeded |
| cg169-p65-d2048-65x8gd4k-u1024-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K118/221812 | succeeded |
| cg169-p65-d2048-65x8gd4k-u1850-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K118/222638 | succeeded |
| cg169-p65-d2048-65x8gd4k-u2048-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K118/222836 | succeeded |
| cg169-p65-d2048-65x8gd4k-u512-a | eval11 | R20 | M | D02 | d2048 | ctx65k | F451 | K118/221300 | succeeded |
| cg169-p65-d512-65x1-u128-a | eval4 | R40 | M | D02 | d512 | ctx65k | F446 | K136/5211 | succeeded |
| cg169-p65-d512-65x1-u32-a | eval4 | R40 | M | D02 | d512 | ctx65k | F446 | K136/5115 | succeeded |
| cg169-p65-d512-65x1-u64-a | eval4 | R40 | M | D02 | d512 | ctx65k | F446 | K136/5147 | succeeded |
| cg169-p65-d512-65x1-u8-a | eval4 | R40 | M | D02 | d512 | ctx65k | F446 | K136/5091 | succeeded |
| cg169-p65-d512-65x16-u128-a | eval4 | R40 | M | D02 | d512 | ctx65k | F446 | K137/5211 | succeeded |
| cg169-p65-d512-65x16-u32-a | eval4 | R40 | M | D02 | d512 | ctx65k | F446 | K137/5115 | succeeded |
| cg169-p65-d512-65x16-u64-a | eval4 | R40 | M | D02 | d512 | ctx65k | F446 | K137/5147 | succeeded |
| cg169-p65-d512-65x16-u8-a | eval4 | R40 | M | D02 | d512 | ctx65k | F446 | K137/5091 | succeeded |
| cg169-p65-d512-65x16g-u128-a | eval6 | R40 | M | D02 | d512 | ctx65k | F328 | K138/5211 | succeeded |
| cg169-p65-d512-65x16g-u32-a | eval6 | R40 | M | D02 | d512 | ctx65k | F328 | K138/5115 | succeeded |
| cg169-p65-d512-65x16g-u64-a | eval6 | R40 | M | D02 | d512 | ctx65k | F328 | K138/5147 | succeeded |
| cg169-p65-d512-65x16g-u8-a | eval6 | R40 | M | D02 | d512 | ctx65k | F328 | K138/5091 | succeeded |
| cg169-p65-d512-65x16gs-u128-a | eval6 | R40 | M | D02 | d512 | ctx65k | F446 | K138/5211 | succeeded |
| cg169-p65-d512-65x16sg-u128-a | eval6 | R40 | M | D02 | d512 | ctx65k | F449 | K137/5211 | succeeded |
| cg169-p65-d512-65x4-u128-a | eval8 | R40 | M | D02 | d512 | ctx65k | F446 | K139/5211 | succeeded |
| cg169-p65-d512-65x4f-u128-a | eval11 | R40 | M | D02 | d512 | ctx65k | F446 | K140/5211 | succeeded |
| cg169-p65-d512-65x4f-u184-a | eval11 | R40 | M | D02 | d512 | ctx65k | F446 | K140/5267 | succeeded |
| cg169-p65-d512-65x4f-u32-a | eval11 | R40 | M | D02 | d512 | ctx65k | F446 | K140/5115 | succeeded |
| cg169-p65-d512-65x4f-u64-a | eval11 | R40 | M | D02 | d512 | ctx65k | F446 | K140/5147 | succeeded |
| cg169-p65-d512-65x4f-u8-a | eval11 | R40 | M | D02 | d512 | ctx65k | F446 | K140/5091 | succeeded |
| cg169-p65-d512-65x4fg-u128-a | eval11 | R40 | M | D02 | d512 | ctx65k | F450 | K141/5211 | succeeded |
| cg169-p65-d512-65x4fg-u184-a | eval11 | R40 | M | D02 | d512 | ctx65k | F450 | K141/5267 | succeeded |
| cg169-p65-d512-65x4fg-u32-a | eval11 | R40 | M | D02 | d512 | ctx65k | F450 | K141/5115 | succeeded |
| cg169-p65-d512-65x4fg-u64-a | eval11 | R40 | M | D02 | d512 | ctx65k | F450 | K141/5147 | succeeded |
| cg169-p65-d512-65x4fg-u8-a | eval11 | R40 | M | D02 | d512 | ctx65k | F450 | K141/5091 | succeeded |
| cg169-p65-d512-65x4fgr-u128-a | eval11 | R40 | M | D02 | d512 | ctx65k | F392 | K141/5211 | succeeded |
| cg169-p65-d512-65x4fgr-u184-a | eval11 | R40 | M | D02 | d512 | ctx65k | F392 | K141/5267 | succeeded |
| cg169-p65-d512-65x64-u128-a | eval8 | R40 | M | D02 | d512 | ctx65k | F446 | K142/5211 | succeeded |
| cg169-p65-d768-65x1-u128-a | eval8 | R40 | M | D02 | d768 | ctx65k | F446 | K155/14897 | succeeded |
| cg169-p65-d768-65x1-u256-a | eval8 | R40 | M | D02 | d768 | ctx65k | F446 | K156/15025 | succeeded |
| cg169-p65-d768-65x1-u32-a | eval8 | R40 | M | D02 | d768 | ctx65k | F446 | K155/14801 | succeeded |
| cg169-p65-d768-65x1-u384-a | eval8 | R40 | M | D02 | d768 | ctx65k | F446 | K156/15153 | succeeded |
| cg169-p65-d768-65x1-u64-a | eval8 | R40 | M | D02 | d768 | ctx65k | F446 | K155/14833 | succeeded |
| cg169-p65-d768-65x1-u8-a | eval8 | R40 | M | D02 | d768 | ctx65k | F446 | K155/14777 | succeeded |
| cg169-p65-d768-65x16-u128-a | eval8 | R40 | M | D02 | d768 | ctx65k | F446 | K191/14897 | succeeded |
| cg169-p65-d768-65x16-u256-a | eval8 | R40 | M | D02 | d768 | ctx65k | F446 | K191/15025 | succeeded |
| cg169-p65-d768-65x16-u32-a | eval8 | R40 | M | D02 | d768 | ctx65k | F446 | K191/14801 | succeeded |
| cg169-p65-d768-65x16-u384-a | eval8 | R40 | M | D02 | d768 | ctx65k | F446 | K191/15153 | succeeded |
| cg169-p65-d768-65x16-u512-a | eval11 | R40 | M | D02 | d768 | ctx65k | F459 | K195/15281 | succeeded |
| cg169-p65-d768-65x16-u534-a | eval11 | R40 | M | D02 | d768 | ctx65k | F459 | K195/15303 | succeeded |
| cg169-p65-d768-65x16-u64-a | eval8 | R40 | M | D02 | d768 | ctx65k | F446 | K191/14833 | succeeded |
| cg169-p65-d768-65x16-u8-a | eval8 | R40 | M | D02 | d768 | ctx65k | F446 | K191/14777 | succeeded |
| cg169-p65-d768-65x16ad4k-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K179/11548 | succeeded |
| cg169-p65-d768-65x16ad4k-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K179/11676 | succeeded |
| cg169-p65-d768-65x16ad4k-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K179/11452 | succeeded |
| cg169-p65-d768-65x16ad4k-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K179/11484 | succeeded |
| cg169-p65-d768-65x16ad4k-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K179/11428 | succeeded |
| cg169-p65-d768-65x16ad4kqg-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K179/11676 | succeeded |
| cg169-p65-d768-65x16g-u128-a | eval8 | R40 | M | D02 | d768 | ctx65k | F450 | K175/14897 | succeeded |
| cg169-p65-d768-65x16g-u256-a | eval8 | R40 | M | D02 | d768 | ctx65k | F450 | K192/15025 | succeeded |
| cg169-p65-d768-65x16g-u32-a | eval8 | R40 | M | D02 | d768 | ctx65k | F450 | K175/14801 | succeeded |
| cg169-p65-d768-65x16g-u384-a | eval8 | R40 | M | D02 | d768 | ctx65k | F450 | K192/15153 | succeeded |
| cg169-p65-d768-65x16g-u512-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K196/15281 | succeeded |
| cg169-p65-d768-65x16g-u534-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K196/15303 | succeeded |
| cg169-p65-d768-65x16g-u64-a | eval8 | R40 | M | D02 | d768 | ctx65k | F450 | K175/14833 | succeeded |
| cg169-p65-d768-65x16g-u8-a | eval8 | R40 | M | D02 | d768 | ctx65k | F450 | K175/14777 | succeeded |
| cg169-p65-d768-65x16gd4k-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K199/11548 | succeeded |
| cg169-p65-d768-65x16gd4k-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K199/11676 | succeeded |
| cg169-p65-d768-65x16gd4k-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K199/11452 | succeeded |
| cg169-p65-d768-65x16gd4k-u384-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K199/11804 | succeeded |
| cg169-p65-d768-65x16gd4k-u512-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K199/11932 | succeeded |
| cg169-p65-d768-65x16gd4k-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K199/11484 | succeeded |
| cg169-p65-d768-65x16gd4k-u768-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K199/12188 | succeeded |
| cg169-p65-d768-65x16gd4k-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K199/11428 | succeeded |
| cg169-p65-d768-65x16gd4kadam-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K182/11548 | succeeded |
| cg169-p65-d768-65x16gd4kadam-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K182/11676 | succeeded |
| cg169-p65-d768-65x16gd4kadam-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K182/11452 | succeeded |
| cg169-p65-d768-65x16gd4kadam-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K182/11484 | succeeded |
| cg169-p65-d768-65x16gd4kadam-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K182/11428 | succeeded |
| cg169-p65-d768-65x16gd4kadamr-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F413 | K182/11676 | succeeded |
| cg169-p65-d768-65x16gd4kall-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K188/11548 | succeeded |
| cg169-p65-d768-65x16gd4kall-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K188/11676 | succeeded |
| cg169-p65-d768-65x16gd4kall-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K188/11452 | succeeded |
| cg169-p65-d768-65x16gd4kall-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K188/11484 | succeeded |
| cg169-p65-d768-65x16gd4kall-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K188/11428 | succeeded |
| cg169-p65-d768-65x16gd4kallr-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F413 | K188/11676 | succeeded |
| cg169-p65-d768-65x16gd4kbank-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K183/11548 | succeeded |
| cg169-p65-d768-65x16gd4kbank-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K183/11676 | succeeded |
| cg169-p65-d768-65x16gd4kbank-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K183/11452 | succeeded |
| cg169-p65-d768-65x16gd4kbank-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K183/11484 | succeeded |
| cg169-p65-d768-65x16gd4kbank-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K183/11428 | succeeded |
| cg169-p65-d768-65x16gd4kbankr-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F413 | K183/11676 | succeeded |
| cg169-p65-d768-65x16gd4kboth-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K184/11548 | succeeded |
| cg169-p65-d768-65x16gd4kboth-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K184/11676 | succeeded |
| cg169-p65-d768-65x16gd4kboth-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K184/11452 | succeeded |
| cg169-p65-d768-65x16gd4kboth-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K184/11484 | succeeded |
| cg169-p65-d768-65x16gd4kboth-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K184/11428 | succeeded |
| cg169-p65-d768-65x16gd4kbothr-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F413 | K184/11676 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p35-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K157/11548 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p35-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K157/11452 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p35-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K157/11484 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p35-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K157/11428 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p5-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K158/11548 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p5-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K158/11452 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p5-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K158/11484 | succeeded |
| cg169-p65-d768-65x16gd4kcap1p5-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K158/11428 | succeeded |
| cg169-p65-d768-65x16gd4kchoicerestricted-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K159/11548 | succeeded |
| cg169-p65-d768-65x16gd4kchoicerestricted-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K159/11484 | succeeded |
| cg169-p65-d768-65x16gd4kchoiceunrestricted-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K160/11548 | succeeded |
| cg169-p65-d768-65x16gd4kchoiceunrestricted-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K160/11484 | succeeded |
| cg169-p65-d768-65x16gd4kcool-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K161/11548 | succeeded |
| cg169-p65-d768-65x16gd4kcool-u768-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K198/12188 | succeeded |
| cg169-p65-d768-65x16gd4kdstadaptive-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K162/11548 | succeeded |
| cg169-p65-d768-65x16gd4kdstadaptive-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K162/11452 | succeeded |
| cg169-p65-d768-65x16gd4kdstadaptive-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K162/11484 | succeeded |
| cg169-p65-d768-65x16gd4kdstadaptive-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K162/11428 | succeeded |
| cg169-p65-d768-65x16gd4kdstce-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K163/11548 | succeeded |
| cg169-p65-d768-65x16gd4kdstce-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K163/11452 | succeeded |
| cg169-p65-d768-65x16gd4kdstce-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K163/11484 | succeeded |
| cg169-p65-d768-65x16gd4kdstce-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K163/11428 | succeeded |
| cg169-p65-d768-65x16gd4kdstconstant-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K164/11548 | succeeded |
| cg169-p65-d768-65x16gd4kdstconstant-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K164/11452 | succeeded |
| cg169-p65-d768-65x16gd4kdstconstant-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K164/11484 | succeeded |
| cg169-p65-d768-65x16gd4kdstconstant-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K164/11428 | succeeded |
| cg169-p65-d768-65x16gd4kgattn0p5-u128-a | train35 | R40 | M | D02 | d768 | ctx65k | F451 | K166/11548 | succeeded |
| cg169-p65-d768-65x16gd4kgattn0p5-u32-a | train35 | R40 | M | D02 | d768 | ctx65k | F451 | K166/11452 | succeeded |
| cg169-p65-d768-65x16gd4kgattn0p5-u64-a | train35 | R40 | M | D02 | d768 | ctx65k | F451 | K166/11484 | succeeded |
| cg169-p65-d768-65x16gd4kgattn0p5-u8-a | train35 | R40 | M | D02 | d768 | ctx65k | F451 | K166/11428 | succeeded |
| cg169-p65-d768-65x16gd4kgattn2-u128-a | train35 | R40 | M | D02 | d768 | ctx65k | F451 | K167/11548 | succeeded |
| cg169-p65-d768-65x16gd4kgattn2-u256-a | train35 | R40 | M | D02 | d768 | ctx65k | F451 | K185/11676 | succeeded |
| cg169-p65-d768-65x16gd4kgattn2-u32-a | train35 | R40 | M | D02 | d768 | ctx65k | F451 | K167/11452 | succeeded |
| cg169-p65-d768-65x16gd4kgattn2-u64-a | train35 | R40 | M | D02 | d768 | ctx65k | F451 | K167/11484 | succeeded |
| cg169-p65-d768-65x16gd4kgattn2-u8-a | train35 | R40 | M | D02 | d768 | ctx65k | F451 | K167/11428 | succeeded |
| cg169-p65-d768-65x16gd4kgattn4-u128-a | train35 | R40 | M | D02 | d768 | ctx65k | F451 | K168/11548 | succeeded |
| cg169-p65-d768-65x16gd4kgattn4-u256-a | train35 | R40 | M | D02 | d768 | ctx65k | F451 | K186/11676 | succeeded |
| cg169-p65-d768-65x16gd4kgattn4-u32-a | train35 | R40 | M | D02 | d768 | ctx65k | F451 | K168/11452 | succeeded |
| cg169-p65-d768-65x16gd4kgattn4-u64-a | train35 | R40 | M | D02 | d768 | ctx65k | F451 | K168/11484 | succeeded |
| cg169-p65-d768-65x16gd4kgattn4-u8-a | train35 | R40 | M | D02 | d768 | ctx65k | F451 | K168/11428 | succeeded |
| cg169-p65-d768-65x16gd4khgradaligned-u128-a | train39 | R40 | M | D02 | d768 | ctx65k | F451 | K169/11548 | succeeded |
| cg169-p65-d768-65x16gd4khgradaligned-u32-a | train39 | R40 | M | D02 | d768 | ctx65k | F451 | K169/11452 | succeeded |
| cg169-p65-d768-65x16gd4khgradaligned-u64-a | train39 | R40 | M | D02 | d768 | ctx65k | F451 | K169/11484 | succeeded |
| cg169-p65-d768-65x16gd4khgradaligned-u8-a | train39 | R40 | M | D02 | d768 | ctx65k | F451 | K169/11428 | succeeded |
| cg169-p65-d768-65x16gd4khgradrotated-u128-a | train39 | R40 | M | D02 | d768 | ctx65k | F451 | K170/11548 | succeeded |
| cg169-p65-d768-65x16gd4khgradrotated-u32-a | train39 | R40 | M | D02 | d768 | ctx65k | F451 | K170/11452 | succeeded |
| cg169-p65-d768-65x16gd4khgradrotated-u64-a | train39 | R40 | M | D02 | d768 | ctx65k | F451 | K170/11484 | succeeded |
| cg169-p65-d768-65x16gd4khgradrotated-u8-a | train39 | R40 | M | D02 | d768 | ctx65k | F451 | K170/11428 | succeeded |
| cg169-p65-d768-65x16gd4klf128-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K187/11676 | succeeded |
| cg169-p65-d768-65x16gd4kmean-u256-a | train49 | R24 | TM | D02 | d768 | ctx65k | F468 | K199/11676 | succeeded |
| cg169-p65-d768-65x16gd4kmean-u768-a | train49 | R24 | TM | D02 | d768 | ctx65k | F470 | K199/12188 | succeeded |
| cg169-p65-d768-65x16gd4kmean128f50-u256-a | train44 | R23 | Z | D02 | d768 | ctx65k | F111 | K199/11676 | succeeded |
| cg169-p65-d768-65x16gd4kmean512f50-u768-a | train44 | R23 | Z | D02 | d768 | ctx65k | F115 | K199/12188 | succeeded |
| cg169-p65-d768-65x16gd4kpeerhalf-u128-a | train40 | R40 | Z | D02 | d768 | ctx65k | F106 | K173/11548 | succeeded |
| cg169-p65-d768-65x16gd4kpeersa-u128-a | train40 | R40 | Z | D02 | d768 | ctx65k | F110 | K173/11548 | succeeded |
| cg169-p65-d768-65x16gd4kpeerwa-u128-a | train40 | R40 | Z | D02 | d768 | ctx65k | F103 | K174/11548 | succeeded |
| cg169-p65-d768-65x16gd4kpeerwhalf-u128-a | train40 | R40 | Z | D02 | d768 | ctx65k | F113 | K174/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqa-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F448 | K199/11676 | succeeded |
| cg169-p65-d768-65x16gd4kqb-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K165/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqb-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K165/11452 | succeeded |
| cg169-p65-d768-65x16gd4kqb-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K165/11484 | succeeded |
| cg169-p65-d768-65x16gd4kqb-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K165/11428 | succeeded |
| cg169-p65-d768-65x16gd4kqbself-u128-a | eval20 | R40 | QB | D02 | d768 | ctx65k | F30 | K199/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqbtoreg-u128-a | eval20 | R40 | QB | D02 | d768 | ctx65k | F30 | K165/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqgate0p1-u128-a | train37 | R40 | M | D02 | d768 | ctx65k | F454 | K171/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqgate0p1-u32-a | train37 | R40 | M | D02 | d768 | ctx65k | F454 | K171/11452 | succeeded |
| cg169-p65-d768-65x16gd4kqgate0p1-u64-a | train37 | R40 | M | D02 | d768 | ctx65k | F454 | K171/11484 | succeeded |
| cg169-p65-d768-65x16gd4kqgate0p1-u8-a | train37 | R40 | M | D02 | d768 | ctx65k | F454 | K171/11428 | succeeded |
| cg169-p65-d768-65x16gd4kqgate0p1base-u128-a | train37 | R40 | M | D02 | d768 | ctx65k | F454 | K199/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqgate0p1off-u128-a | train37 | R40 | M | D02 | d768 | ctx65k | F451 | K171/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqgatem0p1-u128-a | train37 | R40 | M | D02 | d768 | ctx65k | F453 | K172/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqgatem0p1-u32-a | train37 | R40 | M | D02 | d768 | ctx65k | F453 | K172/11452 | succeeded |
| cg169-p65-d768-65x16gd4kqgatem0p1-u64-a | train37 | R40 | M | D02 | d768 | ctx65k | F453 | K172/11484 | succeeded |
| cg169-p65-d768-65x16gd4kqgatem0p1-u8-a | train37 | R40 | M | D02 | d768 | ctx65k | F453 | K172/11428 | succeeded |
| cg169-p65-d768-65x16gd4kqgatem0p1base-u128-a | train37 | R40 | M | D02 | d768 | ctx65k | F453 | K199/11548 | succeeded |
| cg169-p65-d768-65x16gd4kqgatem0p1off-u128-a | train37 | R40 | M | D02 | d768 | ctx65k | F451 | K172/11548 | succeeded |
| cg169-p65-d768-65x16gd4kr-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F413 | K199/11676 | succeeded |
| cg169-p65-d768-65x16gd4kr-u384-a | eval11 | R40 | M | D02 | d768 | ctx65k | F413 | K199/11804 | succeeded |
| cg169-p65-d768-65x16gd4kr-u512-a | eval11 | R40 | M | D02 | d768 | ctx65k | F413 | K199/11932 | succeeded |
| cg169-p65-d768-65x16gd4kr-u768-a | eval11 | R40 | M | D02 | d768 | ctx65k | F413 | K199/12188 | succeeded |
| cg169-p65-d768-65x16gd4kregtoqb-u128-a | eval20 | R40 | QB | D02 | d768 | ctx65k | F29 | K199/11548 | succeeded |
| cg169-p65-d768-65x16gd4krelabelswap-u128-a | train38 | R40 | M | D02 | d768 | ctx65k | F451 | K173/11548 | succeeded |
| cg169-p65-d768-65x16gd4krelabelswap-u32-a | train38 | R40 | M | D02 | d768 | ctx65k | F451 | K173/11452 | succeeded |
| cg169-p65-d768-65x16gd4krelabelswap-u64-a | train38 | R40 | M | D02 | d768 | ctx65k | F451 | K173/11484 | succeeded |
| cg169-p65-d768-65x16gd4krelabelswap-u8-a | train38 | R40 | M | D02 | d768 | ctx65k | F451 | K173/11428 | succeeded |
| cg169-p65-d768-65x16gd4krelabelweight-u128-a | train38 | R40 | M | D02 | d768 | ctx65k | F451 | K174/11548 | succeeded |
| cg169-p65-d768-65x16gd4krelabelweight-u32-a | train38 | R40 | M | D02 | d768 | ctx65k | F451 | K174/11452 | succeeded |
| cg169-p65-d768-65x16gd4krelabelweight-u64-a | train38 | R40 | M | D02 | d768 | ctx65k | F451 | K174/11484 | succeeded |
| cg169-p65-d768-65x16gd4krelabelweight-u8-a | train38 | R40 | M | D02 | d768 | ctx65k | F451 | K174/11428 | succeeded |
| cg169-p65-d768-65x16gd4ks65537-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K180/11548 | succeeded |
| cg169-p65-d768-65x16gd4ks65537-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K180/11676 | succeeded |
| cg169-p65-d768-65x16gd4ks65537-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K180/11452 | succeeded |
| cg169-p65-d768-65x16gd4ks65537-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K180/11484 | succeeded |
| cg169-p65-d768-65x16gd4ks65537-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K180/11428 | succeeded |
| cg169-p65-d768-65x16gd4ks65538-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K181/11548 | succeeded |
| cg169-p65-d768-65x16gd4ks65538-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K181/11676 | succeeded |
| cg169-p65-d768-65x16gd4ks65538-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K181/11452 | succeeded |
| cg169-p65-d768-65x16gd4ks65538-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K181/11484 | succeeded |
| cg169-p65-d768-65x16gd4ks65538-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K181/11428 | succeeded |
| cg169-p65-d768-65x16gd4ksf128-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K189/11676 | succeeded |
| cg169-p65-d768-65x16gh-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F450 | K176/14897 | succeeded |
| cg169-p65-d768-65x16gh-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F450 | K176/14801 | succeeded |
| cg169-p65-d768-65x16gh-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F450 | K176/14833 | succeeded |
| cg169-p65-d768-65x16gh-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F450 | K176/14777 | succeeded |
| cg169-p65-d768-65x16ghr-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F457 | K176/14897 | succeeded |
| cg169-p65-d768-65x16gn-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F450 | K177/14897 | succeeded |
| cg169-p65-d768-65x16gn-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F450 | K177/14801 | succeeded |
| cg169-p65-d768-65x16gn-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F450 | K177/14833 | succeeded |
| cg169-p65-d768-65x16gn-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F450 | K177/14777 | succeeded |
| cg169-p65-d768-65x16gnr-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F457 | K177/14897 | succeeded |
| cg169-p65-d768-65x16gp128-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K197/11676 | succeeded |
| cg169-p65-d768-65x16gp128-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K197/11804 | succeeded |
| cg169-p65-d768-65x16gp128-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K197/11580 | succeeded |
| cg169-p65-d768-65x16gp128-u384-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K197/11932 | succeeded |
| cg169-p65-d768-65x16gp128-u512-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K197/12060 | succeeded |
| cg169-p65-d768-65x16gp128-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K197/11612 | succeeded |
| cg169-p65-d768-65x16gp128-u640-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K197/12188 | succeeded |
| cg169-p65-d768-65x16gp128-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K197/11556 | succeeded |
| cg169-p65-d768-65x16gp128r-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F413 | K197/11804 | succeeded |
| cg169-p65-d768-65x16gp128r-u384-a | eval11 | R40 | M | D02 | d768 | ctx65k | F413 | K197/11932 | succeeded |
| cg169-p65-d768-65x16gp256-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K194/11804 | succeeded |
| cg169-p65-d768-65x16gp256-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K194/11932 | succeeded |
| cg169-p65-d768-65x16gp256-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K194/11708 | succeeded |
| cg169-p65-d768-65x16gp256-u512-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K194/12188 | succeeded |
| cg169-p65-d768-65x16gp256-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K194/11740 | succeeded |
| cg169-p65-d768-65x16gp256-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K194/11684 | succeeded |
| cg169-p65-d768-65x16gr-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F392 | K175/14897 | succeeded |
| cg169-p65-d768-65x16gr-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F413 | K192/15025 | succeeded |
| cg169-p65-d768-65x16gr-u512-a | eval11 | R40 | M | D02 | d768 | ctx65k | F413 | K196/15281 | succeeded |
| cg169-p65-d768-65x16gr-u534-a | eval11 | R40 | M | D02 | d768 | ctx65k | F458 | K196/15303 | succeeded |
| cg169-p65-d768-65x16gw-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F450 | K178/14897 | succeeded |
| cg169-p65-d768-65x16gw-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F450 | K178/14801 | succeeded |
| cg169-p65-d768-65x16gw-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F450 | K178/14833 | succeeded |
| cg169-p65-d768-65x16gw-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F450 | K178/14777 | succeeded |
| cg169-p65-d768-65x16gwr-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F457 | K178/14897 | succeeded |
| cg169-p65-d768-65x32gd4k-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K201/11548 | succeeded |
| cg169-p65-d768-65x32gd4k-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K201/11676 | succeeded |
| cg169-p65-d768-65x32gd4k-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K201/11452 | succeeded |
| cg169-p65-d768-65x32gd4k-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K201/11484 | succeeded |
| cg169-p65-d768-65x32gd4k-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K201/11428 | succeeded |
| cg169-p65-d768-65x4-u128-a | eval8 | R40 | M | D02 | d768 | ctx65k | F446 | K202/14897 | succeeded |
| cg169-p65-d768-65x4-u256-a | eval8 | R40 | M | D02 | d768 | ctx65k | F446 | K211/15025 | succeeded |
| cg169-p65-d768-65x4-u32-a | eval8 | R40 | M | D02 | d768 | ctx65k | F446 | K202/14801 | succeeded |
| cg169-p65-d768-65x4-u384-a | eval8 | R40 | M | D02 | d768 | ctx65k | F446 | K211/15153 | succeeded |
| cg169-p65-d768-65x4-u512-a | eval11 | R40 | M | D02 | d768 | ctx65k | F459 | K215/15281 | succeeded |
| cg169-p65-d768-65x4-u534-a | eval11 | R40 | M | D02 | d768 | ctx65k | F459 | K215/15303 | succeeded |
| cg169-p65-d768-65x4-u64-a | eval8 | R40 | M | D02 | d768 | ctx65k | F446 | K202/14833 | succeeded |
| cg169-p65-d768-65x4-u8-a | eval8 | R40 | M | D02 | d768 | ctx65k | F446 | K202/14777 | succeeded |
| cg169-p65-d768-65x4a10-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F63 | K211/15025 | succeeded |
| cg169-p65-d768-65x4a5-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F62 | K211/15025 | succeeded |
| cg169-p65-d768-65x4d4k-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F459 | K217/11548 | succeeded |
| cg169-p65-d768-65x4d4k-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F459 | K217/11676 | succeeded |
| cg169-p65-d768-65x4d4k-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F459 | K217/11452 | succeeded |
| cg169-p65-d768-65x4d4k-u384-a | eval11 | R40 | M | D02 | d768 | ctx65k | F459 | K217/11804 | succeeded |
| cg169-p65-d768-65x4d4k-u512-a | eval11 | R40 | M | D02 | d768 | ctx65k | F459 | K217/11932 | succeeded |
| cg169-p65-d768-65x4d4k-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F459 | K217/11484 | succeeded |
| cg169-p65-d768-65x4d4k-u768-a | eval11 | R40 | M | D02 | d768 | ctx65k | F459 | K217/12188 | succeeded |
| cg169-p65-d768-65x4d4k-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F459 | K217/11428 | succeeded |
| cg169-p65-d768-65x4e-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F457 | K203/14897 | succeeded |
| cg169-p65-d768-65x4e-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F457 | K203/14801 | succeeded |
| cg169-p65-d768-65x4e-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F457 | K203/14833 | succeeded |
| cg169-p65-d768-65x4e-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F457 | K203/14777 | succeeded |
| cg169-p65-d768-65x4g-u128-a | eval8 | R40 | M | D02 | d768 | ctx65k | F450 | K204/14897 | succeeded |
| cg169-p65-d768-65x4g-u256-a | eval8 | R40 | M | D02 | d768 | ctx65k | F450 | K213/15025 | succeeded |
| cg169-p65-d768-65x4g-u32-a | eval8 | R40 | M | D02 | d768 | ctx65k | F450 | K204/14801 | succeeded |
| cg169-p65-d768-65x4g-u384-a | eval8 | R40 | M | D02 | d768 | ctx65k | F450 | K213/15153 | succeeded |
| cg169-p65-d768-65x4g-u512-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K216/15281 | succeeded |
| cg169-p65-d768-65x4g-u534-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K216/15303 | succeeded |
| cg169-p65-d768-65x4g-u64-a | eval8 | R40 | M | D02 | d768 | ctx65k | F450 | K204/14833 | succeeded |
| cg169-p65-d768-65x4g-u8-a | eval8 | R40 | M | D02 | d768 | ctx65k | F450 | K204/14777 | succeeded |
| cg169-p65-d768-65x4gd4k-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K209/11548 | succeeded |
| cg169-p65-d768-65x4gd4k-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K209/11676 | succeeded |
| cg169-p65-d768-65x4gd4k-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K209/11452 | succeeded |
| cg169-p65-d768-65x4gd4k-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K209/11484 | succeeded |
| cg169-p65-d768-65x4gd4k-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K209/11428 | succeeded |
| cg169-p65-d768-65x4gp-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F450 | K205/14897 | succeeded |
| cg169-p65-d768-65x4gp-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F450 | K205/14801 | succeeded |
| cg169-p65-d768-65x4gp-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F450 | K205/14833 | succeeded |
| cg169-p65-d768-65x4gp-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F450 | K205/14777 | succeeded |
| cg169-p65-d768-65x4gpr-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F392 | K205/14897 | succeeded |
| cg169-p65-d768-65x4gpre4-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K206/14897 | succeeded |
| cg169-p65-d768-65x4gpre4-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K206/14801 | succeeded |
| cg169-p65-d768-65x4gpre4-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K206/14833 | succeeded |
| cg169-p65-d768-65x4gpre4-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K206/14777 | succeeded |
| cg169-p65-d768-65x4gpre4r-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F458 | K206/14897 | succeeded |
| cg169-p65-d768-65x4gr-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F392 | K204/14897 | succeeded |
| cg169-p65-d768-65x4gr-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F392 | K213/15025 | succeeded |
| cg169-p65-d768-65x4gr-u384-a | eval11 | R40 | M | D02 | d768 | ctx65k | F392 | K213/15153 | succeeded |
| cg169-p65-d768-65x4gr-u534-a | eval11 | R40 | M | D02 | d768 | ctx65k | F458 | K216/15303 | succeeded |
| cg169-p65-d768-65x4grdm-u128-a | eval13 | R40 | M | D02 | d768 | ctx65k | F393 | K204/14897 | succeeded |
| cg169-p65-d768-65x4grdp-u128-a | eval13 | R40 | M | D02 | d768 | ctx65k | F394 | K204/14897 | succeeded |
| cg169-p65-d768-65x4grqh0-u128-a | adapter2 | R40 | M | D02 | d768 | ctx65k | F395 | K204/14897 | succeeded |
| cg169-p65-d768-65x4grqh128-u128-a | adapter2 | R40 | M | D02 | d768 | ctx65k | F396 | K204/14897 | succeeded |
| cg169-p65-d768-65x4grqh32-u128-a | adapter2 | R40 | M | D02 | d768 | ctx65k | F397 | K204/14897 | succeeded |
| cg169-p65-d768-65x4grqh512-u128-a | adapter2 | R40 | M | D02 | d768 | ctx65k | F398 | K204/14897 | succeeded |
| cg169-p65-d768-65x4grql128-u128-a | adapter2 | R40 | M | D02 | d768 | ctx65k | F399 | K204/14897 | succeeded |
| cg169-p65-d768-65x4grql32-u128-a | adapter2 | R40 | M | D02 | d768 | ctx65k | F400 | K204/14897 | succeeded |
| cg169-p65-d768-65x4grql512-u128-a | adapter2 | R40 | M | D02 | d768 | ctx65k | F401 | K204/14897 | succeeded |
| cg169-p65-d768-65x4grqs0-u128-a | adapter2 | R40 | M | D02 | d768 | ctx65k | F402 | K204/14897 | succeeded |
| cg169-p65-d768-65x4grqs128-u128-a | adapter2 | R40 | M | D02 | d768 | ctx65k | F403 | K204/14897 | succeeded |
| cg169-p65-d768-65x4grqs32-u128-a | adapter2 | R40 | M | D02 | d768 | ctx65k | F404 | K204/14897 | succeeded |
| cg169-p65-d768-65x4grqs512-u128-a | adapter2 | R40 | M | D02 | d768 | ctx65k | F405 | K204/14897 | succeeded |
| cg169-p65-d768-65x4grum-u128-a | eval13 | R40 | M | D02 | d768 | ctx65k | F406 | K204/14897 | succeeded |
| cg169-p65-d768-65x4grup-u128-a | eval13 | R40 | M | D02 | d768 | ctx65k | F407 | K204/14897 | succeeded |
| cg169-p65-d768-65x4grzh0-u128-a | adapter3 | R40 | M | D02 | d768 | ctx65k | F395 | K204/14897 | succeeded |
| cg169-p65-d768-65x4grzh128-u128-a | adapter3 | R40 | M | D02 | d768 | ctx65k | F396 | K204/14897 | succeeded |
| cg169-p65-d768-65x4grzh32-u128-a | adapter3 | R40 | M | D02 | d768 | ctx65k | F397 | K204/14897 | succeeded |
| cg169-p65-d768-65x4grzh512-u128-a | adapter3 | R40 | M | D02 | d768 | ctx65k | F398 | K204/14897 | succeeded |
| cg169-p65-d768-65x4grzl128-u128-a | adapter3 | R40 | M | D02 | d768 | ctx65k | F399 | K204/14897 | succeeded |
| cg169-p65-d768-65x4grzl32-u128-a | adapter3 | R40 | M | D02 | d768 | ctx65k | F400 | K204/14897 | succeeded |
| cg169-p65-d768-65x4grzl512-u128-a | adapter3 | R40 | M | D02 | d768 | ctx65k | F401 | K204/14897 | succeeded |
| cg169-p65-d768-65x4grzs0-u128-a | adapter3 | R40 | M | D02 | d768 | ctx65k | F402 | K204/14897 | succeeded |
| cg169-p65-d768-65x4grzs128-u128-a | adapter3 | R40 | M | D02 | d768 | ctx65k | F403 | K204/14897 | succeeded |
| cg169-p65-d768-65x4grzs32-u128-a | adapter3 | R40 | M | D02 | d768 | ctx65k | F404 | K204/14897 | succeeded |
| cg169-p65-d768-65x4grzs512-u128-a | adapter3 | R40 | M | D02 | d768 | ctx65k | F405 | K204/14897 | succeeded |
| cg169-p65-d768-65x4gs-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F450 | K212/14897 | succeeded |
| cg169-p65-d768-65x4gs-u384-a | eval11 | R40 | M | D02 | d768 | ctx65k | F450 | K212/15153 | succeeded |
| cg169-p65-d768-65x4gsr-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F392 | K212/14897 | succeeded |
| cg169-p65-d768-65x4gsr-u384-a | eval11 | R40 | M | D02 | d768 | ctx65k | F392 | K212/15153 | succeeded |
| cg169-p65-d768-65x4gt-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F450 | K208/14897 | succeeded |
| cg169-p65-d768-65x4gt-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F450 | K208/14801 | succeeded |
| cg169-p65-d768-65x4gt-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F450 | K208/14833 | succeeded |
| cg169-p65-d768-65x4gt-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F450 | K208/14777 | succeeded |
| cg169-p65-d768-65x4gw-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F450 | K207/14897 | succeeded |
| cg169-p65-d768-65x4gw-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F450 | K207/14801 | succeeded |
| cg169-p65-d768-65x4gw-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F450 | K207/14833 | succeeded |
| cg169-p65-d768-65x4gw-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F450 | K207/14777 | succeeded |
| cg169-p65-d768-65x4gwr-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F457 | K207/14897 | succeeded |
| cg169-p65-d768-65x4h-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F459 | K214/11804 | succeeded |
| cg169-p65-d768-65x4h-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F459 | K214/11932 | succeeded |
| cg169-p65-d768-65x4h-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F459 | K214/11708 | succeeded |
| cg169-p65-d768-65x4h-u512-a | eval11 | R40 | M | D02 | d768 | ctx65k | F459 | K214/12188 | succeeded |
| cg169-p65-d768-65x4h-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F459 | K214/11740 | succeeded |
| cg169-p65-d768-65x4h-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F459 | K214/11684 | succeeded |
| cg169-p65-d768-65x4l2025-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F416 | K211/15025 | succeeded |
| cg169-p65-d768-65x4r-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F392 | K211/15025 | succeeded |
| cg169-p65-d768-65x4s-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F446 | K210/14897 | succeeded |
| cg169-p65-d768-65x4s-u384-a | eval11 | R40 | M | D02 | d768 | ctx65k | F446 | K210/15153 | succeeded |
| cg169-p65-d768-65x8gd4k-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K220/11548 | succeeded |
| cg169-p65-d768-65x8gd4k-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K220/11676 | succeeded |
| cg169-p65-d768-65x8gd4k-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K220/11452 | succeeded |
| cg169-p65-d768-65x8gd4k-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K220/11484 | succeeded |
| cg169-p65-d768-65x8gd4k-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K220/11428 | succeeded |
| cg169-p65-d768-65x8gd4ks65537-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K219/11548 | succeeded |
| cg169-p65-d768-65x8gd4ks65537-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K219/11676 | succeeded |
| cg169-p65-d768-65x8gd4ks65537-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K219/11452 | succeeded |
| cg169-p65-d768-65x8gd4ks65537-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K219/11484 | succeeded |
| cg169-p65-d768-65x8gd4ks65537-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K219/11428 | succeeded |
| cg169-p65-d768-65x8gd4ks65538-u128-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K218/11548 | succeeded |
| cg169-p65-d768-65x8gd4ks65538-u256-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K218/11676 | succeeded |
| cg169-p65-d768-65x8gd4ks65538-u32-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K218/11452 | succeeded |
| cg169-p65-d768-65x8gd4ks65538-u64-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K218/11484 | succeeded |
| cg169-p65-d768-65x8gd4ks65538-u8-a | eval11 | R40 | M | D02 | d768 | ctx65k | F451 | K218/11428 | succeeded |
| cg169-pa65-d1024-65x16gr-u1024-a | eval11 | R40 | M | D03 | d1024 | ctx65k | F366 | K21/40536 | succeeded |
| cg169-pa65-d1024-65x16gr-u256-a | eval11 | R40 | M | D03 | d1024 | ctx65k | F366 | K21/39768 | succeeded |
| cg169-pa65-d1024-65x16gsr-u1024-a | eval11 | R40 | M | D03 | d1024 | ctx65k | F366 | K20/40536 | succeeded |
| cg169-pa65-d1024-65x16gsr-u1429-a | eval11 | R40 | M | D03 | d1024 | ctx65k | F366 | K33/40941 | succeeded |
| cg169-pa65-d1024-65x4-u1024-a | eval11 | R40 | M | D03 | d1024 | ctx65k | F425 | K51/40536 | succeeded |
| cg169-pa65-d1024-65x4-u256-a | eval11 | R40 | M | D03 | d1024 | ctx65k | F425 | K51/39768 | succeeded |
| cg169-pa65-d1024-65x4gr-u256-a | eval11 | R40 | M | D03 | d1024 | ctx65k | F366 | K52/39768 | succeeded |
| cg169-pa65-d1024-65x4s-u1024-a | eval11 | R40 | M | D03 | d1024 | ctx65k | F425 | K49/40536 | succeeded |
| cg169-pa65-d1024-65x4s-u1429-a | eval11 | R40 | M | D03 | d1024 | ctx65k | F425 | K56/40941 | succeeded |
| cg169-pa65-d2048-16x4-u2048-a0-a | eval11 | R20 | M | D03 | d2048 | ctx16k | F425 | K97/222836 | succeeded |
| cg169-pa65-d2048-16x4-u2048-a20-a | eval11 | R20 | M | D03 | d2048 | ctx16k | F67 | K97/222836 | succeeded |
| cg169-pa65-d2048-65x16-u512-a | eval11 | R20 | M | D03 | d2048 | ctx65k | F425 | K110/223348 | succeeded |
| cg169-pa65-d2048-65x16gr-u1024-a | eval11 | R20 | M | D03 | d2048 | ctx65k | F366 | K107/223860 | succeeded |
| cg169-pa65-d2048-65x16gr-u2048-a | eval11 | R20 | M | D03 | d2048 | ctx65k | F366 | K107/224884 | succeeded |
| cg169-pa65-d2048-65x16gr-u512-a | eval11 | R20 | M | D03 | d2048 | ctx65k | F366 | K111/223348 | succeeded |
| cg169-pa65-d2048-65x4-u128-a | eval11 | R20 | M | D03 | d2048 | ctx65k | F425 | K116/222964 | succeeded |
| cg169-pa65-d2048-65x4-u512-a | eval11 | R20 | M | D03 | d2048 | ctx65k | F425 | K116/223348 | succeeded |
| cg169-pa65-d2048-65x4gr-u512-a | eval11 | R20 | M | D03 | d2048 | ctx65k | F366 | K117/223348 | succeeded |
| cg169-pa65-d768-65x4-u128-a | eval11 | R40 | M | D03 | d768 | ctx65k | F425 | K202/14897 | succeeded |
| cg169-pa65-d768-65x4e-u128-a | eval11 | R40 | M | D03 | d768 | ctx65k | F366 | K203/14897 | succeeded |
| cg169-pa65-d768-65x4gr-u128-a | eval11 | R40 | M | D03 | d768 | ctx65k | F366 | K204/14897 | succeeded |
| cg169-project262-d1024-262x16chunk-u64-a | train56 | R28 | M | D22 | d1024 | ctx262k | F349 | K10/31128 | succeeded |
| cg169-project262-d1024-262x16chunkmean-u64-a | train56 | R28 | TM | D22 | d1024 | ctx262k | F563 | K10/31128 | succeeded |
| cg169-project262-d1024-262x16contrast-u64-g125-a | train58 | R35 | HC | D22 | d1024 | ctx262k | F565 | K07/31128 | succeeded |
| cg169-project262-d1024-262x16dir-u128-a | train54 | R28 | M | D22 | d1024 | ctx262k | F349 | K07/31192 | succeeded |
| cg169-project262-d1024-262x16dir-u16-a | train54 | R28 | M | D22 | d1024 | ctx262k | F349 | K07/31080 | succeeded |
| cg169-project262-d1024-262x16dir-u2-a | train54 | R28 | M | D22 | d1024 | ctx262k | F349 | K07/31066 | succeeded |
| cg169-project262-d1024-262x16dir-u254-a | train54 | R28 | M | D22 | d1024 | ctx262k | F349 | K07/31318 | succeeded |
| cg169-project262-d1024-262x16dir-u32-a | train54 | R28 | M | D22 | d1024 | ctx262k | F349 | K07/31096 | succeeded |
| cg169-project262-d1024-262x16dir-u4-a | train54 | R28 | M | D22 | d1024 | ctx262k | F349 | K07/31068 | succeeded |
| cg169-project262-d1024-262x16dir-u64-a | train54 | R28 | M | D22 | d1024 | ctx262k | F349 | K07/31128 | succeeded |
| cg169-project262-d1024-262x16dir-u8-a | train54 | R28 | M | D22 | d1024 | ctx262k | F349 | K07/31072 | succeeded |
| cg169-project262-d1024-262x16dirmean-u254-a | train54 | R28 | TM | D22 | d1024 | ctx262k | F583 | K07/31318 | succeeded |
| cg169-project262-d1024-262x16dirmean-u64-a | train54 | R28 | TM | D22 | d1024 | ctx262k | F563 | K07/31128 | succeeded |
| cg169-project262-d1024-262x16focus-u64-a | train70 | R28 | M | D22 | d1024 | ctx262k | F349 | K12/31128 | succeeded |
| cg169-project262-d1024-262x16focusmean-u64-a | train70 | R28 | TM | D22 | d1024 | ctx262k | F563 | K12/31128 | succeeded |
| cg169-project262-d1024-262x16half-u64-a | train70 | R28 | M | D22 | d1024 | ctx262k | F349 | K11/31128 | succeeded |
| cg169-project262-d1024-262x16halfmean-u64-a | train70 | R28 | TM | D22 | d1024 | ctx262k | F563 | K11/31128 | succeeded |
| cg169-project262-d1024-262x16pool-u64-a | train65 | R28 | M | D22 | d1024 | ctx262k | F349 | K13/31128 | succeeded |
| cg169-project262-d1024-262x16poolmean-u64-a | train65 | R28 | TM | D22 | d1024 | ctx262k | F563 | K13/31128 | succeeded |
| cg169-project262-d1024-262x16reverse-u64-a | train69 | R28 | M | D22 | d1024 | ctx262k | F349 | K47/31181 | succeeded |
| cg169-project262-d1024-262x16reversealignedmean-u64-a | train69 | R28 | TM | D22 | d1024 | ctx262k | F568 | K47/31181 | succeeded |
| cg169-project262-d1024-262x16reversemean-u64-a | train69 | R28 | TM | D22 | d1024 | ctx262k | F586 | K47/31181 | succeeded |
| cg169-project262-d1024-262x16split-u64-a | train61 | R28 | M | D22 | d1024 | ctx262k | F349 | K09/31181 | succeeded |
| cg169-project262-d1024-262x16splitalignedlightmean-u64-a | train76 | R28 | SW | D22 | d1024 | ctx262k | F577 | K09/31181 | succeeded |
| cg169-project262-d1024-262x16splitalignedmean-u44-a | train75 | R29 | TM | D22 | d1024 | ctx262k | F571 | K06/31144 | succeeded |
| cg169-project262-d1024-262x16splitalignedmean-u64-a | train62 | R28 | TM | D22 | d1024 | ctx262k | F577 | K09/31181 | succeeded |
| cg169-project262-d1024-262x16splitcutmean-u44-a | train78 | R29 | TM | D22 | d1024 | ctx262k | F571 | K05/31144 | succeeded |
| cg169-project262-d1024-262x16splitmean-u64-a | train61 | R28 | TM | D22 | d1024 | ctx262k | F589 | K09/31181 | succeeded |
| cg169-project262-d1024-262x16transfer-u64-cut-g100-a | train60 | R35 | HT | D22 | d1024 | ctx262k | F557 | K07/31128 | succeeded |
| cg169-project262-d1024-262x16transfer-u64-cut-g50-a | train60 | R35 | HT | D22 | d1024 | ctx262k | F554 | K07/31128 | succeeded |
| cg169-project262-d1024-262x16transfer-u64-matched-g50-a | train60 | R35 | HT | D22 | d1024 | ctx262k | F560 | K07/31128 | succeeded |
| cg169-project262-d1024-65dir-a | train54 | R28 | M | D22 | d1024 | ctx262k | F349 | K45/31064 | succeeded |
| cg169-project262-d1024-65dir-u768-a | train54 | R28 | M | D22 | d1024 | ctx262k | F349 | K45/31320 | succeeded |
| cg169-project262-d1024-65matched-u22-a | train78 | R29 | M | D22 | d1024 | ctx262k | F349 | K42/31122 | succeeded |
| cg169-project262-d1024-65matched-u64-a | train57 | R28 | M | D22 | d1024 | ctx262k | F349 | K44/31234 | succeeded |
| cg169-project262-d1024-65matchedlightmean-u64-a | train76 | R28 | SW | D22 | d1024 | ctx262k | F580 | K44/31234 | succeeded |
| cg169-project262-d1024-65matchedmean-u44-a | train75 | R29 | TM | D22 | d1024 | ctx262k | F574 | K42/31181 | succeeded |
| cg169-project262-d1024-65matchedmean-u64-a | train57 | R28 | TM | D22 | d1024 | ctx262k | F580 | K44/31234 | succeeded |
| cg169-project262-d1536-262x16chunk-u128-a | train56 | R35 | M | D22 | d1536 | ctx262k | F349 | K66/92559 | succeeded |
| cg169-project262-d1536-262x16chunk-u64-a | train56 | R35 | M | D22 | d1536 | ctx262k | F349 | K66/92495 | succeeded |
| cg169-project262-d1536-262x16chunkmean-u128-a | train56 | R35 | TM | D22 | d1536 | ctx262k | F625 | K66/92559 | succeeded |
| cg169-project262-d1536-262x16chunkmean-u64-a | train56 | R35 | TM | D22 | d1536 | ctx262k | F615 | K66/92495 | succeeded |
| cg169-project262-d1536-262x16contrast-u64-g125-a | train58 | R18 | HC | D22 | d1536 | ctx262k | F618 | K71/92495 | succeeded |
| cg169-project262-d1536-262x16dir-u128-a | train54 | R35 | M | D22 | d1536 | ctx262k | F349 | K71/92559 | succeeded |
| cg169-project262-d1536-262x16dir-u16-a | train54 | R35 | M | D22 | d1536 | ctx262k | F349 | K71/92447 | succeeded |
| cg169-project262-d1536-262x16dir-u256-a | train54 | R35 | M | D22 | d1536 | ctx262k | F349 | K71/92687 | succeeded |
| cg169-project262-d1536-262x16dir-u32-a | train54 | R35 | M | D22 | d1536 | ctx262k | F349 | K71/92463 | succeeded |
| cg169-project262-d1536-262x16dir-u4-a | train54 | R35 | M | D22 | d1536 | ctx262k | F349 | K71/92435 | succeeded |
| cg169-project262-d1536-262x16dir-u512-a | train54 | R35 | M | D22 | d1536 | ctx262k | F349 | K71/92943 | succeeded |
| cg169-project262-d1536-262x16dir-u64-a | train54 | R35 | M | D22 | d1536 | ctx262k | F349 | K71/92495 | succeeded |
| cg169-project262-d1536-262x16dir-u754-a | train54 | R35 | M | D22 | d1536 | ctx262k | F349 | K71/93185 | succeeded |
| cg169-project262-d1536-262x16dir-u8-a | train54 | R35 | M | D22 | d1536 | ctx262k | F349 | K71/92439 | succeeded |
| cg169-project262-d1536-262x16dirmean-u128-a | train54 | R35 | TM | D22 | d1536 | ctx262k | F625 | K71/92559 | succeeded |
| cg169-project262-d1536-262x16dirmean-u64-a | train54 | R35 | TM | D22 | d1536 | ctx262k | F615 | K71/92495 | succeeded |
| cg169-project262-d1536-262x16dirmean-u754-a | train54 | R35 | TM | D22 | d1536 | ctx262k | F655 | K71/93185 | succeeded |
| cg169-project262-d1536-262x16pool-u64-a | train65 | R35 | M | D22 | d1536 | ctx262k | F349 | K68/92495 | succeeded |
| cg169-project262-d1536-262x16poolmean-u64-a | train65 | R35 | TM | D22 | d1536 | ctx262k | F615 | K68/92495 | succeeded |
| cg169-project262-d1536-262x16reverse-u64-a | train69 | R35 | M | D22 | d1536 | ctx262k | F349 | K84/92545 | succeeded |
| cg169-project262-d1536-262x16reversealignedmean-u64-a | train69 | R35 | TM | D22 | d1536 | ctx262k | F621 | K84/92545 | succeeded |
| cg169-project262-d1536-262x16reversemean-u64-a | train69 | R35 | TM | D22 | d1536 | ctx262k | F649 | K84/92545 | succeeded |
| cg169-project262-d1536-262x16split-u128-a | train61 | R35 | M | D22 | d1536 | ctx262k | F349 | K69/92659 | succeeded |
| cg169-project262-d1536-262x16split-u64-a | train61 | R35 | M | D22 | d1536 | ctx262k | F349 | K67/92545 | succeeded |
| cg169-project262-d1536-262x16splitalignedlightmean-u128-a | train76 | R35 | SW | D22 | d1536 | ctx262k | F641 | K69/92659 | succeeded |
| cg169-project262-d1536-262x16splitalignedmean-u128-a | train62 | R35 | TM | D22 | d1536 | ctx262k | F641 | K69/92659 | succeeded |
| cg169-project262-d1536-262x16splitalignedmean-u64-a | train62 | R35 | TM | D22 | d1536 | ctx262k | F628 | K67/92545 | succeeded |
| cg169-project262-d1536-262x16splitcutmean-u128-a | train78 | R35 | TM | D22 | d1536 | ctx262k | F641 | K70/92659 | succeeded |
| cg169-project262-d1536-262x16splitmean-u128-a | train61 | R35 | TM | D22 | d1536 | ctx262k | F661 | K69/92659 | succeeded |
| cg169-project262-d1536-262x16splitmean-u64-a | train61 | R35 | TM | D22 | d1536 | ctx262k | F652 | K67/92545 | succeeded |
| cg169-project262-d1536-262x16transfer-u64-cut-g100-a | train60 | R18 | HT | D22 | d1536 | ctx262k | F605 | K71/92495 | succeeded |
| cg169-project262-d1536-262x16transfer-u64-cut-g50-a | train60 | R18 | HT | D22 | d1536 | ctx262k | F602 | K71/92495 | succeeded |
| cg169-project262-d1536-262x16transfer-u64-matched-g50-a | train60 | R18 | HT | D22 | d1536 | ctx262k | F608 | K71/92495 | succeeded |
| cg169-project262-d1536-65dir-a | train54 | R35 | M | D22 | d1536 | ctx262k | F349 | K77/92431 | succeeded |
| cg169-project262-d1536-65dir-u1792-a | train54 | R35 | M | D22 | d1536 | ctx262k | F349 | K77/92559 | succeeded |
| cg169-project262-d1536-65dir-u2048-a | train54 | R35 | M | D22 | d1536 | ctx262k | F349 | K77/92815 | succeeded |
| cg169-project262-d1536-65matched-u128-a | train57 | R35 | M | D22 | d1536 | ctx262k | F349 | K76/92758 | succeeded |
| cg169-project262-d1536-65matched-u64-a | train57 | R35 | M | D22 | d1536 | ctx262k | F349 | K76/92595 | succeeded |
| cg169-project262-d1536-65matchedlightmean-u128-a | train76 | R35 | SW | D22 | d1536 | ctx262k | F646 | K76/92758 | succeeded |
| cg169-project262-d1536-65matchedmean-u128-a | train57 | R35 | TM | D22 | d1536 | ctx262k | F646 | K76/92758 | succeeded |
| cg169-project262-d1536-65matchedmean-u64-a | train57 | R35 | TM | D22 | d1536 | ctx262k | F636 | K76/92595 | succeeded |
| cg169-project262-d2048-262x16chunk-u64-a | train60 | R18 | M | D22 | d2048 | ctx262k | F349 | K98/224948 | running |
| cg169-project262-d2048-262x16chunkmean-u64-a | train60 | R18 | TM | D22 | d2048 | ctx262k | F523 | K98/224948 | running |
| cg169-project262-d2048-262x16dir-u16-a | train54 | R18 | M | D22 | d2048 | ctx262k | F349 | K99/224900 | succeeded |
| cg169-project262-d2048-262x16dir-u32-a | train54 | R18 | M | D22 | d2048 | ctx262k | F349 | K99/224916 | succeeded |
| cg169-project262-d2048-262x16dir-u8-a | train54 | R18 | M | D22 | d2048 | ctx262k | F349 | K99/224892 | succeeded |
| cg169-project262-d2048-262x16ih-u128-a | eval11 | R20 | M | D22 | d2048 | ctx262k | F329 | K100/225012 | succeeded |
| cg169-project262-d2048-262x16ih-u32-a | eval11 | R20 | M | D22 | d2048 | ctx262k | F329 | K103/224916 | succeeded |
| cg169-project262-d2048-65matched-u128-a | train57 | R18 | M | D22 | d2048 | ctx262k | F349 | K109/225189 | succeeded |
| cg169-project262-d2048-65matched-u64-a | train57 | R18 | M | D22 | d2048 | ctx262k | F349 | K109/225037 | succeeded |
| cg169-project262-d2048-65matchedmean-u128-a | train57 | R18 | TM | D22 | d2048 | ctx262k | F536 | K109/225189 | succeeded |
| cg169-project262-d2048-65matchedmean-u64-a | train57 | R18 | TM | D22 | d2048 | ctx262k | F532 | K109/225037 | succeeded |
| cg169-project262-d768-262x16chunk-u64-a | train56 | R24 | M | D22 | d768 | ctx262k | F349 | K149/11740 | succeeded |
| cg169-project262-d768-262x16chunkmean-u64-a | train56 | R24 | TM | D22 | d768 | ctx262k | F488 | K149/11740 | succeeded |
| cg169-project262-d768-262x16contrast-u64-g125-a | train58 | R28 | HC | D22 | d768 | ctx262k | F492 | K152/11740 | succeeded |
| cg169-project262-d768-262x16contrast-u64-g150-a | train58 | R28 | HC | D22 | d768 | ctx262k | F495 | K152/11740 | succeeded |
| cg169-project262-d768-262x16dir-u1-a | train54 | R24 | M | D22 | d768 | ctx262k | F349 | K152/11677 | succeeded |
| cg169-project262-d768-262x16dir-u16-a | train54 | R24 | M | D22 | d768 | ctx262k | F349 | K152/11692 | succeeded |
| cg169-project262-d768-262x16dir-u2-a | train54 | R24 | M | D22 | d768 | ctx262k | F349 | K152/11678 | succeeded |
| cg169-project262-d768-262x16dir-u32-a | train54 | R24 | M | D22 | d768 | ctx262k | F349 | K152/11708 | succeeded |
| cg169-project262-d768-262x16dir-u4-a | train54 | R24 | M | D22 | d768 | ctx262k | F349 | K152/11680 | succeeded |
| cg169-project262-d768-262x16dir-u64-a | train54 | R24 | M | D22 | d768 | ctx262k | F349 | K152/11740 | succeeded |
| cg169-project262-d768-262x16dir-u8-a | train54 | R24 | M | D22 | d768 | ctx262k | F349 | K152/11684 | succeeded |
| cg169-project262-d768-262x16dir-u95-a | train54 | R24 | M | D22 | d768 | ctx262k | F349 | K152/11771 | succeeded |
| cg169-project262-d768-262x16dirmean-u64-a | train54 | R24 | TM | D22 | d768 | ctx262k | F488 | K152/11740 | succeeded |
| cg169-project262-d768-262x16dirmean-u95-a | train54 | R24 | TM | D22 | d768 | ctx262k | F501 | K152/11771 | succeeded |
| cg169-project262-d768-262x16reverse-u64-a | train69 | R24 | M | D22 | d768 | ctx262k | F349 | K200/11791 | succeeded |
| cg169-project262-d768-262x16reversealignedmean-u64-a | train69 | R24 | TM | D22 | d768 | ctx262k | F499 | K200/11791 | succeeded |
| cg169-project262-d768-262x16reversemean-u64-a | train69 | R24 | TM | D22 | d768 | ctx262k | F510 | K200/11791 | succeeded |
| cg169-project262-d768-262x16split-u64-a | train61 | R24 | M | D22 | d768 | ctx262k | F349 | K148/11791 | succeeded |
| cg169-project262-d768-262x16splitalignedmean-u16-a | train75 | R24 | TM | D22 | d768 | ctx262k | F473 | K150/11705 | succeeded |
| cg169-project262-d768-262x16splitalignedmean-u64-a | train62 | R24 | TM | D22 | d768 | ctx262k | F504 | K148/11791 | succeeded |
| cg169-project262-d768-262x16splitcutmean-u16-a | train78 | R24 | TM | D22 | d768 | ctx262k | F473 | K151/11705 | succeeded |
| cg169-project262-d768-262x16splitmean-u64-a | train61 | R24 | TM | D22 | d768 | ctx262k | F513 | K148/11791 | succeeded |
| cg169-project262-d768-262x16transfer-u64-cut-g100-a | train60 | R28 | HT | D22 | d768 | ctx262k | F482 | K152/11740 | succeeded |
| cg169-project262-d768-262x16transfer-u64-cut-g50-a | train60 | R28 | HT | D22 | d768 | ctx262k | F479 | K152/11740 | succeeded |
| cg169-project262-d768-262x16transfer-u64-matched-g50-a | train60 | R28 | HT | D22 | d768 | ctx262k | F485 | K152/11740 | succeeded |
| cg169-project262-d768-65dir-a | train54 | R24 | M | D22 | d768 | ctx262k | F349 | K199/11676 | succeeded |
| cg169-project262-d768-65dir-u384-a | train54 | R24 | M | D22 | d768 | ctx262k | F349 | K199/11804 | succeeded |
| cg169-project262-d768-65dir-u512-a | train54 | R24 | M | D22 | d768 | ctx262k | F349 | K199/11932 | succeeded |
| cg169-project262-d768-65matched-u64-a | train57 | R24 | M | D22 | d768 | ctx262k | F349 | K193/11842 | succeeded |
| cg169-project262-d768-65matched-u8-a | train78 | R24 | M | D22 | d768 | ctx262k | F349 | K190/11697 | succeeded |
| cg169-project262-d768-65matchedmean-u16-a | train75 | R24 | TM | D22 | d768 | ctx262k | F476 | K190/11718 | succeeded |
| cg169-project262-d768-65matchedmean-u64-a | train57 | R24 | TM | D22 | d768 | ctx262k | F507 | K193/11842 | succeeded |
| cg169-project262-q08-tok | eval19 | R41 | M | D22 | 0.8B | qwen | F460 | – | succeeded |
| cg169-project262-q2b-tok | eval19 | R41 | M | D22 | 2B | qwen | F461 | – | succeeded |
| cg169-project262-q35-tok | eval19 | R17 | M | D22 | 35B-A3B | qwen | F460 | – | succeeded |
| cg169-project65-q2b-tok | eval19 | R41 | M | D25 | 2B | qwen | F463 | – | succeeded |
| cg169-r16-d1536-16-a | eval9 | R32 | C | D29 | d1536 | ctx16k | – | – | succeeded |
| cg169-r16-d1536-262-a | eval9 | R32 | C | D29 | d1536 | ctx262k | – | – | succeeded |
| cg169-r16-d1536-4-a | eval9 | R32 | C | D29 | d1536 | ctx4k | – | – | succeeded |
| cg169-r16-d1536-65-a | eval9 | R32 | C | D29 | d1536 | ctx65k | – | – | succeeded |
| cg169-r16-q08-a | eval9 | R41 | C | D29 | 0.8B | qwen | – | – | succeeded |
| cg169-r16-q2b-a | eval9 | R41 | C | D29 | 2B | qwen | – | – | succeeded |
| cg169-r65-d1024-65x16gd4k-u128-a | eval11 | R40 | M | D28 | d1024 | ctx65k | F329 | K45/30680 | succeeded |
| cg169-r65-d1024-65x16gd4kpeerhalf-u128-a | train40 | R40 | Z | D28 | d1024 | ctx65k | F85 | K28/30680 | succeeded |
| cg169-r65-d1024-65x16gd4krelabelswap-u128-a | eval11 | R40 | M | D28 | d1024 | ctx65k | F329 | K28/30680 | succeeded |
| cg169-r65-d1024-65x16gd4krelabelweight-u128-a | eval11 | R40 | M | D28 | d1024 | ctx65k | F329 | K29/30680 | succeeded |
| cg169-r65-d1024-65x16gr-u1024-a | eval11 | R40 | M | D28 | d1024 | ctx65k | F359 | K21/40536 | succeeded |
| cg169-r65-d1024-65x16gr-u128-a | eval11 | R40 | M | D28 | d1024 | ctx65k | F359 | K30/39640 | succeeded |
| cg169-r65-d1024-65x16gr-u256-a | eval11 | R40 | M | D28 | d1024 | ctx65k | F359 | K21/39768 | succeeded |
| cg169-r65-d1024-65x16gr-u512-a | eval11 | R40 | M | D28 | d1024 | ctx65k | F359 | K21/40024 | succeeded |
| cg169-r65-d1536-16-a | eval9 | R32 | C | D30 | d1536 | ctx16k | – | – | succeeded |
| cg169-r65-d1536-16l200-a | eval9 | R32 | C | D30 | d1536 | ctx16k | F69 | – | succeeded |
| cg169-r65-d1536-262-a | eval9 | R32 | C | D30 | d1536 | ctx262k | – | – | succeeded |
| cg169-r65-d1536-65-a | eval9 | R32 | C | D30 | d1536 | ctx65k | – | – | succeeded |
| cg169-r65-d2048-65x16gd4k-u1024-a | eval11 | R20 | M | D28 | d2048 | ctx65k | F329 | K105/221812 | succeeded |
| cg169-r65-d2048-65x16gd4k-u128-a | eval11 | R20 | M | D28 | d2048 | ctx65k | F329 | K105/220916 | succeeded |
| cg169-r65-d2048-65x16gd4k-u2048-a | eval11 | R20 | M | D28 | d2048 | ctx65k | F329 | K105/222836 | succeeded |
| cg169-r65-d2048-65x16gd4k-u256-a | eval11 | R20 | M | D28 | d2048 | ctx65k | F329 | K105/221044 | succeeded |
| cg169-r65-d2048-65x16gd4k-u4096-a | eval11 | R20 | M | D28 | d2048 | ctx65k | F329 | K108/224884 | succeeded |
| cg169-r65-d2048-65x16gd4k-u512-a | eval11 | R20 | M | D28 | d2048 | ctx65k | F329 | K105/221300 | succeeded |
| cg169-r65-d2048-65x16gd4k-u5632-a | train57 | R18 | M | D28 | d2048 | ctx65k | F329 | K112/226420 | succeeded |
| cg169-r65-d2048-65x16gd4k-u6144-a | train57 | R18 | M | D28 | d2048 | ctx65k | F329 | K112/226932 | succeeded |
| cg169-r65-d2048-65x16gd4kmean-u5120-a | train57 | R18 | TM | D28 | d2048 | ctx65k | F537 | K112/225908 | succeeded |
| cg169-r65-d2048-65x16gd4kmean-u6144-a | train57 | R18 | TM | D28 | d2048 | ctx65k | F543 | K112/226932 | succeeded |
| cg169-r65-d2048-65x16gr-u1024-a | eval11 | R20 | M | D28 | d2048 | ctx65k | F359 | K107/223860 | succeeded |
| cg169-r65-d2048-65x16gr-u128-a | eval11 | R20 | M | D28 | d2048 | ctx65k | F359 | K111/222964 | succeeded |
| cg169-r65-d2048-65x16gr-u2048-a | eval11 | R20 | M | D28 | d2048 | ctx65k | F359 | K107/224884 | succeeded |
| cg169-r65-d2048-65x16gr-u256-a | eval11 | R20 | M | D28 | d2048 | ctx65k | F359 | K111/223092 | succeeded |
| cg169-r65-d2048-65x16gr-u512-a | eval11 | R20 | M | D28 | d2048 | ctx65k | F359 | K111/223348 | succeeded |
| cg169-r65-d2048-65x4-u512-a | eval11 | R20 | M | D28 | d2048 | ctx65k | – | K116/223348 | succeeded |
| cg169-r65-d768-65x16gd4k-u128-a | eval11 | R40 | M | D28 | d768 | ctx65k | F329 | K199/11548 | succeeded |
| cg169-r65-d768-65x16gd4kpeerhalf-u128-a | train40 | R40 | Z | D28 | d768 | ctx65k | F104 | K173/11548 | succeeded |
| cg169-r65-d768-65x16gd4kpeersa-u128-a | train40 | R40 | Z | D28 | d768 | ctx65k | F109 | K173/11548 | succeeded |
| cg169-r65-d768-65x16gd4kpeerwa-u128-a | train40 | R40 | Z | D28 | d768 | ctx65k | F102 | K174/11548 | succeeded |
| cg169-r65-d768-65x16gd4kpeerwhalf-u128-a | train40 | R40 | Z | D28 | d768 | ctx65k | F112 | K174/11548 | succeeded |
| cg169-r65-d768-65x16gd4krelabelswap-u128-a | eval11 | R40 | M | D28 | d768 | ctx65k | F329 | K173/11548 | succeeded |
| cg169-r65-d768-65x16gd4krelabelweight-u128-a | eval11 | R40 | M | D28 | d768 | ctx65k | F329 | K174/11548 | succeeded |
| cg169-r65-d768-65x16gr-u128-a | eval11 | R40 | M | D28 | d768 | ctx65k | F359 | K175/14897 | succeeded |
| cg169-r65-d768-65x16gr-u256-a | eval11 | R40 | M | D28 | d768 | ctx65k | F359 | K192/15025 | succeeded |
| cg169-r65-d768-65x16gr-u512-a | eval11 | R40 | M | D28 | d768 | ctx65k | F359 | K196/15281 | succeeded |
| cg169-r65-q08-a | eval9 | R41 | C | D30 | 0.8B | qwen | – | – | succeeded |
| cg169-r65-q2b-a | eval9 | R41 | C | D30 | 2B | qwen | – | – | succeeded |
| cg169-r65-q2b-repl | eval11 | R41 | M | D28 | 2B | qwen | – | – | succeeded |
| cg169-rb262-d1024-262-a | eval11 | R40 | M | D26 | d1024 | ctx262k | – | – | succeeded |
| cg169-rb262-d1024-262x4-u254-a | eval11 | R40 | M | D26 | d1024 | ctx262k | – | K15/41195 | succeeded |
| cg169-rb262-d1024-65-a | eval11 | R32 | M | D26 | d1024 | ctx65k | – | – | succeeded |
| cg169-rb262-d1024-65pub-a | eval11 | R40 | M | D26 | d1024 | ctx65k | F417 | – | succeeded |
| cg169-rb262-d1536-262-a | eval11 | R32 | M | D26 | d1536 | ctx262k | – | – | succeeded |
| cg169-rb262-d1536-262x16g-u256-a | eval11 | R32 | M | D26 | d1536 | ctx262k | F418 | K72/121887 | succeeded |
| cg169-rb262-d1536-262x16g-u512-a | eval11 | R32 | M | D26 | d1536 | ctx262k | F418 | K72/122143 | succeeded |
| cg169-rb262-d1536-262x16g-u754-a | eval11 | R32 | M | D26 | d1536 | ctx262k | F418 | K72/122385 | succeeded |
| cg169-rb262-d1536-262x16g-u754-e100-a | eval11 | R32 | M | D26 | d1536 | ctx262k | F415 | K72/122385 | succeeded |
| cg169-rb262-d1536-262x4-u128-a | eval11 | R32 | M | D26 | d1536 | ctx262k | – | K73/121759 | succeeded |
| cg169-rb262-d1536-262x4-u256-a | eval11 | R32 | M | D26 | d1536 | ctx262k | – | K73/121887 | succeeded |
| cg169-rb262-d1536-262x4-u754-a | eval11 | R32 | M | D26 | d1536 | ctx262k | – | K73/122385 | succeeded |
| cg169-rb262-d1536-262x4-u754-e100-a | eval11 | R32 | M | D26 | d1536 | ctx262k | F415 | K73/122385 | succeeded |
| cg169-rb262-d1536-65-a | eval11 | R32 | M | D26 | d1536 | ctx65k | – | – | succeeded |
| cg169-rb262-d1536-65e100-a | eval11 | R32 | M | D26 | d1536 | ctx65k | F415 | – | succeeded |
| cg169-rb262-d1536-65l200-a | eval11 | R32 | M | D26 | d1536 | ctx65k | F78 | – | succeeded |
| cg169-rb262-d1536-65pub-a | eval11 | R32 | M | D26 | d1536 | ctx65k | F417 | – | succeeded |
| cg169-rb262-d2048-262x16ih-u128-a | eval11 | R20 | M | D26 | d2048 | ctx262k | F329 | K100/225012 | succeeded |
| cg169-rb262-d2048-262x16ih-u32-a | eval11 | R20 | M | D26 | d2048 | ctx262k | F329 | K103/224916 | succeeded |
| cg169-rb262-d2048-65ih-a | eval11 | R20 | M | D26 | d2048 | ctx262k | F329 | K107/224884 | succeeded |
| cg169-rb262-d2048-65pub-a | eval11 | R20 | M | D26 | d2048 | ctx262k | F417 | K107/224884 | succeeded |
| cg169-rb262-d768-262-a | eval11 | R40 | M | D26 | d768 | ctx262k | – | – | succeeded |
| cg169-rb262-d768-262x4-u95-a | eval11 | R40 | M | D26 | d768 | ctx262k | – | K154/15398 | succeeded |
| cg169-rb262-d768-65-a | eval11 | R32 | M | D26 | d768 | ctx65k | – | – | succeeded |
| cg169-rb262-d768-65pub-a | eval11 | R40 | M | D26 | d768 | ctx65k | F417 | – | succeeded |
| cg169-rb262-q2b-a | eval11 | R41 | M | D26 | 2B | qwen | – | – | succeeded |
| cg169-rb262-q2b-tok | eval19 | R41 | M | D26 | 2B | qwen | F434 | – | succeeded |
| cg169-rb262-q35-a | eval19 | R17 | M | D26 | 35B-A3B | qwen | F09 | – | succeeded |
| cg169-repl262-d1536-262x16chunkmean-u64-a | train71 | R35 | TM | D27 | d1536 | ctx262k | F594 | K66/92495 | succeeded |
| cg169-repl262-d1536-262x16dirmean-u128-a | train74 | R35 | TM | D27 | d1536 | ctx262k | F622 | K71/92559 | succeeded |
| cg169-repl262-d1536-262x16dirmean-u64-a | train71 | R35 | TM | D27 | d1536 | ctx262k | F594 | K71/92495 | succeeded |
| cg169-repl262-d1536-262x16splitalignedmean-u128-a | train74 | R35 | TM | D27 | d1536 | ctx262k | F637 | K69/92659 | succeeded |
| cg169-repl262-d1536-262x16transfer-u64-cut-g50-a | train71 | R18 | HT | D27 | d1536 | ctx262k | F595 | K71/92495 | succeeded |
| cg169-repl262-d1536-65dir-a | train71 | R35 | M | D27 | d1536 | ctx262k | F329 | K77/92431 | succeeded |
| cg169-repl262-d1536-65matchedmean-u128-a | train74 | R35 | TM | D27 | d1536 | ctx262k | F643 | K76/92758 | succeeded |
| cg169-repl262-d1536-65matchedmean-u64-a | train71 | R35 | TM | D27 | d1536 | ctx262k | F629 | K76/92595 | succeeded |
| cg169-repl262-d2048-262x16chunkmean-u64-a | train71 | R18 | TM | D27 | d2048 | ctx262k | F519 | K98/224948 | running |
| cg169-repl262-d2048-262x16dirmean-u128-a | train71 | R18 | TM | D27 | d2048 | ctx262k | F525 | K99/225012 | succeeded |
| cg169-repl262-d2048-262x16dirmean-u64-a | train71 | R18 | TM | D27 | d2048 | ctx262k | F519 | K99/224948 | succeeded |
| cg169-repl262-d2048-262x16ih-u128-a | eval11 | R18 | M | D27 | d2048 | ctx262k | F329 | K100/225012 | succeeded |
| cg169-repl262-d2048-262x16ih-u128-all62-a | train51 | R18 | Z | D27 | d2048 | ctx262k | F98 | K100/225012 | succeeded |
| cg169-repl262-d2048-262x16ihmean-u128-a | train63 | R18 | TM | D27 | d2048 | ctx262k | F525 | K100/225012 | succeeded |
| cg169-repl262-d2048-65dir-a | train71 | R18 | M | D27 | d2048 | ctx262k | F329 | K108/224884 | succeeded |
| cg169-repl262-d2048-65ih-a | eval11 | R18 | M | D27 | d2048 | ctx262k | F329 | K107/224884 | succeeded |
| cg169-repl262-d2048-65matchedmean-u128-a | train71 | R18 | TM | D27 | d2048 | ctx262k | F533 | K109/225189 | running |
| cg169-repl262-d2048-65matchedmean-u64-a | train71 | R18 | TM | D27 | d2048 | ctx262k | F529 | K109/225037 | succeeded |
| cg169-repl262-q2b-a | eval11 | R37 | M | D27 | 2B | qwen | – | – | succeeded |
| cg169-rv65-d1024-65x16gr-u512-a | eval15 | R40 | U | D02 | d1024 | ctx65k | F374 | K21/40024 | succeeded |
| cg169-rv65-d2048-65x16gr-u512-a | eval15 | R20 | L | D02 | d2048 | ctx65k | F374 | K111/223348 | succeeded |
| cg169-rv65-d768-65x16gr-u512-a | eval15 | R40 | L | D02 | d768 | ctx65k | F374 | K196/15281 | succeeded |
| cg169-rvh65-d2048-65x16gr-u512-a | eval15 | R20 | U | D14 | d2048 | ctx65k | F368 | K111/223348 | succeeded |
| cg169-rvp65-d2048-65x16gr-u512-a | eval15 | R20 | U | D21 | d2048 | ctx65k | F408 | K111/223348 | succeeded |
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
| cg169-s16-d2048-16x1-u128-a | eval8 | R20 | M | D35 | d2048 | ctx16k | F19 | K94/220916 | succeeded |
| cg169-s16-d2048-16x1-u256-a | eval8 | R20 | M | D35 | d2048 | ctx16k | F19 | K94/221044 | succeeded |
| cg169-s16-d2048-16x1-u32-a | eval8 | R20 | M | D35 | d2048 | ctx16k | F19 | K94/220820 | succeeded |
| cg169-s16-d2048-16x1-u8-a | eval8 | R20 | M | D35 | d2048 | ctx16k | F19 | K94/220796 | succeeded |
| cg169-s16-d2048-16x16-u128-a | eval8 | R20 | M | D35 | d2048 | ctx16k | F19 | K96/220916 | succeeded |
| cg169-s16-d2048-16x16-u256-a | eval8 | R20 | M | D35 | d2048 | ctx16k | F19 | K96/221044 | succeeded |
| cg169-s16-d2048-16x16-u32-a | eval8 | R20 | M | D35 | d2048 | ctx16k | F19 | K96/220820 | succeeded |
| cg169-s16-d2048-16x16-u8-a | eval8 | R20 | M | D35 | d2048 | ctx16k | F19 | K96/220796 | succeeded |
| cg169-s16-d2048-16x4-u2048-a | eval8 | R20 | M | D35 | d2048 | ctx16k | F19 | K97/222836 | succeeded |
| cg169-s16-d2048-16x4-u256-a | eval8 | R20 | M | D35 | d2048 | ctx16k | F19 | K97/221044 | succeeded |
| cg169-s16-d2048-16x4-u32-a | eval8 | R20 | M | D35 | d2048 | ctx16k | F19 | K97/220820 | succeeded |
| cg169-s16-d2048-4q148-a | eval8 | R20 | M | D35 | d2048 | ctx4k | F21 | – | succeeded |
| cg169-s16-d512-16x1-u128-a | eval8 | R40 | M | D35 | d512 | ctx16k | F19 | K119/4058 | succeeded |
| cg169-s16-d512-16x1-u256-a | eval8 | R40 | M | D35 | d512 | ctx16k | F19 | K119/4186 | succeeded |
| cg169-s16-d512-16x1-u32-a | eval8 | R40 | M | D35 | d512 | ctx16k | F19 | K119/3962 | succeeded |
| cg169-s16-d512-16x1-u8-a | eval8 | R40 | M | D35 | d512 | ctx16k | F19 | K119/3938 | succeeded |
| cg169-s16-d512-16x16-u128-a | eval8 | R40 | M | D35 | d512 | ctx16k | F19 | K122/4058 | succeeded |
| cg169-s16-d512-16x16-u256-a | eval8 | R40 | M | D35 | d512 | ctx16k | F19 | K122/4186 | succeeded |
| cg169-s16-d512-16x16-u32-a | eval8 | R40 | M | D35 | d512 | ctx16k | F19 | K122/3962 | succeeded |
| cg169-s16-d512-16x16-u8-a | eval8 | R40 | M | D35 | d512 | ctx16k | F19 | K122/3938 | succeeded |
| cg169-s16-d512-4q148-a | eval8 | R32 | M | D35 | d512 | ctx4k | F21 | – | succeeded |
| cg169-s16-d768-16x1-u128-a | eval8 | R40 | M | D35 | d768 | ctx16k | F19 | K143/11548 | succeeded |
| cg169-s16-d768-16x1-u256-a | eval8 | R40 | M | D35 | d768 | ctx16k | F19 | K143/11676 | succeeded |
| cg169-s16-d768-16x1-u32-a | eval8 | R40 | M | D35 | d768 | ctx16k | F19 | K143/11452 | succeeded |
| cg169-s16-d768-16x1-u8-a | eval8 | R40 | M | D35 | d768 | ctx16k | F19 | K143/11428 | succeeded |
| cg169-s16-d768-16x16-u128-a | eval8 | R40 | M | D35 | d768 | ctx16k | F19 | K144/11548 | succeeded |
| cg169-s16-d768-16x16-u256-a | eval8 | R40 | M | D35 | d768 | ctx16k | F19 | K144/11676 | succeeded |
| cg169-s16-d768-16x16-u32-a | eval8 | R40 | M | D35 | d768 | ctx16k | F19 | K144/11452 | succeeded |
| cg169-s16-d768-16x16-u8-a | eval8 | R40 | M | D35 | d768 | ctx16k | F19 | K144/11428 | succeeded |
| cg169-s16-d768-4q148-a | eval8 | R32 | M | D35 | d768 | ctx4k | F21 | – | succeeded |
| cg169-s16-q08-a | eval8 | R41 | M | D36 | 0.8B | qwen | F19 | – | succeeded |
| cg169-s16-q2b-a | eval8 | R41 | M | D36 | 2B | qwen | F19 | – | succeeded |
| cg169-s65-d1024-65x16gr-u1024-a | eval11 | R40 | M | D37 | d1024 | ctx65k | F363 | K21/40536 | succeeded |
| cg169-s65-d1024-65x16gr-u256-a | eval11 | R40 | M | D37 | d1024 | ctx65k | F363 | K21/39768 | succeeded |
| cg169-s65-d1024-65x16gsr-u1024-a | eval11 | R40 | M | D37 | d1024 | ctx65k | F363 | K20/40536 | succeeded |
| cg169-s65-d1024-65x16gsr-u1429-a | eval11 | R40 | M | D37 | d1024 | ctx65k | F363 | K33/40941 | succeeded |
| cg169-s65-d1024-65x4-u1024-a | eval11 | R40 | M | D37 | d1024 | ctx65k | F24 | K51/40536 | succeeded |
| cg169-s65-d1024-65x4-u256-a | eval11 | R40 | M | D37 | d1024 | ctx65k | F24 | K51/39768 | succeeded |
| cg169-s65-d1024-65x4gr-u256-a | eval11 | R40 | M | D37 | d1024 | ctx65k | F363 | K52/39768 | succeeded |
| cg169-s65-d1024-65x4s-u1024-a | eval11 | R40 | M | D37 | d1024 | ctx65k | F24 | K49/40536 | succeeded |
| cg169-s65-d1024-65x4s-u1429-a | eval11 | R40 | M | D37 | d1024 | ctx65k | F24 | K56/40941 | succeeded |
| cg169-s65-d1536-16-a | eval11 | R32 | M | D37 | d1536 | ctx16k | F24 | – | succeeded |
| cg169-s65-d1536-16f16384a200-a | eval11 | R32 | M | D37 | d1536 | ctx16k | F66 | – | succeeded |
| cg169-s65-d1536-65-a | eval11 | R32 | M | D37 | d1536 | ctx65k | F24 | – | succeeded |
| cg169-s65-d2048-16x4-u2048-a0-a | eval11 | R20 | M | D37 | d2048 | ctx16k | F24 | K97/222836 | succeeded |
| cg169-s65-d2048-16x4-u2048-a20-a | eval11 | R20 | M | D37 | d2048 | ctx16k | F66 | K97/222836 | succeeded |
| cg169-s65-d2048-65x16gr-u1024-a | eval11 | R20 | M | D37 | d2048 | ctx65k | F363 | K107/223860 | succeeded |
| cg169-s65-d2048-65x16gr-u2048-a | eval11 | R20 | M | D37 | d2048 | ctx65k | F363 | K107/224884 | succeeded |
| cg169-s65-d2048-65x16gr-u512-a | eval11 | R20 | M | D37 | d2048 | ctx65k | F363 | K111/223348 | succeeded |
| cg169-s65-d2048-65x4-u128-a | eval11 | R20 | M | D37 | d2048 | ctx65k | F24 | K116/222964 | succeeded |
| cg169-s65-d2048-65x4-u512-a | eval11 | R20 | M | D37 | d2048 | ctx65k | F24 | K116/223348 | succeeded |
| cg169-s65-d768-65x4-u128-a | eval11 | R40 | M | D37 | d768 | ctx65k | F24 | K202/14897 | succeeded |
| cg169-s65-d768-65x4e-u128-a | eval11 | R40 | M | D37 | d768 | ctx65k | F363 | K203/14897 | succeeded |
| cg169-s65-d768-65x4g-u128-a | eval11 | R40 | M | D37 | d768 | ctx65k | F335 | K204/14897 | succeeded |
| cg169-s65-d768-65x4gr-u128-a | eval11 | R40 | M | D37 | d768 | ctx65k | F363 | K204/14897 | succeeded |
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
| cg169-sp4crossbooks65-d2048-65x16gr-u2048-a | eval11 | R20 | M | D31 | d2048 | ctx65k | F362 | K107/224884 | succeeded |
| cg169-sp4crossbooks65-d2048-65x4-u512-a | eval11 | R20 | M | D31 | d2048 | ctx65k | F23 | K116/223348 | succeeded |
| cg169-sp4crossbooks65-q2b-a | eval11 | R41 | M | D32 | 2B | qwen | F23 | – | succeeded |
| cg169-sp4project65-d2048-65x16gr-u2048-a | eval11 | R20 | M | D33 | d2048 | ctx65k | F364 | K107/224884 | succeeded |
| cg169-sp4project65-d2048-65x4-u512-a | eval11 | R20 | M | D33 | d2048 | ctx65k | F25 | K116/223348 | succeeded |
| cg169-sp4project65-q2b-a | eval11 | R41 | M | D34 | 2B | qwen | F25 | – | succeeded |
| cg169-t16-d1024-16x16-u256-a | eval10 | R40 | M | D01 | d1024 | ctx16k | F664 | K02/30808 | succeeded |
| cg169-t16-d2048-16x1-u256-a | eval10 | R20 | M | D01 | d2048 | ctx16k | F663 | K94/221044 | succeeded |
| cg169-t16-d512-16x16-u256-a | eval10 | R40 | M | D01 | d512 | ctx16k | F663 | K122/4186 | succeeded |
| cg169-t16-q2b-a | eval10 | R41 | M | D01 | 2B | qwen | F663 | – | succeeded |
| cg169-t16-q35-a | eval10 | R16 | M | D01 | 35B-A3B | qwen | F11 | – | succeeded |
| cg169-th65-d1024-65x16gr-u1024-a | eval11 | R40 | M | D14 | d1024 | ctx65k | F370 | K21/40536 | succeeded |
| cg169-th65-d1024-65x16gsr-u1024-a | eval11 | R40 | M | D14 | d1024 | ctx65k | F370 | K20/40536 | succeeded |
| cg169-th65-d1024-65x4-u1024-a | eval11 | R40 | M | D14 | d1024 | ctx65k | F435 | K51/40536 | succeeded |
| cg169-th65-d1024-65x4s-u1024-a | eval11 | R40 | M | D14 | d1024 | ctx65k | F435 | K49/40536 | succeeded |
| cg169-x64crossbooks262-d1536-262x16chunkmean-u64-a | train72 | R35 | TM | D08 | d1536 | ctx262k | F609 | K66/92495 | succeeded |
| cg169-x64crossbooks262-d1536-262x16dirmean-u64-a | train72 | R35 | TM | D08 | d1536 | ctx262k | F609 | K71/92495 | succeeded |
| cg169-x64crossbooks262-d1536-262x16transfer-u64-cut-g50-a | train72 | R18 | HT | D08 | d1536 | ctx262k | F596 | K71/92495 | succeeded |
| cg169-x64crossbooks262-d1536-65matchedmean-u64-a | train72 | R35 | TM | D08 | d1536 | ctx262k | F630 | K76/92595 | succeeded |
| cg169-x64crossbooks262-d2048-65dir-a | train72 | R18 | M | D08 | d2048 | ctx262k | F330 | K108/224884 | succeeded |
| cg169-x64crossbooks262-q2b-a | train72 | R37 | M | D09 | 2B | qwen | F430 | – | succeeded |
| cg169-x64project262-d1536-262x16chunkmean-u64-a | train72 | R35 | TM | D23 | d1536 | ctx262k | F611 | K66/92495 | succeeded |
| cg169-x64project262-d1536-262x16dirmean-u64-a | train72 | R35 | TM | D23 | d1536 | ctx262k | F611 | K71/92495 | succeeded |
| cg169-x64project262-d1536-262x16transfer-u64-cut-g50-a | train72 | R18 | HT | D23 | d1536 | ctx262k | F598 | K71/92495 | succeeded |
| cg169-x64project262-d1536-65matchedmean-u64-a | train72 | R35 | TM | D23 | d1536 | ctx262k | F632 | K76/92595 | succeeded |
| cg169-x64project262-d2048-65dir-a | train72 | R18 | M | D23 | d2048 | ctx262k | F332 | K108/224884 | succeeded |
| cg169-x64project262-q2b-a | train72 | R37 | M | D24 | 2B | qwen | F464 | – | succeeded |
