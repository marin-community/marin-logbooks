# Which GPUs should train Mochi, and which should generate its next batch?

[Logbooks #174](https://github.com/marin-community/marin-logbooks/issues/174) · [Experiment sequence](geometry-experiments.md) · [CPU reproduction](probes/README.md#placement-packing-and-publication)

A smaller serving engine looked like a clear win. With 128 requests **per engine**, [one eight-GPU engine delivered 59% more output per GPU-hour](https://github.com/marin-community/marin-logbooks/blob/ac42632e71e492fca07fd00e02a0c1b8f4c2e21c/logbooks/140-mochi-levanter/notebook.md#L1132-L1160) than a 16-GPU engine. Then Marin gave both configurations **16 GB200s and 192 clients in total**. [One 16-GPU engine finished in 680 seconds and two eight-GPU engines took 758](https://github.com/marin-community/marin-logbooks/blob/ac42632e71e492fca07fd00e02a0c1b8f4c2e21c/logbooks/140-mochi-levanter/notebook.md#L2310-L2354).

The second comparison covered the same 547 requests and 2,907,552 verified actions through the final response. Memory targets differed (0.90 versus 0.97), and the common busy interval fell short of the planned minimum. Keep the 16-GPU engine as the control for this traffic. The result leaves open what happens at other loads or with real tool pauses.

**Should we shift 64 of the existing 640 GPUs from serving to training?** [Big Mochi](https://github.com/marin-community/marin/issues/12798) used 64 learner GPUs to update weights and 576 inference GPUs to generate experience. At fixed cost, moving 64 GPUs to training removes four of 36 serving engines. The remaining 32 would need to deliver **12.5% more each** to sustain the same supply, assuming equal demand and linear scaling. The effect on update time depends on how much training overlaps with generation.

An update needs 128 groups of eight responses, with fixed quotas across nine task families. At [checkpoint 190](https://github.com/marin-community/marin/issues/12798#issuecomment-7836185209) there were 668 saved groups with payloads, yet only seven ready for 16 required SWE-rebench coding slots. At [updates 191–199](https://github.com/marin-community/marin/issues/12798#issuecomment-7840228820) training occupied 44.1% of the clock and weight sync 1.4%. Ask which change brings forward the last required group and the next verified update. A controller can change the order or number of requests. It cannot decide which model fits or which ranks have to communicate.

## Four choices behind one GPU count

Here *geometry* describes how we divide the learner and inference engines across GPUs and move weights between them. Keep the following quantities independent.

1. **Learner lanes.** One lane processes one packed sequence per pass. Context parallelism (CP) splits its tokens. Expert parallelism (EP) sends tokens to the ranks that compute their selected experts. In [Levanter’s Hero model](https://github.com/marin-community/marin/blob/3e96f12aa9ef043191a67baa3f514c9143df6941/experiments/grug/moe_hero_ep/model.py#L97-L115), the number of lanes is replicas × data × EP. The routed weights are split EP × CP ways. Dense weights can use the data axis as well.
2. **Serving engines.** Each replica can serve independent sessions. In [this vLLM path](https://github.com/marin-community/marin/blob/3e96f12aa9ef043191a67baa3f514c9143df6941/lib/skyrlrecipe/src/skyrlrecipe/locality.py#L60-L85), one 16-GPU engine uses the same 16 ranks for data-parallel attention and expert sharding. Tensor and pipeline parallelism are both one. Multiplying 16 by 16 would count the GPUs twice.
3. **Placement.** An NVLink domain is a set of GPUs with fast local communication. [Marin can count on 16 four-GPU hosts](https://github.com/marin-community/marin/blob/3e96f12aa9ef043191a67baa3f514c9143df6941/lib/iris/src/iris/cluster/platforms/k8s/coreweave_topology.py#L29-L50) in a physical 72-GPU rack. Name the operations allowed to cross domains.
4. **Publication.** After an update, more than one rank can hold the same values. Elect a source for each slice and verify that every engine installed the same version before serving it.

The [production record](https://github.com/marin-community/marin/issues/12798), [archived main](https://github.com/marin-community/marin/blob/3e96f12aa9ef043191a67baa3f514c9143df6941/lib/marin/src/marin/rl/skyrl.py#L1031-L1054) and [Levanter integration draft](https://github.com/marin-community/marin/pull/13627) are different evidence. The Marin CPU runs below use main at `3e96f12`. Code changes refer to that tree and draft `4204fa9`. Verify the final production revision before replay.

## Two ways to spend 128 learner GPUs

The [draft](https://github.com/marin-community/marin/blob/4204fa9ad59c228ef764cc1636bd2b91cf0a8593/experiments/post_training/mochi_levanter/initialization.py#L60-L79) fixes one replica and CP16 and derives EP from GPU count. The [Hero validation](https://github.com/marin-community/marin/blob/3e96f12aa9ef043191a67baa3f514c9143df6941/experiments/grug/moe_hero_ep/hero_recipe.py#L101-L139) and [Mochi dimensions](https://github.com/marin-community/marin/blob/3e96f12aa9ef043191a67baa3f514c9143df6941/experiments/grug/moe_hero_ep/heuristic.py#L85-L118) give these candidate shapes at data and model axes of one.

| Learner layout | Lanes | Shards per expert bank | Experts per shard per layer | What crosses domains |
|---|---:|---:|---:|---|
| 64 GPUs, EP4 × CP16 | 4 | 64 | 6 | Learner fits in one domain |
| 128 GPUs, EP8 × CP16 | 8 | 128 | 3 | Expert exchange if CP stays local |
| 128 GPUs, two copies of EP4 × CP16 | 8 | 64 per copy | 6 | Gradients between copies |
| 256 GPUs, EP16 × CP16 | 16 | 256 | Invalid | 384 experts do not divide into 256 shards |

The middle pair keeps lane count and CP constant. The single bank saves weight memory per learner GPU. The replicated bank can keep repeated expert exchanges local, at the cost of storing two copies and synchronizing gradients. Both must produce **one global update**. Replication cannot help a model whose minimum training state already exceeds one domain. At 256 GPUs, screen two 128-way banks or four 64-way banks before considering a different sharding scheme.

The [CPU placement probe](https://github.com/marin-community/marin-logbooks/blob/3f54d6808c75ac8ca03914902daf2d3d9b605817/logbooks/174-prime-rl/probes/geometry.py) reproduced a second limit. The current NVLink planner accepted one 64-GPU policy and rejected 128 and 256. Passing several 64-GPU claims to the lower-level packer fit all three allocations in ten domains at 640 total GPUs. This checks arithmetic. The current [Ray setup](https://github.com/marin-community/marin/blob/3e96f12aa9ef043191a67baa3f514c9143df6941/vendor/skyrl/skyrl-train/skyrl_train/entrypoints/main_base.py#L463-L482) repeats one selector across every policy bundle.

## Which rank should send each expert?

[Marin’s schedule builder](https://github.com/marin-community/marin/blob/3e96f12aa9ef043191a67baa3f514c9143df6941/vendor/skyrl/skyrl-train/skyrl_train/weight_sync/expert_block/schedule.py#L121-L204) accepts unequal learner and serving widths. It chooses among duplicate sources using pipeline stage and the destination expert block. In [this synthetic inventory](https://github.com/marin-community/marin-logbooks/blob/3f54d6808c75ac8ca03914902daf2d3d9b605817/logbooks/174-prime-rl/probes/README.md#placement-packing-and-publication), each of a learner rank’s six experts belongs to the same block of 24 at serving width 16. With one pipeline stage the same copy wins for every layer of that block.

| Learner and source rule | Serving fleet | Ranks sending experts | Most GiB assigned to one sender | Most groups per receiver |
|---|---|---:|---:|---:|
| 128 shards, one owner | 32 × 16 | 128 | 7.59 | 9 |
| Two 64-way copies, default election | 32 × 16 | 64 | 15.19 | 5 |
| Same copies, alternate by layer | 32 × 16 | 128 | 7.59 | 9 |
| Four 64-way copies, default election | 24 × 16 | 64 | 15.19 | 5 |
| Same copies, rotate by layer | 24 × 16 | 256 | 3.80 | 17 |

Each receiver got a plan for the correct 60.75 GiB of routed weights in these plans. Rotating sources cuts the maximum assigned bytes and increases communication group membership. More groups can consume memory needed to cache attention keys and values (KV). [A separate local four-GPU test](https://github.com/marin-community/marin/issues/13233#issuecomment-7642163812) showed that communicator settings matter. It did not qualify the cross-rack path, and [that run returned to EP16](https://github.com/marin-community/marin/issues/13233#issuecomment-7642308861).

For 64 learners and 576 serving GPUs, engine width also changes the number of full copies to install.

| Engines × width | Routed GiB per receiver | GiB across destinations | Most groups per receiver |
|---|---:|---:|---:|
| 72 × 8 | 121.50 | 69,984 | 9 |
| 36 × 16 | 60.75 | 34,992 | 5 |
| 18 × 32 | 30.38 | 17,496 | 3 |
| 9 × 64 | 15.19 | 8,748 | 2 |

One BF16 bank across 48 layers contains 48 × 384 × (36 + 18) MiB = 972 GiB. Sender counts charge a broadcast once. Destination counts charge each copy. Both exclude dense tensors, verification and transport overhead. Membership includes a local receiver group. These are logical plans, with no network or memory measurement. The [draft sender](https://github.com/marin-community/marin/blob/4204fa9ad59c228ef764cc1636bd2b91cf0a8593/experiments/post_training/mochi_levanter/transfer.py#L81-L129) currently requires local inventory to match scheduled sends exactly. The multiple-copy rows exercise the scheduler alone.

## When do lanes have to wait?

[Marin’s splitter](https://github.com/marin-community/marin/blob/3e96f12aa9ef043191a67baa3f514c9143df6941/experiments/post_training/mochi_levanter/replay_online.py#L181-L218) deals complete packs across lanes in input order. On [20 synthetic cases](https://github.com/marin-community/marin-logbooks/blob/3f54d6808c75ac8ca03914902daf2d3d9b605817/logbooks/174-prime-rl/probes/geometry.py), reconstructing response slices recovered the masks, advantages, rollout log probabilities and miniature expert routes exactly. The nine-pack fixture retained 2,263,720 positions with positive mask and a total weight of 2,176,672. Fractional masks make those quantities different. This checks indexing, including hypothetical 128- and 256-GPU inputs. It does not exercise policy age, gradients or model fit.

Nine packs take **three passes with four lanes** (three empty slots), or **two passes with eight lanes** (seven empty slots). The [offloaded optimizer path](https://github.com/marin-community/marin/blob/4204fa9ad59c228ef764cc1636bd2b91cf0a8593/experiments/post_training/mochi_levanter/learner.py#L202-L271) has distinct implementations for one, two and three or more passes. Count passes, padding and compiled paths together.

[INTELLECT-4, Appendix E](https://www.primeintellect.ai/papers/intellect-4.pdf#page=40) balances estimated work summed over the update. Mochi also has within-layer synchronization. Imagine two lanes with work [8, 1] and [1, 8]. Both lanes total nine units of work. If they wait after each pass, the elapsed time in those units is 8 + 8 = 16. Reversing the second lane gives 8 + 1 = 9 without moving a single pack between lanes.

[The second CPU probe](https://github.com/marin-community/marin-logbooks/blob/c9101b587141ec780a6bd04185947f08685faaba/logbooks/174-prime-rl/probes/pass_order.py) ran [Prime’s actual partition function](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/src/prime_rl/trainer/rl/planner.py#L161-L167) on 32 equally full 262,144-token packs. For uneven document counts and eight lanes, these are the medians over 100 shuffles. Both columns divide by mean total work per lane. Lower is better.

| Order | Largest lane total | Sum of the slowest lane in each pass |
|---|---:|---:|
| Input order | 1.64 | 2.46 |
| Prime partition | 1.23 | 2.46 |
| Same partition, largest pack cost first within each lane | 1.23 | 1.33 |

Sorting reduced the second measure in all 100 shuffles for both four and eight lanes and both [document mixtures](https://github.com/marin-community/marin-logbooks/blob/c9101b587141ec780a6bd04185947f08685faaba/logbooks/174-prime-rl/probes/README.md#does-the-order-of-packs-within-a-lane-matter). It leaves the first measure unchanged by construction. Aligning all expensive packs in the same pass minimizes this sum for fixed lane assignments. For any cost threshold, the number of passes above it cannot be less than the largest count above it on any one lane. Sorting puts all such passes first and attains that bound. The 100 shuffles illustrate the size of this effect in the fixtures. The cost counts causal attention pairs within documents. This deliberately simple model omits Mochi’s local windows, expert traffic, CP imbalance and overlap. The table gives **no GPU speedup estimate**. It suggests a cheap test before changing a mesh.

[Next experiments](geometry-experiments.md) · [Original adoption criteria](experiments.md#5-will-it-fit-at-1t-or-2t)
