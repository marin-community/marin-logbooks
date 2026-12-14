# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audit complete rolling attempts and emit aggregates only. See notebook.md for the exact source and inputs."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from statistics import mean

import yaml

SAMPLES = 8
HISTORICAL_SCREEN = dict(goedel=6, if_calendar=5, ifeval=5, polaris=7, reasoning_gym=5, stem_mcqa_rima=4)
SINGLE = dict(if_calendar=6, ifeval=6, polaris=9, reasoning_gym=6, stem_mcqa_rima=5)
MIXED = dict(calibforge=7, if_calendar=5, ifeval=5, polaris=7, reasoning_gym=5, stem_mcqa_rima=3)


def read(path: Path):
    with path.open() as f:
        return json.load(f)


def quantile(counts: Counter, p: float) -> int | None:
    """Nearest rank without expanding token counts into individual rows."""
    if not counts.total():
        return None
    rank = math.ceil(counts.total() * p)
    for value, count in sorted(counts.items()):
        rank -= count
        if rank <= 0:
            return value
    raise ValueError("Invalid histogram")


def pct(values):
    counts = Counter(values)
    return {f"p{p}": quantile(counts, p / 100) for p in (50, 95, 99)}


def fraction(n, d):
    return n / d if d else None


def length_bin(length):
    if length <= 1024:
        return "1-1024" if length else "0"
    return "1025-8192" if length <= 8192 else "8193+"


@dataclass
class Lease:
    family: str
    version: int
    issued: float
    predicted: int
    commit: float | None = None
    commit_version: int | None = None
    buffer_at_commit: int | None = None
    uid: str | None = None
    positions: int = 0
    timing: list | None = None
    facts: dict | None = None
    outcomes: list | None = None
    accepted: int | None = None
    disposition: str | None = None
    left: float | None = None
    retry: bool = False
    regenerated: "Lease | None" = None
    age_at_rejection: int | None = None
    age_for_open_slot: int | None = None

    @property
    def result(self):
        if self.disposition:
            return self.disposition
        return "active" if self.commit is None else "ready"


def audit_events(snapshots: list, quotas: dict, window: int, limit: int):
    """Reconstruct lease lifetimes. The initial step-one publish represents the starting weights."""
    leases = {}
    pending = Counter()
    pending_max = Counter()
    high_water = 0
    published = {}
    training = defaultdict(dict)
    previous = {}
    admitted = Counter()
    # After train-i is recorded, receivers already serve i+1. The buffer's publish
    # event can wait until the end of an evaluation, many minutes later.
    serving = 1
    for snapshot in snapshots:
        for kind, time, version, *args in snapshot["events"]:
            if kind == "published":
                assert version == len(published) + 1
                published[version] = time
                continue
            assert version == len(published)
            key, *args = args
            if kind == "lease":
                family, target = args
                assert key not in leases and 0 <= target - version < window
                leases[key] = Lease(family, version, time, target)
                pending[family] += 1
                pending_max[family] = max(pending_max[family], pending[family])
                high_water = max(high_water, pending.total())
                assert pending[family] <= quotas[family] * window
                continue
            group = leases[key]
            if kind == "commit":
                assert group.commit is None
                group.uid, group.positions, group.timing, *details, group.facts = args
                if details:
                    (group.outcomes,) = details
                    assert len(group.outcomes) == SAMPLES and all(len(r) == 4 for r in group.outcomes)
                group.commit = time
                group.buffer_at_commit = version
                assert serving <= version + 1
                group.commit_version = max(serving, version)
                # A stale UID returns to the front of its own family's queue. Cross-check against the
                # trainer's exhausted-retry count. Count only retries that eventually committed.
                earlier = previous.get(group.uid)
                group.retry = earlier is not None and earlier.result == "stale" and not earlier.retry
                if group.retry:
                    assert earlier.family == group.family
                    earlier.regenerated = group
                previous[group.uid] = group
                assert len(group.timing) == SAMPLES
                if group.facts:
                    assert all(len(v) == SAMPLES for v in group.facts.values())
            elif kind == "accept":
                assert group.accepted is None and group.commit is not None
                (group.accepted,) = args
                assert 0 <= group.accepted - group.version <= limit
                admitted[group.family, group.accepted] += 1
                assert admitted[group.family, group.accepted] <= quotas[group.family]
            elif kind == "dispose":
                assert group.disposition is None and group.commit is not None
                group.disposition, target = args
                group.left = time
                pending[group.family] -= 1
                if group.result == "consumed":
                    assert group.accepted == target == version
                    assert group.uid not in training[target]
                    training[target][group.uid] = group
                else:
                    assert group.accepted is None
                    if group.result == "stale":
                        # The rejection logs the first open batch across families. Reconstruct
                        # the first batch with space for this family at that point in time.
                        assert target in (version, version + 1)
                        while admitted[group.family, target] == quotas[group.family]:
                            target += 1
                        group.age_at_rejection = version - group.version
                        group.age_for_open_slot = target - group.version
                        assert group.age_for_open_slot > limit
            else:
                raise ValueError(f"Unknown event {kind}")
        if isinstance(snapshot.get("rows"), list):
            serving = len(published) + 1
        assert {k for k, g in leases.items() if g.result == "active"} == set(snapshot["active"])
        assert {k for k, g in leases.items() if g.result == "ready"} == set(snapshot["ready"])
    for groups in training.values():
        assert Counter(g.family for g in groups.values()) == quotas
    return leases, training, published, dict(outstanding_max=high_water, family_max=dict(pending_max))


def expiry_window(leases, limit, target):
    """Locate expired attempts in the observed queue. Admitting one could move all later openings."""
    summary = defaultdict(Counter)
    for g in leases.values():
        if g.result != "stale":
            continue
        age = g.age_for_open_slot
        assert age > limit and 0 <= g.age_at_rejection <= age
        status = "within_run" if g.version + age <= target else "beyond_run"
        # A larger limit could only use this opening if it covered that age at this fixed queue state.
        for key in ("all", g.family):
            counts = summary[status + "/" + key]
            counts["attempts"] += 1
            counts["within_limit_at_rejection"] += g.age_at_rejection <= limit
            counts["second_expiry"] += g.retry
            counts["retry_consumed"] += g.regenerated is not None and g.regenerated.result == "consumed"
            if not g.facts:
                continue
            counts["known"] += 1
            eligible = [i for i, n in enumerate(g.facts["loss"]) if n > 0 and g.facts["graded"][i]]
            varies = len({g.facts["reward"][i] for i in eligible}) > 1
            if varies and age <= 2 * limit:
                counts["varying_rewards_within_double_limit"] += 1
                counts["eligible_tokens_within_those_attempts"] += sum(g.facts["loss"][i] for i in eligible)
    return dict(sorted(summary.items()))


def retry_accounting(snapshots, leases, steps):
    """The loader reports exhausted retries on admission. The buffer can still hold more dispositions."""
    rejected = [
        leases[event[3]]
        for snapshot in snapshots
        for event in snapshot["events"]
        if event[0] == "dispose" and event[4] == "stale"
    ]
    last = snapshots[-1]
    queued = last["waiting_retries"]
    assert 0 <= queued <= len(rejected)
    waiting = rejected[len(rejected) - queued :]
    pending_second = sum(g.retry for g in waiting)
    reported = sum(s["exhausted"] for s in steps)
    second = sum(g.retry for g in rejected)
    assert reported + last["exhausted"] + pending_second == second
    issued_again = [g.regenerated for g in rejected if g.regenerated is not None]
    # Commit records identify the prompt. Leases alone cannot distinguish new work from retries.
    assert all(g.retry for g in issued_again)
    assert sum(g.result == "stale" for g in issued_again) == second
    first = len(rejected) - second
    return dict(
        rejected=len(rejected),
        first_expiry=first,
        second_expiry=second,
        loader_reported=int(reported),
        loader_unreported=last["exhausted"],
        pending_second=pending_second,
        retry_committed=Counter(g.result for g in issued_again),
        without_confirmed_retry=first - len(issued_again),
    )


def response_records(snapshot, groups, step):
    """Join learner rows by UID within step. Guard against reordering by cross-checking lengths and mask totals."""
    seen = Counter()
    for row in snapshot["rows"]:
        uid = row["uid"]
        lease = groups[uid]
        index = seen[uid]
        seen[uid] += 1
        facts = lease.facts
        bins = {int(age): cells for age, cells in row["bins"].items()}
        n = sum(cells[0] for cells in bins.values())
        assert n == facts["loss"][index] and row["length"] == facts["response"][index]
        ready_age = step - lease.commit_version
        assert all(0 <= ready_age <= age <= step - lease.version for age in bins)
        yield dict(
            family=lease.family,
            lease_age=step - lease.version,
            ready_age=ready_age,
            ahead_of_buffer=lease.commit_version > lease.buffer_at_commit,
            length=row["length"],
            reward=facts["reward"][index],
            nonuniform=len(set(facts["reward"])) > 1,
            attempted=facts["graded"][index],
            outcome=lease.outcomes[index] if lease.outcomes else None,
            stamps=facts["stamped"][index],
            bins=bins,
        )
    assert seen == {uid: SAMPLES for uid in groups}


def outcomes(rows):
    """The training grader counts some failed attempts as non-skipped. Check actual verdicts separately."""
    present = [r for r in rows if r is not None]
    return {
        "known": len(present),
        **{
            key: Counter(r[i] or "none" for r in present)
            for i, key in enumerate(("grade", "verifier", "stop", "exception"))
        },
    }


def delays(rows, threshold):
    """Split trained loss-token age at group commit. Every policy publication counts once per token."""
    tokens = nonzero = at_commit = ready = crossed = responses = 0
    ahead = advanced_stamp = 0
    by_status = Counter()
    by_status_nonzero = Counter()
    for row in rows:
        queued = row["ready_age"]
        has_tokens = False
        for age, cells in row["bins"].items():
            if age <= threshold:
                continue
            assert 0 <= queued <= age
            n = cells[0]
            tokens += n
            if row.get("ahead_of_buffer"):
                ahead += n
                if age == queued:
                    advanced_stamp += n
            has_tokens |= n > 0
            nonzero += cells[5]
            status = row["outcome"][0] if row.get("outcome") else "unknown"
            by_status[status] += n
            by_status_nonzero[status] += cells[5]
            at_commit += n * (age - queued)
            ready += n * queued
            if age - queued <= threshold:
                crossed += n
        responses += has_tokens
    return dict(
        tokens=tokens,
        responses=responses,
        nonzero_adv_tokens=nonzero,
        tokens_by_grade=by_status,
        nonzero_by_grade=by_status_nonzero,
        tokens_committed_after_sync_before_publish=ahead,
        tokens_stamped_with_new_weights_before_publish=advanced_stamp,
        age_at_commit_sum=at_commit,
        age_after_commit_sum=ready,
        crossed_after_commit=crossed,
    )


def training_summary(rows):
    ages = Counter()
    by_age = defaultdict(Counter)
    totals = Counter()
    for row in rows:
        for age, cells in row["bins"].items():
            values = dict(
                zip(("n", "capped", "clipped", "log_ratio", "abs_log_ratio", "nonzero_adv"), cells, strict=True)
            )
            ages[age] += values["n"]
            values["nonuniform_group_tokens"] = values["n"] if row["nonuniform"] else 0
            totals.update(values)
            by_age[age].update(values)
    n = ages.total()
    assert n == totals["n"]
    errors = [r for r in rows if r["outcome"] and r["outcome"][0] not in {"graded", "submission_failure"}]
    lengths = [r["length"] for r in rows]
    return dict(
        responses=len(rows),
        non_skipped=sum(r["attempted"] for r in rows),
        outcomes=outcomes(r["outcome"] for r in rows),
        error_rows=len(errors),
        error_positions=sum(r["length"] for r in errors),
        error_loss_tokens=sum(cells[0] for r in errors for cells in r["bins"].values()),
        reward_sum=sum(r["reward"] for r in rows),
        response_positions=sum(lengths),
        masked_positions=sum(lengths) - n,
        lengths=pct(lengths),
        lease_age=pct(r["lease_age"] for r in rows),
        loss_tokens=n,
        unstamped_loss_tokens=n - sum(r["stamps"] for r in rows),
        age={f"p{q}": quantile(ages, q / 100) for q in (50, 95, 99)},
        oldest=max(ages, default=None),
        delays={label: delays(rows, bound) for label, bound in (("all", -1), ("over8", 8), ("over16", 16))},
        fractions_above={k: fraction(sum(c for a, c in ages.items() if a > k), n) for k in (8, 16, 32)},
        cap_fraction=fraction(totals["capped"], n),
        clip_fraction=fraction(totals["clipped"], n),
        mean_log_ratio=fraction(totals["log_ratio"], n),
        mean_abs_log_ratio=fraction(totals["abs_log_ratio"], n),
        nonzero_adv_tokens=totals["nonzero_adv"],
        nonuniform_group_tokens=totals["nonuniform_group_tokens"],
        by_age=dict(sorted(by_age.items())),
    )


def group_summary(groups):
    """Separate submitted work, finished groups and groups that actually trained."""
    finished = [g for g in groups if g.commit is not None]
    used = [g for g in finished if g.result == "consumed"]
    timed = [timing for g in finished for timing in g.timing]
    times = [end - start for start, end, _ in timed]
    stages = {}
    for status in sorted({g.result for g in groups}):
        part = [g for g in groups if g.result == status]
        valid = [g for g in part if g.facts]
        stages[status] = dict(
            groups=len(part),
            positions=sum(g.positions for g in part),
            response_seconds=sum(end - start for g in part for start, end, _ in g.timing or ()),
            known_loss_groups=len(valid),
            eligible_loss_tokens=sum(sum(g.facts["loss"]) for g in valid),
            skipped=sum(not x for g in valid for x in g.facts["graded"]),
            outcomes=outcomes(r for g in part for r in g.outcomes or ()),
            nonuniform_rewards=sum(len(set(g.facts["reward"])) > 1 for g in valid),
            nonuniform_group_tokens=sum(sum(g.facts["loss"]) for g in valid if len(set(g.facts["reward"])) > 1),
            committed_retries=sum(g.retry for g in part),
            internal_retries=sum(r for g in part for _, _, r in g.timing or ()),
        )
        if status == "stale":
            stages[status]["expiry"] = dict(
                age_when_rejected=Counter(g.age_at_rejection for g in part),
                age_at_first_open_slot=Counter(g.age_for_open_slot for g in part),
                next_attempt=Counter(
                    g.regenerated.result if g.regenerated else "exhausted" if g.retry else "unconfirmed" for g in part
                ),
            )
    return dict(
        issued=len(groups),
        finished=len(finished),
        lengths=pct(length for g in finished if g.facts for length in g.facts["response"]),
        issue_to_commit_s=pct(g.commit - g.issued for g in finished),
        response_s=pct(times),
        response_spread_s=pct(max(t[1] for t in g.timing) - min(t[1] for t in g.timing) for g in finished),
        commit_to_use_s=pct(g.left - g.commit for g in used),
        advanced=sum(g.accepted < g.predicted for g in used),
        delayed=sum(g.accepted > g.predicted for g in used),
        statuses=stages,
    )


def response_time(leases, start, end, size):
    """Bound response-slot occupancy. Includes grading, backoff and engine queues, excludes time before a slot opens.

    Group refill can hold a slot beyond the end of its response. Count this tail separately. Incomplete
    groups have no response timestamps. In the upper bound every slot could be busy from issue to cutoff.
    """
    assert end > start

    def duration(a, b):
        return max(0, min(b, end) - max(a, start))

    active = uncertainty = after = 0.0
    for g in leases.values():
        if g.timing is None:
            uncertainty += SAMPLES * duration(g.issued, end)
            continue
        for begin, finish, _ in g.timing:
            active += duration(begin, finish)
            after += duration(finish, g.commit)
    total = (end - start) * size
    return dict(
        available_slot_seconds=total,
        observed_response_seconds=active,
        upper_bound_unobserved_seconds=uncertainty,
        finished_to_commit_seconds=after,
        occupancy_lower=active / total,
        occupancy_upper=min(1, (active + uncertainty) / total),
    )


def stratify(leases, rows):
    """Length strata use the longest row in a group for drops, each separate row for consumed tokens."""
    groups = defaultdict(list)
    training = defaultdict(list)
    for g in leases.values():
        length = length_bin(max(g.facts["response"])) if g.facts else "unknown"
        for key in ("all", g.family, "all/" + length, g.family + "/" + length):
            groups[key].append(g)
    for r in rows:
        length = length_bin(r["length"])
        for key in ("all", r["family"], "all/" + length, r["family"] + "/" + length):
            training[key].append(r)
    return {
        key: dict(groups=group_summary(part), trained=training_summary(training[key]))
        for key, part in sorted(groups.items())
    }


def publication(stats, step, receivers):
    prefix = "timing/expert_block_sync/"
    assert stats[prefix + "verified_version"] == step
    assert stats[prefix + "verified_receivers"] == receivers
    assert stats[prefix + "verified_trainers"] == 64
    return int(stats[prefix + "verified_receivers"])


def check_age_counts(stats, rows):
    """Match exact token stamps to the learner's independently aggregated staleness buckets."""
    buckets = Counter()
    for row in rows:
        for age, cells in row["bins"].items():
            label = str(age) if age < 4 else "4-7" if age < 8 else "8+"
            buckets[label] += cells[0]
    for label in ("0", "1", "2", "3", "4-7", "8+"):
        key = f"policy/mismatch/staleness{label}/"
        assert buckets[label] == stats.get(key + "selected_tokens", 0) == stats.get(key + "finite_tokens", 0)


def check_corrections(stats, rows):
    """Reconcile sampled actions only. Centering also uses unchosen candidates and the remaining mass."""
    n = stats["policy/trained_tokens"]
    for i, metric in [(1, "policy/correction/truncated_fraction"), (2, "policy/ppo_clip_ratio")]:
        observed = sum(cells[i] for row in rows for cells in row["bins"].values())
        assert observed == round(n * stats[metric]), (metric, observed, n * stats[metric])


def update(step, metrics, rows, receivers, group_map, published):
    stats = metrics["metrics"]
    n = sum(cell[0] for r in rows for cell in r["bins"].values())
    assert n > 0 and n == stats["policy/trained_tokens"] == stats["async/performance/consumed_loss_tokens"]
    assert stats["policy/step"] == step == stats["trainer/global_step"]
    assert stats["policy/policy_update_steps"] == stats["policy/router_replay/hit_fraction"] == 1
    assert stats["policy/skipped_steps"] == stats["policy/dropped"] == 0
    assert all(math.isfinite(stats[k]) for k in ("policy/loss", "policy/raw_grad_norm"))
    evaluation = stats["timing/step_wall/evaluation"]
    assert 0 <= stats.get("timing/eval_drain", 0) <= evaluation + 0.01
    assert 0 <= evaluation < stats["timing/step"]
    oldest = max(a for row in rows for a in row["bins"])
    assert oldest == stats["rollout/token_age_max"]
    check_age_counts(stats, rows)
    check_corrections(stats, rows)
    end = max(group.commit for group in group_map.values())
    last = max(group_map.values(), key=lambda group: group.commit).family if end > published else None
    lag = {
        family: max(0, max(g.commit for g in group_map.values() if g.family == family) - published)
        for family in {g.family for g in group_map.values()}
    }
    return dict(
        step=step,
        tokens=n,
        oldest=oldest,
        verified_ranks=publication(stats, step, receivers),
        nonzero_adv=sum(cell[5] for r in rows for cell in r["bins"].values()),
        total=stats["timing/step"],
        evaluation=evaluation,
        evaluation_timer=stats.get("timing/eval", 0),
        checkpoint=stats["timing/step_wall/checkpoint_work"],
        drain=stats.get("timing/eval_drain", 0),
        seconds=stats["timing/step"] - evaluation,
        wait=stats["timing/wait_for_generation_buffer"],
        train=stats["timing/train_critic_and_policy"],
        sync=stats["timing/sync_weights"],
        verify=stats["timing/verify_seconds"],
        install=stats["timing/expert_block_sync/install_seconds"],
        compile=stats.get("policy/compile_seconds"),
        grade_counts={k.split("/")[-1]: int(v) for k, v in stats.items() if k.startswith("generate/outcome/")},
        outcomes=outcomes(r["outcome"] for r in rows),
        gradient=stats["policy/raw_grad_norm"],
        loss=stats["policy/loss"],
        reward=stats.get("reward/avg_raw_reward"),
        last_family=last,
        family_wait=lag,
        exhausted=stats.get("async/stale_retries_exhausted", 0),
        memory={k: v for k, v in stats.items() if k.startswith("policy/") and "peak" in k},
        scored_fraction=stats.get("reward/verifier_score_coverage"),
        running=stats.get("vllm/median_running_reqs"),
        waiting=stats.get("vllm/median_waiting_reqs"),
    )


def final_gap(waits):
    """Time between the last two families' final consumed commits, measured from publication."""
    gaps = Counter()
    for lags in waits:
        (_, previous), (name, last) = sorted(lags.items(), key=lambda kv: kv[1])[-2:]
        if last > previous:
            gaps[name] += last - previous
    return gaps


def throughput(steps):
    if not steps:
        return None

    def total(key):
        return sum(s[key] for s in steps)

    t = total("seconds")
    n = total("tokens")
    return dict(
        steps=len(steps),
        tokens=n,
        training_wall_s=t,
        tokens_s=n / t,
        tokens_s_with_drain=n / (t + total("drain")),
        tokens_s_with_eval=n / total("total"),
        checkpoint_s=total("checkpoint"),
        nonzero_adv_tokens_s=total("nonzero_adv") / t,
        wait_s=total("wait"),
        wait_fraction=total("wait") / t,
        learner_s=total("train"),
        sync_s=total("sync"),
        verify_s=total("verify"),
        install_s=total("install"),
        evaluation_s=total("evaluation"),
        drain_s=total("drain"),
        exhausted=total("exhausted"),
        last_family=Counter(s["last_family"] or "ready" for s in steps),
        final_commit_gap_s=final_gap(s["family_wait"] for s in steps),
        family_wait_s={f: sum(s["family_wait"][f] for s in steps) for f in sorted(steps[0]["family_wait"])},
        mean_running=mean([s["running"] for s in steps]) if all(s["running"] is not None for s in steps) else None,
    )


def measure(trace: Path, launch: Path, *, partial=False, through=None):
    config = yaml.safe_load(launch.read_bytes())["config"]
    trainer = config["skyrl"]["trainer"]
    buf = trainer["rollout_buffer"]
    batch = trainer["train_batch_size"]
    target = trainer["max_steps"]
    quotas = buf["groups_per_family"]
    limit = buf["max_staleness_steps"]
    expected = MIXED if "calibforge" in quotas else SINGLE
    if "screen-" in config["run"]["id"] and "goedel" in quotas:
        expected = HISTORICAL_SCREEN
    assert quotas == {k: v * (batch // 32) for k, v in expected.items()}
    assert config["run"]["seed"] == 20261020
    assert batch in (32, 128) and batch == trainer["policy_mini_batch_size"]
    assert buf["batch_policy"] == "rolling" and buf["max_stale_retries"] == 1
    assert buf["dispatch_batches"] == 8 and buf["max_in_flight"] == 4 * batch
    generator = config["skyrl"]["generator"]
    engines = generator["num_inference_engines"]
    assert engines == {32: 8, 128: 36}[batch] and generator["n_samples_per_prompt"] == SAMPLES
    assert generator["inference_engine_data_parallel_size"] == 16
    assert not generator.get("speculative_decoding")
    assert config["iris"]["allocation"]["num_nodes"] * 4 == 64 + 16 * engines

    paths = sorted(trace.glob("train-*.json"), key=lambda p: int(p.stem.split("-")[1]))
    if partial:
        paths = [p for p in paths if (trace / ("metrics-" + p.name)).is_file()]
    if through is not None:
        assert partial and 1 <= through <= len(paths)
        paths = paths[:through]
    assert paths and (len(paths) == target or partial)
    snapshots = []
    trains = {}
    files = []
    drains = {}
    for i, path in enumerate(paths, 1):
        assert path.stem == f"train-{i}"
        trains[i] = read(path)
        snapshots.append(trains[i])
        files.append(path)
        drain = trace / f"drain-{i}.json"
        if drain.is_file():
            snapshot = read(drain)
            drains[i] = snapshot["rows"]["end"] - snapshot["rows"]["start"]
            snapshots.append(snapshot)
            files.append(drain)
    if not partial:
        files.append(trace / "closed.json")
        snapshots.append(read(files[-1]))
    assert all(x["at"] <= y["at"] for x, y in pairwise(snapshots))
    leases, groups, published, capacity = audit_events(snapshots, quotas, buf["dispatch_batches"], limit)
    assert len(groups) == len(trains) == len(published)
    steps = []
    rows = []
    times = []
    for step, train in trains.items():
        file = trace / f"metrics-train-{step}.json"
        files.append(file)
        metrics = read(file)
        part = list(response_records(train, groups[step], step))
        record = update(step, metrics, part, engines * 16, groups[step], published[step])
        record.update(active=len(train["active"]), ready=len(train["ready"]), drain_check=drains.get(step))
        times.append(metrics["at"])
        steps.append(record)
        rows.extend(part)
    last = snapshots[-1]
    phases = {"all": throughput(steps), "warm": throughput(steps[1:])}
    if len(steps) >= 8:
        phases["early"] = throughput(steps[1:8])
        phases["late"] = throughput(steps[8:])
    summary = stratify(leases, rows)
    assert summary["all"]["trained"]["loss_tokens"] == phases["all"]["tokens"]
    return dict(
        run=config["run"]["id"],
        attempt=config["run"]["attempt_id"],
        partial=partial,
        launch_sha256=hashlib.sha256(launch.read_bytes()).hexdigest(),
        input_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)},
        settings=dict(
            prompts=batch,
            responses=SAMPLES,
            quota=quotas,
            engines=engines,
            seed=config["run"]["seed"],
            refill=buf["refill"],
            limit=limit,
            top_k=generator["sampling_params"]["logprobs"],
            max_active=4 * batch * SAMPLES,
            dispatch_batches=buf["dispatch_batches"],
        ),
        phases=phases,
        warm_response_slots=(
            response_time(leases, published[2], trains[len(steps)]["at"], 4 * batch * SAMPLES)
            if len(steps) > 1
            else None
        ),
        steps=steps,
        strata=summary,
        clock=dict(
            first_publish=published[1],
            training_end=times[-1],
            last_snapshot=last["at"],
            warm_elapsed_s=times[-1] - times[0],
            warm_elapsed_without_eval_s=times[-1] - times[0] - sum(s["evaluation"] for s in steps[1:]),
            last_update_tail_s=last["at"] - trains[len(steps)]["at"],
        ),
        **capacity,
        retries=retry_accounting(snapshots, leases, steps),
        expiry_window=expiry_window(leases, limit, target),
        tail=dict(
            active=len(last["active"]),
            ready=len(last["ready"]),
            waiting_retries=last["waiting_retries"],
            live=last["live"],
            remaining_exhausted=last["exhausted"],
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("launch", type=Path)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--through", type=int)
    args = parser.parse_args()
    print(
        json.dumps(
            measure(args.trace, args.launch, partial=args.partial or args.through is not None, through=args.through),
            allow_nan=False,
            sort_keys=True,
            indent=2,
        )
    )
