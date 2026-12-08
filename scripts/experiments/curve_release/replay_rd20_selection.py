"""Replay first-round RD20 selection using the released m-v6 scores and the frozen RD20 pool.

PYTHONPATH=src python scripts/experiments/curve_release/replay_rd20_selection.py RELEASE_DIR OUTPUT_DIR
The release directory contains independent-protocol.zip and independent-evidence.zip.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from replay_selectors import INDEX, LOCK, ROOT, admission_order, checked


ROUNDS = ("round1", "round2", "round3")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(rows):
    return (json.dumps(rows, indent=2) + "\n").encode()


def frozen_ids(protocol, spec):
    """Regenerate the original pool and draw, checking both against pre-existing locks."""
    def manifest(name):
        data = protocol.read(f"locked/{name}.jsonl")
        if digest(data) != spec["source_sha256"][name]:
            raise ValueError(f"Source manifest changed: {name}")
        return map(json.loads, data.splitlines())

    seen_pixels = set()
    blocked_ids = set()
    for name in ("mv6_train", "mv6_val", "confirmation", "general_validation"):
        for row in manifest(name):
            seen_pixels.add(row.get("expected_pixel_sha256", row.get("pixel_sha256")))
            blocked_ids.add(row["sample_id"])
    allowed = {}
    for name in ROUNDS:
        for row in manifest(name):
            key, pixel = row["sample_id"], row["expected_pixel_sha256"]
            if key not in blocked_ids and key not in allowed and pixel not in seen_pixels:
                allowed[key] = row
                seen_pixels.add(pixel)
    by_period = defaultdict(list)
    for key in sorted(allowed):
        by_period[allowed[key]["stratum"].split("_")[0]].append(key)
    rng = np.random.default_rng(spec["pool_seed"])
    ids = sorted(key for group, n in spec["pool"].items()
                 for key in rng.choice(by_period[group], n, replace=False).tolist())
    manifest_bytes = b"".join((json.dumps(allowed[k], separators=(",", ":")) + "\n").encode() for k in ids)
    first = spec["rounds"][0]
    random_ids = sorted(np.random.default_rng(first["seed"]).choice(ids, first["selected"], replace=False).tolist())
    if digest(manifest_bytes) != spec["pool_sha256"] or digest(json_bytes(random_ids)) != first["selected_sha256"]:
        raise ValueError("RD20 candidate pool or original random draw differs from its lock")
    return np.array(ids), random_ids


def replay(releases, output):
    spec = json.loads((INDEX / "rd20-pool-lock.json").read_text())
    study = json.loads((LOCK / "experiment.json").read_text())
    if spec["parent_sha256"] != study["parent_sha256"] or spec["new_per_round"] != study["budget"]:
        raise ValueError("Starting checkpoint or review budget differs")
    budget = study["budget"]
    gates = study["policy"]["environment_iou_gates"]
    cuts = np.array([gates[name] for name in ("0+1", "2", "3+4", "OOD")])
    with checked(releases, "independent-protocol.zip", "independent") as protocol:
        pool, random_ids = frozen_ids(protocol, spec)
    score_sets, id_sets, threshold_sets = [], [], []
    output.mkdir(parents=True, exist_ok=True)
    with checked(releases, "independent-evidence.zip", "independent") as evidence:
        for group in ROUNDS:
            prefix = f"{group}/selection"
            with np.load(BytesIO(evidence.read(f"{prefix}/scores.npz"))) as saved:
                ids, scores, thresholds = saved["ids"], saved["GP"], cuts[saved["group"]]
            original, _, _ = admission_order(ids, scores, thresholds, budget)
            if original.tolist() != json.loads(evidence.read(f"{prefix}/GP.json"))["ids"]:
                raise ValueError(f"Could not reproduce original GP selection for {group}")
            mask = np.isin(ids, pool)
            id_sets.append(ids[mask])
            score_sets.append(scores[mask])
            threshold_sets.append(thresholds[mask])
        ids = np.concatenate(id_sets)
        np.testing.assert_array_equal(np.sort(ids), pool)
        selected, eligible, backfilled = admission_order(ids, np.concatenate(score_sets),
                                                         np.concatenate(threshold_sets), budget)
        selections = {"GP": selected.tolist(), "Random": random_ids}
        for method, members in selections.items():
            if len(set(members)) != budget:
                raise ValueError(f"Unexpected review budget: {method}")
            (output / f"{method}-selected.json").write_bytes(json_bytes(members))

        # Join corrected candidate targets only after writing both review lists.
        critical = {}
        for group in ROUNDS:
            with np.load(BytesIO(evidence.read(f"{group}/selection/corrected_targets.npz"))) as labels:
                mask = np.isin(labels["ids"], pool)
                critical.update(zip(labels["ids"][mask].tolist(), labels["critical"][mask].tolist()))
        if set(critical) != set(pool):
            raise ValueError("Corrected labels do not cover the frozen pool")
    total = sum(critical.values())
    results = {}
    for method, members in selections.items():
        found = sum(critical[key] for key in members)
        results[method] = dict(reviewed=budget, errors_found=found, precision=found/budget,
                               recall=found/total, selection_sha256=digest(json_bytes(members)))
    with (ROOT / "sites/curve/dist/results/rd20-rounds.csv").open() as fp:
        rd = next(r for r in csv.DictReader(fp) if r["round"] == "1")
    if (len(pool), total, results["Random"]["errors_found"]) != tuple(int(rd[k]) for k in ("available", "pool_errors", "errors_found")):
        raise ValueError("Random control differs from the published RD20 audit")
    report = dict(scope="Retrospective first-round selection, before retraining; locked m-v6 GP policy",
                  parent_sha256=spec["parent_sha256"], pool_sha256=spec["pool_sha256"], candidates=len(pool),
                  source_frames=spec["pool_by_source"], dayparts=spec["pool"], important_error_frames=total,
                  gp_gate_eligible=eligible, gp_backfilled=backfilled, methods=results)
    (output / "rd20-selection-replay.json").write_bytes(json_bytes(report))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    replay(args.release_dir, args.output_dir)
