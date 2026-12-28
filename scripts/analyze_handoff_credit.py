"""Post-hoc diagnostics for the local APEX stage 7/8 records. Run from repo root
with python -m scripts.analyze_handoff_credit. Use only trusted project snapshots.
No AirSim, network, or checkpoint writes.
"""

import csv
import json
from pathlib import Path

import numpy as np
import torch

from uav_search import mediation_grpo as mg
from uav_search.mediation_audit import interval


def rank_diagnostic(path):
    with path.open() as f:
        pairs = [r for r in csv.DictReader(f) if r["valid"] == "True"]
    result = {}
    for role in ("sender", "receiver"):
        scores = np.array([float(r[role + "_score"]) for r in pairs])
        effect = np.array([float(r[role + "_effect"]) for r in pairs])
        keys = {
            "high": -scores,
            "low": scores,
            "map_shift": -np.abs([float(r["delta"]) for r in pairs]),
        }
        result[role] = {"total": len(pairs), "nonzero": int(np.count_nonzero(effect))}
        for name, key in keys.items():
            indices = np.argsort(key, kind="stable")[:10]
            result[role][name] = {
                "positive": int(sum(effect[indices] > 0)),
                "negative": int(sum(effect[indices] < 0)),
            }
    return result


@torch.no_grad()
def evaluate(actor, group):
    ps, pr = mg.distributions(actor, group)
    y = group["y"].T
    values = pr @ y
    hidden = actor(group["states"]["hidden"])[group["r"]].softmax(-1) @ y
    return {
        "inward": float(values[0, 0]),
        "outward": float(values[1, 0]),
        "contrast": float(values[0, 0] - values[1, 0]),
        "hidden": float(hidden[0]),
        "joint": float(ps @ values[:, 0]),
        "joint_repeat": float(ps @ values[:, 1]),
        "p_inward": float(ps[0]),
        "greedy": float(y[pr[ps.argmax()].argmax(), 0]),
    }


def run():
    torch.set_num_threads(2)
    root = Path("outputs/grpo_stage8")
    manifest = mg.read(root / "frozen.json")
    spec, rows = mg.protocol(root)
    train, test = [], []
    for layout in rows:
        folder = root / layout["id"]
        t = mg.table(folder, spec)
        if layout["phase"] == "train":
            scores = mg.read(folder / "teacher.json")
            t["teacher"] = torch.tensor(
                [
                    [
                        [
                            scores[f"{i}-{j}-{role}"]["score"]
                            for role in ("scout", "recipient")
                        ]
                        for j in range(4)
                    ]
                    for i in range(2)
                ]
            )
            train.append(t)
        else:
            test.append(t)
    assert len(train) == 16 and len(test) == 24
    assert [t["layout"]["sender"] for t in test] == ["A", "B"] * 12
    scores = torch.stack([t["teacher"] for t in train])
    variants = {
        "original": scores,
        "constant": scores.mean((0, 1, 2)).expand_as(scores),
        "ones": torch.ones_like(scores),
        "team": torch.zeros_like(scores),
    }
    results = {}
    for name, variant in variants.items():
        groups = [dict(t, teacher=v) for t, v in zip(train, variant, strict=True)]
        runs = []
        for seed in spec["seeds"]:
            actor, parent = mg.load_parent(spec, seed)
            assert parent == manifest["policies"][str(seed)]["parent"]
            mg.train(actor, groups)
            if name == "original":
                frozen = mg.load_frozen(root, spec, seed)
                assert all(
                    torch.equal(v, frozen.state_dict()[k])
                    for k, v in actor.state_dict().items()
                )
            runs.append([evaluate(actor.eval(), t) for t in test])
        results[name] = {
            k: np.array([[t[k] for t in run] for run in runs]) for k in runs[0][0]
        }
    output = {
        "stage7": rank_diagnostic(root.parent / "grpo_stage7/pairs.csv"),
        "role_means": scores.mean((0, 1, 2)).tolist(),
        "seeds": spec["seeds"],
        "layouts": [t["layout"]["id"] for t in test],
        "summary": {},
        "differences": {},
    }
    for name, metrics in results.items():
        output["summary"][name] = {k: float(v.mean()) for k, v in metrics.items()}
        if name != "original":
            diffs = {}
            for key in ("joint", "joint_repeat", "contrast", "greedy"):
                delta = results["original"][key] - metrics[key]
                diffs[key] = dict(
                    interval(delta.mean(0), spec["resamples"]),
                    by_seed=delta.mean(1).tolist(),
                    by_layout=delta.mean(0).tolist(),
                )
            output["differences"]["original_minus_" + name] = diffs
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    run()
