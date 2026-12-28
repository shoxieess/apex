"""Mask target or context voxels in trusted local stage 8 snapshots without retraining."""

import json
from pathlib import Path

import numpy as np
import torch

from uav_search import mediation_grpo as mg
from uav_search.handoff_table import DirectionalGRPO, Flight, deliver, scenario
from uav_search.mediation_audit import interval


def split_views(view, label):
    ids, labels = view[4:]
    target = np.isin(
        ids,
        [k for k in np.unique(ids) if k >= 0 and labels[k].lower() == label.lower()],
    )
    context = (ids >= 0) & ~target
    assert np.array_equal(target | context, ids >= 0)
    for key, mask in [("target", target), ("context", context)]:
        yield key, (*view[:4], np.where(mask, ids, -1), labels)


@torch.no_grad()
def evaluate(folder, spec, actors):
    t = mg.table(folder, spec)
    saved = torch.load(folder / "views.pt", weights_only=False)
    row = t["layout"]
    task, opts, record = scenario(dict(spec, train=row["seats"]), "train")
    flight = Flight(
        task, opts, None, DirectionalGRPO(task, 0, 0.05), record["object_position"]
    )
    flight.ep_id, flight.sample_seed, flight.greedy = row["id"], row["seed"], True
    values = {}
    try:
        for arm in mg.ARMS:
            states = {"full": t["states"][arm], "empty": t["states"]["hidden"]}
            view = saved["sources"][arm]["view"]
            for name, subset in split_views(view, task.detector_labels[0]):
                state, _ = deliver(flight, saved["fork"], subset, row["receiver"])
                if not np.any(subset[4] >= 0):
                    assert torch.equal(state, states["empty"])
                if np.array_equal(subset[4], view[4]):
                    assert torch.equal(state, states["full"])
                for sl in (slice(50, 150), slice(200, 309)):
                    assert torch.equal(state[:, sl], states["empty"][:, sl])
                states[name] = state
            values[arm] = {}
            for name, state in states.items():
                p = (
                    torch.stack([a(state)[t["r"]].softmax(-1) for a in actors])
                    .double()
                    .mean(0)
                )
                values[arm][name] = (t["y"].double() @ p).numpy()
    finally:
        flight.platform.close()
    result = {}
    for key in ("full", "empty", "target", "context"):
        result[key] = values["inward"][key] - values["outward"][key]
        result["inward_" + key] = values["inward"][key]
    result["context_without_target"] = result["inward_context"] - result["inward_empty"]
    result["context_with_target"] = result["inward_full"] - result["inward_target"]
    result["context_gap"] = (
        result["context_without_target"] - result["context_with_target"]
    )
    result["interaction"] = (
        result["full"] - result["target"] - result["context"] + result["empty"]
    )
    result["target_marginal"] = result["full"] - result["context"]
    result["context_marginal"] = result["full"] - result["target"]
    return result


def run():
    torch.set_num_threads(2)
    root = Path("outputs/grpo_stage8")
    spec, rows = mg.protocol(root)
    actors = [mg.load_frozen(root, spec, seed) for seed in spec["seeds"]]
    tests = [r for r in rows if r["phase"] == "test"]
    assert [t["sender"] for t in tests] == ["A", "B"] * 12
    values = [evaluate(root / r["id"], spec, actors) for r in tests]
    result = {"layouts": [r["id"] for r in tests]}
    for i, name in enumerate(("first", "repeat")):
        result[name] = {}
        for key in values[0]:
            data = [v[key][i] for v in values]
            result[name][key] = dict(interval(data, spec["resamples"]), by_layout=data)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    run()
