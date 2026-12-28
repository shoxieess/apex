"""Post-hoc heading baseline. Fit only on the training split, without teacher or maps."""

import json
from pathlib import Path

import numpy as np

from uav_search.train_fleet import TURNS


def direction(row, action):
    yaw = row["seats"]["AB".index(row["receiver"])][2]
    return round((yaw + TURNS[action]) / 90) % 4


def run():
    root = Path("outputs/grpo_stage8")
    rows = json.loads((root / "protocol.json").read_text())["layouts"]
    counts = {r: np.zeros((4, 2), dtype=int) for r in "AB"}
    for row in rows:
        if row["phase"] != "train":
            continue
        outcomes = json.loads((root / row["id"] / "flight.json").read_text())[
            "outcomes"
        ][0]
        for action in range(4):
            counts[row["receiver"]][direction(row, action)] += [
                int(outcomes[str(action)]["success"]),
                1,
            ]
    policy = {}
    for r, c in counts.items():
        assert np.all(c[:, 1] == 8)
        policy[r] = int(np.argmax(c[:, 0] / c[:, 1]))
    choices = {}
    for row in rows:
        if row["phase"] == "test":
            choices[row["id"]] = next(
                a for a in range(4) if direction(row, a) == policy[row["receiver"]]
            )
    results = []
    for name, action in choices.items():
        outcomes = json.loads((root / name / "flight.json").read_text())["outcomes"]
        results.append(
            [
                [
                    int(rep[str(action)]["success"]),
                    int(any(s["success"] for s in rep.values())),
                ]
                for rep in outcomes
            ]
        )
    assert len(results) == 24
    print(
        json.dumps(
            {
                "train_success_trials_by_quadrant": {
                    r: c.tolist() for r, c in counts.items()
                },
                "heading_degrees": {r: code * 90 for r, code in policy.items()},
                "test_choices": choices,
                "rounds_baseline_and_oracle": np.sum(results, axis=0).tolist(),
                "layouts": len(results),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    run()
