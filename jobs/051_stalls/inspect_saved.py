"""Retrospective development panels. Never pass truth to a decision."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json

from receiver import OUT, power, radio, scl
from challenge import screen


def panels():
    rows = defaultdict(list)
    for stem in ["curve-extra", "fresh-extra", "fixed-extra", "information"]:
        with (power.OUT/f"check-{stem}.jsonl").open() as stream:
            for r in map(json.loads, stream):
                if r["arm"] == "unaware.matched+cascade":
                    rows[r["bank_seed"]].append(r)
    return rows


def batch(item):
    seed, rows = item
    m = power.geometry(seed, "unaware")
    results = []
    for row in rows:
        obs, labels = radio.transmit(m, 0, row["seed"], row["k"], row["db"]/100)
        action = Counter(dict(row["action"]))
        assert radio.score(labels, action) == row["final"]
        data, excess = screen(obs, action)
        truth = Counter(labels)
        for element in data:
            word = element.pop("word")
            element["hit"] = truth[word] > 0
            truth[word] -= 1
        results.append(dict(seed=row["seed"], db=row["db"], k=row["k"], excess=excess, scores=data, **row["final"]))
    return results


if __name__ == "__main__":
    with (OUT/"scores.jsonl").open("x") as f, ProcessPoolExecutor(2, initializer=scl.install) as pool:
        for result in pool.map(batch, panels().items()):
            for r in result:
                print(json.dumps(r, allow_nan=False), file=f, flush=True)
