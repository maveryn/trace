"""Build the small static figures, offline, with the export extra installed.

Pass a staging directory containing the two trace_eval JSON files from the pinned
rlvr revision, the dataset-v1 validation parquet as val.parquet, and the seed 42
validation parts from the evaluation archive named MODEL-KIND.parquet where KIND
is responses, extractions or scores. No external benchmark items are exported.
"""

import hashlib
import io
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

OUT = Path(__file__).resolve().parents[1] / "docs/assets/article"
REVISIONS = {
    "rlvr": "6e8685a138be8669757d01a517451055758b2971",
    "trace": "4e5b54361360296a855542b40cfd8b7f81b355fe",
    "trace-eval-runs": "cf0d14aed86db2661d397ce8b68b36171873478d",
}
MODELS = {
    "qwen2.5-vl-3b-base": "3B Base",
    "trace-qwen2.5-vl-3b": "3B TRACE",
    "qwen2.5-vl-7b-base": "7B Base",
    "trace-qwen2.5-vl-7b": "7B TRACE",
    "vero-qwen2.5-vl-7b": "7B VERO",
    "game-rl-qwen2.5-vl-7b": "7B Game-RL",
    "sphinx-qwen2.5-vl-7b": "7B Sphinx",
    "pcgrpo-qwen2.5-vl-7b": "7B PCGRPO",
}


def transfer(root):
    suite = json.loads((root / "suite.v1.json").read_text())["benchmarks"]
    scores = json.loads((root / "results.json").read_text())["scores"]
    assert len(suite) == 24
    rows = {
        (r["model_id"], r["benchmark_id"], r["seed"]): r["score"]
        for r in scores["benchmark_scores"]
    }
    benchmarks = [
        {
            "name": b["display"],
            "group": b["category"],
            "scores": {
                label: [rows[model, b["key"], seed] for seed in (42, 43, 44)]
                for model, label in MODELS.items()
            },
        }
        for b in suite
    ]
    for summary in scores["overall_summaries"]:
        label = MODELS[summary["model_id"]]
        means = [
            statistics.mean(b["scores"][label][i] for b in benchmarks) for i in range(3)
        ]
        assert abs(statistics.mean(means) - summary["mean"]) < 1e-9
        assert abs(statistics.stdev(means) - summary["stddev"]) < 1e-9
    return benchmarks


def predictions(root, model, items):
    parts = {}
    for kind in ("responses", "extractions", "scores"):
        table = pq.read_table(root / f"{model}-{kind}.parquet")
        rows = [r for r in table.to_pylist() if r.get("score_scope", "row") == "row"]
        parts[kind] = {r["source_index"]: r for r in rows}
        assert len(rows) == len(items) and parts[kind].keys() == items.keys()
    outputs = {}
    for key, item in items.items():
        r, e, s = (part[key] for part in parts.values())
        for field in ("response_id", "response_sha256", "prompt_sha256", "sample_id"):
            assert r[field] == e[field] == s[field]
        assert r["model_id"] == e["model_id"] == s["model_id"] == model
        assert r["seed"] == e["seed"] == s["seed"] == 42
        assert r["ordered_media_sha256"] == [
            hashlib.sha256(item["images"][0]["bytes"]).hexdigest()
        ]
        assert s["score_value"] in (0, 1) and not s["excluded"]
        outputs[key] = {
            "text": r["response_text"],
            "answer": json.loads(e["extraction_value_json"] or "null"),
            "correct": bool(s["score_value"]),
            "prompt": r["prompt_sha256"],
        }
    return outputs


def validation(root):
    items = {
        r["instance_id"]: r for r in pq.read_table(root / "val.parquet").to_pylist()
    }
    assert len(items) == 2000
    result = {}
    for size, expected in [("3B", (489, 821)), ("7B", (685, 1031))]:
        base, trained = [
            predictions(root, name, items)
            for name, label in MODELS.items()
            if label in (size + " Base", size + " TRACE")
        ]
        assert (
            tuple(sum(r["correct"] for r in run.values()) for run in (base, trained))
            == expected
        )
        counts = Counter()
        examples = []
        for key, row in items.items():
            assert base[key].pop("prompt") == trained[key].pop("prompt")
            outcome = ("both", "gain", "loss", "neither")[
                2 * (not trained[key]["correct"]) + (not base[key]["correct"])
            ]
            counts[outcome] += 1
            pair = base[key], trained[key]
            # Select short, complete examples in release order. Keep all rows in the totals.
            selected = [x for x in examples if x["outcome"] == outcome]
            if (
                len(selected) >= 4
                or any(x["domain"] == row["domain"] for x in selected)
                or any(
                    p["answer"] is None or not p["text"] or len(p["text"]) > 600
                    for p in pair
                )
                or len(row["prompt_answer"]) > 450
                or json.loads(row["answer_gt"])["type"] not in ("integer", "string")
            ):
                continue
            name = key.split(":")[1][:16] + ".webp"
            Image.open(io.BytesIO(row["images"][0]["bytes"])).save(
                OUT / name, lossless=True
            )
            examples.append(
                {
                    "outcome": outcome,
                    "image": name,
                    "domain": row["domain"],
                    "task": row["task"],
                    "instance": key,
                    "prompt": row["prompt_answer"].removeprefix("<image>"),
                    "target": json.loads(row["answer_gt"])["value"],
                    "base": base[key],
                    "trained": trained[key],
                }
            )
        assert len(examples) == 16
        print(size, counts)
        result[size] = {"counts": counts, "examples": examples}
    return result


if __name__ == "__main__":
    source = Path(sys.argv[1])
    OUT.mkdir(parents=True, exist_ok=True)
    data = {
        "revisions": REVISIONS,
        "benchmarks": transfer(source),
        "validation": validation(source),
    }
    (OUT / "results.json").write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        + "\n",
        encoding="utf-8",
    )
