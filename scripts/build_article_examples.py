"""Export the offline examples for the homepage using the same code as the Space.

Run from main with the release constraints and export extra installed.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/assets/article"
sys.path.insert(0, str(ROOT / "examples/huggingface_space"))
import trace_demo

from trace_tasks import score_trace_response


def save(name, value):
    (OUT / name).write_text(
        json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def catalog_index():
    registry = json.loads(
        (ROOT / "docs/task_catalog/catalog.v1.json").read_text(encoding="utf-8")
    )
    return {
        r["task_id"]: [r["answer_type"], r["reasoning_operations"]]
        for r in registry["tasks"]
    }


def generate():
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = catalog_index()
    catalog = trace_demo.build_catalog()
    assert set(tasks) == set(catalog.task_ids) and len(tasks) == 1000
    save("catalog.json", tasks)
    picks = [p.task_id for p in trace_demo.load_presets()] + [
        "task_geometry__graph_paper__polygon_perimeter_value",
        "task_graph__metro__station_membership_count",
        "task_graph__node_link__named_node_degree_value",
    ]
    examples = []
    for task in picks:
        for seed in (42, 44):
            print(task, seed, flush=True)
            result = trace_demo.generate_demo(task, seed, catalog=catalog)
            key = task[5:] + "-" + str(seed)
            for suffix, image in (
                ("", result.original_image),
                ("-overlay", result.annotation_overlay),
            ):
                image.save(OUT / (key + suffix + ".webp"), lossless=True)
            answer = result.ground_truth["answer_gt"]
            receipt = score_trace_response(
                response=json.dumps({"answer": answer["value"]}),
                **result.ground_truth,
                reward_contract=result.reward_contract,
                trace_reward_mode="answer",
            )
            assert receipt["overall"] == 1
            save(
                key + ".json",
                {
                    "trace": result.public_trace["execution_trace"],
                    "witness": result.public_trace.get("witness_symbolic"),
                    "annotation": result.ground_truth["annotation_gt"],
                    "contract": result.reward_contract,
                    "reward": receipt["overall"],
                },
            )
            examples.append(
                {"task": task, "seed": seed, "prompt": result.prompt, "answer": answer}
            )
    save("examples.json", examples)


if __name__ == "__main__":
    generate()
