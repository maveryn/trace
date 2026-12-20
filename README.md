<h1 align="center">
  <img src="docs/assets/brand/trace-mark.svg" alt="" width="63" height="63"><img src="docs/assets/brand/trace-wordmark.svg" alt="Trace" width="233" height="64">
</h1>

<div align="center">
  <p><strong>A Taxonomy-Guided Environment for Multidomain Visual Reasoning</strong></p>
</div>

<p align="center">
  <a href="https://maveryn.github.io/trace/"><img alt="Project Page" src="docs/assets/badges/project.svg"></a>
  <a href="https://arxiv.org/abs/2607.19790"><img alt="Paper" src="docs/assets/badges/paper.svg"></a>
  <a href="https://huggingface.co/spaces/maveryn/trace"><img alt="Live Demo" src="docs/assets/badges/demo.svg"></a>
  <a href="https://huggingface.co/datasets/maveryn/trace"><img alt="Dataset" src="docs/assets/badges/dataset.svg"></a>
  <a href="https://huggingface.co/collections/maveryn/trace-6a604291b4be4ed6399b9f24"><img alt="Hugging Face Collection" src="docs/assets/badges/collection.svg"></a>
</p>

Trace is a taxonomy-guided environment for generating visual reasoning tasks
with verifiable answers. It comprises **1,000 task programs** across **277 scene
grammars** and **11 visual domains**. Each instance includes a rendered image,
a question, a ground-truth answer, visual annotations, and a replayable
execution trace.

Reinforcement learning with verifiable rewards (RLVR) on **64,000 Trace instances**
improves the macro-average across 24 external benchmarks by **3.51 percentage
points** for Qwen2.5-VL-3B and **4.06 points** for Qwen2.5-VL-7B.

[![Examples from all 11 visual domains](docs/assets/paper-domain-montage/trace-paper-domain-montage.png)](https://maveryn.github.io/trace/#try-trace)

## Try Trace

- [Inspect a generated puzzle](https://maveryn.github.io/trace/#try-trace) and reveal its answer, annotation and reward.
- [Browse all 1,000 tasks](https://maveryn.github.io/trace/#catalog) by domain, operation or answer type.
- [Generate a new example](https://huggingface.co/spaces/maveryn/trace) with a custom seed, or [open the notebook](https://colab.research.google.com/github/maveryn/trace/blob/main/examples/notebooks/trace_quickstart.ipynb).

## Installation

```bash
git clone https://github.com/maveryn/trace.git
cd trace
python -m pip install -e .
```

See the [installation guide](docs/QUICKSTART.md#install) for pinned dependencies and optional export support.

## Generate

```python
from trace_tasks import generate_task

sample = generate_task(
    "task_geometry__graph_paper__polygon_area_value",
    seed=42,
    max_attempts=100,
)
sample.image.save("trace-example.png")
print(sample.prompt)
print(sample.answer_gt.to_dict())
print(sample.annotation_gt.to_dict())
```

<details>
<summary>Match the public demo version</summary>

Install the revision used by the [hosted demo](https://huggingface.co/spaces/maveryn/trace)
in a clean environment. [Preview the interface](docs/assets/examples/trace-space-quickstart.png).

```bash
python -m pip install \
  "trace-tasks @ git+https://github.com/maveryn/trace.git@bb7fdd1fc8a0f8a2e3db7efe910a14e81d58feb7"
```

</details>

## How Trace Works

A task program runs on the scene state that produces the image. For the
polygon example, the program computes the area from the vertices and records
their image coordinates as the annotation.

[Generation pipeline](docs/assets/paper-instance-pipeline/trace-instance-pipeline.png) · [Verifier API](docs/VERIFIERS.md) · [Dataset export](docs/QUICKSTART.md#export-jsonl-for-rlvr)

## External Benchmark Transfer

Each of the 24 benchmarks contributes equally. RLVR improved the mean score on
21 benchmarks at 3B and all 24 at 7B.

| Model | Base (%) | After RLVR (%) | Paired gain (pp) |
| --- | ---: | ---: | ---: |
| Qwen2.5-VL-3B | 39.34 ± 0.63 | 42.85 ± 0.39 | +3.51 ± 0.25 |
| Qwen2.5-VL-7B | 47.93 ± 0.30 | 51.99 ± 0.17 | +4.06 ± 0.41 |

Values show the mean ± sample standard deviation across decoding seeds 42, 43
and 44. We pair base and trained scores by benchmark and seed before computing
the gain in percentage points.

[Compare all 24 benchmarks](https://maveryn.github.io/trace/#external-benchmark-transfer) by model, category and decoding seed, or [download the scores](docs/assets/article/results.json).

## Released models

| Released checkpoint | Base model |
| --- | --- |
| [TRACE Qwen2.5-VL-3B](https://huggingface.co/maveryn/trace-qwen2.5-vl-3b) | [`Qwen2.5-VL-3B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) |
| [TRACE Qwen2.5-VL-7B](https://huggingface.co/maveryn/trace-qwen2.5-vl-7b) | [`Qwen2.5-VL-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) |

<details>
<summary>Run the 3B checkpoint on a validation image</summary>

```python
from transformers import pipeline

model_id = "maveryn/trace-qwen2.5-vl-3b"
image_url = "https://raw.githubusercontent.com/maveryn/trace/main/docs/assets/examples/trace-match3-validation-example.png"
generate = pipeline(
    "image-text-to-text",
    model=model_id,
    device_map="auto",
    dtype="auto",
)
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "url": image_url},
            {
                "type": "text",
                "text": (
                    "This board shows a match-3 jewel grid with row and column "
                    "numbers and colored gems. Count the blue [#2D75E6] gems "
                    "in row 1.\n"
                    'Answer format: set "answer" to the exact count as an integer.\n'
                    'Example JSON:\n{"answer":4}'
                ),
            },
        ],
    }
]
result = generate(text=messages, max_new_tokens=128, return_full_text=False)
print(result[0]["generated_text"])
```

</details>

## Documentation and reproduction

| Goal | Start here |
| --- | --- |
| Generate, validate and export data | [Quickstart](https://maveryn.github.io/trace/QUICKSTART/) · [Python examples](examples/) |
| Train models and reproduce the paper | [Reproduction guide](docs/research/REPRODUCING_RESULTS.md) · [Training code](https://github.com/maveryn/trace/tree/rlvr/rlvr) |
| Inspect raw evaluation records | [Evaluation archive](https://huggingface.co/datasets/maveryn/trace-eval-runs) |
| Extend Trace | [Developer guide](docs/DEVELOPMENT.md) · [Development branch](https://github.com/maveryn/trace/tree/dev) |

## Contributing and licensing

See [CONTRIBUTING.md](CONTRIBUTING.md), [issues](https://github.com/maveryn/trace/issues)
and [discussions](https://github.com/maveryn/trace/discussions).

The [code](LICENSE) uses Apache 2.0 and the [dataset](https://huggingface.co/datasets/maveryn/trace)
uses CC BY 4.0. See [third-party notices](THIRD_PARTY_NOTICES.md) and [model and evaluation terms](docs/research/README.md#licensing).

## Citation

If you use Trace in your research, please cite the paper.

```bibtex
@article{alam2026trace,
  title = {Trace: A Taxonomy-Guided Environment for Multidomain Visual Reasoning},
  author = {Alam, Md Tanvirul},
  journal = {arXiv preprint arXiv:2607.19790},
  year = {2026},
  url = {https://arxiv.org/abs/2607.19790}
}
```

[Paper on arXiv](https://arxiv.org/abs/2607.19790) · [Citation metadata](CITATION.cff)
