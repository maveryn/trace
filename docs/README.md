---
template: article.html
description: Explore visual reasoning tasks, replay their verification, and compare Qwen2.5-VL predictions before and after training on Trace.
---

<div class="intro">
<div>
<div class="label">Interactive research article</div>
<h1><em>Trace</em> <span>A Taxonomy-Guided</span> Environment for Multidomain Visual Reasoning</h1>
<a class="trace-hero__byline" href="https://maveryn.github.io/">Md Tanvirul Alam ↗</a>
<p>Can training on procedurally generated problems improve visual reasoning on external benchmarks?</p>
<a class="highlightResult" href="#external-benchmark-transfer">Across 24 benchmarks &nbsp; · &nbsp; +3.51 pp at 3B &nbsp; · &nbsp; +4.06 pp at 7B →</a>
<div class="trace-resource-links">
<a class="md-button primary" href="https://arxiv.org/abs/2607.19790">Paper</a>
<a class="md-button" href="https://github.com/maveryn/trace">Code</a>
<a class="md-button" href="https://huggingface.co/datasets/maveryn/trace">Dataset</a>
<a class="md-button" href="https://huggingface.co/spaces/maveryn/trace">Live Demo</a>
<a class="md-button" href="https://huggingface.co/collections/maveryn/trace-6a604291b4be4ed6399b9f24">Collection</a>
</div>
</div>
<figure id="metro" class="panel">
<div class="label">Figure 1 &nbsp; / &nbsp; Shortest path</div>
<h2>How many segments connect Sak to Sah on the shortest route?</h2>
<svg viewBox="0 0 480 254" role="img" aria-label="Metro network with five lines. Start at Sak on the red line and finish at Sah on the green line.">
<g class="lines">
<path stroke="#dc5149" d="M36 81H444"/>
<path stroke="#e98e2b" d="M138 24V230"/>
<path stroke="#407ed0" d="M240 24V230"/>
<path stroke="#269a62" d="M36 184H444"/>
<path stroke="#1395a0" d="M36 230L138 184L240 132L342 81L444 24"/>
</g>
<path class="solution" d="M444 81H342L240 132V184H444"/>
<g class="stops">
<circle cx="138" cy="24" r="6"/><circle cx="240" cy="24" r="6"/><circle cx="444" cy="24" r="6"/>
<circle cx="36" cy="81" r="6"/><circle cx="138" cy="81" r="9"/><circle cx="240" cy="81" r="9"/><circle cx="342" cy="81" r="9"/><circle cx="444" cy="81" r="9"/>
<circle cx="138" cy="132" r="6"/><circle cx="240" cy="132" r="9"/>
<circle cx="36" cy="184" r="6"/><circle cx="138" cy="184" r="9"/><circle cx="240" cy="184" r="9"/><circle cx="342" cy="184" r="6"/><circle cx="444" cy="184" r="9"/>
<circle cx="36" cy="230" r="6"/><circle cx="138" cy="230" r="6"/><circle cx="240" cy="230" r="6"/>
</g>
<g class="names">
<text x="151" y="29">Hay</text><text x="253" y="29">Par</text><text x="392" y="23">Ang</text>
<text x="24" y="66">Er</text><text x="152" y="65">Vay</text><text x="254" y="65">Wic</text><text x="309" y="65">Dec</text>
<text x="150" y="137">Jar</text><text x="256" y="144">Bir</text>
<text x="18" y="168">Swe</text><text x="94" y="168">Tak</text><text x="254" y="168">Ona</text><text x="325" y="168">Mox</text>
<text x="48" y="246">Jit</text><text x="151" y="236">Zub</text><text x="253" y="236">Evo</text>
<text class="terminal" x="424" y="63">Sak</text><text class="terminal" x="424" y="166">Sah</text>
</g>
</svg>
<form id="answer"><input type="number" min="0" step="1" aria-label="Number of segments" placeholder="Segments" required><button class="primary">Check</button><button type="button" id="reveal">Show route</button></form>
<figcaption id="feedback" aria-live="polite">Redrawn from the metro task, seed 42. <a href="#try-trace" id="original">View original →</a></figcaption>
</figure>
</div>
<div class="stats">
<div><b>1,000</b>Task programs</div><div><b>277</b>Scene grammars</div><div><b>11</b>Visual domains</div><div><b>64,000</b>Training instances</div>
</div>
<noscript>Enable JavaScript for interactive figures. The <a href="research/">research archive</a> and <a href="TASK_CATALOG/">full catalog</a> are available as static pages.</noscript>
<section class="introText" id="abstract">
<div>
<h2>Abstract</h2>
<p>Training a model to reason about images requires problems with reliable answers. Trace generates a scene, executes a task program on that scene and renders the image from the same underlying state. The program supplies both the correct answer and the visual evidence that supports it.</p>
<p>We train Qwen2.5-VL at two scales using reinforcement learning with verifiable rewards (RLVR) on 64,000 generated instances. Across 24 external benchmarks, the mean score increases by <strong>3.51 percentage points at 3B</strong> and <strong>4.06 points at 7B</strong>. We examine how these gains vary across benchmarks and which individual answers change on held-out Trace instances.</p>
</div>
<nav class="contents" aria-label="Contents"><div class="label">Contents</div>
<a href="#how-trace-works">01 &nbsp; Generation and verification</a>
<a href="#try-trace">02 &nbsp; Task explorer</a>
<a href="#external-benchmark-transfer">03 &nbsp; External transfer</a>
<a href="#predictions">04 &nbsp; Paired predictions</a>
<a href="#limitations">05 &nbsp; Limitations</a>
<a href="#catalog">A &nbsp;&nbsp; Browse 1,000 tasks</a>
<a href="#reproduce">B &nbsp;&nbsp; Reproduction and citation</a>
</nav>
</section>
<section id="how-trace-works">
<div class="label">01 &nbsp; / &nbsp; Method</div>
<h2>How Trace works</h2>
<p>In Figure 1, a scene grammar defines the stations and their connections. A task program finds the unique shortest path between two stations. Its length gives the answer. The ordered positions of the stations after the starting point provide a visual annotation.</p>
<p>This separation lets us ask different questions about the same kind of scene, or study a common operation across distinct representations. For example, a metro map and a node-link diagram can both support a shortest-path problem.</p>
<figure><a href="assets/paper-instance-pipeline/trace-instance-pipeline.png"><img class="pipeline" width="3200" height="760" loading="lazy" src="assets/paper-instance-pipeline/trace-instance-pipeline.png" alt="Scene state, task execution, validation and the final training record"></a>
<figcaption><b>Figure 2.</b> The generator checks the scene and task constraints before exporting an instance. The answer, annotation and verifier share the execution record. <a href="contracts/SYSTEM_ARCHITECTURE/">Architecture →</a></figcaption></figure>
</section>
<section id="try-trace">

<div class="label">02 &nbsp; / &nbsp; Task explorer</div>
<h2>What changes when we vary the task?</h2>
<p>Choose a scene, a compatible task and a seed. These 50 precomputed instances cover 25 programs across all 11 domains. Changing the program may also change the scene to satisfy its constraints. The <a href="https://huggingface.co/spaces/maveryn/trace">live generator</a> supports all 1,000 programs and custom seeds.</p>
<details class="montage"><summary>View one image from each of the 11 domains</summary>
<img class="pipeline" loading="lazy" src="assets/paper-domain-montage/trace-paper-domain-montage.png" alt="Examples from charts, games, geometry, graphs, icons, illustrations, pages, physics, puzzles, symbolic reasoning and 3D scenes."></details>
<figure class="panel">
<div id="explore" class="interactive">
<div class="controls"><label>Domain<select id="domain"></select></label><label>Scene<select id="scene"></select></label><label>Task<select id="task"></select></label><label>Seed<select id="seed"></select></label></div>
<div class="pair">
<button class="picture" aria-label="Enlarge generated image"><img id="sample" width="864" height="640" alt=""></button>
<div>
<div class="label">Generated question</div>
<p id="question"></p>
<details><summary>Full prompt</summary><pre id="prompt"></pre></details>
<div class="actions"><button class="primary" id="showAnswer" aria-expanded="false" aria-controls="truth">Reveal answer</button><button id="overlay" aria-pressed="false">Show annotation</button></div>
<div id="truth" hidden><div class="label">Verified answer</div><strong id="target"></strong><p id="contract"></p><details><summary>Execution trace and reward</summary><pre id="receipt"></pre></details></div>
<a id="taskLink">Task specification →</a>
</div>
</div>
</div>
<figcaption><b>Figure 3.</b> Inspect the generated input, then reveal its typed target or the annotation used for supervision. The displayed reward is the result of passing the reference answer to the Trace scorer. <a href="VERIFIERS/">Scoring details →</a></figcaption>
</figure>
</section>
<section id="external-benchmark-transfer">
<div class="label">03 &nbsp; / &nbsp; External transfer</div>
<h2>Where does RLVR improve performance?</h2>
<p>We compare the trained and base checkpoints on 24 external benchmarks. Each benchmark contributes equally to the overall mean. For each decoding seed, we subtract the same-scale base score from the trained score. We report the mean and sample standard deviation across seeds 42, 43 and 44.</p>
<p>The 3B model improves on 21 of 24 benchmarks. The 7B model improves on all 24. On EvoChart the paired change ranges from −1.68 points at 3B to +7.84 at 7B. Both scales gain about 11 points on WeMath.</p>
<figure class="panel">
<div id="transfer" class="interactive">
<div class="controls"><label>Scale<select id="scale"><option>3B</option><option selected>7B</option></select></label><label>Checkpoint<select id="model"></select></label><label>Benchmark group<select id="category"></select></label><label>View<select id="metric"><option value="delta">Paired change</option><option value="score">Absolute score</option></select></label></div>
<div class="stats" id="averages" aria-live="polite"></div>
<div id="legend"></div><div id="plot"></div>
</div>
<figcaption><b>Figure 4.</b> Each row summarizes three paired evaluations. Select a benchmark to inspect individual seeds. Filters recompute the mean across the selected benchmarks. The 7B comparisons include other released checkpoints whose training data and procedures differ.</figcaption>
</figure>

</section>

<section id="predictions">
<div class="label">04 &nbsp; / &nbsp; Paired predictions</div>
<h2>Which answers changed?</h2>
<p>For each task program, we hold out two new instances. On 2,000 unseen TRACE instances, accuracy improves from 24.45 to 41.05 at 3B and from 34.25 to 51.55 at 7B. This experiment reports percentages, uses one decoding seed (42) and measures performance on new instances of familiar programs.</p>
<p>At 7B, the trained model solves 526 problems that the base model misses. It also misses 180 problems the base model solves. The net difference of 346 correct answers corresponds to a gain of 17.30 percentage points.</p>
<p>Two 7B examples illustrate the difference. In the <a href="#pairs" data-outcome="gain">graduated cylinder</a> example, the base model reads 50 mL and the trained model correctly reads 55 mL. In the <a href="#pairs" data-outcome="loss">uncertainty chart</a>, the trained model counts a second overlap at China. The base model correctly counts only one, at Egypt.</p>
<figure class="panel">
<div id="pairs" class="interactive">
<div class="controls"><label>Model scale<select id="pairScale"><option>3B</option><option selected>7B</option></select></label><label>Validation example<select id="pairChoice"></select></label></div>
<div id="outcomes" role="group" aria-label="Filter by outcome"></div>
<div class="pair">
<button class="picture" aria-label="Enlarge validation image"><img id="example" width="1040" height="720" alt="" loading="lazy"></button>
<div><div class="label">Shared input</div><p id="validationQuestion"></p><details><summary>Full task prompt</summary><pre id="inputText"></pre></details><div class="label">Reference answer</div><strong id="reference"></strong><a id="pairTask">Task specification →</a></div>
</div>
<div class="pair" id="responses" aria-live="polite"></div>
<details><summary>Instance and source records</summary><p id="instance"></p>
<a href="https://huggingface.co/datasets/maveryn/trace/tree/4e5b54361360296a855542b40cfd8b7f81b355fe/data/validation">Validation split ↗</a> · <a href="https://huggingface.co/datasets/maveryn/trace-eval-runs/tree/cf0d14aed86db2661d397ce8b68b36171873478d/runs/trace-iid-validation-2000-answer-seed42-8models-v1">Archived responses, extractions and scores ↗</a></details>
</div>
<figcaption><b>Figure 5.</b> Counts cover all 2,000 paired predictions per scale. Each outcome group shows four short examples with integer or string targets and extracted answers, selected in dataset order from distinct domains. These illustrations do not estimate the prevalence of particular errors.</figcaption>
</figure>
</section>
<section id="limitations">
<div class="label">05 &nbsp; / &nbsp; Limitations</div>
<h2>Interpreting the results</h2>
<div class="pair">
<div><h3>Generalization</h3><p>Trace validation measures variation within the training taxonomy. Transfer to external benchmarks provides a separate test, but the two model scales share a base family. Performance on unfamiliar task programs or other architectures remains an open question.</p></div>
<div><h3>Measurement</h3><p>Program execution establishes the target for a generated scene. Rendering quality and prompt clarity still affect whether a reader can recover that target from the image. Response extraction can also affect measured accuracy. Variation across decoding seeds does not capture variation across independent training runs.</p></div>
</div>
</section>
<section id="catalog">
<div class="label">Appendix A &nbsp; / &nbsp; Task catalog</div>
<h2>Explore all 1,000 programs</h2>
<p>Filter the registry by domain, reasoning operation or answer type. Each task links to its specification. Programs with a preview open directly in Figure 3.</p>
<div id="registry" class="interactive">
<div class="controls"><label>Search<input id="search" type="search" placeholder="e.g. shortest path"></label><label>Domain<select id="filterDomain"></select></label><label>Operation<select id="operation"></select></label><label>Answer type<select id="schema"></select></label></div>
<div class="between"><b id="total" role="status"></b><button id="reset">Reset filters</button></div>
<div id="list"></div>
<div class="between"><button id="prev">← Previous</button><span id="page"></span><button id="next">Next →</button></div>
</div>
<p><a href="TASK_CATALOG/">Full task documentation →</a></p>
</section>
<section id="reproduce">
<div class="label">Appendix B &nbsp; / &nbsp; Reproducibility</div>
<h2>Reproduce the study</h2>
<p>The released dataset contains 64,000 training and 2,000 validation instances. The <a href="research/REPRODUCING_RESULTS/">reproduction guide</a> describes training settings, evaluation and validation. The <a href="research/">research archive</a> reports all eight checkpoints.</p>
<div class="actions"><a class="primary" href="QUICKSTART/">Documentation</a><a href="https://colab.research.google.com/github/maveryn/trace/blob/main/examples/notebooks/trace_quickstart.ipynb">Colab ↗</a><a href="https://huggingface.co/datasets/maveryn/trace-eval-runs">Evaluation runs ↗</a></div>

</section>

<details>
<summary>Use the hosted generator</summary>
<p>The <a href="https://huggingface.co/spaces/maveryn/trace">Trace Space</a> lets researchers and engineers generate a task with a chosen seed, inspect its annotations and copy the command for local reproduction.</p>
<img class="pipeline" loading="lazy" src="assets/examples/trace-space-quickstart.png" alt="Trace Space with task selectors, original image, prompt and annotation overlay">
</details>

### Released models

| Released checkpoint | Base model |
| --- | --- |
| [TRACE Qwen2.5-VL-3B](https://huggingface.co/maveryn/trace-qwen2.5-vl-3b) | [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) |
| [TRACE Qwen2.5-VL-7B](https://huggingface.co/maveryn/trace-qwen2.5-vl-7b) | [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) |

<details markdown="1">
<summary>Generate a sample locally</summary>

```bash
python -m pip install \
  "trace-tasks @ git+https://github.com/maveryn/trace.git@bb7fdd1fc8a0f8a2e3db7efe910a14e81d58feb7"
```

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

</details>

<details markdown="1">
<summary><strong>View all 24 benchmark results</strong></summary>

<!-- trace-eval-v1-base-trace-table:start -->
| Benchmark | 3B Base | 3B TRACE (Δ) | 7B Base | 7B TRACE (Δ) |
| --- | ---: | ---: | ---: | ---: |
| **Charts & Tables** |  |  |  |  |
| ChartQAPro | 31.57 ± 0.66 | 31.43 ± 1.33 (-0.14) | 45.81 ± 0.24 | 48.05 ± 0.40 (+2.24) |
| CharXivReason | 28.90 ± 1.11 | 34.67 ± 1.47 (+5.77) | 39.73 ± 1.17 | 47.13 ± 0.35 (+7.40) |
| TableVQABench | 69.27 ± 0.91 | 71.99 ± 0.28 (+2.72) | 75.20 ± 0.90 | 78.31 ± 0.17 (+3.11) |
| EvoChart | 48.51 ± 0.45 | 46.83 ± 1.36 (-1.68) | 57.07 ± 0.72 | 64.91 ± 0.05 (+7.84) |
| **Visual Math** |  |  |  |  |
| MathVision | 19.25 ± 0.65 | 25.35 ± 0.86 (+6.10) | 24.81 ± 0.75 | 27.42 ± 0.62 (+2.61) |
| MathVista | 58.13 ± 3.74 | 64.43 ± 2.12 (+6.30) | 68.67 ± 0.40 | 73.37 ± 0.45 (+4.70) |
| MathVerse | 33.59 ± 1.95 | 40.02 ± 1.52 (+6.43) | 43.44 ± 0.92 | 47.76 ± 0.51 (+4.31) |
| WeMath | 17.87 ± 1.24 | 28.82 ± 0.40 (+10.95) | 35.20 ± 2.92 | 46.16 ± 1.32 (+10.96) |
| **Science & General** |  |  |  |  |
| PhyX mini MC | 32.80 ± 9.96 | 37.47 ± 5.58 (+4.67) | 40.97 ± 3.57 | 48.70 ± 0.82 (+7.73) |
| MMMU-ProVis | 26.59 ± 0.32 | 31.16 ± 1.20 (+4.57) | 35.70 ± 0.39 | 39.36 ± 0.71 (+3.66) |
| RealWorldQA | 60.35 ± 0.42 | 62.14 ± 1.18 (+1.79) | 65.45 ± 0.87 | 68.50 ± 0.68 (+3.05) |
| MMStar | 52.27 ± 0.52 | 55.24 ± 1.02 (+2.98) | 61.89 ± 0.87 | 65.64 ± 0.34 (+3.76) |
| **Spatial Reasoning** |  |  |  |  |
| EmbSpatial | 59.07 ± 1.04 | 60.88 ± 1.13 (+1.81) | 69.42 ± 0.90 | 70.95 ± 0.69 (+1.53) |
| SpatialVizBench COT | 30.08 ± 1.22 | 31.84 ± 1.52 (+1.75) | 35.14 ± 0.10 | 35.68 ± 0.34 (+0.54) |
| CV-Bench 3D | 58.67 ± 8.32 | 66.97 ± 3.68 (+8.31) | 76.25 ± 1.96 | 81.00 ± 0.43 (+4.75) |
| ERQA | 35.33 ± 0.80 | 36.42 ± 0.52 (+1.08) | 39.00 ± 1.56 | 41.17 ± 1.28 (+2.17) |
| **Perception & Counting** |  |  |  |  |
| BLINK | 44.52 ± 2.10 | 47.13 ± 0.70 (+2.61) | 53.31 ± 1.23 | 56.57 ± 0.73 (+3.26) |
| CountBenchQA | 65.43 ± 1.59 | 68.65 ± 0.83 (+3.22) | 82.14 ± 1.48 | 84.80 ± 1.44 (+2.67) |
| CountQA | 14.88 ± 1.80 | 15.64 ± 0.57 (+0.76) | 19.59 ± 1.17 | 22.51 ± 0.91 (+2.92) |
| TreeBench | 39.26 ± 1.96 | 38.60 ± 1.17 (-0.66) | 38.02 ± 1.37 | 40.25 ± 2.11 (+2.22) |
| **Puzzles & Logic** |  |  |  |  |
| PuzzleVQA | 32.55 ± 1.21 | 39.13 ± 1.13 (+6.58) | 44.57 ± 0.64 | 50.02 ± 0.50 (+5.45) |
| VisualPuzzles | 26.20 ± 2.74 | 28.51 ± 0.70 (+2.31) | 31.08 ± 0.15 | 34.02 ± 0.77 (+2.94) |
| LogicVista | 36.47 ± 1.25 | 40.12 ± 1.71 (+3.65) | 42.65 ± 2.24 | 47.35 ± 0.68 (+4.70) |
| MME-Reasoning | 22.62 ± 1.81 | 25.06 ± 1.53 (+2.44) | 25.17 ± 1.18 | 28.03 ± 0.89 (+2.86) |
<!-- trace-eval-v1-base-trace-table:end -->

</details>

## Citation and acknowledgements

The figures use the Trace dataset, evaluation records and <a href="https://github.com/maveryn/trace/tree/rlvr/rlvr/evaluation/trace_eval">published score tables</a> by Md Tanvirul Alam. Aggregate results are adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Model responses remain subject to the source models’ terms.

Use [`CITATION.cff`](https://github.com/maveryn/trace/blob/main/CITATION.cff)
for repository citation metadata and [`paper.pdf`](https://github.com/maveryn/trace/blob/main/paper.pdf)
for the manuscript. The released checkpoints build on
[Qwen2.5-VL](https://huggingface.co/collections/Qwen/qwen25-vl-6795ffac22b334a837c0f9a5)
and [EasyR1](https://github.com/hiyouga/EasyR1). External evaluator and dataset
integration builds on [VLMEvalKit](https://github.com/open-compass/VLMEvalKit),
and bundled resource attributions are listed in
[`THIRD_PARTY_NOTICES.md`](https://github.com/maveryn/trace/blob/main/THIRD_PARTY_NOTICES.md).

<div class="trace-branch-note">
  <strong>Repository branches.</strong> <a href="https://github.com/maveryn/trace/tree/main"><code>main</code></a>
  contains the stable task-generation package and contracts;
  <a href="https://github.com/maveryn/trace/tree/dev"><code>dev</code></a>
  contains contributor review tools and development workflows; and
  <a href="https://github.com/maveryn/trace/tree/rlvr"><code>rlvr</code></a>
  contains model training, TRACE validation, and the <code>trace_eval_v1</code>
  external-evaluation workflow.
</div>
