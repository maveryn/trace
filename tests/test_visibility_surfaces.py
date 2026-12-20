from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCREENSHOT = (
    REPO_ROOT / "docs" / "assets" / "examples" / "trace-space-quickstart.png"
)
SPACE_URL = "https://huggingface.co/spaces/maveryn/trace"
COLAB_URL = (
    "https://colab.research.google.com/github/maveryn/trace/blob/main/"
    "examples/notebooks/trace_quickstart.ipynb"
)
PINNED_REVISION = "bb7fdd1fc8a0f8a2e3db7efe910a14e81d58feb7"
ARTICLE = REPO_ROOT / "docs" / "README.md"
BENCHMARK_EXPANDER = "View all 24 benchmark results"
TRACE_VALIDATION_SUMMARY = (
    "On 2,000 unseen TRACE instances, accuracy improves from 24.45 to 41.05 "
    "at 3B and from 34.25 to 51.55 at 7B."
)


def test_article_positions_examples_and_generation_guide() -> None:
    montage = "assets/paper-domain-montage/trace-paper-domain-montage.png"
    article = ARTICLE.read_text(encoding="utf-8")
    assert article.index(SPACE_URL) < article.index(montage)
    method = article.index('<section id="how-trace-works">')
    explorer = article.index('<section id="try-trace">')
    assert article.index('<figure id="metro"') < method < explorer
    assert explorer < article.index(montage) < article.index('id="explore"')


def test_article_quickstart_links_runnable_examples() -> None:
    text = ARTICLE.read_text(encoding="utf-8")
    assert COLAB_URL in text
    assert PINNED_REVISION in text
    assert "task_geometry__graph_paper__polygon_area_value" in text
    assert "seed=42" in text
    assert "trace-space-quickstart.png" in text


def test_landing_quickstart_screenshot_is_a_png() -> None:
    assert SCREENSHOT.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_article_includes_expandable_benchmark_table() -> None:
    article = ARTICLE.read_text(encoding="utf-8")
    assert article.count(BENCHMARK_EXPANDER) == 1
    start = article.index("<!-- trace-eval-v1-base-trace-table:start -->")
    assert article.index(BENCHMARK_EXPANDER) < start
    assert article.index("<!-- trace-eval-v1-base-trace-table:end -->") < article.index(
        "</details>", start
    )


def test_article_resource_links_stay_focused() -> None:
    docs = ARTICLE.read_text(encoding="utf-8")
    hero_links = docs.split('<div class="trace-resource-links">', 1)[1].split(
        "</div>",
        1,
    )[0]
    assert hero_links.count('class="md-button') == 5
    for label in ("Live Demo", "Code", "Paper", "Collection", "Dataset"):
        assert f">{label}</a>" in hero_links
    assert ">Reproduce</a>" not in hero_links


def test_held_out_predictions_stay_in_the_article() -> None:
    article = ARTICLE.read_text(encoding="utf-8")
    normalized = " ".join(article.split())
    assert normalized.count(TRACE_VALIDATION_SUMMARY) == 1
    transfer = normalized.index('<section id="external-benchmark-transfer">')
    assert transfer < normalized.index("<!-- trace-eval-v1-base-trace-table:start -->")
    assert (
        transfer
        < normalized.index('<section id="predictions">')
        < normalized.index(TRACE_VALIDATION_SUMMARY)
    )
    assert "Improvement: +16.60" not in article


def test_quickstart_includes_installation_options() -> None:
    guide = (REPO_ROOT / "docs/QUICKSTART.md").read_text(encoding="utf-8")
    for detail in (
        "constraints/release.txt",
        "constraints/compat-py314.txt",
        '".[export]"',
    ):
        assert detail in guide


def test_public_contribution_surfaces_are_linked() -> None:
    for relative_path in ("CONTRIBUTING.md", "docs/DEVELOPMENT.md"):
        text = (REPO_ROOT / relative_path).read_text(encoding="utf-8")
        assert "https://github.com/maveryn/trace/issues" in text
        assert "https://github.com/maveryn/trace/discussions" in text
