"""
A handful of tests covering the logic that doesn't need live services -
dedup, citation formatting, gap-confidence filtering, evaluation short-
circuiting. Everything else calls out to Supabase/Neo4j/an LLM, so it's
mocked here rather than skipped.
"""
import json
from datetime import date
from unittest.mock import AsyncMock, patch

import pytest

from experiments import evaluate_experiment
from models import ExperimentRunResult, Paper, ResearchGap, ResearchGapReport
from search import dedupe_papers
from writing import build_bibliography, cite


def _paper(**overrides):
    defaults = dict(external_id="abc123", source="arxiv", title="Attention Is All You Need",
                     authors=["A. Vaswani"], published_at=date(2017, 6, 12), doi=None)
    defaults.update(overrides)
    return Paper(**defaults)


def test_dedupe_by_doi():
    papers = [_paper(doi="10.1/abc", external_id="1"), _paper(doi="10.1/abc", external_id="2", source="crossref")]
    assert len(dedupe_papers(papers)) == 1


def test_dedupe_by_title_when_no_doi():
    papers = [_paper(title="Attention Is All You Need"), _paper(title="attention is all you need!", external_id="2")]
    assert len(dedupe_papers(papers)) == 1


def test_no_dedupe_for_distinct_papers():
    papers = [_paper(title="Paper A", external_id="1"), _paper(title="Paper B", external_id="2")]
    assert len(dedupe_papers(papers)) == 2


def test_bibliography_and_citation():
    paper = _paper(id="p1")
    bibtex, key_map = build_bibliography([paper])
    assert "@misc{vaswani2017attention" in bibtex
    assert cite("p1", key_map) == "\\cite{vaswani2017attention}"
    assert cite("missing", key_map) == "[citation needed]"


@pytest.mark.asyncio
async def test_evaluate_experiment_fails_fast_on_broken_run():
    run = ExperimentRunResult(run_id="r1", exit_code=1, stdout="", stderr="oops", metrics=None, timed_out=False)

    class FakeProtocol:
        success_criteria = "accuracy > 0.8"
        baseline_description = "random baseline"

    result = await evaluate_experiment(FakeProtocol(), run)
    assert result.supported is False
    assert result.confidence == 1.0


@pytest.mark.asyncio
async def test_evaluate_experiment_asks_llm_when_metrics_exist():
    run = ExperimentRunResult(run_id="r2", exit_code=0, stdout="", stderr="", metrics={"accuracy": 0.9}, timed_out=False)

    class FakeProtocol:
        success_criteria = "accuracy > 0.8"
        baseline_description = "random baseline"

    with patch("experiments.ask_llm", new=AsyncMock(return_value=json.dumps(
        {"supported": True, "summary": "beats baseline", "confidence": 0.8}
    ))):
        result = await evaluate_experiment(FakeProtocol(), run)

    assert result.supported is True
    assert result.confidence == 0.8


@pytest.mark.asyncio
async def test_generate_hypotheses_skips_low_confidence_gaps():
    from hypotheses import generate_hypotheses

    report = ResearchGapReport(project_id="p1", gaps=[
        ResearchGap(description="strong gap", supporting_paper_ids=["a"], confidence=0.8),
        ResearchGap(description="weak gap", supporting_paper_ids=["b"], confidence=0.1),
    ])
    fake_response = json.dumps({
        "statement": "X improves Y", "independent_variables": ["X"], "dependent_variables": ["Y"],
        "expected_outcome": "Y increases", "rationale": "no prior work combines them",
    })
    with patch("hypotheses.ask_llm", new=AsyncMock(return_value=fake_response)):
        hypotheses = await generate_hypotheses(report, topic="test topic")

    assert len(hypotheses) == 1
    assert hypotheses[0].gap_description == "strong gap"
