"""End-to-end test of the pipeline with no network: BM25 retrieval + scripted echo LLM."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from paperlens import analyze
from paperlens.config import Settings
from paperlens.engine import Engine
from paperlens.llm import EchoLLM, parse_json
from tests.make_fake_pdf import make_all


def scripted(system: str, messages: list[dict], json_mode: bool) -> str:
    """Return plausible JSON for each whole-paper task so the parsing/caching paths run."""
    user = messages[-1]["content"]
    if not json_mode:
        return "Answer grounded in [1] and [2]. " + ("(followed up)" if len(messages) > 1 else "")
    if '"one_paragraph_summary"' in user:
        return json.dumps({"title": "T", "one_paragraph_summary": "S", "research_questions": ["RQ [p.1]"],
                           "gap_or_motivation": "gap", "contribution": ["c1"],
                           "method": {"type": "case study", "description": "d", "data_or_cases": "42 dies",
                                      "tools_or_techniques": ["CBR"]},
                           "key_findings": [{"finding": "f", "evidence": "0.81", "page": "p.2"}],
                           "stated_limitations": ["two designers"], "future_work": [], "keywords": ["cbr"],
                           "domain": "tooling", "confidence": "high"})
    if '"central_claims"' in user:
        return "```json\n" + json.dumps({"central_claims": [{"claim": "x", "page": "p.2", "evidence_strength": "weak", "assessment": "n=2"}],
                                         "methodological_gaps": [], "overclaims_or_unsupported": [],
                                         "missing_or_thin_related_work": [], "internal_inconsistencies": [],
                                         "strengths": ["clear"], "questions_for_authors": ["why?"],
                                         "overall": {"verdict": "major revision", "rigor_score_1_to_5": 2,
                                                     "novelty_score_1_to_5": 3, "summary": "ok"}}) + "\n```"
    if '"questions"' in user:
        return json.dumps({"questions": [{"id": 1, "type": "recall", "question": "q?", "reference_answer": "a",
                                          "page": "p.1", "key_points": ["k"]}]})
    if '"score_0_to_10"' in user:
        return json.dumps({"score_0_to_10": 7, "verdict": "partially correct", "feedback": "fb", "missing_points": ["m"], "errors": []})
    if '"queries"' in user:
        return json.dumps({"queries": ["bend angles", "how is similarity computed?", "reusing die designs"]})
    return json.dumps({"_echo": True})


@pytest.fixture()
def engine(tmp_path: Path) -> Engine:
    s = Settings.load(path=tmp_path / "nonexistent.yaml")  # defaults only
    s.set("data_dir", str(tmp_path / "data"))
    s.set("embed.backend", "bm25")
    s.set("llm.backend", "echo")
    eng = Engine(s, llm=EchoLLM(scripted))
    pdfs = make_all(tmp_path / "pdfs")
    eng.add_many(pdfs, log=lambda s: None)
    return eng


def test_parse_json_variants():
    assert parse_json('{"a": 1}') == {"a": 1}
    assert parse_json('```json\n{"a": [1,2,]}\n```') == {"a": [1, 2]}
    assert parse_json('Sure, here you go:\n{"a": 1}\nHope that helps') == {"a": 1}
    assert parse_json("<think>hmm</think>[1,2]") == [1, 2]
    with pytest.raises(ValueError):
        parse_json("no json here")


def test_ingest_and_dedupe(engine: Engine, tmp_path: Path):
    papers = engine.store.list_papers()
    assert len(papers) == 2
    assert all(p.title and p.year for p in papers)
    # re-adding the same file is a no-op
    engine.add_pdf(tmp_path / "pdfs" / "tooling_cbr.pdf", log=lambda s: None)
    assert len(engine.store.list_papers()) == 2
    refs = engine.store.reference_chunk_ids()
    assert refs, "references section should be flagged"


def test_retrieval_bm25_and_filters(engine: Engine):
    hits = engine.retrieve("retrieval precision progressive die similarity", k=4)
    assert hits and all(not h.chunk.is_reference for h in hits)
    assert "Case-Based" in hits[0].paper.title
    # restrict to the DSM paper
    dsm = [p for p in engine.store.list_papers() if "Change Propagation" in p.title][0]
    hits2 = engine.retrieve("retrieval precision", k=4, paper_ids=[dsm.id])
    assert all(h.paper.id == dsm.id for h in hits2)
    # references are retrievable only when asked
    hits3 = engine.retrieve("Aamodt Plaza foundational issues", k=3, exclude_references=False)
    assert any(h.chunk.is_reference for h in hits3)


def test_ask_with_history(engine: Engine):
    a = analyze.ask(engine, "What precision did the CBR retrieval reach?", k=3)
    assert a.hits and "[1]" in a.answer
    follow = analyze.ask(engine, "and the time saving?", k=3,
                         history=[{"role": "user", "content": a.question}, {"role": "assistant", "content": a.answer}])
    assert "(followed up)" in follow.answer


def test_whole_paper_tasks_and_cache(engine: Engine):
    pid = engine.store.list_papers()[0].id
    b = analyze.breakdown(engine, pid)
    assert b["method"]["type"] == "case study"
    calls_before = len(engine.llm.calls)
    analyze.breakdown(engine, pid)  # cached
    assert len(engine.llm.calls) == calls_before
    r = analyze.review(engine, pid)
    assert r["overall"]["verdict"] == "major revision"
    md = analyze.review_markdown(r)
    assert "major revision" in md
    qs = analyze.quiz(engine, pid, n=1)
    assert qs[0]["question"] == "q?"
    g = analyze.grade(engine, qs[0], "my answer")
    assert g["score_0_to_10"] == 7


def test_compare_and_related(engine: Engine):
    ids = [p.id for p in engine.store.list_papers()]
    md = analyze.compare(engine, ids, focus="knowledge reuse")
    assert md.strip()
    # the compare prompt must carry both breakdowns, numbered
    prompt = engine.llm.calls[-1]["messages"][-1]["content"]
    assert "[1]" in prompt and "[2]" in prompt and "knowledge reuse" in prompt
    rel = analyze.related(engine, ids[0])
    assert rel and rel[0][0] == ids[1]


def test_digest_truncation(engine: Engine):
    pid = engine.store.list_papers()[0].id
    full = engine.paper_digest(pid, max_chars=10**6)
    assert "[p.1]" in full and "## Abstract" in full and "## References" not in full
    small = engine.paper_digest(pid, max_chars=900)
    assert len(small) < 1300 and "truncated" in small
    assert "Abstract" in small  # high-priority section survives
