"""Analysis tasks on top of the Engine: ask, breakdown, review, quiz, grade, compare, related.
Whole-paper results (breakdown / review / quiz) are cached in the store per paper and LLM."""
from __future__ import annotations

from dataclasses import dataclass, field


from . import prompts as P
from .engine import Engine, Hit


def _model_tag(engine: Engine) -> str:
    llm = engine.llm
    return f"{llm.name}:{getattr(llm, 'model', '')}"


# ------------------------------------------------------------------------------ ask

@dataclass
class Answer:
    question: str
    answer: str
    hits: list[Hit] = field(default_factory=list)

    def sources_markdown(self) -> str:
        lines = []
        for i, h in enumerate(self.hits, start=1):
            lines.append(f"[{i}] **{h.paper.short}** — p.{h.chunk.page}, {h.chunk.section}")
        return "\n".join(lines)


def format_context(hits: list[Hit]) -> str:
    parts = []
    for i, h in enumerate(hits, start=1):
        parts.append(f"[{i}] ({h.paper.short}, {h.paper.year or 'n.d.'}, p.{h.chunk.page}, {h.chunk.section})\n{h.chunk.text}")
    return "\n\n".join(parts)


def ask(engine: Engine, question: str, paper_ids: list[int] | None = None, k: int | None = None,
        history: list[dict] | None = None) -> Answer:
    """Retrieval-augmented answer with [n] citations. `history` is prior chat turns
    (role/content) so follow-up questions keep their context; retrieval still uses
    the current question (plus the previous user turn for pronoun resolution)."""
    retrieval_query = question
    if history:
        prev_user = [m["content"] for m in history if m["role"] == "user"]
        if prev_user and len(question.split()) < 8:
            retrieval_query = prev_user[-1] + " " + question
    hits = engine.retrieve(retrieval_query, k=k, paper_ids=paper_ids)
    if not hits:
        return Answer(question=question, answer="No indexed text matched this question. Add papers first, or widen the paper filter.", hits=[])
    user = P.ASK_USER.format(question=question, context=format_context(hits))
    messages = list(history or []) + [{"role": "user", "content": user}]
    text = engine.llm.chat(P.ASK_SYSTEM, messages)
    return Answer(question=question, answer=text, hits=hits)


# ------------------------------------------------------------------- whole-paper tasks

def breakdown(engine: Engine, paper_id: int, force: bool = False) -> dict:
    if not force:
        cached = engine.store.get_analysis(paper_id, "breakdown")
        if cached:
            return cached
    text = engine.paper_digest(paper_id)
    data = engine.llm.generate_json(P.BREAKDOWN_SYSTEM, P.BREAKDOWN_USER.format(paper=text))
    if not isinstance(data, dict):
        data = {"raw": data}
    engine.store.set_analysis(paper_id, "breakdown", data, _model_tag(engine))
    # backfill paper metadata from the model's reading when the PDF metadata was useless
    paper = engine.store.get_paper(paper_id)
    title = str(data.get("title") or "").strip()
    if title and (not paper.title or len(paper.title) < 8):
        engine.store.update_paper_meta(paper_id, title=title)
    return data


def review(engine: Engine, paper_id: int, force: bool = False) -> dict:
    if not force:
        cached = engine.store.get_analysis(paper_id, "review")
        if cached:
            return cached
    text = engine.paper_digest(paper_id)
    data = engine.llm.generate_json(P.REVIEW_SYSTEM, P.REVIEW_USER.format(paper=text))
    if not isinstance(data, dict):
        data = {"raw": data}
    engine.store.set_analysis(paper_id, "review", data, _model_tag(engine))
    return data


def quiz(engine: Engine, paper_id: int, n: int | None = None, difficulty: str = "mixed", force: bool = False) -> list[dict]:
    n = n or int(engine.settings.get("analysis.quiz_questions", 5))
    key = f"quiz:{n}:{difficulty}"
    if not force:
        cached = engine.store.get_analysis(paper_id, key)
        if cached and isinstance(cached, dict) and cached.get("questions"):
            return cached["questions"]
    text = engine.paper_digest(paper_id)
    data = engine.llm.generate_json(P.QUIZ_SYSTEM, P.QUIZ_USER.format(paper=text, n=n, difficulty=difficulty))
    questions = data.get("questions", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
    for i, q in enumerate(questions, start=1):
        q.setdefault("id", i)
        q.setdefault("key_points", [])
    engine.store.set_analysis(paper_id, key, {"questions": questions}, _model_tag(engine))
    return questions


def grade(engine: Engine, question: dict, answer: str) -> dict:
    data = engine.llm.generate_json(
        P.GRADE_SYSTEM,
        P.GRADE_USER.format(question=question.get("question", ""), reference=question.get("reference_answer", ""),
                            key_points="; ".join(question.get("key_points", []) or []), answer=answer),
    )
    return data if isinstance(data, dict) else {"raw": data}


def compare(engine: Engine, paper_ids: list[int], focus: str = "") -> str:
    blocks = []
    for i, pid in enumerate(paper_ids, start=1):
        b = breakdown(engine, pid)
        paper = engine.store.get_paper(pid)
        m = b.get("method", {}) if isinstance(b.get("method"), dict) else {}
        findings = b.get("key_findings", []) or []
        f_txt = "; ".join((f.get("finding", "") if isinstance(f, dict) else str(f)) for f in findings[:5])
        blocks.append(
            f"[{i}] {paper.label}\n"
            f"  summary: {b.get('one_paragraph_summary', '')}\n"
            f"  research questions: {'; '.join(b.get('research_questions', []) or [])}\n"
            f"  gap: {b.get('gap_or_motivation', '')}\n"
            f"  method: {m.get('type', '')} — {m.get('description', '')}\n"
            f"  data/cases: {m.get('data_or_cases', '')}\n"
            f"  findings: {f_txt}\n"
            f"  limitations: {'; '.join(b.get('stated_limitations', []) or [])}\n"
            f"  contribution: {'; '.join(b.get('contribution', []) or [])}"
        )
    focus_line = f"Focus the comparison on: {focus}\n" if focus else ""
    return engine.llm.generate(P.COMPARE_SYSTEM, P.COMPARE_USER.format(breakdowns="\n\n".join(blocks), focus=focus_line))


def related(engine: Engine, paper_id: int, k: int = 5) -> list[tuple[int, float]]:
    """Papers most similar to this one, scored by aggregated chunk similarity to its
    abstract/summary. Falls back to BM25 when no dense embeddings are configured."""
    paper = engine.store.get_paper(paper_id)
    b = engine.store.get_analysis(paper_id, "breakdown") or {}
    query = paper.abstract or b.get("one_paragraph_summary", "") or paper.title
    if not query:
        return []
    hits = engine.retrieve(query, k=40, exclude_references=True)
    agg: dict[int, float] = {}
    for h in hits:
        if h.paper.id == paper_id:
            continue
        agg[h.paper.id] = agg.get(h.paper.id, 0.0) + h.score
    return sorted(agg.items(), key=lambda x: -x[1])[:k]


# ------------------------------------------------------------------- rendering helpers

def breakdown_markdown(b: dict) -> str:
    if "raw" in b and len(b) == 1:
        return f"```\n{b['raw']}\n```"
    m = b.get("method", {}) if isinstance(b.get("method"), dict) else {}
    out = [f"### {b.get('title', '')}", "", b.get("one_paragraph_summary", ""), ""]
    out += ["**Research questions**"] + [f"- {x}" for x in b.get("research_questions", []) or []] + [""]
    out += ["**Gap / motivation**", b.get("gap_or_motivation", ""), ""]
    out += ["**Contribution**"] + [f"- {x}" for x in b.get("contribution", []) or []] + [""]
    out += ["**Method**", f"- Type: {m.get('type', '')}", f"- {m.get('description', '')}",
            f"- Data / cases: {m.get('data_or_cases', '')}",
            f"- Tools / techniques: {', '.join(m.get('tools_or_techniques', []) or [])}", ""]
    out += ["**Key findings**"]
    for f in b.get("key_findings", []) or []:
        if isinstance(f, dict):
            out.append(f"- {f.get('finding', '')} — _{f.get('evidence', '')}_ ({f.get('page', '')})")
        else:
            out.append(f"- {f}")
    out += ["", "**Stated limitations**"] + [f"- {x}" for x in b.get("stated_limitations", []) or []]
    out += ["", "**Future work**"] + [f"- {x}" for x in b.get("future_work", []) or []]
    out += ["", f"Keywords: {', '.join(b.get('keywords', []) or [])}  ·  Domain: {b.get('domain', '')}  ·  Confidence: {b.get('confidence', '')}"]
    return "\n".join(out)


def review_markdown(r: dict) -> str:
    if "raw" in r and len(r) == 1:
        return f"```\n{r['raw']}\n```"
    o = r.get("overall", {}) if isinstance(r.get("overall"), dict) else {}
    out = [f"### Verdict: {o.get('verdict', '')}  ·  rigor {o.get('rigor_score_1_to_5', '?')}/5  ·  novelty {o.get('novelty_score_1_to_5', '?')}/5",
           "", o.get("summary", ""), "", "**Central claims**"]
    for c in r.get("central_claims", []) or []:
        if isinstance(c, dict):
            out.append(f"- **{c.get('claim', '')}** ({c.get('page', '')}) — evidence: _{c.get('evidence_strength', '')}_. {c.get('assessment', '')}")
    out += ["", "**Methodological gaps**"]
    for g in r.get("methodological_gaps", []) or []:
        if isinstance(g, dict):
            out.append(f"- {g.get('issue', '')} ({g.get('page', '')}). Why it matters: {g.get('why_it_matters', '')} Fix: {g.get('what_would_fix_it', '')}")
    out += ["", "**Overclaims / unsupported statements**"]
    for s in r.get("overclaims_or_unsupported", []) or []:
        if isinstance(s, dict):
            out.append(f"- \"{s.get('statement', '')}\" ({s.get('page', '')}) — {s.get('problem', '')}")
    out += ["", "**Missing or thin related work**"] + [f"- {x}" for x in r.get("missing_or_thin_related_work", []) or []]
    out += ["", "**Internal inconsistencies**"] + [f"- {x}" for x in r.get("internal_inconsistencies", []) or []]
    out += ["", "**Strengths**"] + [f"- {x}" for x in r.get("strengths", []) or []]
    out += ["", "**Questions for the authors**"] + [f"- {x}" for x in r.get("questions_for_authors", []) or []]
    return "\n".join(out)
