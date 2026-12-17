"""PaperLens — Streamlit UI.   Run:  streamlit run app.py

Pages: Library · Ask · Analyze (breakdown + review) · Quiz · Compare
Everything runs locally; the only network calls are to your own Ollama server
(or to the Claude / OpenAI-compatible endpoint if you switch the backend in config).
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from paperlens import analyze
from paperlens.config import Settings
from paperlens.engine import Engine

st.set_page_config(page_title="PaperLens", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner=False)
def get_engine() -> Engine:
    return Engine(Settings.load())


eng = get_engine()
papers = eng.store.list_papers()
paper_labels = {p.id: f"[{p.id}] {p.short}" for p in papers}

# ------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("📄 PaperLens")
    status = eng.status()
    llm_ok, emb_ok = status["llm"]["ok"], status["embed"]["ok"]
    st.caption(f"LLM · {status['llm']['backend']} — {'🟢' if llm_ok else '🔴'} {status['llm']['msg']}")
    st.caption(f"Embeddings · {status['embed']['identity']} — {'🟢' if emb_ok else '🔴'} {status['embed']['msg']}")
    st.caption(f"{status['papers']} papers · {status['chunks']} chunks · data in `{status['data_dir']}`")
    if status["chunks_missing_vectors"]:
        st.warning(f"{status['chunks_missing_vectors']} chunks not embedded with the current model.")
        if st.button("Embed missing chunks"):
            with st.spinner("embedding…"):
                eng.embed_missing(log=lambda s: None)
            st.rerun()
    page = st.radio("Go to", ["Library", "Ask", "Analyze", "Quiz", "Compare"], label_visibility="collapsed")
    st.divider()
    st.caption("Config: `~/.paperlens/config.yaml` or `./paperlens.yaml`. Restart after changing backends.")


def paper_picker(label: str, key: str, multi: bool = False, default_all: bool = False):
    if not papers:
        st.info("No papers yet — add some in Library.")
        return [] if multi else None
    ids = list(paper_labels)
    if multi:
        return st.multiselect(label, ids, default=ids if default_all else [], format_func=lambda i: paper_labels[i], key=key)
    return st.selectbox(label, ids, format_func=lambda i: paper_labels[i], key=key)


# ------------------------------------------------------------------------- Library
if page == "Library":
    st.header("Library")
    col1, col2 = st.columns([2, 1])
    with col1:
        files = st.file_uploader("Add PDFs", type=["pdf"], accept_multiple_files=True)
        if files and st.button("Index uploaded PDFs", type="primary"):
            log_box = st.empty()
            lines: list[str] = []

            def log(s: str):
                lines.append(s)
                log_box.code("\n".join(lines[-12:]))

            tmpdir = Path(tempfile.mkdtemp(prefix="paperlens_"))
            paths = []
            for f in files:
                p = tmpdir / f.name
                p.write_bytes(f.getbuffer())
                paths.append(p)
            with st.spinner("parsing and embedding…"):
                eng.add_many(paths, log=log)
            st.success("done")
            st.rerun()
        folder = st.text_input("…or index every PDF in a folder on this machine", placeholder="/path/to/papers")
        if folder and st.button("Index folder"):
            pdfs = sorted(Path(folder).expanduser().rglob("*.pdf"))
            if not pdfs:
                st.error("no PDFs found there")
            else:
                log_box = st.empty()
                lines = []

                def log2(s: str):
                    lines.append(s)
                    log_box.code("\n".join(lines[-12:]))

                with st.spinner(f"indexing {len(pdfs)} PDFs…"):
                    eng.add_many(pdfs, log=log2)
                st.success("done")
                st.rerun()
    with col2:
        st.subheader(f"{len(papers)} papers")
        for p in papers:
            with st.expander(p.short):
                st.write(f"**{p.title or p.filename}**")
                st.caption(f"{p.authors} · {p.year} · {p.n_pages} pages · {p.n_chunks} chunks")
                if p.abstract:
                    st.write(p.abstract[:800] + ("…" if len(p.abstract) > 800 else ""))
                c1, c2 = st.columns(2)
                with c1:
                    new_title = st.text_input("title", value=p.title, key=f"t{p.id}")
                    if new_title != p.title and st.button("save title", key=f"st{p.id}"):
                        eng.store.update_paper_meta(p.id, title=new_title)
                        st.rerun()
                with c2:
                    if st.button("remove", key=f"rm{p.id}"):
                        eng.store.delete_paper(p.id)
                        st.rerun()

# ------------------------------------------------------------------------- Ask
elif page == "Ask":
    st.header("Ask the corpus")
    scope = paper_picker("Restrict to papers (empty = whole corpus)", key="ask_scope", multi=True)
    k = st.slider("passages to retrieve", 3, 20, int(eng.settings.get("retrieval.k", 8)))
    if "chat" not in st.session_state:
        st.session_state.chat = []  # list of {"role","content","hits"}
    if st.button("Clear conversation"):
        st.session_state.chat = []
    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("hits"):
                with st.expander("sources"):
                    for i, h in enumerate(m["hits"], start=1):
                        st.markdown(f"**[{i}] {h.paper.short}** — p.{h.chunk.page}, _{h.chunk.section}_")
                        st.caption(h.chunk.text)
    q = st.chat_input("Ask a question about your papers…")
    if q:
        history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.chat if m["role"] in ("user", "assistant")]
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            with st.spinner("retrieving and answering…"):
                ans = analyze.ask(eng, q, paper_ids=scope or None, k=k, history=history[-6:])
            st.markdown(ans.answer)
            with st.expander("sources"):
                for i, h in enumerate(ans.hits, start=1):
                    st.markdown(f"**[{i}] {h.paper.short}** — p.{h.chunk.page}, _{h.chunk.section}_")
                    st.caption(h.chunk.text)
        st.session_state.chat.append({"role": "user", "content": q})
        st.session_state.chat.append({"role": "assistant", "content": ans.answer, "hits": ans.hits})

# ------------------------------------------------------------------------- Analyze
elif page == "Analyze":
    st.header("Analyze a paper")
    pid = paper_picker("Paper", key="an_pid")
    if pid:
        tab1, tab2, tab3 = st.tabs(["Structured breakdown", "Critical review", "Related papers"])
        with tab1:
            force = st.checkbox("Regenerate (ignore cache)", key="bd_force")
            if st.button("Run breakdown", type="primary") or eng.store.get_analysis(pid, "breakdown"):
                with st.spinner("reading the paper…"):
                    b = analyze.breakdown(eng, pid, force=force)
                st.markdown(analyze.breakdown_markdown(b))
                with st.expander("raw JSON"):
                    st.json(b)
        with tab2:
            force_r = st.checkbox("Regenerate (ignore cache)", key="rv_force")
            if st.button("Run critical review", type="primary") or eng.store.get_analysis(pid, "review"):
                with st.spinner("reviewing…"):
                    r = analyze.review(eng, pid, force=force_r)
                st.markdown(analyze.review_markdown(r))
                with st.expander("raw JSON"):
                    st.json(r)
        with tab3:
            if st.button("Find related papers in the corpus"):
                rel = analyze.related(eng, pid)
                if not rel:
                    st.info("nothing similar enough (or only one paper indexed)")
                for rpid, score in rel:
                    rp = eng.store.get_paper(rpid)
                    st.markdown(f"- **{rp.label}** (score {score:.3f})")

# ------------------------------------------------------------------------- Quiz
elif page == "Quiz":
    st.header("Quiz yourself")
    pid = paper_picker("Paper", key="qz_pid")
    c1, c2, c3 = st.columns(3)
    n = c1.number_input("questions", 3, 15, int(eng.settings.get("analysis.quiz_questions", 5)))
    difficulty = c2.selectbox("difficulty", ["mixed", "easy", "hard"])
    force_q = c3.checkbox("new set (ignore cache)")
    if pid and st.button("Generate quiz", type="primary"):
        with st.spinner("writing questions…"):
            st.session_state.quiz = analyze.quiz(eng, pid, n=int(n), difficulty=difficulty, force=force_q)
            st.session_state.quiz_grades = {}
    for q in st.session_state.get("quiz", []):
        qid = q.get("id")
        st.markdown(f"**Q{qid}** · _{q.get('type', '')}_ — {q.get('question', '')}")
        ans = st.text_area("your answer", key=f"ans{qid}", label_visibility="collapsed")
        if st.button("Grade", key=f"grade{qid}") and ans.strip():
            with st.spinner("grading…"):
                st.session_state.quiz_grades[qid] = analyze.grade(eng, q, ans)
        g = st.session_state.get("quiz_grades", {}).get(qid)
        if g:
            st.markdown(f"**{g.get('verdict', '')} — {g.get('score_0_to_10', '?')}/10.** {g.get('feedback', '')}")
            if g.get("missing_points"):
                st.caption("missing: " + "; ".join(g["missing_points"]))
        with st.expander("reference answer"):
            st.write(f"{q.get('reference_answer', '')}  ({q.get('page', '')})")
        st.divider()

# ------------------------------------------------------------------------- Compare
elif page == "Compare":
    st.header("Compare papers")
    ids = paper_picker("Papers (2–6)", key="cmp", multi=True)
    focus = st.text_input("Focus (optional)", placeholder="e.g. how each handles knowledge reuse in the design phase")
    if ids and len(ids) >= 2 and st.button("Compare", type="primary"):
        with st.spinner("building breakdowns and comparing…"):
            md = analyze.compare(eng, ids, focus=focus)
        st.markdown(md)
