"""Command-line interface.

  paperlens status
  paperlens add paper.pdf [more.pdf ...] | folder/
  paperlens list
  paperlens ask "question" [--papers 1,2] [-k 8]
  paperlens breakdown <id> [--force]
  paperlens review <id> [--force]
  paperlens quiz <id> [-n 5] [--difficulty mixed|easy|hard]
  paperlens compare 1 2 3 [--focus "..."]
  paperlens related <id>
  paperlens remove <id>
  paperlens reindex
  paperlens config
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import analyze
from .config import Settings
from .engine import Engine


def _pdfs(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        pth = Path(p).expanduser()
        if pth.is_dir():
            out.extend(sorted(pth.rglob("*.pdf")))
        elif pth.suffix.lower() == ".pdf":
            out.append(pth)
        else:
            print(f"skipping (not a pdf): {pth}", file=sys.stderr)
    return out


def _ids(s: str | None) -> list[int] | None:
    if not s:
        return None
    return [int(x) for x in s.replace(" ", "").split(",") if x]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="paperlens", description="Offline research-paper analysis")
    ap.add_argument("--config", help="path to a paperlens.yaml", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status")
    sub.add_parser("config")
    sub.add_parser("list")
    sub.add_parser("reindex")

    a = sub.add_parser("add"); a.add_argument("paths", nargs="+")
    a = sub.add_parser("remove"); a.add_argument("id", type=int)

    a = sub.add_parser("ask")
    a.add_argument("question")
    a.add_argument("--papers", help="comma-separated paper ids to restrict to")
    a.add_argument("-k", type=int, default=None)
    a.add_argument("--json", action="store_true")

    for name in ("breakdown", "review"):
        a = sub.add_parser(name); a.add_argument("id", type=int); a.add_argument("--force", action="store_true")
        a.add_argument("--json", action="store_true")

    a = sub.add_parser("quiz"); a.add_argument("id", type=int); a.add_argument("-n", type=int, default=None)
    a.add_argument("--difficulty", default="mixed"); a.add_argument("--force", action="store_true")
    a.add_argument("--json", action="store_true")

    a = sub.add_parser("compare"); a.add_argument("ids", type=int, nargs="+"); a.add_argument("--focus", default="")
    a = sub.add_parser("related"); a.add_argument("id", type=int); a.add_argument("-k", type=int, default=5)

    args = ap.parse_args(argv)
    settings = Settings.load(args.config)
    eng = Engine(settings)

    if args.cmd == "status":
        print(json.dumps(eng.status(), indent=2))
        return 0
    if args.cmd == "config":
        print(settings.dump_yaml())
        return 0
    if args.cmd == "list":
        for p in eng.store.list_papers():
            print(f"[{p.id}] {p.label}  — {p.n_pages} pages, {p.n_chunks} chunks  ({p.filename})")
        return 0
    if args.cmd == "add":
        pdfs = _pdfs(args.paths)
        if not pdfs:
            print("no PDFs found", file=sys.stderr)
            return 1
        eng.add_many(pdfs)
        return 0
    if args.cmd == "remove":
        eng.store.delete_paper(args.id)
        print(f"removed paper {args.id}")
        return 0
    if args.cmd == "reindex":
        n = eng.reindex()
        print(f"embedded {n} chunks with {eng.embedder.identity}")
        return 0
    if args.cmd == "ask":
        ans = analyze.ask(eng, args.question, paper_ids=_ids(args.papers), k=args.k)
        if args.json:
            print(json.dumps({"answer": ans.answer, "sources": [
                {"n": i + 1, "paper_id": h.paper.id, "paper": h.paper.label, "page": h.chunk.page,
                 "section": h.chunk.section, "text": h.chunk.text} for i, h in enumerate(ans.hits)]}, indent=2, ensure_ascii=False))
        else:
            print(ans.answer)
            print("\nSources:")
            print(ans.sources_markdown())
        return 0
    if args.cmd == "breakdown":
        b = analyze.breakdown(eng, args.id, force=args.force)
        print(json.dumps(b, indent=2, ensure_ascii=False) if args.json else analyze.breakdown_markdown(b))
        return 0
    if args.cmd == "review":
        r = analyze.review(eng, args.id, force=args.force)
        print(json.dumps(r, indent=2, ensure_ascii=False) if args.json else analyze.review_markdown(r))
        return 0
    if args.cmd == "quiz":
        qs = analyze.quiz(eng, args.id, n=args.n, difficulty=args.difficulty, force=args.force)
        if args.json:
            print(json.dumps(qs, indent=2, ensure_ascii=False))
            return 0
        print("Answer each question; press Enter on an empty line to skip. Ctrl-C to stop.\n")
        total, answered = 0.0, 0
        for q in qs:
            print(f"Q{q.get('id')} [{q.get('type', '')}] {q.get('question', '')}")
            try:
                ans = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not ans:
                print(f"  reference: {q.get('reference_answer', '')} ({q.get('page', '')})\n")
                continue
            g = analyze.grade(eng, q, ans)
            score = g.get("score_0_to_10", 0)
            total += float(score or 0); answered += 1
            print(f"  {g.get('verdict', '')} — {score}/10. {g.get('feedback', '')}")
            if g.get("missing_points"):
                print("  missing: " + "; ".join(g["missing_points"]))
            print(f"  reference: {q.get('reference_answer', '')} ({q.get('page', '')})\n")
        if answered:
            print(f"Average: {total / answered:.1f}/10 over {answered} answered")
        return 0
    if args.cmd == "compare":
        print(analyze.compare(eng, args.ids, focus=args.focus))
        return 0
    if args.cmd == "related":
        for pid, score in analyze.related(eng, args.id, k=args.k):
            p = eng.store.get_paper(pid)
            print(f"[{pid}] {p.label}   (score {score:.3f})")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
