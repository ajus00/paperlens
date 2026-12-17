"""Generate small synthetic 'papers' as PDFs for tests (no network needed)."""
from __future__ import annotations

from pathlib import Path

import pymupdf

PAPERS = {
    "tooling_cbr.pdf": {
        "title": "Case-Based Reasoning for Sheet Metal Tooling Design Reuse",
        "authors": "A. Menon, B. Example",
        "year": "2025",
        "sections": {
            "Abstract": "We present a case-based reasoning framework for reusing sheet metal tooling design knowledge. "
                        "The framework retrieves similar progressive die designs using geometric feature similarity and "
                        "adapts them to new parts. In a study with 42 industrial dies, retrieval precision reached 0.81.",
            "1 Introduction": "Sheet metal tooling design is knowledge intensive. Designers repeatedly solve similar problems "
                              "but rarely reuse prior solutions because retrieval is manual. We argue that case-based reasoning "
                              "(CBR) offers a pragmatic route to knowledge reuse in the design phase of progressive dies.",
            "2 Related Work": "Prior work on feature recognition addresses geometry but not process knowledge. Design structure "
                              "matrices have been applied to change propagation in tooling but not to retrieval.",
            "3 Method": "We encode each die as a case with 14 features: bend count, bend angles, material thickness, strip layout, "
                        "number of stations and station types. Similarity is a weighted sum with weights tuned by grid search on "
                        "30 training cases. Adaptation modifies station sequences using rules elicited from two senior designers.",
            "4 Results": "On 42 held-out dies retrieval precision at 5 was 0.81 and designers rated adapted designs as usable in 29 of 42 "
                         "cases. Time to a first draft dropped from a median of 6.5 hours to 2.0 hours.",
            "5 Discussion": "The weights generalise poorly to deep-drawn parts because the feature set omits draw depth. "
                            "Only two designers took part in the evaluation, which limits the generality of usability ratings.",
            "6 Conclusion": "CBR with geometric and process features supports reuse of tooling designs. Future work will "
                            "integrate change propagation analysis to predict adaptation effort.",
            "References": "[1] Aamodt A., Plaza E. Case-based reasoning: foundational issues. AI Communications 1994.\n"
                          "[2] Eppinger S., Browning T. Design Structure Matrix Methods. MIT Press 2012.\n"
                          "[3] Menon A. Feature recognition for sheet metal. Procedia CIRP 2024.",
        },
    },
    "change_propagation_dsm.pdf": {
        "title": "Predicting Change Propagation in Progressive Die Tooling with Design Structure Matrices",
        "authors": "C. Author, D. Author",
        "year": "2024",
        "sections": {
            "Abstract": "Late design changes in progressive dies propagate across stations. We build a design structure matrix "
                        "(DSM) of 118 die components from three industrial projects and show that change propagation paths "
                        "are predicted with 0.74 F1 using a combined likelihood-impact model.",
            "1 Introduction": "Engineering changes in tooling are costly because a change in one station alters strip layout, "
                              "punch geometry and die block. We adopt the change prediction method and tailor it to dies.",
            "2 Method": "A DSM was elicited through workshops with five tool designers. Likelihood and impact were rated on a "
                        "four-point scale. Propagation paths were computed with the change prediction method up to depth three.",
            "3 Results": "Predicted paths matched 34 of 46 historical change records (F1 0.74). Misses concentrated on changes "
                         "driven by material supply rather than geometry.",
            "4 Limitations": "Three projects from one company; ratings from five designers; no inter-rater agreement was computed.",
            "5 Conclusion": "DSM-based change prediction is feasible for die tooling and complements retrieval-based reuse.",
            "References": "[1] Clarkson P., Simons C., Eckert C. Predicting change propagation in complex design. J Mech Des 2004.\n"
                          "[2] Eppinger S., Browning T. Design Structure Matrix Methods. MIT Press 2012.",
        },
    },
}


def write_pdf(path: Path, title: str, authors: str, year: str, sections: dict[str, str], repeat: int = 3) -> Path:
    doc = pymupdf.open()
    page = doc.new_page()
    y = 72
    page.insert_text((72, y), title, fontsize=18); y += 30
    page.insert_text((72, y), authors, fontsize=11); y += 16
    page.insert_text((72, y), f"Journal of Example Engineering, {year}", fontsize=10); y += 30
    for heading, body in sections.items():
        if y > 650:
            page = doc.new_page(); y = 72
        page.insert_text((72, 40), "Journal of Example Engineering — running header", fontsize=8)  # boilerplate
        page.insert_text((72, y), heading, fontsize=13); y += 20
        # body wrapped ~ 90 chars per line; repeat to make pages fill a bit
        text = (body + " ") * repeat
        words, line = text.split(), ""
        for w in words:
            if len(line) + len(w) + 1 > 90:
                page.insert_text((72, y), line, fontsize=10); y += 13; line = w
                if y > 740:
                    page.insert_text((300, 770), str(len(doc)), fontsize=9)  # page number
                    page = doc.new_page(); y = 72
                    page.insert_text((72, 40), "Journal of Example Engineering — running header", fontsize=8)
            else:
                line = (line + " " + w).strip()
        if line:
            page.insert_text((72, y), line, fontsize=10); y += 13
        y += 14
    doc.set_metadata({"title": title, "author": authors})
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(path))
    return path


def make_all(out_dir: Path, repeat: int = 3) -> list[Path]:
    return [write_pdf(out_dir / name, spec["title"], spec["authors"], spec["year"], spec["sections"], repeat=repeat)
            for name, spec in PAPERS.items()]


if __name__ == "__main__":
    import sys
    for p in make_all(Path(sys.argv[1] if len(sys.argv) > 1 else "data/sample_pdfs"), repeat=int(sys.argv[2]) if len(sys.argv) > 2 else 3):
        print(p)
