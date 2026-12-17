"""PaperLens — offline-first research paper analysis: retrieval-augmented Q&A with page
citations, structured breakdowns, critical reviews, quizzes and cross-paper comparison."""
from .config import Settings
from .engine import Engine

__all__ = ["Settings", "Engine"]
__version__ = "0.1.0"
