"""
Hypothesis Generator + Novelty Checker. Turns gaps into testable hypotheses,
then checks each hypothesis against a FAISS index of paper abstracts to see
if it's actually novel (low similarity to existing work) or already covered.

Uses a plain in-memory FAISS index saved to disk (./vector_store/papers.index)
- fine for one machine, one research corpus at a time. Would need swapping
for something like Qdrant if this ever needs to scale to many users/corpora
at once, per the original stack notes.
"""
from pathlib import Path

import faiss
import numpy as np
from pydantic import BaseModel

from config import get_logger
from llm import ask_llm, embed_text, parse_json
from models import Hypothesis, ResearchGap, ResearchGapReport

logger = get_logger(__name__)

MIN_GAP_CONFIDENCE = 0.4
EMBED_DIM = 1536  # text-embedding-3-small

HYPOTHESIS_PROMPT = """Turn this research gap into one concrete, testable hypothesis. Respond \
with JSON: statement (falsifiable claim), independent_variables (list), dependent_variables \
(list), expected_outcome (string), rationale (string)."""


async def _hypothesis_from_gap(gap: ResearchGap, topic: str) -> Hypothesis:
    raw = await ask_llm(HYPOTHESIS_PROMPT, f"Topic: {topic}\nGap: {gap.description}", json_mode=True)
    data = parse_json(raw)
    return Hypothesis(gap_description=gap.description, supporting_paper_ids=gap.supporting_paper_ids, **data)


async def generate_hypotheses(report: ResearchGapReport, topic: str) -> list[Hypothesis]:
    candidates = [g for g in report.gaps if g.confidence >= MIN_GAP_CONFIDENCE]
    hypotheses = []
    for gap in candidates:
        try:
            hypotheses.append(await _hypothesis_from_gap(gap, topic))
        except Exception as exc:
            logger.warning("hypothesis generation failed for %r: %s", gap.description, exc)
    return hypotheses


# --- novelty check (tiny FAISS wrapper, kept in this file since it's only used here) ---

class NoveltyResult(BaseModel):
    hypothesis_statement: str
    novelty_score: float
    most_similar_paper_id: str | None
    most_similar_paper_title: str | None


class PaperIndex:
    def __init__(self, path: str = "./vector_store/papers.index"):
        self.path = Path(path)
        self.meta_path = self.path.with_suffix(".meta.npy")
        self.index = faiss.IndexFlatIP(EMBED_DIM)
        self.meta: list[dict] = []
        if self.path.exists():
            self.index = faiss.read_index(str(self.path))
            self.meta = list(np.load(self.meta_path, allow_pickle=True))

    async def add_papers(self, papers, paper_ids):
        vectors = await embed_text([f"{p.title}\n{p.abstract or ''}" for p in papers])
        arr = np.array(vectors, dtype="float32")
        faiss.normalize_L2(arr)
        self.index.add(arr)
        self.meta.extend({"paper_id": pid, "title": p.title} for pid, p in zip(paper_ids, papers))
        self.save()

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.path))
        np.save(self.meta_path, np.array(self.meta, dtype=object))

    async def check_novelty(self, hypothesis: Hypothesis) -> NoveltyResult:
        if self.index.ntotal == 0:
            return NoveltyResult(hypothesis_statement=hypothesis.statement, novelty_score=1.0,
                                  most_similar_paper_id=None, most_similar_paper_title=None)

        [vector] = await embed_text([f"{hypothesis.statement}\n{hypothesis.rationale}"])
        arr = np.array([vector], dtype="float32")
        faiss.normalize_L2(arr)
        scores, indices = self.index.search(arr, 1)
        idx, similarity = int(indices[0][0]), float(scores[0][0])

        return NoveltyResult(
            hypothesis_statement=hypothesis.statement,
            novelty_score=round(1.0 - similarity, 4),
            most_similar_paper_id=self.meta[idx]["paper_id"],
            most_similar_paper_title=self.meta[idx]["title"],
        )
