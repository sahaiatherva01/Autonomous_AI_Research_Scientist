"""
Citation Engine + Paper Writer + Reviewer Agent. Citations are built first
since the writer needs bibtex keys ready before it drafts prose (referencing
them mid-sentence), and the reviewer just critiques whatever the writer
produces - so all three naturally chain together in one file.
"""
import re

from config import get_logger
from llm import ask_llm, parse_json
from models import EvaluationResult, ExperimentProtocol, ExperimentRunResult, Hypothesis, Paper, PaperDraft, PaperReview

logger = get_logger(__name__)


# --- citations ---

def _bibtex_key(paper: Paper) -> str:
    author = (paper.authors[0].split()[-1] if paper.authors else "anon").lower()
    year = paper.published_at.year if paper.published_at else "nd"
    first_word = re.sub(r"[^a-zA-Z]", "", (paper.title.split() or [""])[0]).lower()
    return f"{author}{year}{first_word}"


def paper_to_bibtex(paper: Paper) -> str:
    key = _bibtex_key(paper)
    authors = " and ".join(paper.authors) if paper.authors else "Unknown"
    year = paper.published_at.year if paper.published_at else "n.d."
    fields = [f"  author = {{{authors}}}", f"  title = {{{paper.title}}}", f"  year = {{{year}}}"]
    if paper.doi:
        fields.append(f"  doi = {{{paper.doi}}}")
    entry_type = "article" if paper.source in ("crossref", "openalex") else "misc"
    return f"@{entry_type}{{{key},\n" + ",\n".join(fields) + "\n}"


def build_bibliography(papers: list[Paper]) -> tuple[str, dict[str, str]]:
    entries, key_map = [], {}
    for p in papers:
        entries.append(paper_to_bibtex(p))
        key_map[p.id or p.external_id] = _bibtex_key(p)
    return "\n\n".join(entries), key_map


def cite(paper_id: str, key_map: dict[str, str]) -> str:
    key = key_map.get(paper_id)
    return f"\\cite{{{key}}}" if key else "[citation needed]"


# --- paper writer ---

SECTION_PROMPTS = {
    "introduction": "Write the Introduction: motivate the problem, state the hypothesis, summarize the contribution. 2-4 paragraphs.",
    "related_work": "Write Related Work, citing prior papers with \\cite{key} where relevant. 2-3 paragraphs.",
    "methodology": "Write Methodology: describe the experiment precisely enough to reproduce. 2-3 paragraphs.",
    "results": "Write Results: describe metrics and whether they support the hypothesis, using [FIGURE: metric_name] placeholders. 1-2 paragraphs.",
    "conclusion": "Write Conclusion: summarize findings, limitations, future work. 1-2 paragraphs.",
}

WRITER_SYSTEM = "You are an academic paper writer. Write only the requested section's prose, no headers."


async def write_paper(hypothesis: Hypothesis, protocol: ExperimentProtocol, run: ExperimentRunResult,
                       evaluation: EvaluationResult, reviewed_papers: list[Paper]) -> PaperDraft:
    bibtex, key_map = build_bibliography(reviewed_papers)
    context = (
        f"Hypothesis: {hypothesis.statement}\nRationale: {hypothesis.rationale}\n"
        f"Protocol: {protocol.model_dump()}\nMetrics: {run.metrics}\n"
        f"Evaluation: supported={evaluation.supported}, {evaluation.summary}\n"
        f"Prior papers: " + "; ".join(f"{p.title} [{cite(p.id or p.external_id, key_map)}]" for p in reviewed_papers[:10])
    )

    sections = {}
    for name, instruction in SECTION_PROMPTS.items():
        try:
            sections[name] = await ask_llm(WRITER_SYSTEM, f"{instruction}\n\nContext:\n{context}")
        except Exception as exc:
            logger.warning("failed to write section %s: %s", name, exc)
            sections[name] = ""

    title = await ask_llm("You write concise academic paper titles. Title only, no quotes.",
                           f"Hypothesis: {hypothesis.statement}")
    return PaperDraft(title=title.strip(), sections=sections, bibliography_bibtex=bibtex)


# --- reviewer ---

REVIEW_PROMPT = """You are a rigorous peer reviewer for an ML venue. Respond with JSON: \
scores (object: novelty, soundness, clarity, significance, each 1-5), strengths (list), \
weaknesses (list), section_feedback (object of section name -> short critique), \
recommendation (accept | weak_accept | weak_reject | reject)."""


async def review_paper(draft: PaperDraft) -> PaperReview:
    sections_text = "\n\n".join(f"## {name}\n{text}" for name, text in draft.sections.items())
    raw = await ask_llm(REVIEW_PROMPT, f"Title: {draft.title}\n\n{sections_text}", json_mode=True)
    data = parse_json(raw)
    return PaperReview(title=draft.title, **data)
