"""
All the Pydantic data models used across the project, in one place so it's
easy to see the whole data shape at a glance.
"""
from datetime import date, datetime
from typing import Any

from pydantic import BaseModel, Field


# --- core research pipeline ---

class ResearchPlanStep(BaseModel):
    title: str
    description: str
    depends_on: list[str] = Field(default_factory=list)


class ResearchPlan(BaseModel):
    topic: str
    objectives: list[str]
    steps: list[ResearchPlanStep]
    search_queries: list[str]


class ResearchProject(BaseModel):
    id: str | None = None
    owner_id: str
    topic: str
    description: str | None = None
    status: str = "planning"
    plan: ResearchPlan | None = None


class Paper(BaseModel):
    id: str | None = None
    external_id: str
    source: str  # arxiv | semantic_scholar | crossref | openalex
    title: str
    authors: list[str] = Field(default_factory=list)
    abstract: str | None = None
    published_at: date | None = None
    pdf_url: str | None = None
    doi: str | None = None
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


class ParsedSection(BaseModel):
    heading: str
    text: str
    order: int


class ParsedDocument(BaseModel):
    paper_id: str
    sections: list[ParsedSection]
    full_text: str
    parser: str = "pymupdf"


class KnowledgeExtraction(BaseModel):
    paper_id: str
    entities: list[dict] = Field(default_factory=list)   # {type, name}
    claims: list[dict] = Field(default_factory=list)     # {claim, evidence_span}
    methods: list[dict] = Field(default_factory=list)    # {name, description}
    results: list[dict] = Field(default_factory=list)    # {metric, value, context}


class ResearchGap(BaseModel):
    description: str
    supporting_paper_ids: list[str]
    confidence: float


class ResearchGapReport(BaseModel):
    project_id: str
    gaps: list[ResearchGap]
    generated_at: datetime | None = None


# --- hypothesis -> experiment -> paper ---

class Hypothesis(BaseModel):
    gap_description: str
    statement: str
    independent_variables: list[str]
    dependent_variables: list[str]
    expected_outcome: str
    rationale: str
    supporting_paper_ids: list[str] = Field(default_factory=list)


class DatasetCandidate(BaseModel):
    name: str
    source: str  # huggingface | papers_with_code
    description: str | None
    url: str


class ExperimentProtocol(BaseModel):
    hypothesis_statement: str
    dataset_name: str
    setup_steps: list[str]
    metrics: list[str]
    baseline_description: str
    success_criteria: str
    estimated_runtime_minutes: int


class ExperimentRunResult(BaseModel):
    run_id: str
    exit_code: int
    stdout: str
    stderr: str
    metrics: dict | None
    timed_out: bool


class EvaluationResult(BaseModel):
    run_id: str
    supported: bool
    summary: str
    confidence: float


class Reflection(BaseModel):
    hypothesis_statement: str
    diagnosis: str
    revisions: list[str]
    should_retry: bool


class PaperDraft(BaseModel):
    title: str
    sections: dict[str, str]
    bibliography_bibtex: str


class PaperReview(BaseModel):
    title: str
    scores: dict  # novelty, soundness, clarity, significance (1-5 each)
    strengths: list[str]
    weaknesses: list[str]
    section_feedback: dict[str, str]
    recommendation: str
