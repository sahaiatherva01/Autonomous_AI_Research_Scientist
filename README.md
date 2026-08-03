# Autonomous AI Research Scientist

A multi-agent system that tries to automate the research process end to end:
give it a topic, and it plans a literature review, finds and reads papers,
builds a knowledge graph out of them, spots gaps in the literature, turns
gaps into testable hypotheses, designs + runs + evaluates experiments for
them, and writes up a draft paper with citations and a peer-review-style
critique.

Built as a portfolio project - not trying to be enterprise software, just
trying to be a complete, working thing.

## Stack
FastAPI + vanilla JS frontend, LangGraph for the agent loops, Supabase
(Postgres/Auth/Storage), Neo4j for the knowledge graph, Redis for agent
memory, FAISS for novelty checking against paper embeddings, and pluggable
LLM support (OpenAI/Claude/Gemini/local models).

## How it's organized
Everything is a flat file at the top level rather than split into a deep
package tree - each file is one part of the pipeline:

| File | What it does |
|---|---|
| `main.py` | FastAPI app + routes |
| `config.py` | settings + logging |
| `auth.py` | Supabase Auth (signup/login/JWT check) |
| `models.py` | every Pydantic model used across the project |
| `database.py` | all the Supabase queries |
| `llm.py` | talks to whichever LLM/embedding provider is configured |
| `planner.py` | turns a topic into a research plan |
| `search.py` | finds papers (arxiv/S2/crossref/openalex), finds datasets, downloads PDFs |
| `parsing.py` | PDF -> text/sections, then LLM knowledge extraction |
| `graph.py` | Neo4j ingestion + gap detection |
| `hypotheses.py` | gap -> hypothesis, plus novelty checking against a FAISS index |
| `experiments.py` | plan -> generate code -> run -> evaluate -> reflect -> retry loop |
| `writing.py` | citations, paper drafting, peer review |
| `memory.py` | short-term (Redis) + long-term (Postgres) agent memory |
| `viz.py` | charts from experiment results |
| `frontend/` | plain HTML/CSS/JS dashboard |
| `tests/` | pytest, mocked LLM/DB calls so no live credentials needed |

## Setup
```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in your Supabase / Neo4j / LLM keys
```
Paste `schema.sql` into the Supabase SQL editor. Start Neo4j and Redis
however you normally would (a local install or Docker both work - not
including a docker-compose file here since it's one more thing to maintain
for local-only services).

## Run
```bash
uvicorn main:app --reload
```
Then open `frontend/index.html` in a browser (or serve it with
`python -m http.server` from inside `frontend/`).

## Test
```bash
pytest
```

## What's wired up vs. what's just written
`/plan`, `/search`, `/download`, and `/gaps` are real routes in `main.py`.
Everything past gap detection - `hypotheses.py`, `experiments.py`,
`writing.py` - is written and unit-tested but not yet hooked up to routes,
since chaining ~15 more LLM-driven steps into one pipeline that can actually
recover from a failure partway through felt like it deserved its own pass
rather than getting bolted on at the end of this one. Right now you'd call
those functions directly (e.g. from a script or a notebook) to run the rest
of the pipeline on a project's gap report.

## Known limitations
- No sandboxing beyond a subprocess timeout for generated experiment code -
  fine for code you've looked at, not for anything untrusted.
- No rate-limit handling for Semantic Scholar / Papers with Code.
- Novelty checking only helps once there are actually papers embedded into
  the FAISS index for a project - it's not pulling from a global corpus.
- Nothing here has been run against live credentials (no network in the
  environment I built this in) - syntax-checked, and the mocked unit tests
  pass, but treat first real runs as a debugging session.
