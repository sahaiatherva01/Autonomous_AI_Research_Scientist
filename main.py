"""
FastAPI app. Run with: uvicorn main:app --reload

Routes cover the core pipeline (plan -> search -> download -> detect gaps).
Modules past that (hypothesis generation through paper review) are written
and tested as plain functions - see planner.py / hypothesis.py / experiments.py
/ writing.py - but aren't wired into HTTP routes yet. Chaining all of them
into one resumable pipeline (so a failure halfway through doesn't lose earlier
work) felt like its own module rather than something to bolt on here quietly.
"""
from contextlib import asynccontextmanager

from fastapi import APIRouter, Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from auth import CurrentUser, get_current_user, get_supabase_admin
from auth import router as auth_router
from config import setup_logging, get_logger
from database import (
    create_project, get_project, link_paper_to_project, list_projects,
    papers_for_project, save_gap_report, save_papers, save_plan,
)
from graph import detect_gaps, ensure_constraints
from models import Paper, ResearchProject
from planner import generate_research_plan
from search import download_papers, search_for_plan

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    logger.info("starting up")
    try:
        await ensure_constraints()
    except Exception as exc:
        logger.warning("couldn't reach neo4j at startup (continuing): %s", exc)
    yield


app = FastAPI(title="Autonomous AI Research Scientist", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.include_router(auth_router)

projects_router = APIRouter(prefix="/projects", tags=["projects"])


@projects_router.post("")
async def create_project_route(topic: str, description: str | None = None, user: CurrentUser = Depends(get_current_user)):
    return create_project(ResearchProject(owner_id=user.id, topic=topic, description=description))


@projects_router.get("")
async def list_projects_route(user: CurrentUser = Depends(get_current_user)):
    return list_projects(user.id)


@projects_router.get("/{project_id}")
async def get_project_route(project_id: str, user: CurrentUser = Depends(get_current_user)):
    project = get_project(project_id)
    if not project:
        raise HTTPException(404, "project not found")
    return project


@projects_router.post("/{project_id}/plan")
async def plan_route(project_id: str, user: CurrentUser = Depends(get_current_user)):
    project = get_project(project_id)
    if not project:
        raise HTTPException(404, "project not found")
    plan = await generate_research_plan(project["topic"], project.get("description"))
    save_plan(project_id, plan.model_dump(mode="json"))
    return {"project_id": project_id, "plan": plan.model_dump(mode="json")}


@projects_router.post("/{project_id}/search")
async def search_route(project_id: str, user: CurrentUser = Depends(get_current_user)):
    project = get_project(project_id)
    if not project or not project.get("plan"):
        raise HTTPException(400, "run /plan first")
    papers = await search_for_plan(project["plan"]["search_queries"])
    saved = save_papers(papers)
    for row in saved:
        link_paper_to_project(project_id, row["id"])
    return {"project_id": project_id, "papers_found": len(saved)}


@projects_router.post("/{project_id}/download")
async def download_route(project_id: str, user: CurrentUser = Depends(get_current_user)):
    linked = papers_for_project(project_id)
    pairs = [(row["id"], Paper(**{**row, "id": None})) for row in linked]
    await download_papers(pairs)
    return {"project_id": project_id, "papers_queued": len(pairs)}


@projects_router.post("/{project_id}/gaps")
async def gaps_route(project_id: str, user: CurrentUser = Depends(get_current_user)):
    project = get_project(project_id)
    if not project:
        raise HTTPException(404, "project not found")
    linked = papers_for_project(project_id)
    report = await detect_gaps(project_id, [row["id"] for row in linked], project["topic"])
    return save_gap_report(report)


app.include_router(projects_router)


@app.get("/health")
async def health():
    return {"status": "ok"}
