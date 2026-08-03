"""
All the Supabase queries in one place, as plain functions (no repository
classes - didn't feel like it was buying much for a project this size).
Everything here uses the service-role client since it all runs server-side.
"""
from datetime import datetime, timezone

from auth import get_supabase_admin
from models import KnowledgeExtraction, Paper, ParsedDocument, ResearchGapReport, ResearchProject


# --- projects ---

def create_project(project: ResearchProject) -> dict:
    db = get_supabase_admin()
    payload = project.model_dump(exclude={"id"}, mode="json")
    return db.table("research_projects").insert(payload).execute().data[0]


def get_project(project_id: str) -> dict | None:
    db = get_supabase_admin()
    result = db.table("research_projects").select("*").eq("id", project_id).execute()
    return result.data[0] if result.data else None


def list_projects(owner_id: str) -> list[dict]:
    db = get_supabase_admin()
    result = db.table("research_projects").select("*").eq("owner_id", owner_id).order("created_at", desc=True).execute()
    return result.data


def save_plan(project_id: str, plan: dict) -> None:
    db = get_supabase_admin()
    db.table("research_projects").update({"plan": plan, "status": "searching"}).eq("id", project_id).execute()


# --- papers ---

def save_papers(papers: list[Paper]) -> list[dict]:
    if not papers:
        return []
    db = get_supabase_admin()
    payload = [p.model_dump(exclude={"id"}, mode="json") for p in papers]
    return db.table("papers").upsert(payload, on_conflict="source,external_id").execute().data


def link_paper_to_project(project_id: str, paper_id: str) -> None:
    db = get_supabase_admin()
    db.table("project_papers").upsert({"project_id": project_id, "paper_id": paper_id}).execute()


def papers_for_project(project_id: str) -> list[dict]:
    db = get_supabase_admin()
    result = db.table("project_papers").select("papers(*)").eq("project_id", project_id).execute()
    return [row["papers"] for row in result.data]


# --- downloads ---

def mark_download(paper_id: str, status: str, storage_path: str | None = None, error: str | None = None) -> None:
    db = get_supabase_admin()
    existing = db.table("paper_downloads").select("id").eq("paper_id", paper_id).execute()
    payload = {"paper_id": paper_id, "status": status, "storage_path": storage_path, "error_message": error}
    if existing.data:
        db.table("paper_downloads").update(payload).eq("paper_id", paper_id).execute()
    else:
        db.table("paper_downloads").insert(payload).execute()


# --- parsed docs / knowledge extraction ---

def save_parsed_document(doc: ParsedDocument) -> dict:
    db = get_supabase_admin()
    return db.table("parsed_documents").insert(doc.model_dump(mode="json")).execute().data[0]


def save_extraction(extraction: KnowledgeExtraction) -> dict:
    db = get_supabase_admin()
    return db.table("knowledge_extractions").insert(extraction.model_dump(mode="json")).execute().data[0]


# --- gaps ---

def save_gap_report(report: ResearchGapReport) -> dict:
    db = get_supabase_admin()
    payload = report.model_dump(exclude={"generated_at"}, mode="json")
    return db.table("research_gap_reports").insert(payload).execute().data[0]
