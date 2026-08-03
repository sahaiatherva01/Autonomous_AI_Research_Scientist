"""
Everything about finding stuff: papers (arxiv/semantic scholar/crossref/
openalex), datasets (huggingface/papers with code), and downloading the PDFs
we find. Grouped together since they're all "go fetch something from the
web" and it felt silly to split into 3 files.
"""
import asyncio
import re
from datetime import date
from pathlib import Path

import arxiv
import httpx

from auth import get_supabase_admin
from config import settings, get_logger
from database import mark_download
from models import DatasetCandidate, Paper

logger = get_logger(__name__)


def _norm_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", title.lower())


async def search_arxiv(query: str, max_results: int = 15) -> list[Paper]:
    def _run():
        s = arxiv.Search(query=query, max_results=max_results, sort_by=arxiv.SortCriterion.Relevance)
        return [
            Paper(external_id=r.get_short_id(), source="arxiv", title=r.title.strip(),
                  authors=[a.name for a in r.authors], abstract=r.summary.strip(),
                  published_at=r.published.date() if r.published else None,
                  pdf_url=r.pdf_url, doi=r.doi, raw_metadata={"categories": r.categories})
            for r in s.results()
        ]
    return await asyncio.to_thread(_run)


async def search_semantic_scholar(query: str, max_results: int = 15) -> list[Paper]:
    headers = {"x-api-key": settings.semantic_scholar_api_key} if settings.semantic_scholar_api_key else {}
    params = {"query": query, "limit": max_results,
              "fields": "title,abstract,authors,externalIds,openAccessPdf,publicationDate"}
    async with httpx.AsyncClient(timeout=20) as client:
        resp = await client.get("https://api.semanticscholar.org/graph/v1/paper/search", params=params, headers=headers)
        resp.raise_for_status()
        data = resp.json()

    papers = []
    for item in data.get("data", []):
        published = date.fromisoformat(item["publicationDate"]) if item.get("publicationDate") else None
        papers.append(Paper(
            external_id=item["paperId"], source="semantic_scholar", title=item.get("title", "").strip(),
            authors=[a.get("name", "") for a in item.get("authors", [])], abstract=item.get("abstract"),
            published_at=published, pdf_url=(item.get("openAccessPdf") or {}).get("url"),
            doi=(item.get("externalIds") or {}).get("DOI"), raw_metadata=item,
        ))
    return papers


async def search_crossref(query: str, max_results: int = 15) -> list[Paper]:
    params = {"query": query, "rows": max_results, "mailto": settings.crossref_mailto}
    async with httpx.AsyncClient(timeout=20) as client:
        resp = await client.get("https://api.crossref.org/works", params=params)
        resp.raise_for_status()
        data = resp.json()

    papers = []
    for item in data.get("message", {}).get("items", []):
        parts = (item.get("published") or {}).get("date-parts", [[None]])[0]
        published = None
        if parts and parts[0]:
            try:
                published = date(parts[0], parts[1] if len(parts) > 1 else 1, parts[2] if len(parts) > 2 else 1)
            except ValueError:
                published = date(parts[0], 1, 1)
        papers.append(Paper(
            external_id=item.get("DOI", ""), source="crossref", title=(item.get("title") or [""])[0].strip(),
            authors=[f"{a.get('given', '')} {a.get('family', '')}".strip() for a in item.get("author", [])],
            abstract=item.get("abstract"), published_at=published, doi=item.get("DOI"), raw_metadata=item,
        ))
    return papers


async def search_openalex(query: str, max_results: int = 15) -> list[Paper]:
    async with httpx.AsyncClient(timeout=20) as client:
        resp = await client.get("https://api.openalex.org/works", params={"search": query, "per_page": max_results})
        resp.raise_for_status()
        data = resp.json()

    papers = []
    for item in data.get("results", []):
        oa = item.get("open_access") or {}
        papers.append(Paper(
            external_id=item.get("id", "").rsplit("/", 1)[-1], source="openalex",
            title=item.get("title") or item.get("display_name") or "",
            authors=[(a.get("author") or {}).get("display_name", "") for a in item.get("authorships", [])],
            published_at=date.fromisoformat(item["publication_date"]) if item.get("publication_date") else None,
            pdf_url=oa.get("oa_url"), doi=(item.get("doi") or "").replace("https://doi.org/", "") or None,
            raw_metadata=item,
        ))
    return papers


def dedupe_papers(papers: list[Paper]) -> list[Paper]:
    seen_dois, seen_titles, unique = set(), set(), []
    for p in papers:
        doi_key = p.doi.lower() if p.doi else None
        title_key = _norm_title(p.title)
        if doi_key and doi_key in seen_dois:
            continue
        if title_key in seen_titles:
            continue
        if doi_key:
            seen_dois.add(doi_key)
        seen_titles.add(title_key)
        unique.append(p)
    return unique


async def search_all_sources(query: str, max_per_source: int = 15) -> list[Paper]:
    tasks = [search_arxiv(query, max_per_source), search_semantic_scholar(query, max_per_source),
             search_crossref(query, max_per_source), search_openalex(query, max_per_source)]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    papers = []
    for name, result in zip(["arxiv", "semantic_scholar", "crossref", "openalex"], results):
        if isinstance(result, Exception):
            logger.warning("search source %s failed: %s", name, result)
            continue
        papers.extend(result)
    return dedupe_papers(papers)


async def search_for_plan(search_queries: list[str], max_per_source: int = 15) -> list[Paper]:
    all_papers = []
    for q in search_queries:
        all_papers.extend(await search_all_sources(q, max_per_source))
    return dedupe_papers(all_papers)


# --- datasets ---

async def search_huggingface_datasets(query: str, limit: int = 10) -> list[DatasetCandidate]:
    async with httpx.AsyncClient(timeout=20) as client:
        resp = await client.get("https://huggingface.co/api/datasets",
                                 params={"search": query, "limit": limit, "sort": "downloads"})
        resp.raise_for_status()
        data = resp.json()
    return [DatasetCandidate(name=item["id"], source="huggingface", description=None,
                              url=f"https://huggingface.co/datasets/{item['id']}") for item in data]


async def search_papers_with_code_datasets(query: str, limit: int = 10) -> list[DatasetCandidate]:
    async with httpx.AsyncClient(timeout=20) as client:
        resp = await client.get("https://paperswithcode.com/api/v1/datasets/",
                                 params={"q": query, "items_per_page": limit})
        resp.raise_for_status()
        data = resp.json()
    return [DatasetCandidate(name=item["name"], source="papers_with_code", description=item.get("full_name"),
                              url=item.get("url") or f"https://paperswithcode.com/dataset/{item['id']}")
            for item in data.get("results", [])]


async def discover_datasets(query: str, limit_per_source: int = 10) -> list[DatasetCandidate]:
    results = []
    for name, coro in [("huggingface", search_huggingface_datasets(query, limit_per_source)),
                        ("papers_with_code", search_papers_with_code_datasets(query, limit_per_source))]:
        try:
            results.extend(await coro)
        except Exception as exc:
            logger.warning("dataset search %s failed: %s", name, exc)
    return results


# --- downloading pdfs ---

_MAX_CONCURRENT_DOWNLOADS = 5


async def _download_one(paper_id: str, pdf_url: str | None, sem: asyncio.Semaphore) -> None:
    if not pdf_url:
        mark_download(paper_id, "skipped_no_pdf")
        return

    async with sem:
        mark_download(paper_id, "downloading")
        try:
            async with httpx.AsyncClient(timeout=60, follow_redirects=True) as client:
                resp = await client.get(pdf_url)
                resp.raise_for_status()
                content = resp.content
        except Exception as exc:
            logger.warning("download failed for %s: %s", paper_id, exc)
            mark_download(paper_id, "failed", error=str(exc))
            return

        storage_path = f"{paper_id}.pdf"
        try:
            if settings.supabase_url and settings.supabase_service_role_key:
                get_supabase_admin().storage.from_(settings.storage_bucket).upload(
                    storage_path, content, {"content-type": "application/pdf", "upsert": "true"})
            else:
                local_dir = Path(settings.local_upload_dir)
                local_dir.mkdir(parents=True, exist_ok=True)
                (local_dir / storage_path).write_bytes(content)
        except Exception as exc:
            logger.error("storage write failed for %s: %s", paper_id, exc)
            mark_download(paper_id, "failed", error=str(exc))
            return

        mark_download(paper_id, "downloaded", storage_path=storage_path)
        logger.info("downloaded %s -> %s", paper_id, storage_path)


async def download_papers(papers_with_ids: list[tuple[str, Paper]]) -> None:
    sem = asyncio.Semaphore(_MAX_CONCURRENT_DOWNLOADS)
    await asyncio.gather(*[_download_one(pid, p.pdf_url, sem) for pid, p in papers_with_ids])
