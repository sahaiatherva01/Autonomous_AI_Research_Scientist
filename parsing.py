"""
PDF Parser + Knowledge Extraction. PyMuPDF is the default text extractor,
falling back to pdfplumber if it returns almost nothing. GROBID is supported
as an optional, more accurate alternative but it needs its own server running
so it's off by default (use_grobid=True to turn it on).
"""
import re

import fitz  # pymupdf
import httpx
import pdfplumber

from config import settings, get_logger
from llm import ask_llm, parse_json
from models import KnowledgeExtraction, ParsedDocument, ParsedSection

logger = get_logger(__name__)

_HEADING = re.compile(r"^(abstract|introduction|related work|methods?|methodology|"
                       r"experiments?|results?|discussion|conclusion|references)\b", re.I)


def _extract_pymupdf(pdf_bytes: bytes):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    full_text, sections = [], []
    heading, buf, order = "front_matter", [], 0

    for page in doc:
        for line in page.get_text("text").split("\n"):
            line = line.strip()
            if not line:
                continue
            full_text.append(line)
            if _HEADING.match(line) and len(line) < 60:
                if buf:
                    sections.append(ParsedSection(heading=heading, text="\n".join(buf), order=order))
                    order += 1
                heading, buf = line.lower(), []
            else:
                buf.append(line)

    if buf:
        sections.append(ParsedSection(heading=heading, text="\n".join(buf), order=order))
    doc.close()
    return "\n".join(full_text), sections


def _extract_pdfplumber(pdf_bytes: bytes):
    import io
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        full_text = "\n".join((page.extract_text() or "") for page in pdf.pages)
    return full_text, [ParsedSection(heading="full_document", text=full_text, order=0)]


async def _extract_grobid(pdf_bytes: bytes):
    async with httpx.AsyncClient(timeout=120) as client:
        resp = await client.post(f"{settings.grobid_url}/api/processFulltextDocument",
                                  files={"input": ("paper.pdf", pdf_bytes, "application/pdf")})
        resp.raise_for_status()
        tei = resp.text

    div_re = re.compile(r"<div[^>]*>\s*<head[^>]*>(.*?)</head>(.*?)</div>", re.S)
    strip_tags = re.compile(r"<[^>]+>")
    sections = []
    for order, m in enumerate(div_re.finditer(tei)):
        heading = strip_tags.sub("", m.group(1)).strip().lower() or f"section_{order}"
        text = strip_tags.sub(" ", m.group(2)).strip()
        if text:
            sections.append(ParsedSection(heading=heading, text=text, order=order))
    return "\n".join(s.text for s in sections), sections


async def parse_pdf(paper_id: str, pdf_bytes: bytes, use_grobid: bool = False) -> ParsedDocument:
    parser = "pymupdf"
    try:
        if use_grobid:
            full_text, sections = await _extract_grobid(pdf_bytes)
            parser = "grobid"
        else:
            full_text, sections = _extract_pymupdf(pdf_bytes)
            if len(full_text.strip()) < 200:
                full_text, sections = _extract_pdfplumber(pdf_bytes)
                parser = "pdfplumber"
    except Exception as exc:
        logger.warning("parser failed for %s (%s), falling back to pdfplumber: %s", paper_id, parser, exc)
        full_text, sections = _extract_pdfplumber(pdf_bytes)
        parser = "pdfplumber"

    return ParsedDocument(paper_id=paper_id, sections=sections, full_text=full_text, parser=parser)


# --- knowledge extraction ---

EXTRACTION_PROMPT = """Extract structured knowledge from this paper section. Respond with JSON: \
entities (list of {type, name}, type in [concept, dataset, model, metric, organization]), \
claims (list of {claim, evidence_span}), methods (list of {name, description}), \
results (list of {metric, value, context}). Only extract what's actually there."""


async def _extract_section(heading: str, text: str) -> dict:
    try:
        raw = await ask_llm(EXTRACTION_PROMPT, f"Section: {heading}\n\n{text[:6000]}", json_mode=True)
        return parse_json(raw)
    except Exception as exc:
        logger.warning("extraction failed for section %r: %s", heading, exc)
        return {"entities": [], "claims": [], "methods": [], "results": []}


async def extract_knowledge(document: ParsedDocument) -> KnowledgeExtraction:
    relevant = [s for s in document.sections if len(s.text.strip()) >= 80]
    entities, claims, methods, results, seen = [], [], [], [], set()

    for section in relevant:
        data = await _extract_section(section.heading, section.text)
        for e in data.get("entities", []):
            key = (e.get("type", ""), e.get("name", "").lower())
            if key not in seen:
                seen.add(key)
                entities.append(e)
        claims.extend(data.get("claims", []))
        methods.extend(data.get("methods", []))
        results.extend(data.get("results", []))

    return KnowledgeExtraction(paper_id=document.paper_id, entities=entities, claims=claims,
                                methods=methods, results=results)
