"""
Knowledge Graph (Neo4j) + Research Gap Detection. Grouped together because
gap detection is really just "query the graph, then ask the LLM to phrase
what it found."

Schema (plain Cypher, no ORM):
  (:Paper {id, title, source})
  (:Author {name})-[:AUTHORED]->(:Paper)
  (:Paper)-[:MENTIONS_CONCEPT]->(:Concept)
  (:Paper)-[:USES_METHOD]->(:Method)
  (:Paper)-[:REPORTS_METRIC {value, context}]->(:Metric)
"""
from functools import lru_cache

from neo4j import AsyncGraphDatabase

from config import settings, get_logger
from llm import ask_llm, parse_json
from models import KnowledgeExtraction, Paper, ResearchGap, ResearchGapReport

logger = get_logger(__name__)


@lru_cache
def get_driver():
    return AsyncGraphDatabase.driver(settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password))


async def ensure_constraints():
    statements = [
        "CREATE CONSTRAINT paper_id IF NOT EXISTS FOR (p:Paper) REQUIRE p.id IS UNIQUE",
        "CREATE CONSTRAINT author_name IF NOT EXISTS FOR (a:Author) REQUIRE a.name IS UNIQUE",
        "CREATE CONSTRAINT concept_name IF NOT EXISTS FOR (c:Concept) REQUIRE c.name IS UNIQUE",
        "CREATE CONSTRAINT method_name IF NOT EXISTS FOR (m:Method) REQUIRE m.name IS UNIQUE",
        "CREATE CONSTRAINT metric_name IF NOT EXISTS FOR (me:Metric) REQUIRE me.name IS UNIQUE",
    ]
    async with get_driver().session() as session:
        for s in statements:
            await session.run(s)


async def ingest_paper(paper_id: str, paper: Paper, extraction: KnowledgeExtraction) -> None:
    async with get_driver().session() as session:
        await session.run(
            "MERGE (p:Paper {id: $id}) SET p.title = $title, p.source = $source",
            id=paper_id, title=paper.title, source=paper.source,
        )

        for author in paper.authors:
            if author:
                await session.run(
                    "MERGE (a:Author {name: $name}) WITH a MATCH (p:Paper {id: $pid}) MERGE (a)-[:AUTHORED]->(p)",
                    name=author, pid=paper_id,
                )

        for entity in extraction.entities:
            label = "Concept" if entity.get("type") not in ("dataset", "model", "metric") else entity["type"].capitalize()
            rel = {"Concept": "MENTIONS_CONCEPT", "Dataset": "USES_DATASET",
                   "Model": "USES_METHOD", "Metric": "REPORTS_METRIC"}.get(label, "MENTIONS_CONCEPT")
            await session.run(
                f"MERGE (n:{label} {{name: $name}}) WITH n MATCH (p:Paper {{id: $pid}}) MERGE (p)-[:{rel}]->(n)",
                name=entity["name"], pid=paper_id,
            )

        for method in extraction.methods:
            await session.run(
                "MERGE (m:Method {name: $name}) WITH m MATCH (p:Paper {id: $pid}) MERGE (p)-[:USES_METHOD]->(m)",
                name=method["name"], pid=paper_id,
            )

        for result in extraction.results:
            await session.run(
                "MERGE (me:Metric {name: $metric}) WITH me MATCH (p:Paper {id: $pid}) "
                "MERGE (p)-[r:REPORTS_METRIC]->(me) SET r.value = $value",
                metric=result["metric"], value=result.get("value"), pid=paper_id,
            )

    logger.info("ingested paper %s into graph", paper_id)


# --- gap detection ---

GAP_SYSTEM_PROMPT = """You are a senior research scientist identifying research gaps. You'll get \
a topic and a list of concept-method combos that haven't been tried together yet, based on the \
citation graph. Respond with JSON: gaps (list of {description, supporting_paper_ids, confidence \
0.0-1.0}). Only propose gaps that are plausible given the signals - don't invent unrelated ideas."""


async def _find_underexplored_combos(paper_ids: list[str]) -> list[dict]:
    query = """
    MATCH (p:Paper)-[:MENTIONS_CONCEPT]->(c:Concept)
    WHERE p.id IN $paper_ids
    WITH c, count(DISTINCT p) AS concept_count
    WHERE concept_count >= 2
    MATCH (m:Method)<-[:USES_METHOD]-(p2:Paper)
    WHERE p2.id IN $paper_ids
    WITH c, concept_count, m, count(DISTINCT p2) AS method_count
    WHERE method_count >= 2
    OPTIONAL MATCH (c)<-[:MENTIONS_CONCEPT]-(p3:Paper)-[:USES_METHOD]->(m)
    WHERE p3.id IN $paper_ids
    WITH c, m, concept_count, method_count, count(DISTINCT p3) AS co_occurrence
    WHERE co_occurrence = 0
    RETURN c.name AS concept, m.name AS method, concept_count, method_count
    ORDER BY concept_count + method_count DESC LIMIT 15
    """
    async with get_driver().session() as session:
        result = await session.run(query, paper_ids=paper_ids)
        return [record.data() async for record in result]


async def detect_gaps(project_id: str, paper_ids: list[str], topic: str) -> ResearchGapReport:
    signals = await _find_underexplored_combos(paper_ids)
    if not signals:
        return ResearchGapReport(project_id=project_id, gaps=[])

    prompt = (
        f"Topic: {topic}\n\nUnderexplored combos:\n" +
        "\n".join(f"- '{s['concept']}' (in {s['concept_count']} papers) never combined with "
                  f"method '{s['method']}' (in {s['method_count']} papers)" for s in signals) +
        f"\n\nPaper IDs available to cite: {paper_ids}"
    )
    raw = await ask_llm(GAP_SYSTEM_PROMPT, prompt, json_mode=True)
    data = parse_json(raw)
    gaps = [ResearchGap(**g) for g in data.get("gaps", [])]
    logger.info("found %d gaps for project %s", len(gaps), project_id)
    return ResearchGapReport(project_id=project_id, gaps=gaps)
