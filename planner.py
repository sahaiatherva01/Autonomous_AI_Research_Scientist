"""
Research Planner Agent - turns a topic into a structured plan (objectives,
steps, and search queries for the paper search step). Small LangGraph graph
so a revision loop can be added later without restructuring the caller.
"""
from langgraph.graph import END, StateGraph

from config import get_logger
from llm import ask_llm, parse_json
from models import ResearchPlan

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are a research planning assistant. Given a topic, produce a plan a \
grad student could follow. Respond with JSON: objectives (list of strings), steps (list of \
{title, description, depends_on}), search_queries (5-8 queries for academic search engines)."""


async def _draft(state: dict) -> dict:
    prompt = f"Topic: {state['topic']}\nContext: {state.get('description') or 'none'}"
    raw = await ask_llm(SYSTEM_PROMPT, prompt, json_mode=True)
    return {**state, "raw": raw}


async def _validate(state: dict) -> dict:
    data = parse_json(state["raw"])
    plan = ResearchPlan(topic=state["topic"], objectives=data["objectives"],
                         steps=data["steps"], search_queries=data["search_queries"])
    return {**state, "plan": plan}


def _build_graph():
    g = StateGraph(dict)
    g.add_node("draft", _draft)
    g.add_node("validate", _validate)
    g.set_entry_point("draft")
    g.add_edge("draft", "validate")
    g.add_edge("validate", END)
    return g.compile()


async def generate_research_plan(topic: str, description: str | None = None) -> ResearchPlan:
    graph = _build_graph()
    result = await graph.ainvoke({"topic": topic, "description": description})
    logger.info("plan generated for %r with %d steps", topic, len(result["plan"].steps))
    return result["plan"]
