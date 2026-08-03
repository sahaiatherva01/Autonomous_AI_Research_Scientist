"""
Simple two-tier memory for the agents: Redis for short-term working memory
(things worth keeping around during a single run but not forever), Postgres
for long-term memory (lessons an agent should remember about a project across
sessions, e.g. "GROBID failed on this paper, use pdfplumber instead").
"""
import json
from functools import lru_cache

import redis.asyncio as redis

from auth import get_supabase_admin
from config import settings

WORKING_MEMORY_TTL = 60 * 60 * 6  # 6 hours


@lru_cache
def get_redis():
    return redis.from_url(settings.redis_url, decode_responses=True)


async def remember_working(project_id: str, agent_name: str, data: dict) -> None:
    key = f"working_memory:{project_id}:{agent_name}"
    await get_redis().set(key, json.dumps(data), ex=WORKING_MEMORY_TTL)


async def recall_working(project_id: str, agent_name: str) -> dict | None:
    key = f"working_memory:{project_id}:{agent_name}"
    raw = await get_redis().get(key)
    return json.loads(raw) if raw else None


def remember_long_term(project_id: str, agent_name: str, memory_type: str, content: str, metadata: dict | None = None) -> dict:
    db = get_supabase_admin()
    payload = {"project_id": project_id, "agent_name": agent_name, "memory_type": memory_type,
               "content": content, "metadata": metadata or {}}
    return db.table("agent_memories").insert(payload).execute().data[0]


def recall_long_term(project_id: str, agent_name: str, memory_type: str | None = None) -> list[dict]:
    db = get_supabase_admin()
    query = db.table("agent_memories").select("*").eq("project_id", project_id).eq("agent_name", agent_name)
    if memory_type:
        query = query.eq("memory_type", memory_type)
    return query.order("created_at", desc=True).execute().data
