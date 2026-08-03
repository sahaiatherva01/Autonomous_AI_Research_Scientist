"""
One place for talking to any LLM/embedding provider. Everything else in the
project calls `ask_llm(...)` or `embed_text(...)` and never imports openai/
anthropic/google directly - that way switching LLM_PROVIDER in .env is enough
to swap providers, no code changes needed.
"""
import json

from config import settings


async def ask_llm(system: str, prompt: str, json_mode: bool = False) -> str:
    provider = settings.llm_provider

    if provider == "openai":
        from openai import AsyncOpenAI
        client = AsyncOpenAI(api_key=settings.openai_api_key)
        resp = await client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            response_format={"type": "json_object"} if json_mode else {"type": "text"},
        )
        return resp.choices[0].message.content or ""

    if provider == "anthropic":
        from anthropic import AsyncAnthropic
        client = AsyncAnthropic(api_key=settings.anthropic_api_key)
        sys_prompt = system + ("\nRespond with valid JSON only, no extra text." if json_mode else "")
        resp = await client.messages.create(
            model="claude-sonnet-5", max_tokens=4096, system=sys_prompt,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(b.text for b in resp.content if b.type == "text")

    if provider == "gemini":
        import google.generativeai as genai
        genai.configure(api_key=settings.gemini_api_key)
        model = genai.GenerativeModel("gemini-1.5-pro")
        resp = await model.generate_content_async(f"{system}\n\n{prompt}")
        return resp.text

    if provider == "local":
        # any OpenAI-compatible local server (ollama, vllm, etc) serving Qwen/Llama/Mistral
        from openai import AsyncOpenAI
        client = AsyncOpenAI(api_key="not-needed", base_url=settings.local_llm_base_url)
        resp = await client.chat.completions.create(
            model=settings.local_llm_model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content or ""

    raise ValueError(f"unknown LLM_PROVIDER: {provider}")


def parse_json(raw: str) -> dict:
    """models sometimes wrap json in ```json fences even when told not to."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.startswith("json"):
            cleaned = cleaned[4:]
    return json.loads(cleaned.strip())


async def embed_text(texts: list[str]) -> list[list[float]]:
    if settings.llm_provider == "local":
        from sentence_transformers import SentenceTransformer
        import asyncio
        model = SentenceTransformer("BAAI/bge-small-en-v1.5")
        return await asyncio.to_thread(lambda: model.encode(texts, normalize_embeddings=True).tolist())

    from openai import AsyncOpenAI
    client = AsyncOpenAI(api_key=settings.openai_api_key)
    resp = await client.embeddings.create(model="text-embedding-3-small", input=texts)
    return [item.embedding for item in resp.data]
