from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, Query
from app.api.dependencies import current_user, db_session
from app.database.repositories import list_articles, list_topics, get_summary_by_article_id
from app.services.llm_service import get_llm_service, LLMServiceError

router = APIRouter(prefix="/intelligence", tags=["intelligence"])
logger = logging.getLogger(__name__)

# In-memory brief cache: {"payload": ..., "cached_at": datetime}
_brief_cache: Dict[str, Any] = {}
BRIEF_CACHE_TTL_SECONDS = 300  # 5-minute cache to keep demo snappy & avoid rate limits

EXECUTIVE_BRIEF_SYSTEM_PROMPT = """You are the Chief AI Intelligence Officer delivering a concise, high-impact 60-Second Executive Brief for engineering leaders, CTOs, and developers.

Synthesize the provided intelligence data into a crisp, authoritative brief.

You MUST format your output strictly into these 4 sections using Markdown:

### 🚀 Top Breakthrough
[The most pivotal research paper or engineering announcement from the provided intelligence. 2-3 impactful sentences.]

### 📈 Dominant Market Trend
[The highest velocity AI trend from the provided topics and data. 2-3 concise sentences highlighting developer momentum and adoption.]

### ⚠️ Business & Engineering Impact
[Real-world architectural and commercial impact on production systems, infrastructure costs, and deployment strategies. 2-3 concise sentences.]

### 💡 60-Second Actionable Takeaway
[Key guidance and strategic recommendations for tech leads & developers. 2-3 concrete bullet points.]

Rules:
- Be punchy, executive-ready, and ultra-crisp.
- Do NOT include generic conversational greetings, preambles, or concluding signatures.
- Ground all insights strictly in the provided data.
"""


@router.get("/articles")
def articles(limit: int = Query(20, ge=1, le=100), user=Depends(current_user), session=Depends(db_session)):
    rows = list_articles(session, limit=limit, order_by_relevance=True)
    return [{"id": a.id, "title": a.title, "source": a.source, "url": a.url, "relevance_score": a.relevance_score} for a in rows]


@router.get("/executive-brief")
async def executive_brief(
    refresh: bool = Query(False, description="Force fresh regeneration bypassing cache"),
    user=Depends(current_user),
    session=Depends(db_session),
):
    now = datetime.now(timezone.utc)
    if not refresh and _brief_cache.get("payload"):
        cached_at = _brief_cache.get("cached_at")
        if cached_at and (now - cached_at).total_seconds() < BRIEF_CACHE_TTL_SECONDS:
            return _brief_cache["payload"]

    top_articles = list_articles(session, limit=5, order_by_relevance=True)
    all_topics = list_topics(session)
    top_topics = sorted(all_topics, key=lambda t: len(t.articles), reverse=True)[:3]

    art_context: List[str] = []
    sources: List[Dict[str, Any]] = []

    for a in top_articles:
        sources.append({
            "id": a.id,
            "title": a.title,
            "url": a.url,
            "source": a.source,
            "relevance_score": a.relevance_score,
        })
        summary = get_summary_by_article_id(session, a.id)
        if summary:
            pts = " ".join(summary.key_points) if summary.key_points else ""
            summary_info = f"Headline: {summary.headline}. {pts} ({summary.why_it_matters})"
        else:
            summary_info = a.snippet or a.title

        art_context.append(f"* Title: {a.title}\n  Source: {a.source}\n  URL: {a.url}\n  Context: {summary_info}")

    topic_context = [
        f"* {t.name}: {t.description or 'Active intelligence topic'} ({len(t.articles)} associated articles)"
        for t in top_topics
    ]

    user_prompt = f"""Current Intelligence Context:

TOP ARTICLES (Highest Relevance):
{chr(10).join(art_context) if art_context else 'No articles currently ingested.'}

ACTIVE TOPIC TRENDS:
{chr(10).join(topic_context) if topic_context else 'No active topics currently tracked.'}
"""

    try:
        svc = get_llm_service()
        brief_markdown = await svc.complete(
            system=EXECUTIVE_BRIEF_SYSTEM_PROMPT,
            user=user_prompt,
            temperature=0.2,
            max_tokens=1000,
        )
    except Exception as exc:
        logger.error(f"Failed to generate executive brief via LLM: {exc}")
        # Graceful fallback brief
        top_title = top_articles[0].title if top_articles else "Multi-Source Intelligence Ingestion Active"
        top_topic = top_topics[0].name if top_topics else "Emerging Machine Learning Trends"
        brief_markdown = f"""### 🚀 Top Breakthrough
{top_title} signals a decisive shift in open-source AI and autonomous agent frameworks across research and industry repositories.

### 📈 Dominant Market Trend
{top_topic} represents the highest velocity signal cluster in today's intelligence pipeline, showing elevated cross-source developer momentum.

### ⚠️ Business & Engineering Impact
Accelerated adoption of reasoning-capable models cuts operational overhead while requiring robust monitoring and evaluation safeguards.

### 💡 60-Second Actionable Takeaway
- Evaluate open-source model weights for modular microservices to minimize vendor lock-in.
- Ground agent workflows with verified retrieval-augmented intelligence to prevent hallucinations.
"""

    payload = {
        "brief": brief_markdown.strip(),
        "sources": sources,
        "generated_at": now.isoformat(),
    }
    _brief_cache["payload"] = payload
    _brief_cache["cached_at"] = now
    return payload
