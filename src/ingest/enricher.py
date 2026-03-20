"""
LLM Enricher — Claude
Synthesizes RCA for bugs where the field is missing/too vague.
Called ONCE per bug at ingest time, never at query time.
"""
import logging
from typing import Optional

log = logging.getLogger(__name__)

SYNTHESIS_PROMPT = """You are a senior SRE analyzing a Jira bug report. Write a concise Root Cause Analysis (3 sentences max). Be specific: name the exact component, function, or config that failed. Include what the fix was if evident. Return ONLY the RCA text.

SUMMARY: {summary}
DESCRIPTION: {description}
TOP COMMENTS: {comments}
IMAGE TEXT: {image_text}"""


def synthesize_rca(summary: str, description: str, top_comments: list[str], image_text: str = "") -> str:
    """Synthesize a 3-sentence RCA from all available evidence."""
    if not summary and not description and not top_comments:
        return ""
    try:
        import anthropic
        from src.config import settings
        client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)
        prompt = SYNTHESIS_PROMPT.format(
            summary=summary,
            description=(description or "")[:800],
            comments=" | ".join(top_comments) if top_comments else "None",
            image_text=image_text or "None",
        )
        response = client.messages.create(
            model=settings.CLAUDE_MODEL,
            max_tokens=300,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text.strip()
    except Exception as e:
        log.error(f"RCA synthesis failed: {e}")
        return ""


def needs_synthesis(rca_field: Optional[str]) -> bool:
    """True if the existing RCA field is missing, too short, or generic."""
    if not rca_field:
        return True
    words = rca_field.strip().split()
    if len(words) < 10:
        return True
    GENERIC = {"code fix", "bug fix", "fix applied", "fixed", "resolved", "na", "n/a", "tbd"}
    if rca_field.strip().lower() in GENERIC:
        return True
    return False
