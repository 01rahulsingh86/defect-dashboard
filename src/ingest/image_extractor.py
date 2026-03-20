"""
Image Text Extractor — Claude Vision
Extracts technical text from Jira screenshot attachments at ingest time.
Runs ONCE per image, result stored in metadata.
"""
import base64
import logging
from typing import Optional

log = logging.getLogger(__name__)

EXTRACTION_PROMPT = """Extract ALL technical information from this screenshot: error messages, stack traces, exception names, HTTP status codes, log lines, config values, version numbers, SQL errors, API responses. Return ONLY extracted text preserving formatting. If no technical content, return 'NO_TECHNICAL_CONTENT'."""


def extract_text_from_image(image_bytes: bytes, mime_type: str = "image/png") -> Optional[str]:
    """
    Send image to Claude Vision, extract technical text.
    Returns extracted text string, or None if no technical content.
    """
    if not image_bytes or len(image_bytes) < 5_000:
        return None
    try:
        import anthropic
        from src.config import settings
        client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)
        b64 = base64.standard_b64encode(image_bytes).decode("utf-8")
        response = client.messages.create(
            model=settings.CLAUDE_VISION_MODEL,
            max_tokens=1000,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": mime_type, "data": b64}},
                    {"type": "text", "text": EXTRACTION_PROMPT},
                ],
            }],
        )
        extracted = response.content[0].text.strip()
        if extracted == "NO_TECHNICAL_CONTENT" or not extracted:
            return None
        log.info(f"Extracted {len(extracted)} chars from image")
        return extracted
    except Exception as e:
        log.error(f"Image extraction failed: {e}")
        return None
