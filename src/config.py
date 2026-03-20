"""
ProdOps Command Center — Configuration
All settings loaded from environment variables or .env file.
"""
import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    # ── App ───────────────────────────────────────────────────────────────────
    APP_NAME: str    = "ProdOps Command Center"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool      = os.getenv("DEBUG", "false").lower() == "true"
    CORS_ORIGINS: list = os.getenv("CORS_ORIGINS", "*").split(",")

    # ── Anthropic (Claude) ────────────────────────────────────────────────────
    # Vision: image OCR from Jira attachments
    # Synthesis: RCA enrichment at ingest time
    # QnA: query answering in /search endpoint
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
    CLAUDE_MODEL: str      = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-6")
    CLAUDE_VISION_MODEL: str = os.getenv("CLAUDE_VISION_MODEL", "claude-opus-4-5")

    # ── OpenAI (Embeddings) ───────────────────────────────────────────────────
    # Only used for embeddings — text-embedding-3-small (1536-dim)
    OPENAI_API_KEY: str      = os.getenv("OPENAI_API_KEY", "")
    EMBEDDING_MODEL: str     = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    EMBEDDING_DIMENSIONS: int = 1536

    # ── Jira ─────────────────────────────────────────────────────────────────
    JIRA_BASE_URL: str   = os.getenv("JIRA_BASE_URL", "https://yourcompany.atlassian.net")
    JIRA_USER: str       = os.getenv("JIRA_USER", "")
    JIRA_API_TOKEN: str  = os.getenv("JIRA_API_TOKEN", "")
    JIRA_RCA_FIELD: str  = os.getenv("JIRA_RCA_FIELD", "customfield_10080")
    JIRA_PROJECT: str    = os.getenv("JIRA_PROJECT", "PROD")

    # ── Vector Store ──────────────────────────────────────────────────────────
    # Options: pinecone | weaviate | pgvector | memory (demo mode)
    VECTOR_STORE_BACKEND: str = os.getenv("VECTOR_STORE_BACKEND", "memory")

    # Pinecone
    PINECONE_API_KEY: str    = os.getenv("PINECONE_API_KEY", "")
    PINECONE_INDEX_NAME: str = os.getenv("PINECONE_INDEX_NAME", "prodops-bugs")

    # Weaviate
    WEAVIATE_HOST: str = os.getenv("WEAVIATE_HOST", "localhost")
    WEAVIATE_PORT: str = os.getenv("WEAVIATE_PORT", "8080")

    # pgvector
    POSTGRES_DSN: str = os.getenv(
        "POSTGRES_DSN",
        "postgresql://postgres:password@localhost:5432/prodops"
    )

    # ── Search Tuning ─────────────────────────────────────────────────────────
    HIGH_CONFIDENCE_THRESHOLD: float = float(os.getenv("HIGH_CONFIDENCE_THRESHOLD", "0.92"))
    LOW_CONFIDENCE_THRESHOLD: float  = float(os.getenv("LOW_CONFIDENCE_THRESHOLD", "0.65"))
    AMBIGUITY_GAP: float             = float(os.getenv("AMBIGUITY_GAP", "0.05"))
    CLUSTER_THRESHOLD: float         = float(os.getenv("CLUSTER_THRESHOLD", "0.90"))
    CACHE_SIMILARITY_THRESHOLD: float = float(os.getenv("CACHE_SIMILARITY_THRESHOLD", "0.95"))
    CACHE_MAX_SIZE: int              = int(os.getenv("CACHE_MAX_SIZE", "500"))

    # ── Jira Sync Schedule ────────────────────────────────────────────────────
    # Cron expression for automatic re-sync (default: 2am UTC daily)
    SYNC_CRON: str = os.getenv("SYNC_CRON", "0 2 * * *")

settings = Settings()
