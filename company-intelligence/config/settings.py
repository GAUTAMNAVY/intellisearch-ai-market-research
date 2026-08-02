"""
Company Intelligence Platform — Configuration Settings.

Loads all environment variables from .env via python-dotenv.
Raises clear errors if any required variable is missing.
Import as: from config.settings import settings
"""

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Load .env from project root
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_env_path = _PROJECT_ROOT / ".env"
load_dotenv(_env_path)


def _require(var_name: str) -> str:
    """Get a required environment variable or exit with a clear error."""
    value = os.getenv(var_name)
    if value is None or value.strip() == "":
        print(
            f"\n[ERROR] Required environment variable '{var_name}' is missing.\n"
            f"  → Copy .env.example to .env and fill in all values:\n"
            f"    cp .env.example .env\n",
            file=sys.stderr,
        )
        sys.exit(1)
    return value.strip()


def _get(var_name: str, default: str = "") -> str:
    """Get an optional environment variable with a default."""
    return os.getenv(var_name, default).strip()


def _get_int(var_name: str, default: int = 0) -> int:
    """Get an optional integer environment variable with a default."""
    raw = os.getenv(var_name)
    if raw is None:
        return default
    try:
        return int(raw.strip())
    except ValueError:
        print(
            f"\n[ERROR] Environment variable '{var_name}' must be an integer, "
            f"got: '{raw}'\n",
            file=sys.stderr,
        )
        sys.exit(1)


def _get_float(var_name: str, default: float = 0.0) -> float:
    """Get an optional float environment variable with a default."""
    raw = os.getenv(var_name)
    if raw is None:
        return default
    try:
        return float(raw.strip())
    except ValueError:
        print(
            f"\n[ERROR] Environment variable '{var_name}' must be a number, "
            f"got: '{raw}'\n",
            file=sys.stderr,
        )
        sys.exit(1)


@dataclass(frozen=True)
class Settings:
    """Typed, immutable configuration loaded from environment variables."""

    # PostgreSQL
    postgres_host: str = field(default_factory=lambda: _require("POSTGRES_HOST"))
    postgres_port: int = field(default_factory=lambda: _get_int("POSTGRES_PORT", 5432))
    postgres_db: str = field(default_factory=lambda: _require("POSTGRES_DB"))
    postgres_user: str = field(default_factory=lambda: _require("POSTGRES_USER"))
    postgres_password: str = field(default_factory=lambda: _require("POSTGRES_PASSWORD"))

    # Elasticsearch
    elasticsearch_url: str = field(
        default_factory=lambda: _require("ELASTICSEARCH_URL")
    )
    es_index_name: str = field(
        default_factory=lambda: _get("ES_INDEX_NAME", "companies_v1")
    )

    # Redis
    redis_url: str = field(default_factory=lambda: _require("REDIS_URL"))
    redis_cache_ttl: int = field(
        default_factory=lambda: _get_int("REDIS_CACHE_TTL", 300)
    )

    # OpenAI API
    openai_api_key: str = field(default_factory=lambda: _require("OPENAI_API_KEY"))
    openai_model_tier3: str = field(
        default_factory=lambda: _get("OPENAI_MODEL_TIER3", "gpt-4o-mini")
    )

    # Pipeline config
    target_vertical: str = field(
        default_factory=lambda: _get(
            "TARGET_VERTICAL", "IT services companies in India"
        )
    )
    target_country: str = field(
        default_factory=lambda: _get("TARGET_COUNTRY", "India")
    )
    crawler_concurrency: int = field(
        default_factory=lambda: _get_int("CRAWLER_CONCURRENCY", 10)
    )
    crawler_domain_delay: float = field(
        default_factory=lambda: _get_float("CRAWLER_DOMAIN_DELAY", 2.0)
    )
    crawler_batch_size: int = field(
        default_factory=lambda: _get_int("CRAWLER_BATCH_SIZE", 100)
    )

    # Logging
    log_level: str = field(default_factory=lambda: _get("LOG_LEVEL", "INFO"))
    environment: str = field(
        default_factory=lambda: _get("ENVIRONMENT", "development")
    )

    # Derived
    project_root: Path = field(default_factory=lambda: _PROJECT_ROOT)

    @property
    def postgres_dsn(self) -> str:
        """PostgreSQL connection string."""
        return (
            f"host={self.postgres_host} "
            f"port={self.postgres_port} "
            f"dbname={self.postgres_db} "
            f"user={self.postgres_user} "
            f"password={self.postgres_password}"
        )

    @property
    def is_production(self) -> bool:
        """Check if running in production environment."""
        return self.environment.lower() == "production"

    def __repr__(self) -> str:
        return (
            f"Settings(\n"
            f"  postgres={self.postgres_host}:{self.postgres_port}/{self.postgres_db}\n"
            f"  elasticsearch={self.elasticsearch_url}\n"
            f"  redis={self.redis_url}\n"
            f"  openai_model={self.openai_model_tier3}\n"
            f"  target={self.target_vertical}\n"
            f"  environment={self.environment}\n"
            f")"
        )


# Singleton — import this everywhere
settings = Settings()
