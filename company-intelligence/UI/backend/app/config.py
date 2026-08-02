from functools import lru_cache
from pydantic_settings import BaseSettings
from pydantic import computed_field


class Settings(BaseSettings):
    # PostgreSQL — mirrors the main project's .env
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5444
    POSTGRES_DB: str = "company_intel"
    POSTGRES_USER: str = "intel_user"
    POSTGRES_PASSWORD: str = "change_this_password"

    # Elasticsearch + Redis (shared with the pipeline)
    ELASTICSEARCH_URL: str = "http://localhost:9201"
    ES_INDEX_NAME: str = "companies_v1"
    REDIS_URL: str = "redis://localhost:6379/0"
    REDIS_CACHE_TTL: int = 300

    # Search engine behaviour
    ENABLE_ES_SEARCH: bool = True          # set False to force Postgres-only search
    ENABLE_KNN_SEARCH: bool = True         # hybrid kNN + BM25 (requires embedding model)
    SENTENCE_MODEL: str = "all-MiniLM-L6-v2"

    # JWT
    SECRET_KEY: str = "intel-platform-dev-secret-key-2024-change-in-production"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 1440

    # Cookie auth
    COOKIE_NAME: str = "access_token"
    CSRF_COOKIE_NAME: str = "csrf_token"
    CSRF_HEADER_NAME: str = "X-CSRF-Token"
    COOKIE_SECURE: bool = False            # True in production (HTTPS only)
    COOKIE_SAMESITE: str = "lax"           # lax/strict/none
    COOKIE_DOMAIN: str = ""                # empty = current host only

    # Server
    BACKEND_PORT: int = 8001
    FRONTEND_URL: str = "http://localhost:5174"
    APP_NAME: str = "Company Intelligence Platform"
    APP_VERSION: str = "1.0.0"
    ENVIRONMENT: str = "development"

    @computed_field
    @property
    def DATABASE_URL(self) -> str:
        return (
            f"postgresql+psycopg2://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )

    class Config:
        env_file = ".env"
        extra = "ignore"


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
