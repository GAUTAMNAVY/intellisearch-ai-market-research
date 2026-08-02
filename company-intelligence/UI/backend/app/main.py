import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import settings
from app.database import init_db, SessionLocal, check_connection
from app.api.router import api_router
from app.core.csrf import CsrfMiddleware
from app.seed import seed_database
from app.services.es_search_service import search_engine

log = structlog.get_logger()


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description="Company Intelligence Platform API — search, filter, and analyze IT companies",
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # CORS — must allow_credentials=True so cookies are sent cross-origin
    # in dev (frontend at :5174, backend at :8001).
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            settings.FRONTEND_URL,
            "http://localhost:5174",
            "http://localhost:5173",
            "http://localhost:3000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*", settings.CSRF_HEADER_NAME],
        expose_headers=[settings.CSRF_HEADER_NAME],
    )

    # CSRF — must come AFTER CORS so the preflight OPTIONS isn't blocked.
    app.add_middleware(CsrfMiddleware)

    app.include_router(api_router)

    @app.on_event("startup")
    def startup():
        log.info("startup", app=settings.APP_NAME, port=settings.BACKEND_PORT)
        if not check_connection():
            raise RuntimeError(
                f"Cannot connect to PostgreSQL at {settings.POSTGRES_HOST}:{settings.POSTGRES_PORT}/{settings.POSTGRES_DB}. "
                "Check your .env credentials and ensure the database is running."
            )
        log.info("db_connected", host=settings.POSTGRES_HOST, port=settings.POSTGRES_PORT, db=settings.POSTGRES_DB)
        init_db()
        db = SessionLocal()
        try:
            seed_database(db)
            log.info("seed_complete")
        finally:
            db.close()

        # Connect search engine (non-blocking — failures only degrade search,
        # don't prevent startup; routes fall back to Postgres ILIKE).
        try:
            search_engine.connect()
            log.info(
                "search_engine_status",
                es_available=search_engine.is_available,
                knn_available=search_engine.supports_knn,
            )
        except Exception as e:
            log.warning("search_engine_connect_failed", error=str(e))

    @app.get("/health")
    def health():
        return {"status": "ok", "app": settings.APP_NAME, "version": settings.APP_VERSION}

    @app.get("/health/ready")
    def readiness():
        """Detailed readiness check — DB, ES, Redis status."""
        return {
            "status": "ok",
            "database": check_connection(),
            "elasticsearch": search_engine.is_available,
            "knn_search": search_engine.supports_knn,
        }

    @app.get("/")
    def root():
        return {"message": f"{settings.APP_NAME} API", "docs": "/docs"}

    return app


app = create_app()
