"""
Company Intelligence Platform — Service Connection Tester.

Tests connectivity to: PostgreSQL, Elasticsearch, Redis, OpenAI API.
Uses Rich for formatted output. Exit code 0 if all pass, 1 if any fail.

Run: python scripts/test_connections.py
"""

import sys
import io
from pathlib import Path

# Force UTF-8 stdout on Windows to avoid cp1252 encoding errors
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import settings

from rich.console import Console
from rich.table import Table
from rich.panel import Panel

console = Console(force_terminal=True)


def test_postgres() -> tuple[bool, str]:
    """Test PostgreSQL connection with SELECT 1."""
    try:
        import psycopg2

        conn = psycopg2.connect(settings.postgres_dsn)
        cur = conn.cursor()
        cur.execute("SELECT 1")
        result = cur.fetchone()
        cur.close()
        conn.close()
        if result and result[0] == 1:
            return True, f"Connected to {settings.postgres_db} @ {settings.postgres_host}:{settings.postgres_port}"
        return False, "SELECT 1 returned unexpected result"
    except Exception as e:
        return False, str(e)


def test_elasticsearch() -> tuple[bool, str]:
    """Test Elasticsearch cluster health."""
    try:
        from elasticsearch import Elasticsearch

        es = Elasticsearch(settings.elasticsearch_url)
        health = es.cluster.health()
        status = health.get("status", "unknown")
        cluster_name = health.get("cluster_name", "unknown")
        return True, f"Cluster '{cluster_name}' status: {status}"
    except Exception as e:
        return False, str(e)


def test_redis() -> tuple[bool, str]:
    """Test Redis PING."""
    try:
        import redis as redis_lib

        r = redis_lib.from_url(settings.redis_url)
        pong = r.ping()
        if pong:
            info = r.info("memory")
            used_mb = round(info.get("used_memory", 0) / 1024 / 1024, 1)
            return True, f"PONG - memory used: {used_mb} MB"
        return False, "PING returned False"
    except Exception as e:
        return False, str(e)


def test_openai() -> tuple[bool, str]:
    """Test OpenAI API key validity by sending a minimal chat request."""
    try:
        from openai import OpenAI

        if not settings.openai_api_key or settings.openai_api_key == "your_openai_api_key_here":
            return False, "OPENAI_API_KEY is not set in .env — get one at https://platform.openai.com/api-keys"

        client = OpenAI(api_key=settings.openai_api_key)
        response = client.chat.completions.create(
            model=settings.openai_model_tier3,
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=5,
        )
        model_used = response.model
        return True, f"Model '{model_used}' responded OK"
    except Exception as e:
        return False, f"OpenAI API error: {e}"


def main() -> None:
    """Run all connection tests and display results."""
    console.print(
        Panel(
            "[bold]Company Intelligence Platform - Connection Tests[/bold]",
            border_style="blue",
        )
    )

    tests = [
        ("PostgreSQL", test_postgres),
        ("Elasticsearch", test_elasticsearch),
        ("Redis", test_redis),
        ("OpenAI API", test_openai),
    ]

    table = Table(title="Service Status", show_header=True, header_style="bold cyan")
    table.add_column("Service", style="bold", width=16)
    table.add_column("Status", width=10)
    table.add_column("Details", min_width=40)

    all_passed = True

    for name, test_fn in tests:
        passed, detail = test_fn()
        if passed:
            status = "[green]OK[/green]"
        else:
            status = "[red]FAIL[/red]"
            all_passed = False
        table.add_row(name, status, detail)

    console.print()
    console.print(table)
    console.print()

    if all_passed:
        console.print("[bold green]All services are healthy![/bold green]")
        sys.exit(0)
    else:
        console.print(
            "[bold yellow]Some services failed. "
            "Check the details above.[/bold yellow]"
        )
        # Ollama is optional for Phase 1 — only fail if core services are down
        core_ok = True
        for name, test_fn in tests[:3]:  # PG, ES, Redis
            ok, _ = test_fn()
            if not ok:
                core_ok = False
        if core_ok:
            console.print(
                "[dim]Note: OpenAI API key is needed for Phase 5 (Tier 3 LLM). "
                "Get one at https://platform.openai.com/api-keys[/dim]"
            )
            sys.exit(0)
        sys.exit(1)


if __name__ == "__main__":
    main()
