"""
Company Intelligence Platform — Master Ingestion Orchestrator.

Runs every available data source in sequence and prints a unified summary.
Each source is launched as a subprocess so a crash in one doesn't kill the
others — and so each source gets a fresh Python process (clean memory).

Sources (in order):
    1. Wikidata SPARQL
    2. OpenCorporates CSV          (skipped if --opencorp-csv not provided)
    3. Companies House UK          (skipped if COMPANIES_HOUSE_API_KEY missing)

Usage
─────
    # Run all available sources with sensible defaults
    python scripts/ingest_all.py

    # Cap each source to N inserts (smoke test)
    python scripts/ingest_all.py --limit 200

    # Target a specific Wikidata country
    python scripts/ingest_all.py --country "United States"

    # Skip selected sources by short name
    python scripts/ingest_all.py --skip wikidata,opencorp

    # Provide an OpenCorporates CSV so that source runs
    python scripts/ingest_all.py --opencorp-csv /path/to/export.csv

    # Skip URL HEAD validation in CompaniesHouse (faster, more false-positives)
    python scripts/ingest_all.py --no-validate

    # Automatically dedupe + reindex ES at the end
    python scripts/ingest_all.py --dedup --reindex

The orchestrator never deletes data — re-running it is safe. Each source
script is idempotent and dedups against existing crawl_queue rows.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"


# ──────────────────────────────────────────────
# Source definitions
# ──────────────────────────────────────────────
ALL_SOURCES = ["wikidata", "opencorp", "companies-house"]


def build_command(
    source: str,
    limit: Optional[int],
    country: Optional[str],
    opencorp_csv: Optional[str],
    validate: bool,
) -> Optional[list[str]]:
    """Return the argv list for a source, or None to skip."""
    python = sys.executable   # use the SAME interpreter that's running this script

    if source == "wikidata":
        cmd = [python, str(SCRIPTS_DIR / "import_wikidata.py")]
        if limit:
            cmd += ["--limit", str(limit)]
        if country:
            cmd += ["--country", country]
        return cmd

    if source == "opencorp":
        if not opencorp_csv:
            console.print("[yellow]  ↷ Skipping OpenCorporates — no --opencorp-csv provided[/yellow]")
            return None
        csv_path = Path(opencorp_csv)
        if not csv_path.exists():
            console.print(f"[red]  ✗ OpenCorporates CSV not found: {csv_path}[/red]")
            return None
        return [python, str(SCRIPTS_DIR / "import_opencorporates.py"), "--input", str(csv_path)]

    if source == "companies-house":
        if not os.getenv("COMPANIES_HOUSE_API_KEY", "").strip():
            console.print("[yellow]  ↷ Skipping Companies House — COMPANIES_HOUSE_API_KEY not set in .env[/yellow]")
            return None
        cmd = [python, str(SCRIPTS_DIR / "import_companies_house.py")]
        if limit:
            cmd += ["--limit", str(limit)]
        if not validate:
            cmd.append("--no-validate")
        return cmd

    return None


# ──────────────────────────────────────────────
# Runner
# ──────────────────────────────────────────────
def run_source(name: str, cmd: list[str]) -> dict:
    """Run a subprocess; capture exit code + wall-clock duration."""
    console.rule(f"[bold cyan]▶ {name}[/bold cyan]")
    console.print(f"[dim]Command: {' '.join(cmd)}[/dim]\n")

    t0 = time.monotonic()
    try:
        result = subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=False)
        duration = time.monotonic() - t0
        return {
            "source": name,
            "exit_code": result.returncode,
            "duration_s": duration,
            "status": "ok" if result.returncode == 0 else "failed",
        }
    except KeyboardInterrupt:
        console.print("\n[red]Interrupted by user — aborting orchestrator.[/red]")
        raise
    except Exception as e:
        duration = time.monotonic() - t0
        console.print(f"[red]✗ {name} crashed: {e}[/red]")
        return {
            "source": name,
            "exit_code": -1,
            "duration_s": duration,
            "status": f"crashed: {e}",
        }


def maybe_run_dedup() -> dict:
    console.rule("[bold cyan]▶ entity resolution[/bold cyan]")
    cmd = [sys.executable, str(SCRIPTS_DIR / "entity_resolution.py")]
    t0 = time.monotonic()
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=False)
    return {
        "source": "dedup",
        "exit_code": result.returncode,
        "duration_s": time.monotonic() - t0,
        "status": "ok" if result.returncode == 0 else "failed",
    }


def maybe_run_reindex() -> dict:
    console.rule("[bold cyan]▶ elasticsearch reindex[/bold cyan]")
    cmd = [sys.executable, str(SCRIPTS_DIR / "index_elasticsearch.py")]
    t0 = time.monotonic()
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=False)
    return {
        "source": "reindex",
        "exit_code": result.returncode,
        "duration_s": time.monotonic() - t0,
        "status": "ok" if result.returncode == 0 else "failed",
    }


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run every available data-ingestion script in sequence."
    )
    parser.add_argument("--limit", type=int, default=None,
                        help="Cap inserts per source (applies to wikidata, companies-house).")
    parser.add_argument("--country", type=str, default=None,
                        help="Country for Wikidata import (e.g. 'India', 'United States').")
    parser.add_argument("--opencorp-csv", type=str, default=None,
                        help="Path to OpenCorporates bulk CSV. If omitted, "
                             "OpenCorporates is skipped.")
    parser.add_argument("--skip", type=str, default="",
                        help="Comma-separated source short names to skip "
                             "(wikidata, opencorp, sec, companies-house).")
    parser.add_argument("--only", type=str, default="",
                        help="Comma-separated source short names to RUN — all "
                             "others skipped. Overrides --skip.")
    parser.add_argument("--no-validate", action="store_true",
                        help="Skip HEAD URL validation in Companies House "
                             "(faster, but produces more dead URLs).")
    parser.add_argument("--dedup", action="store_true",
                        help="Run scripts/entity_resolution.py at the end.")
    parser.add_argument("--reindex", action="store_true",
                        help="Run scripts/index_elasticsearch.py at the end "
                             "(after dedup if --dedup is also given).")
    args = parser.parse_args()

    # Resolve source list
    if args.only:
        wanted = {s.strip() for s in args.only.split(",") if s.strip()}
        sources = [s for s in ALL_SOURCES if s in wanted]
    else:
        skipped = {s.strip() for s in args.skip.split(",") if s.strip()}
        sources = [s for s in ALL_SOURCES if s not in skipped]

    if not sources:
        console.print("[red]No sources selected. Nothing to do.[/red]")
        sys.exit(1)

    # Header
    console.print(Panel.fit(
        f"[bold cyan]Company Intelligence — Master Ingestion[/bold cyan]\n"
        f"Sources: [bold]{', '.join(sources)}[/bold]\n"
        f"Limit per source: [bold]{args.limit or 'unlimited'}[/bold]\n"
        f"URL validation: [bold]{'OFF' if args.no_validate else 'ON'}[/bold]\n"
        f"Dedup after: [bold]{'yes' if args.dedup else 'no'}[/bold]\n"
        f"Reindex after: [bold]{'yes' if args.reindex else 'no'}[/bold]",
        border_style="cyan",
    ))

    results: list[dict] = []
    t_start = time.monotonic()

    for source in sources:
        cmd = build_command(
            source=source,
            limit=args.limit,
            country=args.country,
            opencorp_csv=args.opencorp_csv,
            validate=not args.no_validate,
        )
        if cmd is None:
            results.append({
                "source": source, "exit_code": None,
                "duration_s": 0, "status": "skipped",
            })
            continue
        results.append(run_source(source, cmd))

    if args.dedup:
        results.append(maybe_run_dedup())
    if args.reindex:
        results.append(maybe_run_reindex())

    total_duration = time.monotonic() - t_start

    # ── Summary ───────────────────────────────────
    console.rule("[bold cyan]Summary[/bold cyan]")
    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Source", style="bold")
    table.add_column("Status")
    table.add_column("Duration", justify="right")

    status_style = {
        "ok": "green",
        "skipped": "yellow",
        "failed": "red",
    }
    for r in results:
        secs = r["duration_s"]
        dur = f"{secs:.1f}s" if secs < 60 else f"{secs/60:.1f}m"
        style = status_style.get(r["status"], "red")
        table.add_row(r["source"], f"[{style}]{r['status']}[/{style}]", dur)
    table.add_row(
        "[bold]TOTAL[/bold]", "",
        f"[bold]{total_duration:.1f}s" + (f" ({total_duration/60:.1f}m)" if total_duration > 60 else "") + "[/bold]"
    )

    console.print()
    console.print(table)
    console.print()

    # Exit non-zero if any source actually failed (skipped is fine)
    any_failed = any(r["status"] == "failed" or str(r["status"]).startswith("crashed") for r in results)
    if any_failed:
        console.print("[red]One or more sources failed. See logs above.[/red]")
        sys.exit(1)

    console.print("[bold green]✓ All requested ingestion sources completed.[/bold green]")
    if not args.dedup:
        console.print("[dim]Tip: run `python scripts/entity_resolution.py` to dedupe across sources.[/dim]")
    if not args.reindex:
        console.print("[dim]Tip: run `python scripts/index_elasticsearch.py` to refresh ES.[/dim]")


if __name__ == "__main__":
    main()
