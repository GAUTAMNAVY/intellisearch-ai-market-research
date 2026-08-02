"""
Company Intelligence Platform — Interactive Terminal Search CLI.

A rich, interactive REPL for searching the company intelligence database.
Uses CompanySearchEngine under the hood (kNN + BM25 + RRF).

Run: python scripts/search_cli.py
     python scripts/search_cli.py --page-size 5
"""

import sys
import time
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.columns import Columns
from rich.text import Text
from rich.prompt import Prompt
from rich import box

from search.search_engine import CompanySearchEngine, SearchResult, CompanyHit, FacetResult

console = Console()

BANNER = """
[bold cyan]╔══════════════════════════════════════════════════════════════╗[/bold cyan]
[bold cyan]║[/bold cyan]   [bold white]Company Intelligence Search[/bold white]          [dim]Powered by Elasticsearch[/dim]    [bold cyan]║[/bold cyan]
[bold cyan]║[/bold cyan]   [dim]Hybrid kNN + BM25 + RRF  ·  Redis-cached  ·  Sub-100ms[/dim]      [bold cyan]║[/bold cyan]
[bold cyan]╚══════════════════════════════════════════════════════════════╝[/bold cyan]
"""

HELP_TEXT = """
[bold]Commands:[/bold]
  [cyan]Enter query[/cyan]         Search companies
  [cyan]n[/cyan]                   Next page
  [cyan]p[/cyan]                   Previous page
  [cyan]f[/cyan]                   Edit filters
  [cyan]c[/cyan]                   Clear filters
  [cyan]d <number>[/cyan]          Show company detail (e.g. d 3)
  [cyan]h[/cyan]                   Show this help
  [cyan]q[/cyan]                   Quit

[bold]Filter keys:[/bold]  hq_country, macro_industry, employee_range, is_b2b, min_quality
"""

EMPLOYEE_EMOJI = {
    "1-10":     "🌱",
    "10-50":    "🌿",
    "50-200":   "🌳",
    "200-500":  "🏢",
    "500-1000": "🏙",
    "1000+":    "🌆",
}

INDUSTRY_COLOR = {
    "Technology":           "cyan",
    "Healthcare":           "green",
    "Finance":              "yellow",
    "Manufacturing":        "magenta",
    "Construction":         "orange3",
    "Logistics":            "blue",
    "Retail":               "pink1",
    "Education":            "bright_cyan",
    "Energy":               "bright_yellow",
    "Agriculture":          "green3",
    "Media":                "violet",
    "Professional Services": "steel_blue1",
    "Real Estate":          "tan",
    "Other":                "grey70",
}


# ──────────────────────────────────────────────
# Display helpers
# ──────────────────────────────────────────────
def render_hit(idx: int, hit: CompanyHit, query_width: int = 60) -> Panel:
    """Render a single company hit as a Rich Panel."""
    industry_color = INDUSTRY_COLOR.get(hit.get("macro_industry") or "Other", "grey70")
    industry_badge = f"[{industry_color}]▶ {hit.get('macro_industry', '')}[/]"
    if hit.get("sub_industry"):
        industry_badge += f"  [dim]/ {hit['sub_industry']}[/dim]"

    # Location + size
    meta_parts = []
    if hit.get("hq_city"):
        meta_parts.append(f"📍 {hit['hq_city']}")
    elif hit.get("hq_country"):
        meta_parts.append(f"📍 {hit['hq_country']}")
    if hit.get("employee_range"):
        emoji = EMPLOYEE_EMOJI.get(hit["employee_range"], "👥")
        meta_parts.append(f"{emoji} {hit['employee_range']}")
    if hit.get("founded_year"):
        meta_parts.append(f"🗓 Est. {hit['founded_year']}")
    if hit.get("is_b2b") is True:
        meta_parts.append("[blue]B2B[/blue]")
    if hit.get("website"):
        meta_parts.append(f"[link={hit['website']}]🌐 {hit['website'][:40]}[/link]")

    meta_line = "  ".join(meta_parts) if meta_parts else ""

    # Description (first 200 chars)
    desc = (hit.get("description") or "").strip()
    if len(desc) > 200:
        desc = desc[:197] + "..."

    # Keywords
    kws = hit.get("niche_keywords") or []
    kw_line = ""
    if kws:
        kw_line = "  ".join(f"[dim]#{k.replace(' ', '_')}[/dim]" for k in kws[:5])

    # Score + quality
    score_color = "green" if (hit["score"] or 0) > 0.7 else "yellow" if (hit["score"] or 0) > 0.4 else "red"
    dq = hit.get("data_quality_score", 0)
    dq_bar = "█" * (dq // 10) + "░" * (10 - dq // 10)

    body = Text()
    body.append(f"{industry_badge}\n")
    if meta_line:
        body.append(meta_line + "\n")
    if desc:
        body.append(f"\n{desc}\n")
    if kw_line:
        body.append(f"\n{kw_line}\n")
    body.append(
        f"\n[dim]quality [{dq_bar}] {dq}/100  |  "
        f"score [{score_color}]{hit['score']:.3f}[/][/dim]"
    )

    name = hit.get("name") or "Unknown Company"
    return Panel(
        body,
        title=f"[bold white]{idx}. {name}[/bold white]",
        border_style="dim",
        padding=(0, 1),
    )


def render_results(result: SearchResult, page_size: int) -> None:
    """Print all hits for a search result."""
    if not result["hits"]:
        console.print("\n[yellow]  No results found.[/yellow]")
        console.print(
            "  [dim]Try broader terms, or check if index_elasticsearch.py has been run.[/dim]\n"
        )
        return

    total   = result["total_hits"]
    page    = result["page"]
    elapsed = result["duration_ms"]
    cached  = " [dim](cached)[/dim]" if result["cache_hit"] else ""
    filters = result["filters_applied"]

    filter_info = ""
    if filters:
        filter_info = "  [dim]Filters: " + " · ".join(
            f"{k}={v}" for k, v in filters.items()
        ) + "[/dim]"

    console.print(
        f"\n  [bold]Found {total:,} companies[/bold]  "
        f"[dim]({elapsed}ms{cached})[/dim]"
        f"  Page {page}"
        f"{filter_info}\n"
    )

    for i, hit in enumerate(result["hits"], start=(page - 1) * page_size + 1):
        console.print(render_hit(i, hit))

    # Pagination hint
    max_page = (total + page_size - 1) // page_size
    if max_page > 1:
        console.print(
            f"\n  [dim]Page {page} of {max_page}  |  "
            "[cyan]n[/cyan]=next  [cyan]p[/cyan]=prev[/dim]\n"
        )


def render_company_detail(hit: CompanyHit) -> None:
    """Show full company detail in a rich panel."""
    content = Text()
    content.append("─" * 50 + "\n")

    if hit.get("description"):
        content.append(f"{hit['description']}\n\n")

    fields = [
        ("Industry",     hit.get("macro_industry")),
        ("Sub-Industry", hit.get("sub_industry")),
        ("Country",      hit.get("hq_country")),
        ("City",         hit.get("hq_city")),
        ("Size",         hit.get("employee_range")),
        ("Founded",      str(hit["founded_year"]) if hit.get("founded_year") else None),
        ("B2B",          "Yes" if hit.get("is_b2b") else "No"),
        ("Website",      hit.get("website")),
        ("Quality",      f"{hit.get('data_quality_score', 0)}/100"),
    ]

    for label, value in fields:
        if value:
            content.append(f"  [dim]{label:14}[/dim] {value}\n")

    kws = hit.get("niche_keywords") or []
    if kws:
        content.append(f"\n  [dim]Keywords:    [/dim] ")
        content.append(", ".join(kws[:8]) + "\n")

    console.print(
        Panel(
            content,
            title=f"[bold white]{hit.get('name', '')}[/bold white]",
            border_style="cyan",
            padding=(0, 2),
        )
    )


def prompt_filters(current: dict) -> dict:
    """Interactive filter editor."""
    console.print("\n[bold]Edit Filters[/bold] (press Enter to keep current, type 'none' to clear)\n")

    filters = dict(current)

    keys = [
        ("hq_country",     "Country (e.g. India)"),
        ("macro_industry", f"Industry (Technology/Healthcare/Finance/Manufacturing/...)"),
        ("employee_range", "Employees (1-10/10-50/50-200/200-500/500-1000/1000+)"),
        ("is_b2b",         "B2B only? (true/false)"),
        ("min_quality",    "Min quality score (0-100)"),
    ]

    for key, label in keys:
        current_val = filters.get(key)
        display = f"[dim](current: {current_val})[/dim]" if current_val is not None else ""
        val = Prompt.ask(f"  {label} {display}", default="", show_default=False)

        if val.lower() == "none":
            filters.pop(key, None)
        elif val:
            if key == "is_b2b":
                filters[key] = val.lower() in ("true", "yes", "1", "y")
            elif key == "min_quality":
                try:
                    filters[key] = int(val)
                except ValueError:
                    pass
            else:
                filters[key] = val

    return filters


# ──────────────────────────────────────────────
# Main CLI
# ──────────────────────────────────────────────
@click.command()
@click.option("--page-size", default=10, show_default=True,
              help="Results per page (max 25).")
def main(page_size: int) -> None:
    """Interactive hybrid search over the company intelligence database."""
    console.print(BANNER)

    # Connect search engine
    engine = CompanySearchEngine()
    try:
        console.print("[dim]Connecting to services...[/dim]")
        engine.connect()
        console.print("[green]✓ Connected to Elasticsearch + Redis + model loaded[/green]\n")
    except ConnectionError as e:
        console.print(f"[red]Connection failed: {e}[/red]")
        console.print("[dim]Make sure Docker services are running: make dev[/dim]")
        sys.exit(1)

    # State
    current_query: str       = ""
    current_filters: dict    = {}
    current_page: int        = 1
    last_result: Optional[SearchResult] = None
    last_hits: list[CompanyHit]        = []

    console.print(HELP_TEXT)

    # ── REPL loop ─────────────────────────────
    while True:
        try:
            # Prompt
            filter_indicator = (
                f" [dim][{', '.join(f'{k}={v}' for k, v in current_filters.items())}][/dim]"
                if current_filters else ""
            )
            raw = Prompt.ask(f"\n[bold cyan]Search[/bold cyan]{filter_indicator}")
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        inp = raw.strip()

        if not inp:
            continue

        # ── Commands ─────────────────────────
        if inp.lower() == "q":
            console.print("[dim]Goodbye.[/dim]")
            break

        elif inp.lower() == "h":
            console.print(HELP_TEXT)

        elif inp.lower() == "n":
            if not current_query:
                console.print("[yellow]No active search.[/yellow]")
            else:
                current_page += 1
                result = engine.search(current_query, current_filters, current_page, page_size)
                if not result["hits"]:
                    console.print("[yellow]No more results.[/yellow]")
                    current_page -= 1
                else:
                    last_result = result
                    last_hits = result["hits"]
                    render_results(result, page_size)

        elif inp.lower() == "p":
            if current_page <= 1:
                console.print("[yellow]Already on page 1.[/yellow]")
            else:
                current_page -= 1
                result = engine.search(current_query, current_filters, current_page, page_size)
                last_result = result
                last_hits = result["hits"]
                render_results(result, page_size)

        elif inp.lower() == "f":
            current_filters = prompt_filters(current_filters)
            current_page = 1
            if current_query:
                result = engine.search(current_query, current_filters, current_page, page_size)
                last_result = result
                last_hits = result["hits"]
                render_results(result, page_size)

        elif inp.lower() == "c":
            current_filters = {}
            console.print("[dim]Filters cleared.[/dim]")

        elif inp.lower().startswith("d "):
            # Detail view
            try:
                num = int(inp.split()[1]) - 1
                offset = (current_page - 1) * page_size
                local_idx = num - offset
                if last_hits and 0 <= local_idx < len(last_hits):
                    render_company_detail(last_hits[local_idx])
                else:
                    console.print("[yellow]Invalid company number.[/yellow]")
            except (IndexError, ValueError):
                console.print("[yellow]Usage: d <number>  e.g.  d 3[/yellow]")

        else:
            # ── Perform search ────────────────
            current_query  = inp
            current_page   = 1

            result = engine.search(current_query, current_filters, current_page, page_size)
            last_result = result
            last_hits = result["hits"]
            render_results(result, page_size)

    engine.close()


if __name__ == "__main__":
    main()
