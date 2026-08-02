"""
Interactive CLI for the RSS Intelligence Chat System.
Usage:
  python chat_cli.py                     # Interactive REPL
  python chat_cli.py --question "..."    # Single-shot query
  python chat_cli.py --trends            # Show emerging technology signals
  python chat_cli.py --top               # Show top technologies
  python chat_cli.py --trend "6G"        # Show trend for a specific technology
  python chat_cli.py --compare "X vs Y"  # Compare two entities
  python chat_cli.py --forecast "6G"     # Forecast a technology trend
"""
import argparse
import logging
import sys


def print_header():
    print("""
+==============================================================+
|           RSS Intelligence Platform - Chat System             |
|                    Phase 4: The Brain v2                       |
+==============================================================+
""")


def print_answer(result: dict):
    """Print a formatted answer with sources."""
    print("\n" + "-" * 60)
    intent = result.get('intent', 'search')
    print(f"ANSWER (intent: {intent}):")
    print("-" * 60)
    print(result.get('answer', 'No answer generated.'))

    sources = result.get('sources', [])
    if sources:
        print("\n" + "-" * 60)
        print(f"SOURCES ({len(sources)}):")
        print("-" * 60)
        for s in sources:
            score = f"[{s['score']:.2f}]" if s.get('score') else ""
            print(f"  {score} {s.get('title', 'Untitled')} ({s.get('date', 'N/A')})")

    stats = result.get('context_stats', {})
    if stats:
        print(f"\n  Context: {stats.get('articles_retrieved', 0)} articles, "
              f"{stats.get('companies_found', 0)} companies, "
              f"{stats.get('technologies_found', 0)} technologies")
    print()


def print_trends(signals: list):
    """Print emerging technology signals."""
    if not signals:
        print("  No emerging signals detected.")
        return

    print(f"\n{'Technology':<30} {'Recent':>8} {'Baseline':>10} {'Spike':>8} {'Strength':>10}")
    print("-" * 70)
    for s in signals:
        ratio = s['spike_ratio']
        ratio_str = f"{ratio}x" if ratio != 'NEW' else "  NEW!"
        strength = s.get('signal_strength', '?')
        print(f"  {s['technology']:<28} {s['recent_mentions']:>6}   {s['baseline_mentions']:>8}   "
              f"{ratio_str:>6}  {strength:>8}")


def print_top_technologies(techs: list):
    """Print top technologies."""
    if not techs:
        print("  No technology data found.")
        return

    print(f"\n{'Technology':<30} {'Mentions':>10} {'Articles':>10}")
    print("-" * 55)
    for t in techs:
        print(f"  {t['technology']:<28} {t['mentions']:>8}   {t['articles']:>8}")


def print_technology_trend(trend: dict):
    """Print technology trend timeline with stats."""
    print(f"\n  Technology: {trend['technology']}")
    print(f"  Period:     Last {trend['window_days']} days")
    print(f"  Total:      {trend['total_mentions']} mentions")
    print(f"  Trend:      {trend['trend'].upper()}")
    print(f"  R-squared:  {trend.get('r_squared', 'N/A')}")
    print(f"  Confidence: {trend.get('confidence', 'N/A')}")

    timeline = trend.get('timeline', [])
    if timeline:
        max_count = max(t['count'] for t in timeline) if timeline else 1
        print(f"\n  {'Week':<12} {'Count':>6}  Chart")
        print("  " + "-" * 50)
        for t in timeline:
            bar_len = int((t['count'] / max_count) * 30) if max_count > 0 else 0
            bar = "#" * bar_len
            print(f"  {t['week']:<12} {t['count']:>6}  {bar}")


def print_comparison(result: dict):
    """Print comparison result."""
    print("\n" + "=" * 60)
    print("COMPARISON RESULT:")
    print("=" * 60)
    print(result.get('answer', 'No comparison generated.'))

    comp = result.get('comparison', {})
    shared = comp.get('shared_technologies', [])
    if shared:
        print(f"\n  Shared technologies: {', '.join(shared)}")

    path = comp.get('relationship_path', {})
    if path and path.get('nodes'):
        names = [n.get('name', '?') for n in path['nodes']]
        print(f"  Path: {' -> '.join(names)} ({path.get('hops', '?')} hops)")


def print_forecast(fc: dict):
    """Print forecast result."""
    if 'error' in fc:
        print(f"  Forecast error: {fc['error']}")
        return
    print(f"\n  Technology: {fc['technology']}")
    print(f"  Current weekly avg: {fc.get('current_weekly_avg', '?')}")
    print(f"  Trend: {fc.get('trend', 'N/A')} | Confidence: {fc.get('confidence', 'N/A')}")
    predicted = fc.get('predicted_weekly', [])
    if predicted:
        print(f"  Forecast (next {fc.get('forecast_weeks', '?')} weeks): {predicted}")


def run_interactive(engine):
    """Run interactive REPL."""
    print_header()
    print("Type your question and press Enter. Type 'quit' to exit.\n"
          "Special commands:\n"
          "  /trends         - Show emerging technology signals\n"
          "  /top            - Show top technologies (30 days)\n"
          "  /trend <X>      - Show trend for technology X\n"
          "  /compare X vs Y - Compare two entities\n"
          "  /forecast <X>   - Forecast trend for technology X\n"
          "  /cooccurrence   - Show topic co-occurrence\n"
          "  /help           - Show this help\n"
          "  /quit           - Exit\n")

    from trend_analyzer import TrendAnalyzer
    analyzer = TrendAnalyzer()

    while True:
        try:
            query = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not query:
            continue

        if query.lower() in ('/quit', 'quit', 'exit', '/exit'):
            print("Goodbye!")
            break

        if query.lower() == '/help':
            print("  /trends  - Emerging signals\n  /top  - Top techs\n"
                  "  /trend <name>  - Trend for a tech\n"
                  "  /compare X vs Y  - Compare entities\n"
                  "  /forecast <name>  - Forecast a trend\n"
                  "  /cooccurrence  - Topic pairs\n  /quit  - Exit")
            continue

        if query.lower() == '/trends':
            print("\n=== Emerging Technology Signals ===")
            signals = analyzer.detect_emerging_signals()
            print_trends(signals)
            continue

        if query.lower() == '/top':
            print("\n=== Top Technologies (Last 30 Days) ===")
            top = analyzer.get_top_technologies(days=30, limit=15)
            print_top_technologies(top)
            continue

        if query.lower().startswith('/trend '):
            tech_name = query[7:].strip()
            print(f"\n=== Trend: {tech_name} ===")
            trend = analyzer.get_technology_trend(tech_name)
            print_technology_trend(trend)
            continue

        if query.lower().startswith('/compare '):
            compare_str = query[9:].strip()
            # Parse "X vs Y" or "X versus Y"
            import re
            m = re.split(r'\s+(?:vs\.?|versus)\s+', compare_str, flags=re.IGNORECASE)
            if len(m) == 2:
                e1, e2 = m[0].strip(), m[1].strip()
                print(f"\n=== Comparing: {e1} vs {e2} ===")
                result = engine.ask_comparison(e1, e2)
                print_comparison(result)
            else:
                print("  Usage: /compare Entity1 vs Entity2")
            continue

        if query.lower().startswith('/forecast '):
            tech_name = query[10:].strip()
            print(f"\n=== Forecast: {tech_name} ===")
            fc = analyzer.forecast_trend(tech_name)
            print_forecast(fc)
            continue

        if query.lower() == '/cooccurrence':
            print("\n=== Topic Co-occurrence (60 days) ===")
            pairs = analyzer.detect_topic_cooccurrence(days=60, min_cooccurrence=3)
            if pairs:
                print(f"\n  {'Tech 1':<25} {'Tech 2':<25} {'Count':>8}")
                print("  " + "-" * 60)
                for p in pairs[:15]:
                    print(f"  {p['tech1']:<25} {p['tech2']:<25} {p['cooccurrence']:>8}")
            else:
                print("  No co-occurring topics found.")
            continue

        # Regular question -> RAG pipeline
        print("\n  Searching articles & knowledge graph...")
        result = engine.ask(query)
        print_answer(result)


def main():
    parser = argparse.ArgumentParser(description='RSS Intelligence Chat System v2')
    parser.add_argument('--question', '-q', type=str, help='Single-shot question')
    parser.add_argument('--trends', action='store_true', help='Show emerging signals')
    parser.add_argument('--top', action='store_true', help='Show top technologies')
    parser.add_argument('--trend', type=str, help='Show trend for a specific technology')
    parser.add_argument('--compare', type=str, help='Compare two entities: "X vs Y"')
    parser.add_argument('--forecast', type=str, help='Forecast trend for a technology')
    parser.add_argument('--days', type=int, default=30, help='Lookback days (default: 30)')
    parser.add_argument('--verbose', '-v', action='store_true', help='Enable debug logging')
    args = parser.parse_args()

    from logging_config import setup_logging
    log_level = "DEBUG" if args.verbose else "WARNING"
    setup_logging(component="chat_cli", level=log_level)

    # Trend-only commands (no LLM needed)
    if args.trends or args.top or args.trend or args.forecast:
        from trend_analyzer import TrendAnalyzer
        analyzer = TrendAnalyzer()

        if args.trends:
            print("\n=== Emerging Technology Signals ===")
            signals = analyzer.detect_emerging_signals(lookback_days=args.days)
            print_trends(signals)

        if args.top:
            print(f"\n=== Top Technologies (Last {args.days} Days) ===")
            top = analyzer.get_top_technologies(days=args.days, limit=20)
            print_top_technologies(top)

        if args.trend:
            print(f"\n=== Trend: {args.trend} ===")
            trend = analyzer.get_technology_trend(args.trend, window_days=args.days)
            print_technology_trend(trend)

        if args.forecast:
            print(f"\n=== Forecast: {args.forecast} ===")
            fc = analyzer.forecast_trend(args.forecast)
            print_forecast(fc)

        return

    # Comparison command
    if args.compare:
        import re
        m = re.split(r'\s+(?:vs\.?|versus)\s+', args.compare, flags=re.IGNORECASE)
        if len(m) == 2:
            from chat_engine import ChatEngine
            engine = ChatEngine()
            print(f"\n=== Comparing: {m[0].strip()} vs {m[1].strip()} ===")
            result = engine.ask_comparison(m[0].strip(), m[1].strip())
            print_comparison(result)
            engine.close()
        else:
            print("Usage: --compare 'Entity1 vs Entity2'")
        return

    # Chat mode
    from chat_engine import ChatEngine
    engine = ChatEngine()

    if args.question:
        result = engine.ask(args.question)
        print_answer(result)
    else:
        run_interactive(engine)

    engine.close()


if __name__ == "__main__":
    main()
