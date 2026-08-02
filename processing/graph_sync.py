"""
Main Script for Building the Knowledge Graph (Phase 3)
Uses: neo4j_manager.py, graph_builder.py, graph_analytics.py

Usage:
    python graph_sync.py                  # Full build (no clear)
    python graph_sync.py --clear          # Clear graph + rebuild
    python graph_sync.py --analytics      # Run analytics after build
    python graph_sync.py --stats          # Show graph stats only
"""
import argparse
import logging
from datetime import datetime

from neo4j_manager import Neo4jManager
from graph_builder import GraphBuilder
from graph_analytics import GraphAnalytics

# Root logging is installed in main() via logging_config.setup_logging().
logger = logging.getLogger(__name__)


def main():
    from logging_config import setup_logging
    setup_logging(component="graph_sync")

    parser = argparse.ArgumentParser(description='Knowledge Graph Builder - RSS Intelligence Platform')
    parser.add_argument('--clear', action='store_true', help='Clear existing graph before building')
    parser.add_argument('--analytics', action='store_true', help='Run analytics after building')
    parser.add_argument('--stats', action='store_true', help='Show graph stats only (no build)')
    args = parser.parse_args()

    # Connect to Neo4j
    manager = Neo4jManager()
    manager.connect()

    if args.stats:
        analytics = GraphAnalytics(manager)
        analytics.print_stats()
        manager.close()
        return

    # Clear if requested
    if args.clear:
        logger.warning("Clearing existing graph...")
        manager.clear_database()

    # Setup schema
    manager.create_constraints()
    manager.create_indexes()

    # Build
    logger.info(f"Build started at {datetime.now()}")
    builder = GraphBuilder(manager, batch_size=1000)
    stats = builder.full_build()

    # Analytics
    if args.analytics:
        analytics = GraphAnalytics(manager)
        analytics.print_stats()

        print("\n--- Top 10 Companies ---")
        for c in analytics.get_top_companies(10):
            print(f"  {c['company']}: {c['mentions']} mentions")

        print("\n--- Technology Clusters ---")
        for cl in analytics.detect_technology_clusters(3):
            print(f"  {cl['technology']}: {cl['company_count']} companies -> {cl['top_companies']}")

    logger.info(f"Build finished at {datetime.now()}")
    manager.close()


if __name__ == "__main__":
    main()
