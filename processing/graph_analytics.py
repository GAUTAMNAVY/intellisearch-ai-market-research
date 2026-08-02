"""
Graph Analytics Module
Performs advanced analytics on the Knowledge Graph to uncover insights.
Adapted for the RSS Intelligence Platform.
"""
import logging
from typing import List, Dict, Any
from neo4j_manager import Neo4jManager

logger = logging.getLogger(__name__)


class GraphAnalytics:
    """Advanced analytics on the RSS Intelligence Knowledge Graph"""

    def __init__(self, neo4j_manager: Neo4jManager):
        self.neo4j = neo4j_manager

    # ── COMPANY INTELLIGENCE ──────────────────────────────────

    def get_top_companies(self, limit: int = 10) -> List[Dict]:
        """Most mentioned companies across all articles."""
        return self.neo4j.execute_query("""
            MATCH (c:Company)<-[:MENTIONS]-(a:Article)
            RETURN c.name AS company, c.id AS id, count(a) AS mentions
            ORDER BY mentions DESC LIMIT $limit
        """, {"limit": limit})

    def get_company_technologies(self, company_name: str, limit: int = 10) -> List[Dict]:
        """What technologies is a company working on?"""
        return self.neo4j.execute_query("""
            MATCH (c:Company)-[:WORKS_ON]->(t:Technology)
            WHERE c.name = $name
            RETURN t.name AS technology, t.type AS source
            ORDER BY t.name LIMIT $limit
        """, {"name": company_name, "limit": limit})

    def get_company_topics(self, company_name: str, limit: int = 15) -> List[Dict]:
        """All topics associated with a company via shared articles."""
        return self.neo4j.execute_query("""
            MATCH (c:Company {name: $name})<-[:MENTIONS]-(a:Article)-[:HAS_TOPIC]->(t:Technology)
            RETURN t.name AS topic, count(DISTINCT a) AS article_count
            ORDER BY article_count DESC LIMIT $limit
        """, {"name": company_name, "limit": limit})

    def find_competitors(self, company_name: str, limit: int = 10) -> List[Dict]:
        """Find competitors based on shared technologies."""
        return self.neo4j.execute_query("""
            MATCH (c:Company {name: $name})-[:WORKS_ON]->(t:Technology)<-[:WORKS_ON]-(comp:Company)
            WHERE c <> comp
            WITH comp, COLLECT(DISTINCT t.name) AS shared_techs, COUNT(DISTINCT t) AS overlap
            RETURN comp.name AS competitor, overlap,
                   shared_techs[0..5] AS shared_technologies
            ORDER BY overlap DESC LIMIT $limit
        """, {"name": company_name, "limit": limit})

    # ── TECHNOLOGY INTELLIGENCE ───────────────────────────────

    def get_technology_players(self, tech_name: str, limit: int = 10) -> List[Dict]:
        """Which companies are working on a specific technology?"""
        return self.neo4j.execute_query("""
            MATCH (c:Company)-[:WORKS_ON]->(t:Technology {name: $name})
            RETURN c.name AS company, c.mention_count AS mentions
            ORDER BY mentions DESC LIMIT $limit
        """, {"name": tech_name, "limit": limit})

    def detect_technology_clusters(self, min_companies: int = 3) -> List[Dict]:
        """Find technologies with the most company involvement."""
        return self.neo4j.execute_query("""
            MATCH (c:Company)-[:WORKS_ON]->(t:Technology)
            WITH t, COLLECT(DISTINCT c.name) AS companies, COUNT(DISTINCT c) AS company_count
            WHERE company_count >= $min
            RETURN t.name AS technology, company_count, companies[0..5] AS top_companies
            ORDER BY company_count DESC
        """, {"min": min_companies})

    def get_trending_topics(self, limit: int = 15) -> List[Dict]:
        """Get most mentioned topics across all articles."""
        return self.neo4j.execute_query("""
            MATCH (a:Article)-[:HAS_TOPIC]->(t:Technology)
            RETURN t.name AS topic, count(a) AS mentions
            ORDER BY mentions DESC LIMIT $limit
        """, {"limit": limit})

    # ── PEOPLE INTELLIGENCE ───────────────────────────────────

    def get_key_people(self, domain: str, limit: int = 10) -> List[Dict]:
        """Find key people associated with a technology/topic."""
        return self.neo4j.execute_query("""
            MATCH (t:Technology {name: $domain})<-[:HAS_TOPIC]-(a:Article)-[:MENTIONS]->(p:Person)
            WITH p, COUNT(DISTINCT a) AS article_count
            OPTIONAL MATCH (p)<-[:MENTIONS]-(a2:Article)-[:MENTIONS]->(c:Company)
            WITH p, article_count, COLLECT(DISTINCT c.name)[0..3] AS associated_companies
            RETURN p.name AS person, article_count AS mentions, associated_companies
            ORDER BY article_count DESC LIMIT $limit
        """, {"domain": domain, "limit": limit})

    # ── NETWORK ANALYSIS ──────────────────────────────────────

    def find_shortest_path(self, name1: str, name2: str) -> Dict:
        """Find shortest path between any two entities."""
        results = self.neo4j.execute_query("""
            MATCH (e1) WHERE e1.name = $n1
            MATCH (e2) WHERE e2.name = $n2
            MATCH path = shortestPath((e1)-[*..6]-(e2))
            RETURN [node IN nodes(path) | node.name] AS path_nodes,
                   [rel IN relationships(path) | type(rel)] AS path_rels,
                   length(path) AS hops
        """, {"n1": name1, "n2": name2})
        return results[0] if results else {"path_nodes": [], "path_rels": [], "hops": None}

    def get_collaboration_network(self, company_name: str) -> Dict:
        """Full network profile for a company."""
        results = self.neo4j.execute_query("""
            MATCH (c:Company {name: $name})
            OPTIONAL MATCH (c)-[:WORKS_ON]->(t:Technology)
            WITH c, COLLECT(DISTINCT t.name) AS technologies
            OPTIONAL MATCH (c)<-[:MENTIONS]-(a:Article)-[:MENTIONS]->(p:Person)
            WITH c, technologies, COLLECT(DISTINCT p.name)[0..10] AS key_people
            OPTIONAL MATCH (c)-[:CO_OCCURS_WITH]-(partner:Company)
            RETURN c.name AS company,
                   SIZE(technologies) AS tech_count,
                   technologies[0..5] AS top_technologies,
                   key_people,
                   COLLECT(DISTINCT partner.name)[0..10] AS frequent_partners
        """, {"name": company_name})
        return results[0] if results else {}

    # ── GRAPH STATS ───────────────────────────────────────────

    def compute_graph_statistics(self) -> Dict[str, Any]:
        """Compute overall graph statistics."""
        stats = {
            "total_nodes": self.neo4j.get_node_count(),
            "articles": self.neo4j.get_node_count("Article"),
            "companies": self.neo4j.get_node_count("Company"),
            "people": self.neo4j.get_node_count("Person"),
            "technologies": self.neo4j.get_node_count("Technology"),
            "locations": self.neo4j.get_node_count("Location"),
            "sources": self.neo4j.get_node_count("Source"),
            "total_relationships": self.neo4j.get_relationship_count(),
            "mentions": self.neo4j.get_relationship_count("MENTIONS"),
            "has_topic": self.neo4j.get_relationship_count("HAS_TOPIC"),
            "co_occurs": self.neo4j.get_relationship_count("CO_OCCURS_WITH"),
            "works_on": self.neo4j.get_relationship_count("WORKS_ON"),
            "published_by": self.neo4j.get_relationship_count("PUBLISHED_BY"),
        }
        return stats

    def print_stats(self):
        """Pretty print graph statistics."""
        stats = self.compute_graph_statistics()
        print("\n" + "=" * 55)
        print("  KNOWLEDGE GRAPH STATISTICS")
        print("=" * 55)
        print(f"\n  Nodes:")
        print(f"    Total:         {stats['total_nodes']:>8,}")
        print(f"    Articles:      {stats['articles']:>8,}")
        print(f"    Companies:     {stats['companies']:>8,}")
        print(f"    People:        {stats['people']:>8,}")
        print(f"    Technologies:  {stats['technologies']:>8,}")
        print(f"    Locations:     {stats['locations']:>8,}")
        print(f"    Sources:       {stats['sources']:>8,}")
        print(f"\n  Relationships:")
        print(f"    Total:         {stats['total_relationships']:>8,}")
        print(f"    MENTIONS:      {stats['mentions']:>8,}")
        print(f"    HAS_TOPIC:     {stats['has_topic']:>8,}")
        print(f"    CO_OCCURS:     {stats['co_occurs']:>8,}")
        print(f"    WORKS_ON:      {stats['works_on']:>8,}")
        print(f"    PUBLISHED_BY:  {stats['published_by']:>8,}")
        print("=" * 55 + "\n")


if __name__ == "__main__":
    from logging_config import setup_logging
    setup_logging(component="graph_analytics")
    manager = Neo4jManager()
    manager.connect()
    analytics = GraphAnalytics(manager)
    analytics.print_stats()
    manager.close()
