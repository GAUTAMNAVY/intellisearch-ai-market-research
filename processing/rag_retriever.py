"""
RAG Retriever - Graph-Augmented Retrieval
Combines Qdrant vector search with Neo4j Knowledge Graph traversal.
Supports intent-aware retrieval, entity comparison, and relationship paths.

Neo4j is OPTIONAL — if it is unavailable (not running locally, or not yet
populated), every graph-enrichment method returns an empty result instead of
raising an exception.  Vector search continues to work regardless.
"""
import logging
from typing import List, Dict, Optional, Tuple
from vector_store import VectorStore
from neo4j_manager import Neo4jManager

logger = logging.getLogger(__name__)


class RAGRetriever:
    """
    Graph-augmented retrieval: combines vector similarity search
    with Neo4j Knowledge Graph traversal for rich context.
    Supports comparison queries, relationship paths, and intent-aware routing.

    Neo4j is treated as an optional enrichment layer.  If the database is
    unavailable the retriever falls back to vector-only search rather than
    raising an exception.
    """

    # Sentinel so we only attempt the Neo4j connection once per instance.
    # True  = connected successfully
    # False = connection already failed; don't retry for this instance
    _graph_ok: Optional[bool] = None

    def __init__(self, vector_store: VectorStore = None, neo4j: Neo4jManager = None):
        self.vector_store = vector_store or VectorStore()
        self.neo4j = neo4j
        self._graph_ok = None  # instance-level (not class-level)

    def _ensure_graph(self) -> bool:
        """
        Connect to Neo4j if not already connected.

        Returns True if the graph is available, False otherwise.
        Never raises — callers must check the return value before
        using self.neo4j.
        """
        # Already confirmed available
        if self._graph_ok is True and self.neo4j is not None:
            return True
        # Already confirmed unavailable for this instance — don't retry
        if self._graph_ok is False:
            return False

        # First attempt
        try:
            if self.neo4j is None:
                self.neo4j = Neo4jManager()
            self.neo4j.connect()
            self._graph_ok = True
            return True
        except Exception as exc:
            logger.warning(
                f"Neo4j unavailable — graph enrichment disabled for this session. "
                f"Reason: {exc}"
            )
            # Don't keep a half-initialised driver around
            try:
                if self.neo4j is not None:
                    self.neo4j.close()
            except Exception:
                pass
            self.neo4j = None
            self._graph_ok = False
            return False

    # ── VECTOR RETRIEVAL ──────────────────────────────────────

    def retrieve_articles(self, query: str, top_k: int = 5) -> List[Dict]:
        """Get top-k articles by vector similarity."""
        return self.vector_store.search_with_details(query, top_k)

    # ── GRAPH ENRICHMENT ──────────────────────────────────────

    def enrich_with_graph(self, article_ids: List[int]) -> Dict:
        """
        For a set of articles, fetch related graph context:
        companies, technologies, industries.
        Returns an empty dict when Neo4j is unavailable.
        """
        _empty = {'companies': [], 'technologies': [], 'industries': []}
        if not self._ensure_graph():
            return _empty

        if not article_ids:
            return _empty

        companies = self.neo4j.execute_query("""
            MATCH (a:Article)-[:MENTIONS]->(c:Company)
            WHERE a.id IN $ids
            RETURN c.name AS name, COUNT(DISTINCT a) AS article_count
            ORDER BY article_count DESC LIMIT 15
        """, {"ids": article_ids})

        technologies = self.neo4j.execute_query("""
            MATCH (a:Article)-[:HAS_TOPIC]->(t:Technology)
            WHERE a.id IN $ids
            RETURN t.name AS name, COUNT(DISTINCT a) AS article_count
            ORDER BY article_count DESC LIMIT 15
        """, {"ids": article_ids})

        industries = self.neo4j.execute_query("""
            MATCH (a:Article)-[:HAS_TOPIC]->(t:Technology)-[:BELONGS_TO]->(cat:Category)<-[:CONTAINS]-(i:Industry)
            WHERE a.id IN $ids
            RETURN i.name AS industry, cat.name AS category,
                   COLLECT(DISTINCT t.name)[0..5] AS technologies,
                   COUNT(DISTINCT a) AS article_count
            ORDER BY article_count DESC LIMIT 10
        """, {"ids": article_ids})

        return {
            'companies': companies,
            'technologies': technologies,
            'industries': industries,
        }

    # ── SEMANTIC TRIPLE QUERIES (GraphRAG) ───────────────────

    def get_semantic_relationships(self, entity_name: str) -> List[Dict]:
        """
        Query the LLM-extracted semantic triples for an entity.
        Returns precise relationships like INVESTED_IN, MANUFACTURES, LEADS, etc.
        Returns [] when Neo4j is unavailable.
        """
        if not self._ensure_graph():
            return []

        results = self.neo4j.execute_query("""
            MATCH (s)-[r]->(o)
            WHERE toLower(s.name) CONTAINS toLower($name)
              AND type(r) IN ['INVESTED_IN', 'PARTNERS_WITH', 'MANUFACTURES', 
                              'COMPETES_WITH', 'ACQUIRED', 'DEVELOPED', 'USES',
                              'HEADQUARTERED_IN', 'FOUNDED_BY', 'LEADS', 'SUPPLIES_TO']
            RETURN s.name AS subject, type(r) AS relationship, o.name AS object
            UNION
            MATCH (s)-[r]->(o)
            WHERE toLower(o.name) CONTAINS toLower($name)
              AND type(r) IN ['INVESTED_IN', 'PARTNERS_WITH', 'MANUFACTURES', 
                              'COMPETES_WITH', 'ACQUIRED', 'DEVELOPED', 'USES',
                              'HEADQUARTERED_IN', 'FOUNDED_BY', 'LEADS', 'SUPPLIES_TO']
            RETURN s.name AS subject, type(r) AS relationship, o.name AS object
            LIMIT 25
        """, {"name": entity_name})
        return results

    # ── ENTITY-SPECIFIC GRAPH QUERIES ─────────────────────────

    def get_company_context(self, company_name: str) -> Dict:
        """Full graph context for a company, including semantic triples.
        Returns an empty profile dict when Neo4j is unavailable."""
        if not self._ensure_graph():
            return {
                'name': company_name,
                'technologies': [],
                'related_companies': [],
                'article_count': 0,
                'semantic_relationships': [],
            }

        technologies = self.neo4j.execute_query("""
            MATCH (c:Company {name: $name})-[:WORKS_ON]->(t:Technology)
            RETURN t.name AS technology, 'works_on' AS source
            UNION
            MATCH (c:Company {name: $name})<-[:MENTIONS]-(a:Article)-[:HAS_TOPIC]->(t:Technology)
            RETURN t.name AS technology, 'topic' AS source
            LIMIT 20
        """, {"name": company_name})

        co_companies = self.neo4j.execute_query("""
            MATCH (c1:Company {name: $name})-[:CO_OCCURS_WITH]-(c2:Company)
            RETURN c2.name AS company, 'co_occurs' AS relation
            LIMIT 10
        """, {"name": company_name})

        article_count = self.neo4j.execute_query("""
            MATCH (c:Company {name: $name})<-[:MENTIONS]-(a:Article)
            RETURN COUNT(a) AS count
        """, {"name": company_name})

        # NEW: Semantic triple relationships (GraphRAG)
        semantic_rels = self.get_semantic_relationships(company_name)

        return {
            'name': company_name,
            'technologies': technologies,
            'related_companies': co_companies,
            'article_count': article_count[0]['count'] if article_count else 0,
            'semantic_relationships': semantic_rels,
        }

    def get_technology_context(self, tech_name: str) -> Dict:
        """Full graph context for a technology.
        Returns an empty profile dict when Neo4j is unavailable."""
        if not self._ensure_graph():
            return {
                'name': tech_name,
                'companies': [],
                'taxonomy': [],
                'related_technologies': [],
            }

        companies = self.neo4j.execute_query("""
            MATCH (c:Company)-[:WORKS_ON]->(t:Technology {name: $name})
            RETURN c.name AS company, 'works_on' AS relation
            UNION
            MATCH (c:Company)<-[:MENTIONS]-(a:Article)-[:HAS_TOPIC]->(t:Technology {name: $name})
            RETURN c.name AS company, 'mentioned_with' AS relation
            LIMIT 15
        """, {"name": tech_name})

        taxonomy = self.neo4j.execute_query("""
            MATCH (t:Technology {name: $name})-[:BELONGS_TO]->(cat:Category)<-[:CONTAINS]-(i:Industry)
            RETURN i.name AS industry, cat.name AS category
        """, {"name": tech_name})

        co_technologies = self.neo4j.execute_query("""
            MATCH (t1:Technology {name: $name})-[:CO_OCCURS_WITH]-(t2:Technology)
            RETURN t2.name AS technology
            LIMIT 10
        """, {"name": tech_name})

        return {
            'name': tech_name,
            'companies': companies,
            'taxonomy': taxonomy,
            'related_technologies': co_technologies,
        }

    # ── COMPARISON RETRIEVAL ──────────────────────────────────

    def retrieve_for_comparison(self, entity1: str, entity2: str) -> Dict:
        """
        Retrieve context for comparing two entities (companies or technologies).
        Gets individual profiles, shared technologies, and shortest path.
        Returns minimal data when Neo4j is unavailable.
        """
        if not self._ensure_graph():
            return {
                'entity1': {'name': entity1, 'technologies': [], 'related_companies': [], 'article_count': 0, 'semantic_relationships': []},
                'entity2': {'name': entity2, 'technologies': [], 'related_companies': [], 'article_count': 0, 'semantic_relationships': []},
                'shared_technologies': [],
                'relationship_path': {'nodes': [], 'relationships': [], 'hops': None},
            }

        # Try as companies first
        info1 = self.get_company_context(entity1)
        info2 = self.get_company_context(entity2)

        # Shared technologies
        shared_techs = self.neo4j.execute_query("""
            MATCH (c1:Company)-[:WORKS_ON]->(t:Technology)<-[:WORKS_ON]-(c2:Company)
            WHERE toLower(c1.name) CONTAINS toLower($e1)
              AND toLower(c2.name) CONTAINS toLower($e2)
            RETURN COLLECT(DISTINCT t.name) AS shared
        """, {"e1": entity1, "e2": entity2})

        shared = shared_techs[0]['shared'] if shared_techs else []

        # Shortest path
        path = self.find_relationship_path(entity1, entity2)

        return {
            'entity1': info1,
            'entity2': info2,
            'shared_technologies': shared,
            'relationship_path': path,
        }

    # ── RELATIONSHIP PATH ─────────────────────────────────────

    def find_relationship_path(self, name1: str, name2: str, max_hops: int = 6) -> Dict:
        """Find shortest path between any two entities in the graph.
        Returns empty path when Neo4j is unavailable."""
        if not self._ensure_graph():
            return {'nodes': [], 'relationships': [], 'hops': None}

        results = self.neo4j.execute_query("""
            MATCH (e1) WHERE toLower(e1.name) CONTAINS toLower($n1)
            MATCH (e2) WHERE toLower(e2.name) CONTAINS toLower($n2)
            MATCH path = shortestPath((e1)-[*..6]-(e2))
            RETURN [node IN nodes(path) | {name: node.name, labels: labels(node)}] AS nodes,
                   [rel IN relationships(path) | type(rel)] AS relationships,
                   length(path) AS hops
            LIMIT 1
        """, {"n1": name1, "n2": name2})

        if results:
            return results[0]
        return {'nodes': [], 'relationships': [], 'hops': None}

    # ── FULL RAG RETRIEVAL ────────────────────────────────────

    def retrieve(self, query: str, top_k: int = 5,
                 query_analysis: Dict = None) -> Dict:
        """
        Full RAG retrieval: vector search + graph enrichment.
        Optionally accepts query_analysis from QueryUnderstanding for
        intent-aware routing.
        """
        # Step 1: Vector search
        articles = self.retrieve_articles(query, top_k)

        # Step 2: Graph enrichment
        article_ids = [a['id'] for a in articles]
        graph_context = self.enrich_with_graph(article_ids)

        # Step 3: Entity detection in query
        entity_context = self._detect_entities_in_query(query)

        result = {
            'query': query,
            'articles': articles,
            'graph': graph_context,
            'entity_context': entity_context,
        }

        # Step 4: Intent-specific additions
        if query_analysis:
            intent = query_analysis.get('intent', 'search')

            if intent == 'comparison' and query_analysis.get('comparison_pair'):
                e1, e2 = query_analysis['comparison_pair']
                result['comparison'] = self.retrieve_for_comparison(e1, e2)

            elif intent == 'relationship':
                entities = query_analysis.get('entities', {})
                all_names = []
                for v in entities.values():
                    all_names.extend(v)
                if len(all_names) >= 2:
                    result['relationship_path'] = self.find_relationship_path(
                        all_names[0], all_names[1])

        return result

    def _detect_entities_in_query(self, query: str) -> Dict:
        """Try to detect company/technology names in the query for direct graph lookup.
        Returns {} when Neo4j is unavailable."""
        if not self._ensure_graph():
            return {}
        query_lower = query.lower()

        companies = self.neo4j.execute_query("""
            MATCH (c:Company)
            WHERE toLower(c.name) CONTAINS $query OR $query CONTAINS toLower(c.name)
            RETURN c.name AS name LIMIT 5
        """, {"query": query_lower})

        technologies = self.neo4j.execute_query("""
            MATCH (t:Technology)
            WHERE toLower(t.name) CONTAINS $query OR $query CONTAINS toLower(t.name)
            RETURN t.name AS name LIMIT 5
        """, {"query": query_lower})

        result = {}
        if companies:
            result['companies'] = [self.get_company_context(c['name']) for c in companies[:2]]
        if technologies:
            result['technologies'] = [self.get_technology_context(t['name']) for t in technologies[:2]]

        return result

    def close(self):
        """Idempotent cleanup of Neo4j resources."""
        if self.neo4j is not None:
            try:
                self.neo4j.close()
            except Exception as e:
                logger.warning(f"Error closing Neo4j driver: {e}")
            finally:
                self.neo4j = None

    # Context-manager support so callers can guarantee cleanup via `with`.
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def __del__(self):
        # Best-effort safety net if close() was never called.
        try:
            self.close()
        except Exception:
            pass


if __name__ == "__main__":
    from logging_config import setup_logging
    setup_logging(component="rag_retriever")
    retriever = RAGRetriever()

    query = "What companies are working on additive manufacturing?"
    print(f"\nQuery: {query}\n")

    result = retriever.retrieve(query, top_k=3)

    print(f"Articles found: {len(result['articles'])}")
    for a in result['articles']:
        print(f"  [{a['similarity_score']:.3f}] {a['title']}")

    print(f"\nCompanies: {[c['name'] for c in result['graph']['companies'][:5]]}")
    print(f"Technologies: {[t['name'] for t in result['graph']['technologies'][:5]]}")

    retriever.close()
