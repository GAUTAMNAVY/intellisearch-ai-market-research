
import logging
import hashlib
import os
import json
import re
import requests
from typing import List, Dict, Any, Optional
from datetime import datetime
from collections import defaultdict

import psycopg2
import psycopg2.extras
from database import get_db_connection, load_config
from dotenv import load_dotenv
load_dotenv(override=True)  # override=True ensures .env always wins over stale system env vars

logger = logging.getLogger(__name__)

# Mapping from NER labels to Neo4j node labels
LABEL_MAP = {
    "ORG": "Company",
    "PERSON": "Person",
    "PRODUCT": "Technology",
    "GPE": "Location",
    "LOC": "Location",
    "NORP": "Location",       # Nationalities etc. -> Location bucket
    "TECHNOLOGY": "Technology",
}

# ── LLM TRIPLE EXTRACTOR ─────────────────────────────────────

class LLMTripleExtractor:
    """
    Uses Groq LLM to extract semantic relationship triples from article text.
    Instead of vague CO_OCCURS links, this produces precise verb-based relationships:
      (Microsoft) -[:INVESTED_IN]-> (OpenAI)
      (NVIDIA) -[:MANUFACTURES]-> (H100 GPU)
      (Apple) -[:PARTNERS_WITH]-> (Google)
    """

    TRIPLE_EXTRACTION_PROMPT = """You are a Knowledge Graph expert. Extract relationship triples from the article text.

A triple has the form: (Subject) -[RELATIONSHIP]-> (Object)

ALLOWED RELATIONSHIP TYPES (use ONLY these):
- INVESTED_IN: Financial investment, funding, acquisition  
- PARTNERS_WITH: Strategic partnership, collaboration, alliance
- MANUFACTURES: Makes, produces, builds a product or technology
- COMPETES_WITH: Direct market competitor
- ACQUIRED: Company acquired another company
- DEVELOPED: Created, developed, launched a product/technology
- USES: Uses, adopts, deploys a technology
- HEADQUARTERED_IN: Company is based in a location
- FOUNDED_BY: Company was founded by a person
- LEADS: Person leads, heads, or is CEO/CTO of an organization
- SUPPLIES_TO: Provides components, services, or products to another entity

RULES:
- Subject and Object must be SPECIFIC named entities (companies, people, products, locations).
- Do NOT use generic subjects like "the company" or "the technology".
- Extract at most 10 triples per article.
- Return ONLY valid JSON matching this schema:

{{"triples": [
    {{"subject": "Microsoft", "subject_type": "ORG", "relationship": "INVESTED_IN", "object": "OpenAI", "object_type": "ORG"}},
    {{"subject": "Jensen Huang", "subject_type": "PERSON", "relationship": "LEADS", "object": "NVIDIA", "object_type": "ORG"}}
]}}

ARTICLE TEXT:
{text}
"""

    def __init__(self, config: Dict):
        rag_cfg = config.get('rag', {})
        ext_cfg = config.get('extraction', {})
        self.openai_key = os.getenv('OPENAI_API_KEY', '') or rag_cfg.get('openai_api_key', '')
        self.openai_model = rag_cfg.get('openai_model', 'gpt-4o-mini')
        self.temperature = 0.1
        # Max chars for triple extraction — configurable via settings.yaml
        self.default_max_chars: int = int(ext_cfg.get('llm_triple_max_chars', 3000))
        self.available = bool(self.openai_key)
        if not self.available:
            logger.warning("LLMTripleExtractor: OPENAI_API_KEY not set.")

    def extract_triples(self, text: str, max_chars: Optional[int] = None) -> List[Dict]:
        """Extract semantic relationship triples from article text."""
        if not self.available or not text:
            return []

        if max_chars is None:
            max_chars = self.default_max_chars

        prompt = self.TRIPLE_EXTRACTION_PROMPT.format(text=text[:max_chars])

        url = "https://api.openai.com/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.openai_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.openai_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": 1024,
            "response_format": {"type": "json_object"}
        }

        try:
            logger.info(f"Calling OpenAI API ({self.openai_model}) for triplet extraction (Text length: {len(text[:max_chars])} chars)...")
            start_time = datetime.now()
            resp = requests.post(url, json=payload, headers=headers, timeout=45)
            duration = (datetime.now() - start_time).total_seconds()
            
            if not resp.ok:
                logger.warning(f"OpenAI Triple API Error {resp.status_code} ({duration:.1f}s): {resp.text[:200]}")
                return []

            resp_json = resp.json()
            
            # --- Token Usage Calculation ---
            usage = resp_json.get("usage", {})
            pt = usage.get("prompt_tokens", 0)
            ct = usage.get("completion_tokens", 0)
            total_t = pt + ct
            # gpt-4o-mini pricing: $0.150/1M input, $0.600/1M output
            call_cost = (pt / 1_000_000 * 0.15) + (ct / 1_000_000 * 0.60)
            
            raw = resp_json['choices'][0]['message']['content'].strip()
            data = json.loads(raw)
            triples = data.get("triples", [])
            
            logger.info(
                f"OpenAI API call successful ({duration:.1f}s) | "
                f"Tokens: {pt:,} IN + {ct:,} OUT ({total_t:,} Total) | "
                f"Cost: ${call_cost:.5f} | "
                f"Extracted: {len(triples)} triples"
            )
            return triples
        except Exception as e:
            logger.error(f"LLM triple extraction error: {e}")
            return []


# ── ALLOWED RELATIONSHIP TYPES ───────────────────────────────

ALLOWED_RELATIONSHIPS = {
    "INVESTED_IN", "PARTNERS_WITH", "MANUFACTURES", "COMPETES_WITH",
    "ACQUIRED", "DEVELOPED", "USES", "HEADQUARTERED_IN",
    "FOUNDED_BY", "LEADS", "SUPPLIES_TO"
}


class GraphBuilder:
    """Builds Knowledge Graph from PostgreSQL data into Neo4j"""

    def __init__(self, neo4j_manager, batch_size: int = 1000):
        self.neo4j = neo4j_manager
        self.batch_size = batch_size
        self.config = load_config()
        self.triple_extractor = LLMTripleExtractor(self.config)

    # ── UTILITY METHODS ─────────────────────────────────────────

    def _get_pg_connection(self):
        """Return a PostgreSQL connection with server-side cursors enabled."""
        conn = get_db_connection()
        return conn

    # ── ARTICLE NODES ─────────────────────────────────────────

    def build_article_nodes(self, conn) -> int:
        """Create Article nodes from raw_articles using keyset pagination."""
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

        total = 0
        last_id = 0
        logger.info("Building Article nodes...")

        while True:
            cur.execute("""
                SELECT id, title, article_url, feed_url, published_date, categories
                FROM raw_articles
                WHERE id > %s AND processing_status = 'processed'
                ORDER BY id
                LIMIT %s
            """, (last_id, self.batch_size))
            rows = cur.fetchall()
            if not rows:
                break

            articles = []
            for r in rows:
                articles.append({
                    "id": r['id'],
                    "title": r['title'],
                    "url": r['article_url'],
                    "published_date": r['published_date'].isoformat() if r['published_date'] else None,
                    "categories": r['categories'],
                    "feed_url": r['feed_url'],
                })
                last_id = r['id']

            if articles:
                cypher = """
                UNWIND $batch AS row
                MERGE (a:Article {id: row.id})
                SET a.title = row.title,
                    a.url = row.url,
                    a.published_date = row.published_date,
                    a.categories = row.categories
                WITH a, row
                WHERE row.feed_url IS NOT NULL
                MERGE (s:Source {domain: row.feed_url})
                MERGE (a)-[:PUBLISHED_BY]->(s)
                """
                with self.neo4j.session() as session:
                    session.run(cypher, batch=articles)

            total += len(rows)
            logger.info(f"  Articles: {total} synced...")

        cur.close()
        logger.info(f"Article sync complete. Total: {total}")
        return total

    # ── ENTITY / CONCEPT NODES ────────────────────────────────

    def build_entity_nodes(self, conn) -> int:
        """
        Create typed entity nodes (Company, Person, Technology, Location)
        from canonical_concepts using concept_type for label assignment.
        """
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

        total = 0
        last_id = 0
        logger.info("Building Entity nodes (typed)...")

        while True:
            cur.execute("""
                SELECT id, canonical_name, concept_type, mention_count
                FROM canonical_concepts
                WHERE id > %s
                ORDER BY id
                LIMIT %s
            """, (last_id, self.batch_size))
            rows = cur.fetchall()
            if not rows:
                break

            by_label = defaultdict(list)
            for r in rows:
                label = LABEL_MAP.get(r['concept_type'], "Entity")
                by_label[label].append({
                    "id": r['id'],
                    "name": r['canonical_name'],
                    "type": r['concept_type'],
                    "mention_count": r['mention_count'] or 0,
                })
                last_id = r['id']

            for label, nodes in by_label.items():
                self.neo4j.batch_create_nodes(label, nodes, unique_key="id")

            total += len(rows)
            logger.info(f"  Entities: {total} synced...")

        cur.close()
        logger.info(f"Entity sync complete. Total: {total}")
        return total

    # ── TECHNOLOGY NODES ──────────────────────────────────────

    def build_technology_nodes(self, conn) -> int:
        """
        Create Technology nodes from extracted_technologies.
        These are distinct from NER-based entities — they come from taxonomy matching.
        """
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        logger.info("Building Technology nodes from taxonomy...")
        cur.execute("SELECT DISTINCT original_term FROM extracted_technologies")
        rows = cur.fetchall()

        if rows:
            techs = []
            for r in rows:
                tech_id = hashlib.md5(r['original_term'].lower().encode()).hexdigest()[:12]
                techs.append({
                    "id": tech_id,
                    "name": r['original_term'],
                    "type": "TAXONOMY",
                })
            for i in range(0, len(techs), self.batch_size):
                chunk = techs[i:i+self.batch_size]
                self.neo4j.batch_create_nodes("Technology", chunk, unique_key="id")
            logger.info(f"Technology nodes created: {len(techs)}")

        cur.close()
        return len(rows) if rows else 0

    # ── MENTION RELATIONSHIPS ─────────────────────────────────

    def build_mention_relationships(self, conn) -> int:
        """
        Create (:Article)-[:MENTIONS]->(:Company|Person|Technology|Location)
        Path: extracted_entities -> entity_vectors -> entity_canonical_map -> canonical_concepts
        """
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

        total = 0
        last_article_id = 0
        logger.info("Building MENTIONS relationships...")

        while True:
            cur.execute("""
                SELECT DISTINCT e.article_id, c.id AS concept_id
                FROM extracted_entities e
                JOIN entity_vectors v ON e.entity_text = v.entity_text
                JOIN entity_canonical_map m ON v.id = m.entity_id
                JOIN canonical_concepts c ON m.canonical_id = c.id
                WHERE e.article_id > %s
                ORDER BY e.article_id
                LIMIT %s
            """, (last_article_id, self.batch_size))
            rows = cur.fetchall()
            if not rows:
                break

            batch = [{"article_id": r['article_id'], "concept_id": r['concept_id']} for r in rows]
            cypher = """
            UNWIND $batch AS row
            MATCH (a:Article {id: row.article_id})
            MATCH (c) WHERE c.id = row.concept_id
            MERGE (a)-[:MENTIONS]->(c)
            """
            with self.neo4j.session() as session:
                session.run(cypher, batch=batch)

            total += len(rows)
            last_article_id = rows[-1]['article_id']
            logger.info(f"  MENTIONS batch: {total} total...")

        cur.close()
        logger.info(f"MENTIONS relationships complete. Total: {total}")
        return total

    # ── TECHNOLOGY RELATIONSHIPS ──────────────────────────────

    def build_technology_relationships(self, conn) -> int:
        """
        Create (:Article)-[:HAS_TOPIC]->(:Technology)
        from extracted_technologies.
        """
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor, name='tech_rel_cursor')
        cur.itersize = self.batch_size

        total = 0
        logger.info("Building HAS_TOPIC relationships...")
        cur.execute("SELECT article_id, original_term FROM extracted_technologies")
        while True:
            rows = cur.fetchmany(self.batch_size)
            if not rows:
                break
            cypher = """
            UNWIND $batch AS row
            MATCH (a:Article {id: row.article_id})
            MERGE (t:Technology {name: row.tech_name})
            MERGE (a)-[:HAS_TOPIC]->(t)
            """
            batch = [{"article_id": r['article_id'], "tech_name": r['original_term']} for r in rows]
            with self.neo4j.session() as session:
                session.run(cypher, batch=batch)
            total += len(rows)
            logger.info(f"  HAS_TOPIC: {total} processed...")

        cur.close()
        logger.info(f"HAS_TOPIC relationships complete. Total: {total}")
        return total

    # ── CO-OCCURRENCE RELATIONSHIPS ───────────────────────────

    def build_cooccurrence_relationships(self, conn, min_cooccurrences: int = 3) -> int:
        """
        Create (:Company)-[:CO_OCCURS_WITH]->(:Company) etc.
        Based on entities appearing in the same articles.
        This query is heavy; we keep the LIMIT to avoid overwhelming the system.
        """
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        logger.info(f"Building CO_OCCURS relationships (min={min_cooccurrences})...")

        cur.execute("""
            SELECT c1.id AS id1, c2.id AS id2, COUNT(DISTINCT e1.article_id) AS cnt
            FROM extracted_entities e1
            JOIN entity_vectors v1 ON e1.entity_text = v1.entity_text
            JOIN entity_canonical_map m1 ON v1.id = m1.entity_id
            JOIN canonical_concepts c1 ON m1.canonical_id = c1.id
            JOIN extracted_entities e2 ON e1.article_id = e2.article_id AND e1.id < e2.id
            JOIN entity_vectors v2 ON e2.entity_text = v2.entity_text
            JOIN entity_canonical_map m2 ON v2.id = m2.entity_id
            JOIN canonical_concepts c2 ON m2.canonical_id = c2.id
            WHERE c1.id <> c2.id
            GROUP BY c1.id, c2.id
            HAVING COUNT(DISTINCT e1.article_id) >= %s
            ORDER BY cnt DESC
            LIMIT 5000
        """, (min_cooccurrences,))
        rows = cur.fetchall()

        if rows:
            cypher = """
            UNWIND $batch AS row
            MATCH (a) WHERE a.id = row.id1
            MATCH (b) WHERE b.id = row.id2
            MERGE (a)-[r:CO_OCCURS_WITH]-(b)
            SET r.count = row.cnt
            """
            with self.neo4j.session() as session:
                session.run(cypher, batch=[{"id1": r['id1'], "id2": r['id2'], "cnt": r['cnt']} for r in rows])

        cur.close()
        logger.info(f"CO_OCCURS relationships complete. Total: {len(rows)}")
        return len(rows) if rows else 0

    # ── TAXONOMY HIERARCHY ─────────────────────────────────────

    def build_taxonomy_hierarchy(self, conn) -> int:
        """
        Create (:Industry)-[:CONTAINS]->(:Category)-[:CONTAINS]->(:Technology)
        from the PostgreSQL taxonomy table (level1, level2, level3).
        """
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor, name='taxonomy_cursor')
        cur.itersize = self.batch_size

        total = 0
        logger.info("Building Taxonomy hierarchy (Industry -> Category -> Technology)...")

        cur.execute("""
            SELECT DISTINCT level1, level2, level3
            FROM taxonomy
            WHERE level1 IS NOT NULL AND level1 != ''
            ORDER BY level1, level2, level3
        """)
        while True:
            rows = cur.fetchmany(self.batch_size)
            if not rows:
                break
            batch = []
            for r in rows:
                batch.append({
                    "industry": r['level1'].strip(),
                    "category": r['level2'].strip() if r['level2'] else '',
                    "technology": r['level3'].strip() if r['level3'] else '',
                })
            cypher = """
            UNWIND $batch AS row
            MERGE (i:Industry {name: row.industry})
            WITH i, row
            WHERE row.category <> ''
            MERGE (cat:Category {name: row.category})
            MERGE (i)-[:CONTAINS]->(cat)
            WITH cat, row
            WHERE row.technology <> ''
            MERGE (t:Technology {name: row.technology})
            MERGE (cat)-[:CONTAINS]->(t)
            """
            with self.neo4j.session() as session:
                session.run(cypher, batch=batch)
            total += len(rows)
            logger.info(f"  Taxonomy hierarchy: {total} rows processed...")

        cur.close()
        logger.info(f"Taxonomy hierarchy built: processed {total} rows")
        return total

    # ── AUTO-CLASSIFY EXTRACTED TECH INTO TAXONOMY ─────────────

    def classify_technologies(self, conn) -> int:
        """
        Auto-classify RSS-extracted Technology nodes into the taxonomy.
        Uses extracted_technologies.technology_id -> taxonomy to create:
          (:Technology)-[:BELONGS_TO]->(:Category)
        This links every extracted tech term to its taxonomy Category and Industry.
        """
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor, name='classify_cursor')
        cur.itersize = self.batch_size

        total = 0
        logger.info("Auto-classifying extracted technologies into taxonomy...")

        cur.execute("""
            SELECT DISTINCT et.original_term, t.level1, t.level2, t.level3
            FROM extracted_technologies et
            JOIN taxonomy t ON et.technology_id = t.id
            WHERE t.level2 IS NOT NULL AND t.level2 != ''
        """)
        while True:
            rows = cur.fetchmany(self.batch_size)
            if not rows:
                break
            batch = []
            for r in rows:
                batch.append({
                    "tech_name": r['original_term'],
                    "category": r['level2'].strip(),
                    "industry": r['level1'].strip(),
                    "taxonomy_tech": r['level3'].strip() if r['level3'] else '',
                })
            cypher = """
            UNWIND $batch AS row
            MATCH (t:Technology {name: row.tech_name})
            MATCH (cat:Category {name: row.category})
            MERGE (t)-[:BELONGS_TO]->(cat)
            WITH t, row
            WHERE row.taxonomy_tech <> ''
            MATCH (tax:Technology {name: row.taxonomy_tech})
            WHERE t <> tax
            MERGE (t)-[:CLASSIFIED_AS]->(tax)
            """
            with self.neo4j.session() as session:
                session.run(cypher, batch=batch)
            total += len(rows)
            logger.info(f"  Classified {total} terms...")

        cur.close()
        logger.info(f"Classified {total} technology terms into taxonomy")
        return total

    # ── INFERRED RELATIONSHIPS ────────────────────────────────

    def infer_works_on_relationships(self, min_articles: int = 3) -> None:
        """
        Infer (:Company)-[:WORKS_ON]->(:Technology) from co-mentions in articles.
        """
        logger.info(f"Inferring WORKS_ON relationships (min_articles={min_articles})...")
        cypher = """
        MATCH (c:Company)<-[:MENTIONS]-(a:Article)-[:HAS_TOPIC]->(t:Technology)
        WITH c, t, COUNT(DISTINCT a) AS shared
        WHERE shared >= $min_articles
        MERGE (c)-[r:WORKS_ON]->(t)
        SET r.article_count = shared
        RETURN count(r) as cnt
        """
        try:
            result = self.neo4j.execute_query(cypher, {"min_articles": min_articles})
            cnt = result[0]['cnt'] if result else 0
            logger.info(f"Inferred {cnt} WORKS_ON relationships")
        except Exception as e:
            logger.error(f"Error inferring WORKS_ON: {e}")

    # ── GRAPHRAG: LLM SEMANTIC TRIPLE EXTRACTION ──────────────

    # Minimum extracted technologies an article must have to qualify
    # for the expensive LLM semantic-triple extraction step.
    # Articles below this threshold are typically press releases, stubs,
    # or paywalled pages that trafilatura couldn't fully retrieve —
    # they produce 0-1 triples and waste API budget.
    MIN_TECH_FOR_TRIPLES = 2

    def build_semantic_triples(self, conn) -> int:
        """
        Uses LLM to extract precise semantic relationship triples from articles.
        Creates edges like:
          (Microsoft) -[:INVESTED_IN]-> (OpenAI)
          (NVIDIA) -[:MANUFACTURES]-> (H100 GPU)
          (Jensen Huang) -[:LEADS]-> (NVIDIA)

        Cost-Optimisation: Only articles with >= MIN_TECH_FOR_TRIPLES extracted
        technologies are sent to the LLM.  Low-value articles (press releases,
        paywalled stubs, etc.) are skipped — they produce 0-1 triples and waste
        ~1,250 tokens each for no graph value.
        """
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

        total_triples  = 0
        skipped_count  = 0
        eligible_count = 0
        last_id        = 0

        logger.info(
            f"  Filter: articles with >= {self.MIN_TECH_FOR_TRIPLES} extracted "
            "technologies only (cost-optimisation)"
        )
        logger.info("=" * 50)
        
        # --- IDEMPOTENCY CHECK ---
        # Fetch all article IDs that already have triples in Neo4j to avoid duplicate API charges
        already_processed_ids = set()
        try:
            cypher_get_processed = "MATCH ()-[r]->() WHERE r.source_article IS NOT NULL RETURN DISTINCT r.source_article as a_id"
            with self.neo4j.session() as session:
                res = session.run(cypher_get_processed)
                already_processed_ids = {record["a_id"] for record in res if record["a_id"] is not None}
            logger.info(f"  [Cache Check] Found {len(already_processed_ids)} articles already embedded with triples in Neo4j. They will be skipped.")
        except Exception as e:
            logger.warning(f"  [Cache Check] Could not verify existing triples: {e}")

        while True:
            # ── Fetch batch, pre-filtering by technology count ─────────────
            # The subquery counts extracted_technologies rows linked to each
            # processed_article.  Only articles with >= MIN_TECH_FOR_TRIPLES
            # are returned, skipping the LLM call for low-value articles.
            cur.execute("""
                SELECT ra.id, pa.clean_text,
                       tech_counts.tech_count
                FROM raw_articles ra
                JOIN processed_articles pa ON pa.raw_article_id = ra.id
                JOIN (
                    SELECT article_id, COUNT(*) AS tech_count
                    FROM extracted_technologies
                    GROUP BY article_id
                ) tech_counts ON tech_counts.article_id = pa.id
                WHERE ra.id > %s
                  AND ra.processing_status = 'processed'
                  AND tech_counts.tech_count >= %s
                ORDER BY ra.id
                LIMIT %s
            """, (last_id, self.MIN_TECH_FOR_TRIPLES, 50))
            rows = cur.fetchall()
            if not rows:
                break

            for r in rows:
                article_id = r['id']
                text       = r['clean_text'] or ''
                tech_count = r['tech_count']
                last_id    = article_id

                # Cache check to prevent double API billing
                if article_id in already_processed_ids:
                    skipped_count += 1
                    continue

                if len(text) < 100:
                    skipped_count += 1
                    continue

                eligible_count += 1
                # Format a beautiful visible log for every API hit
                logger.info(
                    f"  [API Task #{eligible_count}] Extracting triples for Article {article_id} "
                    f"({tech_count} technologies found)..."
                )
                triples = self.triple_extractor.extract_triples(text)

                for tri in triples:
                    subj = tri.get('subject', '').strip()
                    rel = tri.get('relationship', '').upper().strip()
                    obj = tri.get('object', '').strip()
                    subj_type = tri.get('subject_type', 'ORG')
                    obj_type = tri.get('object_type', 'ORG')

                    # Validate relationship type
                    if rel not in ALLOWED_RELATIONSHIPS:
                        continue
                    if not subj or not obj:
                        continue

                    subj_label = LABEL_MAP.get(subj_type, "Entity")
                    obj_label = LABEL_MAP.get(obj_type, "Entity")

                    # Create nodes and the semantic relationship
                    cypher = f"""
                    MERGE (s:{subj_label} {{name: $subj}})
                    MERGE (o:{obj_label} {{name: $obj}})
                    MERGE (s)-[r:{rel}]->(o)
                    SET r.source_article = $article_id
                    """
                    try:
                        with self.neo4j.session() as session:
                            session.run(cypher, subj=subj, obj=obj, article_id=article_id)
                        total_triples += 1
                    except Exception as e:
                        logger.error(f"Failed to create triple ({subj})-[:{rel}]->({obj}): {e}")

                if len(triples) > 0:
                    logger.info(f"    ↳ Success: Saved {len(triples)} triples to Neo4j.")
                else:
                    logger.info(f"    ↳ Finished: No strong relationship triples found.")

            logger.info(f"  --- Batch Complete. {total_triples} total triples created so far ---")

        cur.close()

        # ── Cost-saving summary ────────────────────────────────────────────
        tokens_saved    = skipped_count * 1_250          # ~1,250 tokens per skipped article
        cost_saved_usd  = (tokens_saved / 1_000_000) * 0.375   # blended input+output rate
        logger.info(
            f"Semantic triple extraction complete.\n"
            f"  Articles eligible (≥{self.MIN_TECH_FOR_TRIPLES} techs) : {eligible_count}\n"
            f"  Articles skipped  (<{self.MIN_TECH_FOR_TRIPLES} techs) : {skipped_count}\n"
            f"  Triples created                                : {total_triples}\n"
            f"  Estimated tokens saved by filter               : {tokens_saved:,}\n"
            f"  Estimated API cost saved                       : ${cost_saved_usd:.4f}"
        )
        return total_triples

    # ── FULL BUILD ────────────────────────────────────────────

    def full_build(self) -> Dict[str, int]:
        """Execute the complete graph build pipeline."""
        logger.info("=" * 60)
        logger.info("STARTING FULL GRAPH BUILD (with GraphRAG Triples)")
        logger.info("=" * 60)

        stats = {}
        conn = None
        try:
            conn = self._get_pg_connection()

            # Step 1: Nodes
            stats['articles'] = self.build_article_nodes(conn)
            stats['entities'] = self.build_entity_nodes(conn)
            stats['technologies'] = self.build_technology_nodes(conn)

            # Step 2: Taxonomy hierarchy + classification
            stats['taxonomy'] = self.build_taxonomy_hierarchy(conn)
            stats['classified'] = self.classify_technologies(conn)

            # Step 3: Standard Relationships
            stats['mentions'] = self.build_mention_relationships(conn)
            stats['has_topic'] = self.build_technology_relationships(conn)
            stats['co_occurs'] = self.build_cooccurrence_relationships(conn, min_cooccurrences=3)

            # Step 4: Inferred
            self.infer_works_on_relationships(min_articles=3)

            # Step 5: NEW — GraphRAG Semantic Triples (LLM-powered)
            stats['semantic_triples'] = self.build_semantic_triples(conn)

            # Step 6: Final counts
            stats['total_nodes'] = self.neo4j.get_node_count()
            stats['total_rels'] = self.neo4j.get_relationship_count()
            stats['companies'] = self.neo4j.get_node_count("Company")
            stats['persons'] = self.neo4j.get_node_count("Person")
            stats['tech_nodes'] = self.neo4j.get_node_count("Technology")
            stats['locations'] = self.neo4j.get_node_count("Location")
            stats['industries'] = self.neo4j.get_node_count("Industry")
            stats['categories'] = self.neo4j.get_node_count("Category")
            stats['works_on'] = self.neo4j.get_relationship_count("WORKS_ON")
            stats['contains'] = self.neo4j.get_relationship_count("CONTAINS")
            stats['belongs_to'] = self.neo4j.get_relationship_count("BELONGS_TO")
            # Count new semantic relationships
            for rel in ALLOWED_RELATIONSHIPS:
                cnt = self.neo4j.get_relationship_count(rel)
                if cnt > 0:
                    stats[f'rel_{rel.lower()}'] = cnt

        except Exception as e:
            logger.error(f"Graph build failed: {e}", exc_info=True)
            raise
        finally:
            if conn:
                conn.close()

        logger.info("=" * 60)
        logger.info("GRAPH BUILD COMPLETE (with GraphRAG)")
        for k, v in stats.items():
            logger.info(f"  {k}: {v:,}")
        logger.info("=" * 60)

        return stats
