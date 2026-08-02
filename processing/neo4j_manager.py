"""
Neo4j Connection Manager
Handles connection pooling and query execution for the Knowledge Graph.
Adapted for the RSS Intelligence Platform database schema.
"""
from neo4j import GraphDatabase
from typing import List, Dict, Any, Optional
import logging
import os
from contextlib import contextmanager

logger = logging.getLogger(__name__)


class Neo4jManager:
    """Manages Neo4j database connections and operations"""

    def __init__(self, uri: str = None, user: str = None, password: str = None, database: str = "neo4j"):
        self.uri = uri or os.getenv("NEO4J_URI", "bolt://localhost:7687")
        self.user = user or os.getenv("NEO4J_USER", "neo4j")
        self.password = password or os.getenv("NEO4J_PASSWORD", "password")
        self.database = database
        self.driver = None

    def connect(self):
        """Establish connection to Neo4j"""
        try:
            self.driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
            self.driver.verify_connectivity()
            logger.info(f"Connected to Neo4j at {self.uri}")
        except Exception as e:
            logger.error(f"Failed to connect to Neo4j: {e}")
            raise

    def close(self):
        """Close Neo4j connection"""
        if self.driver:
            self.driver.close()
            logger.info("Neo4j connection closed")

    @contextmanager
    def session(self):
        """Context manager for Neo4j sessions"""
        session = self.driver.session(database=self.database)
        try:
            yield session
        finally:
            session.close()

    def execute_query(self, query: str, parameters: Dict[str, Any] = None) -> List[Dict]:
        """Execute a read query and return results as list of dicts."""
        parameters = parameters or {}
        with self.session() as session:
            result = session.run(query, parameters)
            return [dict(record) for record in result]

    def execute_write(self, query: str, parameters: Dict[str, Any] = None) -> None:
        """Execute a write query (CREATE, MERGE, DELETE)."""
        parameters = parameters or {}
        with self.session() as session:
            session.run(query, parameters)

    def batch_create_nodes(self, node_type: str, nodes: List[Dict[str, Any]],
                           unique_key: str = "id") -> None:
        """Batch create/merge nodes using UNWIND."""
        if not nodes:
            return
        query = f"""
        UNWIND $nodes AS node
        MERGE (n:{node_type} {{{unique_key}: node.{unique_key}}})
        SET n += node
        """
        with self.session() as session:
            session.run(query, {"nodes": nodes})
        logger.info(f"Created/updated {len(nodes)} {node_type} nodes")

    def batch_create_relationships(self, rel_type: str, relationships: List[Dict[str, Any]],
                                   start_label: str, end_label: str,
                                   start_key: str = "id", end_key: str = "id") -> None:
        """Batch create relationships between nodes."""
        if not relationships:
            return
        query = f"""
        UNWIND $rels AS rel
        MATCH (a:{start_label} {{{start_key}: rel.start_id}})
        MATCH (b:{end_label} {{{end_key}: rel.end_id}})
        MERGE (a)-[r:{rel_type}]->(b)
        SET r += rel.properties
        """
        with self.session() as session:
            session.run(query, {"rels": relationships})
        logger.info(f"Created {len(relationships)} {rel_type} relationships")

    def create_indexes(self):
        """Create indexes for faster lookups."""
        indexes = [
            "CREATE INDEX IF NOT EXISTS FOR (a:Article) ON (a.id)",
            "CREATE INDEX IF NOT EXISTS FOR (a:Article) ON (a.url)",
            "CREATE INDEX IF NOT EXISTS FOR (c:Company) ON (c.id)",
            "CREATE INDEX IF NOT EXISTS FOR (c:Company) ON (c.name)",
            "CREATE INDEX IF NOT EXISTS FOR (p:Person) ON (p.id)",
            "CREATE INDEX IF NOT EXISTS FOR (p:Person) ON (p.name)",
            "CREATE INDEX IF NOT EXISTS FOR (t:Technology) ON (t.id)",
            "CREATE INDEX IF NOT EXISTS FOR (t:Technology) ON (t.name)",
            "CREATE INDEX IF NOT EXISTS FOR (l:Location) ON (l.id)",
            "CREATE INDEX IF NOT EXISTS FOR (l:Location) ON (l.name)",
            "CREATE INDEX IF NOT EXISTS FOR (s:Source) ON (s.domain)",
        ]
        for q in indexes:
            try:
                self.execute_write(q)
            except Exception as e:
                logger.warning(f"Index creation warning: {e}")
        logger.info("Indexes created")

    def create_constraints(self):
        """Create uniqueness constraints."""
        constraints = [
            "CREATE CONSTRAINT IF NOT EXISTS FOR (a:Article) REQUIRE a.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (c:Company) REQUIRE c.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (p:Person) REQUIRE p.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (t:Technology) REQUIRE t.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (l:Location) REQUIRE l.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (s:Source) REQUIRE s.domain IS UNIQUE",
        ]
        for q in constraints:
            try:
                self.execute_write(q)
            except Exception as e:
                logger.warning(f"Constraint creation warning: {e}")
        logger.info("Constraints created")

    def get_node_count(self, label: Optional[str] = None) -> int:
        if label:
            query = f"MATCH (n:{label}) RETURN count(n) as count"
        else:
            query = "MATCH (n) RETURN count(n) as count"
        result = self.execute_query(query)
        return result[0]['count'] if result else 0

    def get_relationship_count(self, rel_type: Optional[str] = None) -> int:
        if rel_type:
            query = f"MATCH ()-[r:{rel_type}]->() RETURN count(r) as count"
        else:
            query = "MATCH ()-[r]->() RETURN count(r) as count"
        result = self.execute_query(query)
        return result[0]['count'] if result else 0

    def clear_database(self):
        """WARNING: Deletes all nodes and relationships."""
        self.execute_write("MATCH (n) DETACH DELETE n")
        logger.warning("Neo4j database cleared!")


if __name__ == "__main__":
    from logging_config import setup_logging
    setup_logging(component="neo4j_manager")
    manager = Neo4jManager()
    manager.connect()
    manager.create_constraints()
    manager.create_indexes()
    print(f"Total nodes: {manager.get_node_count()}")
    manager.close()
