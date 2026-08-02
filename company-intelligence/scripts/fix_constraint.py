"""
One-shot fix: add missing UNIQUE constraint on companies_extracted.raw_crawl_id.

The ON CONFLICT (raw_crawl_id) clause in extract_tier12.py requires this
constraint, but CREATE TABLE IF NOT EXISTS skipped re-creating the table
for databases that existed before the UNIQUE keyword was added to schema.sql.

Run once:
    python scripts/fix_constraint.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import psycopg2
from config.settings import settings

def ensure_unique_constraint(cur, table_name, constraint_name, column_name, order_by_clause):
    # Check if constraint already exists
    cur.execute(f"""
        SELECT 1 FROM pg_constraint
        WHERE conname = '{constraint_name}'
          AND conrelid = '{table_name}'::regclass
    """)
    if cur.fetchone() is not None:
        print(f"✓ Constraint '{constraint_name}' already exists.")
        return

    # Check for duplicates before adding (would block ALTER TABLE)
    cur.execute(f"""
        SELECT {column_name}, COUNT(*) AS n
        FROM {table_name}
        WHERE {column_name} IS NOT NULL
        GROUP BY {column_name}
        HAVING COUNT(*) > 1
    """)
    dupes = cur.fetchall()
    
    if dupes:
        print(f"⚠ Found {len(dupes)} duplicate {column_name} values in {table_name} — removing extras...")
        # Keep the best row per unique key
        cur.execute(f"""
            DELETE FROM {table_name}
            WHERE id NOT IN (
                SELECT DISTINCT ON ({column_name}) id
                FROM {table_name}
                WHERE {column_name} IS NOT NULL
                {order_by_clause}
            )
            AND {column_name} IS NOT NULL
        """)
        print(f"  Removed {cur.rowcount} duplicate rows.")

    cur.execute(f"""
        ALTER TABLE {table_name}
            ADD CONSTRAINT {constraint_name} UNIQUE ({column_name})
    """)
    print(f"✓ Constraint '{constraint_name}' added successfully.")

conn = psycopg2.connect(settings.postgres_dsn)
try:
    with conn.cursor() as cur:
        ensure_unique_constraint(
            cur, 
            "companies_extracted", 
            "companies_extracted_raw_crawl_id_key", 
            "raw_crawl_id",
            "ORDER BY raw_crawl_id, completeness_score DESC, created_at ASC"
        )
        ensure_unique_constraint(
            cur, 
            "companies_final", 
            "companies_final_extracted_id_key", 
            "extracted_id",
            "ORDER BY extracted_id, data_quality_score DESC, created_at ASC"
        )
    conn.commit()
finally:
    conn.close()
