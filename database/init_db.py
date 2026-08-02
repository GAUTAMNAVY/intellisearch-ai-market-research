#!/usr/bin/env python3
"""
Database initialization script.
Runs the init.sql file to create all necessary tables and indexes.
"""
import psycopg2
from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT
import yaml
import os

# Load configuration
config_path = 'config/settings.yaml'
with open(config_path, 'r') as f:
    config = yaml.safe_load(f)

db_config = config['database']

# First, connect to postgres database to create our database if it doesn't exist
print("Connecting to PostgreSQL server...")
conn = psycopg2.connect(
    host='localhost',  # Local connection
    port=5434,  # Mapped port from docker-compose
    database='postgres',  # Default postgres database
    user=db_config['user'],
    password=db_config['password']
)
conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
cursor = conn.cursor()

# Check if database exists
cursor.execute(f"SELECT 1 FROM pg_database WHERE datname = '{db_config['name']}'")
exists = cursor.fetchone()

if not exists:
    print(f"Creating database '{db_config['name']}'...")
    cursor.execute(f"CREATE DATABASE {db_config['name']}")
    print(f"Database '{db_config['name']}' created successfully!")
else:
    print(f"Database '{db_config['name']}' already exists.")

cursor.close()
conn.close()

# Now connect to our database and create tables
print(f"\nConnecting to database '{db_config['name']}'...")
conn = psycopg2.connect(
    host='localhost',
    port=5434,
    database=db_config['name'],
    user=db_config['user'],
    password=db_config['password']
)
cursor = conn.cursor()

# Read and execute the init.sql file (skip the CREATE DATABASE and \c commands)
print("Reading init.sql file...")
sql_file_path = os.path.join('database', 'init.sql')
with open(sql_file_path, 'r', encoding='utf-8') as f:
    sql_content = f.read()

# Remove carriage returns and normalize line endings
sql_content = sql_content.replace('\r\n', '\n').replace('\r', '\n')

# Process line by line to remove comments while preserving structure
processed_lines = []
for line in sql_content.split('\n'):
    # Skip lines that start with -- or \c or contain CREATE DATABASE
    stripped = line.strip()
    if stripped.startswith('--') or stripped.startswith('\\c') or 'CREATE DATABASE' in line:
        continue
    
    # Remove inline comments (-- at end of line)
    if '--' in line:
        line = line.split('--')[0]
    
    # Only add non-empty lines
    if line.strip():
        processed_lines.append(line)

# Join lines with newlines to preserve structure
full_sql = '\n'.join(processed_lines)

# Split by semicolons to get complete statements
sql_statements = [s.strip() for s in full_sql.split(';') if s.strip()]

print(f"Found {len(sql_statements)} SQL statements to execute\n")

# Execute each statement
for i, statement in enumerate(sql_statements, 1):
    try:
        # Get a preview of the statement for logging
        preview = ' '.join(statement.split()[:8])
        print(f"[{i}/{len(sql_statements)}] Executing: {preview}...")
        cursor.execute(statement)
        conn.commit()
        print(f"  [OK] Success")
    except psycopg2.errors.DuplicateTable:
        print(f"  [SKIP] Table already exists")
        conn.rollback()
    except psycopg2.errors.DuplicateObject:
        print(f"  [SKIP] Object already exists")
        conn.rollback()
    except Exception as e:
        print(f"  [ERROR] {e}")
        conn.rollback()

print("\nDatabase initialization complete!")
cursor.close()
conn.close()
