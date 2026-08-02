#!/usr/bin/env python3
"""
Database initialization script for Docker environment.
Runs the init.sql file to create all necessary tables and indexes.
"""
import psycopg2
from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT
import yaml
import os

# Load configuration - works both locally and in Docker
script_dir = os.path.dirname(os.path.abspath(__file__))
config_path = os.path.join(script_dir, '..', 'config', 'settings.yaml')

# Fallback to Docker path if local doesn't exist
if not os.path.exists(config_path):
    config_path = '/opt/airflow/config/settings.yaml'

with open(config_path, 'r') as f:
    config = yaml.safe_load(f)

db_config = config['database']

# Detect if running locally or in Docker
# If running locally, use localhost:5434, otherwise use postgres:5432
import socket
try:
    # Try to resolve 'postgres' hostname - only works inside Docker
    socket.gethostbyname('postgres')
    db_host = db_config['host']  # Use 'postgres'
    db_port = db_config['port']  # Use 5432
    print("Running inside Docker environment")
except socket.gaierror:
    # Running locally
    db_host = 'localhost'
    db_port = 5434  # Mapped port from docker-compose
    print("Running on local machine (outside Docker)")

# Connect to postgres database to create our database if it doesn't exist
print("Connecting to PostgreSQL server...")
conn = psycopg2.connect(
    host=db_host,
    port=db_port,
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
    host=db_host,
    port=db_port,
    database=db_config['name'],
    user=db_config['user'],
    password=db_config['password']
)
cursor = conn.cursor()

# Read and execute the init.sql file (skip the CREATE DATABASE and \c commands)
print("Reading init.sql file...")
sql_file_path = os.path.join(script_dir, 'init.sql')

# Fallback to Docker path if local doesn't exist
if not os.path.exists(sql_file_path):
    sql_file_path = '/opt/airflow/database/init.sql'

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
