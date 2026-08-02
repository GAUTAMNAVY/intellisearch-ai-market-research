# processing/load_taxonomy.py
import pandas as pd
import psycopg2
import yaml
import os

# Load configuration
with open('config/settings.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Determine execution environment (Local or Docker)
# We check if the configured path exists; if not, we assume local execution
if os.path.exists(config['taxonomy']['excel_path']):
    # Docker Environment
    print("Detected Docker environment")
    db_host = config['database']['host']
    db_port = config['database']['port']
    taxonomy_path = config['taxonomy']['excel_path']
else:
    # Local Environment
    print("Detected Local environment")
    db_host = 'localhost'
    db_port = 5434  # Port mapped in docker-compose
    # Adjust path relative to project root (assuming running from root)
    taxonomy_path = os.path.join('data', 'taxonomy.xlsx')

# Database connection
conn = psycopg2.connect(
    host=db_host,
    port=db_port,
    database=config['database']['name'],
    user=config['database']['user'],
    password=config['database']['password']
)

# Load taxonomy Excel
print(f"Loading taxonomy from: {taxonomy_path}")
df = pd.read_excel(taxonomy_path)

print(f"Loaded {len(df)} taxonomy entries")

# Forward-fill NaN values (hierarchical structure)
# Empty cells should inherit from the previous row
df['Level 1 (Industries)'] = df['Level 1 (Industries)'].ffill()
df['Level 2'] = df['Level 2'].ffill()

print(f"After forward-fill:")
print(f"  - Level 1 unique values: {df['Level 1 (Industries)'].nunique()}")
print(f"  - Level 2 unique values: {df['Level 2'].nunique()}")
print(f"  - Level 3 unique values: {df['Level 3'].nunique()}")

# Get existing data to prevent duplicates
cursor = conn.cursor()
cursor.execute("SELECT LOWER(level1 || '-' || level2 || '-' || level3) AS key FROM taxonomy")
existing_keys = {row[0] for row in cursor.fetchall()}

inserted_count = 0
skipped_count = 0

# Insert new data
for _, row in df.iterrows():
    # Handle NaN values (should be minimal after ffill)
    level1 = str(row['Level 1 (Industries)']).strip() if pd.notna(row['Level 1 (Industries)']) else ''
    level2 = str(row['Level 2']).strip() if pd.notna(row['Level 2']) else ''
    level3 = str(row['Level 3']).strip() if pd.notna(row['Level 3']) else ''
    
    key = f"{level1}-{level2}-{level3}".lower()
    if key in existing_keys:
        skipped_count += 1
        continue
        
    cursor.execute(
        "INSERT INTO taxonomy (level1, level2, level3) VALUES (%s, %s, %s)",
        (level1, level2, level3)
    )
    inserted_count += 1

conn.commit()
cursor.close()
conn.close()

print(f"Taxonomy loaded successfully! Added {inserted_count} new entries. Skipped {skipped_count} existing entries.")