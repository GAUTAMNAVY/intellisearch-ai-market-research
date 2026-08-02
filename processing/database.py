# processing/database.py
import psycopg2
import yaml
import logging
from typing import Dict, Any, List, Optional
import json

logger = logging.getLogger(__name__)  

def load_config() -> Dict[str, Any]:
    """Load configuration from YAML file."""
    import os
    
    # Detect environment - check if Docker path exists
    docker_config_path = '/opt/airflow/config/settings.yaml'
    
    # Use absolute path relative to this file for local config
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    local_config_path = os.path.join(base_dir, 'config', 'settings.yaml')
    
    config_path = docker_config_path if os.path.exists(docker_config_path) else local_config_path
    
    if not os.path.exists(config_path):
        # Fallback to current directory for legacy support or if structure differs
        if os.path.exists('config/settings.yaml'):
            config_path = 'config/settings.yaml'
    
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def get_db_connection():
    """Create and return a database connection."""
    import os
    import platform
    
    config = load_config()
    db_config = config['database']
    
    # Detect environment - check if running in actual Docker container
    # On Windows, /opt/airflow might exist as a junction but we're not in Docker
    is_docker = (
        platform.system() != 'Windows' and 
        os.path.exists('/opt/airflow') and
        os.path.exists('/.dockerenv')  # Docker creates this file
    )
    
    if not is_docker:
        # Local environment (including Windows)
        db_host = 'localhost'
        db_port = 5434  # Mapped port from docker-compose
    else:
        # Docker environment
        db_host = db_config['host']
        db_port = db_config['port']
    
    return psycopg2.connect(
        host=db_host,
        port=db_port,
        database=db_config['name'],
        user=db_config['user'],
        password=db_config['password']
    )

def execute_query(query: str, params: tuple = None, fetch: bool = False):
    """Execute a SQL query with proper error handling."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    try:
        cursor.execute(query, params or ())
        
        if fetch:
            result = cursor.fetchall()
            columns = [desc[0] for desc in cursor.description]
            # CRITICAL: Commit before returning, so other queries can see the changes
            conn.commit()
            return [dict(zip(columns, row)) for row in result]
        else:
            conn.commit()
            return cursor.rowcount
            
    except Exception as e:
        conn.rollback()
        logger.error(f"Database error: {e}")
        raise
    finally:
        cursor.close()
        conn.close()

def log_audit_event(stage: str, event_type: str, details: Dict, success: bool = True):
    """Log an audit event to the database."""
    query = """
    INSERT INTO audit_log (pipeline_stage, event_type, event_details, success)
    VALUES (%s, %s, %s, %s)
    """
    execute_query(query, (stage, event_type, json.dumps(details), success))