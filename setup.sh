#!/usr/bin/env bash
# =============================================================================
# RSS Intelligence Platform — One-Command Setup Script
# Usage: bash setup.sh
# Run inside Git Bash (Windows) or any bash-compatible shell (Linux/macOS)
# =============================================================================

set -euo pipefail

# ── Colours ────────────────────────────────────────────────────────────────────
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Colour

info()    { echo -e "${BLUE}[INFO]${NC}  $*"; }
success() { echo -e "${GREEN}[OK]${NC}    $*"; }
warn()    { echo -e "${YELLOW}[WARN]${NC}  $*"; }
error()   { echo -e "${RED}[ERROR]${NC} $*"; exit 1; }

echo ""
echo -e "${BLUE}╔══════════════════════════════════════════════╗${NC}"
echo -e "${BLUE}║   RSS Intelligence Platform — Setup Script   ║${NC}"
echo -e "${BLUE}╚══════════════════════════════════════════════╝${NC}"
echo ""

# ── Step 1: Check prerequisites ────────────────────────────────────────────────
info "Checking prerequisites..."

command -v docker  >/dev/null 2>&1 || error "Docker is not installed. Get it from https://www.docker.com/products/docker-desktop"
command -v python  >/dev/null 2>&1 || command -v python3 >/dev/null 2>&1 || error "Python 3.10+ is required. Get it from https://www.python.org/downloads/"
PYTHON=$(command -v python3 2>/dev/null || command -v python)
success "Docker found: $(docker --version)"
success "Python found: $($PYTHON --version)"

# ── Step 2: Environment file ───────────────────────────────────────────────────
info "Setting up environment file..."

if [ ! -f ".env" ]; then
  cp .env.example .env
  warn ".env created from .env.example"
  warn "⚠️  IMPORTANT: Open .env and fill in your credentials before continuing!"
  warn "    Especially: POSTGRES_PASSWORD, AIRFLOW_FERNET_KEY, GROQ_API_KEY, NEO4J_AUTH"
  echo ""
  read -rp "Press ENTER after you have filled in .env to continue setup... "
else
  success ".env already exists — skipping copy"
fi

# ── Step 3: Create required local directories ──────────────────────────────────
info "Creating required directories..."
mkdir -p airflow/logs airflow/plugins data
success "Directories ready"

# ── Step 4: Build Docker image ────────────────────────────────────────────────
info "Building Docker image (this may take a few minutes on first run)..."
docker compose build
success "Docker image built"

# ── Step 5: Start all services ────────────────────────────────────────────────
info "Starting all services (PostgreSQL, Airflow, Neo4j, Elasticsearch, Kibana, PgAdmin)..."
docker compose up -d
success "All containers started"

# ── Step 6: Wait for PostgreSQL to be healthy ─────────────────────────────────
info "Waiting for PostgreSQL to be healthy..."
RETRIES=30
until docker compose exec -T postgres pg_isready -U "${POSTGRES_USER:-admin}" >/dev/null 2>&1; do
  RETRIES=$((RETRIES - 1))
  if [ "$RETRIES" -le 0 ]; then
    error "PostgreSQL did not become healthy in time. Check: docker compose logs postgres"
  fi
  echo -n "."
  sleep 3
done
echo ""
success "PostgreSQL is healthy"

# ── Step 7: Initialise the database schema ────────────────────────────────────
info "Initialising database schema..."
# Run init SQL via Docker to avoid needing psql locally
docker compose exec -T postgres psql \
  -U "${POSTGRES_USER:-admin}" \
  -d "${POSTGRES_DB:-rss_intelligence}" \
  -f /dev/stdin < database/init.sql && \
  success "Database schema initialised" || \
  warn "Schema may already exist (safe to ignore if this is a re-run)"

# ── Step 8: Install Python dependencies on host ───────────────────────────────
info "Installing Python dependencies on host machine..."
$PYTHON -m pip install --upgrade pip --quiet
$PYTHON -m pip install -r processing/requirements.txt --quiet
success "Python dependencies installed"

# ── Step 9: Download spaCy model ──────────────────────────────────────────────
info "Downloading spaCy model (en_core_web_sm)..."
$PYTHON -m spacy download en_core_web_sm --quiet
success "spaCy model ready"

# ── Done ───────────────────────────────────────────────────────────────────────
echo ""
echo -e "${GREEN}╔══════════════════════════════════════════════╗${NC}"
echo -e "${GREEN}║          ✅  Setup Complete!                 ║${NC}"
echo -e "${GREEN}╚══════════════════════════════════════════════╝${NC}"
echo ""
echo -e "${BLUE}Service URLs:${NC}"
echo -e "  🌐 Airflow UI      →  http://localhost:8080"
echo -e "  🗄️  PgAdmin         →  http://localhost:5050"
echo -e "  🔵 Neo4j Browser   →  http://localhost:7474"
echo -e "  📊 Kibana          →  http://localhost:5601"
echo ""
echo -e "${BLUE}To run the API + Web UI:${NC}"
echo -e "  uvicorn processing.api_backend:app --host 0.0.0.0 --port 8000 --reload"
echo -e "  Then open http://localhost:8000 in your browser"
echo ""
echo -e "${YELLOW}Next: Open Airflow at http://localhost:8080 and enable the 'rss_pipeline' DAG.${NC}"
echo ""
