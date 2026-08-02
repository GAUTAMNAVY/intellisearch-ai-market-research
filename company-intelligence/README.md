# Company Intelligence Data Platform

A working data pipeline that collects company URLs, crawls websites (including JS-rendered sites via Playwright), extracts structured information using a 3-tier waterfall, classifies companies into niche sub-industries, generates keyword tags, and powers hybrid keyword + semantic search.

## Prerequisites

| Dependency       | Version     | Install                                          |
|------------------|-------------|--------------------------------------------------|
| Python           | 3.10+       | [python.org](https://www.python.org/downloads/)  |
| Docker + Compose | 24+         | [docker.com](https://docs.docker.com/get-docker/)|

## Quickstart

```bash
# 1. Install Python dependencies
pip install -r requirements.txt
python -m spacy download en_core_web_lg
playwright install chromium

# 2. Configure environment
cp .env.example .env
# Edit .env with your credentials

# 3. Start Docker services (PostgreSQL, Elasticsearch, Redis)
make dev

# 4. Apply database schema
psql -h localhost -U intel_user -d company_intel -f database/schema.sql

# 5. Verify all services are healthy
python scripts/test_connections.py
```

## Folder Structure

```
├── config/
│   └── settings.py              # typed config from .env
├── database/
│   └── schema.sql               # 6 tables + indexes + triggers
├── extraction/
│   ├── content_extractor.py     # HTML → structured content
│   ├── tier1_extractor.py       # JSON-LD, OG, meta, SIC, regex
│   ├── tier2_extractor.py       # spaCy, TF-IDF, embeddings
│   ├── tier3_extractor.py       # LLM-based extraction
│   ├── keyword_filter.py        # keyword quality filter
│   ├── sic_mapper.py            # SIC code → industry mapping
│   └── embedding_classifier.py  # cosine similarity classifier
├── search/
│   └── search_engine.py         # hybrid kNN + keyword + RRF
├── scripts/
│   ├── import_wikidata.py        # seed from Wikidata SPARQL
│   ├── import_opencorporates.py  # seed from OpenCorporates CSV
│   ├── import_companies_house.py # seed from Companies House UK
│   ├── validate_urls.py          # clean + validate URLs
│   ├── crawl.py                 # async crawler (httpx + Playwright)
│   ├── extract_tier12.py        # Tier 1+2 extraction pipeline
│   ├── extract_tier3.py         # Tier 3 LLM extraction
│   ├── classify_taxonomy.py     # classify + finalize companies
│   ├── build_taxonomy.py        # build taxonomy library
│   ├── index_elasticsearch.py   # index → Elasticsearch
│   ├── search_cli.py            # interactive search terminal
│   ├── taxonomy_repair.py       # repair from failed queries
│   ├── backup.py                # pg_dump backups
│   └── test_connections.py      # service health checks
├── backups/                     # gitignored pg_dump files
├── docker-compose.yml           # PostgreSQL + ES + Redis
├── Makefile                     # all operational commands
├── requirements.txt             # 16 pinned packages
├── .env.example                 # config template
└── README.md
```

## Pipeline Execution Order

```bash
make dev                       # start Docker services
python scripts/test_connections.py

# Ingest from one or more sources (run any combination)
make seed-wikidata             # Wikidata SPARQL (filter by country)
make seed-opencorp             # OpenCorporates CSV bulk export
make seed-companies-house      # Companies House UK — registered companies

make validate-urls             # clean URL list
make crawl                 # crawl all websites
make extract               # Tier 1+2 extraction
make llm                   # Tier 3 LLM (run overnight)
make classify              # taxonomy + keywords → companies_final
make index                 # load into Elasticsearch
make search                # interactive search CLI
```

## Data Sources

The pipeline ingests company records into `crawl_queue` from multiple sources.
All importers are idempotent (safe to re-run), checkpoint progress on failure,
and dedup by domain.

| Source           | Type | Auth required | Coverage | CLI |
|------------------|------|---------------|----------|-----|
| Wikidata         | SPARQL | None | Global, ~5–10k per country (entities with website) | `make seed-wikidata` |
| OpenCorporates   | CSV bulk export | Manual download | 200M+ legal entities, 140 countries | `make seed-opencorp` |
| Companies House  | REST JSON | Free API key | 5M+ UK registered companies | `make seed-companies-house` |

### Companies House UK notes
- Register a free API key at [developer.company-information.service.gov.uk](https://developer.company-information.service.gov.uk/) and set `COMPANIES_HOUSE_API_KEY` in `.env`.
- Rate limited to 600 req per 5 min.
- Defaults to filtering by 10 tech SIC 2007 codes (software, IT consultancy, data hosting, etc.). Use `--sic ALL` or `--sic 62012,62020` to override.
- Like SEC, URLs are inferred from the company name slug and validated. Pass `--no-validate` to skip validation.

## Phase Tracker

| Phase | Name                    | Status      |
|-------|-------------------------|-------------|
| 1     | Environment setup       | ✅ Complete  |
| 2     | Database + seed data    | ⬜ Pending   |
| 3     | Crawler                 | ⬜ Pending   |
| 4     | Extraction Tier 1+2     | ⬜ Pending   |
| 5     | Taxonomy + Tier 3 LLM   | ⬜ Pending   |
| 6     | Search engine           | ⬜ Pending   |

## Make Commands

| Command              | Description                        |
|----------------------|------------------------------------|
| `make dev`           | Start Docker services              |
| `make stop`          | Stop Docker services               |
| `make status`        | Show service status + health       |
| `make seed-wikidata` | Import companies from Wikidata     |
| `make crawl`         | Run crawler                        |
| `make extract`       | Run Tier 1+2 extraction            |
| `make llm`           | Run Tier 3 LLM extraction          |
| `make classify`      | Classify + finalize companies      |
| `make index`         | Index into Elasticsearch           |
| `make search`        | Interactive search CLI             |
| `make backup`        | PostgreSQL backup to /backups/     |
| `make connections-test` | Test all service connections     |
