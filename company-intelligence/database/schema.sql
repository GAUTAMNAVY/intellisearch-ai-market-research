-- ======================================================
-- Company Intelligence Platform — Database Schema
-- All tables, indexes, and triggers (idempotent)
-- Run: psql -h localhost -U intel_user -d company_intel -f database/schema.sql
-- ======================================================

-- Enable UUID generation
CREATE EXTENSION IF NOT EXISTS "pgcrypto";

-- ──────────────────────────────────────────────
-- TABLE 1: crawl_queue
-- ──────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS crawl_queue (
    id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    company_name     VARCHAR(500),
    website_url      VARCHAR(1000) UNIQUE NOT NULL,
    domain           VARCHAR(255) GENERATED ALWAYS AS (
                       regexp_replace(website_url, '^https?://(www\.)?', '')
                     ) STORED,
    source           VARCHAR(50) CHECK (source IN (
                       'wikidata', 'opencorporates', 'sec_edgar',
                       'companies_house', 'manual', 'discovered')),
    priority         VARCHAR(20) DEFAULT 'normal'
                       CHECK (priority IN ('high', 'normal', 'low')),
    status           VARCHAR(30) DEFAULT 'pending'
                       CHECK (status IN (
                         'pending', 'crawling', 'crawled',
                         'failed', 'skipped', 'js_required')),
    sic_code         VARCHAR(10),
    country_code     VARCHAR(5),
    linkedin_url     VARCHAR(500),
    hq_city          VARCHAR(200),
    retry_count      INTEGER DEFAULT 0,
    last_crawled_at  TIMESTAMPTZ,
    error_message    TEXT,
    created_at       TIMESTAMPTZ DEFAULT NOW()
);

-- Add new columns to existing installs (safe to re-run)
ALTER TABLE crawl_queue ADD COLUMN IF NOT EXISTS linkedin_url VARCHAR(500);
ALTER TABLE crawl_queue ADD COLUMN IF NOT EXISTS hq_city      VARCHAR(200);

-- Widen source CHECK constraint for existing installs (safe to re-run).
-- Drops the old constraint if present, then re-creates with the expanded list.
DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conrelid = 'crawl_queue'::regclass
          AND conname  = 'crawl_queue_source_check'
    ) THEN
        ALTER TABLE crawl_queue DROP CONSTRAINT crawl_queue_source_check;
    END IF;
    ALTER TABLE crawl_queue ADD CONSTRAINT crawl_queue_source_check
        CHECK (source IN (
            'wikidata', 'opencorporates', 'sec_edgar',
            'companies_house', 'manual', 'discovered'
        ));
END $$;

-- ──────────────────────────────────────────────
-- TABLE 2: raw_crawls
-- ──────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS raw_crawls (
    id                    UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    crawl_queue_id        UUID UNIQUE REFERENCES crawl_queue(id),
    final_url             VARCHAR(1000),
    http_status           INTEGER,
    title                 TEXT,
    meta_description      TEXT,
    json_ld_blocks        JSONB,
    open_graph_data       JSONB,
    body_text             TEXT,
    emails                TEXT[],
    phone_numbers         TEXT[],
    linkedin_url          VARCHAR(500),
    page_language         VARCHAR(10),
    word_count            INTEGER,
    used_playwright       BOOLEAN DEFAULT FALSE,
    crawled_at            TIMESTAMPTZ DEFAULT NOW(),
    extraction_status     VARCHAR(30) DEFAULT 'pending'
                            CHECK (extraction_status IN (
                              'pending', 'tier1_done', 'tier2_done',
                              'tier3_done', 'failed', 'low_quality')),
    extraction_tier       INTEGER,
    error_message         TEXT
);

-- ──────────────────────────────────────────────
-- TABLE 3: companies_extracted
-- ──────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS companies_extracted (
    id                UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    raw_crawl_id      UUID UNIQUE REFERENCES raw_crawls(id),
    crawl_queue_id    UUID REFERENCES crawl_queue(id),
    name              VARCHAR(500),
    description       TEXT,
    macro_industry    VARCHAR(200),
    sub_industry      VARCHAR(300),
    employee_range    VARCHAR(50) CHECK (employee_range IN (
                        '1-10', '10-50', '50-200',
                        '200-500', '500-1000', '1000+')),
    founded_year      INTEGER CHECK (founded_year > 1800
                        -- upper bound: current year - 1; prevents LLM hallucinations
                        -- where the crawl year is returned as the founding year.
                        -- Update this annually or use a trigger if needed.
                        AND founded_year <= 2025),
    hq_city           VARCHAR(200),
    hq_country        VARCHAR(100),
    hq_country_code   VARCHAR(5),
    is_b2b            BOOLEAN,
    products_services JSONB,
    sic_code          VARCHAR(10),
    completeness_score  INTEGER DEFAULT 0
                          CHECK (completeness_score BETWEEN 0 AND 100),
    confidence_score    INTEGER DEFAULT 0
                          CHECK (confidence_score BETWEEN 0 AND 100),
    extraction_tier     INTEGER CHECK (extraction_tier BETWEEN 1 AND 3),
    taxonomy_status     VARCHAR(30) DEFAULT 'pending',
    created_at          TIMESTAMPTZ DEFAULT NOW(),
    updated_at          TIMESTAMPTZ DEFAULT NOW()
);

-- Ensure UNIQUE on raw_crawl_id for existing databases (safe to re-run).
-- ON CONFLICT (raw_crawl_id) in extract_tier12.py requires this constraint.
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'companies_extracted_raw_crawl_id_key'
          AND conrelid = 'companies_extracted'::regclass
    ) THEN
        ALTER TABLE companies_extracted
            ADD CONSTRAINT companies_extracted_raw_crawl_id_key UNIQUE (raw_crawl_id);
    END IF;
END $$;

-- ──────────────────────────────────────────────
-- TABLE 4: companies_final
-- ──────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS companies_final (
    id                   UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    extracted_id         UUID UNIQUE REFERENCES companies_extracted(id),
    name                 VARCHAR(500) NOT NULL,
    description          TEXT,
    macro_industry       VARCHAR(200),
    sub_industry         VARCHAR(300),
    taxonomy_score       FLOAT,
    niche_keywords       JSONB DEFAULT '[]',
    embedding_vector     FLOAT[],
    employee_range       VARCHAR(50),
    founded_year         INTEGER,
    hq_city              VARCHAR(200),
    hq_country           VARCHAR(100),
    website              VARCHAR(1000),
    is_b2b               BOOLEAN,
    data_quality_score   INTEGER DEFAULT 0,
    is_active            BOOLEAN DEFAULT TRUE,
    indexed_in_es        BOOLEAN DEFAULT FALSE,
    indexed_at           TIMESTAMPTZ,
    created_at           TIMESTAMPTZ DEFAULT NOW(),
    updated_at           TIMESTAMPTZ DEFAULT NOW(),

    -- Entity resolution: points to the canonical record this row was merged into.
    -- NULL = this row IS the canonical. The UI filters duplicate_of IS NULL.
    duplicate_of         UUID REFERENCES companies_final(id) ON DELETE SET NULL,
    -- Highest match_score that caused this row to be marked duplicate (0-100).
    dedup_score          INTEGER,
    -- Run id from scripts/entity_resolution.py so we can audit/redo.
    dedup_run_id         VARCHAR(36)
);

-- Migrations for existing installs (safe to re-run)
ALTER TABLE companies_final ADD COLUMN IF NOT EXISTS duplicate_of UUID
    REFERENCES companies_final(id) ON DELETE SET NULL;
ALTER TABLE companies_final ADD COLUMN IF NOT EXISTS dedup_score INTEGER;
ALTER TABLE companies_final ADD COLUMN IF NOT EXISTS dedup_run_id VARCHAR(36);
CREATE INDEX IF NOT EXISTS idx_companies_final_duplicate_of
    ON companies_final (duplicate_of);
CREATE INDEX IF NOT EXISTS idx_companies_final_canonical
    ON companies_final (id) WHERE duplicate_of IS NULL;

-- ──────────────────────────────────────────────
-- TABLE 5: taxonomy_library
-- ──────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS taxonomy_library (
    id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    macro_industry   VARCHAR(200) NOT NULL,
    sub_industry     VARCHAR(300) NOT NULL UNIQUE,
    description      TEXT NOT NULL,
    embedding_vector FLOAT[],
    tfidf_keywords   JSONB DEFAULT '[]',
    company_count    INTEGER DEFAULT 0,
    created_at       TIMESTAMPTZ DEFAULT NOW()
);

-- ──────────────────────────────────────────────
-- TABLE 6: search_logs
-- ──────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS search_logs (
    id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    query            TEXT NOT NULL,
    result_count     INTEGER DEFAULT 0,
    filters_used     JSONB,
    response_time_ms INTEGER,
    created_at       TIMESTAMPTZ DEFAULT NOW()
);


-- ======================================================
-- INDEXES
-- ======================================================

-- crawl_queue
CREATE INDEX IF NOT EXISTS idx_crawl_queue_status
    ON crawl_queue (status);
CREATE INDEX IF NOT EXISTS idx_crawl_queue_priority_status
    ON crawl_queue (priority, status);
CREATE INDEX IF NOT EXISTS idx_crawl_queue_source
    ON crawl_queue (source);
CREATE INDEX IF NOT EXISTS idx_crawl_queue_domain
    ON crawl_queue (domain);

-- raw_crawls
CREATE INDEX IF NOT EXISTS idx_raw_crawls_crawl_queue_id
    ON raw_crawls (crawl_queue_id);
CREATE INDEX IF NOT EXISTS idx_raw_crawls_extraction_status
    ON raw_crawls (extraction_status);

-- companies_extracted
CREATE INDEX IF NOT EXISTS idx_companies_extracted_taxonomy_status
    ON companies_extracted (taxonomy_status);
CREATE INDEX IF NOT EXISTS idx_companies_extracted_sub_industry
    ON companies_extracted (sub_industry);
CREATE INDEX IF NOT EXISTS idx_companies_extracted_hq_country
    ON companies_extracted (hq_country);

-- companies_final
CREATE INDEX IF NOT EXISTS idx_companies_final_sub_industry
    ON companies_final (sub_industry);
CREATE INDEX IF NOT EXISTS idx_companies_final_macro_industry
    ON companies_final (macro_industry);
CREATE INDEX IF NOT EXISTS idx_companies_final_hq_country
    ON companies_final (hq_country);
CREATE INDEX IF NOT EXISTS idx_companies_final_is_active
    ON companies_final (is_active);
CREATE INDEX IF NOT EXISTS idx_companies_final_quality_score
    ON companies_final (data_quality_score DESC);
CREATE INDEX IF NOT EXISTS idx_companies_final_indexed_in_es
    ON companies_final (indexed_in_es);

-- search_logs
CREATE INDEX IF NOT EXISTS idx_search_logs_created_at
    ON search_logs (created_at DESC);


-- ======================================================
-- TRIGGERS — auto-update updated_at on UPDATE
-- ======================================================

CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- companies_extracted trigger
DROP TRIGGER IF EXISTS trg_companies_extracted_updated_at ON companies_extracted;
CREATE TRIGGER trg_companies_extracted_updated_at
    BEFORE UPDATE ON companies_extracted
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();

-- companies_final trigger
DROP TRIGGER IF EXISTS trg_companies_final_updated_at ON companies_final;
CREATE TRIGGER trg_companies_final_updated_at
    BEFORE UPDATE ON companies_final
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();
