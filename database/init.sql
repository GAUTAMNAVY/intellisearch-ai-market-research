-- database/init.sql
CREATE DATABASE rss_intelligence;

\c rss_intelligence;

-- Main tables
CREATE TABLE raw_articles (
    id SERIAL PRIMARY KEY,
    feed_url TEXT NOT NULL,
    article_url TEXT UNIQUE NOT NULL,
    title TEXT,
    raw_content TEXT,
    published_date TIMESTAMP,
    fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    content_hash TEXT UNIQUE,        -- Added for deduplication
    authors TEXT,                    -- Added
    categories TEXT,                 -- Added
    processing_status VARCHAR(20) DEFAULT 'pending',
    error_message TEXT
);

CREATE TABLE taxonomy (
    id SERIAL PRIMARY KEY,
    level1 VARCHAR(255) NOT NULL,
    level2 VARCHAR(255) NOT NULL,
    level3 VARCHAR(255) NOT NULL,
    canonical_name VARCHAR(255) GENERATED ALWAYS AS (LOWER(level3)) STORED,
    full_path VARCHAR(500) GENERATED ALWAYS AS (level1 || ' → ' || level2 || ' → ' || level3) STORED
);

CREATE TABLE processed_articles (
    id SERIAL PRIMARY KEY,
    raw_article_id INTEGER REFERENCES raw_articles(id) UNIQUE,  -- UNIQUE required for ON CONFLICT upsert in pipeline.py
    clean_text TEXT,
    summary TEXT,
    word_count INTEGER,
    language VARCHAR(10) DEFAULT 'en'
);

CREATE TABLE extracted_technologies (
    id SERIAL PRIMARY KEY,
    article_id INTEGER REFERENCES processed_articles(id),
    technology_id INTEGER REFERENCES taxonomy(id),
    original_term TEXT NOT NULL,
    -- Canonical normalized form (lowercase, plural-stripped, fuzzy-deduplicated).
    -- Used for grouping/displaying technologies that fall in the 'Others' taxonomy
    -- bucket, and for cross-article deduplication of LLM-extracted terms.
    -- Populated by processing/technology_extractor.py._canonicalize_term().
    canonical_term VARCHAR(255),
    confidence_score FLOAT DEFAULT 1.0,
    context_sentence TEXT,
    -- Whether the term was literally found in the article body (anti-hallucination check).
    -- Articles where this is FALSE are kept for audit but excluded from public profiles.
    body_verified BOOLEAN DEFAULT TRUE
);

CREATE TABLE technology_synonyms (
    id SERIAL PRIMARY KEY,
    canonical_tech_id INTEGER REFERENCES taxonomy(id),
    synonym VARCHAR(255) UNIQUE NOT NULL,
    source_count INTEGER DEFAULT 1,
    first_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- TF-IDF article vectors (1536-dimensional float array)
CREATE TABLE article_vectors (
    id SERIAL PRIMARY KEY,
    processed_article_id INTEGER REFERENCES processed_articles(id) UNIQUE,
    vector FLOAT[] NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Audit trail table
CREATE TABLE audit_log (
    id SERIAL PRIMARY KEY,
    event_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    pipeline_stage VARCHAR(50),
    event_type VARCHAR(50),
    event_details JSONB,
    success BOOLEAN
);

-- Failed feeds table (for manual review)
CREATE TABLE failed_feeds (
    id SERIAL PRIMARY KEY,
    feed_url TEXT NOT NULL,
    error_message TEXT,
    failed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    retry_count INTEGER,
    resolved BOOLEAN DEFAULT FALSE
);

-- Phase 2: Enhanced Entity Extraction
CREATE TABLE extracted_entities (
    id SERIAL PRIMARY KEY,
    article_id INTEGER REFERENCES raw_articles(id),
    entity_text VARCHAR(255) NOT NULL,
    entity_type VARCHAR(50) NOT NULL, -- ORG, PERSON, PRODUCT, GPE
    start_char INTEGER,
    end_char INTEGER,
    confidence FLOAT DEFAULT 1.0,
    -- Whether the entity text literally appears in the article body
    -- (anti-hallucination / anti-noise check). Defaults TRUE for legacy rows;
    -- new rows from technology_extractor.py are explicitly marked.
    body_verified BOOLEAN DEFAULT TRUE,
    -- Mention count in body — distinguishes one-off mentions from real coverage.
    mention_count INTEGER DEFAULT 1,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Store vectors for entities to find synonyms (e.g. "LLM" vector ~= "Large Language Model" vector)
CREATE TABLE entity_vectors (
    id SERIAL PRIMARY KEY,
    entity_text VARCHAR(255) UNIQUE NOT NULL,
    vector FLOAT[] NOT NULL, -- 384 dim for BAAI/bge-small-en-v1.5
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Store semantic vectors for articles (better than TF-IDF)
CREATE TABLE article_semantic_vectors (
    id SERIAL PRIMARY KEY,
    article_id INTEGER REFERENCES raw_articles(id) UNIQUE,
    vector FLOAT[] NOT NULL, -- 384 dim
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Phase 3: Entity Deduplication / Knowledge Graph Support
-- Canonical entity records (output of entity clustering / deduplication).
-- Each row represents one deduplicated real-world entity.
CREATE TABLE canonical_concepts (
    id SERIAL PRIMARY KEY,
    canonical_name VARCHAR(255) UNIQUE NOT NULL,   -- preferred display name
    concept_type VARCHAR(50) NOT NULL,              -- ORG, PERSON, PRODUCT, GPE, TECHNOLOGY
    mention_count INTEGER DEFAULT 0,               -- total article mentions
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Maps each entity_vector row to its canonical concept.
-- entity_vectors (id) → canonical_concepts (id)
CREATE TABLE entity_canonical_map (
    id SERIAL PRIMARY KEY,
    entity_id INTEGER REFERENCES entity_vectors(id) ON DELETE CASCADE,
    canonical_id INTEGER REFERENCES canonical_concepts(id) ON DELETE CASCADE,
    similarity_score FLOAT DEFAULT 1.0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (entity_id, canonical_id)
);

-- Tracks active embedding model version for auto-migration.
-- Used by semantic_vectorizer.py to detect model changes and clear stale vectors.
CREATE TABLE platform_metadata (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Create indexes for performance
CREATE INDEX idx_raw_articles_status ON raw_articles(processing_status);
CREATE INDEX idx_raw_articles_date ON raw_articles(published_date);
CREATE INDEX idx_raw_articles_hash ON raw_articles(content_hash);
CREATE INDEX idx_taxonomy_canonical ON taxonomy(canonical_name);
CREATE INDEX idx_extracted_tech_article ON extracted_technologies(article_id);
CREATE INDEX idx_article_vectors_article ON article_vectors(processed_article_id);

-- Indexes for company profile queries (fixes timeout on /company/{name})
CREATE INDEX idx_entities_text ON extracted_entities(entity_text);
CREATE INDEX idx_entities_type ON extracted_entities(entity_type);
CREATE INDEX idx_entities_article_id ON extracted_entities(article_id);
CREATE INDEX idx_entities_type_text ON extracted_entities(entity_type, entity_text);
CREATE INDEX idx_raw_articles_title ON raw_articles USING gin(to_tsvector('english', COALESCE(title, '')));
CREATE INDEX idx_extracted_tech_processed_article ON extracted_technologies(article_id);
CREATE INDEX idx_processed_articles_raw ON processed_articles(raw_article_id);
-- Canonical-term index speeds up cross-article dedup lookups in the extractor.
CREATE INDEX idx_extracted_tech_canonical ON extracted_technologies(canonical_term);
CREATE INDEX idx_extracted_tech_body_verified ON extracted_technologies(body_verified);

-- Indexes for canonical entity lookups
CREATE INDEX idx_canonical_concepts_type ON canonical_concepts(concept_type);
CREATE INDEX idx_canonical_concepts_name ON canonical_concepts(canonical_name);
CREATE INDEX idx_entity_canonical_map_entity ON entity_canonical_map(entity_id);
CREATE INDEX idx_entity_canonical_map_canonical ON entity_canonical_map(canonical_id);