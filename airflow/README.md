# Airflow Operator Guide — RSS Intelligence Pipeline

This guide explains how to run the platform without manually triggering
the pipeline every time. After this is set up, articles will be fetched,
processed, embedded, deduplicated, and promoted into the taxonomy
**automatically every 3 hours**.

---

## 1. Start the stack

```bash
docker compose up -d
```

This brings up:

| Service     | Host port | Purpose                                |
|-------------|-----------|----------------------------------------|
| `airflow`   | `8080`    | DAG orchestration UI + scheduler       |
| `postgres`  | `5434`    | Main data store                        |
| `neo4j`     | `7474`    | Knowledge graph (UI) + `7687` (bolt)   |
| `qdrant`    | `6333`    | Vector store (REST)                    |
| `redis`     | `6380`    | Chat memory hot tier                   |
| `pgadmin`   | `5050`    | Postgres GUI                           |

Wait ~30 seconds for the `airflow` container to finish `airflow db init`.

---

## 2. Open the Airflow UI

http://localhost:8080

Login with the credentials you set in `.env`:
- Username: `AIRFLOW_ADMIN_USERNAME`
- Password: `AIRFLOW_ADMIN_PASSWORD`

---

## 3. Verify the DAG is active

You should see one DAG: **`rss_intelligence_pipeline`**.

✅ It should already be **toggled ON** (auto-unpaused via
`AIRFLOW__CORE__DAGS_ARE_PAUSED_AT_CREATION=false`).

If the toggle is OFF, click it to enable. Schedule shows: `0 */3 * * *`
(every 3 hours at the top of the hour).

---

## 4. The DAG, end-to-end

```
start
  ↓
fetch_rss_feeds       ← Pulls all subscribed RSS feeds
  ↓
process_articles      ← Cleans HTML, extracts technologies & entities (body-validated)
  ↓
semantic_vectorize    ← BGE embeddings for articles & entities
  ↓
tech_dedup            ← Clusters similar canonical_terms
  ↓
promote_taxonomy      ← Promotes frequent Others-bucket techs into the taxonomy
  ↓
graph_sync            ← Syncs to Neo4j
  ↓
daily_summary         ← LLM-generated digest
  ↓
end
```

Each task pushes a stats dict to XCom — click any task → **XCom** to see
counts like `{"fetched": 42, "processed": 38, "promoted": 5, ...}`.

---

## 5. Manual trigger (testing or backfill)

In the DAG view → click **▶ Run** in the top-right → "Trigger DAG".
This kicks off a single ad-hoc run; subsequent scheduled runs continue
on the normal 3-hour cadence.

---

## 6. If something fails

| Symptom                              | Where to look                       |
|--------------------------------------|-------------------------------------|
| `fetch_rss_feeds` fails              | `airflow/logs/fetch_rss_feeds/`     |
| `process_articles` fails             | Postgres `audit_log` table          |
| `promote_taxonomy` returns 0         | Likely no terms meet the ≥3-article threshold yet, or no API key |
| Whole DAG fails on first run         | DB may not have finished `init` — re-trigger after 1 minute |

Each task retries twice with a 5-minute back-off (`default_args` in
`rss_pipeline.py`).

---

## 7. Adjusting cadence / thresholds

- **Schedule** — `schedule_interval` in `rss_pipeline.py` (default `0 */3 * * *`)
- **Taxonomy promotion threshold** — `extraction.taxonomy_promotion.min_articles` in `config/settings.yaml` (default 3)
- **Per-run promotion cap** — `extraction.taxonomy_promotion.max_promotions_run` (default 25)

Restart the `airflow` container after any of these changes:

```bash
docker compose restart airflow
```

---

## 8. Disabling the schedule

If you ever need to stop automatic runs, toggle the DAG OFF in the UI.
The scheduler will still parse the DAG file but won't trigger runs until
you toggle it back on.
