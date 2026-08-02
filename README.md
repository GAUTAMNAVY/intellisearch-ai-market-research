# 🧠 RSS Intelligence Platform

An automated RSS feed intelligence system that fetches, processes, and analyzes technology news articles using NLP, LLM-based extraction, vector search, and graph analytics.

---

## 🏗️ Architecture Overview

| Service | Purpose | Port |
|---|---|---|
| **PostgreSQL + pgvector** | Primary data store + vector embeddings | 5434 |
| **Apache Airflow** | Pipeline orchestration & scheduling | 8080 |
| **PgAdmin** | Database GUI | 5050 |
| **Neo4j** | Knowledge graph | 7474 / 7687 |
| **FastAPI** | REST API backend | 8000 |
| **Streamlit** | Chat UI | 8501 |

---

## ✅ Prerequisites

Install the following on the target machine **before** running `setup.sh`:

| Tool | Version | Download |
|---|---|---|
| **Docker Desktop** | Latest | https://www.docker.com/products/docker-desktop |
| **Docker Compose** | Included with Docker Desktop | — |
| **Python** | 3.10+ | https://www.python.org/downloads/ |
| **Git** | Latest | https://git-scm.com/downloads |

> **Windows users:** Run `setup.sh` inside **Git Bash** or **WSL2** (not PowerShell).

---

## 🚀 Quick Setup (One Command)

```bash
bash setup.sh
```

This single script handles everything:
1. Copies `.env.example` → `.env` (if `.env` does not already exist)
2. Builds the Docker image
3. Starts all services
4. Waits for PostgreSQL to be healthy
5. Initialises the database schema
6. Downloads the spaCy NLP model on the host (for local runs)

> ⚠️ **Fill in `.env` with your real credentials before running** (see section below).

---

## 🔑 Environment Variables (`.env`)

After cloning the repo, copy the template and fill in your values:

```bash
cp .env.example .env
```

Then open `.env` and replace every `your_*_here` placeholder:

```env
# PostgreSQL
POSTGRES_USER=admin
POSTGRES_PASSWORD=<choose a strong password>
POSTGRES_DB=rss_intelligence
POSTGRES_PORT=5434

# Airflow
AIRFLOW_WEBSERVER_SECRET_KEY=<random 32-char string>
AIRFLOW_FERNET_KEY=<base64 fernet key>   # generate with: python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
AIRFLOW_ADMIN_USERNAME=admin
AIRFLOW_ADMIN_PASSWORD=<choose a password>

# Neo4j
NEO4J_AUTH=neo4j/<choose a password>

# PgAdmin
PGADMIN_DEFAULT_EMAIL=admin@example.com
PGADMIN_DEFAULT_PASSWORD=<choose a password>

# LLM — get a free key at https://console.groq.com
GROQ_API_KEY=<your-groq-api-key>
OPENAI_API_KEY=<optional>
ANTHROPIC_API_KEY=<optional>
```

> `.env` is listed in `.gitignore` and will **never** be committed to the repo.

---

## 📂 Project Structure

```
rss_intelligence_platform/
├── airflow/
│   ├── dags/               # Airflow DAG definitions
│   ├── logs/               # Airflow logs (git-ignored)
│   └── plugins/
├── config/
│   └── settings.yaml       # Application-level configuration
├── data/
│   ├── rss_feeds.xlsx      # Input: list of RSS feed URLs
│   └── taxonomy.xlsx       # Input: technology taxonomy
├── database/
│   ├── init.sql            # PostgreSQL schema
│   └── init_db.py          # Local DB init script
├── processing/             # Core Python modules
│   ├── pipeline.py
│   ├── api_backend.py      # FastAPI server
│   ├── chat_ui.py          # Streamlit UI
│   ├── requirements.txt
│   └── ...
├── docker-compose.yml
├── Dockerfile
├── .env.example            # ✅ Safe to commit — no real secrets
├── setup.sh                # One-command setup script
└── README.md
```

---

## 🐳 Docker Services — Manual Commands

> These are run automatically by `setup.sh`. Use them directly as needed.

```bash
# Build image
docker compose build

# Start all services
docker compose up -d

# Stop all services
docker compose down

# View logs
docker compose logs -f airflow

# Rebuild after code changes
docker compose up -d --build
```

---

## 🖥️ Accessing the Services

| Service | URL | Credentials |
|---|---|---|
| Airflow UI | http://localhost:8080 | `AIRFLOW_ADMIN_USERNAME` / `AIRFLOW_ADMIN_PASSWORD` from `.env` |
| PgAdmin | http://localhost:5050 | `PGADMIN_DEFAULT_EMAIL` / `PGADMIN_DEFAULT_PASSWORD` from `.env` |
| Neo4j Browser | http://localhost:7474 | `neo4j` / password from `NEO4J_AUTH` in `.env` |

---

## ▶️ Running the API & Chat UI (Local, Outside Docker)

These two components run on the **host machine** (not inside Docker):

```bash
# 1. Install Python dependencies
pip install -r processing/requirements.txt

# 2. Start the FastAPI backend
uvicorn processing.api_backend:app --host 0.0.0.0 --port 8000 --reload

# 3. In a separate terminal — start the Streamlit chat UI
streamlit run processing/chat_ui.py
```

Access: **http://localhost:8501**

---

## ⚙️ Triggering the Pipeline

1. Open **Airflow UI** → http://localhost:8080
2. Log in with your admin credentials
3. Enable the `rss_pipeline` DAG
4. Click **▶ Trigger DAG** to run immediately (or let the scheduler run it)

---

## 🗄️ Database Management (PgAdmin)

1. Open http://localhost:5050
2. Add a new server:
   - **Host**: `localhost`
   - **Port**: `5434`
   - **Database**: `rss_intelligence`
   - **Username / Password**: from `.env`

---

## 🔧 Troubleshooting

| Problem | Fix |
|---|---|
| `docker compose` not found | Use `docker-compose` (older versions) or update Docker Desktop |
| Port already in use | Change the port in `.env` / `docker-compose.yml` |
| Airflow DB init fails | Run `docker compose down -v` to reset volumes, then `setup.sh` again |
| `GROQ_API_KEY` missing | Fill it in `.env` — get a free key at https://console.groq.com |
| spaCy model missing | Run `python -m spacy download en_core_web_sm` in your Python env |
| Neo4j auth error | Ensure `NEO4J_AUTH=neo4j/<password>` (format must be `user/pass`) |

---


