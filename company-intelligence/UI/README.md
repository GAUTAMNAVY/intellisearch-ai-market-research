# Company Intelligence Platform — UI

Search and analytics interface for the company intelligence pipeline.
Built with **React + Vite + TypeScript + Tailwind CSS** (frontend) and **FastAPI + PostgreSQL** (backend).

---

## Stack

| Layer     | Technology                                    |
|-----------|-----------------------------------------------|
| Frontend  | React 18, Vite, TypeScript, Tailwind CSS      |
| State     | TanStack Query v5, Zustand                    |
| Charts    | Recharts                                      |
| Animation | Framer Motion                                 |
| Backend   | FastAPI, SQLAlchemy, PostgreSQL               |
| Auth      | JWT (python-jose) + bcrypt (passlib)          |

---

## Prerequisites

| Dependency       | Install                                           |
|------------------|---------------------------------------------------|
| Python 3.10+     | `sudo apt install python3 python3-venv python3-pip` |
| Node.js 18+      | [nodejs.org](https://nodejs.org/) or `nvm install 18` |
| Docker + Compose | [docs.docker.com/get-docker](https://docs.docker.com/get-docker/) |
| Git              | `sudo apt install git`                            |

---

## Setup (Linux)

### Step 1 — Clone the repo

```bash
git clone https://github.com/SparshKhandelwal103/company_intelligence_search.git
cd company_intelligence_search
```

---

### Step 2 — Start the database (Docker)

The UI connects to the same PostgreSQL instance used by the pipeline.

```bash
# Start PostgreSQL (port 5444), Elasticsearch, and Redis
docker compose up -d postgres

# Wait ~10 seconds, then verify it's healthy
docker ps
```

---

### Step 3 — Import the database dump

The database has 2,000+ companies processed by the pipeline.
Get the dump file (`company_intel.dump`) from your team lead, then:

```bash
# Apply the schema first
psql -h localhost -p 5444 -U intel_user -d company_intel -f database/schema.sql

# Restore the full data dump
pg_restore -h localhost -p 5444 -U intel_user -d company_intel company_intel.dump
```

> If you don't have `psql` locally: `sudo apt install postgresql-client`

---

### Step 4 — Configure the backend

```bash
cd UI/backend
cp .env.example .env
```

Edit `.env` with the actual credentials (get these from your team lead):

```env
POSTGRES_HOST=localhost
POSTGRES_PORT=5444
POSTGRES_DB=company_intel
POSTGRES_USER=intel_user
POSTGRES_PASSWORD=<actual_password>

SECRET_KEY=<generate_with: python3 -c "import secrets; print(secrets.token_hex(32))">
ALGORITHM=HS256
ACCESS_TOKEN_EXPIRE_MINUTES=1440
BACKEND_PORT=8001
FRONTEND_URL=http://localhost:5174
```

---

### Step 5 — Run the backend

```bash
# Still inside UI/backend
python3 -m venv venv
source venv/bin/activate

pip install -r requirements.txt
python run.py
```

Backend runs at **http://localhost:8001**
Swagger docs at **http://localhost:8001/docs**

---

### Step 6 — Run the frontend

Open a second terminal:

```bash
cd UI/frontend
npm install
npm run dev
```

Frontend runs at **http://localhost:5174**

---

## Login Credentials

| Role    | Email                         | Password     |
|---------|-------------------------------|--------------|
| Admin   | admin@company-intel.com       | admin123     |
| Analyst | analyst@company-intel.com     | analyst123   |

> These accounts are created automatically when the backend starts for the first time.

---

## Pages

| Route           | Description                                   |
|-----------------|-----------------------------------------------|
| `/`             | Landing page                                  |
| `/login`        | Sign in (JWT auth)                            |
| `/search`       | Search with filters, sorting, pagination      |
| `/company/:id`  | Company detail + similar companies            |
| `/dashboard`    | Analytics: charts, KPIs, pipeline status      |

---

## API Reference

All endpoints prefixed with `/api/v1`.

### Auth
| Method | Path            | Description       |
|--------|-----------------|-------------------|
| POST   | /auth/login     | Login → JWT token |
| POST   | /auth/register  | Register new user |
| GET    | /auth/me        | Current user info |

### Companies
| Method | Path                    | Description                |
|--------|-------------------------|----------------------------|
| GET    | /companies/search       | Full-text search + filters |
| GET    | /companies/facets       | Filter facet counts        |
| GET    | /companies/{id}         | Single company detail      |
| GET    | /companies/{id}/similar | Similar companies          |

### Analytics
| Method | Path                  | Description              |
|--------|-----------------------|--------------------------|
| GET    | /analytics/dashboard  | Full analytics dashboard |

**Search params:** `q`, `page`, `page_size`, `sort_by`, `hq_country`, `macro_industry`, `sub_industry`, `employee_range`, `is_b2b`, `founded_year_min`, `founded_year_max`, `min_quality`

---

## Folder Structure

```
UI/
├── frontend/
│   └── src/
│       ├── api/           # Axios API clients
│       ├── components/
│       │   ├── dashboard/ # Recharts visualizations
│       │   ├── layout/    # Navbar, Layout wrapper
│       │   ├── search/    # SearchBar, Filters, CompanyCard
│       │   └── ui/        # Button, Input, Badge, Card, Skeleton
│       ├── pages/         # Route-level page components
│       ├── stores/        # Zustand auth store
│       └── types/         # TypeScript interfaces
│
└── backend/
    └── app/
        ├── api/           # FastAPI route handlers
        ├── core/          # JWT security, dependencies
        ├── models/        # SQLAlchemy ORM models (maps to pipeline tables)
        ├── schemas/       # Pydantic request/response schemas
        ├── services/      # Business logic (search, analytics, auth)
        ├── config.py      # Settings from .env via pydantic-settings
        ├── database.py    # Engine + session factory
        ├── main.py        # FastAPI app factory + startup
        └── seed.py        # Seeds default ui_users on first run
```

---

## Notes

- The backend only creates the `ui_users` table — all other tables (`companies_final`, `search_logs`, etc.) come from the pipeline schema.
- PostgreSQL runs on **port 5444** (not the default 5432) to avoid conflicts with any locally installed Postgres.
- The frontend proxies `/api` → `http://localhost:8001` automatically via Vite config.
- Search works without logging in. The dashboard and company detail pages require auth.
