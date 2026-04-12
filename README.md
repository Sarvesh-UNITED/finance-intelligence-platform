# 📈 Finance Intelligence Platform

*An end-to-end financial data pipeline with AI-powered natural language querying and an interactive analytics dashboard.*

![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)
![DuckDB](https://img.shields.io/badge/DuckDB-storage-FFC300?logo=duckdb&logoColor=black)
![LangChain](https://img.shields.io/badge/LangChain-RAG-00A67E?logo=chainlink&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-containerized-2496ED?logo=docker&logoColor=white)

---

## Overview

The Finance Intelligence Platform is a full-stack data engineering and AI project that ingests macroeconomic indicators from the Federal Reserve (FRED) and sector ETF price data from Yahoo Finance, stores them in a local DuckDB database, and makes them queryable through both interactive Plotly charts and a natural language interface powered by a Groq-hosted LLM. The project solves the problem of needing multiple disconnected tools to explore financial data, consolidating ingestion, storage, visualization, and AI querying into a single deployable application. It is aimed at students, researchers, and engineers who want a self-contained financial intelligence system they can run locally or in Docker without a cloud data warehouse.

---

## Architecture

```
                        ┌─────────────────────────────────────────────┐
                        │              Data Sources                   │
                        │   FRED API (macroeconomic indicators)       │
                        │   Yahoo Finance (sector ETF prices)         │
                        └────────────────┬────────────────────────────┘
                                         │
                                         ▼
                        ┌─────────────────────────────────────────────┐
                        │         Ingestion  (pipeline/ingestion.py)  │
                        │   fredapi + yfinance → pandas DataFrames    │
                        └────────────────┬────────────────────────────┘
                                         │
                                         ▼
                        ┌─────────────────────────────────────────────┐
                        │     Transformation  (pipeline/transformation.py) │
                        │   Clean, validate, load into DuckDB         │
                        └──────────┬──────────────────┬───────────────┘
                                   │                  │
                          ┌────────▼───────┐  ┌───────▼────────────────┐
                          │    DuckDB      │  │  Embeddings             │
                          │  finance.db    │  │  (ai/embeddings.py)     │
                          │                │  │  SentenceTransformers   │
                          └────────┬───────┘  └───────┬────────────────┘
                                   │                  │
                                   │          ┌───────▼────────────────┐
                                   │          │    ChromaDB            │
                                   │          │  Vector Store          │
                                   │          └───────┬────────────────┘
                                   │                  │
                                   │          ┌───────▼────────────────┐
                                   │          │  RAG Pipeline          │
                                   │          │  (ai/rag.py)           │
                                   │          └───────┬────────────────┘
                                   │                  │
                                   │          ┌───────▼────────────────┐
                                   │          │  Groq LLM              │
                                   │          │  llama-3.3-70b         │
                                   │          └───────┬────────────────┘
                                   │                  │
                        ┌──────────▼──────────────────▼───────────────┐
                        │         Streamlit Dashboard                  │
                        │   Analytics charts + AI Query interface      │
                        └─────────────────────────────────────────────┘
```

---

## Features

- **Automated data pipeline**: fetches, cleans, and loads data from FRED and Yahoo Finance in a single command via Prefect orchestration
- **Macroeconomic indicators**: tracks CPI, Federal Funds Rate, Unemployment Rate, GDP, and M2 Money Supply from 2010 to present
- **Sector ETF analytics**: interactive OHLCV charts and volume analysis for XLF, XLE, XLK, XLV, and XLI
- **Natural language querying**: ask questions about the data in plain English and receive grounded answers from a Groq-hosted LLM via a RAG pipeline
- **Interactive dashboard**: Streamlit app with filterable line charts, summary statistics tables, and a real-time AI query interface
- **Docker deployment**: fully containerized with persistent volume mounts for data and logs, ready to run with a single `docker compose up` command

---

## Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| Data Ingestion | `yfinance`, `fredapi` | Fetch ETF prices and macroeconomic series |
| Data Storage | `DuckDB` | Embedded analytical SQL database |
| Orchestration | `Prefect` | Task and flow management with retries |
| Data Manipulation | `pandas`, `numpy` | DataFrame cleaning and transformation |
| Embeddings | `sentence-transformers` | Convert financial text to dense vectors |
| Vector Store | `ChromaDB` | Persistent similarity search index |
| RAG Pipeline | `LangChain` | Retrieval-augmented generation utilities |
| LLM Inference | `Groq` (llama-3.3-70b) | Fast, grounded text generation |
| Dashboard | `Streamlit`, `Plotly` | Interactive web UI and charts |
| Configuration | `PyYAML`, `python-dotenv` | Config file and secrets management |
| Containerization | `Docker`, `Docker Compose` | Reproducible deployment |
| Testing | `pytest` | Unit and integration tests |

---

## Project Structure

```
Finance_Intelligence_Platform/
├── ai/
│   ├── __init__.py
│   ├── embeddings.py        # Generates embeddings and populates ChromaDB
│   ├── llm.py               # Wraps Groq API for chat completion
│   └── rag.py               # Full RAG query pipeline (retrieve + generate)
├── config/
│   └── config.yaml          # Central configuration: tickers, indicators, model names, paths
├── dashboard/
│   ├── __init__.py
│   └── app.py               # Streamlit dashboard: pipeline control, analytics, AI query
├── data/
│   ├── raw/                 # Placeholder for raw data (excluded from git)
│   └── processed/           # DuckDB database and ChromaDB vector store (excluded from git)
├── database/
│   └── schema.sql           # DuckDB schema: macro_indicators, etf_prices, etf_metadata
├── pipeline/
│   ├── __init__.py
│   ├── ingestion.py         # Fetches data from FRED and Yahoo Finance
│   ├── transformation.py    # Cleans DataFrames and loads them into DuckDB
│   └── orchestration.py     # Prefect flow wiring ingestion and transformation tasks
├── tests/
│   └── __init__.py          # Test suite (pytest)
├── utils/
│   ├── __init__.py
│   ├── helpers.py           # Config loader, env loader, date validator, directory utils
│   └── logger.py            # Centralized rotating file + console logger
├── logs/                    # Runtime log files (excluded from git)
├── .dockerignore            # Files excluded from the Docker build context
├── .env.example             # Template for required environment variables
├── .gitignore               # Standard Python gitignore
├── docker-compose.yml       # Docker Compose service definition
├── Dockerfile               # Container build instructions
├── requirements.txt         # Python dependencies
├── test_pipeline.py         # Standalone pipeline smoke test (no Prefect)
└── README.md                # This file
```

---

## Setup & Installation

### Prerequisites

- Python 3.13
- Docker and Docker Compose (for containerized deployment)
- A [FRED API key](https://fred.stlouisfed.org/docs/api/api_key.html) (free)
- A [Groq API key](https://console.groq.com) (free tier available)
- A [HuggingFace token](https://huggingface.co/settings/tokens) (free, required for embedding model download)

---

### Option A: Local (virtualenv)

**1. Clone the repository**
```bash
git clone git clone https://github.com/Sarvesh-UNITED/finance-intelligence-platform.git
cd Finance_Intelligence_Platform
```

**2. Create and activate a virtual environment**
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Configure environment variables**

Copy `.env.example` to `.env` and fill in your API keys:
```bash
cp .env.example .env
```

```env
FRED_API_KEY=your_fred_api_key_here
HUGGINGFACE_API_TOKEN=your_huggingface_token_here
GROQ_API_KEY=your_groq_api_key_here
```

**5. Run the pipeline**
```bash
python test_pipeline.py
```

**6. Launch the dashboard**
```bash
streamlit run dashboard/app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

### Option B: Docker

**1. Configure environment variables** (same as step 4 above)

**2. Build and start**
```bash
docker compose up --build
```

Open [http://localhost:8501](http://localhost:8501) in your browser. Data and logs are persisted in the `./data` and `./logs` directories on the host.

**3. Stop**
```bash
docker compose down
```

---

## Usage

Once the pipeline has run and the dashboard is open, use the AI Query section to ask questions about the loaded data. Example queries:

1. **"What was the trend in CPI inflation between 2020 and 2023?"**
2. **"How did the Federal Funds Rate change during the 2022 tightening cycle?"**
3. **"Compare the closing prices of XLK and XLF over the last five years."**

The RAG pipeline retrieves the most relevant data points from ChromaDB and passes them as context to the LLM, so answers are grounded in the actual ingested data rather than the model's pretrained knowledge.

---

## Data Sources

| Source | Description | Access |
|---|---|---|
| [FRED (Federal Reserve Economic Data)](https://fred.stlouisfed.org/) | Macroeconomic time-series published by the St. Louis Fed. Covers CPI, interest rates, unemployment, GDP, and money supply. | Free API key required |
| [Yahoo Finance via yfinance](https://pypi.org/project/yfinance/) | Daily OHLCV price data for publicly traded ETFs and equities. | No authentication required |

---

## License

This project is licensed under the [MIT License](https://opensource.org/licenses/MIT). You are free to use, modify, and distribute this software for any purpose with attribution.
