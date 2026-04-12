# =============================================================================
# Finance Intelligence Platform — Dockerfile
# =============================================================================

# -----------------------------------------------------------------------------
# Base image: official Python 3.13 slim variant keeps the image small while
# providing a complete CPython runtime. The slim variant omits dev tools and
# documentation that are not needed at runtime.
# -----------------------------------------------------------------------------
FROM python:3.13-slim

# -----------------------------------------------------------------------------
# Working directory — all subsequent COPY, RUN, and CMD instructions operate
# relative to this path inside the container.
# -----------------------------------------------------------------------------
WORKDIR /app

# -----------------------------------------------------------------------------
# Dependency installation — copy requirements.txt BEFORE the rest of the
# source code. Docker caches each layer; installing dependencies in a separate
# layer means a code-only change won't trigger a full pip install on rebuild.
# -----------------------------------------------------------------------------
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# -----------------------------------------------------------------------------
# Application source — copy the entire project into the working directory
# after dependencies are installed so the cache layer above stays intact.
# -----------------------------------------------------------------------------
COPY . .

# -----------------------------------------------------------------------------
# Runtime directories — create the data and log directories the application
# writes to at runtime. Using mkdir here ensures they exist even if the
# host volumes are not mounted (e.g. during CI or one-off runs).
# -----------------------------------------------------------------------------
RUN mkdir -p data/raw data/processed logs

# -----------------------------------------------------------------------------
# Python path — ensures all project modules (pipeline/, ai/, utils/, etc.)
# are importable without installing the project as a package.
# -----------------------------------------------------------------------------
ENV PYTHONPATH=/app

# -----------------------------------------------------------------------------
# Port — Streamlit listens on 8501 by default. EXPOSE documents the intent;
# the actual binding is done in docker-compose.yml or via -p at runtime.
# -----------------------------------------------------------------------------
EXPOSE 8501

# -----------------------------------------------------------------------------
# Entry point — launch the Streamlit dashboard, binding to all interfaces
# (0.0.0.0) so the container port is reachable from the host.
# -----------------------------------------------------------------------------
CMD ["streamlit", "run", "dashboard/app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0"]
