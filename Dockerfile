# ImpactAI - Production Dockerfile
FROM python:3.11-slim

# System dependencies: econml/scikit-learn need a C/Fortran toolchain to build
# some transitive deps on certain platforms; kept minimal and removed after
# pip install to keep the final image lean.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first (separate layer -> Docker caches this
# layer across builds unless requirements.txt changes, speeding up rebuilds)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application
COPY . .

# Non-root user: don't run the app as root inside the container
RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 10000

# Container-level health check, polls Streamlit's own health endpoint
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:10000/_stcore/health || exit 1

ENTRYPOINT ["streamlit", "run", "app.py", \
    "--server.port=10000", \
    "--server.address=0.0.0.0", \
    "--server.headless=true", \
    "--server.maxUploadSize=100"]
