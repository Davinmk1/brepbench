FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/mpl \
    HOME=/tmp

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglu1-mesa \
    libgomp1 \
    libglib2.0-0 \
    libx11-6 \
    libxrender1 \
    libxext6 \
    libxfixes3 \
    libxi6 \
    libsm6 \
    libxcursor1 \
    libxft2 \
    libxinerama1 \
    libfontconfig1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin sandbox

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/

RUN pip install --no-cache-dir . && chown -R sandbox:sandbox /app \
    && python -c "import gmsh, build123d, trimesh, brepbench.sandbox_worker"

USER 10001:10001
ENTRYPOINT ["python", "-m", "brepbench.sandbox_worker"]
