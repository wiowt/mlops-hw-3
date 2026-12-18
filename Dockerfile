FROM python:3.12-slim@sha256:a0f57064cbdcd6285fa45f51237ab0b35ea8ebaed06a1f5973e89e19dfb86704
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /work
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libcurl4 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app app
COPY data data
COPY tools tools
COPY experiments experiments
COPY tests tests
COPY config.toml schema.sql ./
CMD ["uvicorn","app.api:app","--host","0.0.0.0","--port","8000"]
