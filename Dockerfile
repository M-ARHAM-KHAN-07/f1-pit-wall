FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY static ./static
COPY docs ./docs
# The warehouse is built on first start if it is missing (about 30-60 minutes: the free API is slow),
# or mount a pre-built one at /app/data/f1.duckdb.
ENV DEMO_MODE=true
EXPOSE 8000
CMD ["sh", "-c", "[ -f data/f1.duckdb ] || (python -m app.ingest && python -m app.models); uvicorn app.main:app --host 0.0.0.0 --port 8000"]
