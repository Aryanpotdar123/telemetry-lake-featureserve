FROM python:3.12-slim

WORKDIR /app

ENV PYTHONPATH=/app/src \
    PORT=8000

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

# Mount a trained model artifact at /models/model.json (read-only recommended).
# Example: docker run -v $(pwd)/runs/exp001:/models:ro -p 8000:8000 telemetry-lake
CMD ["sh", "-c", "python -m telemetry_lake.cli_serve --artifact /models/model.json --host 0.0.0.0 --port ${PORT}"]
