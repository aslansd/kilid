FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir ".[api]"

EXPOSE 8775

CMD ["kilid", "serve", "--host", "0.0.0.0", "--port", "8775", "--workspace", "/app/kilid_workspace"]