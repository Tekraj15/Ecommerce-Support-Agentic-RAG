# Image for the Python services: the business/RAG API (Flask) and the agent service (FastAPI).
# docker-compose.yml picks the command per service.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements-rag.txt .
RUN pip install --no-cache-dir -r requirements-rag.txt
COPY config.py ./
COPY api ./api
COPY rag ./rag
COPY agent ./agent
COPY data ./data
EXPOSE 5000 8000
CMD ["python", "-m", "api.wsgi"]
