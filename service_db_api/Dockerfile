FROM python:3.11-slim
WORKDIR /app

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY service_db_api/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN mkdir -p /app/models
COPY service_db_api/service_db_api.py .
CMD ["python", "service_db_api.py"]