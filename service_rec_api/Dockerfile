
FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*
COPY service_rec_api/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN mkdir -p /app/models
COPY models/ruwikiruscorpora_upos_skipgram_300_2_2018.vec.gz /app/models/
COPY service_rec_api/service_rec_api.py .
EXPOSE 8000
CMD ["uvicorn", "service_rec_api:app", "--host", "0.0.0.0", "--port", "8000"]