<img width="2151" height="709" alt="image" src="https://github.com/user-attachments/assets/13791ab9-1f2e-49d4-985b-d89e5f2d32e2" />


Business case:
- Telegram bot application for recommendation movies

Solution:
- Telegram bot application was used as a user interface for filling getting promt.
- PostgreSQL was used to store initial dataset
- Redis DB was used to store vectorized dataset
- FastAPI appliacation was used to get promt via Telegram, pre-process get vectors from Redis and compare vectors

Deploy:
- Cloud platform was used to deploy solution via Docker Compose
- For ETL task (SQLite --> PostgreSQL --> Redis) Apache airlofw was applyed

Project structure:

├── Deploy/
│   ├── .env                       <-- Environments
│   ├── docker-compose.yml         <-- Service builder
│   │
│   ├── dags/                      <-- AIRFLOW
│   │   └── update_redis_cache_dag.py <-- DAG-файл
│   │
│   ├── models/                    <-- Модели (W2V)
│   │   └── ruwikiruscorpora_...vec.gz
│   │
│   ├── data/                      <-- Docker volumes
│   │   ├── postgres/
│   │   ├── redis/
│   │   └── airflow/
│   │
│   ├── telegram_bot/              <-- Service for Telegram bot
│   │   ├── bot.py
│   │   ├── Dockerfile
│   │   └── requirements.txt
│   │
│   ├── service_db_api/            <-- Sevice ETL (SQLLite -> Postgres -> Redis)
│   │   ├── Dockerfile
│   │   ├── requirements.txt
│   │   └── service_db_api.py
│   │   └── db_tmdb.db
│   │
│   └── service_rec_api/           <-- Service API (FastAPI)
│       ├── Dockerfile
│       ├── requirements.txt
│       └── service_rec_api.py
