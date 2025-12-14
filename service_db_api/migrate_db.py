import os
import sqlite3
import pandas as pd
from sqlalchemy import create_engine

# 1. PostgreSQL
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "postgres_db")
POSTGRES_USER = os.getenv("POSTGRES_USER")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD")
POSTGRES_DB = os.getenv("POSTGRES_DB")

# 2. SQLite
SQLITE_DB_PATH = os.getenv("SQLITE_PATH", "db_tmdb.db")
SQLITE_TABLE_NAME = "--- FILL TABLE NAME ---"
POSTGRES_TABLE_NAME = "--- FILL TABLE NAME ---"

if not all([POSTGRES_USER, POSTGRES_PASSWORD, POSTGRES_DB]):
    print("Not all environments for PostgreSQL is set")
    exit(1)


def migrate_table():
    try:
        pg_conn_string = f"postgresql+psycopg2://{POSTGRES_USER}:{POSTGRES_PASSWORD}@{POSTGRES_HOST}:5432/{POSTGRES_DB}"
        pg_engine = create_engine(pg_conn_string)
        print(f"Connected to PostgreSQL: {POSTGRES_HOST}/{POSTGRES_DB}")

        print(f"Connecting to SQLite file: {SQLITE_DB_PATH}")
        sqlite_conn = sqlite3.connect(SQLITE_DB_PATH)

        print(f"Read table '{SQLITE_TABLE_NAME}' from SQLite...")
        df = pd.read_sql_query(f"SELECT * FROM {SQLITE_TABLE_NAME}", sqlite_conn)
        print(f"Read {len(df)} raws")

        print(f"Ass data to table '{POSTGRES_TABLE_NAME}' to PostgreSQL...")
        df.to_sql(
            name=POSTGRES_TABLE_NAME,
            con=pg_engine,
            if_exists='replace',
            index=False)
        print("✅ Data has been migrated to Postgre")

    except FileNotFoundError:
        print(f"🚨 Error: There is no SQL file in folder: {SQLITE_DB_PATH}")
        exit(1)
    except Exception as e:
        print(f"🚨 Error migration: {e}")
        exit(1)
    finally:
        if 'sqlite_conn' in locals():
            sqlite_conn.close()
        if 'pg_engine' in locals():
            pg_engine.dispose()


if __name__ == "__main__":
    print("--- Run script ---")
    migrate_table()
    print("--- Done ---")