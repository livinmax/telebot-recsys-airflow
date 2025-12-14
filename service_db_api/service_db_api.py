import re
import os
import logging
import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
import redis
from gensim.models import KeyedVectors
from natasha import Segmenter, MorphVocab, NewsEmbedding, NewsMorphTagger, NewsNERTagger, Doc
from typing import Dict, List, Any, Iterator, cast

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

VECTOR_SIZE = 300
CHUNK_SIZE = 10000
W2V_MODEL_PATH = '--- PATH TO MODEL ---'
TARGET_TABLE = '--- TABLE NAME ---'
SOURCE_TABLE = '--- TABLE NAME ---'
REDIS_CLIENT: redis.Redis | None = None
W2V_MODELS: Dict[str, KeyedVectors] = {}
DB_ENGINE: Engine | None = None

REDIS_HOST = os.getenv("REDIS_HOST", "redis_cache")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "postgres_db")
POSTGRES_DB = os.getenv("POSTGRES_DB", "db_tmdb")
POSTGRES_USER = os.getenv("POSTGRES_USER", "myuser")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "mysupersecretpassword")
POSTGRES_PORT = os.getenv("POSTGRES_PORT", 5432)

SEGMENTER = Segmenter()
MORPH_VOCAB = MorphVocab()
EMBEDDING = NewsEmbedding()
MORPH_TAGGER = NewsMorphTagger(EMBEDDING)
NER_TAGGER = NewsNERTagger(EMBEDDING)


def f_initialize_db_clients():
    global REDIS_CLIENT, DB_ENGINE

    try:
        db_url = (f"postgresql://{POSTGRES_USER}:{POSTGRES_PASSWORD}@{POSTGRES_HOST}:"
                  f"{POSTGRES_PORT}/{POSTGRES_DB}")
        DB_ENGINE = create_engine(db_url)
        DB_ENGINE.connect()
        logger.info(f"✅ Connected to PostgreSQL Engine: {POSTGRES_HOST}")
    except Exception as e:
        logger.error(f"🛑 Error: No connection to PostgreSQL Engine. {e}")
        DB_ENGINE = None

    try:
        REDIS_CLIENT = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)
        REDIS_CLIENT.ping()
        logger.info(f"✅ Connected to Redis: {REDIS_HOST}:{REDIS_PORT}")
    except Exception as e:
        logger.error(f"🛑 Error: No connection to Redis. {e}")
        REDIS_CLIENT = None


def f_create_w2v_models(text_model_path: str):
    global W2V_MODELS
    try:
        loaded_model = KeyedVectors.load_word2vec_format(text_model_path, binary=False)
        wv_model = cast(KeyedVectors, loaded_model)
        logger.info("✅ Word2Vec has been loaded.")
        # Используем одну модель для всех ключей
        W2V_MODELS = {key: wv_model for key in ['semantic', 'genres', 'person', 'location']}
    except Exception as e:
        logger.error(f"🛑 Error: Model has not been loaded: {e}")
        raise RuntimeError(f"Model W2V has not been loaded {e}")


def f_process_text_natasha(text: str) -> List[str]:
    if not isinstance(text, str): return []
    doc = Doc(re.sub(r'[|,;]', ' ', text).lower())
    doc.segment(SEGMENTER)
    doc.tag_morph(MORPH_TAGGER)
    for token in doc.tokens: token.lemmatize(MORPH_VOCAB)
    return [token.lemma for token in doc.tokens if token.text.isalpha() and len(token.text) > 1]


def f_get_person(text: str) -> List[str]:
    if not isinstance(text, str): return []
    doc = Doc(text)
    doc.segment(SEGMENTER)
    doc.tag_ner(NER_TAGGER)
    entities = []
    for span in doc.spans:
        if span.type == 'PER':
            span.normalize(MORPH_VOCAB)
            entities.append(span.normal)
    return [e for e in entities if e.strip()]


def f_get_location(text: str) -> List[str]:
    if not isinstance(text, str): return []
    doc = Doc(text)
    doc.segment(SEGMENTER)
    doc.tag_ner(NER_TAGGER)
    entities = []
    for span in doc.spans:
        if span.type == 'LOC':
            span.normalize(MORPH_VOCAB)
            entities.append(span.normal)
    return [e for e in entities if e.strip()]


def f_get_text_vector(text_tokens: List[str], model: KeyedVectors) -> np.ndarray:
    if not text_tokens: return np.zeros(VECTOR_SIZE, dtype=np.float32)
    vectors = [model.get_vector(word) for word in text_tokens if word in model.key_to_index]
    return np.mean(vectors, axis=0).astype(np.float32) if vectors else np.zeros(VECTOR_SIZE, dtype=np.float32)


def f_load_data_from_postgres(table_name: str) -> Iterator[pd.DataFrame]:
    if DB_ENGINE is None:
        logger.error("🛑 There is no connection with PostgreSQL Engine")
        return iter([])

    query = f"SELECT * FROM {table_name}"
    try:
        chunk_iterator = pd.read_sql_query(
            query,
            DB_ENGINE,
            chunksize=CHUNK_SIZE)
        logger.info(f"✅Chunk iterator from PostgreSQL is initialized (chunk size: {CHUNK_SIZE}).")
        return chunk_iterator
    except Exception as e:
        logger.error(f"🛑 Error with chunk initialization for PostrgreSQL: {e}")
        return iter([])


def f_vectorize_chunk(chunk_df: pd.DataFrame) -> [pd.DataFrame, None]:
    if not W2V_MODELS:
        raise RuntimeError("Model Word2Vec has not initialized")

    TEXT_COLUMNS = ['russian_title', 'director', 'top_3_cast', 'overview_ru']
    chunk_df[TEXT_COLUMNS] = chunk_df[TEXT_COLUMNS].fillna('')
    cyrillic_mask = (
            chunk_df['russian_title'].str.contains(r'[а-яА-Я]', na=False) |
            chunk_df['director'].str.contains(r'[а-яА-Я]', na=False) |
            chunk_df['top_3_cast'].str.contains(r'[а-яА-Я]', na=False) |
            chunk_df['overview_ru'].str.contains(r'[а-яА-Я]', na=False))

    chunk_filtered = chunk_df[cyrillic_mask].copy()

    if chunk_filtered.empty:
        return None

    chunk_filtered['combined_text'] = chunk_filtered[TEXT_COLUMNS].agg(' '.join, axis=1)
    logger.info(f"-> Extract entity (PER, LOC) and lemmatization {len(chunk_filtered)} for records")
    chunk_filtered['key_director_top_3_cast'] = chunk_filtered['director'] + ', ' + chunk_filtered['top_3_cast']
    chunk_filtered['key_person'] = chunk_filtered['key_director_top_3_cast'].apply(f_get_person)
    chunk_filtered['key_genres'] = chunk_filtered['genres'].apply(
        lambda x: [g.strip().lower() for g in x.split(',') if g.strip()] if isinstance(x, str) else [])
    chunk_filtered['key_location'] = chunk_filtered['combined_text'].apply(f_get_location)
    chunk_filtered['all_lemmas'] = chunk_filtered['combined_text'].apply(f_process_text_natasha)

    def clean_semantic(row):
        exclusion_set = set(row['key_person'] + row['key_location'] + row['key_genres'])
        return [lemma for lemma in row['all_lemmas'] if lemma not in exclusion_set]

    chunk_filtered['key_semantic'] = chunk_filtered.apply(clean_semantic, axis=1)

    # Vectorization
    for key in ['semantic', 'genres', 'person', 'location']:
        col_name = f'vector_key_{key}'
        key_name = f'key_{key}'
        chunk_filtered[col_name] = chunk_filtered[key_name].apply(
            lambda tokens: f_get_text_vector(tokens, W2V_MODELS[key]))

    # Vector to Redis raw
    for key in ['semantic', 'genres', 'person', 'location']:
        col_name = f'vector_key_{key}'
        chunk_filtered[col_name] = chunk_filtered[col_name].apply(lambda vec: ','.join(map(str, vec.tolist())))

    for key in ['person', 'location', 'genres', 'semantic']:
        col_name = f'key_{key}'
        chunk_filtered[col_name] = chunk_filtered[col_name].apply(' '.join)

    cols_to_keep = ['tmdb_id', 'vector_key_semantic', 'vector_key_genres', 'vector_key_person',
                    'vector_key_location', 'key_person', 'key_location', 'key_genres', 'key_semantic']

    cols_to_keep.extend(
        chunk_df.columns.difference(
            cols_to_keep + ['combined_text', 'all_lemmas', 'key_director_top_3_cast']).tolist())

    df_output = chunk_filtered[list(set(cols_to_keep))].copy()

    return df_output


def f_save_chunk_to_redis(df_chunk: pd.DataFrame, redis_key: str, pipeline: redis.client.Pipeline):
    if df_chunk.empty:
        return 0

    data_dict = {}
    for index, row in df_chunk.iterrows():
        movie_id = str(row['tmdb_id'])
        data_dict[movie_id] = row.to_json(orient='columns', date_format='iso')

    pipeline.hset(redis_key, mapping=data_dict)

    return len(data_dict)


def main_update_redis_cache():

    logger.info(f"Run service to update cache for REDIS (Chunking: {CHUNK_SIZE}) ---")

    f_initialize_db_clients()
    if DB_ENGINE is None or REDIS_CLIENT is None:
        logger.error("Error with cache initialization")
        return

    try:
        f_create_w2v_models(W2V_MODEL_PATH)
    except RuntimeError as e:
        logger.critical(f"Error: {e}. Exit.")
        return

    chunk_iterator = f_load_data_from_postgres(SOURCE_TABLE)
    total_saved = 0

    try:
        REDIS_CLIENT.delete(TARGET_TABLE)
        logger.info(f"-> Old cash of Redis '{TARGET_TABLE}' is cleaned")
    except Exception as e:
        logger.error(f"Error with Redis cache cleaning: {e}")

    redis_pipeline = REDIS_CLIENT.pipeline()
    total_records_loaded = 0

    for i, chunk_df in enumerate(chunk_iterator):
        total_records_loaded += len(chunk_df)
        logger.info(
            f"-> Chunk #{i + 1}. Loaded {len(chunk_df)} records. Total loaded: {total_records_loaded}")

        try:
            df_processed_chunk = f_vectorize_chunk(chunk_df)
        except Exception as e:
            logger.error(f"Error with chunk vectorization #{i + 1}: {e}. Skip chunk.")
            continue

        if df_processed_chunk is None:
            logger.warning(f"Chunk #{i + 1} empty after filtering")
            continue

        try:
            num_saved = f_save_chunk_to_redis(df_processed_chunk, TARGET_TABLE, redis_pipeline)
            total_saved += num_saved

            redis_pipeline.execute()
            redis_pipeline = REDIS_CLIENT.pipeline()

            logger.info(
                f"-> Chunk #{i + 1} is handled. Records saved: {num_saved}. Total saved: {total_saved}")
        except Exception as e:
            logger.error(f"Error with chunk saving #{i + 1} в Redis: {e}. Skip chunk")

        # Clean memory
        del chunk_df
        del df_processed_chunk
        import gc
        gc.collect()

    if total_saved > 0:
        logger.info(f"✅ Update has been saved. Total {total_saved} saved in Redis.")
    else:
        logger.warning("There is no data for Redis.")

    logger.info("--- Service for cache update has been started ---")


if __name__ == '__main__':
    main_update_redis_cache()
