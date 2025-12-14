import re
import os
import redis
import json
import logging
import numpy as np
import pandas as pd
from gensim.models import KeyedVectors
from natasha import Segmenter, MorphVocab, NewsEmbedding, NewsMorphTagger, NewsNERTagger, Doc
from numpy.linalg import norm
from typing import Dict, Any, List, cast
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
VECTOR_SIZE = 300
W2V_MODEL_PATH = '--- PATH TO MODEL ---'
GENRE_LIST = {'--- FILL GENRES HERE ---'}

W2V_MODELS: Dict[str, KeyedVectors] = {}
REDIS_CLIENT: redis.Redis | None = None
DF_CACHE: pd.DataFrame | None = None

SEGMENTER: Segmenter | None = None
MORPH_VOCAB: MorphVocab | None = None
EMBEDDING: NewsEmbedding | None = None
MORPH_TAGGER: NewsMorphTagger | None = None
NER_TAGGER: NewsNERTagger | None = None

REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
REDIS_CACHE_KEY = 'tmdb_cache'
SCORE_COLUMNS = ['score_person', 'score_location', 'score_genres', 'score_semantic']
RANKING_COLS = ['russian_title', 'release_year', 'vote_average', 'genres', 'final_score']


def f_initialize_redis():
    global REDIS_CLIENT
    try:
        REDIS_CLIENT = redis.Redis(host=REDIS_HOST,
                                   port=REDIS_PORT,
                                   db=0,
                                   decode_responses=True)
        REDIS_CLIENT.ping()
        logger.info(f"✅ Connected to Redis: {REDIS_HOST}:{REDIS_PORT} (DB 0)")
    except Exception as e:
        logger.error(f"🛑Error: there is no connection to Redis {e}")
        REDIS_CLIENT = None


def f_initialize_natasha():
    global SEGMENTER, MORPH_VOCAB, EMBEDDING, MORPH_TAGGER, NER_TAGGER
    try:
        SEGMENTER = Segmenter()
        MORPH_VOCAB = MorphVocab()
        EMBEDDING = NewsEmbedding()
        MORPH_TAGGER = NewsMorphTagger(EMBEDDING)
        NER_TAGGER = NewsNERTagger(EMBEDDING)
        logger.info("✅ Natasha objected have been initialized")
    except Exception as e:
        logger.error(f"🛑 Error: There is no connection to Natasha. {e}")
        raise RuntimeError("Error initialization Natasha.")


def f_create_w2v_models(text_model_path: str):
    global W2V_MODELS
    try:
        loaded_model = KeyedVectors.load(text_model_path)
        wv_model = cast(KeyedVectors, loaded_model)
        logger.info("✅ Model Word2Vec (binary cache) loaded")
        W2V_MODELS['semantic'] = wv_model
        W2V_MODELS['genres'] = wv_model
        W2V_MODELS['person'] = wv_model
        W2V_MODELS['location'] = wv_model
    except Exception as e:
        logger.error(f"🛑 Error for model loading: {e}")
        raise RuntimeError(f"Model W2V has not been loaded: {e}")


def f_parse_vector_string(vector_str: str, vector_size: int) -> np.ndarray:
    try:
        if not vector_str:
            return np.zeros(vector_size, dtype=np.float32)
        return np.fromstring(vector_str, sep=',', dtype=np.float32)
    except Exception:
        return np.zeros(vector_size, dtype=np.float32)


def f_load_and_prepare_cache() -> pd.DataFrame:
    if REDIS_CLIENT is None:
        logger.error("🛑 Redis has not available.")
        return pd.DataFrame()

    logger.info("--- Load and transform cache from Redis for start ---")
    try:
        redis_data = REDIS_CLIENT.hgetall(REDIS_CACHE_KEY)
        if not redis_data:
            logger.warning(f"Redis has missing value for key '{REDIS_CACHE_KEY}'")
            return pd.DataFrame()

        df_records = [json.loads(value_str) for _, value_str in redis_data.items()]
        df_db_all = pd.DataFrame(df_records)

    except Exception as e:
        logger.error(f"🛑 Error REDIS: {e}")
        return pd.DataFrame()

    vector_cols = [col for col in df_db_all.columns if col.startswith('vector_')]
    for col in vector_cols:
        df_db_all[col] = [f_parse_vector_string(x, VECTOR_SIZE) for x in df_db_all[col]]

    logger.info(f"✅ Successfully laoded and prepared {len(df_db_all)} records in DF_CACHE.")
    return df_db_all


def f_process_text_natasha(text: str) -> List[str]:
    if None in [SEGMENTER, MORPH_TAGGER, MORPH_VOCAB]:
        return []
    if not isinstance(text, str):
        return []

    doc = Doc(re.sub(r'[|,;]', ' ', text).lower())
    doc.segment(SEGMENTER)
    doc.tag_morph(MORPH_TAGGER)
    for token in doc.tokens:
        token.lemmatize(MORPH_VOCAB)

    return [token.lemma for token in doc.tokens if token.text.isalpha() and len(token.text) > 1]


def f_get_person(text: str) -> List[str]:
    if None in [SEGMENTER, NER_TAGGER, MORPH_VOCAB]:
        return []
    if not isinstance(text, str):
        return []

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
    if None in [SEGMENTER, NER_TAGGER, MORPH_VOCAB]:
        return []
    if not isinstance(text, str):
        return []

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
    if not text_tokens:
        return np.zeros(VECTOR_SIZE, dtype=np.float32)
    vectors = [model.get_vector(word) for word in text_tokens if word in model.key_to_index]
    if vectors:
        return np.mean(vectors, axis=0).astype(np.float32)
    else:
        return np.zeros(VECTOR_SIZE, dtype=np.float32)


def f_process_user_prompt(prompt: str) -> pd.DataFrame:
    columns = ['release_year', 'vote_average', 'budget', 'key_genres', 'key_person', 'key_location', 'key_semantic',
               'vector_key_genres', 'vector_key_person', 'vector_key_location', 'vector_key_semantic']
    df_prompt_temp = pd.DataFrame(index=[0], columns=columns)

    if not W2V_MODELS:
        raise RuntimeError("Модели Word2Vec не инициализированы.")

    pers_list = f_get_person(prompt)
    loc_list = f_get_location(prompt)
    all_lemmas = f_process_text_natasha(prompt)

    genre_tokens = [lemma for lemma in all_lemmas if lemma in GENRE_LIST]

    exclusion_set = set(pers_list + loc_list + genre_tokens)
    semantic_tokens = [lemma for lemma in all_lemmas if lemma not in exclusion_set]

    numbers = [int(s) for s in re.findall(r'\b\d{4}\b|\b\d{1,2}\b|\b\d{6,}\b', prompt)]

    df_prompt_temp.loc[0, 'key_genres'] = ' '.join(genre_tokens)
    df_prompt_temp.loc[0, 'key_person'] = ' '.join(pers_list)
    df_prompt_temp.loc[0, 'key_location'] = ' '.join(loc_list)
    df_prompt_temp.loc[0, 'key_semantic'] = ' '.join(semantic_tokens)

    df_prompt_temp.loc[0, 'release_year'] = next((n for n in numbers if 1900 < n < 2100), None)
    df_prompt_temp.loc[0, 'vote_average'] = next((n for n in numbers if 0 < n < 11), None)
    df_prompt_temp.loc[0, 'budget'] = next((n for n in numbers if n > 10000), None)

    df_prompt_temp.loc[0, 'vector_key_semantic'] = f_get_text_vector(semantic_tokens, W2V_MODELS['semantic'])
    df_prompt_temp.loc[0, 'vector_key_genres'] = f_get_text_vector(genre_tokens, W2V_MODELS['genres'])
    df_prompt_temp.loc[0, 'vector_key_person'] = f_get_text_vector(pers_list, W2V_MODELS['person'])
    df_prompt_temp.loc[0, 'vector_key_location'] = f_get_text_vector(loc_list, W2V_MODELS['location'])

    return df_prompt_temp


def f_cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    if vec_a.shape != vec_b.shape:
        logger.warning("Vector's shape is incorrect")
        return 0.0

    norm_a = norm(vec_a)
    norm_b = norm(vec_b)

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return np.dot(vec_a, vec_b) / (norm_a * norm_b)


def f_calculate_vector_scores(df_db_temp: pd.DataFrame, df_prompt_temp: pd.DataFrame) -> pd.DataFrame:
    df_db = df_db_temp.copy()
    prompt_data = df_prompt_temp.iloc[0]

    WEIGHTS = {'person': 1.0, 'location': 1.0, 'genres': 3.0, 'semantic': 1.0}
    total_weight = sum(WEIGHTS.values())

    for key in ['person', 'location', 'genres', 'semantic']:
        prompt_vector = prompt_data[f'vector_key_{key}']
        db_vector_col = f'vector_key_{key}'
        score_col = f'score_{key}'
        df_db[score_col] = df_db[db_vector_col].apply(
            lambda db_vec: f_cosine_similarity(prompt_vector, db_vec))

        df_db[score_col] = df_db[score_col] * WEIGHTS[key]

    df_db['final_score'] = df_db[SCORE_COLUMNS].sum(axis=1) / total_weight
    return df_db


def f_search_recommendations(df_prompt_temp: pd.DataFrame) -> pd.DataFrame:
    global DF_CACHE

    if DF_CACHE is None or DF_CACHE.empty:
        logger.error("🛑 Cache dataframe is empty, check initialization")
        return pd.DataFrame()

    logger.info(f"--- Run search: {len(DF_CACHE)} records) ---")

    df_db_temp = DF_CACHE.copy()

    df_ranked = f_calculate_vector_scores(df_db_temp, df_prompt_temp)

    df_ranked = df_ranked.sort_values(by='final_score', ascending=False)
    df_output = df_ranked[RANKING_COLS].head(20)

    logger.info(f"✅ Found {len(df_output)} best recommendations.")
    return df_output.reset_index(drop=True)


class PromptRequest(BaseModel):
    prompt: str
    user_id: int | None = None


app = FastAPI(title="Recommendation Service API")


@app.on_event("startup")
async def startup_event():
    global DF_CACHE
    logger.info("Run service ...")
    try:
        f_initialize_natasha()
        f_create_w2v_models(W2V_MODEL_PATH)
        f_initialize_redis()

        DF_CACHE = f_load_and_prepare_cache()
        if DF_CACHE.empty:
            logger.critical("Error: DF_CACHE is empty")

        logger.info("Service API is ready")
    except Exception as e:
        logger.critical(f"Error: with initialization {e}")
        raise RuntimeError("Error with initialization")


@app.post("/process")
async def process_recommendation_prompt(request: PromptRequest):
    if DF_CACHE is None or DF_CACHE.empty or not W2V_MODELS or REDIS_CLIENT is None or SEGMENTER is None:
        raise HTTPException(status_code=503,
                            detail="Service not ready: Check W2V model, Redis, Natasha or DF_CACHE initialization.")

    logger.info(f"Get promt {request.user_id}: {request.prompt[:50]}...")

    try:
        df_prompt = f_process_user_prompt(request.prompt)
        df_result = f_search_recommendations(df_prompt)
        if df_result.empty:
            return {"status": "success", "recommendations": [], "message": "There is no recommendations for this promt"}

        recommendations_list = df_result.to_dict(orient='records')
        return {
            "status": "success",
            "recommendations": recommendations_list,
            "message": f"Found {len(recommendations_list)} recommendations."}

    except RuntimeError as e:
        logger.error(f"Internal service error: {e}")
        raise HTTPException(status_code=500, detail=f"Internal service error: {e}")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
