
import json
import math
import os
import uuid

import httpx
from dotenv import load_dotenv

from src.database import get_connection

load_dotenv()

OLLAMA_URL = os.getenv(
    "OLLAMA_URL",
    "http://localhost:11434",
)

EMBED_MODEL = os.getenv(
    "OLLAMA_EMBED_MODEL",
    "nomic-embed-text:latest",
)

SHORT_TERM_WINDOW = 8


def create_embedding(text: str):
    response = httpx.post(
        f"{OLLAMA_URL}/api/embed",
        json={
            "model": EMBED_MODEL,
            "input": text,
        },
        timeout=120,
    )

    response.raise_for_status()
    data = response.json()

    embeddings = data.get("embeddings", [])

    if not embeddings:
        raise RuntimeError("Ollama returned no embedding.")

    return embeddings[0]


def cosine_similarity(vector_a, vector_b):
    dot_product = sum(
        a * b for a, b in zip(vector_a, vector_b)
    )

    norm_a = math.sqrt(sum(a * a for a in vector_a))
    norm_b = math.sqrt(sum(b * b for b in vector_b))

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product / (norm_a * norm_b)



def add_short_term_message(messages, role, content):
    """Keep the system prompt and the latest 8 conversation messages."""

    system_messages = [
        message
        for message in messages
        if message.get("role") == "system"
    ]

    conversation_messages = [
        message
        for message in messages
        if message.get("role") != "system"
    ]

    conversation_messages.append({
        "role": role,
        "content": content,
    })

    return system_messages + conversation_messages[-8:]



def store_facts(run_id: str, facts: list[str]):
    """Store between one and three facts for a run."""

    facts = [
        fact.strip()
        for fact in facts
        if isinstance(fact, str) and fact.strip()
    ][:3]

    for fact in facts:
        embedding = create_embedding(fact)

        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO memory_facts
                    (run_id, fact, embedding)
                    VALUES (%s, %s, %s::jsonb);
                    """,
                    (
                        run_id,
                        fact,
                        json.dumps(embedding),
                    ),
                )


def retrieve_relevant_fact(query: str):
    query_embedding = create_embedding(query)

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT fact, embedding
                FROM memory_facts
                ORDER BY created_at DESC
                LIMIT 100;
                """
            )
            rows = cur.fetchall()

    best_fact = None
    best_score = -1.0

    for row in rows:
        stored_embedding = row["embedding"]

        if isinstance(stored_embedding, str):
            stored_embedding = json.loads(stored_embedding)

        score = cosine_similarity(
            query_embedding,
            stored_embedding,
        )

        if score > best_score:
            best_score = score
            best_fact = row["fact"]

    if best_score < 0.20:
        return None

    return best_fact


def new_run_id():
    return str(uuid.uuid4())
