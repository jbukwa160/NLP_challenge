# ingest_slides.py
import os
import uuid
import glob
from typing import Optional, Iterable, Tuple

import numpy as np
import redis
import ollama
from pptx import Presentation

from redis.commands.search.field import TextField, VectorField, TagField
from redis.commands.search.indexDefinition import IndexDefinition, IndexType

# ----------------------------------
# Config (MUST match app.py)
# ----------------------------------
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
INDEX_NAME = os.getenv("INDEX_NAME", "idx:nlp_slides")
DOC_PREFIX = "doc:"  # MUST match app.py create_index_if_needed(prefix=["doc:"])

EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "nomic-embed-text")

r = redis.from_url(REDIS_URL)

# ----------------------------------
# Embedding helper
# ----------------------------------
def embed(text: str) -> np.ndarray:
    resp = ollama.embeddings(model=EMBED_MODEL_NAME, prompt=text)
    return np.array(resp["embedding"], dtype="float32")


def create_index_if_needed(dim: int):
    """
    Create Redis vector index if it does not exist.
    MUST match app.py schema (TAG fields for filtering).
    """
    try:
        r.ft(INDEX_NAME).info()
        return
    except Exception:
        pass

    schema = [
        TextField("text"),
        TagField("file"),
        TagField("source"),
        TagField("domain"),
        TagField("course"),
        TagField("model_bucket"),
        VectorField(
            "embedding",
            "HNSW",
            {
                "TYPE": "FLOAT32",
                "DIM": dim,
                "DISTANCE_METRIC": "COSINE",
            },
        ),
    ]
    definition = IndexDefinition(prefix=[DOC_PREFIX], index_type=IndexType.HASH)
    r.ft(INDEX_NAME).create_index(schema, definition=definition)
    print("Created Redis index", INDEX_NAME)


def pptx_to_chunks(path: str) -> Iterable[Tuple[str, str]]:
    prs = Presentation(path)
    for i, slide in enumerate(prs.slides):
        texts = []
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text:
                texts.append(shape.text)
        text = "\n".join(texts).strip()
        if text:
            yield text, f"slide {i}"


def ingest_pptx(
    path: str,
    domain: str = "nlp",
    course: str = "course_default",
    model_bucket: str = "",
):
    """
    Ingest PPTX into the SAME multi-layer buckets your app uses:
      (domain, course, model_bucket)
    """
    domain = (domain or "nlp").lower()
    if domain not in ("nlp", "dl"):
        domain = "nlp"

    course = (course or "course_default").strip() or "course_default"
    model_bucket = (model_bucket or "").strip()  # "" means shared

    basename = os.path.basename(path)
    chunks = list(pptx_to_chunks(path))
    if not chunks:
        print(f"No text found in slides for {basename}.")
        return 0

    # Create index once using first embedding to get dim
    dim_vec = embed(chunks[0][0])
    create_index_if_needed(dim_vec.shape[0])

    pipe = r.pipeline()
    for text, source_label in chunks:
        vec = embed(text).astype("float32").tobytes()
        key = f"{DOC_PREFIX}{uuid.uuid4()}"
        pipe.hset(
            key,
            mapping={
                "text": text,
                "file": basename,
                "source": source_label,
                "domain": domain,
                "course": course,
                "model_bucket": model_bucket,
                "embedding": vec,
            },
        )
    pipe.execute()

    print(
        f"Ingested {len(chunks)} chunks from {basename} "
        f"(domain={domain}, course={course}, model_bucket={model_bucket or 'shared'})"
    )
    return len(chunks)


if __name__ == "__main__":
    # Example: ingest everything in data/*.pptx into a specific bucket
    files = glob.glob("data/*.pptx")
    if not files:
        print("No PPTX files found in data/*.pptx")
        raise SystemExit(0)

    # You can override these via env vars if you want
    domain = os.getenv("INGEST_DOMAIN", "nlp")
    course = os.getenv("INGEST_COURSE", "course_default")
    model_bucket = os.getenv("INGEST_MODEL_BUCKET", "")

    total = 0
    for f in files:
        total += ingest_pptx(f, domain=domain, course=course, model_bucket=model_bucket)

    print("Done. Total chunks:", total)
