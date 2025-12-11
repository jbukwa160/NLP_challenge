# ingest_slides.py
import os
import uuid
import glob
import numpy as np
import redis
import ollama
from pptx import Presentation
from redis.commands.search.field import TextField, VectorField
from redis.commands.search.indexDefinition import IndexDefinition, IndexType

# ----------------------------------
# Config
# ----------------------------------
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
INDEX_NAME = "idx:nlp_slides"
DOC_PREFIX = "slide:"

EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "nomic-embed-text")

r = redis.from_url(REDIS_URL)

# ----------------------------------
# Embedding helper
# ----------------------------------
def embed(text: str) -> np.ndarray:
    """Return embedding vector using Ollama."""
    resp = ollama.embeddings(model=EMBED_MODEL_NAME, prompt=text)
    return np.array(resp["embedding"], dtype="float32")


def create_index_if_needed(dim: int):
    """Create Redis vector index if it does not exist."""
    try:
        r.ft(INDEX_NAME).info()
        print("Index already exists.")
        return
    except Exception:
        pass

    schema = [
        TextField("text"),
        TextField("file"),
        TextField("slide_id"),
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


def pptx_to_chunks(path: str):
    """Extract text per slide and return as chunks."""
    prs = Presentation(path)
    chunks = []
    for i, slide in enumerate(prs.slides):
        texts = []
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text:
                texts.append(shape.text)
        text = "\n".join(texts).strip()
        if text:
            chunks.append({"slide_id": i, "text": text})
    return chunks


def ingest_pptx(path: str):
    basename = os.path.basename(path)
    print(f"Ingesting {basename}")
    chunks = pptx_to_chunks(path)
    if not chunks:
        print(f"No text found in slides for {basename}.")
        return

    # Compute one embedding to know the dimension
    dim_vec = embed(chunks[0]["text"])
    create_index_if_needed(dim_vec.shape[0])

    pipe = r.pipeline()
    for ch in chunks:
        vec = embed(ch["text"]).tobytes()
        key = f"{DOC_PREFIX}{uuid.uuid4()}"
        pipe.hset(
            key,
            mapping={
                "text": ch["text"],
                "file": basename,
                "slide_id": str(ch["slide_id"]),
                "embedding": vec,
            },
        )
    pipe.execute()
    print(f"Ingested {len(chunks)} chunks from {basename}")


if __name__ == "__main__":
    # Find all .pptx files in the current folder
    files = glob.glob("data/*.pptx")
    if not files:
        print("No PPTX files found in the current folder.")
    else:
        print("Found PPTX files:", files)
    for f in files:
        ingest_pptx(f)
