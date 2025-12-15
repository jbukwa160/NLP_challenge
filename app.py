# app.py
import os
import uuid
import json
import asyncio
from datetime import datetime
from typing import List, TypedDict, Literal, Dict, Any, Optional, Tuple

import numpy as np
import redis
import ollama

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from redis.commands.search.query import Query
from langgraph.graph import StateGraph, END

# ---- Config -----------------------------------------------------------------

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
INDEX_NAME = os.getenv("INDEX_NAME", "idx:nlp_slides")

# NEW: Long-term memory index + improvements storage
MEMORY_INDEX = os.getenv("MEMORY_INDEX", "idx:memories")
IMPROV_PREFIX = os.getenv("IMPROV_PREFIX", "improv:")

LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "llama3")
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "nomic-embed-text")

UPLOAD_DIR = os.getenv("UPLOAD_DIR", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

RESET_INDEX = os.getenv("RESET_INDEX", "0").strip() == "1"

# chat summary + retrieval continuity knobs
MEMORY_MIN_STRENGTH = float(os.getenv("MEMORY_MIN_STRENGTH", "0.55"))
SUMMARY_EVERY_N_USER_TURNS = int(os.getenv("SUMMARY_EVERY_N_USER_TURNS", "6"))
MAX_HISTORY_TURNS_FOR_RETRIEVAL = int(os.getenv("MAX_HISTORY_TURNS_FOR_RETRIEVAL", "3"))

r = redis.from_url(REDIS_URL, decode_responses=True)

# =============================================================================
# Small helpers
# =============================================================================

def now_iso() -> str:
    return datetime.utcnow().isoformat() + "Z"

def new_chat_id() -> str:
    return str(uuid.uuid4())

def chat_key(chat_id: str) -> str:
    return f"chat:{chat_id}"

def sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

# Redisearch TAG query escaping:
_TAG_SPECIAL = set(r',.<>{}[]()"\'`:;!@#$%^&*()-+=~|\\/ ')

def escape_tag_value(v: str) -> str:
    if v is None:
        return ""
    v = str(v)
    out = []
    for ch in v:
        if ch in _TAG_SPECIAL:
            out.append("\\" + ch)
        else:
            out.append(ch)
    return "".join(out)

# =============================================================================
# Chat storage in Redis
# =============================================================================

def _normalize_chat(chat: Dict[str, Any]) -> Dict[str, Any]:
    if "chat_id" not in chat:
        chat["chat_id"] = new_chat_id()
    if "title" not in chat:
        chat["title"] = "New chat"
    if "model" not in chat:
        chat["model"] = LLM_MODEL_NAME
    if "domain_default" not in chat or chat["domain_default"] not in ("nlp", "dl", "both"):
        chat["domain_default"] = "both"
    if "course" not in chat:
        chat["course"] = "course_default"
    if "model_bucket" not in chat:
        chat["model_bucket"] = None
    if "messages" not in chat or not isinstance(chat["messages"], list):
        chat["messages"] = []
    if "created_at" not in chat:
        chat["created_at"] = now_iso()
    if "updated_at" not in chat:
        chat["updated_at"] = now_iso()

    # NEW: rolling summary
    if "summary" not in chat:
        chat["summary"] = ""
    if "summary_turns" not in chat:
        chat["summary_turns"] = 0

    return chat

def load_chat(chat_id: str) -> Optional[Dict[str, Any]]:
    raw = r.get(chat_key(chat_id))
    if not raw:
        return None
    try:
        chat = json.loads(raw)
        if not isinstance(chat, dict):
            return None
        return _normalize_chat(chat)
    except Exception:
        return None

def save_chat(chat: Dict[str, Any]) -> None:
    chat = _normalize_chat(chat)
    chat["updated_at"] = now_iso()
    r.set(chat_key(chat["chat_id"]), json.dumps(chat, ensure_ascii=False))

def list_chats(limit: int = 200) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for key in r.scan_iter(match="chat:*", count=200):
        raw = r.get(key)
        if not raw:
            continue
        try:
            c = json.loads(raw)
            if not isinstance(c, dict):
                continue
            c = _normalize_chat(c)
            out.append({
                "chat_id": c.get("chat_id"),
                "title": c.get("title", "Untitled"),
                "model": c.get("model", LLM_MODEL_NAME),
                "domain_default": c.get("domain_default", "both"),
                "course": c.get("course", "course_default"),
                "model_bucket": c.get("model_bucket", None),
                "created_at": c.get("created_at"),
                "updated_at": c.get("updated_at"),
            })
        except Exception:
            continue
    out.sort(key=lambda x: x.get("updated_at") or "", reverse=True)
    return out[:limit]

# =============================================================================
# LLM calls (non-stream + stream)
# =============================================================================

def call_llm(messages: List[dict], model_name: Optional[str] = None) -> str:
    model_to_use = model_name or LLM_MODEL_NAME
    resp = ollama.chat(model=model_to_use, messages=messages)
    return resp["message"]["content"]

def call_llm_stream(messages: List[dict], model_name: Optional[str] = None):
    model_to_use = model_name or LLM_MODEL_NAME
    stream = ollama.chat(model=model_to_use, messages=messages, stream=True)
    for chunk in stream:
        delta = ""
        try:
            delta = chunk.get("message", {}).get("content", "") or ""
        except Exception:
            delta = ""
        if delta:
            yield delta

# =============================================================================
# Embedding & Redis helpers (Docs index + Memory index)
# =============================================================================

def embed(text: str) -> np.ndarray:
    resp = ollama.embeddings(model=EMBED_MODEL_NAME, prompt=text)
    return np.array(resp["embedding"], dtype="float32")

def create_index_if_needed(dim: int):
    from redis.commands.search.field import TextField, VectorField, TagField
    from redis.commands.search.indexDefinition import IndexDefinition, IndexType

    if RESET_INDEX:
        try:
            r.ft(INDEX_NAME).dropindex(delete_documents=True)
            print(f"Dropped index {INDEX_NAME} (RESET_INDEX=1).")
        except Exception:
            pass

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
            {"TYPE": "FLOAT32", "DIM": dim, "DISTANCE_METRIC": "COSINE"},
        ),
    ]
    definition = IndexDefinition(prefix=["doc:"], index_type=IndexType.HASH)
    r.ft(INDEX_NAME).create_index(schema, definition=definition)
    print("Created Redis index", INDEX_NAME)

def create_memory_index_if_needed(dim: int):
    from redis.commands.search.field import TextField, VectorField, TagField, NumericField
    from redis.commands.search.indexDefinition import IndexDefinition, IndexType

    try:
        r.ft(MEMORY_INDEX).info()
        return
    except Exception:
        pass

    schema = [
        TextField("text"),
        TagField("chat_id"),
        TagField("course"),
        TagField("domain"),
        TagField("memory_type"),
        NumericField("strength"),
        TextField("created_at"),
        VectorField(
            "embedding",
            "HNSW",
            {"TYPE": "FLOAT32", "DIM": dim, "DISTANCE_METRIC": "COSINE"},
        ),
    ]
    definition = IndexDefinition(prefix=["mem:"], index_type=IndexType.HASH)
    r.ft(MEMORY_INDEX).create_index(schema, definition=definition)
    print("Created Redis memory index", MEMORY_INDEX)

def save_chunk_to_redis(
    text: str,
    file_name: str,
    source_label: str,
    domain: str,
    course: str,
    model_bucket: str,
):
    vec = embed(text)
    create_index_if_needed(vec.shape[0])
    key = f"doc:{uuid.uuid4()}"
    r.hset(
        key,
        mapping={
            "text": text,
            "file": file_name,
            "source": source_label,
            "domain": domain,
            "course": course,
            "model_bucket": model_bucket or "",
            "embedding": vec.astype("float32").tobytes(),
        },
    )

def save_memory(
    text: str,
    chat_id: str,
    course: str,
    domain: str,
    memory_type: str,
    strength: float = 0.7,
) -> str:
    text = (text or "").strip()
    if not text:
        return ""
    strength = float(strength)
    strength = max(0.0, min(1.0, strength))

    vec = embed(text)
    create_memory_index_if_needed(vec.shape[0])

    key = f"mem:{uuid.uuid4()}"
    r.hset(
        key,
        mapping={
            "text": text,
            "chat_id": chat_id,
            "course": course,
            "domain": domain,
            "memory_type": memory_type,
            "strength": strength,
            "created_at": now_iso(),
            "embedding": vec.astype("float32").tobytes(),
        },
    )
    return key

def retrieve_memories(
    query: str,
    chat_id: Optional[str],
    course: str,
    domain: str,
    k: int = 6,
    min_strength: float = MEMORY_MIN_STRENGTH,
) -> List[Dict[str, Any]]:
    qvec = embed(query).astype("float32").tobytes()

    filters = []
    if chat_id:
        filters.append(f"@chat_id:{{{escape_tag_value(chat_id)}}}")
    if course:
        filters.append(f"@course:{{{escape_tag_value(course)}}}")
    if domain and domain != "both":
        filters.append(f"@domain:{{{escape_tag_value(domain)}}}")
    filters.append(f"@strength:[{min_strength} 1.0]")

    filter_part = " ".join(filters).strip()
    base = f"({filter_part}) =>[KNN {k} @embedding $vec AS score]"

    q = (
        Query(base)
        .sort_by("score")
        .return_fields("text", "chat_id", "course", "domain", "memory_type", "strength", "created_at", "score")
        .dialect(2)
    )
    res = r.ft(MEMORY_INDEX).search(q, query_params={"vec": qvec})

    out = []
    for doc in res.docs:
        out.append({
            "id": doc.id,
            "text": getattr(doc, "text", "") or "",
            "memory_type": getattr(doc, "memory_type", "") or "",
            "strength": float(getattr(doc, "strength", 0.0) or 0.0),
            "domain": getattr(doc, "domain", "") or "",
            "created_at": getattr(doc, "created_at", "") or "",
            "score": float(getattr(doc, "score", 0.0) or 0.0),
        })
    return out

def _vector_knn_query(
    query: str,
    domain: str,
    course: str,
    model_bucket: Optional[str],
    k: int,
    file_filter: Optional[List[str]] = None,
) -> Tuple[Query, Dict[str, Any]]:
    qvec = embed(query).astype("float32").tobytes()

    filters = []
    if domain and domain != "both":
        filters.append(f"@domain:{{{escape_tag_value(domain)}}}")
    if course:
        filters.append(f"@course:{{{escape_tag_value(course)}}}")
    if model_bucket:
        filters.append(f"@model_bucket:{{{escape_tag_value(model_bucket)}}}")
    if file_filter:
        joined = "|".join(escape_tag_value(f) for f in file_filter)
        filters.append(f"@file:{{{joined}}}")

    filter_part = " ".join(filters).strip()
    if filter_part:
        base = f"({filter_part}) =>[KNN {k} @embedding $vec AS score]"
    else:
        base = f"* =>[KNN {k} @embedding $vec AS score]"

    q = (
        Query(base)
        .sort_by("score")
        .return_fields("text", "file", "source", "domain", "course", "model_bucket", "score")
        .dialect(2)
    )
    return q, {"vec": qvec}

def retrieve_from_redis(
    query: str,
    domain: str,
    course: str,
    model_bucket: Optional[str] = None,
    k: int = 6,
    file_filter: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    q, params = _vector_knn_query(query, domain, course, model_bucket, k, file_filter=file_filter)
    res = r.ft(INDEX_NAME).search(q, query_params=params)

    docs: List[Dict[str, Any]] = []
    for doc in res.docs:
        docs.append({
            "id": doc.id,
            "text": getattr(doc, "text", "") or "",
            "file": getattr(doc, "file", "unknown"),
            "source": getattr(doc, "source", "?"),
            "domain": getattr(doc, "domain", ""),
            "course": getattr(doc, "course", ""),
            "model_bucket": getattr(doc, "model_bucket", ""),
            "score": float(getattr(doc, "score", 0.0) or 0.0),
        })
    return docs

def retrieve_hybrid_from_redis(
    query: str,
    domain: str,
    course: str,
    model_bucket: Optional[str] = None,
    k: int = 6,
    file_filter: Optional[List[str]] = None,
    alpha: float = 0.55,
) -> List[Dict[str, Any]]:
    alpha = max(0.0, min(1.0, float(alpha)))

    vec_docs = retrieve_from_redis(query, domain, course, model_bucket, k=max(k, 8), file_filter=file_filter)

    filters = []
    if domain and domain != "both":
        filters.append(f"@domain:{{{escape_tag_value(domain)}}}")
    if course:
        filters.append(f"@course:{{{escape_tag_value(course)}}}")
    if model_bucket:
        filters.append(f"@model_bucket:{{{escape_tag_value(model_bucket)}}}")
    if file_filter:
        joined = "|".join(escape_tag_value(f) for f in file_filter)
        filters.append(f"@file:{{{joined}}}")

    filter_part = " ".join(filters).strip()
    text_query = f"({filter_part}) {query}" if filter_part else query

    try:
        q = (
            Query(text_query)
            .return_fields("text", "file", "source", "domain", "course", "model_bucket")
            .paging(0, max(k, 8))
            .dialect(2)
        )
        txt_res = r.ft(INDEX_NAME).search(q)
        txt_docs = [{
            "id": d.id,
            "text": getattr(d, "text", "") or "",
            "file": getattr(d, "file", "unknown"),
            "source": getattr(d, "source", "?"),
            "domain": getattr(d, "domain", ""),
            "course": getattr(d, "course", ""),
            "model_bucket": getattr(d, "model_bucket", ""),
            "score": None,
        } for d in txt_res.docs]
    except Exception:
        txt_docs = []

    def vec_sim(d: Dict[str, Any]) -> float:
        dist = float(d.get("score", 0.0) or 0.0)
        return 1.0 / (1.0 + dist)

    seen: Dict[str, Dict[str, Any]] = {}
    for d in vec_docs:
        seen[d["id"]] = {"doc": d, "vec": vec_sim(d), "txt": 0.0}

    for rank, d in enumerate(txt_docs):
        if d["id"] not in seen:
            seen[d["id"]] = {"doc": d, "vec": 0.0, "txt": 0.0}
        seen[d["id"]]["txt"] = max(seen[d["id"]]["txt"], 1.0 / (1.0 + rank))

    scored = []
    for v in seen.values():
        final_score = alpha * v["vec"] + (1.0 - alpha) * v["txt"]
        doc = v["doc"]
        doc["_hybrid_score"] = final_score
        scored.append(doc)

    scored.sort(key=lambda d: d.get("_hybrid_score", 0.0), reverse=True)
    return scored[:k]

def delete_chunks_for_file(file_name: str, domain: str, course: str, model_bucket: str) -> int:
    model_bucket = model_bucket or ""
    try:
        qstr = (
            f"@file:{{{escape_tag_value(file_name)}}} "
            f"@domain:{{{escape_tag_value(domain)}}} "
            f"@course:{{{escape_tag_value(course)}}} "
            f"@model_bucket:{{{escape_tag_value(model_bucket)}}}"
        )
        q = Query(qstr).return_fields().paging(0, 10000).dialect(2)
        res = r.ft(INDEX_NAME).search(q)
    except Exception:
        return 0

    deleted = 0
    for doc in res.docs:
        r.delete(doc.id)
        deleted += 1
    return deleted

# =============================================================================
# Short-term continuity: retrieval query + rolling summary
# =============================================================================

def build_retrieval_query(messages: List[dict], max_user_turns: int = 3) -> str:
    user_texts = [m["content"].strip() for m in messages if m.get("role") == "user" and m.get("content")]
    if not user_texts:
        return ""
    last = user_texts[-1]
    vague = len(last) < 25 or last.lower().strip() in {
        "why", "how", "more", "explain", "continue", "what about that", "what about this"
    }
    recent = user_texts[-max_user_turns:]
    if vague and len(user_texts) >= 2:
        return "\n".join(recent)
    return "\n".join(recent)

def maybe_update_summary(chat: Dict[str, Any]) -> None:
    msgs = chat.get("messages", [])
    user_turns = sum(1 for m in msgs if m.get("role") == "user")
    last_done = int(chat.get("summary_turns") or 0)

    if user_turns < SUMMARY_EVERY_N_USER_TURNS:
        return
    if user_turns - last_done < SUMMARY_EVERY_N_USER_TURNS:
        return

    window = msgs[-20:]
    transcript = "\n".join([f'{m["role"]}: {m.get("content","")}' for m in window if m.get("content")])

    system = (
        "Summarize the conversation so far for future context.\n"
        "Focus on: user goals, constraints, decisions, and important facts.\n"
        "Be compact. No fluff."
    )
    summary = call_llm(
        [{"role": "system", "content": system}, {"role": "user", "content": transcript}],
        model_name=chat.get("model", LLM_MODEL_NAME),
    ).strip()

    chat["summary"] = summary
    chat["summary_turns"] = user_turns

# =============================================================================
# Improvements store (adaptive knobs)
# =============================================================================

def improv_key(course: str, domain: str) -> str:
    return f"{IMPROV_PREFIX}{course}:{domain}"

def load_improvements(course: str, domain: str) -> Dict[str, Any]:
    raw = r.get(improv_key(course, domain))
    if not raw:
        return {}
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}

def save_improvements(course: str, domain: str, rules: Dict[str, Any]) -> None:
    r.set(improv_key(course, domain), json.dumps(rules, ensure_ascii=False))

# =============================================================================
# File text extraction
# =============================================================================

from pptx import Presentation
import docx
from PyPDF2 import PdfReader

def extract_from_pptx(path: str, file_name: str):
    prs = Presentation(path)
    for i, slide in enumerate(prs.slides):
        texts = []
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text:
                texts.append(shape.text)
        text = "\n".join(texts).strip()
        if text:
            yield text, f"slide {i}"

def extract_from_pdf(path: str, file_name: str):
    reader = PdfReader(path)
    for i, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if text:
            yield text, f"page {i+1}"

def extract_from_docx(path: str, file_name: str):
    d = docx.Document(path)
    for i, para in enumerate(d.paragraphs):
        text = para.text.strip()
        if text:
            yield text, f"paragraph {i+1}"

def extract_text_chunks(path: str, file_name: str):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pptx":
        yield from extract_from_pptx(path, file_name)
    elif ext == ".pdf":
        yield from extract_from_pdf(path, file_name)
    elif ext == ".docx":
        yield from extract_from_docx(path, file_name)
    else:
        raise ValueError(f"Unsupported file type: {ext}")

def ingest_file(path: str, file_name: str, domain: str, course: str, model_bucket: str) -> int:
    count = 0
    for text, source_label in extract_text_chunks(path, file_name):
        save_chunk_to_redis(text, file_name, source_label, domain, course, model_bucket)
        count += 1
    return count

# =============================================================================
# LangGraph state & agents
# =============================================================================

Mode = Literal["explain", "summarize", "quiz", "explain_and_quiz"]
DomainChoice = Literal["nlp", "dl", "both"]

class ChatState(TypedDict):
    messages: List[dict]
    mode: Optional[Mode]
    target_domain: Optional[DomainChoice]
    nlp_docs: List[Dict[str, Any]]
    dl_docs: List[Dict[str, Any]]
    nlp_answer: Optional[str]
    dl_answer: Optional[str]
    model: str
    course: str
    model_bucket: Optional[str]
    use_hybrid: bool
    hybrid_alpha: float

    # NEW:
    chat_id: str
    retrieval_query: str
    memories: List[Dict[str, Any]]
    improvements: Dict[str, Any]

def guess_domain(text: str) -> DomainChoice:
    t = text.lower()
    nlp_keywords = ["token", "sequence", "nlp", "language", "embedding", "rnn", "lstm", "transformer", "bert"]
    dl_keywords  = ["cnn", "vision", "image", "object detection", "resnet", "yolo", "deep learning", "convolution"]

    nlp_score = sum(1 for w in nlp_keywords if w in t)
    dl_score  = sum(1 for w in dl_keywords if w in t)

    if nlp_score > 0 and dl_score == 0:
        return "nlp"
    if dl_score > 0 and nlp_score == 0:
        return "dl"
    if nlp_score == 0 and dl_score == 0:
        return "both"
    return "both"

def detect_mode(user_text: str) -> Mode:
    l = user_text.lower()
    wants_quiz = any(w in l for w in ["quiz", "test me", "questions", "mcq", "multiple choice"])
    wants_summary = ("summary" in l) or ("summarize" in l)
    wants_explain = any(w in l for w in ["explain", "what is", "define", "tell me about", "overview"])

    if wants_quiz and (wants_explain or (" then " in l) or (" and " in l)):
        return "explain_and_quiz"
    if wants_quiz:
        return "quiz"
    if wants_summary:
        return "summarize"
    return "explain"

def preprocess_agent(state: ChatState) -> ChatState:
    # default retrieval query: last user turns
    state["retrieval_query"] = build_retrieval_query(state["messages"], MAX_HISTORY_TURNS_FOR_RETRIEVAL)
    # load improvements (based on course + chosen domain)
    dom = state.get("target_domain") or "both"
    state["improvements"] = load_improvements(state.get("course", "course_default"), dom)
    return state

def router_agent(state: ChatState) -> ChatState:
    last = state["messages"][-1]["content"]
    state["mode"] = detect_mode(last)
    # NOTE: endpoint can override target_domain before invoking graph
    if not state.get("target_domain"):
        state["target_domain"] = guess_domain(last)
    return state

def memory_recall_agent(state: ChatState) -> ChatState:
    rq = state.get("retrieval_query") or state["messages"][-1]["content"]
    dom = state.get("target_domain") or "both"
    try:
        mems = retrieve_memories(
            query=rq,
            chat_id=state.get("chat_id") or None,
            course=state.get("course", "course_default"),
            domain=dom,
            k=6,
        )
    except Exception:
        mems = []
    state["memories"] = mems
    return state

def _rag_retrieve(
    query: str,
    domain: str,
    course: str,
    model_bucket: Optional[str],
    k: int,
    use_hybrid: bool,
    alpha: float,
) -> List[Dict[str, Any]]:
    if use_hybrid:
        return retrieve_hybrid_from_redis(
            query=query,
            domain=domain,
            course=course,
            model_bucket=model_bucket,
            k=k,
            alpha=alpha,
        )
    return retrieve_from_redis(
        query=query,
        domain=domain,
        course=course,
        model_bucket=model_bucket,
        k=k,
    )

def nlp_search_agent(state: ChatState) -> ChatState:
    if state.get("target_domain") in ("nlp", "both"):
        query = state.get("retrieval_query") or state["messages"][-1]["content"]
        # adaptive knob: allow improvements to adjust k/alpha
        imp = state.get("improvements") or {}
        k = int(imp.get("retrieval_k", 6)) if isinstance(imp.get("retrieval_k"), int) else 6
        alpha = float(imp.get("hybrid_alpha", state.get("hybrid_alpha", 0.55))) if isinstance(imp.get("hybrid_alpha"), (int, float)) else float(state.get("hybrid_alpha", 0.55))
        k = max(3, min(15, k))
        alpha = max(0.0, min(1.0, alpha))

        try:
            docs = _rag_retrieve(
                query=query,
                domain="nlp",
                course=state["course"],
                model_bucket=state.get("model_bucket"),
                k=k,
                use_hybrid=bool(state.get("use_hybrid", False)),
                alpha=alpha,
            )
        except Exception:
            docs = []
        state["nlp_docs"] = docs
    else:
        state["nlp_docs"] = []
    return state

def dl_search_agent(state: ChatState) -> ChatState:
    if state.get("target_domain") in ("dl", "both"):
        query = state.get("retrieval_query") or state["messages"][-1]["content"]
        imp = state.get("improvements") or {}
        k = int(imp.get("retrieval_k", 6)) if isinstance(imp.get("retrieval_k"), int) else 6
        alpha = float(imp.get("hybrid_alpha", state.get("hybrid_alpha", 0.55))) if isinstance(imp.get("hybrid_alpha"), (int, float)) else float(state.get("hybrid_alpha", 0.55))
        k = max(3, min(15, k))
        alpha = max(0.0, min(1.0, alpha))

        try:
            docs = _rag_retrieve(
                query=query,
                domain="dl",
                course=state["course"],
                model_bucket=state.get("model_bucket"),
                k=k,
                use_hybrid=bool(state.get("use_hybrid", False)),
                alpha=alpha,
            )
        except Exception:
            docs = []
        state["dl_docs"] = docs
    else:
        state["dl_docs"] = []
    return state

# ------------------- IMPORTANT: LONGER OUTPUT + 6–8 QUIZ QUESTIONS -----------

def _task_for_mode(mode: Mode, perspective: str) -> str:
    if mode == "explain_and_quiz":
        return (
            f"You are an expert tutor ({perspective} perspective).\n\n"
            "PART 1 — Explanation (DETAILED)\n"
            "- Write a meaningful, university-level explanation (multiple paragraphs).\n"
            "- Include these sections (use headings):\n"
            "  1) Definition\n"
            "  2) Key concepts\n"
            "  3) How it works (step-by-step)\n"
            "  4) Examples\n"
            "  5) Applications\n"
            "  6) Common pitfalls / misconceptions\n\n"
            "PART 2 — Quiz\n"
            "- Create 6–8 multiple-choice questions (A, B, C).\n"
            "- Mix difficulty (easy/medium/hard).\n"
            "- Each question must have exactly one correct answer.\n"
            "- Include the correct answer letter.\n\n"
            "OUTPUT FORMAT (STRICT):\n"
            "Explanation:\n"
            "Definition:\n...\n"
            "Key concepts:\n...\n"
            "How it works:\n...\n"
            "Examples:\n...\n"
            "Applications:\n...\n"
            "Common pitfalls:\n...\n\n"
            "Quiz:\n"
            "Q1) ...\nA) ...\nB) ...\nC) ...\nAnswer: <letter>\n"
            "Q2) ...\nA) ...\nB) ...\nC) ...\nAnswer: <letter>\n"
            "Q3) ...\nA) ...\nB) ...\nC) ...\nAnswer: <letter>\n"
            "Q4) ...\nA) ...\nB) ...\nC) ...\nAnswer: <letter>\n"
            "Q5) ...\nA) ...\nB) ...\nC) ...\nAnswer: <letter>\n"
            "Q6) ...\nA) ...\nB) ...\nC) ...\nAnswer: <letter>\n"
            "(Optionally continue to Q7–Q8)"
        )

    if mode == "quiz":
        return (
            f"Create 6–8 multiple-choice questions (A, B, C) from a {perspective} perspective.\n"
            "Mix difficulty (easy/medium/hard). Include the correct answer letter.\n\n"
            "OUTPUT FORMAT (STRICT):\n"
            "Quiz:\n"
            "Q1) ...\nA) ...\nB) ...\nC) ...\nAnswer: <letter>\n"
            "Q2) ...\nA) ...\nB) ...\nC) ...\nAnswer: <letter>\n"
            "Q3) ...\nA) ...\nB) ...\nC) ...\nAnswer: <letter>\n"
            "Q4) ...\nA) ...\nB) ...\nC) ...\nAnswer: <letter>\n"
            "Q5) ...\nA) ...\nB) ...\nC) ...\nAnswer: <letter>\n"
            "Q6) ...\nA) ...\nB) ...\nC) ...\nAnswer: <letter>\n"
            "(Optionally continue to Q7–Q8)"
        )

    if mode == "summarize":
        return (
            f"Give a clear but detailed summary from a {perspective} perspective.\n"
            "Use multiple short paragraphs and include at least 5 key points."
        )

    return (
        f"Explain the topic in depth from a {perspective} perspective.\n"
        "Use multiple paragraphs, include examples, and assume the student is studying for an exam."
    )

def _mem_block(state: ChatState) -> str:
    mems = state.get("memories") or []
    if not mems:
        return ""
    lines = []
    for m in mems[:6]:
        lines.append(f"- ({m.get('memory_type','')}, strength={m.get('strength')}) {m.get('text')}")
    return "\n\nPersistent memory:\n" + "\n".join(lines)

def nlp_responder_agent(state: ChatState) -> ChatState:
    if not state.get("nlp_docs"):
        state["nlp_answer"] = None
        return state

    user_question = state["messages"][-1]["content"]
    context = "\n\n---\n\n".join(
        f"[N{i}] (File: {d.get('file')}, {d.get('source')})\n{d.get('text')}"
        for i, d in enumerate(state["nlp_docs"], start=1)
    )

    mode = state.get("mode") or "explain"
    task = _task_for_mode(mode, "NLP")

    system_prompt = (
        "You are the NLP domain agent in a multi-agent system.\n"
        "Use ONLY the provided NLP context.\n"
        "If the context is insufficient, say what is missing.\n"
        "Follow the requested output format strictly."
    )
    user_prompt = f"""
Student question:
{user_question}{_mem_block(state)}

Task:
{task}

NLP context:
{context}
"""
    state["nlp_answer"] = call_llm(
        [{"role": "system", "content": system_prompt},
         {"role": "user", "content": user_prompt}],
        model_name=state["model"],
    )
    return state

def dl_responder_agent(state: ChatState) -> ChatState:
    if not state.get("dl_docs"):
        state["dl_answer"] = None
        return state

    user_question = state["messages"][-1]["content"]
    context = "\n\n---\n\n".join(
        f"[D{i}] (File: {d.get('file')}, {d.get('source')})\n{d.get('text')}"
        for i, d in enumerate(state["dl_docs"], start=1)
    )

    mode = state.get("mode") or "explain"
    task = _task_for_mode(mode, "Deep Learning / Computer Vision")

    system_prompt = (
        "You are the Deep Learning / Computer Vision domain agent in a multi-agent system.\n"
        "Use ONLY the provided DL/CV context.\n"
        "If the context is insufficient, say what is missing.\n"
        "Follow the requested output format strictly."
    )
    user_prompt = f"""
Student question:
{user_question}{_mem_block(state)}

Task:
{task}

DL / CV context:
{context}
"""
    state["dl_answer"] = call_llm(
        [{"role": "system", "content": system_prompt},
         {"role": "user", "content": user_prompt}],
        model_name=state["model"],
    )
    return state

def coordinator_agent(state: ChatState) -> ChatState:
    user_question = state["messages"][-1]["content"]
    nlp_answer = state.get("nlp_answer")
    dl_answer = state.get("dl_answer")
    mode = state.get("mode") or "explain"

    if nlp_answer and not dl_answer:
        final = nlp_answer
    elif dl_answer and not nlp_answer:
        final = dl_answer
    else:
        format_rule = ""
        if mode == "explain_and_quiz":
            format_rule = (
                "Return EXACTLY this structure and ensure AT LEAST 6 questions:\n"
                "Explanation:\nDefinition:\n...\nKey concepts:\n...\nHow it works:\n...\n"
                "Examples:\n...\nApplications:\n...\nCommon pitfalls:\n...\n\n"
                "Quiz:\nQ1)... Answer: <letter>\n... up to at least Q6\n"
            )
        elif mode == "quiz":
            format_rule = (
                "Return EXACTLY this structure and ensure AT LEAST 6 questions:\n"
                "Quiz:\nQ1)... Answer: <letter>\n... up to at least Q6\n"
            )

        system_prompt = (
            "You are the coordinator of a university-level tutoring system.\n"
            "Merge the expert answers into ONE response.\n"
            "- Do NOT shorten explanations.\n"
            "- Keep the output structured and detailed.\n"
            "- If quiz is requested, ensure AT LEAST 6 questions.\n"
            f"{format_rule}"
        )
        user_prompt = f"""
Student question:
{user_question}{_mem_block(state)}

Mode: {mode}

NLP_Agent answer:
{nlp_answer or "(no answer)"}

DL_Agent answer:
{dl_answer or "(no answer)"}

Merge into ONE final answer now.
"""
        final = call_llm(
            [{"role": "system", "content": system_prompt},
             {"role": "user", "content": user_prompt}],
            model_name=state["model"],
        )

    sources = []
    for i, d in enumerate(state.get("nlp_docs", []), start=1):
        sources.append(f"[N{i}] {d.get('file')} – {d.get('source')} (NLP)")
    for i, d in enumerate(state.get("dl_docs", []), start=1):
        sources.append(f"[D{i}] {d.get('file')} – {d.get('source')} (DL)")

    if sources:
        final = final + "\n\nSources used:\n" + "\n".join(sources)

    state["messages"].append({"role": "assistant", "content": final})
    return state

def reflection_agent(state: ChatState) -> ChatState:
    # last assistant message is the final answer
    assistant = state["messages"][-1]["content"]
    user_q = ""
    for m in reversed(state["messages"]):
        if m.get("role") == "user":
            user_q = m.get("content", "")
            break

    system = (
        "You are a reflection module for a tutoring/RAG system.\n"
        "Output STRICT JSON ONLY.\n"
        "Extract stable preferences or facts worth remembering.\n"
        "Suggest only safe improvements: retrieval_k (int), hybrid_alpha (0..1), include_last_user_turns (int 1..5).\n"
        "Return format:\n"
        "{\n"
        '  "memories":[{"text":"...","memory_type":"preference|fact|decision|correction","domain":"nlp|dl|both","strength":0.0-1.0}],\n'
        '  "improvements":{"retrieval_k":6,"hybrid_alpha":0.55,"include_last_user_turns":3}\n'
        "}\n"
        "No extra keys."
    )
    payload = f"User question:\n{user_q}\n\nAssistant answer:\n{assistant}\n"
    raw = call_llm(
        [{"role": "system", "content": system}, {"role": "user", "content": payload}],
        model_name=state["model"],
    ).strip()

    try:
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            return state
    except Exception:
        return state

    mems = obj.get("memories", [])
    if isinstance(mems, list):
        for m in mems[:6]:
            if not isinstance(m, dict):
                continue
            text = (m.get("text") or "").strip()
            mtype = (m.get("memory_type") or "fact").strip()
            dom = (m.get("domain") or "both").strip()
            strength = float(m.get("strength") or 0.7)
            if strength >= MEMORY_MIN_STRENGTH and text:
                try:
                    save_memory(
                        text=text,
                        chat_id=state.get("chat_id", ""),
                        course=state.get("course", "course_default"),
                        domain=dom if dom in ("nlp", "dl", "both") else "both",
                        memory_type=mtype,
                        strength=strength,
                    )
                except Exception:
                    pass

    imp = obj.get("improvements", {})
    if isinstance(imp, dict):
        clean: Dict[str, Any] = {}

        rk = imp.get("retrieval_k", None)
        if isinstance(rk, int):
            clean["retrieval_k"] = max(3, min(15, rk))

        ha = imp.get("hybrid_alpha", None)
        if isinstance(ha, (int, float)):
            clean["hybrid_alpha"] = max(0.0, min(1.0, float(ha)))

        inc = imp.get("include_last_user_turns", None)
        if isinstance(inc, int):
            clean["include_last_user_turns"] = max(1, min(5, inc))

        if clean:
            save_improvements(state.get("course", "course_default"), state.get("target_domain") or "both", clean)

    return state

# ---- Build graph -----------------------------------------------------------

graph = StateGraph(ChatState)
graph.add_node("PreprocessAgent", preprocess_agent)
graph.add_node("RouterAgent", router_agent)
graph.add_node("MemoryRecallAgent", memory_recall_agent)
graph.add_node("NLP_SearchAgent", nlp_search_agent)
graph.add_node("DL_SearchAgent", dl_search_agent)
graph.add_node("NLP_ResponderAgent", nlp_responder_agent)
graph.add_node("DL_ResponderAgent", dl_responder_agent)
graph.add_node("CoordinatorAgent", coordinator_agent)
graph.add_node("ReflectionAgent", reflection_agent)

graph.set_entry_point("PreprocessAgent")
graph.add_edge("PreprocessAgent", "RouterAgent")
graph.add_edge("RouterAgent", "MemoryRecallAgent")
graph.add_edge("MemoryRecallAgent", "NLP_SearchAgent")
graph.add_edge("NLP_SearchAgent", "DL_SearchAgent")
graph.add_edge("DL_SearchAgent", "NLP_ResponderAgent")
graph.add_edge("NLP_ResponderAgent", "DL_ResponderAgent")
graph.add_edge("DL_ResponderAgent", "CoordinatorAgent")
graph.add_edge("CoordinatorAgent", "ReflectionAgent")
graph.add_edge("ReflectionAgent", END)

app_graph = graph.compile()

# =============================================================================
# FastAPI app
# =============================================================================

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)

@app.get("/")
async def root():
    return HTMLResponse("<h1>Backend is running. Open the frontend HTML file separately.</h1>")

@app.get("/api/models")
async def api_models():
    try:
        data = ollama.list()
        models = [m["name"] for m in data.get("models", [])]
        return JSONResponse({"models": models})
    except Exception as e:
        return JSONResponse({"models": [], "error": str(e)})

# =============================================================================
# RAG search endpoint
# =============================================================================

@app.post("/api/rag/search")
async def rag_search(
    query: str = Form(...),
    domain: str = Form("nlp"),            # "nlp" | "dl" | "both"
    course: str = Form("course_default"),
    model_bucket: str = Form(""),
    k: int = Form(6),
    use_hybrid: bool = Form(True),
    hybrid_alpha: float = Form(0.55),
):
    domain = (domain or "nlp").lower()
    if domain not in ("nlp", "dl", "both"):
        domain = "nlp"

    course = (course or "course_default").strip() or "course_default"
    model_bucket = (model_bucket or "").strip() or None

    try:
        if domain == "both":
            nlp_docs = retrieve_hybrid_from_redis(query, "nlp", course, model_bucket, k=k, alpha=hybrid_alpha) if use_hybrid \
                else retrieve_from_redis(query, "nlp", course, model_bucket, k=k)
            dl_docs  = retrieve_hybrid_from_redis(query, "dl",  course, model_bucket, k=k, alpha=hybrid_alpha) if use_hybrid \
                else retrieve_from_redis(query, "dl",  course, model_bucket, k=k)
            docs = (nlp_docs + dl_docs)[:k]
        else:
            docs = retrieve_hybrid_from_redis(query, domain, course, model_bucket, k=k, alpha=hybrid_alpha) if use_hybrid \
                else retrieve_from_redis(query, domain, course, model_bucket, k=k)
        return JSONResponse({"query": query, "domain": domain, "course": course, "model_bucket": model_bucket or "", "docs": docs})
    except Exception as e:
        return JSONResponse({"error": str(e), "docs": []}, status_code=500)

# =============================================================================
# Memory debug endpoint
# =============================================================================

@app.get("/api/memories/search")
async def api_memories_search(
    q: str,
    chat_id: str = "",
    course: str = "course_default",
    domain: str = "both",
    k: int = 6,
):
    try:
        mems = retrieve_memories(q, chat_id or None, course, domain, k=k)
        return JSONResponse({"memories": mems})
    except Exception as e:
        return JSONResponse({"error": str(e), "memories": []}, status_code=500)

# ------------------ Chats API -----------------------------------------------

@app.post("/api/chats/new")
async def api_new_chat(
    title: str = Form("New chat"),
    model: str = Form(LLM_MODEL_NAME),
    domain_default: str = Form("both"),
    course: str = Form("course_default"),
    model_bucket: str = Form(""),
):
    if domain_default not in ("nlp", "dl", "both"):
        domain_default = "both"

    chat_id = new_chat_id()
    chat = {
        "chat_id": chat_id,
        "title": title,
        "model": model or LLM_MODEL_NAME,
        "domain_default": domain_default,
        "course": course or "course_default",
        "model_bucket": model_bucket or None,
        "messages": [],
        "created_at": now_iso(),
        "updated_at": now_iso(),
        "summary": "",
        "summary_turns": 0,
    }
    save_chat(chat)
    return JSONResponse(chat)

@app.get("/api/chats")
async def api_list_chats():
    return JSONResponse({"chats": list_chats(limit=200)})

@app.get("/api/chats/{chat_id}")
async def api_get_chat(chat_id: str):
    chat = load_chat(chat_id)
    if not chat:
        return JSONResponse({"error": "chat_not_found"}, status_code=404)
    save_chat(chat)
    return JSONResponse(chat)

@app.delete("/api/chats/{chat_id}")
async def api_delete_chat(chat_id: str):
    deleted = r.delete(chat_key(chat_id))
    return JSONResponse({"chat_id": chat_id, "deleted": int(deleted)})

# ------------------ Non-stream chat (LangGraph) ------------------------------

@app.post("/api/chat")
async def chat_endpoint(
    message: str = Form(...),
    history: str = Form("[]"),
    chat_id: str = Form(""),
    model: str = Form(""),
    domain_default: str = Form(""),
    course: str = Form(""),
    model_bucket: str = Form(""),
    use_hybrid: bool = Form(True),
    hybrid_alpha: float = Form(0.55),
):
    # Load or create chat
    if chat_id:
        chat = load_chat(chat_id)
        if not chat:
            return JSONResponse({"error": "chat_not_found"}, status_code=404)
        chat = _normalize_chat(chat)
    else:
        try:
            hist: List[dict] = json.loads(history)
        except Exception:
            hist = []

        chat_id = new_chat_id()
        chat = {
            "chat_id": chat_id,
            "title": "New chat",
            "model": model or LLM_MODEL_NAME,
            "domain_default": domain_default or "both",
            "course": course or "course_default",
            "model_bucket": (model_bucket or None),
            "messages": hist,
            "created_at": now_iso(),
            "updated_at": now_iso(),
            "summary": "",
            "summary_turns": 0,
        }
        chat = _normalize_chat(chat)

    # Apply overrides
    if model:
        chat["model"] = model
    if domain_default and domain_default in ("nlp", "dl", "both"):
        chat["domain_default"] = domain_default
    if course:
        chat["course"] = course
    if model_bucket != "":
        chat["model_bucket"] = model_bucket or None

    chat["messages"].append({"role": "user", "content": message})

    # Determine target domain respecting explicit default
    guessed = guess_domain(message)
    if chat.get("domain_default") in ("nlp", "dl"):
        target_domain = chat["domain_default"]
    elif chat.get("domain_default") == "both":
        target_domain = "both"
    else:
        target_domain = guessed

    # Build retrieval query with summary + recent turns
    rq = build_retrieval_query(chat["messages"], MAX_HISTORY_TURNS_FOR_RETRIEVAL)
    if chat.get("summary"):
        rq = f"Summary:\n{chat['summary']}\n\nRecent turns:\n{rq}"

    state: ChatState = {
        "messages": chat["messages"],
        "mode": None,
        "target_domain": target_domain,
        "nlp_docs": [],
        "dl_docs": [],
        "nlp_answer": None,
        "dl_answer": None,
        "model": chat.get("model", LLM_MODEL_NAME),
        "course": chat.get("course", "course_default"),
        "model_bucket": chat.get("model_bucket"),
        "use_hybrid": bool(use_hybrid),
        "hybrid_alpha": float(hybrid_alpha),

        "chat_id": chat["chat_id"],
        "retrieval_query": rq,
        "memories": [],
        "improvements": {},
    }

    final_state = app_graph.invoke(state)
    messages = final_state["messages"]
    reply = messages[-1]["content"]

    mode_out = final_state.get("mode", None)
    target_domain_out = final_state.get("target_domain", None)
    nlp_docs = final_state.get("nlp_docs", [])
    dl_docs = final_state.get("dl_docs", [])

    lines = [
        f"mode = {mode_out or 'unknown'}, domain = {target_domain_out or 'unknown'}",
        f"course = {chat.get('course', 'course_default')}",
        f"model_bucket = {chat.get('model_bucket') or '(shared)'}",
        f"model = {chat.get('model', LLM_MODEL_NAME)}",
        f"rag: use_hybrid={bool(use_hybrid)}, alpha={float(hybrid_alpha)}",
        f"retrieval_query_turns = {MAX_HISTORY_TURNS_FOR_RETRIEVAL}",
        f"nlp_chunks = {len(nlp_docs)}, dl_chunks = {len(dl_docs)}",
        f"memories_recalled = {len(final_state.get('memories') or [])}",
    ]

    thinking = {
        "mode": mode_out,
        "target_domain": target_domain_out,
        "nlp_retrieved": len(nlp_docs),
        "dl_retrieved": len(dl_docs),
        "memories_recalled": len(final_state.get("memories") or []),
        "model_used": chat.get("model", LLM_MODEL_NAME),
        "course": chat.get("course", "course_default"),
        "model_bucket": chat.get("model_bucket"),
        "use_hybrid": bool(use_hybrid),
        "hybrid_alpha": float(hybrid_alpha),
        "explanation": "\n".join(lines),
    }

    chat["messages"] = messages
    maybe_update_summary(chat)
    save_chat(chat)

    return JSONResponse({
        "chat_id": chat["chat_id"],
        "reply": reply,
        "history": messages,
        "thinking": thinking,
        "model": chat.get("model", LLM_MODEL_NAME),
        "domain_default": chat.get("domain_default", "both"),
        "course": chat.get("course", "course_default"),
        "model_bucket": chat.get("model_bucket"),
        "summary": chat.get("summary", ""),
    })

# ------------------ STREAM chat (SSE) ----------------------------------------
# NOTE: Streaming uses the manual prompt path; we still add:
# - retrieval query from last turns (+ summary)
# - memory recall injected
# - reflection writes memories/improvements at the end (simple version)

@app.post("/api/chat/stream")
async def chat_endpoint_stream(
    message: str = Form(...),
    history: str = Form("[]"),
    chat_id: str = Form(""),
    model: str = Form(""),
    domain_default: str = Form(""),
    course: str = Form(""),
    model_bucket: str = Form(""),
    use_hybrid: bool = Form(True),
    hybrid_alpha: float = Form(0.55),
):
    # Load or create chat
    if chat_id:
        chat = load_chat(chat_id)
        if not chat:
            return JSONResponse({"error": "chat_not_found"}, status_code=404)
        chat = _normalize_chat(chat)
    else:
        try:
            hist: List[dict] = json.loads(history)
        except Exception:
            hist = []

        chat_id = new_chat_id()
        chat = {
            "chat_id": chat_id,
            "title": "New chat",
            "model": model or LLM_MODEL_NAME,
            "domain_default": domain_default or "both",
            "course": course or "course_default",
            "model_bucket": (model_bucket or None),
            "messages": hist,
            "created_at": now_iso(),
            "updated_at": now_iso(),
            "summary": "",
            "summary_turns": 0,
        }
        chat = _normalize_chat(chat)

    # Apply overrides
    if model:
        chat["model"] = model
    if domain_default and domain_default in ("nlp", "dl", "both"):
        chat["domain_default"] = domain_default
    if course:
        chat["course"] = course
    if model_bucket != "":
        chat["model_bucket"] = model_bucket or None

    chat["messages"].append({"role": "user", "content": message})

    guessed = guess_domain(message)
    if chat.get("domain_default") in ("nlp", "dl"):
        target_domain = chat["domain_default"]
    elif chat.get("domain_default") == "both":
        target_domain = "both"
    else:
        target_domain = guessed

    mode = detect_mode(message)

    # retrieval query + summary
    rq = build_retrieval_query(chat["messages"], MAX_HISTORY_TURNS_FOR_RETRIEVAL)
    if chat.get("summary"):
        rq = f"Summary:\n{chat['summary']}\n\nRecent turns:\n{rq}"

    # recall memories (inject into prompt)
    try:
        mems = retrieve_memories(
            query=rq,
            chat_id=chat["chat_id"],
            course=chat.get("course", "course_default"),
            domain=target_domain,
            k=6,
        )
    except Exception:
        mems = []

    mem_block = ""
    if mems:
        mem_block = "\n\nPersistent memory:\n" + "\n".join(
            f"- ({m.get('memory_type','')}, strength={m.get('strength')}) {m.get('text')}"
            for m in mems[:6]
        )

    nlp_docs: List[Dict[str, Any]] = []
    dl_docs: List[Dict[str, Any]] = []
    retrieval_errors: List[str] = []

    # apply improvements (adaptive knobs)
    imp = load_improvements(chat.get("course", "course_default"), target_domain)
    k_imp = int(imp.get("retrieval_k", 6)) if isinstance(imp.get("retrieval_k"), int) else 6
    alpha_imp = float(imp.get("hybrid_alpha", hybrid_alpha)) if isinstance(imp.get("hybrid_alpha"), (int, float)) else float(hybrid_alpha)
    k_imp = max(3, min(15, k_imp))
    alpha_imp = max(0.0, min(1.0, alpha_imp))

    def do_retrieve(dom: str) -> List[Dict[str, Any]]:
        return retrieve_hybrid_from_redis(
            query=rq,
            domain=dom,
            course=chat.get("course", "course_default"),
            model_bucket=chat.get("model_bucket"),
            k=k_imp,
            alpha=alpha_imp,
        ) if use_hybrid else retrieve_from_redis(
            query=rq,
            domain=dom,
            course=chat.get("course", "course_default"),
            model_bucket=chat.get("model_bucket"),
            k=k_imp,
        )

    if target_domain in ("nlp", "both"):
        try:
            nlp_docs = do_retrieve("nlp")
        except Exception as e:
            nlp_docs = []
            retrieval_errors.append(f"NLP retrieval error: {e}")

    if target_domain in ("dl", "both"):
        try:
            dl_docs = do_retrieve("dl")
        except Exception as e:
            dl_docs = []
            retrieval_errors.append(f"DL retrieval error: {e}")

    def fmt_docs(label: str, docs: List[Dict[str, Any]]) -> str:
        parts = []
        for i, d in enumerate(docs, start=1):
            txt = d.get("text", "") or ""
            if len(txt) > 2200:
                txt = txt[:2200] + "\n...[trimmed]..."
            parts.append(f"[{label}{i}] (File: {d.get('file')}, {d.get('source')})\n{txt}")
        return "\n\n---\n\n".join(parts)

    context_parts = []
    if nlp_docs:
        context_parts.append(fmt_docs("N", nlp_docs))
    if dl_docs:
        context_parts.append(fmt_docs("D", dl_docs))
    full_context = "\n\n==========\n\n".join(context_parts).strip()
    has_context = bool(full_context)

    sources: List[str] = []
    for i, d in enumerate(nlp_docs, start=1):
        sources.append(f"[N{i}] {d.get('file')} – {d.get('source')} (NLP)")
    for i, d in enumerate(dl_docs, start=1):
        sources.append(f"[D{i}] {d.get('file')} – {d.get('source')} (DL)")

    format_rule = ""
    if mode == "explain_and_quiz":
        format_rule = (
            "Return EXACTLY this structure and ensure AT LEAST 6 questions:\n"
            "Explanation:\nDefinition:\n...\nKey concepts:\n...\nHow it works:\n...\n"
            "Examples:\n...\nApplications:\n...\nCommon pitfalls:\n...\n\n"
            "Quiz:\nQ1) ... Answer: <letter>\n... up to at least Q6\n"
        )
    elif mode == "quiz":
        format_rule = (
            "Return EXACTLY this structure and ensure AT LEAST 6 questions:\n"
            "Quiz:\nQ1) ... Answer: <letter>\n... up to at least Q6\n"
        )

    if has_context:
        system_prompt = (
            "You are the coordinator of a university-level tutoring system.\n"
            "Use ONLY the provided context. If insufficient, state what is missing.\n"
            "Do NOT be brief; be detailed and meaningful.\n"
            "If a quiz is requested, generate 6–8 questions.\n"
            f"{format_rule}"
        )
        user_prompt = f"""
Student question:
{message}{mem_block}

Mode: {mode}

Context:
{full_context}
"""
    else:
        system_prompt = (
            "You are a helpful university-level tutor.\n"
            "Answer using your general knowledge.\n"
            "Do NOT be brief; be detailed and meaningful.\n"
            "If a quiz is requested, generate 6–8 questions.\n"
            f"{format_rule}"
        )
        user_prompt = f"""
Student question:
{message}{mem_block}

Mode: {mode}
"""

    async def event_stream():
        thinking = {
            "mode": mode,
            "target_domain": target_domain,
            "nlp_retrieved": len(nlp_docs),
            "dl_retrieved": len(dl_docs),
            "memories_recalled": len(mems),
            "model_used": chat.get("model", LLM_MODEL_NAME),
            "course": chat.get("course", "course_default"),
            "model_bucket": chat.get("model_bucket"),
            "use_hybrid": bool(use_hybrid),
            "hybrid_alpha": float(alpha_imp),
            "retrieval_k": int(k_imp),
            "explanation": "",
        }

        yield sse("meta", {"chat_id": chat["chat_id"], "thinking": thinking})

        if retrieval_errors:
            yield sse("status", {"stage": "retrieval_warning", "messages": retrieval_errors})
        else:
            yield sse("status", {"stage": "retrieval_done"})

        assistant_parts: List[str] = []
        try:
            for delta in call_llm_stream(
                [{"role": "system", "content": system_prompt},
                 {"role": "user", "content": user_prompt}],
                model_name=chat.get("model", LLM_MODEL_NAME),
            ):
                assistant_parts.append(delta)
                yield sse("token", {"delta": delta})
                await asyncio.sleep(0)
        except Exception as e:
            yield sse("error", {"error": str(e)})
            return

        assistant_text = "".join(assistant_parts).strip()

        if has_context and sources:
            assistant_text = assistant_text + "\n\nSources used:\n" + "\n".join(sources)

        # Save chat + update summary
        chat["messages"].append({"role": "assistant", "content": assistant_text})
        maybe_update_summary(chat)
        save_chat(chat)

        # lightweight reflection (same reflection_agent logic but direct)
        try:
            _ = reflection_agent({
                "messages": chat["messages"],
                "mode": mode,
                "target_domain": target_domain,
                "nlp_docs": nlp_docs,
                "dl_docs": dl_docs,
                "nlp_answer": None,
                "dl_answer": None,
                "model": chat.get("model", LLM_MODEL_NAME),
                "course": chat.get("course", "course_default"),
                "model_bucket": chat.get("model_bucket"),
                "use_hybrid": bool(use_hybrid),
                "hybrid_alpha": float(alpha_imp),
                "chat_id": chat["chat_id"],
                "retrieval_query": rq,
                "memories": mems,
                "improvements": imp,
            })
        except Exception:
            pass

        yield sse("done", {
            "chat_id": chat["chat_id"],
            "reply": assistant_text,
            "history": chat["messages"],
            "thinking": thinking,
            "model": chat.get("model", LLM_MODEL_NAME),
            "domain_default": chat.get("domain_default", "both"),
            "course": chat.get("course", "course_default"),
            "model_bucket": chat.get("model_bucket"),
            "summary": chat.get("summary", ""),
        })

    return StreamingResponse(event_stream(), media_type="text/event-stream")

# ------------------ Upload ---------------------------------------------------

@app.get("/api/index/info")
async def index_info():
    try:
        return JSONResponse({"ok": True, "info": r.ft(INDEX_NAME).info()})
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)})

@app.get("/api/debug/doc_count")
async def debug_doc_count():
    try:
        n = 0
        for _ in r.scan_iter(match="doc:*", count=1000):
            n += 1
        return JSONResponse({"doc_keys": n})
    except Exception as e:
        return JSONResponse({"error": str(e)})

@app.post("/api/upload")
async def upload_files(
    files: List[UploadFile] = File(...),
    domain: str = Form("nlp"),
    course: str = Form("course_default"),
    model_bucket: str = Form(""),
    replace: bool = Form(True),
):
    domain = domain.lower()
    if domain not in ("nlp", "dl"):
        domain = "nlp"

    course = course.strip() or "course_default"
    model_bucket = (model_bucket or "").strip()

    results = []
    for f in files:
        file_name = f.filename
        ext = os.path.splitext(file_name)[1].lower()
        if ext not in (".pptx", ".pdf", ".docx"):
            results.append({"file": file_name, "status": "unsupported"})
            continue

        save_path = os.path.join(UPLOAD_DIR, file_name)
        with open(save_path, "wb") as out:
            out.write(await f.read())

        try:
            replaced = 0
            if replace:
                replaced = delete_chunks_for_file(file_name, domain, course, model_bucket)

            chunks = ingest_file(save_path, file_name, domain, course, model_bucket or "")

            results.append({
                "file": file_name,
                "status": "ok",
                "chunks": chunks,
                "domain": domain,
                "course": course,
                "model_bucket": model_bucket or "",
                "replaced_old_chunks": replaced,
            })
        except Exception as e:
            results.append({"file": file_name, "status": "error", "error": str(e)})

    print("UPLOAD RESULTS:", json.dumps(results, indent=2, ensure_ascii=False))
    return JSONResponse({"results": results})

# ------------------ Files ----------------------------------------------------

@app.get("/api/debug/redis")
async def debug_redis():
    try:
        pong = r.ping()
        info = r.info()
        raw_modules = r.execute_command("MODULE", "LIST")

        # with decode_responses=True, modules are already strings
        modules = []
        for m in raw_modules:
            md = {}
            for i in range(0, len(m), 2):
                md[str(m[i])] = m[i + 1]
            modules.append(md)

        return JSONResponse({
            "ping": bool(pong),
            "redis_version": info.get("redis_version"),
            "modules": modules,
            "index": INDEX_NAME,
            "memory_index": MEMORY_INDEX,
        })
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

@app.get("/api/debug/index")
async def debug_index():
    try:
        return JSONResponse({"ok": True, "info": r.ft(INDEX_NAME).info()})
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)

@app.get("/api/debug/memory_index")
async def debug_memory_index():
    try:
        return JSONResponse({"ok": True, "info": r.ft(MEMORY_INDEX).info()})
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)

@app.get("/api/files")
async def list_files():
    try:
        res = r.ft(INDEX_NAME).search(
            Query("*")
            .return_fields("file", "domain", "course", "model_bucket")
            .paging(0, 5000)
            .dialect(2)
        )
    except Exception:
        return JSONResponse({"files": []})

    counts: Dict[str, Dict[str, Any]] = {}
    for doc in res.docs:
        fname = getattr(doc, "file", None)
        dom = getattr(doc, "domain", "unknown")
        course = getattr(doc, "course", "course_default")
        mb = getattr(doc, "model_bucket", "")
        if fname:
            k = f"{fname}::{dom}::{course}::{mb}"
            if k not in counts:
                counts[k] = {"file": fname, "domain": dom, "course": course, "model_bucket": mb, "chunks": 0}
            counts[k]["chunks"] += 1

    return JSONResponse({"files": list(counts.values())})

@app.delete("/api/files/{file_name}")
async def delete_file(
    file_name: str,
    domain: str = "nlp",
    course: str = "course_default",
    model_bucket: str = "",
):
    domain = domain.lower()
    if domain not in ("nlp", "dl"):
        domain = "nlp"
    course = course.strip() or "course_default"
    model_bucket = (model_bucket or "").strip()

    deleted = delete_chunks_for_file(file_name, domain, course, model_bucket)

    path = os.path.join(UPLOAD_DIR, file_name)
    if os.path.exists(path):
        try:
            os.remove(path)
        except Exception:
            pass

    return JSONResponse({
        "file": file_name,
        "domain": domain,
        "course": course,
        "model_bucket": model_bucket,
        "deleted": deleted
    })
