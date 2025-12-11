# app.py
import os
import uuid
from typing import List, TypedDict, Literal, Dict, Any, Optional

import numpy as np
import redis
import ollama

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse

from redis.commands.search.query import Query
from langgraph.graph import StateGraph, END

# ---- Config -----------------------------------------------------------------

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
INDEX_NAME = "idx:nlp_slides"

LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "llama3")
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "nomic-embed-text")

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

r = redis.from_url(REDIS_URL)

# ---- Embedding & Redis helpers ---------------------------------------------

def embed(text: str) -> np.ndarray:
    resp = ollama.embeddings(model=EMBED_MODEL_NAME, prompt=text)
    return np.array(resp["embedding"], dtype="float32")


def create_index_if_needed(dim: int):
    from redis.commands.search.field import TextField, VectorField
    from redis.commands.search.indexDefinition import IndexDefinition, IndexType

    try:
        r.ft(INDEX_NAME).info()
        return
    except Exception:
        pass

    schema = [
        TextField("text"),
        TextField("file"),
        TextField("source"),   # slide/page/paragraph
        TextField("domain"),   # "nlp" or "dl"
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
    definition = IndexDefinition(prefix=["doc:"], index_type=IndexType.HASH)
    r.ft(INDEX_NAME).create_index(schema, definition=definition)
    print("Created Redis index", INDEX_NAME)


def save_chunk_to_redis(text: str, file_name: str, source_label: str, domain: str):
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
            "embedding": vec.astype("float32").tobytes(),
        },
    )


def retrieve_from_redis(query: str, domain: str, k: int = 5) -> List[Dict[str, Any]]:
    """Vector search over chunks in Redis, filtered by domain."""
    qvec = embed(query).astype("float32").tobytes()
    base = f"@domain:{{{domain}}}=>[KNN {k} @embedding $vec AS score]"
    q = (
        Query(base)
        .sort_by("score")
        .return_fields("text", "file", "source", "domain", "score")
        .dialect(2)
    )
    res = r.ft(INDEX_NAME).search(q, query_params={"vec": qvec})

    docs: List[Dict[str, Any]] = []
    for doc in res.docs:
        docs.append(
            {
                "id": doc.id,
                "text": getattr(doc, "text", ""),
                "file": getattr(doc, "file", "unknown"),
                "source": getattr(doc, "source", "?"),
                "domain": getattr(doc, "domain", domain),
            }
        )
    return docs

# ---- File text extraction ---------------------------------------------------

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
        text = page.extract_text() or ""
        text = text.strip()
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
    elif ext in (".docx",):
        yield from extract_from_docx(path, file_name)
    else:
        raise ValueError(f"Unsupported file type: {ext}")


def ingest_file(path: str, file_name: str, domain: str):
    """Extract text from file and store chunks in Redis under given domain."""
    count = 0
    for text, source_label in extract_text_chunks(path, file_name):
        save_chunk_to_redis(text, file_name, source_label, domain)
        count += 1
    return count

# ---- Optional: fine-tuning hook --------------------------------------------

def trigger_finetune():
    print("Finetune triggered (placeholder).")


# ---- LLM call ---------------------------------------------------------------

def call_llm(messages: List[dict]) -> str:
    resp = ollama.chat(
        model=LLM_MODEL_NAME,
        messages=messages,
    )
    return resp["message"]["content"]

# ---- LangGraph state & agents ----------------------------------------------

Mode = Literal["explain", "summarize", "quiz"]
DomainChoice = Literal["nlp", "dl", "both"]

class ChatState(TypedDict):
    messages: List[dict]
    mode: Optional[Mode]
    target_domain: Optional[DomainChoice]
    nlp_docs: List[Dict[str, Any]]
    dl_docs: List[Dict[str, Any]]
    nlp_answer: Optional[str]
    dl_answer: Optional[str]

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
    # mixed signals -> both agents collaborate
    return "both"

# RouterAgent: decide mode + which dataset(s)
def router_agent(state: ChatState) -> ChatState:
    last = state["messages"][-1]["content"]
    l = last.lower()

    if any(word in l for word in ["quiz", "test me", "questions"]):
        mode: Mode = "quiz"
    elif "summary" in l or "summarize" in l:
        mode = "summarize"
    else:
        mode = "explain"

    state["mode"] = mode
    state["target_domain"] = guess_domain(last)
    return state

# NLP search agent (uses NLP dataset)
def nlp_search_agent(state: ChatState) -> ChatState:
    if state.get("target_domain") in ("nlp", "both"):
        query = state["messages"][-1]["content"]
        try:
            docs = retrieve_from_redis(query, domain="nlp", k=5)
        except Exception as e:
            docs = [{"id": "none", "text": f"(NLP search error: {e})", "file": "unknown", "source": "?", "domain": "nlp"}]
        state["nlp_docs"] = docs
    else:
        state["nlp_docs"] = []
    return state

# DL search agent (uses DL dataset)
def dl_search_agent(state: ChatState) -> ChatState:
    if state.get("target_domain") in ("dl", "both"):
        query = state["messages"][-1]["content"]
        try:
            docs = retrieve_from_redis(query, domain="dl", k=5)
        except Exception as e:
            docs = [{"id": "none", "text": f"(DL search error: {e})", "file": "unknown", "source": "?", "domain": "dl"}]
        state["dl_docs"] = docs
    else:
        state["dl_docs"] = []
    return state

# NLP responder generates an answer from NLP docs (not yet shown to the user)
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
    if mode == "quiz":
        task = "Create 2-3 MCQ questions (A,B,C) about this topic from an NLP perspective only."
    elif mode == "summarize":
        task = "Give a short summary from an NLP perspective only."
    else:
        task = "Explain step-by-step from an NLP perspective only."

    system_prompt = (
        "You are the NLP domain agent in a multi-agent system. "
        "You ONLY use the provided NLP context. "
        "You do NOT talk about computer vision unless it is explicitly described in the NLP context."
    )
    user_prompt = f"""
Student question:
{user_question}

Task: {task}

NLP context:
{context}
"""

    answer = call_llm([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ])

    state["nlp_answer"] = answer
    return state

# DL responder generates answer from DL docs (not yet shown to the user)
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
    if mode == "quiz":
        task = "Create 2-3 MCQ questions (A,B,C) about this topic from a Deep Learning / Computer Vision perspective only."
    elif mode == "summarize":
        task = "Give a short summary from a Deep Learning / Computer Vision perspective only."
    else:
        task = "Explain step-by-step from a Deep Learning / Computer Vision perspective only."

    system_prompt = (
        "You are the Deep Learning / Computer Vision domain agent in a multi-agent system. "
        "You ONLY use the provided DL/CV context. "
        "You do NOT talk about NLP unless it is explicitly described in the context."
    )
    user_prompt = f"""
Student question:
{user_question}

Task: {task}

DL / CV context:
{context}
"""

    answer = call_llm([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ])

    state["dl_answer"] = answer
    return state

# CoordinatorAgent merges both answers (agents "talk to each other")
def coordinator_agent(state: ChatState) -> ChatState:
    user_question = state["messages"][-1]["content"]
    nlp_answer = state.get("nlp_answer")
    dl_answer = state.get("dl_answer")
    mode = state.get("mode") or "explain"

    # if only one domain answered, just forward it
    if nlp_answer and not dl_answer:
        final = nlp_answer
    elif dl_answer and not nlp_answer:
        final = dl_answer
    else:
        # both answered or neither (then both None)
        system_prompt = (
            "You are the coordinator in a multi-agent system with two experts: "
            "NLP_Agent (for Natural Language Processing) and DL_Agent (for Deep Learning / Computer Vision).\n"
            "You receive their separate answers and must:\n"
            "1) Compare them\n"
            "2) Resolve overlaps or contradictions\n"
            "3) Produce a single, clear answer for the student.\n"
            "If both agents cover different aspects, combine them. If they disagree, explain briefly and choose the better explanation.\n"
        )
        user_prompt = f"""
Student question:
{user_question}

Mode: {mode}

NLP_Agent answer:
{nlp_answer or "(no answer)"}

DL_Agent answer:
{dl_answer or "(no answer)"}

Now produce ONE final answer for the student, referencing NLP vs DL perspectives when useful.
"""
        final = call_llm([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ])

    # Build explicit sources footer
    sources = []
    for i, d in enumerate(state.get("nlp_docs", []), start=1):
        sources.append(f"[N{i}] {d.get('file')} – {d.get('source')} (NLP)")
    for i, d in enumerate(state.get("dl_docs", []), start=1):
        sources.append(f"[D{i}] {d.get('file')} – {d.get('source')} (DL)")

    if sources:
        final = final + "\n\nSources used:\n" + "\n".join(sources)

    state["messages"].append({"role": "assistant", "content": final})
    return state

# ---- Build graph -----------------------------------------------------------

graph = StateGraph(ChatState)
graph.add_node("RouterAgent", router_agent)
graph.add_node("NLP_SearchAgent", nlp_search_agent)
graph.add_node("DL_SearchAgent", dl_search_agent)
graph.add_node("NLP_ResponderAgent", nlp_responder_agent)
graph.add_node("DL_ResponderAgent", dl_responder_agent)
graph.add_node("CoordinatorAgent", coordinator_agent)

graph.set_entry_point("RouterAgent")
graph.add_edge("RouterAgent", "NLP_SearchAgent")
graph.add_edge("NLP_SearchAgent", "DL_SearchAgent")
graph.add_edge("DL_SearchAgent", "NLP_ResponderAgent")
graph.add_edge("NLP_ResponderAgent", "DL_ResponderAgent")
graph.add_edge("DL_ResponderAgent", "CoordinatorAgent")
graph.add_edge("CoordinatorAgent", END)

app_graph = graph.compile()

# ---- FastAPI app ------------------------------------------------------------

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

@app.post("/api/chat")
async def chat_endpoint(message: str = Form(...), history: str = Form("[]")):
    import json
    try:
        hist: List[dict] = json.loads(history)
    except Exception:
        hist = []

    state: ChatState = {
        "messages": hist + [{"role": "user", "content": message}],
        "mode": None,
        "target_domain": None,
        "nlp_docs": [],
        "dl_docs": [],
        "nlp_answer": None,
        "dl_answer": None,
    }

    final_state = app_graph.invoke(state)
    messages = final_state["messages"]
    reply = messages[-1]["content"]

    mode = final_state.get("mode", None)
    target_domain = final_state.get("target_domain", None)
    nlp_docs = final_state.get("nlp_docs", [])
    dl_docs = final_state.get("dl_docs", [])

    lines = []
    lines.append(f"RouterAgent ➜ mode = {mode or 'unknown'}, domain = {target_domain or 'unknown'}")

    lines.append(f"NLP_SearchAgent ➜ retrieved {len(nlp_docs)} chunks.")
    if nlp_docs:
        lines.append("Top NLP sources:")
        for i, d in enumerate(nlp_docs[:3], start=1):
            snippet = d.get("text", "").replace("\n", " ")
            if len(snippet) > 120:
                snippet = snippet[:117] + "..."
            lines.append(f"  [N{i}] {d.get('file', 'unknown')} – {d.get('source', '?')}")
            lines.append(f"      \"{snippet}\"")

    lines.append("")
    lines.append(f"DL_SearchAgent ➜ retrieved {len(dl_docs)} chunks.")
    if dl_docs:
        lines.append("Top DL sources:")
        for i, d in enumerate(dl_docs[:3], start=1):
            snippet = d.get("text", "").replace("\n", " ")
            if len(snippet) > 120:
                snippet = snippet[:117] + "..."
            lines.append(f"  [D{i}] {d.get('file', 'unknown')} – {d.get('source', '?')}")
            lines.append(f"      \"{snippet}\"")

    lines.append("")
    lines.append("CoordinatorAgent ➜ merged NLP and DL answers into a single response.")

    thinking = {
        "mode": mode,
        "target_domain": target_domain,
        "nlp_retrieved": len(nlp_docs),
        "dl_retrieved": len(dl_docs),
        "explanation": "\n".join(lines),
    }

    return JSONResponse({"reply": reply, "history": messages, "thinking": thinking})

@app.post("/api/upload")
async def upload_files(
    files: List[UploadFile] = File(...),
    domain: str = Form("nlp"),
    finetune: bool = Form(False),
):
    """Upload PPTX/PDF/DOCX files, ingest into Redis under chosen domain."""
    domain = domain.lower()
    if domain not in ("nlp", "dl"):
        domain = "nlp"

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
            chunks = ingest_file(save_path, file_name, domain)
            results.append({"file": file_name, "status": "ok", "chunks": chunks, "domain": domain})
        except Exception as e:
            results.append({"file": file_name, "status": "error", "error": str(e)})

    finetune_status = None
    if finetune:
        trigger_finetune()
        finetune_status = "done"

    return JSONResponse({"results": results, "finetune_status": finetune_status})

@app.get("/api/files")
async def list_files():
    """Return distinct files stored in the Redis index with chunk counts and domain."""
    try:
        res = r.ft(INDEX_NAME).search(Query("*").return_fields("file", "domain").paging(0, 1000))
    except Exception:
        return JSONResponse({"files": []})

    counts: Dict[str, Dict[str, Any]] = {}
    for doc in res.docs:
        fname = getattr(doc, "file", None)
        domain = getattr(doc, "domain", "unknown")
        if fname:
            if fname not in counts:
                counts[fname] = {"chunks": 0, "domain": domain}
            counts[fname]["chunks"] += 1

    files = [{"file": f, "chunks": d["chunks"], "domain": d["domain"]} for f, d in counts.items()]
    return JSONResponse({"files": files})

@app.delete("/api/files/{file_name}")
async def delete_file(file_name: str):
    """Delete all Redis docs and local uploaded file for the given file name."""
    try:
        q = Query(f'@file:{{{file_name}}}').return_fields().paging(0, 10000)
        res = r.ft(INDEX_NAME).search(q)
    except Exception as e:
        return JSONResponse({"file": file_name, "deleted": 0, "error": str(e)})

    deleted = 0
    for doc in res.docs:
        r.delete(doc.id)
        deleted += 1

    path = os.path.join(UPLOAD_DIR, file_name)
    if os.path.exists(path):
        os.remove(path)

    return JSONResponse({"file": file_name, "deleted": deleted})
