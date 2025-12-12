# -------------------- Windows & CrewAI setup MUST come first --------------------
import os
import signal

# Disable CrewAI telemetry that uses signals
os.environ["CREWAI_TELEMETRY_DISABLED"] = "true"
os.environ["CREWAI_TRACING_ENABLED"] = "false"


# Configure Ollama for CrewAI's OpenAI-compatible interface (some internals use this)
os.environ["OPENAI_API_BASE"] = "http://localhost:11434/v1"
os.environ["OPENAI_MODEL_NAME"] = "llama3"
os.environ["OPENAI_API_KEY"] = "ollama"  # dummy key, Ollama doesn't actually need one

# On Windows, some Unix signals don't exist -> define safe fallbacks
_missing_signals = ["SIGHUP", "SIGTSTP", "SIGQUIT", "SIGUSR1", "SIGUSR2", "SIGCONT"]
for _name in _missing_signals:
    if not hasattr(signal, _name):
        setattr(signal, _name, signal.SIGINT)

# -------------------- Standard imports ----------------------------------------------
import uuid
from typing import List, Literal, Dict, Any

import numpy as np
import redis
import ollama

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse

from redis.commands.search.query import Query

# -------------------- CrewAI imports (AFTER the patch!) ------------------------------
from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import tool

# ------------------------------------------------------------------------------------
# Config
# ------------------------------------------------------------------------------------

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
INDEX_NAME = "idx:nlp_slides"

# CrewAI LLM using Ollama
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
CREW_LLM_MODEL = os.getenv("CREW_LLM_MODEL", "ollama/llama3")

EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "nomic-embed-text")

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

r = redis.from_url(REDIS_URL)

# Global CrewAI LLM configuration
crew_llm = LLM(
    model=CREW_LLM_MODEL,
    base_url=OLLAMA_BASE_URL,
)

# ------------------------------------------------------------------------------------
# Embedding & Redis helpers
# ------------------------------------------------------------------------------------

def embed(text: str) -> np.ndarray:
    """Get vector embedding from Ollama."""
    resp = ollama.embeddings(model=EMBED_MODEL_NAME, prompt=text)
    return np.array(resp["embedding"], dtype="float32")


def create_index_if_needed(dim: int):
    """Create Redis vector index if it does not exist."""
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

# ------------------------------------------------------------------------------------
# File text extraction (PPTX / PDF / DOCX)
# ------------------------------------------------------------------------------------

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

# ------------------------------------------------------------------------------------
# Optional: fine-tuning hook
# ------------------------------------------------------------------------------------

def trigger_finetune():
    """Placeholder for your LoRA fine-tuning pipeline."""
    print("Finetune triggered (placeholder).")

# ------------------------------------------------------------------------------------
# Mode / domain routing logic
# ------------------------------------------------------------------------------------

Mode = Literal["explain", "summarize", "quiz"]
DomainChoice = Literal["nlp", "dl", "both"]


def guess_mode(text: str) -> Mode:
    l = text.lower()
    if any(w in l for w in ["quiz", "test me", "questions"]):
        return "quiz"
    if "summary" in l or "summarize" in l:
        return "summarize"
    return "explain"


def guess_domain(text: str) -> DomainChoice:
    t = text.lower()
    nlp_keywords = [
        "token", "sequence", "nlp", "language", "embedding",
        "rnn", "lstm", "transformer", "bert"
    ]
    dl_keywords = [
        "cnn", "vision", "image", "object detection",
        "resnet", "yolo", "deep learning", "convolution"
    ]

    nlp_score = sum(1 for w in nlp_keywords if w in t)
    dl_score = sum(1 for w in dl_keywords if w in t)

    if nlp_score > 0 and dl_score == 0:
        return "nlp"
    if dl_score > 0 and nlp_score == 0:
        return "dl"
    if nlp_score == 0 and dl_score == 0:
        return "both"
    # mixed → let both agents collaborate
    return "both"

# ------------------------------------------------------------------------------------
# CrewAI tools (RAG search for NLP / DL)
# ------------------------------------------------------------------------------------

@tool("NLP RAG search")
def nlp_rag_search_tool(question: str) -> str:
    """
    Search the NLP knowledge base (slides, notes) in Redis and
    return the most relevant context as numbered snippets.
    """
    docs = retrieve_from_redis(question, domain="nlp", k=5)
    if not docs:
        return "No NLP context found in the vector database."
    chunks = []
    for i, d in enumerate(docs, start=1):
        chunks.append(
            f"[N{i}] (File: {d.get('file')}, {d.get('source')})\n{d.get('text')}"
        )
    return "\n\n---\n\n".join(chunks)


@tool("DL RAG search")
def dl_rag_search_tool(question: str) -> str:
    """
    Search the Deep Learning / Computer Vision knowledge base in Redis and
    return the most relevant context as numbered snippets.
    """
    docs = retrieve_from_redis(question, domain="dl", k=5)
    if not docs:
        return "No DL/CV context found in the vector database."
    chunks = []
    for i, d in enumerate(docs, start=1):
        chunks.append(
            f"[D{i}] (File: {d.get('file')}, {d.get('source')})\n{d.get('text')}"
        )
    return "\n\n---\n\n".join(chunks)

# ------------------------------------------------------------------------------------
# CrewAI agents
# ------------------------------------------------------------------------------------

nlp_agent = Agent(
    role="NLP Expert",
    goal=(
        "Help the student understand NLP concepts such as tokenization, "
        "RNN, LSTM, attention, transformers, etc., using the course material."
    ),
    backstory=(
        "You are a university NLP tutor. You rely strictly on the provided "
        "course slides and notes retrieved via your RAG search tool."
    ),
    tools=[nlp_rag_search_tool],
    llm=crew_llm,
    verbose=False,
)

dl_agent = Agent(
    role="Deep Learning Expert",
    goal=(
        "Help the student understand Deep Learning and Computer Vision topics "
        "such as CNNs, image classification, and object detection using the course material."
    ),
    backstory=(
        "You are a university Deep Learning & Computer Vision tutor. You rely strictly "
        "on the provided DL course material retrieved via your RAG search tool."
    ),
    tools=[dl_rag_search_tool],
    llm=crew_llm,
    verbose=False,
)

coordinator_agent = Agent(
    role="Coordinator",
    goal=(
        "Merge and reconcile answers from the NLP Expert and DL Expert into a single, "
        "clear explanation for the student."
    ),
    backstory=(
        "You are the coordinator in a multi-agent team. You see the answers from the NLP "
        "and DL agents and produce one final explanation, resolving overlaps and contradictions."
    ),
    llm=crew_llm,
    verbose=False,
)

# ------------------------------------------------------------------------------------
# Helper to run the CrewAI pipeline for one chat turn
# ------------------------------------------------------------------------------------

def run_multiagent_crew(
    user_question: str,
    mode: Mode,
    domain: DomainChoice,
    conversation_history: List[dict],
) -> str:
    """
    Build a CrewAI crew dynamically for this question and run it.
    """
    # Short-term memory: turn history into plain text
    history_text = ""
    for m in conversation_history:
        role = m.get("role", "user")
        content = m.get("content", "")
        history_text += f"{role}: {content}\n"

    # Mode-specific task descriptions
    if mode == "quiz":
        nlp_task_desc = (
            "Use your NLP RAG search tool to retrieve relevant NLP course context and create "
            "2-3 multiple-choice questions (A,B,C) about the student's question from an NLP perspective. "
            "Include the correct answer after each question."
        )
        dl_task_desc = (
            "Use your DL RAG search tool to retrieve relevant DL/CV course context and create "
            "2-3 multiple-choice questions (A,B,C) about the student's question from a DL perspective. "
            "Include the correct answer after each question."
        )
        coordinator_desc = (
            "You will receive quiz-style answers from the NLP and DL experts. "
            "Combine them into one coherent quiz for the student, avoiding duplicates and contradictions."
        )
    elif mode == "summarize":
        nlp_task_desc = (
            "Use your NLP RAG search tool to retrieve relevant NLP course context and write a concise summary "
            "focusing only on NLP aspects related to the student's question."
        )
        dl_task_desc = (
            "Use your DL RAG search tool to retrieve relevant DL/CV course context and write a concise summary "
            "focusing only on DL/CV aspects related to the student's question."
        )
        coordinator_desc = (
            "You will receive two summaries: one from the NLP expert and one from the DL expert. "
            "Combine them into one short, clear summary for the student, noting where NLP and DL perspectives differ."
        )
    else:  # explain
        nlp_task_desc = (
            "Use your NLP RAG search tool to retrieve relevant NLP course context and explain the concept to the student "
            "step by step from an NLP perspective."
        )
        dl_task_desc = (
            "Use your DL RAG search tool to retrieve relevant DL/CV course context and explain the concept to the student "
            "step by step from a DL/CV perspective."
        )
        coordinator_desc = (
            "You will receive two explanations: one purely from NLP and one from DL/CV. "
            "Merge them into a single answer, clearly pointing out similarities, differences, and connections."
        )

    tasks: List[Task] = []

    # Domain-specific tasks
    if domain in ("nlp", "both"):
        tasks.append(
            Task(
                description=(
                    f"Student question:\n{user_question}\n\n"
                    f"Conversation so far:\n{history_text}\n\n"
                    f"{nlp_task_desc}"
                ),
                expected_output=(
                    "A clear, concise answer from the NLP perspective "
                    "based only on the provided NLP course material."
                ),
                agent=nlp_agent,
            )
        )

    if domain in ("dl", "both"):
        tasks.append(
            Task(
                description=(
                    f"Student question:\n{user_question}\n\n"
                    f"Conversation so far:\n{history_text}\n\n"
                    f"{dl_task_desc}"
                ),
                expected_output=(
                    "A clear, concise answer from the Deep Learning / Computer Vision perspective "
                    "based only on the provided DL/CV course material."
                ),
                agent=dl_agent,
            )
        )

    # Coordinator always runs at the end
    tasks.append(
        Task(
            description=(
                "You are the CoordinatorAgent.\n\n"
                f"Student question:\n{user_question}\n\n"
                "You have access to the earlier agents' answers in this run. "
                f"{coordinator_desc}\n\n"
                "Return ONE final answer directly addressed to the student."
            ),
            expected_output=(
                "A single merged answer for the student that reconciles the NLP and DL perspectives, "
                "pointing out any overlaps or differences."
            ),
            agent=coordinator_agent,
        )
    )

    crew = Crew(
        agents=[nlp_agent, dl_agent, coordinator_agent],
        tasks=tasks,
        process=Process.sequential,
        verbose=False,
        tracing=False,  # ← FULL HARD DISABLE of CrewAI tracing
        telemetry=False,  # ← Disable CrewAI cloud telemetry
        cache=False,  # ← Prevent caching edge cases interfering
    )


    result = crew.kickoff()
    return str(result)

# ------------------------------------------------------------------------------------
# FastAPI app
# ------------------------------------------------------------------------------------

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
async def chat_endpoint(
    message: str = Form(...),
    history: str = Form("[]"),
    force_domain: str = Form("auto"),
):
    """
    message: current user message
    history: JSON of previous messages [{role, content}, ...]
    force_domain: 'auto' | 'nlp' | 'dl' | 'both' (from frontend selector)
    """
    import json
    try:
        hist: List[dict] = json.loads(history)
    except Exception:
        hist = []

    # 1) Decide mode and domain (RouterAgent behavior + optional override)
    mode: Mode = guess_mode(message)

    fd = (force_domain or "auto").lower()
    if fd in ("nlp", "dl", "both"):
        domain: DomainChoice = fd  # forced by UI
    else:
        domain: DomainChoice = guess_domain(message)

    # 2) For thinking panel: run RAG search directly (not via CrewAI)
    nlp_docs: List[Dict[str, Any]] = []
    dl_docs: List[Dict[str, Any]] = []
    if domain in ("nlp", "both"):
        try:
            nlp_docs = retrieve_from_redis(message, domain="nlp", k=5)
        except Exception:
            nlp_docs = []
    if domain in ("dl", "both"):
        try:
            dl_docs = retrieve_from_redis(message, domain="dl", k=5)
        except Exception:
            dl_docs = []

    # 3) Run CrewAI multi-agent pipeline
    conversation_for_crew = hist + [{"role": "user", "content": message}]
    final_answer = run_multiagent_crew(
        user_question=message,
        mode=mode,
        domain=domain,
        conversation_history=conversation_for_crew,
    )

    # 4) Update history for client
    messages = conversation_for_crew + [{"role": "assistant", "content": final_answer}]

    # 5) Build detailed thinking text for UI
    lines = []
    lines.append(f"RouterAgent ➜ mode = {mode}, domain = {domain} (forced={force_domain})")
    lines.append(f"NLP_Agent ➜ retrieved {len(nlp_docs)} chunks from NLP dataset.")
    if nlp_docs:
        lines.append("Top NLP sources:")
        for i, d in enumerate(nlp_docs[:3], start=1):
            snippet = d.get("text", "").replace("\n", " ")
            if len(snippet) > 120:
                snippet = snippet[:117] + "..."
            lines.append(f"  [N{i}] {d.get('file', 'unknown')} – {d.get('source', '?')}")
            lines.append(f"      \"{snippet}\"")

    lines.append("")
    lines.append(f"DL_Agent ➜ retrieved {len(dl_docs)} chunks from DL dataset.")
    if dl_docs:
        lines.append("Top DL sources:")
        for i, d in enumerate(dl_docs[:3], start=1):
            snippet = d.get("text", "").replace("\n", " ")
            if len(snippet) > 120:
                snippet = snippet[:117] + "..."
            lines.append(f"  [D{i}] {d.get('file', 'unknown')} – {d.get('source', '?')}")
            lines.append(f"      \"{snippet}\"")

    lines.append("")
    lines.append("CoordinatorAgent ➜ merged agents' answers into the final response.")

    thinking = {
        "mode": mode,
        "target_domain": domain,
        "nlp_retrieved": len(nlp_docs),
        "dl_retrieved": len(dl_docs),
        "explanation": "\n".join(lines),
    }

    return JSONResponse({"reply": final_answer, "history": messages, "thinking": thinking})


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
            results.append(
                {"file": file_name, "status": "ok", "chunks": chunks, "domain": domain}
            )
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
        res = r.ft(INDEX_NAME).search(
            Query("*").return_fields("file", "domain").paging(0, 1000)
        )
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

    files = [
        {"file": f, "chunks": d["chunks"], "domain": d["domain"]}
        for f, d in counts.items()
    ]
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
