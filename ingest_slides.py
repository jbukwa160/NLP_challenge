# -------------------- Windows & CrewAI setup MUST come first --------------------
import os
import signal

# Hard-disable CrewAI noise
os.environ["CREWAI_TELEMETRY_DISABLED"] = "true"
os.environ["CREWAI_TRACING_ENABLED"] = "false"

# Configure Ollama for OpenAI-compatible calls (some CrewAI internals rely on these)
os.environ["OPENAI_API_BASE"] = os.getenv("OPENAI_API_BASE", "http://localhost:11434/v1")
os.environ["OPENAI_MODEL_NAME"] = os.getenv("OPENAI_MODEL_NAME", "llama3")
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY", "ollama")  # dummy key

# Windows: patch missing unix signals used by crewai
_missing_signals = ["SIGHUP", "SIGTSTP", "SIGQUIT", "SIGUSR1", "SIGUSR2", "SIGCONT"]
for _name in _missing_signals:
    if not hasattr(signal, _name):
        setattr(signal, _name, signal.SIGINT)

# -------------------- Standard imports -----------------------------------------
import uuid
import json
from typing import List, Literal, Dict, Any

import numpy as np
import redis
import ollama

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse

from redis.commands.search.query import Query

# CrewAI imports (after patch)
from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import tool

# -------------------- Config ---------------------------------------------------
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
INDEX_NAME = os.getenv("INDEX_NAME", "idx:nlp_slides")

# Ollama
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
CREW_LLM_MODEL = os.getenv("CREW_LLM_MODEL", "ollama/llama3")

# Embeddings model
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "nomic-embed-text")

UPLOAD_DIR = os.getenv("UPLOAD_DIR", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

r = redis.from_url(REDIS_URL)

crew_llm = LLM(
    model=CREW_LLM_MODEL,
    base_url=OLLAMA_BASE_URL,
)

# -------------------- Embedding & Redis helpers --------------------------------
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
        TextField("source"),   # slide/page/paragraph label
        TextField("domain"),   # "nlp" or "dl"
        VectorField(
            "embedding",
            "HNSW",
            {"TYPE": "FLOAT32", "DIM": dim, "DISTANCE_METRIC": "COSINE"},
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


# -------------------- File extraction (PPTX / PDF / DOCX) -----------------------
from pptx import Presentation
import docx
from PyPDF2 import PdfReader


def extract_from_pptx(path: str):
    prs = Presentation(path)
    for i, slide in enumerate(prs.slides):
        texts = []
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text:
                texts.append(shape.text)
        text = "\n".join(texts).strip()
        if text:
            yield text, f"slide {i}"


def extract_from_pdf(path: str):
    reader = PdfReader(path)
    for i, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if text:
            yield text, f"page {i+1}"


def extract_from_docx(path: str):
    d = docx.Document(path)
    for i, para in enumerate(d.paragraphs):
        text = (para.text or "").strip()
        if text:
            yield text, f"paragraph {i+1}"


def extract_text_chunks(path: str):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pptx":
        yield from extract_from_pptx(path)
    elif ext == ".pdf":
        yield from extract_from_pdf(path)
    elif ext == ".docx":
        yield from extract_from_docx(path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")


def ingest_file(path: str, file_name: str, domain: str) -> int:
    count = 0
    for text, source_label in extract_text_chunks(path):
        save_chunk_to_redis(text, file_name, source_label, domain)
        count += 1
    return count


# -------------------- Optional fine-tune hook -----------------------------------
def trigger_finetune():
    # Placeholder: your LoRA training pipeline would go here
    print("Finetune triggered (placeholder).")


# -------------------- Mode/domain routing ---------------------------------------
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
    nlp_keywords = ["token", "sequence", "nlp", "language", "embedding", "rnn", "lstm", "transformer", "bert", "attention"]
    dl_keywords = ["cnn", "vision", "image", "object detection", "resnet", "yolo", "deep learning", "convolution"]

    nlp_score = sum(1 for w in nlp_keywords if w in t)
    dl_score = sum(1 for w in dl_keywords if w in t)

    if nlp_score > 0 and dl_score == 0:
        return "nlp"
    if dl_score > 0 and nlp_score == 0:
        return "dl"
    if nlp_score == 0 and dl_score == 0:
        return "both"
    return "both"


# -------------------- Tools (MCP-style: document retriever) ----------------------
@tool("NLP RAG search")
def nlp_rag_search_tool(question: str) -> str:
    docs = retrieve_from_redis(question, domain="nlp", k=5)
    if not docs:
        return "No NLP context found in the vector database."
    chunks = []
    for i, d in enumerate(docs, start=1):
        chunks.append(f"[N{i}] (File: {d['file']}, {d['source']})\n{d['text']}")
    return "\n\n---\n\n".join(chunks)


@tool("DL RAG search")
def dl_rag_search_tool(question: str) -> str:
    docs = retrieve_from_redis(question, domain="dl", k=5)
    if not docs:
        return "No DL/CV context found in the vector database."
    chunks = []
    for i, d in enumerate(docs, start=1):
        chunks.append(f"[D{i}] (File: {d['file']}, {d['source']})\n{d['text']}")
    return "\n\n---\n\n".join(chunks)


# -------------------- Agents -----------------------------------------------------
nlp_agent = Agent(
    role="NLP Expert",
    goal="Explain NLP concepts using only the provided NLP dataset (slides/notes).",
    backstory="You are a strict university NLP tutor. Use the NLP RAG tool and cite file + slide/page/paragraph.",
    tools=[nlp_rag_search_tool],
    llm=crew_llm,
    verbose=False,
)

dl_agent = Agent(
    role="Deep Learning Expert",
    goal="Explain DL/CV concepts using only the provided DL dataset (slides/notes).",
    backstory="You are a strict university DL/CV tutor. Use the DL RAG tool and cite file + slide/page/paragraph.",
    tools=[dl_rag_search_tool],
    llm=crew_llm,
    verbose=False,
)

coordinator_agent = Agent(
    role="Coordinator",
    goal="Merge the experts' answers into one clear student-facing response.",
    backstory="You are the team coordinator. You will be given the experts' outputs in context.",
    llm=crew_llm,
    verbose=False,
)


# -------------------- Multi-agent run (FIXED with context) -----------------------
def run_multiagent_crew(
    user_question: str,
    mode: Mode,
    domain: DomainChoice,
    conversation_history: List[dict],
) -> str:
    # short-term memory text
    history_text = ""
    for m in conversation_history[-12:]:  # keep it short
        history_text += f"{m.get('role','user')}: {m.get('content','')}\n"

    if mode == "quiz":
        nlp_task_desc = "Create 2-3 MCQ (A,B,C) + correct answer, based only on NLP material."
        dl_task_desc = "Create 2-3 MCQ (A,B,C) + correct answer, based only on DL material."
        coord_desc = "Merge both quizzes into one. Remove duplicates."
    elif mode == "summarize":
        nlp_task_desc = "Write a concise summary based only on NLP material relevant to the question."
        dl_task_desc = "Write a concise summary based only on DL material relevant to the question."
        coord_desc = "Merge both summaries into one short summary."
    else:
        nlp_task_desc = "Explain step-by-step from an NLP perspective based only on NLP material."
        dl_task_desc = "Explain step-by-step from a DL/CV perspective based only on DL material."
        coord_desc = "Merge both explanations. Highlight overlaps and differences."

    tasks: List[Task] = []
    nlp_task = None
    dl_task = None

    if domain in ("nlp", "both"):
        nlp_task = Task(
            description=(
                f"Student question:\n{user_question}\n\n"
                f"Conversation context:\n{history_text}\n\n"
                f"{nlp_task_desc}\n\n"
                "When you use info, include source citations like: (File: X, slide/page/paragraph Y)."
            ),
            expected_output="A helpful NLP answer with citations to file + source label.",
            agent=nlp_agent,
        )
        tasks.append(nlp_task)

    if domain in ("dl", "both"):
        dl_task = Task(
            description=(
                f"Student question:\n{user_question}\n\n"
                f"Conversation context:\n{history_text}\n\n"
                f"{dl_task_desc}\n\n"
                "When you use info, include source citations like: (File: X, slide/page/paragraph Y)."
            ),
            expected_output="A helpful DL/CV answer with citations to file + source label.",
            agent=dl_agent,
        )
        tasks.append(dl_task)

    context_tasks = [t for t in [nlp_task, dl_task] if t is not None]

    coordinator_task = Task(
        description=(
            "You are the CoordinatorAgent.\n\n"
            f"Student question:\n{user_question}\n\n"
            "You already have the NLP/DL experts' answers in the TASK CONTEXT. "
            "Do NOT ask the user for them. Use them directly.\n\n"
            f"{coord_desc}\n\n"
            "Return ONE final answer addressed to the student. Keep it clear and educational."
        ),
        expected_output="One merged student-facing answer.",
        agent=coordinator_agent,
        context=context_tasks,
    )
    tasks.append(coordinator_task)

    crew = Crew(
        agents=[nlp_agent, dl_agent, coordinator_agent],
        tasks=tasks,
        process=Process.sequential,
        verbose=False,
        tracing=False,
        telemetry=False,
        cache=False,
    )

    try:
        result = crew.kickoff()
        text = str(result).strip()
        return text
    except Exception as e:
        return f"Backend error while running agents: {e}"


# -------------------- FastAPI ---------------------------------------------------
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
    try:
        hist: List[dict] = json.loads(history)
        if not isinstance(hist, list):
            hist = []
    except Exception:
        hist = []

    mode: Mode = guess_mode(message)

    fd = (force_domain or "auto").lower()
    if fd in ("nlp", "dl", "both"):
        domain: DomainChoice = fd
    else:
        domain = guess_domain(message)

    # Retrieve sources for "thinking panel"
    nlp_docs: List[Dict[str, Any]] = []
    dl_docs: List[Dict[str, Any]] = []
    if domain in ("nlp", "both"):
        try:
            nlp_docs = retrieve_from_redis(message, "nlp", k=5)
        except Exception:
            nlp_docs = []
    if domain in ("dl", "both"):
        try:
            dl_docs = retrieve_from_redis(message, "dl", k=5)
        except Exception:
            dl_docs = []

    conversation_for_crew = hist + [{"role": "user", "content": message}]
    final_answer = run_multiagent_crew(message, mode, domain, conversation_for_crew).strip()

    # Fallback if Crew returns empty
    if not final_answer:
        lines = ["I couldn't generate a full answer, but here are the most relevant sources I found:"]
        for d in (nlp_docs[:3] + dl_docs[:3]):
            lines.append(f"- {d.get('file','?')} — {d.get('source','?')}")
        final_answer = "\n".join(lines)

    messages = conversation_for_crew + [{"role": "assistant", "content": final_answer}]

    # Thinking info
    tlines = []
    tlines.append(f"RouterAgent ➜ mode={mode}, domain={domain} (forced={force_domain})")
    tlines.append(f"NLP_Agent ➜ retrieved {len(nlp_docs)} chunks.")
    for i, d in enumerate(nlp_docs[:3], 1):
        snip = (d.get("text","").replace("\n"," ")[:140] + ("..." if len(d.get("text","")) > 140 else ""))
        tlines.append(f"  [N{i}] {d.get('file')} – {d.get('source')} | {snip}")
    tlines.append(f"DL_Agent ➜ retrieved {len(dl_docs)} chunks.")
    for i, d in enumerate(dl_docs[:3], 1):
        snip = (d.get("text","").replace("\n"," ")[:140] + ("..." if len(d.get("text","")) > 140 else ""))
        tlines.append(f"  [D{i}] {d.get('file')} – {d.get('source')} | {snip}")
    tlines.append("CoordinatorAgent ➜ merged agents into final response.")

    thinking = {
        "mode": mode,
        "target_domain": domain,
        "nlp_retrieved": len(nlp_docs),
        "dl_retrieved": len(dl_docs),
        "explanation": "\n".join(tlines),
    }

    return JSONResponse({"reply": final_answer, "history": messages, "thinking": thinking})


@app.post("/api/upload")
async def upload_files(
    files: List[UploadFile] = File(...),
    domain: str = Form("nlp"),
    finetune: bool = Form(False),
):
    domain = (domain or "nlp").lower()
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
    try:
        res = r.ft(INDEX_NAME).search(Query("*").return_fields("file", "domain").paging(0, 2000))
    except Exception:
        return JSONResponse({"files": []})

    counts: Dict[str, Dict[str, Any]] = {}
    for doc in res.docs:
        fname = getattr(doc, "file", None)
        dom = getattr(doc, "domain", "unknown")
        if fname:
            if fname not in counts:
                counts[fname] = {"chunks": 0, "domain": dom}
            counts[fname]["chunks"] += 1

    files = [{"file": f, "chunks": v["chunks"], "domain": v["domain"]} for f, v in counts.items()]
    return JSONResponse({"files": files})


@app.delete("/api/files/{file_name}")
async def delete_file(file_name: str):
    try:
        q = Query(f'@file:{{{file_name}}}').return_fields().paging(0, 20000)
        res = r.ft(INDEX_NAME).search(q)
    except Exception as e:
        return JSONResponse({"file": file_name, "deleted": 0, "error": str(e)})

    deleted = 0
    for doc in res.docs:
        r.delete(doc.id)
        deleted += 1

    path = os.path.join(UPLOAD_DIR, file_name)
    if os.path.exists(path):
        try:
            os.remove(path)
        except Exception:
            pass

    return JSONResponse({"file": file_name, "deleted": deleted})
