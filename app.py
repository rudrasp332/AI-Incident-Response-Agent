
import os
import re
import inspect
from pathlib import Path
from collections import Counter
from src.memory_monitor import get_memory_usage

import streamlit as st
import psutil

from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader
from google import genai

from src.vector_store import (
    initialize_database,
    save_embeddings,
    get_all_vectors,
    hybrid_search,
)

from src.rag_pipeline import generate_rag_answer
from src.agent_runner import run_incident_agent
from src.incident_graph import build_incident_graph
from src.incident_workflow import build_conditional_workflow
from src.evaluation import evaluate_retrieval


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="AI Incident Response Assistant",
    page_icon="🛠️",
    layout="wide"
)

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSION = 768

KNOWLEDGE_BASE_DIR = Path("knowledge_base")
KNOWLEDGE_BASE_DIR.mkdir(exist_ok=True)

DATABASE_DIR = Path("database")
DATABASE_DIR.mkdir(exist_ok=True)


# ==========================================================
# 2. API CLIENTS
# ==========================================================

@st.cache_resource
def create_groq_client(api_key):
    if not api_key:
        return None

    return Groq(api_key=api_key)


@st.cache_resource
def create_gemini_client(api_key):
    if not api_key:
        return None

    return genai.Client(api_key=api_key)


groq_client = create_groq_client(GROQ_API_KEY)
gemini_client = create_gemini_client(GEMINI_API_KEY)


# ==========================================================
# 3. DATABASE INITIALIZATION
# ==========================================================

database_error = None

try:
    initialize_database()
except Exception as error:
    database_error = str(error)


# ==========================================================
# 4. SESSION STATE
# ==========================================================

DEFAULT_STATE = {
    "logs": [],
    "log_analysis": {},
    "incidents": [],
    "documents": [],
    "chunks": [],
    "embedded_chunks": [],
    "last_hybrid_results": [],
    "last_hybrid_query": "",
}

for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==========================================================
# 5. LOG PROCESSING
# ==========================================================

def parse_log_line(line):

    pattern = (
        r"^\s*"
        r"(?:(\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2})\s+)?"
        r"(DEBUG|INFO|WARNING|WARN|ERROR|CRITICAL|FATAL)"
        r"\s*[:\-]?\s*(.*)$"
    )

    match = re.search(pattern, line, re.IGNORECASE)

    if not match:
        return {
            "timestamp": None,
            "level": "UNKNOWN",
            "message": line.strip()
        }

    timestamp, level, message = match.groups()

    level = level.upper()

    if level == "WARN":
        level = "WARNING"

    if level == "FATAL":
        level = "CRITICAL"

    return {
        "timestamp": timestamp,
        "level": level,
        "message": message.strip()
    }


def analyze_logs(log_lines):

    counts = Counter()
    incidents = []

    for line in log_lines:

        parsed = parse_log_line(line)
        level = parsed["level"]

        counts[level] += 1

        if level in ["ERROR", "CRITICAL"]:

            incidents.append({
                "severity": level,
                "message": parsed["message"],
                "timestamp": parsed["timestamp"]
            })

    analysis = {
        "total_lines": len(log_lines),
        "DEBUG": counts["DEBUG"],
        "INFO": counts["INFO"],
        "WARNING": counts["WARNING"],
        "ERROR": counts["ERROR"],
        "CRITICAL": counts["CRITICAL"],
        "UNKNOWN": counts["UNKNOWN"]
    }

    return analysis, incidents


# ==========================================================
# 6. KNOWLEDGE BASE LOADING
# ==========================================================

def load_knowledge_base():

    documents = []

    for file_path in KNOWLEDGE_BASE_DIR.iterdir():

        if not file_path.is_file():
            continue

        extension = file_path.suffix.lower()

        try:

            if extension in [".txt", ".md"]:

                content = file_path.read_text(
                    encoding="utf-8",
                    errors="replace"
                )

            elif extension == ".pdf":

                reader = PdfReader(str(file_path))

                content = "\n".join(
                    page.extract_text() or ""
                    for page in reader.pages
                )

            else:
                continue

            if content.strip():

                documents.append({
                    "source": file_path.name,
                    "content": content
                })

        except Exception as error:
            st.warning(
                f"Could not load {file_path.name}: {error}"
            )

    return documents


# ==========================================================
# 7. TEXT CHUNKING
# ==========================================================

def chunk_text(text, chunk_size=500, overlap=100):

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be smaller than chunk size."
        )

    chunks = []
    start = 0

    while start < len(text):

        end = start + chunk_size
        content = text[start:end].strip()

        if content:
            chunks.append(content)

        if end >= len(text):
            break

        start = end - overlap

    return chunks


def create_document_chunks(
    documents,
    chunk_size=500,
    overlap=100
):

    all_chunks = []

    for document in documents:

        text_chunks = chunk_text(
            document["content"],
            chunk_size,
            overlap
        )

        for index, content in enumerate(
            text_chunks,
            start=1
        ):

            all_chunks.append({
                "chunk_id": index,
                "source": document["source"],
                "content": content
            })

    return all_chunks


# ==========================================================
# 8. GEMINI EMBEDDINGS
# ==========================================================

def generate_embedding(text, task_type):

    if gemini_client is None:
        raise ValueError("Gemini API key is missing.")

    response = gemini_client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
        config={
            "task_type": task_type,
            "output_dimensionality": EMBEDDING_DIMENSION
        }
    )

    return response.embeddings[0].values


def generate_document_embeddings(chunks):

    embedded_chunks = []

    for chunk in chunks:

        vector = generate_embedding(
            chunk["content"],
            "RETRIEVAL_DOCUMENT"
        )

        embedded_chunks.append({
            "chunk_id": chunk["chunk_id"],
            "source": chunk["source"],
            "content": chunk["content"],
            "embedding": vector
        })

    return embedded_chunks


def generate_query_embedding(question):

    return generate_embedding(
        question,
        "RETRIEVAL_QUERY"
    )


# ==========================================================
# 9. AGENT RUNNER ADAPTER
# ==========================================================

def call_agent_runner(question):

    signature = inspect.signature(run_incident_agent)

    available_values = {
        "question": question,
        "logs": st.session_state["logs"],
        "log_lines": st.session_state["logs"],
        "log_analysis": st.session_state["log_analysis"],
        "incidents": st.session_state["incidents"],
        "client": groq_client,
        "groq_client": groq_client,
        "model": GROQ_MODEL,
        "query_embedding_function": generate_query_embedding,
    }

    kwargs = {}

    for name, parameter in signature.parameters.items():

        if name in available_values:
            kwargs[name] = available_values[name]

        elif (
            parameter.default is inspect.Parameter.empty
            and parameter.kind not in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD
            )
        ):

            raise TypeError(
                f"Unsupported required agent parameter: {name}"
            )

    return run_incident_agent(**kwargs)


# ==========================================================
# 10. HEADER AND STATUS
# ==========================================================

st.title("🛠️ AI Incident Response Assistant")

st.write(
    "An AI-powered system for log analysis, "
    "troubleshooting knowledge retrieval and incident response."
)

col1, col2, col3 = st.columns(3)

memory_mb = (
    psutil.Process(os.getpid()).memory_info().rss
    / (1024 * 1024)
)

with col1:
    st.metric("Application RAM", f"{memory_mb:.2f} MB")

with col2:
    st.metric(
        "Loaded log lines",
        len(st.session_state["logs"])
    )

with col3:
    try:
        vector_count = len(get_all_vectors())
    except Exception:
        vector_count = 0

    st.metric("Stored chunks", vector_count)

if database_error:
    st.error(f"Database error: {database_error}")

if not GROQ_API_KEY:
    st.warning("GROQ_API_KEY is missing from .env.")

if not GEMINI_API_KEY:
    st.warning("GEMINI_API_KEY is missing from .env.")


# ==========================================================
# 11. LOG ANALYSIS
# ==========================================================

st.header("1. Log Analysis")

uploaded_log = st.file_uploader(
    "Upload a log file",
    type=["log", "txt"]
)

if uploaded_log:

    if st.button("Analyze Logs"):

        log_text = uploaded_log.getvalue().decode(
            "utf-8",
            errors="replace"
        )

        lines = log_text.splitlines()

        analysis, incidents = analyze_logs(lines)

        st.session_state["logs"] = lines
        st.session_state["log_analysis"] = analysis
        st.session_state["incidents"] = incidents

        st.success("Log analysis completed.")

if st.session_state["log_analysis"]:

    st.subheader("Log Summary")
    st.json(st.session_state["log_analysis"])

    st.subheader("Detected Incidents")

    for incident in st.session_state["incidents"]:

        st.write(
            f"**{incident['severity']}**: "
            f"{incident['message']}"
        )


# ==========================================================
# 12. KNOWLEDGE BASE
# ==========================================================

st.header("2. Knowledge Base")

if st.button("Load Knowledge Base"):

    documents = load_knowledge_base()

    st.session_state["documents"] = documents

    st.success(
        f"Loaded {len(documents)} documents."
    )

for document in st.session_state["documents"]:

    with st.expander(document["source"]):
        st.write(document["content"][:3000])


# ==========================================================
# 13. CHUNKING
# ==========================================================

st.header("3. Text Chunking")

chunk_size = st.number_input(
    "Chunk size",
    min_value=100,
    max_value=2000,
    value=500,
    step=100
)

overlap = st.number_input(
    "Overlap",
    min_value=0,
    max_value=1900,
    value=100,
    step=50
)

if st.button("Create Chunks"):

    try:

        if not st.session_state["documents"]:
            st.warning("Load the knowledge base first.")

        else:

            chunks = create_document_chunks(
                st.session_state["documents"],
                int(chunk_size),
                int(overlap)
            )

            st.session_state["chunks"] = chunks

            st.success(
                f"Created {len(chunks)} chunks."
            )

    except Exception as error:
        st.error(f"Chunking error: {error}")


if st.session_state["chunks"]:

    with st.expander("Preview chunks"):

        for chunk in st.session_state["chunks"][:20]:

            st.write(
                f"{chunk['source']} — Chunk {chunk['chunk_id']}"
            )

            st.write(chunk["content"])
            st.divider()


# ==========================================================
# 14. EMBEDDINGS
# ==========================================================

st.header("4. Generate Embeddings")

if st.button("Generate Embeddings"):

    try:

        if not st.session_state["chunks"]:
            st.warning("Create chunks first.")

        else:

            with st.spinner("Generating embeddings..."):

                embedded = generate_document_embeddings(
                    st.session_state["chunks"]
                )

            st.session_state["embedded_chunks"] = embedded

            st.success(
                f"Generated {len(embedded)} embeddings."
            )

    except Exception as error:
        st.error(f"Embedding error: {error}")


# ==========================================================
# 15. VECTOR DATABASE
# ==========================================================

st.header("5. SQLite Vector Database")

if st.button("Save Embeddings"):

    try:

        embedded = st.session_state["embedded_chunks"]

        if not embedded:
            st.warning("Generate embeddings first.")

        else:

            saved = save_embeddings(embedded)

            st.success(
                f"Saved or updated {saved} chunks."
            )

    except Exception as error:
        st.error(f"Database save error: {error}")


# ==========================================================
# 16. HYBRID RETRIEVAL
# ==========================================================

st.header("6. Hybrid Retrieval")

search_question = st.text_area(
    "Enter your incident question",
    key="hybrid_question"
)

top_k = st.slider(
    "Number of search results",
    min_value=1,
    max_value=10,
    value=5
)

if st.button("Run Hybrid Search"):

    try:

        if not search_question.strip():
            st.warning("Enter a question.")

        else:

            query_vector = generate_query_embedding(
                search_question
            )

            with st.spinner("Searching..."):

                results = hybrid_search(
                    query=search_question,
                    query_embedding=query_vector,
                    top_k=top_k
                )

            st.session_state["last_hybrid_results"] = results
            st.session_state["last_hybrid_query"] = search_question

            st.success(
                f"Retrieved {len(results)} results."
            )

    except Exception as error:
        st.error(f"Hybrid search error: {error}")


for index, result in enumerate(
    st.session_state["last_hybrid_results"],
    start=1
):

    with st.expander(
        f"Result {index}: {result.get('source', 'Unknown')} "
        f"— Chunk {result.get('chunk_id', '?')}"
    ):

        st.write(result.get("content", ""))

        st.write(
            "RRF score:",
            result.get(
                "rrf_score",
                result.get("score", "N/A")
            )
        )


# ==========================================================
# 17. RAG PIPELINE
# ==========================================================

st.header("7. RAG Incident Response")

rag_question = st.text_area(
    "Enter your incident for RAG analysis",
    key="rag_question"
)

if st.button("Generate RAG Report"):

    try:

        if not rag_question.strip():
            st.warning("Enter an incident question.")

        elif groq_client is None or gemini_client is None:
            st.error("Check your API keys.")

        else:

            query_vector = generate_query_embedding(
                rag_question
            )

            with st.spinner("Generating RAG report..."):

                result = generate_rag_answer(
                    question=rag_question,
                    query_embedding=query_vector,
                    client=groq_client,
                    model=GROQ_MODEL,
                    top_k=5
                )

            st.subheader("Incident Report")
            st.markdown(result["answer"])

            st.subheader("Retrieved Sources")

            for source in result.get("sources", []):

                st.write(
                    f"{source.get('source', 'Unknown')} "
                    f"— Chunk {source.get('chunk_id', '?')}"
                )

    except Exception as error:
        st.error(f"RAG error: {error}")


# ==========================================================
# 18. AGENT TOOL CALLING
# ==========================================================

st.header("8. AI Incident Agent")

agent_question = st.text_area(
    "Ask your incident response agent",
    key="agent_question"
)

if st.button("Run Incident Agent"):

    try:

        if not agent_question.strip():
            st.warning("Enter a question.")

        elif groq_client is None:
            st.error("Groq API key is missing.")

        else:

            with st.spinner("Agent is working..."):

                result = call_agent_runner(agent_question)

            st.subheader("Agent Response")
            st.write(result)

    except Exception as error:
        st.error(f"Agent error: {error}")


# ==========================================================
# 19. LANGGRAPH SEQUENTIAL WORKFLOW
# ==========================================================

st.header("9. LangGraph Workflow")

graph_question = st.text_area(
    "Incident question for LangGraph",
    key="graph_question"
)

if st.button("Run LangGraph"):

    try:

        if not st.session_state["logs"]:
            st.warning("Upload and analyze logs first.")

        else:

            graph = build_incident_graph(
                client=groq_client,
                model=GROQ_MODEL,
                query_embedding_function=generate_query_embedding
            )

            initial_state = {
                "question": graph_question or (
                    "Investigate the uploaded application logs."
                ),
                "logs": st.session_state["logs"]
            }

            with st.spinner("Running workflow..."):
                result = graph.invoke(initial_state)

            st.subheader("Log Analysis")
            st.json(result.get("log_analysis", {}))

            st.subheader("Severity")
            st.json(result.get("severity", {}))

            st.subheader("Incident Report")
            st.markdown(
                result.get("report", "No report generated.")
            )

            if result.get("errors"):
                st.warning(result["errors"])

    except Exception as error:
        st.error(f"LangGraph error: {error}")


# ==========================================================
# 20. CONDITIONAL WORKFLOW
# ==========================================================

st.header("10. Conditional Incident Workflow")

if st.button("Run Conditional Workflow"):

    try:

        if not st.session_state["logs"]:
            st.warning("Upload and analyze logs first.")

        else:

            workflow = build_conditional_workflow()

            result = workflow.invoke({
                "logs": st.session_state["logs"]
            })

            st.subheader("Severity")
            st.json(result.get("severity", {}))

            st.subheader("Investigation Path")
            st.write(
                result.get("investigation_type", "Unknown")
            )

            st.subheader("Investigation Steps")

            for step in result.get("investigation_steps", []):
                st.write(f"- {step}")

            st.subheader("Final Report")
            st.write(result.get("final_report", ""))

    except Exception as error:
        st.error(f"Conditional workflow error: {error}")


# ==========================================================
# 21. LAYER 12 — RETRIEVAL EVALUATION
# ==========================================================

st.header("11. Retrieval Evaluation")

st.write(
    "Compare actual hybrid search results with manually "
    "labelled relevant chunks."
)

results = st.session_state["last_hybrid_results"]

if results:

    retrieved_ids = []

    st.subheader("Retrieved Chunks")

    for result in results:

        identifier = (
            f"{result.get('source', 'Unknown')}::"
            f"{result.get('chunk_id', '?')}"
        )

        retrieved_ids.append(identifier)

        with st.expander(identifier):
            st.write(result.get("content", ""))

    try:
        all_records = get_all_vectors()

        all_known_ids = {
            f"{record['source']}::{record['chunk_id']}"
            for record in all_records
        }

        relevant_text = st.text_area(
            "Enter ALL relevant chunk IDs from the database, "
            "one per line. Include relevant chunks not retrieved.",
            key="relevant_chunk_ids"
        )

        if st.button("Evaluate Retrieval"):

            relevant_ids = list(dict.fromkeys(
                line.strip()
                for line in relevant_text.splitlines()
                if line.strip()
            ))

            if not relevant_ids:
                st.warning("Enter at least one relevant chunk ID.")

            elif not set(relevant_ids).issubset(all_known_ids):
                st.error(
                    "One or more chunk IDs are not in the database."
                )

            else:

                metrics = evaluate_retrieval(
                    retrieved=retrieved_ids,
                    relevant=relevant_ids
                )

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Precision",
                    f"{metrics['precision'] * 100:.2f}%"
                )

                col2.metric(
                    "Recall",
                    f"{metrics['recall'] * 100:.2f}%"
                )

                col3.metric(
                    "F1 Score",
                    f"{metrics['f1_score'] * 100:.2f}%"
                )

                st.write(
                    f"Retrieved chunks: {len(retrieved_ids)}"
                )

                st.write(
                    f"Relevant chunks: {len(relevant_ids)}"
                )

                st.info(
                    "This is a manually labelled evaluation "
                    "for the current search question. It is "
                    "not the overall accuracy of the AI system."
                )

    except Exception as error:
        st.error(f"Evaluation error: {error}")

else:

    st.info(
        "Run Hybrid Search first. Then evaluate its results here."
    )


# ==========================================================
# 22. FOOTER
# ==========================================================

st.divider()

st.caption(
    "AI Incident Response Assistant | "
    "Groq + Gemini + SQLite + Hybrid RAG + LangGraph"
)

st.caption(
    "AI-generated recommendations must be reviewed by a human. "
    "The application does not automatically execute server commands."
)
st.sidebar.divider()

st.sidebar.subheader("System Monitoring")

memory = get_memory_usage()

st.sidebar.metric(
    "Python Process RAM",
    f"{memory} MB"
)