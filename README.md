https://ai-incident-response-agent-mhzl.onrender.com/
# AI Incident Response Agent 🤖

An AI-powered incident response assistant that analyzes application and server logs, detects errors, retrieves relevant troubleshooting knowledge, and generates intelligent incident reports with recommended remediation steps.

The project combines **Retrieval-Augmented Generation (RAG), Hybrid Search, AI Agents, and LangGraph workflows** to help developers and DevOps engineers investigate technical incidents more efficiently.

## 🚀 Project Overview

When an application or server experiences an issue, engineers often need to inspect large log files, identify the root cause, and find an appropriate solution.

The AI Incident Response Agent simplifies this process.

Users can upload logs and ask questions about incidents. The system analyzes the logs, identifies severity, searches its troubleshooting knowledge base, and generates an AI-powered investigation report.

## ✨ Key Features

- **Log Analysis:** Extracts and analyzes errors, warnings, and critical events from log files.
- **Incident Classification:** Classifies incidents based on severity.
- **Knowledge Base:** Supports troubleshooting documents in TXT, Markdown, and PDF formats.
- **Text Embeddings:** Uses Google Gemini embeddings to represent knowledge as vectors.
- **Vector Search:** Finds semantically relevant troubleshooting information.
- **Keyword Search:** Uses SQLite FTS5 for keyword-based retrieval.
- **Hybrid Search:** Combines semantic and keyword search using Reciprocal Rank Fusion (RRF).
- **RAG Pipeline:** Generates answers using retrieved troubleshooting knowledge.
- **AI Agent:** Uses Groq-powered LLMs and tools to investigate incidents.
- **LangGraph Workflows:** Supports sequential and conditional incident investigation.
- **Evaluation:** Measures retrieval performance using Precision, Recall, and F1-score.
- **Incident Reports:** Generates investigation findings and recommended remediation steps.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | User interface |
| Groq API | Cloud LLM inference |
| Google Gemini API | Text embeddings |
| SQLite | Data and vector storage |
| SQLite FTS5 | Keyword search |
| LangGraph | Agent workflow orchestration |
| PyPDF | PDF document processing |
| psutil | Memory monitoring |
| python-dotenv | Environment variable management |

## 🏗️ Project Architecture

```text
User
  |
  v
Streamlit Interface
  |
  v
Log Analyzer
  |
  v
Incident Severity Classification
  |
  v
AI Agent / LangGraph Workflow
