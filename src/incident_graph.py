
from typing import TypedDict, Any
import re

from langgraph.graph import StateGraph, START, END

from src.agent_tools import check_incident_severity
from src.vector_store import hybrid_search


# ==========================================
# 1. DEFINE SHARED GRAPH STATE
# ==========================================

class IncidentState(TypedDict, total=False):

    question: str

    logs: list

    log_analysis: dict

    severity: dict

    retrieved_chunks: list

    report: str

    errors: list


# ==========================================
# 2. NODE 1 - ANALYZE LOGS
# ==========================================

def analyze_logs_node(state: IncidentState):

    logs = state.get("logs", [])

    analysis = {
        "total": len(logs),
        "DEBUG": 0,
        "INFO": 0,
        "WARNING": 0,
        "ERROR": 0,
        "CRITICAL": 0,
        "UNKNOWN": 0,
        "incidents": []
    }

    for line in logs:

        upper_line = line.upper()

        if re.search(r"\b(CRITICAL|FATAL)\b", upper_line):

            level = "CRITICAL"

        elif re.search(r"\bERROR\b", upper_line):

            level = "ERROR"

        elif re.search(r"\b(WARNING|WARN)\b", upper_line):

            level = "WARNING"

        elif re.search(r"\bINFO\b", upper_line):

            level = "INFO"

        elif re.search(r"\bDEBUG\b", upper_line):

            level = "DEBUG"

        else:

            level = "UNKNOWN"

        analysis[level] += 1

        if level in ["ERROR", "CRITICAL"]:

            analysis["incidents"].append({
                "level": level,
                "message": line
            })

    return {
        "log_analysis": analysis
    }


# ==========================================
# 3. NODE 2 - CLASSIFY SEVERITY
# ==========================================

def classify_severity_node(state: IncidentState):

    analysis = state.get("log_analysis", {})

    severity_result = check_incident_severity(
        analysis
    )

    return {
        "severity": severity_result
    }


# ==========================================
# 4. NODE 3 - RETRIEVE KNOWLEDGE
# ==========================================

def create_retrieval_node(query_embedding_function):

    def retrieve_knowledge_node(state: IncidentState):

        question = state.get("question", "")

        logs = state.get("logs", [])

        # Add log evidence to the search query.
        error_lines = [
            item["message"]
            for item in state.get(
                "log_analysis", {}
            ).get("incidents", [])
        ]

        search_query = question

        if error_lines:

            search_query += "\n" + "\n".join(error_lines[:5])

        try:

            query_embedding = query_embedding_function(
                search_query
            )

            results = hybrid_search(
                query=search_query,
                query_embedding=query_embedding,
                top_k=5
            )

            return {
                "retrieved_chunks": results
            }

        except Exception as error:

            return {
                "retrieved_chunks": [],
                "errors": [
                    f"Knowledge retrieval failed: {error}"
                ]
            }

    return retrieve_knowledge_node


# ==========================================
# 5. NODE 4 - GENERATE INCIDENT REPORT
# ==========================================

def create_report_node(client, model):

    def generate_report_node(state: IncidentState):

        question = state.get("question", "")

        analysis = state.get("log_analysis", {})

        severity = state.get("severity", {})

        chunks = state.get("retrieved_chunks", [])

        errors = state.get("errors", [])

        # Prepare retrieved knowledge as context.
        context_parts = []

        for index, chunk in enumerate(chunks, start=1):

            context_parts.append(
                f"""
SOURCE {index}: {chunk.get('source', 'Unknown')}

CONTENT:
{chunk.get('content', '')}
"""
            )

        context = "\n".join(context_parts)

        if not context:

            context = (
                "No relevant troubleshooting documents were retrieved."
            )

        prompt = f"""
You are an AI Incident Response Assistant.

Analyze the incident using the available evidence.

INCIDENT QUESTION:
{question}

LOG ANALYSIS:
{analysis}

SEVERITY:
{severity}

RETRIEVED TROUBLESHOOTING KNOWLEDGE:
{context}

ADDITIONAL SYSTEM ERRORS:
{errors}

Write the report using these sections:

1. Incident Summary
2. Detected Log Evidence
3. Incident Severity
4. Possible Root Cause
5. Relevant Knowledge Base Evidence
6. Recommended Investigation Steps
7. Missing Information

Important rules:

- Do not invent evidence.
- Separate confirmed facts from possible causes.
- If no logs are provided, say so.
- If no relevant knowledge was found, say so.
- Do not claim that you executed commands.
- Never expose passwords or API keys.
- Do not perform automatic remediation.
- Require human approval for any production changes.
"""

        try:

            response = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a careful DevOps incident "
                            "investigation assistant."
                        )
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.2,
                max_tokens=1200
            )

            report = response.choices[0].message.content

            return {
                "report": report or "The model returned an empty report."
            }

        except Exception as error:

            return {
                "report": "",
                "errors": errors + [
                    f"Report generation failed: {error}"
                ]
            }

    return generate_report_node


# ==========================================
# 6. BUILD THE LANGGRAPH WORKFLOW
# ==========================================

def build_incident_graph(
    client,
    model,
    query_embedding_function
):

    workflow = StateGraph(IncidentState)

    # Register nodes.
    workflow.add_node(
        "analyze_logs",
        analyze_logs_node
    )

    workflow.add_node(
        "classify_severity",
        classify_severity_node
    )

    workflow.add_node(
        "retrieve_knowledge",
        create_retrieval_node(
            query_embedding_function
        )
    )

    workflow.add_node(
        "generate_report",
        create_report_node(
            client,
            model
        )
    )

    # Connect nodes.
    workflow.add_edge(
        START,
        "analyze_logs"
    )

    workflow.add_edge(
        "analyze_logs",
        "classify_severity"
    )

    workflow.add_edge(
        "classify_severity",
        "retrieve_knowledge"
    )

    workflow.add_edge(
        "retrieve_knowledge",
        "generate_report"
    )

    workflow.add_edge(
        "generate_report",
        END
    )

    # Compile the graph.
    return workflow.compile()
