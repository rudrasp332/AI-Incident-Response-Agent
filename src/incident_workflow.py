
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

from src.agent_tools import check_incident_severity


# Shared workflow data
class IncidentState(TypedDict, total=False):
    logs: list
    log_analysis: dict
    severity: dict
    investigation_type: str
    investigation_steps: list
    final_report: str


# NODE 1: Analyze logs
def analyze_logs_node(state: IncidentState):

    logs = state.get("logs", [])

    counts = {
        "CRITICAL": 0,
        "ERROR": 0,
        "WARNING": 0,
        "INFO": 0,
        "DEBUG": 0,
        "UNKNOWN": 0,
    }

    for line in logs:

        upper_line = line.upper()

        if "CRITICAL" in upper_line or "FATAL" in upper_line:
            counts["CRITICAL"] += 1

        elif "ERROR" in upper_line:
            counts["ERROR"] += 1

        elif "WARNING" in upper_line or "WARN" in upper_line:
            counts["WARNING"] += 1

        elif "INFO" in upper_line:
            counts["INFO"] += 1

        elif "DEBUG" in upper_line:
            counts["DEBUG"] += 1

        else:
            counts["UNKNOWN"] += 1

    return {
        "log_analysis": counts
    }


# NODE 2: Classify severity
def classify_severity_node(state: IncidentState):

    analysis = state.get("log_analysis", {})

    result = check_incident_severity(analysis)

    return {
        "severity": result
    }


# DECISION FUNCTION
def decide_investigation_path(state: IncidentState):

    severity = state.get("severity", {})
    level = severity.get("severity", "NORMAL")

    if level in ["CRITICAL", "HIGH"]:
        return "urgent"

    elif level in ["MEDIUM", "LOW"]:
        return "standard"

    return "normal"


# NODE 3: Urgent investigation
def urgent_investigation_node(state: IncidentState):

    return {
        "investigation_type": "URGENT",
        "investigation_steps": [
            "Prioritize the incident immediately.",
            "Check service availability and health.",
            "Inspect recent application and server errors.",
            "Check database and external service connectivity.",
            "Escalate to the responsible engineer.",
            "Require human approval before making changes."
        ]
    }


# NODE 4: Standard investigation
def standard_investigation_node(state: IncidentState):

    return {
        "investigation_type": "STANDARD",
        "investigation_steps": [
            "Review the affected application component.",
            "Inspect relevant warning and error logs.",
            "Check whether the issue is recurring.",
            "Review resource utilization.",
            "Monitor the application for further errors."
        ]
    }


# NODE 5: Normal workflow
def normal_investigation_node(state: IncidentState):

    return {
        "investigation_type": "NORMAL",
        "investigation_steps": [
            "No error-level incident was detected.",
            "Continue normal application monitoring."
        ]
    }


# NODE 6: Generate final report
def generate_report_node(state: IncidentState):

    severity = state.get("severity", {})
    analysis = state.get("log_analysis", {})
    steps = state.get("investigation_steps", [])

    report = f"""
INCIDENT RESPONSE REPORT

Severity: {severity.get("severity", "UNKNOWN")}

Investigation Type:
{state.get("investigation_type", "UNKNOWN")}

Log Analysis:
{analysis}

Recommended Investigation Steps:
"""

    for index, step in enumerate(steps, start=1):
        report += f"{index}. {step}\n"

    report += """
IMPORTANT:
These are recommendations only.
No server commands have been executed.
Human approval is required before system changes.
"""

    return {
        "final_report": report
    }


# BUILD GRAPH
def build_conditional_workflow():

    workflow = StateGraph(IncidentState)

    workflow.add_node("analyze_logs", analyze_logs_node)
    workflow.add_node("classify_severity", classify_severity_node)

    workflow.add_node(
        "urgent_investigation",
        urgent_investigation_node
    )

    workflow.add_node(
        "standard_investigation",
        standard_investigation_node
    )

    workflow.add_node(
        "normal_investigation",
        normal_investigation_node
    )

    workflow.add_node("generate_report", generate_report_node)

    workflow.add_edge(START, "analyze_logs")
    workflow.add_edge("analyze_logs", "classify_severity")

    workflow.add_conditional_edges(
        "classify_severity",
        decide_investigation_path,
        {
            "urgent": "urgent_investigation",
            "standard": "standard_investigation",
            "normal": "normal_investigation",
        }
    )

    workflow.add_edge(
        "urgent_investigation",
        "generate_report"
    )

    workflow.add_edge(
        "standard_investigation",
        "generate_report"
    )

    workflow.add_edge(
        "normal_investigation",
        "generate_report"
    )

    workflow.add_edge("generate_report", END)

    return workflow.compile()
