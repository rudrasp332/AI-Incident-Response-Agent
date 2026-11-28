
# ==========================================
# AI INCIDENT RESPONSE AGENT TOOLS
# ==========================================


# TOOL 1: INCIDENT SEVERITY CHECKER

def check_incident_severity(log_analysis):

    critical = log_analysis.get("CRITICAL", 0)
    errors = log_analysis.get("ERROR", 0)
    warnings = log_analysis.get("WARNING", 0)

    if critical > 0:
        severity = "CRITICAL"

    elif errors >= 5:
        severity = "HIGH"

    elif errors > 0:
        severity = "MEDIUM"

    elif warnings > 0:
        severity = "LOW"

    else:
        severity = "NORMAL"

    return {
        "severity": severity,
        "critical_count": critical,
        "error_count": errors,
        "warning_count": warnings
    }


# TOOL 2: LOG ANALYZER

def analyze_incident_logs(log_lines):

    incidents = []

    for line in log_lines:

        upper_line = line.upper()

        if "CRITICAL" in upper_line or "FATAL" in upper_line:

            incidents.append({
                "severity": "CRITICAL",
                "message": line
            })

        elif "ERROR" in upper_line:

            incidents.append({
                "severity": "ERROR",
                "message": line
            })

    return {
        "total_lines": len(log_lines),
        "incident_count": len(incidents),
        "incidents": incidents
    }


# TOOL 3: KNOWLEDGE BASE SEARCH

def search_troubleshooting_knowledge(
    question,
    query_embedding,
    top_k=3
):

    from src.vector_store import hybrid_search

    results = hybrid_search(
        query=question,
        query_embedding=query_embedding,
        top_k=top_k
    )

    return results


# TOOL 4: INCIDENT ACTION PLAN

def create_incident_action_plan(severity, incidents):

    if severity == "CRITICAL":

        priority = "Immediate investigation required."

    elif severity == "HIGH":

        priority = "Investigate as a high-priority incident."

    elif severity == "MEDIUM":

        priority = "Investigate the reported application errors."

    elif severity == "LOW":

        priority = "Monitor warnings and investigate if they persist."

    else:

        priority = "No error-level incident detected."

    return {
        "severity": severity,
        "priority": priority,
        "incident_count": len(incidents),
        "human_approval_required": True
    }
