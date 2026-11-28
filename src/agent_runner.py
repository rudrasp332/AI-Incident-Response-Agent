
import json

from src.agent_tools import (
    check_incident_severity,
    analyze_incident_logs,
    search_troubleshooting_knowledge,
    create_incident_action_plan
)


# ==========================================
# 1. DEFINE TOOLS FOR GROQ
# ==========================================

AGENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "analyze_incident_logs",
            "description": "Analyze the uploaded application logs and extract errors and critical incidents.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "check_incident_severity",
            "description": "Classify the severity of the uploaded logs as NORMAL, LOW, MEDIUM, HIGH, or CRITICAL.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_troubleshooting_knowledge",
            "description": "Search the troubleshooting knowledge base for information relevant to the user's incident.",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "The incident question or error to search for."
                    }
                },
                "required": ["question"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "create_incident_action_plan",
            "description": "Create a safe investigation plan using the detected incident severity and logs.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    }
]


# ==========================================
# 2. EXECUTE A REQUESTED TOOL
# ==========================================

def execute_agent_tool(
    tool_name,
    arguments,
    log_lines,
    log_analysis,
    query_embedding_function
):
    """
    Match the tool requested by Groq
    with the actual Python function.
    """

    if tool_name == "analyze_incident_logs":

        if not log_lines:
            return {
                "message": "No uploaded logs are available."
            }

        return analyze_incident_logs(log_lines)

    elif tool_name == "check_incident_severity":

        if not log_analysis:
            return {
                "message": "No log analysis is available."
            }

        return check_incident_severity(log_analysis)

    elif tool_name == "search_troubleshooting_knowledge":

        question = arguments.get("question", "").strip()

        if not question:
            return {
                "error": "A search question is required."
            }

        # Generate an embedding for the search question.
        embedding = query_embedding_function(question)

        # Search the knowledge base.
        results = search_troubleshooting_knowledge(
            question=question,
            query_embedding=embedding,
            top_k=3
        )

        return results

    elif tool_name == "create_incident_action_plan":

        if not log_analysis:
            return {
                "message": "Analyze logs before creating an action plan."
            }

        severity_result = check_incident_severity(
            log_analysis
        )

        log_result = analyze_incident_logs(
            log_lines
        )

        return create_incident_action_plan(
            severity=severity_result["severity"],
            incidents=log_result["incidents"]
        )

    return {
        "error": f"Unknown tool: {tool_name}"
    }


# ==========================================
# 3. GROQ AGENT LOOP
# ==========================================

def run_incident_agent(
    question,
    client,
    model,
    log_lines=None,
    log_analysis=None,
    query_embedding_function=None,
    max_iterations=5
):
    """
    Let Groq select and use our Python tools.

    The loop stops when Groq gives a final answer
    or the maximum number of tool rounds is reached.
    """

    log_lines = log_lines or []
    log_analysis = log_analysis or {}

    if query_embedding_function is None:
        raise ValueError(
            "A query embedding function is required."
        )

    messages = [
        {
            "role": "system",
            "content": """
You are an AI Incident Response Agent.

You have access to tools for:
- Analyzing uploaded logs.
- Checking incident severity.
- Searching troubleshooting documents.
- Creating an investigation action plan.

Instructions:
1. Use tools when they help investigate the incident.
2. Analyze uploaded logs when they are available.
3. Search the knowledge base for relevant troubleshooting evidence.
4. Never invent tool results or claim a tool ran when it did not.
5. Clearly distinguish confirmed evidence from possible causes.
6. Recommend safe investigation steps.
7. Never execute commands or modify production systems.
8. Human approval is required before remediation.
9. If information is missing, say what is missing.
"""
        },
        {
            "role": "user",
            "content": question
        }
    ]

    tool_history = []

    # Run a maximum of max_iterations tool rounds.
    for iteration in range(max_iterations):

        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=AGENT_TOOLS,
            tool_choice="auto",
            temperature=0.2,
            max_completion_tokens=1200
        )

        assistant_message = response.choices[0].message

        # No tool request means Groq has produced its answer.
        if not assistant_message.tool_calls:

            return {
                "answer": assistant_message.content or "",
                "tool_history": tool_history
            }

        # Preserve Groq's tool-call message in the conversation.
        messages.append(
            assistant_message.model_dump(exclude_none=True)
        )

        # Execute each requested tool.
        for tool_call in assistant_message.tool_calls:

            tool_name = tool_call.function.name

            try:
                arguments = json.loads(
                    tool_call.function.arguments or "{}"
                )

                result = execute_agent_tool(
                    tool_name=tool_name,
                    arguments=arguments,
                    log_lines=log_lines,
                    log_analysis=log_analysis,
                    query_embedding_function=query_embedding_function
                )

                tool_history.append({
                    "tool": tool_name,
                    "arguments": arguments,
                    "status": "success"
                })

            except Exception as error:

                result = {
                    "error": str(error)
                }

                tool_history.append({
                    "tool": tool_name,
                    "status": "failed",
                    "error": str(error)
                })

            # Send the result back to Groq.
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": tool_name,
                "content": json.dumps(
                    result,
                    default=str
                )
            })

    # Ask Groq to summarize if the tool-round limit is reached.
    messages.append({
        "role": "user",
        "content": (
            "The tool-call limit has been reached. "
            "Summarize the results already received. "
            "Do not request more tools."
        )
    })

    final_response = client.chat.completions.create(
        model=model,
        messages=messages,
        tool_choice="none",
        temperature=0.2,
        max_completion_tokens=1200
    )

    return {
        "answer": (
            final_response.choices[0].message.content or ""
        ),
        "tool_history": tool_history
    }
