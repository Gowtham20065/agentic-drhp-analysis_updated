from __future__ import annotations

import ast
import logging
import operator
import os
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

from .config import GROQ_MODEL, GEMINI_MODEL
from .vectorstore import get_vectorstore

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("drhp.agent")

SYSTEM_PROMPT = """You are a precise DRHP financial analyst. Use document_search before stating any document fact.
Always cite retrieved evidence as [Source: filename, p. N]. Never invent values, pages, or figures.
For every numerical operation, use calculate_financial_metrics; do not calculate mentally.
State the units and reporting period. If evidence is missing, say so clearly.
When the user requests JSON, return only JSON matching: company_name, metrics (metric_name, value, unit, financial_year, source_page, calculation), summary, risks, source_pages."""


@tool
def document_search(query: str) -> str:
    """Search indexed DRHP content. Use it for any claim about a filing."""
    logger.info("Tool document_search invoked with query: %r", query)
    documents = get_vectorstore().similarity_search(query, k=5)
    if not documents:
        logger.warning("No matching document chunks found for query: %r", query)
        return "No matching document chunks were found."
    logger.info("Retrieved %d matching chunks from vectorstore", len(documents))
    return "\n\n".join(
        f"[Source: {doc.metadata.get('source', 'unknown')}, p. {doc.metadata.get('page', '?')}]\n{doc.page_content}"
        for doc in documents
    )


_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _safe_arithmetic(expression: str) -> float:
    def visit(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            return _OPERATORS[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
            return _OPERATORS[type(node.op)](visit(node.operand))
        raise ValueError("Only numeric arithmetic using +, -, *, /, and ** is allowed.")

    return visit(ast.parse(expression, mode="eval").body)


@tool
def calculate_financial_metrics(expression: str) -> str:
    """Evaluate a numeric formula. Example percentage growth: ((new - old) / old) * 100."""
    logger.info("Tool calculate_financial_metrics invoked with formula: %r", expression)
    try:
        val = _safe_arithmetic(expression)
        res = f"Result: {val:.6f}"
        logger.info("Calculation successful: %s -> %s", expression, res)
        return res
    except (SyntaxError, ValueError, ZeroDivisionError) as exc:
        logger.error("Calculation failed for %r: %s", expression, exc)
        return f"Calculation error: {exc}"


TOOLS = [document_search, calculate_financial_metrics]


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def _model():
    groq_key = os.getenv("GROQ_API_KEY")
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

    has_groq = groq_key and not groq_key.startswith("your_") and not groq_key.startswith("gsk_your")
    has_gemini = gemini_key and not gemini_key.startswith("your_")

    if has_groq:
        from langchain_groq import ChatGroq

        logger.info("Initializing ChatGroq with model: %s", GROQ_MODEL)
        return ChatGroq(model=GROQ_MODEL, temperature=0).bind_tools(TOOLS)
    elif has_gemini:
        from langchain_google_genai import ChatGoogleGenerativeAI

        logger.info("Initializing ChatGoogleGenerativeAI with model: %s", GEMINI_MODEL)
        return ChatGoogleGenerativeAI(
            model=GEMINI_MODEL,
            api_key=gemini_key,
            temperature=0,
        ).bind_tools(TOOLS)
    else:
        logger.error("Missing LLM API keys in environment.")
        raise RuntimeError(
            "No active LLM API key found in .env!\n\n"
            "Please provide either:\n"
            "  1. GROQ_API_KEY (100% Free at https://console.groq.com/keys)\n"
            "     OR\n"
            "  2. GEMINI_API_KEY / GOOGLE_API_KEY (100% Free at https://aistudio.google.com/)"
        )


def call_model(state: AgentState) -> dict:
    logger.info("Agent thinking (calling LLM) with %d messages in state", len(state["messages"]))
    response = _model().invoke([SystemMessage(content=SYSTEM_PROMPT), *state["messages"]])
    return {"messages": [response]}


def execute_tools(state: AgentState) -> dict:
    last = state["messages"][-1]
    if not isinstance(last, AIMessage):
        return {"messages": []}
    tool_map = {tool.name: tool for tool in TOOLS}
    results = []
    for call in last.tool_calls:
        tool_name = call["name"]
        selected = tool_map.get(tool_name)
        logger.info("Executing tool call: %s(args=%s)", tool_name, call["args"])
        content = selected.invoke(call["args"]) if selected else "Unknown tool."
        results.append(ToolMessage(content=str(content), tool_call_id=call["id"]))
    return {"messages": results}


def route(state: AgentState) -> Literal["tools", "end"]:
    message = state["messages"][-1]
    should_route_tools = isinstance(message, AIMessage) and bool(message.tool_calls)
    logger.info("Routing agent step: -> %s", "tools" if should_route_tools else "end")
    return "tools" if should_route_tools else "end"


def build_agent():
    graph = StateGraph(AgentState)
    graph.add_node("agent", call_model)
    graph.add_node("tools", execute_tools)
    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", route, {"tools": "tools", "end": END})
    graph.add_edge("tools", "agent")
    return graph.compile()


def ask(question: str) -> str:
    result = build_agent().invoke({"messages": [HumanMessage(content=question)]})
    return str(result["messages"][-1].content)
