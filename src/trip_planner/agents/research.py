"""A research agent: a LangGraph subgraph where Claude loops over tools, then a structured extraction."""

from typing import TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel

from trip_planner import config, llm
from trip_planner.tools.langchain_tools import WEB_SEARCH

T = TypeVar("T", bound=BaseModel)

RESEARCH_SUFFIX = (
    "\n\nUse your tools before answering: search the web and read the travel guide rather than relying on memory, "
    "and prefer recent, official or reputable sources. Finish with detailed research notes covering everything the "
    "task asks for, then a 'Sources:' list of the URLs you used."
)
EXTRACT_SYSTEM = (
    "You turn research notes into the requested structure. Use only facts from the notes and the task; "
    "where the notes have nothing, use an empty string or empty list rather than inventing details. "
    "Keep source URLs exactly as written."
)


def _short(args: dict) -> str:
    text = ", ".join(f"{k}={v}" for k, v in args.items())
    return text if len(text) <= 80 else text[:77] + "..."


def _progress_events(name: str, message: AIMessage) -> list[dict]:
    events = []
    if isinstance(message.content, list):
        for block in message.content:
            if isinstance(block, dict) and block.get("type") == "server_tool_use":
                query = (block.get("input") or {}).get("query") or (block.get("input") or {}).get("url", "")
                events.append({"agent": name, "event": block.get("name", "web_search"), "detail": query})
    for call in message.tool_calls:
        events.append({"agent": name, "event": "tool", "detail": f"{call['name']}({_short(call['args'])})"})
    return events


def build_research_subgraph(model: BaseChatModel, tools: list[BaseTool], name: str):
    """Model ↔ tools loop. `model` must already have the tools (and web search) bound."""

    def call_model(state: MessagesState) -> dict:
        response = model.invoke(state["messages"])
        llm.check_refusal(response)
        writer = get_stream_writer()
        for event in _progress_events(name, response):
            writer(event)
        return {"messages": [response]}

    def route(state: MessagesState) -> str:
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None):
            return "tools"
        if (last.response_metadata or {}).get("stop_reason") == "pause_turn":
            return "model"  # server-side tool loop paused; send the turn back to continue
        return END

    builder = StateGraph(MessagesState)
    builder.add_node("model", call_model)
    builder.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    builder.add_edge(START, "model")
    builder.add_conditional_edges("model", route, ["tools", "model", END])
    builder.add_edge("tools", "model")
    return builder.compile(name=f"{name}_agent")


def run_research_agent(name: str, system: str, task: str, tools: list[BaseTool], effort: llm.Effort = "medium") -> str:
    """Run the research loop and return Claude's final notes."""
    model = llm.get_llm(effort).bind_tools([*tools, WEB_SEARCH])
    graph = build_research_subgraph(model, tools, name)
    result = graph.invoke(
        {"messages": [SystemMessage(system + RESEARCH_SUFFIX), HumanMessage(task)]},
        {"recursion_limit": 2 * config.RESEARCH_MAX_TURNS + 1},
    )
    final = result["messages"][-1]
    notes = final.text
    if (final.response_metadata or {}).get("stop_reason") == "max_tokens":
        notes += "\n\n[These research notes were cut off at the length limit and may be incomplete.]"
    return notes


def research_and_extract(name: str, schema: type[T], system: str, task: str, tools: list[BaseTool]) -> T:
    notes = run_research_agent(name, system, task, tools)
    prompt = f"{task}\n\n---\nResearch notes:\n{notes}"
    return llm.structured(schema, EXTRACT_SYSTEM, prompt, effort="low")
