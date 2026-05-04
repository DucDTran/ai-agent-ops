from __future__ import annotations

import atexit

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from src.agent.nodes import (
    agent_node,
    finalize_node,
    increment_tool_counter,
    init_node,
    should_continue,
)
from src.agent.state import AgentState
from src.agent.tools import ALL_TOOLS, init_tooling

init_tooling()
_tool_node = ToolNode(ALL_TOOLS)


def counting_tool_node(state: AgentState):
    tool_output = _tool_node.invoke(state)
    counter_update = increment_tool_counter(state)
    return {**tool_output, **counter_update}


builder = StateGraph(AgentState)
builder.add_node("init", init_node)
builder.add_node("agent", agent_node)
builder.add_node("tools", counting_tool_node)
builder.add_node("finalize", finalize_node)

builder.set_entry_point("init")
builder.add_edge("init", "agent")
builder.add_conditional_edges("agent", should_continue, {"tools": "tools", "finalize": "finalize"})
builder.add_edge("tools", "agent")
builder.add_edge("finalize", END)

_checkpointer_cm = SqliteSaver.from_conn_string("agent.db")
checkpointer = _checkpointer_cm.__enter__()
atexit.register(lambda: _checkpointer_cm.__exit__(None, None, None))
agent_graph = builder.compile(checkpointer=checkpointer)
