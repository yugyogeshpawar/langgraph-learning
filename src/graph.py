"""
src/graph.py
Wires the Researcher, Writer, and Reviewer nodes into a cyclic StateGraph.
"""

from langgraph.graph import END, START, StateGraph

from src.nodes import researcher_node, reviewer_node, writer_node
from src.state import State


def should_continue(state: State) -> str:
    """Routes back to Writer for revisions, or ends when quality/cap is reached."""
    if state.get("score", 0) >= 8 or state.get("revision_count", 0) >= 3:
        return END
    return "writer"


# Build the graph
builder = StateGraph(State)
builder.add_node("researcher", researcher_node)
builder.add_node("writer", writer_node)
builder.add_node("reviewer", reviewer_node)

# Define edges: START -> researcher -> writer -> reviewer -> (conditional loop)
builder.add_edge(START, "researcher")
builder.add_edge("researcher", "writer")
builder.add_edge("writer", "reviewer")
builder.add_conditional_edges("reviewer", should_continue, {"writer": "writer", END: END})

# Compile into a runnable graph
graph = builder.compile()
