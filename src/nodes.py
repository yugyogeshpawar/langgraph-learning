"""
src/nodes.py
Defines the three agent node functions (Researcher, Writer, Reviewer).
Each node reads the shared State, calls local Ollama (qwen3.5:9b), and returns updated fields.
"""

from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

from src.state import State
from src.tools import web_search

# Initialize the local Ollama model
llm = ChatOllama(model="qwen3.5:9b", temperature=0.3)


class ReviewResult(BaseModel):
    """Minimal schema for structured output from the Reviewer node."""
    score: int = Field(description="Draft quality score from 1 to 10")
    feedback: str = Field(description="Short actionable feedback to improve the draft")


def researcher_node(state: State) -> dict:
    """Searches DuckDuckGo for the topic and summarizes key facts."""
    query = state["topic"]
    print(f"[Researcher] Searching DuckDuckGo for: {query!r}", flush=True)
    raw_results = web_search.invoke(query)
    print(f"\n--- [Search Results] ---\n{raw_results}\n------------------------\n", flush=True)

    prompt = (
        f"Topic: {query}\n\n"
        f"Search Results:\n{raw_results}\n\n"
        "Summarize these results into 5-6 concise bullet points."
    )
    notes = llm.invoke(prompt).content

    return {
        "research_notes": notes,
        "logs": [f"[Researcher #1] Searched {query!r} and summarized results."],
    }


def writer_node(state: State) -> dict:
    """Writes or revises a short article based on research notes and reviewer feedback."""
    revision = state.get("revision_count", 0) + 1
    feedback = state.get("feedback", "")

    if feedback:
        print(f"\n[Writer #{revision}] Revising draft using feedback: {feedback}", flush=True)
    else:
        print(f"\n[Writer #{revision}] Writing initial draft from research notes...", flush=True)

    prompt = (
        f"Topic: {state['topic']}\n"
        f"Research Notes:\n{state['research_notes']}\n"
    )
    if feedback:
        prompt += f"\nPrevious Draft:\n{state['draft']}\n\nReviewer Feedback:\n{feedback}\n"

    prompt += "\nWrite a clear, engaging short article (200-300 words)."
    draft = llm.invoke(prompt).content

    return {
        "draft": draft,
        "revision_count": revision,
        "logs": [f"[Writer #{revision}] Draft v{revision} completed."],
    }


def reviewer_node(state: State) -> dict:
    """Evaluates the draft and returns a 1-10 score with brief feedback."""
    review_num = state.get("review_count", 0) + 1
    print(f"\n[Reviewer #{review_num}] Evaluating draft v{state.get('revision_count', 1)}...", flush=True)
    reviewer_llm = llm.with_structured_output(ReviewResult)

    prompt = (
        f"Topic: {state['topic']}\n\n"
        f"Draft:\n{state['draft']}\n\n"
        "Score this draft from 1 to 10 and provide short actionable feedback."
    )
    result = reviewer_llm.invoke(prompt)

    decision = "PASS" if result.score >= 8 or state.get("revision_count", 0) >= 3 else "REVISE -> Writer"
    print(
        f"\n[Reviewer #{review_num}] Score: {result.score}/10 | "
        f"Decision: {decision} | Feedback: {result.feedback}",
        flush=True,
    )
    return {
        "score": result.score,
        "feedback": result.feedback,
        "review_count": review_num,
        "logs": [f"[Reviewer #{review_num}] Scored {result.score}/10 -> {decision} | Feedback: {result.feedback}"],
    }
