"""
src/state.py
Defines the shared State schema for the Multi-Agent Research & Content Writer workflow.
Every node (Researcher, Writer, Reviewer) reads from and updates this State.
"""

import operator
from typing import Annotated, TypedDict


class State(TypedDict):
    # Main topic provided by the user for research and writing
    topic: str

    # Facts and summary gathered by the Researcher agent
    research_notes: str

    # Article draft written or revised by the Writer agent
    draft: str

    # Actionable critique from the Reviewer agent
    feedback: str

    # Quality score (1-10) assigned by the Reviewer agent
    score: int

    # Number of Writer runs / revisions completed (used to cap the loop)
    revision_count: int

    # Number of Reviewer runs completed
    review_count: int

    # Execution trace appended by each node.
    # Annotated[..., operator.add] ensures new logs are appended instead of overwriting prior ones.
    logs: Annotated[list[str], operator.add]
