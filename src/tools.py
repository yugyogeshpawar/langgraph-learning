"""
src/tools.py
Defines external tools for the Researcher agent using LangChain's @tool decorator.
"""

from duckduckgo_search import DDGS
from langchain_core.tools import tool


@tool
def web_search(query: str) -> str:
    """Searches DuckDuckGo on the web for up-to-date information on a topic."""
    try:
        # Fetch the top 5 text search results from DuckDuckGo
        results = list(DDGS().text(query, max_results=5))
        if not results:
            return "No search results found."

        # Format each result's title, snippet, and URL into a clean string
        formatted = []
        for i, item in enumerate(results, start=1):
            title = item.get("title", "No title")
            body = item.get("body", "")
            href = item.get("href", "")
            formatted.append(f"{i}. {title}\n   {body}\n   Source: {href}")

        return "\n\n".join(formatted)
    except Exception as e:
        # Return the error as text so the agent handles network/rate-limit issues gracefully
        return f"Search error: {e}"


# Exported tool list for the Researcher agent
tools = [web_search]
