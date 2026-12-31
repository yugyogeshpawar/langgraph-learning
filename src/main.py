"""
src/main.py
Entry point to run the Multi-Agent Research & Content Writer workflow with live streaming.
Run with: python -m src.main "Your Topic Here"
"""

import sys

from src.graph import graph


def main() -> None:
    topic = " ".join(sys.argv[1:]).strip() or "How LangGraph Cyclic Agents Work"
    print(f"Starting workflow for topic: {topic}\n", flush=True)

    initial_state = {
        "topic": topic,
        "revision_count": 0,
        "review_count": 0,
        "logs": [],
    }

    current_node = None
    thinking_started = False
    final_state: dict = {}
    all_logs: list[str] = []

    # Stream both token-by-token LLM output ("messages") and node state updates ("updates")
    for mode, payload in graph.stream(initial_state, stream_mode=["updates", "messages"]):
        if mode == "messages":
            chunk, meta = payload
            node = meta.get("langgraph_node", "")

            if node and node != current_node:
                print(f"\n\n=== [{node.upper()}] ===", flush=True)
                current_node = node
                thinking_started = False

            # Show a subtle dot stream while Qwen is thinking, then stream actual tokens
            if getattr(chunk, "content", ""):
                if thinking_started:
                    print()
                    thinking_started = False
                print(chunk.content, end="", flush=True)
            elif getattr(chunk, "additional_kwargs", {}).get("reasoning_content"):
                if not thinking_started:
                    print("Thinking", end="", flush=True)
                    thinking_started = True
                print(".", end="", flush=True)

        elif mode == "updates":
            for node_name, update in payload.items():
                if not isinstance(update, dict):
                    continue
                for log in update.get("logs", []):
                    print(f"\n>> {log}", flush=True)
                    all_logs.append(log)
                final_state.update(update)

    print("\n\n=== Summary ===")
    for log in all_logs:
        print(f"- {log}")

    print(
        f"\nFinal Score: {final_state.get('score')}/10 | "
        f"Writer runs: {final_state.get('revision_count', 0)} | "
        f"Reviewer runs: {final_state.get('review_count', 0)}"
    )
    print("\n=== Final Draft ===\n")
    print(final_state.get("draft", ""))


if __name__ == "__main__":
    main()
