* [ ]

# Multi-Agent Research & Content Writer — Project Guide

A step-by-step guide to building your first multi-agent LangGraph project locally using **Ollama (`qwen3.5:9b`)** and the concepts from **Modules 1–4** in [README.md](./README.md).

---

## 1. Environment Setup

Your virtual environment (`.venv`) is already created with Python 3.11.15. Run these commands in your terminal:

```bash
# 1. Activate the virtual environment
source .venv/bin/activate

# 2. Install required packages
uv pip install langgraph langchain-ollama langchain-core pydantic duckduckgo-search

# 3. Verify Ollama & your local model
ollama list
```

> **Note:** Make sure `qwen3.5:9b` appears in `ollama list`. If Ollama isn't running in the background, start it with `ollama serve` in a separate terminal.

---

## 2. Project Architecture

You will build a cyclic 3-agent workflow:

```text
START ──▶ Researcher ──▶ Writer ──▶ Reviewer ──▶ (score >= 8 or revisions >= 3) ──▶ END
                           ▲            │
                           └────────────┘ (score < 8: revise with feedback)
```

### How It Maps to Modules 1–4

* **Module 1 (Cyclic Graph & Super-steps):** `Writer` ↔ `Reviewer` forms a feedback loop until quality passes or max revisions are reached.
* **Module 2 (`StateGraph`, Reducers, `Command`):** Shared `State` tracks `topic`, `research_notes`, `draft`, `feedback`, `score`, and `revision_count`.
* **Module 4 (`@tool` & `ToolNode`):** `Researcher` uses a search tool (e.g., DuckDuckGo or local file reader) to gather facts before passing notes to `Writer`.

---

## 3. Recommended File Structure

```text
langgraph-learning/
├── .venv/               # Virtual environment (already created)
├── README.md            # Your LangGraph notes (Modules 1-4)
├── PROJECT_GUIDE.md     # This guide
└── src/
    ├── __init__.py
    ├── state.py         # Graph State schema (TypedDict + reducers)
    ├── tools.py         # @tool functions for Researcher
    ├── nodes.py         # Researcher, Writer, Reviewer nodes
    ├── graph.py         # StateGraph wiring + .compile()
    └── main.py          # Entry script to run the graph
```

---

## 4. Step-by-Step Build Checklist

### Step 1: Define `State` (`src/state.py`)

Keep `State` focused so `qwen3.5:9b` only sees what it needs at each step:

* `topic: str` — Input topic from the user
* `research_notes: str` — Findings gathered by `Researcher`
* `draft: str` — Current article/content written by `Writer`
* `feedback: str` — Critique from `Reviewer`
* `score: int` — Quality score (1–10) from `Reviewer`
* `revision_count: int` — Loop counter (cap at `3` to prevent infinite loops)
* `logs: Annotated[list[str], operator.add]` — Execution trace using a reducer

### Step 2: Create Tools (`src/tools.py`)

* Define a `@tool` for web search (using `duckduckgo-search`) and/or a `@tool` to read local `.md`/`.txt` notes.
* Keep tool docstrings short and explicit so `qwen3.5:9b` calls them reliably.

### Step 3: Build the 3 Agent Nodes (`src/nodes.py`)

Initialize the local model once:

```python
from langchain_ollama import ChatOllama

llm = ChatOllama(model="qwen3.5:9b", temperature=0.3)
```

1. **`researcher_node`:** Binds the search tool (`llm.bind_tools(tools)`), gathers key facts on `state["topic"]`, and saves a clean summary into `research_notes`.
2. **`writer_node`:** Reads `research_notes` (and `feedback` if `revision_count > 0`) to write or improve `draft`, and increments `revision_count`.
3. **`reviewer_node`:** Uses `llm.with_structured_output(ReviewResult)` with a simple Pydantic model (`score: int`, `feedback: str`) to evaluate `draft`.

### Step 4: Wire the Graph (`src/graph.py`)

* Add `researcher`, `writer`, and `reviewer` nodes to `StateGraph(State)`.
* Connect `START -> researcher -> writer -> reviewer`.
* Add a conditional edge after `reviewer`:
  * If `state["score"] >= 8` or `state["revision_count"] >= 3` → `END`
  * Otherwise → `"writer"`

### Step 5: Run & Test (`src/main.py`)

* Invoke `graph.invoke({"topic": "How LangGraph Cyclic Agents Work", "revision_count": 0, "logs": []})`.
* Print `logs`, final `score`, and `draft` to see each super-step in action.

---

## 5. Guardrails for `qwen3.5:9b`

* **Keep prompts concise:** Pass `research_notes` and `feedback` directly instead of dumping full conversation history.
* **Always cap revisions:** Keep `revision_count >= 3` as your safety exit.
* **Structured output fallback:** If `with_structured_output` ever struggles on a strict schema, keep the Pydantic class to just 2 fields (`score: int`, `feedback: str`).

---

## 6. Next Steps (After This Project)

Once this works, you'll be ready for **Module 5** from [README.md](./README.md):

* Add `SqliteSaver` for persistent memory across runs.
* Add `interrupt()` (Human-in-the-Loop) before publishing the final draft.
