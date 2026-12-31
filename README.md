# LangGraph Crash Course & Notes (Hinglish)

Yeh README abhi tak ke saare LangGraph concepts, code examples, aur local project ideas ka complete summary hai—Module 1 se Module 4 tak.

---

## Complete LangGraph Syllabus (7 Modules)

1. **Module 1:** Fundamentals & Core Architecture *(Done)*
2. **Module 2:** The Graph API (`StateGraph`, Reducers, Nodes, Edges, `Send`, `Command`) *(Done)*
3. **Module 3:** The Functional API (`@entrypoint`, `@task`, Replay Mechanism) *(Done)*
4. **Module 4:** Tools, `ToolNode` & ReAct Agents *(Done)*
5. **Module 5:** Persistence, Memory (`SqliteSaver`, `Store`), Human-in-the-Loop (`interrupt()`), Time Travel *(Pending)*
6. **Module 6:** Subgraphs & Multi-Agent Architectures (Supervisor, Swarm/Handoffs) *(Pending)*
7. **Module 7:** Streaming, LangGraph Studio, LangSmith & Deployment *(Pending)*

---

## Module 1: Fundamentals & Core Architecture

* **Chain (DAG) vs. Graph (Cyclic):**
  * **LangChain (DAG):** Ek seedhi pipeline (`Step A -> Step B -> Step C`). Ismein peeche mudkar retry ya loop nahi kar sakte.
  * **LangGraph (Cyclic):** Loops support karta hai—agent tab tak sochta, tool chalata, aur khud ko sudharta rehta hai jab tak kaam poora na ho.
* **Stateful Cyclic Agents:**
  * **Stateful:** Agent ke paas ek shared notebook (`State`) hoti hai jo poori conversation, tool results, aur current condition yaad rakhti hai.
  * **Cyclic:** Sahi result aane tak loop mein kaam karta hai.
* **Super-steps Execution Model (Pregel-inspired):**
  * Graph ek baar mein nahi, chhote rounds (**Super-steps**) mein chalta hai:
    1. Active nodes select hote hain.
    2. Ek round ke saare active nodes **parallel** chalte hain aur State ka ek hi clean snapshot padhte hain.
    3. Sabke updates State mein merge hote hain, aur checkpoint save ho sakta hai.
* **Compilation (`.compile()`):**
  * `StateGraph` aapka blueprint (naksha) hai.
  * `.compile()` structural connections validate karta hai (`START` se `END` tak rasta sahi hai ya nahi), checkpointer/memory jodta hai, aur ek runnable object deta hai (`.invoke()` / `.stream()` ke liye).
* **Declarative vs. Imperative:**
  * **Imperative:** Step-by-step instructions dena (jaise normal Python `if/else`, `while`).
  * **Declarative:** Structure aur rules define karna (jaise `StateGraph` mein nodes aur edges batana).

---

## Module 2: The Graph API (`StateGraph`)

### 1. `StateGraph`, State & Reducers
* **`StateGraph`:** Main builder class jismein State schema, Nodes, aur Edges define hote hain.
* **Reducers:** Ye rules decide karte hain ki naya data aane par purani State ke saath kaise merge hoga (overwrite karne ke bajay append/reduce karna).
  * `add_messages`: Chat history mein naye messages jodta hai.
  * `operator.add`: Lists mein naye items append karta hai.

```python
from operator import add
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

class State(TypedDict):
    messages: Annotated[list, add_messages]
    steps_log: Annotated[list[str], add]

def node_one(state: State):
    return {
        "messages": [{"role": "assistant", "content": "Message from Node 1"}],
        "steps_log": ["node_one chala"],
    }

builder = StateGraph(State)
builder.add_node("node_one", node_one)
builder.add_edge(START, "node_one")
builder.add_edge("node_one", END)

graph = builder.compile()
```

### 2. Advanced Control Flow: `Send` aur `Command` (E-Commerce Refund Example)
* **`Send`:** Ek node se multiple parallel tasks/sub-graphs trigger karne ke liye (jaise ek order ke 3 items ko ek saath verify karna).
* **`Command`:** Ek hi node ke andar se **State update + agla node routing (`goto`)** dono ek saath karne ke liye.

```python
from operator import add
from typing import Annotated, Literal, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, Send

class RefundState(TypedDict):
    items: list[str]
    item_results: Annotated[list[str], add]
    status: str

def fan_out_items(state: RefundState):
    return [Send("verify_item", {"item": item}) for item in state["items"]]

def verify_item(data: dict):
    return {"item_results": [f"{data['item']}: eligible"]}

def refund_decision(state: RefundState) -> Command[Literal["process_payment", "human_support"]]:
    if len(state["item_results"]) <= 2:
        return Command(update={"status": "approved"}, goto="process_payment")
    return Command(update={"status": "needs_review"}, goto="human_support")
```

---

## Module 3: The Functional API

* **Kya & Kyun:** Bina `StateGraph` banaye normal Python (`if/else`, `for`, `while`) mein `@entrypoint` aur `@task` decorators lagakar Memory aur Pause/Resume features paana.
* **Replay Mechanism:** Agar workflow beech mein fail ho (jaise payment gateway down ho), toh same `thread_id` par dobara chalane par pichle completed `@task` (inventory, policy check) **dobara run nahi hote**—unke saved results checkpoint se uthkar seedha failed step dobara chalta hai.

```python
from langgraph.func import entrypoint, task
from langgraph.checkpoint.memory import MemorySaver

@task
def check_inventory(order_id: str) -> bool:
    return True

@task
def check_policy(order_id: str) -> bool:
    return True

@task
def process_payment(order_id: str) -> str:
    return f"Refund done for {order_id}"

@entrypoint(checkpointer=MemorySaver())
def refund_workflow(order_id: str):
    if check_inventory(order_id).result() and check_policy(order_id).result():
        return process_payment(order_id).result()
```

---

## Module 4: Tools, `ToolNode` & ReAct Agents

* **`@tool`:** Python function ko LLM ke liye tool banata hai.
* **`.bind_tools(tools)`:** LLM ko batata hai ki kaun-se tools available hain.
* **`ToolNode(tools)`:** Built-in node jo LLM ke maange hue tool ko run karke result `messages` mein daalta hai.
* **`tools_condition`:** Check karta hai ki LLM ne tool call maanga hai ya final answer de diya (`tools` vs `END`).

```python
from typing import Annotated, TypedDict
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]

@tool
def check_order_status(order_id: str) -> str:
    """Order ka current status aur amount batata hai."""
    return "ORD-101: Delivered, Rs 1200, Return Window: Open"

@tool
def initiate_refund(order_id: str, amount: int) -> str:
    """Order ka refund process karta hai."""
    return f"Refund of Rs {amount} initiated for {order_id}."

tools = [check_order_status, initiate_refund]
llm = ChatOpenAI(model="gpt-4o-mini").bind_tools(tools)

def agent_node(state: AgentState):
    return {"messages": [llm.invoke(state["messages"])]}

builder = StateGraph(AgentState)
builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)
builder.add_edge("tools", "agent")

graph = builder.compile()
```

---

## Local Project Ideas (Shuruat ke Liye)

1. **Local Notes & PDF Q&A Assistant (Agentic RAG)** — *Beginner*
   * Local Ollama + ChromaDB/FAISS ke saath PDF/Markdown search aur query rewrite loop.
2. **E-Commerce Support & Refund Agent (HIL)** — *Beginner–Intermediate*
   * `ToolNode` + `SqliteSaver` + `interrupt()` high-value refund approval ke liye.
3. **Multi-Agent Research & Content Writer** — *Intermediate* *(Selected!)*
   * **Agents:** `Researcher` -> `Writer` -> `Reviewer` (feedback loop jab tak quality score target tak na pahunche).
   * **Local LLM Note:** Bina kisi paid API key ke **Ollama** par **Qwen 9B** (ya **Qwen 3.5B** lightweight testing ke liye) `langchain-ollama` (`ChatOllama`) ke saath aasani se chal sakta hai!
