# Learn AI Agents in 3 Days

A hands-on, beginner-friendly project to learn **AI Agents** from scratch using **LangChain**, **LangGraph**, and local LLMs via **Ollama**.

No cloud API keys needed — everything runs locally with `mistral:7b`.

---

## What Are AI Agents?

An AI Agent is an LLM that can **think, use tools, and take actions** — not just generate text.

```
Chain (fixed):   You ask → LLM answers → Done
Agent (dynamic): You ask → LLM thinks → Uses a tool → Reads result → Thinks again → Answers
```

The core loop: **Reason → Act → Observe → Repeat**

---

## 3-Day Learning Path

### Day 1 — Foundations & First Agent

| Exercise | File | What You Learn |
|----------|------|----------------|
| Hello LLM | `day1/01_hello_llm.py` | LangChain basics, prompt templates, chains (LCEL) |
| First Agent | `day1/02_first_agent.py` | ReAct pattern, tools, how agents decide what to do |
| Custom Tools | `day1/03_custom_tools.py` | Building your own tools with `@tool` decorator |

### Day 2 — Memory, Multi-tool & Conversational Agents

| Exercise | File | What You Learn |
|----------|------|----------------|
| Conversational Agent | `day2/04_conversational_agent.py` | Memory types — buffer, summary, window |
| Multi-tool Agent | `day2/05_multi_tool_agent.py` | Agent with 4-5 tools, how agents pick the right one |
| Structured Output | `day2/06_structured_output.py` | Output parsers, returning JSON/Pydantic models |

### Day 3 — Advanced Patterns & Real-world Agents

| Exercise | File | What You Learn |
|----------|------|----------------|
| LangGraph Agent | `day3/07_langgraph_agent.py` | State machines, nodes, edges, explicit control flow |
| Multi-Agent System | `day3/08_multi_agent.py` | Two agents collaborating (researcher + writer) |
| RAG Agent | `day3/09_rag_agent.py` | Retrieval-augmented generation, vector stores |

---

## Key Concepts

| Concept | Description |
|---------|-------------|
| **LLM** | The brain — does the reasoning |
| **Tool** | A function the LLM can call (search, calculator, API) |
| **Chain** | Fixed pipeline — always same steps, same order |
| **Agent** | Dynamic pipeline — the LLM decides what to do next |
| **ReAct** | Reasoning + Acting pattern (most common agent pattern) |
| **Memory** | How the agent remembers past interactions |
| **LangGraph** | State-machine framework for building complex agent workflows |
| **RAG** | Retrieval-Augmented Generation — search docs before answering |

---

## Setup

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) installed with `mistral:7b` model

```bash
# Pull the model if you haven't already
ollama pull mistral:7b
```

### Installation

```bash
# Clone the repo
git clone https://github.com/usman-aicoder/Agents.git
cd Agents

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Run

```bash
# Activate venv
source venv/bin/activate

# Run exercises in order
python day1/01_hello_llm.py
python day1/02_first_agent.py
python day1/03_custom_tools.py
```

---

## Tech Stack

- **LangChain** — Core framework for LLM apps and agents
- **LangGraph** — State-machine based agent orchestration
- **Ollama** — Run LLMs locally (mistral:7b)
- **DuckDuckGo Search** — Free web search tool (no API key)
- **FAISS / ChromaDB** — Vector stores for RAG
- **Python 3.12**

---

## Project Structure

```
Agents/
├── day1/
│   ├── 01_hello_llm.py          # Chains, prompts, LLM basics
│   ├── 02_first_agent.py         # ReAct agent with search tool
│   └── 03_custom_tools.py        # Build your own tools
├── day2/
│   ├── 04_conversational_agent.py
│   ├── 05_multi_tool_agent.py
│   └── 06_structured_output.py
├── day3/
│   ├── 07_langgraph_agent.py
│   ├── 08_multi_agent.py
│   └── 09_rag_agent.py
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Contributing

This is a learning project — feel free to fork it, improve the exercises, or add new ones. Pull requests are welcome.

---

## License

MIT
