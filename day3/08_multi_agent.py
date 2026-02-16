"""
Day 3 - Exercise 8: Multi-Agent System (Researcher + Writer)
==============================================================
Learn: Multiple agents collaborating, agent handoff, orchestration

Instead of ONE agent doing everything, you split the work:
  - Researcher agent: finds information using search
  - Writer agent: takes research and writes a polished article

This is like a team: one person researches, another writes.
The "supervisor" graph decides who goes next.
"""

from typing import Annotated, TypedDict
from langchain_ollama import ChatOllama
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import create_react_agent


# --- Step 1: Define shared state ---
class MultiAgentState(TypedDict):
    messages: Annotated[list, add_messages]
    research: str       # Research findings stored here
    article: str        # Final written article stored here
    topic: str          # The topic to research and write about


# --- Step 2: Create the Researcher Agent ---
llm = ChatOllama(model="mistral:7b", temperature=0)
search = DuckDuckGoSearchRun()


def researcher_node(state: MultiAgentState) -> dict:
    """The researcher searches the web and compiles findings."""
    topic = state["topic"]
    print(f"  [Researcher] Searching for: {topic}")

    # Use search tool directly
    search_results = search.invoke(topic)

    # Ask LLM to summarize the research
    response = llm.invoke([
        SystemMessage(content="You are a research assistant. Summarize the following search results "
                      "into clear, organized bullet points. Focus on key facts and data."),
        HumanMessage(content=f"Topic: {topic}\n\nSearch Results:\n{search_results}"),
    ])

    research = response.content
    print(f"  [Researcher] Done. Found {len(research)} chars of research.")

    return {
        "research": research,
        "messages": [AIMessage(content=f"[Researcher]: Completed research on '{topic}'")],
    }


# --- Step 3: Create the Writer Agent ---
def writer_node(state: MultiAgentState) -> dict:
    """The writer takes research and produces a polished short article."""
    topic = state["topic"]
    research = state["research"]
    print(f"  [Writer] Writing article on: {topic}")

    response = llm.invoke([
        SystemMessage(content="You are a professional writer. Using the research provided, "
                      "write a short, engaging article (3-4 paragraphs). "
                      "Make it informative and easy to read. Include a title."),
        HumanMessage(content=f"Topic: {topic}\n\nResearch:\n{research}"),
    ])

    article = response.content
    print(f"  [Writer] Done. Wrote {len(article)} chars.")

    return {
        "article": article,
        "messages": [AIMessage(content=f"[Writer]: Completed article on '{topic}'")],
    }


# --- Step 4: Create the Editor/Review Agent ---
def editor_node(state: MultiAgentState) -> dict:
    """The editor reviews and improves the article."""
    article = state["article"]
    print(f"  [Editor] Reviewing article...")

    response = llm.invoke([
        SystemMessage(content="You are an editor. Review the article below. "
                      "Fix any issues and add a brief 1-sentence verdict at the end: "
                      "'Editor verdict: ...'. Return the full improved article."),
        HumanMessage(content=article),
    ])

    final_article = response.content
    print(f"  [Editor] Done.")

    return {
        "article": final_article,
        "messages": [AIMessage(content=final_article)],
    }


# --- Step 5: Build the Multi-Agent Graph ---
graph = StateGraph(MultiAgentState)

# Add agent nodes
graph.add_node("researcher", researcher_node)
graph.add_node("writer", writer_node)
graph.add_node("editor", editor_node)

# Wire them: START → researcher → writer → editor → END
graph.add_edge(START, "researcher")
graph.add_edge("researcher", "writer")
graph.add_edge("writer", "editor")
graph.add_edge("editor", END)

"""
The pipeline:

  START → [Researcher] → [Writer] → [Editor] → END
              │               │           │
          searches web    writes article  reviews & improves
          saves research  from research   final quality check
"""

multi_agent = graph.compile()


# --- Step 6: Run the multi-agent system ---
print("=" * 60)
print("Multi-Agent Article Generator")
print("=" * 60)
print()

result = multi_agent.invoke({
    "messages": [HumanMessage(content="Write me an article")],
    "research": "",
    "article": "",
    "topic": "AI Agents and how they are changing software development in 2026",
})

print()
print("=" * 60)
print("FINAL ARTICLE")
print("=" * 60)
print(result["article"])
print()

# --- Step 7: Try a different topic ---
print("=" * 60)
print("Second Article")
print("=" * 60)
print()

result2 = multi_agent.invoke({
    "messages": [HumanMessage(content="Write me an article")],
    "research": "",
    "article": "",
    "topic": "Python vs JavaScript for backend development",
})

print()
print("=" * 60)
print("FINAL ARTICLE")
print("=" * 60)
print(result2["article"])
