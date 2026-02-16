"""
Day 3 - Exercise 7: LangGraph Agent (State Machine)
=====================================================
Learn: LangGraph, nodes, edges, state, explicit control flow

Problem with create_react_agent: It's a black box. You give it tools
and it loops. But you can't control WHAT happens between steps,
add custom logic, or branch based on conditions.

Solution: LangGraph — you build the agent loop YOURSELF as a graph.
          Each step is a "node", connections are "edges".

Think of it like a flowchart you design:
  START → classify → (route) → handle_question / handle_task → respond → END
"""

from typing import Annotated, TypedDict
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages


# --- Step 1: Define the State ---
# State is the data that flows through the graph.
# Every node can read from and write to this state.
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]  # Chat history (auto-appends)
    category: str                             # Our custom field: question or task


# --- Step 2: Create the LLM ---
llm = ChatOllama(model="mistral:7b", temperature=0)


# --- Step 3: Define Nodes ---
# Each node is a function that takes state and returns updated state.

def classifier_node(state: AgentState) -> dict:
    """Classify the user's input as a 'question' or a 'task'."""
    last_message = state["messages"][-1].content

    response = llm.invoke([
        SystemMessage(content="Classify the following user message as either 'question' or 'task'. "
                      "A question asks for information. A task asks you to DO something. "
                      "Reply with ONLY the word 'question' or 'task'."),
        HumanMessage(content=last_message),
    ])

    category = response.content.strip().lower()
    # Default to question if the model gives unexpected output
    if "task" in category:
        category = "task"
    else:
        category = "question"

    return {"category": category}


def question_node(state: AgentState) -> dict:
    """Handle questions — give informative answers."""
    response = llm.invoke([
        SystemMessage(content="You are a knowledgeable assistant. Answer the user's question "
                      "clearly and concisely in 2-3 sentences."),
        *state["messages"],
    ])
    return {"messages": [response]}


def task_node(state: AgentState) -> dict:
    """Handle tasks — break them into steps."""
    response = llm.invoke([
        SystemMessage(content="You are a task planner. The user wants to accomplish something. "
                      "Break it down into 3-5 clear, actionable steps. Number each step."),
        *state["messages"],
    ])
    return {"messages": [response]}


def summary_node(state: AgentState) -> dict:
    """Add a summary tag to the response."""
    last_response = state["messages"][-1].content
    category = state["category"]
    summary = f"\n\n[Handled as: {category.upper()}]"
    return {"messages": [AIMessage(content=last_response + summary)]}


# --- Step 4: Define the Router ---
# A router decides which path to take based on state.
def route_by_category(state: AgentState) -> str:
    """Route to question_node or task_node based on classification."""
    if state["category"] == "task":
        return "task_handler"
    return "question_handler"


# --- Step 5: Build the Graph ---
# This is where you wire everything together.

graph = StateGraph(AgentState)

# Add nodes (name → function)
graph.add_node("classifier", classifier_node)
graph.add_node("question_handler", question_node)
graph.add_node("task_handler", task_node)
graph.add_node("summarizer", summary_node)

# Add edges (connections between nodes)
graph.add_edge(START, "classifier")                      # START → classifier
graph.add_conditional_edges("classifier", route_by_category)  # classifier → (route)
graph.add_edge("question_handler", "summarizer")         # question → summarizer
graph.add_edge("task_handler", "summarizer")             # task → summarizer
graph.add_edge("summarizer", END)                        # summarizer → END

# Compile the graph into a runnable agent
agent = graph.compile()

"""
The graph looks like this:

         START
           │
      ┌────▼────┐
      │classifier│
      └────┬────┘
           │
     ┌─────┴──────┐
     │ route_by_  │
     │ category   │
     ▼            ▼
┌─────────┐  ┌────────┐
│question │  │ task   │
│_handler │  │_handler│
└────┬────┘  └───┬────┘
     │           │
     └─────┬─────┘
      ┌────▼────┐
      │summarizer│
      └────┬────┘
           │
          END
"""


# --- Step 6: Test the graph ---
print("=== Test 1: A Question ===")
response = agent.invoke({
    "messages": [HumanMessage(content="What is machine learning?")],
    "category": "",
})
print(response["messages"][-1].content)
print()

print("=== Test 2: A Task ===")
response = agent.invoke({
    "messages": [HumanMessage(content="Help me set up a Python project with FastAPI")],
    "category": "",
})
print(response["messages"][-1].content)
print()

print("=== Test 3: Another Question ===")
response = agent.invoke({
    "messages": [HumanMessage(content="What is the difference between SQL and NoSQL?")],
    "category": "",
})
print(response["messages"][-1].content)
