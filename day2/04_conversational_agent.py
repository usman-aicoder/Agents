"""
Day 2 - Exercise 4: Conversational Agent with Memory
======================================================
Learn: How agents remember past messages, memory types, chat history

Problem: In Exercise 2, every agent.invoke() was a fresh start.
         The agent had NO idea what you asked before.

Solution: Memory — we store past messages and send them with every new request.
"""

from langchain_ollama import ChatOllama
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver

# --- Step 1: Create agent with memory ---
llm = ChatOllama(model="mistral:7b", temperature=0)
search = DuckDuckGoSearchRun()
tools = [search]

# MemorySaver stores conversation history in RAM
# It keeps track of ALL messages per "thread"
memory = MemorySaver()

agent = create_react_agent(llm, tools, checkpointer=memory)

# --- Step 2: Chat with a thread_id ---
# thread_id groups messages into a conversation
# Same thread_id = same conversation = agent remembers
config = {"configurable": {"thread_id": "my-first-chat"}}

# First message
print("=== Message 1 ===")
response = agent.invoke(
    {"messages": [HumanMessage(content="My name is Usman and I'm learning AI agents.")]},
    config=config,
)
print(response["messages"][-1].content)
print()

# Second message — the agent should remember your name
print("=== Message 2 ===")
response = agent.invoke(
    {"messages": [HumanMessage(content="What is my name and what am I learning?")]},
    config=config,
)
print(response["messages"][-1].content)
print()

# Third message — ask it to search something
print("=== Message 3 ===")
response = agent.invoke(
    {"messages": [HumanMessage(content="Search for what LangGraph is.")]},
    config=config,
)
print(response["messages"][-1].content)
print()

# --- Step 3: Different thread = different conversation ---
# This is a BRAND NEW conversation — agent knows nothing
different_config = {"configurable": {"thread_id": "another-chat"}}

print("=== Different Thread ===")
response = agent.invoke(
    {"messages": [HumanMessage(content="What is my name?")]},
    config=different_config,
)
print(response["messages"][-1].content)
print()

# --- Step 4: Print full conversation history ---
print("=== Full History (my-first-chat) ===")
state = agent.get_state(config)
for msg in state.values["messages"]:
    role = msg.type.upper()
    content = msg.content[:150] if msg.content else "(tool call)"
    print(f"  [{role}]: {content}")
