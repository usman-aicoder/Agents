"""
Day 1 - Exercise 2: Your First Agent (ReAct Pattern)
======================================================
Learn: Tools, ReAct pattern, how agents decide what to do

Chain = fixed path:  Input -> LLM -> Output
Agent = dynamic path: Input -> LLM -> (Tool? -> LLM -> Tool? -> LLM ...) -> Output

The agent DECIDES which tool to use and when to stop.
This is the ReAct pattern: Reason -> Act -> Observe -> Repeat
"""

from langchain_ollama import ChatOllama
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent

# --- Step 1: Create the LLM ---
llm = ChatOllama(model="mistral:7b", temperature=0)

# --- Step 2: Define tools ---
# DuckDuckGo search - free, no API key needed
search = DuckDuckGoSearchRun()

# Test the tool directly first
print("=== Direct Tool Call ===")
result = search.invoke("What is LangChain?")
print(result[:200], "...\n")

# --- Step 3: Create a ReAct Agent ---
# This agent can THINK and then DECIDE to use tools
tools = [search]

agent = create_react_agent(llm, tools)

# --- Step 4: Run the agent ---
print("=== Agent Response ===")
response = agent.invoke(
    {"messages": [HumanMessage(content="What is LangGraph and how is it different from LangChain?")]}
)

# Print the final response
for msg in response["messages"]:
    print(f"[{msg.type}]: {msg.content[:300]}")
    if hasattr(msg, "tool_calls") and msg.tool_calls:
        print(f"  -> Tool calls: {[tc['name'] for tc in msg.tool_calls]}")
    print()

# --- Step 5: Try another query that needs search ---
print("=== Another Query ===")
response = agent.invoke(
    {"messages": [HumanMessage(content="What are the latest AI agent frameworks in 2026?")]}
)

final_msg = response["messages"][-1]
print(final_msg.content)
