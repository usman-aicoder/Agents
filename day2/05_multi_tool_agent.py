"""
Day 2 - Exercise 5: Multi-Tool Agent
======================================
Learn: Agent with many tools, how the LLM picks the right tool,
       tool descriptions matter, system prompts for agents

When you give an agent multiple tools, the LLM must DECIDE
which tool to use based on the tool's name and description.
Good descriptions = agent picks the right tool.
Bad descriptions = agent gets confused.
"""

import os
from datetime import datetime
from langchain_ollama import ChatOllama
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.prebuilt import create_react_agent

# --- Step 1: Define multiple tools ---

@tool
def calculator(expression: str) -> str:
    """Calculate a math expression and return the result.
    Use this for any arithmetic, percentages, or number crunching.

    Args:
        expression: A math expression like '2+2' or '(100*0.15)+50'
    """
    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return f"{expression} = {result}"
    except Exception as e:
        return f"Error calculating: {e}"


@tool
def get_date_time() -> str:
    """Get today's current date and time. Use when user asks about the date or time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S (%A)")


@tool
def word_counter(text: str) -> str:
    """Count the number of words, characters, and sentences in a given text.

    Args:
        text: The text to analyze
    """
    words = len(text.split())
    chars = len(text)
    sentences = text.count('.') + text.count('!') + text.count('?')
    return f"Words: {words}, Characters: {chars}, Sentences: {sentences}"


@tool
def save_to_file(filename: str, content: str) -> str:
    """Save content to a file in the output/ directory.

    Args:
        filename: Name of the file to save
        content: The text content to write
    """
    output_dir = os.path.join(os.path.dirname(__file__), "output")
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    with open(filepath, "w") as f:
        f.write(content)
    return f"Saved to {filepath}"


# Pre-built tools from LangChain
search = DuckDuckGoSearchRun()
wikipedia = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=500))

# --- Step 2: Create agent with ALL tools + system prompt ---
tools = [calculator, get_date_time, word_counter, save_to_file, search, wikipedia]

llm = ChatOllama(model="mistral:7b", temperature=0)

# System prompt tells the agent WHO it is and HOW to behave
system_prompt = """You are a helpful research assistant. You have access to multiple tools.
Pick the most appropriate tool for each task:
- Use 'wikipedia' for factual/historical questions
- Use 'duckduckgo_search' for recent news or current events
- Use 'calculator' for math
- Use 'get_date_time' for current date/time
- Use 'word_counter' for text analysis
- Use 'save_to_file' to save any output the user wants to keep

Always explain which tool you're using and why."""

agent = create_react_agent(llm, tools, prompt=system_prompt)

# --- Step 3: Test with different types of queries ---
queries = [
    "What is the population of Pakistan according to Wikipedia?",
    "What is 25% of 840 plus 150?",
    "Search for the latest news about AI agents in 2026",
    "Count the words in this text: Artificial intelligence agents can reason and take actions using tools to accomplish complex tasks autonomously.",
    "What day is today?",
]

for i, query in enumerate(queries, 1):
    print(f"{'='*60}")
    print(f"Query {i}: {query}")
    print(f"{'='*60}")
    response = agent.invoke({"messages": [HumanMessage(content=query)]})

    # Show which tools were used
    for msg in response["messages"]:
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            tools_used = [tc["name"] for tc in msg.tool_calls]
            print(f"Tools used: {tools_used}")

    print(f"Answer: {response['messages'][-1].content[:300]}")
    print()
