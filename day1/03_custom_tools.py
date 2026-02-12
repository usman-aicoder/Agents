"""
Day 1 - Exercise 3: Custom Tools
==================================
Learn: How to create your own tools, @tool decorator, agent with custom tools

Tools are just Python functions with a description.
The LLM reads the description to decide WHEN to use each tool.
"""

import os
import json
from datetime import datetime
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent

load_dotenv()

# --- Step 1: Create custom tools using @tool decorator ---

@tool
def get_current_time() -> str:
    """Get the current date and time. Use this when the user asks about the current time or date."""
    now = datetime.now()
    return now.strftime("%Y-%m-%d %H:%M:%S (%A)")


@tool
def calculate(expression: str) -> str:
    """Evaluate a math expression. Use this for any mathematical calculations.

    Args:
        expression: A mathematical expression like '2 + 2' or '100 * 0.15'
    """
    try:
        # Using eval with restricted builtins for safety
        result = eval(expression, {"__builtins__": {}}, {})
        return str(result)
    except Exception as e:
        return f"Error: {e}"


@tool
def read_file(filepath: str) -> str:
    """Read the contents of a text file.

    Args:
        filepath: Path to the file to read
    """
    try:
        with open(filepath, "r") as f:
            return f.read()
    except FileNotFoundError:
        return f"File not found: {filepath}"
    except Exception as e:
        return f"Error reading file: {e}"


@tool
def save_note(filename: str, content: str) -> str:
    """Save a note to a text file in the notes/ directory.

    Args:
        filename: Name of the file (without path)
        content: Text content to save
    """
    notes_dir = os.path.join(os.path.dirname(__file__), "notes")
    os.makedirs(notes_dir, exist_ok=True)
    filepath = os.path.join(notes_dir, filename)
    with open(filepath, "w") as f:
        f.write(content)
    return f"Note saved to {filepath}"


# --- Step 2: Register tools with the agent ---
tools = [get_current_time, calculate, read_file, save_note]

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
agent = create_react_agent(llm, tools)

# --- Step 3: Test the agent with different queries ---
queries = [
    "What time is it right now?",
    "What is 15% tip on a $85.50 dinner bill?",
    "Calculate the compound interest on $1000 at 5% annual rate for 3 years. Formula: 1000 * (1.05 ** 3)",
    "Save a note called 'learning.txt' with the content: 'Day 1 of learning AI agents - built my first custom tools!'",
]

for query in queries:
    print(f"Q: {query}")
    response = agent.invoke({"messages": [HumanMessage(content=query)]})
    final = response["messages"][-1]
    print(f"A: {final.content}\n")
    print("-" * 60)
    print()
