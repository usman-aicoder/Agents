"""
Day 1 - Exercise 1: Hello LLM
================================
Learn: LangChain basics, LLM calls, prompt templates, chains

A "chain" is a FIXED sequence: Input -> Prompt -> LLM -> Output
This is NOT an agent yet — just the foundation.
"""

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

# --- Step 1: Basic LLM call ---
llm = ChatOllama(model="mistral:7b", temperature=0)

# Simple invocation
response = llm.invoke("What is an AI agent in one sentence?")
print("=== Basic LLM Call ===")
print(response.content)
print()

# --- Step 2: Prompt Templates ---
# Templates let you create reusable prompts with variables
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful teacher who explains concepts simply."),
    ("human", "Explain {topic} in {num_sentences} sentences."),
])

# --- Step 3: Chain (Prompt | LLM) ---
# The pipe operator "|" chains components together
# This is called LCEL (LangChain Expression Language)
chain = prompt | llm

response = chain.invoke({
    "topic": "how AI agents work",
    "num_sentences": "3",
})

print("=== Chain Output ===")
print(response.content)
print()

# --- Step 4: Add an output parser ---
from langchain_core.output_parsers import StrOutputParser

chain_with_parser = prompt | llm | StrOutputParser()

# Now returns a plain string instead of a Message object
response = chain_with_parser.invoke({
    "topic": "the difference between a chain and an agent",
    "num_sentences": "3",
})

print("=== With Output Parser ===")
print(response)
print(f"\nType: {type(response)}")  # <class 'str'>
