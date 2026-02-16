"""
Day 3 - Exercise 9: RAG Agent (Retrieval-Augmented Generation)
================================================================
Learn: RAG, vector stores, embeddings, retrieval tool, grounded answers

Problem: LLMs only know what they were trained on. They can't answer
         questions about YOUR documents, YOUR codebase, YOUR data.

Solution: RAG — before answering, SEARCH your documents first,
          then give the LLM the relevant chunks as context.

Flow:  Question → Search docs → Find relevant chunks → LLM reads chunks → Answers

This is how ChatGPT "knows" your uploaded files — it's RAG.
"""

import os
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.prebuilt import create_react_agent


# --- Step 1: Create sample documents ---
# In real life, these would be PDFs, web pages, database records, etc.
# For learning, we'll create them in code.

documents = [
    Document(
        page_content="""
        LangChain is a framework for building applications powered by large language models (LLMs).
        It provides tools for prompt management, chains, agents, and memory.
        LangChain supports multiple LLM providers including OpenAI, Anthropic, and Ollama.
        The main concept in LangChain is the "chain" — a sequence of components piped together.
        LCEL (LangChain Expression Language) uses the | operator to connect components.
        """,
        metadata={"source": "langchain_docs", "topic": "langchain"},
    ),
    Document(
        page_content="""
        LangGraph is a library for building stateful, multi-agent applications with LLMs.
        It extends LangChain with a graph-based approach where nodes are functions and edges are connections.
        LangGraph uses a State object that flows through the graph.
        Key concepts: StateGraph, nodes, edges, conditional edges, and checkpointers.
        LangGraph is ideal for complex workflows that need branching, loops, and human-in-the-loop.
        """,
        metadata={"source": "langgraph_docs", "topic": "langgraph"},
    ),
    Document(
        page_content="""
        AI Agents are LLM-powered systems that can reason, plan, and take actions using tools.
        The most common pattern is ReAct: Reason, Act, Observe, Repeat.
        Agents decide which tools to use based on the tool's name and description.
        Unlike chains, agents have dynamic control flow — the LLM decides the next step.
        Popular agent frameworks include LangChain, CrewAI, AutoGen, and LangGraph.
        """,
        metadata={"source": "agent_guide", "topic": "agents"},
    ),
    Document(
        page_content="""
        Vector databases store data as high-dimensional vectors (embeddings).
        Embeddings convert text into numbers that capture meaning.
        Similar texts have similar vectors — this enables semantic search.
        Popular vector stores: FAISS (local), ChromaDB (local), Pinecone (cloud), Weaviate (cloud).
        FAISS is developed by Meta and is great for local development — no server needed.
        """,
        metadata={"source": "vectordb_guide", "topic": "vector_stores"},
    ),
    Document(
        page_content="""
        RAG (Retrieval-Augmented Generation) is a technique that combines retrieval with generation.
        Step 1: Convert documents into embeddings and store in a vector database.
        Step 2: When a question comes in, convert it to an embedding and find similar documents.
        Step 3: Pass the retrieved documents as context to the LLM.
        Step 4: The LLM generates an answer grounded in the retrieved documents.
        RAG reduces hallucination because the LLM answers based on real data, not just training.
        """,
        metadata={"source": "rag_guide", "topic": "rag"},
    ),
]


# --- Step 2: Split documents into chunks ---
# Large documents need to be split into smaller pieces for better retrieval.
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,       # Max characters per chunk
    chunk_overlap=50,     # Overlap between chunks so context isn't lost
)

chunks = text_splitter.split_documents(documents)
print(f"Split {len(documents)} documents into {len(chunks)} chunks")


# --- Step 3: Create embeddings and vector store ---
# Embeddings turn text into vectors (lists of numbers).
# We use Ollama's embedding model — runs locally, no API key.
embeddings = OllamaEmbeddings(model="mistral:7b")

# FAISS stores the vectors and enables fast similarity search
vector_store = FAISS.from_documents(chunks, embeddings)
print("Vector store created with FAISS")


# --- Step 4: Test retrieval directly ---
print("\n=== Direct Retrieval Test ===")
results = vector_store.similarity_search("What is RAG?", k=2)
for i, doc in enumerate(results, 1):
    print(f"\nResult {i} (source: {doc.metadata['source']}):")
    print(f"  {doc.page_content[:150]}...")


# --- Step 5: Create a retrieval tool for the agent ---
# Wrap the vector store search as a tool the agent can use.
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

@tool
def search_knowledge_base(query: str) -> str:
    """Search the knowledge base for information about LangChain, LangGraph, agents, RAG, and vector stores.
    Use this tool to find relevant information before answering questions.

    Args:
        query: The search query describing what information you need
    """
    docs = retriever.invoke(query)
    results = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        results.append(f"[Source: {source}]\n{doc.page_content.strip()}")
    return "\n\n---\n\n".join(results)


# --- Step 6: Create RAG Agent ---
llm = ChatOllama(model="mistral:7b", temperature=0)

system_prompt = """You are a helpful assistant that answers questions using the knowledge base.
ALWAYS search the knowledge base first before answering.
Base your answers ONLY on the information found in the knowledge base.
If the knowledge base doesn't have the answer, say so — don't make things up.
Cite the source when possible."""

rag_agent = create_react_agent(llm, [search_knowledge_base], prompt=system_prompt)


# --- Step 7: Test the RAG agent ---
queries = [
    "What is the difference between LangChain and LangGraph?",
    "How does RAG work? Explain the steps.",
    "What are some popular vector databases?",
    "What is the ReAct pattern in AI agents?",
]

for query in queries:
    print(f"\n{'='*60}")
    print(f"Q: {query}")
    print(f"{'='*60}")

    response = rag_agent.invoke({"messages": [HumanMessage(content=query)]})

    # Show tool usage
    for msg in response["messages"]:
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            print(f"[Used tool: {msg.tool_calls[0]['name']}]")

    print(f"\nA: {response['messages'][-1].content}")
