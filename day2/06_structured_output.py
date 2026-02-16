"""
Day 2 - Exercise 6: Structured Output Agent
==============================================
Learn: Getting JSON/structured data from agents, Pydantic models,
       with_structured_output, why structured output matters

Problem: LLMs return free-form text. But your app needs data in a
         specific format (JSON, dict, object) to use programmatically.

Solution: Tell the LLM exactly what structure to return using a Pydantic model.
"""

from typing import Optional
from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

# --- Step 1: Define the output structure with Pydantic ---

# Pydantic models define the SHAPE of your data
# The LLM will try to fill in these fields
class MovieReview(BaseModel):
    """A structured movie review."""
    title: str = Field(description="The name of the movie")
    year: Optional[int] = Field(description="The release year of the movie")
    genre: str = Field(description="The genre of the movie")
    rating: float = Field(description="Rating out of 10")
    summary: str = Field(description="A brief 1-2 sentence summary")
    recommendation: bool = Field(description="Whether you'd recommend this movie")


# --- Step 2: Use with_structured_output (Chain approach) ---
print("=== Structured Output with Chain ===")

llm = ChatOllama(model="mistral:7b", temperature=0)

# This wraps the LLM so it MUST return data matching MovieReview
structured_llm = llm.with_structured_output(MovieReview)

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a movie critic. Analyze the given movie and return a structured review."),
    ("human", "Review the movie: {movie}"),
])

chain = prompt | structured_llm

review = chain.invoke({"movie": "Inception"})

# review is now a MovieReview object, NOT a string
print(f"Title: {review.title}")
print(f"Year: {review.year}")
print(f"Genre: {review.genre}")
print(f"Rating: {review.rating}/10")
print(f"Summary: {review.summary}")
print(f"Recommend: {'Yes' if review.recommendation else 'No'}")
print()

# Convert to dict if needed
print("As dict:", review.model_dump())
print()


# --- Step 3: Multiple structured outputs ---
class TaskExtraction(BaseModel):
    """Extract actionable tasks from a message."""
    tasks: list[str] = Field(description="List of tasks extracted from the text")
    priority: str = Field(description="Overall priority: low, medium, or high")
    deadline_mentioned: bool = Field(description="Whether a deadline was mentioned")


print("=== Task Extraction ===")
structured_llm2 = llm.with_structured_output(TaskExtraction)

prompt2 = ChatPromptTemplate.from_messages([
    ("system", "Extract actionable tasks from the user's message."),
    ("human", "{message}"),
])

chain2 = prompt2 | structured_llm2

result = chain2.invoke({
    "message": "I need to finish the report by Friday, then email it to the team. "
               "Also don't forget to book the meeting room for next Monday's presentation."
})

print(f"Tasks found: {len(result.tasks)}")
for i, task in enumerate(result.tasks, 1):
    print(f"  {i}. {task}")
print(f"Priority: {result.priority}")
print(f"Deadline mentioned: {result.deadline_mentioned}")
print()


# --- Step 4: Structured output as a tool in an agent ---
print("=== Structured Output in Agent ===")

class CityInfo(BaseModel):
    """Information about a city."""
    name: str = Field(description="City name")
    country: str = Field(description="Country the city is in")
    population: str = Field(description="Approximate population")
    known_for: list[str] = Field(description="Top 3 things the city is known for")


@tool
def analyze_city(city_name: str) -> str:
    """Look up information about a city and return structured data.

    Args:
        city_name: Name of the city to analyze
    """
    city_llm = ChatOllama(model="mistral:7b", temperature=0)
    structured = city_llm.with_structured_output(CityInfo)
    result = structured.invoke(f"Give me factual info about the city: {city_name}")
    return (
        f"City: {result.name}\n"
        f"Country: {result.country}\n"
        f"Population: {result.population}\n"
        f"Known for: {', '.join(result.known_for)}"
    )

agent = create_react_agent(llm, [analyze_city])

response = agent.invoke(
    {"messages": [HumanMessage(content="Tell me about Lahore")]}
)
print(response["messages"][-1].content)
