"""
State definitions for the Fitness AI Agent using LangGraph
"""
from typing import TypedDict, List, Optional, Dict
from langgraph.graph import MessagesState


class FitnessState(MessagesState):
    """
    State for the fitness AI agent
    Extends MessagesState to include conversation history
    """
    # User query
    query: str
    
    # Intent classification
    intent: Optional[str]  # "workout" or "nutrition"
    
    # Search results
    workout_results: Optional[List[Dict]]
    nutrition_results: Optional[List[Dict]]
    
    # Distances/scores
    distances: Optional[List[float]]
    
    # Final formatted response
    response: str
    
    # Additional filters (optional)
    filters: Optional[Dict]  # e.g., {"equipment": "dumbbells", "level": "beginner"}
