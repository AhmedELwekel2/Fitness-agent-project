"""
LangGraph workflow for the Fitness AI Agent
"""
from typing import Literal
from langgraph.graph import StateGraph, END
from agents.state import FitnessState
from agents.nodes import AgentNodes
from tools.vector_search import VectorSearch
from tools.embeddings import EmbeddingGenerator


def create_fitness_agent(vector_search: VectorSearch, 
                        embedding_gen: EmbeddingGenerator):
    """
    Create the LangGraph fitness agent workflow
    
    Args:
        vector_search: Initialized VectorSearch instance
        embedding_gen: Initialized EmbeddingGenerator instance
        
    Returns:
        Compiled LangGraph application
    """
    # Initialize nodes
    nodes = AgentNodes(vector_search, embedding_gen)
    
    # Create graph
    workflow = StateGraph(FitnessState)
    
    # Add nodes
    workflow.add_node("classify_intent", nodes.classify_intent)
    workflow.add_node("search_workouts", nodes.search_workouts)
    workflow.add_node("search_nutrition", nodes.search_nutrition)
    workflow.add_node("format_response", nodes.format_response)
    
    # Define routing logic
    def route_after_intent(state: FitnessState) -> Literal["search_workouts", "search_nutrition"]:
        """Route to appropriate search based on intent"""
        intent = state.get("intent", "workout")
        
        if intent == "nutrition":
            return "search_nutrition"
        else:
            return "search_workouts"
    
    # Set entry point
    workflow.set_entry_point("classify_intent")
    
    # Add conditional edges
    workflow.add_conditional_edges(
        "classify_intent",
        route_after_intent,
        {
            "search_workouts": "search_workouts",
            "search_nutrition": "search_nutrition"
        }
    )
    
    # Add edges to formatting
    workflow.add_edge("search_workouts", "format_response")
    workflow.add_edge("search_nutrition", "format_response")
    
    # End after formatting
    workflow.add_edge("format_response", END)
    
    # Compile
    app = workflow.compile()
    
    return app


if __name__ == "__main__":
    print("LangGraph workflow module loaded successfully")
    print("\nWorkflow structure:")
    print("  START → classify_intent")
    print("    ├─ workout → search_workouts → format_response → END")
    print("    └─ nutrition → search_nutrition → format_response → END")
