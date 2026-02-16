"""
LangGraph nodes for the Fitness AI Agent
"""
from typing import Dict, Any
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from agents.state import FitnessState
from tools.vector_search import VectorSearch
from tools.embeddings import EmbeddingGenerator
from config.config import Config


class AgentNodes:
    """Nodes for the LangGraph fitness agent workflow"""
    
    def __init__(self, vector_search: VectorSearch, embedding_gen: EmbeddingGenerator):
        """
        Initialize agent nodes
        
        Args:
            vector_search: VectorSearch instance with loaded indices
            embedding_gen: EmbeddingGenerator instance
        """
        # Initialize Groq LLM
        self.llm = ChatOpenAI(
            model=Config.MODEL_NAME,
            temperature=Config.TEMPERATURE,
            max_tokens=Config.MAX_TOKENS,
            api_key=Config.GROQ_API_KEY,
            base_url=Config.GROQ_API_BASE
        )
        
        self.vector_search = vector_search
        self.embedding_gen = embedding_gen
    
    def classify_intent(self, state: FitnessState) -> Dict[str, Any]:
        """
        Classify user intent as workout or nutrition query
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with intent
        """
        query = state["query"]
        
        # Use LLM to classify
        system_msg = """You are an intent classifier for a fitness assistant.
        Classify the user's query into one of these categories:
        - "workout": User wants exercise recommendations
        - "nutrition": User wants food/nutrition information
        
        Respond with ONLY the category name, nothing else."""
        
        response = self.llm.invoke([
            SystemMessage(content=system_msg),
            HumanMessage(content=f"Query: {query}")
        ])
        
        intent = response.content.strip().lower()
        
        # Default to workout if unclear
        if intent not in ["workout", "nutrition"]:
            intent = "workout"
        
        print(f"Classified intent: {intent}")
        
        return {
            "intent": intent,
            "messages": [AIMessage(content=f"Intent: {intent}")]
        }
    
    def search_workouts(self, state: FitnessState) -> Dict[str, Any]:
        """
        Search for relevant workouts
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with workout results
        """
        query = state["query"]
        
        print(f"Searching workouts for: {query}")
        
        # Generate query embedding
        query_emb = self.embedding_gen.embed_query(query)
        
        # Search
        results_df, distances = self.vector_search.search_workouts(query_emb)
        
        # Convert to dict
        results = results_df.to_dict('records')
        
        print(f"Found {len(results)} workout results")
        
        return {
            "workout_results": results,
            "distances": distances,
            "messages": [AIMessage(content=f"Found {len(results)} workouts")]
        }
    
    def search_nutrition(self, state: FitnessState) -> Dict[str, Any]:
        """
        Search for relevant nutrition items
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with nutrition results
        """
        query = state["query"]
        
        print(f"Searching nutrition for: {query}")
        
        if not Config.ENABLE_NUTRITION:
            return {
                "nutrition_results": [],
                "response": "Nutrition search is not enabled. Please enable it in config.",
                "messages": [AIMessage(content="Nutrition disabled")]
            }
        
        # Generate query embedding
        query_emb = self.embedding_gen.embed_query(query)
        
        # Search
        try:
            results_df, distances = self.vector_search.search_nutrition(query_emb)
            results = results_df.to_dict('records')
            print(f"Found {len(results)} nutrition results")
        except ValueError:
            results = []
            distances = []
            print("Nutrition index not available")
        
        return {
            "nutrition_results": results,
            "distances": distances,
            "messages": [AIMessage(content=f"Found {len(results)} items")]
        }
    
    def format_response(self, state: FitnessState) -> Dict[str, Any]:
        """
        Format results into a natural language response
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with formatted response
        """
        intent = state["intent"]
        query = state["query"]
        
        if intent == "workout":
            results = state.get("workout_results", [])
            
            if not results:
                response = "I couldn't find any workouts matching your query. Try rephrasing!"
            else:
                # Create context for LLM
                context = "Exercise recommendations:\n\n"
                for i, ex in enumerate(results, 1):
                    context += f"{i}. {ex['exercise_name']}\n"
                    context += f"   - Muscle Group: {ex['muscle_group']}\n"
                    context += f"   - Equipment: {ex['equipment']}\n"
                    context += f"   - Difficulty: {ex['difficulty']}\n"
                    if ex.get('description'):
                        context += f"   - Description: {ex['description'][:100]}...\n"
                    context += "\n"
                
                # Generate natural response
                prompt = f"""Based on these workout recommendations, create a friendly, 
                helpful response for the user who asked: "{query}"
                
                {context}
                
                Format the response with emojis and make it engaging. Be concise but informative."""
                
                llm_response = self.llm.invoke([HumanMessage(content=prompt)])
                response = llm_response.content
        
        else:  # nutrition
            results = state.get("nutrition_results", [])
            
            if not results:
                response = "I couldn't find nutrition information. Nutrition search may not be enabled."
            else:
                context = "Nutrition recommendations:\n\n"
                for i, food in enumerate(results, 1):
                    context += f"{i}. {food.get('product_name', 'Unknown')}\n"
                    if 'energy_100g' in food:
                        context += f"   - Calories: {food['energy_100g']} per 100g\n"
                    if 'proteins_100g' in food:
                        context += f"   - Protein: {food['proteins_100g']}g per 100g\n"
                    context += "\n"
                
                prompt = f"""Based on this nutrition information, create a helpful response 
                for the user who asked: "{query}"
                
                {context}
                
                Make it friendly and informative."""
                
                llm_response = self.llm.invoke([HumanMessage(content=prompt)])
                response = llm_response.content
        
        print(f"Formatted response")
        
        return {
            "response": response,
            "messages": [AIMessage(content=response)]
        }


if __name__ == "__main__":
    print("Agent nodes module loaded successfully")
