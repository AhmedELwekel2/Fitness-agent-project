"""
Main application for the Fitness AI Agent
"""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from agents.graph import create_fitness_agent
from agents.state import FitnessState
from tools.data_loader import DataLoader
from tools.embeddings import EmbeddingGenerator
from tools.vector_search import VectorSearch
from config.config import Config
import torch
import os


class FitnessAgent:
    """Main Fitness AI Agent application"""
    
    def __init__(self, use_existing_embeddings: bool = True):
        """
        Initialize the fitness agent
        
        Args:
            use_existing_embeddings: Load existing embeddings if available
        """
        print("=" * 60)
        print("🏋️  Fitness AI Agent - Initializing")
        print("=" * 60)
        
        # Check API key
        if not Config.GROQ_API_KEY:
            print("\n❌ Error: GROQ_API_KEY not found!")
            print("Please set your Groq API key in the .env file")
            print("Get one for FREE at: https://console.groq.com")
            sys.exit(1)
        
        # Initialize components
        self.data_loader = DataLoader()
        self.embedding_gen = EmbeddingGenerator()
        self.vector_search = VectorSearch()
        
        # Load data and build indices
        self._setup(use_existing_embeddings)
        
        # Create agent
        self.app = create_fitness_agent(self.vector_search, self.embedding_gen)
        
        print("\n" + "=" * 60)
        print("✅ Agent Ready!")
        print("=" * 60 + "\n")
    
    def _setup(self, use_existing: bool):
        """Setup data, embeddings, and indices"""
        
        # Load workout data
        print("\n📊 Loading workout data...")
        workout_df = self.data_loader.load_workout_data()
        
        # Check for existing embeddings
        embeddings_exist = os.path.exists(Config.WORKOUT_EMBEDDINGS_PATH)
        
        if use_existing and embeddings_exist:
            print("\n📥 Loading existing embeddings...")
            workout_embeddings = self.embedding_gen.load_embeddings(
                Config.WORKOUT_EMBEDDINGS_PATH
            )
        else:
            print("\n🔄 Generating embeddings (this may take a minute)...")
            workout_texts = self.data_loader.create_workout_texts(workout_df)
            workout_embeddings = self.embedding_gen.generate_embeddings(
                workout_texts, 
                show_progress=True
            )
            
            # Save for future use
            print("\n💾 Saving embeddings for faster loading next time...")
            self.embedding_gen.save_embeddings(
                workout_embeddings,
                Config.WORKOUT_EMBEDDINGS_PATH
            )
        
        # Build FAISS index
        print("\n🔍 Building search index...")
        self.vector_search.build_workout_index(workout_embeddings, workout_df)
        
        print("✓ Setup complete!")
    
    def query(self, query: str) -> str:
        """
        Process a user query
        
        Args:
            query: User's question or request
            
        Returns:
            Agent's response
        """
        # Create initial state
        state: FitnessState = {
            "query": query,
            "intent": None,
            "workout_results": None,
            "nutrition_results": None,
            "distances": None,
            "response": "",
            "filters": None,
            "messages": []
        }
        
        # Run the agent
        result = self.app.invoke(state)
        
        return result["response"]
    
    def run_interactive(self):
        """Run interactive CLI mode"""
        print("💬 Interactive Mode - Type your fitness questions!")
        print("Commands: 'quit' or 'exit' to stop, 'help' for examples\n")
        
        while True:
            try:
                # Get user input
                query = input("\n🧑 You: ").strip()
                
                if not query:
                    continue
                
                # Handle commands
                if query.lower() in ['quit', 'exit', 'q']:
                    print("\n👋 Goodbye! Stay fit!")
                    break
                
                if query.lower() == 'help':
                    self._show_help()
                    continue
                
                # Process query
                print("\n🤖 Agent: ", end="", flush=True)
                response = self.query(query)
                print(response)
            
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye! Stay fit!")
                break
            
            except Exception as e:
                print(f"\n❌ Error: {e}")
                continue
    
    def _show_help(self):
        """Show help message"""
        help_text = """
📖 Example queries:

Workout Examples:
  • "Show me cardio exercises"
  • "I want to build chest muscles"
  • "What exercises can I do with dumbbells?"
  • "Beginner leg workouts"
  • "Upper body exercises for home"

Nutrition Examples (if enabled):
  • "High protein foods"
  • "Low calorie snacks"
  • "Find me chicken nutrition info"

Commands:
  • 'help' - Show this message
  • 'quit' or 'exit' - Exit the program
        """
        print(help_text)


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Fitness AI Agent")
    parser.add_argument(
        "--regenerate", 
        action="store_true",
        help="Regenerate embeddings instead of loading existing ones"
    )
    parser.add_argument(
        "--query",
        type=str,
        help="Single query mode (non-interactive)"
    )
    
    args = parser.parse_args()
    
    # Initialize agent
    agent = FitnessAgent(use_existing_embeddings=not args.regenerate)
    
    # Run mode
    if args.query:
        # Single query mode
        response = agent.query(args.query)
        print(f"\n🤖 Agent: {response}\n")
    else:
        # Interactive mode
        agent.run_interactive()


if __name__ == "__main__":
    main()
