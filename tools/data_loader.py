"""
Data loading and processing for workout and nutrition datasets
"""
import pandas as pd
import os
from config.config import Config


class DataLoader:
    """Load and process fitness and nutrition datasets"""
    
    def __init__(self):
        self.workout_df = None
        self.nutrition_df = None
    
    def load_workout_data(self, path: str = None) -> pd.DataFrame:
        """
        Load and clean workout dataset
        
        Args:
            path: Path to workout CSV file
            
        Returns:
            Cleaned DataFrame
        """
        if path is None:
            path = Config.WORKOUT_DATA_PATH
        
        print(f"Loading workout data from {path}...")
        
        # Load data
        df = pd.read_csv(path)
        
        # Select relevant columns
        df = df[['Title', 'BodyPart', 'Equipment', 'Level', 'Desc']]
        
        # Rename columns
        df.rename(columns={
            'Title': 'exercise_name',
            'BodyPart': 'muscle_group',
            'Equipment': 'equipment',
            'Level': 'difficulty',
            'Desc': 'description'
        }, inplace=True)
        
        # Clean data
        df = df.dropna(subset=['exercise_name'])  # Remove exercises with no name
        df = df.drop_duplicates(subset=['exercise_name'])  # Remove duplicates
        
        # Fill missing values
        df['equipment'] = df['equipment'].fillna('Unknown')
        df['description'] = df['description'].fillna('')
        
        print(f"✓ Loaded {len(df)} workout exercises")
        
        self.workout_df = df
        return df
    
    def load_nutrition_data(self, path: str = None) -> pd.DataFrame:
        """
        Load and clean nutrition dataset
        
        Args:
            path: Path to nutrition file
            
        Returns:
            Cleaned DataFrame
        """
        if path is None:
            path = Config.NUTRITION_DATA_PATH
        
        if not os.path.exists(path):
            print("⚠️  Nutrition dataset not found. Skipping.")
            return None
        
        print(f"Loading nutrition data from {path}...")
        
        # Load data (TSV format)
        df = pd.read_csv(path, sep='\t', low_memory=False)
        
        # Select relevant columns (adjust based on your dataset)
        columns_to_keep = [
            'product_name', 
            'energy_100g', 
            'proteins_100g',
            'carbohydrates_100g',
            'fat_100g'
        ]
        
        # Keep only existing columns
        existing_cols = [col for col in columns_to_keep if col in df.columns]
        df = df[existing_cols]
        
        # Clean data
        df = df.dropna(subset=['product_name'])
        df = df.drop_duplicates(subset=['product_name'])
        
        print(f"✓ Loaded {len(df)} nutrition items")
        
        self.nutrition_df = df
        return df
    
    def create_workout_texts(self, df: pd.DataFrame = None) -> list:
        """
        Create text descriptions for workout embeddings
        
        Args:
            df: Workout DataFrame
            
        Returns:
            List of text descriptions
        """
        if df is None:
            df = self.workout_df
        
        if df is None:
            raise ValueError("No workout data loaded")
        
        # Combine relevant fields into text
        texts = (
            df['exercise_name'].astype(str) + " " +
            df['muscle_group'].fillna('').astype(str) + " " +
            df['equipment'].fillna('').astype(str) + " " +
            df['difficulty'].fillna('').astype(str) + " " +
            df['description'].fillna('').astype(str)
        ).tolist()
        
        return texts
    
    def create_nutrition_texts(self, df: pd.DataFrame = None) -> list:
        """
        Create text descriptions for nutrition embeddings
        
        Args:
            df: Nutrition DataFrame
            
        Returns:
            List of text descriptions
        """
        if df is None:
            df = self.nutrition_df
        
        if df is None:
            return []
        
        # Combine relevant fields
        texts = (
            df['product_name'].astype(str) + " " +
            "calories: " + df.get('energy_100g', '').fillna('0').astype(str) + " " +
            "protein: " + df.get('proteins_100g', '').fillna('0').astype(str) + "g"
        ).tolist()
        
        return texts


if __name__ == "__main__":
    # Test the data loader
    loader = DataLoader()
    
    # Load workout data
    workout_df = loader.load_workout_data()
    print(f"\nWorkout dataset shape: {workout_df.shape}")
    print(f"Columns: {list(workout_df.columns)}")
    print(f"\nSample exercises:")
    print(workout_df.head())
    
    # Create texts
    texts = loader.create_workout_texts()
    print(f"\nCreated {len(texts)} text descriptions")
    print(f"Sample: {texts[0][:200]}...")
