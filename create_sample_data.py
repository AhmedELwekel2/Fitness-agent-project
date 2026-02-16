"""
Generate sample fitness data for testing (if you don't have the full dataset)
"""
import pandas as pd
import random


def generate_sample_data(n_exercises: int = 100) -> pd.DataFrame:
    """
    Generate sample fitness data for testing
    
    Args:
        n_exercises: Number of exercises to generate
        
    Returns:
        DataFrame with sample exercises
    """
    
    # Sample data
    exercises = [
        "Push-ups", "Pull-ups", "Squats", "Lunges", "Deadlifts",
        "Bench Press", "Shoulder Press", "Bicep Curls", "Tricep Dips",
        "Plank", "Crunches", "Leg Press", "Leg Curls", "Leg Extensions",
        "Lat Pulldown", "Rows", "Chest Fly", "Lateral Raises",
        "Running", "Cycling", "Jump Rope", "Burpees", "Mountain Climbers",
        "Box Jumps", "Kettlebell Swings", "Battle Ropes", "Farmer's Walk"
    ]
    
    body_parts = [
        "Chest", "Back", "Shoulders", "Arms", "Legs", "Core", 
        "Full Body", "Cardio"
    ]
    
    equipment = [
        "Barbell", "Dumbbell", "Cable", "Bodyweight", "Machine",
        "Kettlebell", "Resistance Band", "None"
    ]
    
    levels = ["Beginner", "Intermediate", "Advanced"]
    
    descriptions = [
        "Great for building strength and muscle mass",
        "Excellent cardiovascular exercise",
        "Targets multiple muscle groups simultaneously",
        "Isolation exercise for muscle definition",
        "Compound movement for overall strength",
        "Low-impact exercise suitable for all levels",
        "High-intensity exercise for fat burning",
        "Functional movement for daily activities"
    ]
    
    # Generate data
    data = []
    for i in range(n_exercises):
        exercise_name = random.choice(exercises)
        if i > len(exercises):
            exercise_name = f"{exercise_name} Variation {i}"
        
        data.append({
            'Title': exercise_name,
            'BodyPart': random.choice(body_parts),
            'Equipment': random.choice(equipment),
            'Level': random.choice(levels),
            'Desc': random.choice(descriptions)
        })
    
    df = pd.DataFrame(data)
    return df


def create_sample_dataset(output_path: str = "data/megaGymDataset.csv"):
    """
    Create and save sample dataset
    
    Args:
        output_path: Where to save the CSV
    """
    import os
    
    print("Generating sample fitness dataset...")
    df = generate_sample_data(n_exercises=200)
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Save
    df.to_csv(output_path, index=False)
    print(f"✓ Saved {len(df)} exercises to {output_path}")
    print(f"  Columns: {list(df.columns)}")
    print(f"\nSample data:")
    print(df.head())
    
    return df


if __name__ == "__main__":
    # Generate sample dataset
    df = create_sample_dataset()
    print(f"\n✓ Sample dataset created!")
    print(f"  Use this for testing until you get the full Kaggle dataset")
