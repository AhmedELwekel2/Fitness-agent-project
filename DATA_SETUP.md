# 📊 Data Setup Guide

Your fitness agent needs the `megaGymDataset.csv` file to work. Here's how to get it:

---

## ✅ Option 1: From Your Colab (Recommended)

You already have this data in your Colab! Download it:

### Steps:
1. Open your Colab: https://colab.research.google.com/drive/174RmrgDYP8trd-Nn4kMkvW8pPwCVA8II
2. Run this cell:
```python
from google.colab import files
files.download('/content/drive/MyDrive/datasets/megaGymDataset.csv')
```
3. Save the downloaded file to `fitness_agent/data/megaGymDataset.csv`

---

## ✅ Option 2: Download from Kaggle

### Via Web Browser:
1. Go to: https://www.kaggle.com/datasets/niharika41298/gym-exercise-data
2. Click "Download" button (may need Kaggle account)
3. Extract the ZIP file
4. Move `megaGymDataset.csv` to `fitness_agent/data/`

### Via Kaggle API:
```bash
# Install Kaggle
pip install kaggle

# Setup Kaggle credentials
# 1. Go to kaggle.com/account
# 2. Click "Create New API Token"
# 3. Save kaggle.json to ~/.kaggle/

# Download dataset
kaggle datasets download -d niharika41298/gym-exercise-data

# Unzip
unzip gym-exercise-data.zip

# Move to project
mv megaGymDataset.csv fitness_agent/data/
```

---

## ✅ Option 3: Use Sample Data (For Testing)

If you just want to test the agent, use the sample data generator:

```bash
cd fitness_agent
python create_sample_data.py
```

This creates a small dataset (200 exercises) for testing.

⚠️ **Note**: Sample data is smaller and less comprehensive than the real Kaggle dataset.

---

## 📂 Final Structure

After adding the data, your folder should look like:

```
fitness_agent/
├── data/
│   ├── megaGymDataset.csv  ← Your data file here!
│   ├── embeddings/          (created automatically)
│   └── faiss_indices/       (created automatically)
├── agents/
├── tools/
├── config/
└── main.py
```

---

## 🚀 Then Run:

```bash
python main.py
```

On first run, it will:
1. ✅ Load `megaGymDataset.csv`
2. ✅ Generate embeddings (~30 seconds)
3. ✅ Build FAISS index
4. ✅ Save embeddings to `data/embeddings/` for next time
5. ✅ Start the agent!

**Next runs will be faster** (uses cached embeddings).

---

## ❓ Troubleshooting

### "File not found: megaGymDataset.csv"
→ Make sure file is in `fitness_agent/data/` folder
→ Check filename exactly: `megaGymDataset.csv`

### "Permission denied"
→ Check file permissions: `chmod 644 data/megaGymDataset.csv`

### "Dataset too large"
→ You can reduce it:
```python
import pandas as pd
df = pd.read_csv('data/megaGymDataset.csv')
df = df.head(500)  # Take first 500 exercises
df.to_csv('data/megaGymDataset.csv', index=False)
```

---

## 📝 What's in the Dataset?

The Kaggle dataset contains:
- **~1000 exercises**
- **Columns**: Title, BodyPart, Equipment, Level, Desc
- **Coverage**: All muscle groups, difficulty levels, equipment types

Example:
```
Title: Push-ups
BodyPart: Chest
Equipment: Bodyweight
Level: Beginner
Desc: A basic upper body exercise...
```

---

## 🎯 Next Steps

Once you have the data:

1. ✅ Put `megaGymDataset.csv` in `data/` folder
2. ✅ Run `python main.py`
3. ✅ Agent generates embeddings (first time only)
4. ✅ Start asking questions!

**Example queries:**
- "Show me cardio exercises"
- "I want chest workouts with dumbbells"
- "Beginner leg exercises"

Happy training! 💪
