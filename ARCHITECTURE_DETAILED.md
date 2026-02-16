# 🏗️ Fitness AI Agent - Detailed Architecture

## 📐 System Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                         USER INTERFACE                               │
│                    (CLI / Interactive Terminal)                      │
└────────────────────────────────┬────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    MAIN APPLICATION (main.py)                        │
│  ┌───────────────────────────────────────────────────────────────┐ │
│  │                    FitnessAgent Class                         │ │
│  │  - Load datasets (CSV)                                        │ │
│  │  - Generate/load embeddings                                   │ │
│  │  - Build FAISS indices                                        │ │
│  │  - Create LangGraph agent                                     │ │
│  └───────────────────────────────────────────────────────────────┘ │
└────────────────────────────────┬────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    LANGGRAPH ORCHESTRATION LAYER                     │
│                         (agents/graph.py)                            │
│                                                                      │
│  ┌────────────────────────────────────────────────────────────┐   │
│  │              State Management (agents/state.py)            │   │
│  │                                                            │   │
│  │  FitnessState:                                            │   │
│  │    - query: str                                           │   │
│  │    - intent: "workout" | "nutrition"                      │   │
│  │    - workout_results: List[Dict]                          │   │
│  │    - nutrition_results: List[Dict]                        │   │
│  │    - distances: List[float]                               │   │
│  │    - response: str                                        │   │
│  │    - filters: Dict (optional)                             │   │
│  └────────────────────────────────────────────────────────────┘   │
│                                                                      │
│  ┌────────────────────────────────────────────────────────────┐   │
│  │              Workflow Graph (Conditional Routing)          │   │
│  │                                                            │   │
│  │         START → classify_intent                           │   │
│  │                      │                                     │   │
│  │         ┌────────────┴────────────┐                      │   │
│  │         │                         │                       │   │
│  │         ▼                         ▼                       │   │
│  │    search_workouts         search_nutrition              │   │
│  │         │                         │                       │   │
│  │         └────────────┬────────────┘                      │   │
│  │                      │                                     │   │
│  │                      ▼                                     │   │
│  │               format_response                             │   │
│  │                      │                                     │   │
│  │                      ▼                                     │   │
│  │                    END                                     │   │
│  └────────────────────────────────────────────────────────────┘   │
└────────────────────────────────┬────────────────────────────────────┘
                                 │
                ┌────────────────┼────────────────┐
                │                │                │
                ▼                ▼                ▼
┌───────────────────┐  ┌─────────────────┐  ┌──────────────────┐
│   AGENT NODES     │  │  TOOL LAYER     │  │  VECTOR SEARCH   │
│  (agents/nodes.py)│  │  (tools/)       │  │  (FAISS)         │
└─────────┬─────────┘  └────────┬────────┘  └─────────┬────────┘
          │                     │                      │
          └─────────────────────┼──────────────────────┘
                                │
                ┌───────────────┼───────────────┐
                │               │               │
                ▼               ▼               ▼
    ┌──────────────────┐ ┌──────────────┐ ┌─────────────────┐
    │  Kaggle Dataset  │ │  GroqCloud   │ │sentence-        │
    │  (CSV files)     │ │  (Llama 3.3) │ │transformers     │
    └──────────────────┘ └──────────────┘ └─────────────────┘
```

---

## 🔄 Data Flow Diagram

### Phase 1: Initialization (First Run)

```
Application Start
   │
   ├─► Load Configuration
   │     └─► config/config.py
   │
   ├─► Check API Keys
   │     └─► GROQ_API_KEY from .env
   │
   ├─► Load Dataset
   │     │
   │     └─► DataLoader.load_workout_data()
   │           │
   │           ├─► Read CSV: megaGymDataset.csv
   │           │     └─► pandas.read_csv()
   │           │
   │           ├─► Clean data:
   │           │     ├─► Drop NaN values
   │           │     ├─► Remove duplicates
   │           │     └─► Rename columns
   │           │
   │           └─► Create text descriptions:
   │                 └─► "Push-ups Chest Bodyweight Beginner..."
   │
   ├─► Generate Embeddings
   │     │
   │     └─► EmbeddingGenerator.generate_embeddings()
   │           │
   │           ├─► Initialize sentence-transformers
   │           │     └─► Model: all-MiniLM-L6-v2
   │           │
   │           ├─► Batch processing (64 items/batch)
   │           │     │
   │           │     └─► For 1000 exercises: ~30 seconds
   │           │
   │           ├─► Output: Tensor(1000, 384)
   │           │     └─► 384 dimensions per exercise
   │           │
   │           └─► Save embeddings:
   │                 └─► data/embeddings/workout_embeddings.pt
   │
   ├─► Build FAISS Index
   │     │
   │     └─► VectorSearch.build_workout_index()
   │           │
   │           ├─► Convert to numpy: float32
   │           ├─► Create IndexFlatL2 (L2 distance)
   │           ├─► Add vectors: index.add(embeddings)
   │           └─► Store: workout_index in memory
   │
   ├─► Create LangGraph Agent
   │     └─► create_fitness_agent()
   │
   └─► Ready! ✅
```

### Phase 2: Query Processing (Workout)

```
User: "Show me cardio exercises"
   │
   ├─► main.py: query()
   │     │
   │     └─► LangGraph.invoke(state)
   │           │
   │           ├─► Node 1: classify_intent()
   │           │     │
   │           │     ├─► GroqCloud API call
   │           │     │     Prompt: "Classify: 'cardio exercises'"
   │           │     │     Model: llama-3.3-70b-versatile
   │           │     │     
   │           │     └─► Intent: "workout"
   │           │
   │           ├─► Node 2: search_workouts()
   │           │     │
   │           │     ├─► Generate query embedding
   │           │     │     │
   │           │     │     └─► sentence-transformers
   │           │     │           Input: "cardio exercises"
   │           │     │           Output: [0.12, -0.34, ..., 0.78] (384 dims)
   │           │     │
   │           │     ├─► FAISS vector search
   │           │     │     │
   │           │     │     ├─► index.search(query_emb, k=5)
   │           │     │     │     │
   │           │     │     │     └─► L2 distance calculation
   │           │     │     │           For each of 1000 exercises:
   │           │     │     │           distance = sqrt(sum((q-e)²))
   │           │     │     │
   │           │     │     └─► Results:
   │           │     │           [indices=[45, 102, 567, 23, 890],
   │           │     │            distances=[0.3, 0.35, 0.38, 0.4, 0.42]]
   │           │     │
   │           │     └─► Fetch from DataFrame
   │           │           └─► workout_df.iloc[indices]
   │           │
   │           ├─► Node 3: format_response()
   │           │     │
   │           │     ├─► Create context from results
   │           │     │     Exercise 1: Running - Cardio - Treadmill
   │           │     │     Exercise 2: Jump Rope - Cardio - Bodyweight
   │           │     │     ...
   │           │     │
   │           │     ├─► GroqCloud API call
   │           │     │     Prompt: "Format these exercises..."
   │           │     │     Model: llama-3.3-70b-versatile
   │           │     │     
   │           │     └─► Formatted response with emojis
   │           │
   │           └─► Return final response
   │
   └─► Display to user
```

### Phase 3: Subsequent Runs (Cached)

```
Application Start
   │
   ├─► Check for existing embeddings
   │     └─► data/embeddings/workout_embeddings.pt exists? ✅
   │
   ├─► Load embeddings (fast!)
   │     └─► torch.load() - <1 second
   │
   ├─► Build FAISS index
   │     └─► ~0.5 seconds
   │
   └─► Ready! (5-10x faster than first run)
```

---

## 🧩 Component Details

### 1. Main Application Layer

**File**: `main.py`

```python
FitnessAgent
├── __init__(use_existing_embeddings=True)
│   ├── Check GROQ_API_KEY
│   ├── Initialize components:
│   │   ├── DataLoader
│   │   ├── EmbeddingGenerator
│   │   └── VectorSearch
│   ├── Call _setup()
│   └── Create LangGraph app
│
├── _setup(use_existing: bool)
│   ├── Load workout data (CSV)
│   ├── Generate OR load embeddings
│   ├── Build FAISS index
│   └── Print status
│
├── query(query: str) → str
│   ├── Create FitnessState
│   ├── Invoke LangGraph
│   └── Return response
│
└── run_interactive()
    ├── Print welcome
    └── Loop:
        ├── Get user input
        ├── Handle commands (help, quit)
        └── Process query
```

**Initialization Flow**:
```
1. Check API keys → Exit if missing
2. Load CSV data → Clean & normalize
3. Check for cached embeddings
   ├─► Exists: Load (fast!)
   └─► Not exists: Generate & save
4. Build FAISS index
5. Create agent
6. Ready!
```

---

### 2. Data Processing Layer

**File**: `tools/data_loader.py`

```python
DataLoader
├── load_workout_data(path) → DataFrame
│   ├── pd.read_csv(path)
│   ├── Select columns:
│   │   ['Title', 'BodyPart', 'Equipment', 'Level', 'Desc']
│   ├── Rename:
│   │   Title → exercise_name
│   │   BodyPart → muscle_group
│   │   Equipment → equipment
│   │   Level → difficulty
│   ├── Clean:
│   │   ├── dropna(subset=['exercise_name'])
│   │   ├── drop_duplicates(subset=['exercise_name'])
│   │   └── fillna for equipment & description
│   └── Return cleaned DataFrame
│
└── create_workout_texts(df) → List[str]
    └── Concatenate fields:
        "exercise_name muscle_group equipment difficulty description"
```

**Data Pipeline**:
```
CSV File (megaGymDataset.csv)
   │
   ├─► Read with pandas
   │     └─► ~1000 rows × 5 columns
   │
   ├─► Clean
   │     ├─► Remove NaN: ~50 rows dropped
   │     ├─► Remove duplicates: ~30 rows dropped
   │     └─► ~920 exercises remain
   │
   ├─► Transform
   │     └─► Create text descriptions
   │           "Push-ups Chest Bodyweight Beginner Great..."
   │
   └─► Output
         └─► DataFrame(920 exercises) + List[str](920 texts)
```

---

### 3. Embedding Generation

**File**: `tools/embeddings.py`

```python
EmbeddingGenerator
├── __init__(model_name="all-MiniLM-L6-v2")
│   └─► sentence_transformers.SentenceTransformer(model)
│
├── generate_embeddings(texts, batch_size=64) → Tensor
│   ├─► Batch processing:
│   │     For texts in batches of 64:
│   │       ├─► Tokenize text
│   │       ├─► Pass through model
│   │       └─► Generate 384-dim vector
│   └─► Return: Tensor(N, 384)
│
├── embed_query(query: str) → Tensor
│   └─► Single embedding for search query
│
├── save_embeddings(embeddings, path)
│   └─► torch.save(embeddings, path)
│
└── load_embeddings(path) → Tensor
    └─► torch.load(path, map_location="cpu")
```

**Embedding Process**:
```
Input Text: "Push-ups Chest Bodyweight Beginner Great upper body..."
   │
   ├─► Tokenization
   │     └─► [101, 7645, 1011, 16748, 14358, ..., 102]
   │
   ├─► sentence-transformers Model
   │     Architecture: all-MiniLM-L6-v2
   │     ├─► Token embeddings
   │     ├─► Transformer layers (6 layers)
   │     ├─► Mean pooling
   │     └─► Normalization
   │
   └─► Output Vector (384 dimensions)
         [0.12, -0.34, 0.56, 0.23, ..., -0.18]
```

**Performance**:
```
Model: all-MiniLM-L6-v2
Size: ~80MB
Dimensions: 384
Speed: ~500 embeddings/second (CPU)
Quality: High for semantic search
```

---

### 4. Vector Search (FAISS)

**File**: `tools/vector_search.py`

```python
VectorSearch
├── create_index(embeddings, index_type="L2") → faiss.Index
│   ├─► Convert to numpy float32
│   ├─► Get dimension (384)
│   ├─► Create IndexFlatL2(dim)
│   ├─► Add vectors: index.add(embeddings)
│   └─► Return index
│
├── build_workout_index(embeddings, dataframe)
│   ├─► Create FAISS index
│   ├─► Store DataFrame reference
│   └─► Ready for search
│
└── search_workouts(query_embedding, k=5) → Results
    ├─► Convert query to numpy
    ├─► FAISS search:
    │     index.search(query, k)
    │     └─► Returns: (distances, indices)
    ├─► Get rows from DataFrame
    └─► Return: (results_df, distances)
```

**FAISS Index Structure**:
```
IndexFlatL2
├── Type: Flat index (exhaustive search)
├── Distance: L2 (Euclidean)
├── Vectors: 920 × 384 dimensions
├── Memory: ~1.4 MB
└── Search time: <1ms for top-5
```

**Search Algorithm**:
```
Query: "cardio exercises" → [0.12, -0.34, ..., 0.78]
   │
   ├─► For each exercise embedding:
   │     │
   │     ├─► Calculate L2 distance
   │     │     d = sqrt(Σ(query[i] - exercise[i])²)
   │     │     
   │     └─► Store: (exercise_idx, distance)
   │
   ├─► Sort by distance (ascending)
   │     Smaller distance = More similar
   │
   └─► Return top-k results
         [(45, 0.3), (102, 0.35), (567, 0.38), ...]
```

---

### 5. LangGraph Agent

**File**: `agents/graph.py`

```python
create_fitness_agent(vector_search, embedding_gen)
├── Initialize AgentNodes
├── Create StateGraph(FitnessState)
├── Add nodes:
│   ├── classify_intent
│   ├── search_workouts
│   ├── search_nutrition
│   └── format_response
├── Define routing:
│   └── route_after_intent(state) →
│         if intent=="workout": search_workouts
│         if intent=="nutrition": search_nutrition
├── Connect edges:
│   ├── START → classify_intent
│   ├── classify_intent → [search_workouts | search_nutrition]
│   ├── search_* → format_response
│   └── format_response → END
└── Compile and return
```

**State Transitions**:
```
State 1 (Initial):
{
  query: "cardio exercises",
  intent: None,
  workout_results: None,
  response: ""
}
   ↓
Node: classify_intent
   ↓
State 2:
{
  query: "cardio exercises",
  intent: "workout",          ← Added
  workout_results: None,
  response: ""
}
   ↓
Node: search_workouts
   ↓
State 3:
{
  query: "cardio exercises",
  intent: "workout",
  workout_results: [          ← Added
    {exercise_name: "Running", ...},
    {exercise_name: "Jump Rope", ...},
    ...
  ],
  distances: [0.3, 0.35, ...],
  response: ""
}
   ↓
Node: format_response
   ↓
State 4 (Final):
{
  query: "cardio exercises",
  intent: "workout",
  workout_results: [...],
  distances: [...],
  response: "🏃 Here are 5..."  ← Added
}
```

---

### 6. Agent Nodes

**File**: `agents/nodes.py`

#### classify_intent()
```
Input: state.query
Process:
  1. Create prompt:
     "Classify this query: 'cardio exercises'
      Categories: workout, nutrition"
  2. Call GroqCloud (Llama 3.3)
  3. Parse response: "workout" or "nutrition"
  4. Default to "workout" if unclear
Output: state.intent = "workout"
Latency: ~1 second
```

#### search_workouts()
```
Input: state.query
Process:
  1. Generate query embedding
     embedding_gen.embed_query(query)
     → Tensor(1, 384)
  
  2. FAISS search
     vector_search.search_workouts(query_emb, k=5)
     → (results_df, distances)
  
  3. Convert to dict
     results = results_df.to_dict('records')
Output: state.workout_results, state.distances
Latency: ~0.1 seconds (search) + ~0.5s (embedding)
```

#### format_response()
```
Input: state (with results)
Process:
  1. Create context string:
     "Exercise recommendations:
      1. Running - Cardio - Treadmill - Beginner
      2. Jump Rope - Full Body - Bodyweight - Intermediate
      ..."
  
  2. Create prompt:
     "Format these exercises for user who asked: '{query}'
      {context}
      Make it friendly with emojis."
  
  3. Call GroqCloud
  4. Get formatted response
Output: state.response = formatted text
Latency: ~2-3 seconds (LLM)
```

---

## 📊 Performance Analysis

### Latency Breakdown

```
Total Query Time: 3-5 seconds

├── Intent Classification: ~1s
│   └── GroqCloud API (Llama 3.3)
│
├── Query Embedding: ~0.5s
│   └── sentence-transformers (local)
│
├── Vector Search: <0.1s
│   └── FAISS (in-memory)
│
└── Response Formatting: ~2-3s
    └── GroqCloud API (Llama 3.3)
```

### Memory Usage

```
Runtime Memory:
├── Application: ~50 MB
├── Dependencies: ~200 MB
├── Embeddings: ~1.4 MB (920 × 384 × 4 bytes)
├── FAISS Index: ~1.4 MB
├── DataFrame: ~500 KB
└── Total: ~250-300 MB
```

### Storage

```
Disk Usage:
├── Code: ~100 KB
├── Dependencies: ~500 MB
├── Dataset (CSV): ~500 KB
├── Embeddings (cached): ~1.4 MB
└── Total: ~502 MB
```

---

## 🔐 Security & Privacy

1. **API Keys**: Stored in `.env`, never in code
2. **Data**: Processed locally (except API calls)
3. **No PII**: Only exercise/nutrition data
4. **No tracking**: No user data collected
5. **Open Source**: All code visible

---

## 🚀 Scalability

### Current Capacity
- ✅ 1000+ exercises: Fast
- ✅ Single user: Optimized
- ✅ Conversational: Stateful

### Scaling Options
- Add more datasets (nutrition, recipes)
- Deploy as API (FastAPI)
- Add caching (Redis)
- Use GPU for embeddings
- Persistent storage (PostgreSQL)

---

## 📈 Extension Points

### Easy Additions:
1. **Nutrition search** (already architected!)
2. **Workout routines** (combine exercises)
3. **Progress tracking** (user history)
4. **Meal planning** (nutrition + recipes)
5. **Web UI** (Streamlit/Gradio)
6. **Mobile app** (React Native)

### Architecture Supports:
- ✅ Modular design
- ✅ Clean interfaces
- ✅ Easy to extend
- ✅ Well-documented

---

This architecture provides a **production-ready, scalable foundation** for fitness recommendations! 💪
