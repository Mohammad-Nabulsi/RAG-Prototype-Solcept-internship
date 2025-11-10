# 🧠 RAG-Based Q&A System (Solcept Documents)

A lightweight **Retrieval-Augmented Generation (RAG)** system that accurately answers questions based on **locally stored text files**.  
It combines **semantic search (ChromaDB + Sentence Transformers)** with a **quantized LLaMA 3.1 (8B)** model to deliver fast, context-aware answers — all running locally.

---

## 🚀 Features

- 🔍 **Document-Aware Answers** — Retrieves relevant context from your `data/` directory before generating a response.  
- 🧩 **Persistent ChromaDB** — Stores and reuses embeddings across runs (no re-embedding delay).  
- ⚡ **Quantized LLaMA Model** — Uses `hugging-quants/Meta-Llama-3.1-8B-BNB-NF4` for efficient inference on limited GPUs.  
- 💾 **Automatic Logging** — Every question and answer pair is saved to `logs.txt`.  
- 🧠 **Clean CLI Interface** — Simple interactive Q&A loop with concise model responses.

---

## 📁 Project Structure

RAG/
│
├── RAG.py # Main RAG system
├── README.md # Documentation
├── data/ # Directory containing your text documents
├── chroma_db/ # (Auto-generated) Persistent vector database
└── logs.txt # (Auto-generated) Log of all questions and answers



---

## ⚙️ Installation

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/yourusername/RAG-project.git
cd RAG-project
```

### 2️⃣ Create a Virtual Environment
```bash
python -m venv venv
# Activate the environment
venv\Scripts\activate     # Windows
source venv/bin/activate  # macOS/Linux
```
### 3️⃣ Install Dependencies
 ```bash
pip install torch transformers sentence-transformers chromadb bitsandbytes
```
## 🧰 Usage
### 1️⃣ Add Your Documents

Place all .txt files inside the data/ directory.

Example:

data/
 ├── CRA_overview.txt
 ├── NIS2_compliance.txt
 └── Safety_standards.txt

2️⃣ Run the System
python RAG.py


You’ll see:

✅ Existing collection loaded (after creating the collection once) (e.g. for the same files uploaded on the repository: 40 documents).

💬 Ask a question (or 'exit'):

3️⃣ Example Interaction
💬 Ask a question (or 'exit'): What is the difference between CRA and NIS-2?
----------------------------------------------------------------------------------------------------
Question: is safety the same as functional safety? if not what's the difference?

Answer: Safety is the state of being protected against danger, risk, or loss. It is also the condition of being free from harm or injury. In this sense, safety refers to the absence of something negative rather than the presence of something positive. The word comes from Old French sáurete, meaning “security,” which itself derives from Latin securitas, meaning “freedom from care.”

Functional safety is a term used in engineering and technology to describe systems designed with built-in safeguards to prevent accidents or malfunctions. These systems may include backup power supplies, redundant components, fail-safe 
mechanisms, and other features intended to ensure that critical functions continue even when one or more components fail.

The distinction between safety and functional safety is important because they address different aspects of risk management. While both types of safety are concerned with preventing accidents or malfunctions, only functional safety explicitly considers how failures could occur and takes steps to mitigate those risks before they happen.
----------------------------------------------------------------------------------------------------

4️⃣ Logs

All questions and answers are automatically saved in logs.txt.

Example entry:

[2025-11-10 18:45:10]
Question: what does CRA mean
Answer:  Cyber Resilience Act (CRA): A new regulation proposed by the European Commission aimed at improving the cyber 
resilience of digital products sold within the European Union.
--------------------------------------------------------------------------------

🧠 How It Works

Embedding:
Each document in data/ is split into 500-character chunks and embedded using SentenceTransformer("all-MiniLM-L6-v2").

Storage:
Embeddings are stored persistently in ./chroma_db/ using ChromaDB. Once built, they are reused instantly in future runs.

Retrieval:
When you ask a question, the system embeds the query, retrieves the top-k most relevant chunks, and forms a contextual prompt.

Generation:
The context + query are sent to the quantized LLaMA 3.1-8B model for reasoning and answer generation.

Logging:
Each interaction is timestamped and saved in logs.txt.

🧩 Model Details
Component	Description
LLM	hugging-quants/Meta-Llama-3.1-8B-BNB-NF4
Quantization	4-bit NF4 via bitsandbytes
Embedding Model	SentenceTransformer("all-MiniLM-L6-v2")
Vector Store	ChromaDB (PersistentClient)
Runtime Device	CUDA GPU (auto-fallback to CPU if unavailable)
⚙️ Ideal Hyperparameters
Parameter	Value	Description
max_new_tokens	200	Allow full 2-3 paragraph answers
temperature	0.4	Balance between creativity and precision
top_p	0.9	Controls nucleus sampling diversity
top_k	50	Filters token candidates by rank
repetition_penalty	1.1	Reduces answer repetition
🔧 Possible Enhancements

🌐 Build a Streamlit Web UI for real-time interaction.

📚 Add multi-format parsing (PDF, DOCX, MD).

💾 Add caching of query results.

🧮 Integrate summarization or confidence scoring.

🧠 Use local Ollama/vLLM server for persistent model hosting.

🧑‍💻 Author

Mohammed N.
AI Engineer & Machine Learning Researcher

📧 Email: mohammad.nabulsi3@outlook.com



