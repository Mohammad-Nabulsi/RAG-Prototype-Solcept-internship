import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from sentence_transformers import SentenceTransformer
import chromadb
from datetime import datetime


model_id = "hugging-quants/Meta-Llama-3.1-8B-BNB-NF4"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map={"": "cuda" if torch.cuda.is_available() else "cpu"},
).eval()


data_folder = "./data"
embedder = SentenceTransformer("all-MiniLM-L6-v2")

chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="solcept_docs")


if collection.count() == 0:
    print("🧩 Creating new embeddings and populating ChromaDB...")

    for fname in os.listdir(data_folder):
        if fname.endswith(".txt"):
            with open(os.path.join(data_folder, fname), "r", encoding="utf-8") as f:
                text = f.read()

            chunks = [text[i:i+500] for i in range(0, len(text), 500)]
            ids = [f"{fname}_{i}" for i in range(len(chunks))]
            embeddings = embedder.encode(chunks).tolist()

            collection.add(documents=chunks, ids=ids, embeddings=embeddings)

    print("✅ Documents loaded and embedded.")
else:
    print(f"✅ Existing collection loaded ({collection.count()} documents).")


def ask(query, top_k=3):
    query_emb = embedder.encode([query]).tolist()[0]
    results = collection.query(query_embeddings=[query_emb], n_results=top_k)
    context = "\n\n".join(results["documents"][0])

    prompt = f"""
You are a professional Solcept engineer.
Answer the question clearly and concisely using ONLY the following context.
If context doesn't contain the answer, say "Not enough information."

Context:
{context}

Question: {query}
Answer:
"""

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    output = model.generate(
        **inputs,
        max_new_tokens=200,
        temperature=0.4,  
        top_p=0.9,
        top_k=50,
        repetition_penalty=1.1,
        do_sample=True
    )

    answer = tokenizer.decode(output[0], skip_special_tokens=True)


    if "Answer:" in answer:
        answer = answer.split("Answer:")[-1].strip()


    print("\n" + "-"*100)
    print(f"Question: {query}\n")
    print(f"Answer: {answer}")
    print("-"*100 + "\n")


    with open("logs.txt", "a", encoding="utf-8") as log:
        log.write(f"\n[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]\n")
        log.write(f"Question: {query}\n")
        log.write(f"Answer: {answer}\n")
        log.write("-"*80 + "\n")


if __name__ == "__main__":
    while True:
        q = input("\n💬 Ask a question (or 'exit'): ")
        if q.lower() in ["exit", "quit"]:
            break
        ask(q)
