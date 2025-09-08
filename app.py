# app.py
from flask import Flask, request, jsonify
from flask import render_template
import faiss
import numpy as np
import requests
import zipfile
from pathlib import Path
from tqdm import tqdm
import re
from gensim.utils import simple_preprocess
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM
import torch
import json
import os
import logging
import gc

# -----------------------
# Config & paths
# -----------------------
DATA_DIR = Path("./mimic_textbooks")
ZIP_NAME = "textbooks.zip"
INDEX_FILE_PATH = "faiss_index.idx"
CHUNKED_DOCS_PATH = "chunked_documents.json"
TOP_K = 5

# Device selection
FORCE_CPU = os.getenv("FORCE_CPU", "0") == "1"
DEVICE = torch.device("cuda" if torch.cuda.is_available() and not FORCE_CPU else "cpu")
print(f"[Init] Using device: {DEVICE}")

# -----------------------
# Utils
# -----------------------
def clear_gpu():
    if torch.cuda.is_available() and DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

def save_chunked_documents(documents, file_path=CHUNKED_DOCS_PATH):
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(documents, f)

def load_chunked_documents(file_path=CHUNKED_DOCS_PATH):
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)

def download_and_extract_zip(url, extract_to=DATA_DIR):
    extract_to.mkdir(parents=True, exist_ok=True)
    zip_path = extract_to / ZIP_NAME
    if not zip_path.exists():
        print("[Download] Fetching dataset zip...")
        with requests.get(url, stream=True) as r:
            r.raise_for_status()
            with open(zip_path, "wb") as f:
                for chunk in tqdm(r.iter_content(chunk_size=1024), unit="KB"):
                    if chunk:
                        f.write(chunk)
    print("[Unzip] Extracting dataset...")
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extract_to)

def load_text_files(directory):
    texts = []
    for file_path in Path(directory).glob("F*.txt"):
        with open(file_path, "r", encoding="utf-8") as file:
            texts.append(file.read())
    return texts

def clean_and_tokenize(text):
    text = re.sub(r"\s+", " ", text)
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    tokens = simple_preprocess(text)
    return " ".join(tokens)

def chunk_text(text, chunk_size=200):
    words = text.split()
    return [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size)]

# -----------------------
# Embeddings / Retrieval
# -----------------------
def get_embeddings_in_batch(texts, model, tokenizer, batch_size=64):
    """Batched embeddings (retrieval always runs on CPU)."""
    all_embeddings = []
    model.eval()
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        ).to("cpu")   # force CPU for retrieval
        with torch.no_grad():
            outputs = model(**inputs)
            batch_embeddings = torch.mean(outputs.last_hidden_state, dim=1).cpu().numpy()
        all_embeddings.extend(batch_embeddings)
    return np.array(all_embeddings, dtype="float32")

def get_query_embedding(query, model, tokenizer):
    model.eval()
    inputs = tokenizer(
        query,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512
    ).to("cpu")   # always on CPU
    with torch.no_grad():
        outputs = model(**inputs)
        embedding = torch.mean(outputs.last_hidden_state, dim=1).cpu().numpy()
    return embedding.astype("float32")

def retrieve_documents(query, index, documents, model, tokenizer, top_k=TOP_K):
    q_emb = get_query_embedding(query, model, tokenizer)
    distances, indices = index.search(q_emb, top_k)
    return [documents[idx] for idx in indices[0]]

# -----------------------
# Generation
# -----------------------
def generate_response(query, context, tokenizer, model, max_new_tokens=400):
    input_text = f"User query: {query}\n\nContext:\n{context}\n\nAnswer:"
    inputs = tokenizer(
        input_text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=2048
    )

    # Move inputs to the same device as generation model
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            inputs["input_ids"],
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.95
        )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# -----------------------
# App init
# -----------------------
app = Flask(__name__)
logging.basicConfig(level=logging.INFO)

print("[Init] Loading retrieval model...")
retrieval_tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
retrieval_model = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2").to("cpu")  # force CPU

# Prepare chunked docs
if os.path.exists(CHUNKED_DOCS_PATH):
    print("[Init] Loading cached chunked documents...")
    chunked_documents = load_chunked_documents()
else:
    print("[Init] Downloading & preparing dataset...")
    dataset_url = "https://www.dropbox.com/scl/fi/54p9kkx5n93bffyx08eba/textbooks.zip?rlkey=2y2c5x8y0uncnddichn9cmd7n&st=m290nmkk&dl=1"
    download_and_extract_zip(dataset_url)
    docs = load_text_files(DATA_DIR / "textbooks/en")
    cleaned = [clean_and_tokenize(d) for d in docs]
    chunked_documents = []
    for d in cleaned:
        chunked_documents.extend(chunk_text(d))
    save_chunked_documents(chunked_documents)

# Prepare FAISS
if os.path.exists(INDEX_FILE_PATH):
    print("[Init] Loading FAISS index...")
    index = faiss.read_index(INDEX_FILE_PATH)
else:
    print("[Init] Building FAISS index (first run, may take a while)...")
    embeddings = get_embeddings_in_batch(
        chunked_documents,
        model=retrieval_model,
        tokenizer=retrieval_tokenizer,
        batch_size=64
    )
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    faiss.write_index(index, INDEX_FILE_PATH)

print("[Init] Loading generation model...")
gen_dtype = torch.float16 if DEVICE.type == "cuda" else torch.float32
generation_tokenizer = AutoTokenizer.from_pretrained("microsoft/Phi-3.5-mini-instruct", trust_remote_code=True)
generation_model = AutoModelForCausalLM.from_pretrained(
    "microsoft/Phi-3.5-mini-instruct",
    trust_remote_code=True,
    torch_dtype=gen_dtype,
    device_map="auto",
    max_memory={0: "3GB", "cpu": "12GB"}
)

print("[Init] Initialization complete.")

# -----------------------
# Routes
# -----------------------
@app.route("/chat", methods=["POST"])
def chat():
    try:
        data = request.get_json(force=True)
        user_query = data.get("query", "").strip()
        max_tokens = int(data.get("max_tokens", 400))
        top_k = int(data.get("top_k", TOP_K))

        if not user_query:
            return jsonify({"error": "query is required"}), 400

        logging.info("Retrieving documents...")
        retrieved_docs = retrieve_documents(
            user_query, index, chunked_documents,
            model=retrieval_model, tokenizer=retrieval_tokenizer, top_k=top_k
        )
        context = " ".join(retrieved_docs)

        logging.info("Generating response...")
        response_text = generate_response(
            user_query, context,
            tokenizer=generation_tokenizer,
            model=generation_model,
            max_new_tokens=max_tokens
        )
        return jsonify({"response": response_text})
    except Exception as e:
        logging.exception("Error in /chat")
        return jsonify({"error": "internal error", "detail": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
