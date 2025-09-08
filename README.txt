# 🧠 Mimic-RAG Flask App

A lightweight **Retrieval-Augmented Generation (RAG)** demo built with **Flask, Hugging Face Transformers, PyTorch, and FAISS**.  

The system retrieves relevant context from medical notes and combines it with a local LLM to answer user queries.  

---

## ✨ Features
- 🔎 **Retrieval-Augmented Generation** with FAISS vector search  
- ⚡ **Fast inference** powered by PyTorch (GPU-enabled with CUDA 12.1)  
- 🌐 **Flask backend + simple client** for interaction  
- 📦 **Reproducible environment** with locked dependencies  
- ✅ Tested on **Windows 10 + NVIDIA GPU (GTX 1050)**  

---

## 🚀 Known Good Setup

This project has been tested and confirmed working with the following setup:

- **OS:** Windows 10 Pro (64-bit)  
- **Python:** 3.10.14 (virtual environment recommended)  
- **GPU:** NVIDIA GeForce GTX 1050  
- **CUDA Toolkit:** 12.1  
- **PyTorch:** 2.5.1+cu121  
- **Transformers:** 4.41.2  
- **FAISS:** 1.12.0  
- **Flask:** 3.1.2  

If you use the included `requirements.txt` inside a Python 3.10 environment, the project should run as expected.  

---

## ⚙️ Installation

Clone the repository and set up the environment:

```bash
git clone https://github.com/NazarAbbas234/mimic-rag-flask.git
cd mimic-rag-flask

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate   # (Windows PowerShell)
# source .venv/bin/activate   # (Linux / Mac)

# Install dependencies
pip install -r requirements.txt

## ▶️ Running the App

python app.py

Start the client script:
python client.py

Example query:
User query: What is diabetes?

Example response (shortened):
Answer: Diabetes is a chronic condition that impacts how your body uses blood sugar.
Type 1 requires insulin; Type 2 is related to insulin resistance.
Complications include cardiovascular disease, neuropathy, and kidney damage.

## 🖼️ Demo

### Flask App Running
![Flask backend running](docs/flask_running.PNG)

### Client Query + Response
![Client query response](docs/client_response.PNG)

📂 Project Structure

mimic-rag-flask/
│── app.py          # Flask backend
│── client.py       # Client to interact with backend
│── requirements.txt # Pinned dependencies
│── README.md       # Documentation (this file)


🛠️ Requirements File

The requirements.txt includes only the core libraries used in this project with exact versions.
PyTorch is locked to CUDA 12.1 for compatibility

📝 Notes

Large model weights are not included in the repo. You can configure Hugging Face model paths inside app.py.
For CPU-only usage, you can install the CPU version of PyTorch by modifying requirements.txt.


