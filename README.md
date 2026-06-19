# Intelligent Document Assistant

An AI-powered document assistant that enables researchers and students to interact with PDF documents using Retrieval-Augmented Generation (RAG). The application processes academic papers, creates searchable embeddings, retrieves relevant information, and generates context-aware answers using Mistral-7B.

---

## Features

* Load and process PDF documents
* Automatic text extraction and chunking
* Semantic search using vector embeddings
* Retrieval-Augmented Generation (RAG)
* Context-aware question answering with Mistral-7B
* Source references for generated answers
* Interactive web interface
* Performance monitoring and analytics
* Local deployment without external AI APIs

---

## Project Structure

```text
document-assistant/

├── documents/
│   └── *.pdf
│
├── embeddings/
│   ├── faiss_index.bin
│   └── metadata.pkl
│
├── src/
│   ├── pdf_loader.py
│   ├── text_chunker.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── llm.py
│   ├── rag_pipeline.py
│   └── metrics.py
│
├── ui/
│   ├── app.py
│   └── dashboard.py
│
├── config/
│   └── config.py
│
├── requirements.txt
├── README.md
└── main.py
```

---

## Requirements

Before running the application, ensure the following are installed:

* Python 3.10 or higher
* Git
* Ollama
* Mistral-7B Model

---

## Installation

### Step 1: Clone the Repository

```bash
git clone https://github.com/your-username/intelligent-document-assistant.git

cd intelligent-document-assistant
```

---

### Step 2: Create a Virtual Environment

#### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

#### Linux / macOS

```bash
python3 -m venv venv

source venv/bin/activate
```

You should now see `(venv)` in your terminal.

---

### Step 3: Install Dependencies

Upgrade pip first:

```bash
python -m pip install --upgrade pip
```

Install required packages:

```bash
pip install -r requirements.txt
```

---

### Step 4: Install Ollama

Download and install Ollama from:

https://ollama.com/download

Verify installation:

```bash
ollama --version
```

---

### Step 5: Download Mistral-7B

Pull the model locally:

```bash
ollama pull mistral:7b-instruct
```

This may take several minutes depending on your internet speed.

Verify the model:

```bash
ollama list
```

Expected output:

```text
NAME                  SIZE
mistral:7b-instruct   ...
```

Test the model:

```bash
ollama run mistral:7b-instruct
```

Type:

```text
Hello
```

If the model responds successfully, the installation is complete.

Exit:

```bash
/bye
```

---

### Step 6: Add PDF Documents

Place all PDF files inside the `documents/` directory.

Example:

```text
documents/
├── paper1.pdf
├── paper2.pdf
├── paper3.pdf
```

---

### Step 7: Build the Vector Index

Process all PDFs and generate embeddings:

```bash
python main.py --build-index
```

The application will:

1. Load PDF documents
2. Extract text
3. Split text into chunks
4. Generate embeddings
5. Store embeddings in FAISS

Generated files:

```text
embeddings/
├── faiss_index.bin
└── metadata.pkl
```

---

### Step 8: Launch the Application

Start the Streamlit interface:

```bash
streamlit run ui/app.py
```

Streamlit will automatically open in your browser.

If it does not, visit:

```text
http://localhost:8501
```

---

## Using the Application

### Build Index

Use the sidebar to process new documents and rebuild the vector database.

### Ask Questions

Enter natural language queries such as:

```text
What methodology was used in this paper?

Summarize the key findings.

What dataset was used?

What limitations were discussed?

Compare the conclusions of these papers.
```

### View Sources

Each response includes references to the document chunks used for answer generation.

---

## Performance Monitoring

The system tracks:

* Query latency
* Retrieval latency
* Generation latency
* CPU usage
* Memory usage
* Total indexed documents
* Total document chunks

Performance statistics can be viewed from the dashboard.

---

## Future Improvements

* Multi-document comparison
* Research gap detection
* Citation generation
* Chat history and memory
* Hybrid search (BM25 + Vector Search)
* PDF annotations and highlighting
* Multi-user support
* Research paper summarization

---

## License

This project is licensed under the MIT License.
