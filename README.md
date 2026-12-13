# pakistan-cyber-law-rag

# Pakistan Cyber Law RAG Assistant

An AI-powered Retrieval-Augmented Generation application
that answers questions about Pakistani cyber laws using
a PDF knowledge base.

## 1. Technologies

- Python
- Streamlit
- Groq API
- FAISS
- Sentence Transformers
- PyMuPDF
- Google Drive

## 2. Features

- Automatic PDF download from Google Drive
- PDF text extraction
- Text chunking with overlap
- Local embedding generation
- FAISS vector database
- Semantic similarity retrieval
- Groq-powered answer generation
- Beginner, Intermediate and Advanced explanations
- Short, Medium and Detailed responses
- English, Urdu and Roman Urdu
- Adjustable retrieval settings
- Legal source references and PDF page numbers
- Chat history
- Legal disclaimer

## 3. Project Structure

```text
pakistan-cyber-law-rag/
│
├── app.py
├── requirements.txt
└── README.md
```

## 4. Google Drive Configuration

The application downloads the PDF automatically.

Google Drive file ID:

```text
1iseg7L2rFVcd3W8IKhIRz3alNv9Yf_vX
```

Make sure the PDF sharing permission allows
anyone with the link to view it.

## 5. Get a Groq API Key

1. Visit https://console.groq.com/
2. Sign in.
3. Create an API key.
4. Copy the key.
5. Configure it as an environment variable.

Never publish your API key on GitHub.

## 6. Run Locally

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
```

Move into the project:

```bash
cd pakistan-cyber-law-rag
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Set the API key in PowerShell:

```powershell
$env:GROQ_API_KEY="your_groq_api_key"
```

Run the application:

```bash
streamlit run app.py
```

## 7. Google Colab Deployment

Open a new Google Colab notebook.

Upload app.py and requirements.txt.

Install dependencies:

```python
!pip install -r requirements.txt
```

Configure Groq:

```python
import os
from getpass import getpass

os.environ["GROQ_API_KEY"] = getpass(
    "Enter your Groq API key: "
)
```

Start Streamlit:

```python
!streamlit run app.py --server.port 8501 \
    --server.address 0.0.0.0 &
```

Open the Streamlit interface:

```python
from google.colab.output import eval_js

print(eval_js("google.colab.kernel.proxyPort(8501)"))
```

Keep the Colab runtime active while using the app.

## 8. Deploy on Streamlit Community Cloud

1. Create a GitHub repository.
2. Upload the three project files.
3. Open https://share.streamlit.io/
4. Connect your GitHub account.
5. Select your repository.
6. Select app.py as the main file.
7. Open Advanced Settings.
8. Add the following secret:

```toml
GROQ_API_KEY = "your_groq_api_key"
```

9. Deploy the application.

The application will download the PDF and create
embeddings when it starts.

## 9. RAG Workflow

```text
User Question
      |
      v
Question Embedding
      |
      v
FAISS Similarity Search
      |
      v
Relevant PDF Chunks
      |
      v
Context + User Question
      |
      v
Groq LLM
      |
      v
Grounded Legal Answer
      |
      v
PDF Page References
```

## 10. Important Notes

- Embeddings are generated locally.
- FAISS runs locally.
- Groq is used for LLM generation.
- Internet access is required for initial model
  and PDF downloads and Groq requests.
- The application requires a readable PDF.
- Scanned PDFs may require OCR.
- The application does not guarantee that the
  retrieved document contains every current law.
- Verify legislation against official Pakistani
  legal publications.
- This application is for educational purposes,
  not professional legal advice.
