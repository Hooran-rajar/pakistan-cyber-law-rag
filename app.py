
import os
import re
import hashlib
import tempfile

# Limit CPU threads to reduce resource usage on Streamlit Cloud.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import streamlit as st
import fitz
import faiss
import numpy as np
import gdown

from sentence_transformers import SentenceTransformer
from groq import Groq


# ==========================================
# 1. APPLICATION CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Pakistan Cyber Law Assistant",
    page_icon="⚖️",
    layout="wide"
)

DRIVE_FILE_ID = "1iseg7L2rFVcd3W8IKhIRz3alNv9Yf_vX"

# Construct a direct download URL using the file ID.
DOWNLOAD_URL = f"https://drive.google.com/uc?id={DRIVE_FILE_ID}"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

st.title("⚖️ Pakistan Cyber Law Assistant")

st.caption(
    "AI-powered legal document assistant using RAG, FAISS and Groq"
)


# ==========================================
# 2. DOWNLOAD PDF FROM GOOGLE DRIVE
# ==========================================

@st.cache_data(show_spinner=False, max_entries=2)
def download_pdf():

    with tempfile.NamedTemporaryFile(
        suffix=".pdf",
        delete=False
    ) as temp_file:
        pdf_path = temp_file.name

    try:
        # No fuzzy/fuzz argument is needed.
        result = gdown.download(
            url=DOWNLOAD_URL,
            output=pdf_path,
            quiet=True
        )

        if not result or not os.path.exists(pdf_path):
            raise ValueError(
                "Google Drive PDF download failed. "
                "Check the sharing permissions."
            )

        with open(pdf_path, "rb") as file:
            pdf_bytes = file.read()

        if not pdf_bytes.startswith(b"%PDF"):
            raise ValueError(
                "Downloaded file is not a valid PDF. "
                "Make sure the Google Drive file is shared "
                "with Anyone with the link."
            )

        return pdf_bytes

    finally:
        if os.path.exists(pdf_path):
            os.remove(pdf_path)


# ==========================================
# 3. LOAD EMBEDDING MODEL
# ==========================================

@st.cache_resource(show_spinner=False)
def load_embedding_model():

    model = SentenceTransformer(
        EMBEDDING_MODEL,
        device="cpu"
    )

    return model


# ==========================================
# 4. PDF TEXT EXTRACTION
# ==========================================

def extract_pdf_text(pdf_bytes):

    pages = []

    with fitz.open(
        stream=pdf_bytes,
        filetype="pdf"
    ) as document:

        for page_number, page in enumerate(document):

            text = page.get_text("text")

            text = re.sub(
                r"\s+",
                " ",
                text
            ).strip()

            if text:
                pages.append({
                    "page": page_number + 1,
                    "text": text
                })

    if not pages:
        raise ValueError(
            "No readable text found in the PDF. "
            "The document may require OCR."
        )

    return pages


# ==========================================
# 5. TEXT CHUNKING
# ==========================================

def create_chunks(
    pages,
    chunk_size=180,
    overlap=30
):

    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Invalid chunk settings. Overlap must be "
            "smaller than chunk size."
        )

    chunks = []

    for page in pages:

        words = page["text"].split()

        start = 0

        while start < len(words):

            end = start + chunk_size

            chunk_text = " ".join(
                words[start:end]
            )

            if chunk_text.strip():
                chunks.append({
                    "text": chunk_text,
                    "page": page["page"]
                })

            if end >= len(words):
                break

            start = end - overlap

    return chunks


# ==========================================
# 6. BUILD FAISS VECTOR DATABASE
# ==========================================

@st.cache_resource(show_spinner=False, max_entries=2)
def build_vector_database(pdf_bytes):

    # Load the cached embedding model.
    embedding_model = load_embedding_model()

    # Extract PDF content.
    pages = extract_pdf_text(pdf_bytes)

    # Divide document into chunks.
    chunks = create_chunks(pages)

    if not chunks:
        raise ValueError(
            "No text chunks were generated from the PDF."
        )

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    # Generate embeddings in smaller batches.
    embeddings = embedding_model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        batch_size=8,
        show_progress_bar=False
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    # Create FAISS index.
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    return (
        index,
        chunks,
        embedding_model,
        len(pages)
    )


# ==========================================
# 7. RETRIEVE RELEVANT LEGAL INFORMATION
# ==========================================

def retrieve_context(
    question,
    index,
    chunks,
    embedding_model,
    top_k=4,
    threshold=0.25
):

    query_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    )

    scores, indices = index.search(
        query_embedding,
        min(top_k, index.ntotal)
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        if float(score) < threshold:
            continue

        results.append({
            "text": chunks[idx]["text"],
            "page": chunks[idx]["page"],
            "score": float(score)
        })

    return results


# ==========================================
# 8. GROQ API CONFIGURATION
# ==========================================

def get_groq_api_key():

    try:
        secret_key = st.secrets.get(
            "GROQ_API_KEY",
            ""
        )
    except Exception:
        secret_key = ""

    return (
        secret_key
        or os.getenv("GROQ_API_KEY", "")
    )


def generate_answer(
    question,
    context,
    model_name,
    technical_level,
    response_size,
    language,
    temperature
):

    api_key = get_groq_api_key()

    if not api_key:
        raise ValueError(
            "Groq API key is missing. "
            "Add GROQ_API_KEY to Streamlit Secrets."
        )

    client = Groq(api_key=api_key)

    system_prompt = f"""
You are Pakistan Cyber Law Assistant.

Your task is to answer questions about Pakistani
cyber laws using the supplied retrieved PDF context.

IMPORTANT RULES:

1. Use the supplied context as your primary source.
2. Never invent legal sections, penalties, laws,
   punishments or legal references.
3. If the retrieved context does not contain
   sufficient information, clearly say:

   "This information was not found in the
   uploaded cyber law document."

4. Do not confuse different legal sections.
5. Explain the relevant legal provision when available.
6. Distinguish between allegations and proven offences.
7. Never claim that someone is legally guilty.
8. Do not pretend to be a lawyer or court.
9. Do not treat general explanations as legal advice.
10. If the document is outdated or incomplete,
    explain that the user should verify current law.

RESPONSE SETTINGS:

Technical level: {technical_level}
Response size: {response_size}
Response language: {language}

CITATIONS:

Mention the relevant section number only if it
appears in the supplied context.

Include the supplied PDF page number when possible.

RETRIEVED LEGAL CONTEXT:

{context}
"""

    user_prompt = f"""
Question:

{question}

Answer using the retrieved legal context.
If the context does not support an answer,
say that the information was not found.
"""

    token_limits = {
        "Short": 350,
        "Medium": 650,
        "Detailed": 1000
    }

    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        temperature=temperature,
        max_tokens=token_limits[response_size]
    )

    return response.choices[0].message.content


# ==========================================
# 9. SIDEBAR SETTINGS
# ==========================================

st.sidebar.header("⚙️ Assistant Settings")

technical_level = st.sidebar.selectbox(
    "Technical Level",
    [
        "Beginner",
        "Intermediate",
        "Advanced"
    ],
    index=0
)

response_size = st.sidebar.selectbox(
    "Response Size",
    [
        "Short",
        "Medium",
        "Detailed"
    ],
    index=1
)

language = st.sidebar.selectbox(
    "Response Language",
    [
        "English",
        "Urdu",
        "Roman Urdu"
    ]
)

model_name = st.sidebar.text_input(
    "Groq Model",
    value="llama-3.3-70b-versatile",
    help="Enter an active model ID from Groq."
)

top_k = st.sidebar.slider(
    "Number of Retrieved Chunks",
    min_value=2,
    max_value=8,
    value=4
)

threshold = st.sidebar.slider(
    "Similarity Threshold",
    min_value=0.0,
    max_value=1.0,
    value=0.25,
    step=0.05
)

temperature = st.sidebar.slider(
    "Creativity",
    min_value=0.0,
    max_value=1.0,
    value=0.2,
    step=0.1
)

show_sources = st.sidebar.checkbox(
    "Show Retrieved Legal Sources",
    value=True
)

st.sidebar.divider()

st.sidebar.caption(
    "Embeddings and FAISS run locally. "
    "Groq is used for answer generation."
)


# ==========================================
# 10. LOAD PDF AND CREATE KNOWLEDGE BASE
# ==========================================

st.subheader("📚 Legal Knowledge Base")

uploaded_pdf = st.file_uploader(
    "Upload a different cyber law PDF (optional)",
    type=["pdf"]
)

try:

    if uploaded_pdf is not None:

        pdf_bytes = uploaded_pdf.getvalue()

        if not pdf_bytes.startswith(b"%PDF"):
            raise ValueError(
                "The uploaded file is not a valid PDF."
            )

    else:

        with st.spinner(
            "Downloading Pakistan cyber law PDF..."
        ):
            pdf_bytes = download_pdf()

    pdf_hash = hashlib.sha256(
        pdf_bytes
    ).hexdigest()

    with st.spinner(
        "Extracting text and creating FAISS embeddings..."
    ):

        (
            faiss_index,
            chunks,
            embedding_model,
            total_pages
        ) = build_vector_database(pdf_bytes)

    st.success(
        "Cyber law knowledge base is ready!"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "PDF Pages",
        total_pages
    )

    col2.metric(
        "Text Chunks",
        len(chunks)
    )

    col3.metric(
        "FAISS Vectors",
        faiss_index.ntotal
    )

    with st.expander("Knowledge Base Information"):

        st.write(
            "Embedding model:",
            EMBEDDING_MODEL
        )

        st.write(
            "Vector database:",
            "FAISS"
        )

        st.write(
            "Distance metric:",
            "Cosine similarity"
        )

        st.write(
            "PDF SHA256:",
            pdf_hash[:16] + "..."
        )

except Exception as error:

    st.error(
        f"Knowledge base error: {error}"
    )

    st.info(
        "Check the Google Drive sharing permissions "
        "and Streamlit Cloud logs for more details."
    )

    st.stop()


# ==========================================
# 11. CHAT HISTORY
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []


for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ==========================================
# 12. USER QUESTION AND RAG WORKFLOW
# ==========================================

question = st.chat_input(
    "Ask anything about Pakistani cyber laws..."
)

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        try:

            # Step 1: Retrieve relevant chunks.
            with st.spinner(
                "Searching relevant legal provisions..."
            ):

                results = retrieve_context(
                    question=question,
                    index=faiss_index,
                    chunks=chunks,
                    embedding_model=embedding_model,
                    top_k=top_k,
                    threshold=threshold
                )

            if not results:

                answer = (
                    "This information was not found in "
                    "the uploaded cyber law document. "
                    "The retrieved information was not "
                    "sufficient to answer your question."
                )

            else:

                # Step 2: Prepare retrieved context.
                context = "\n\n".join(
                    [
                        f"PDF Page {item['page']}:\n"
                        f"{item['text']}"
                        for item in results
                    ]
                )

                # Step 3: Generate answer using Groq.
                with st.spinner(
                    "Generating your legal explanation..."
                ):

                    answer = generate_answer(
                        question=question,
                        context=context,
                        model_name=model_name,
                        technical_level=technical_level,
                        response_size=response_size,
                        language=language,
                        temperature=temperature
                    )

            st.markdown(answer)

            # Step 4: Display retrieved sources.
            if show_sources and results:

                with st.expander(
                    "📖 Retrieved Legal Sources"
                ):

                    for number, item in enumerate(
                        results,
                        start=1
                    ):

                        st.markdown(
                            f"**Source {number} — "
                            f"PDF Page {item['page']}**"
                        )

                        st.caption(
                            "Similarity: "
                            f"{item['score']:.3f}"
                        )

                        st.write(item["text"])

                        st.divider()

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

        except Exception as error:

            st.error(
                f"Unable to generate answer: {error}"
            )


# ==========================================
# 13. CHAT MANAGEMENT
# ==========================================

st.sidebar.divider()

if st.sidebar.button(
    "🗑️ Clear Chat History",
    use_container_width=True
):

    st.session_state.messages = []

    st.rerun()


# ==========================================
# 14. LEGAL DISCLAIMER
# ==========================================

st.divider()

st.caption(
    """
    ⚖️ Disclaimer: This application provides educational
    information based on the uploaded legal document.
    It is not a substitute for professional legal advice.
    Always verify current legislation using official
    Pakistani legal publications.
    """
)
