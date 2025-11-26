# app.py
import streamlit as st
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
import chromadb
from chromadb.utils import embedding_functions
import os
from dotenv import load_dotenv

# -------------------------------------------------------------
# Load environment variables (Google API Key)
# -------------------------------------------------------------
load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")
persistent_dir_path=os.getenv("persistent_directory_path")
collection_name=os.getenv("collection")

# -------------------------------------------------------------
# Initialize Google Gemini LLM
# -------------------------------------------------------------
llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro", temperature=0.2)

# -------------------------------------------------------------
# Initialize ChromaDB (Persistent Vector Store)
# -------------------------------------------------------------
persist_directory = persistent_dir_path
client = chromadb.PersistentClient(path=persist_directory)

# Embedding model for converting text → vectors
embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

# -------------------------------------------------------------
# Streamlit Page Configuration
# -------------------------------------------------------------
st.set_page_config(page_title="Gemini PDF Chatbot", layout="wide")

# Header UI
st.markdown(
    """
    <h1 style='text-align:center; color:#1E90FF;'>💬 Gemini Multi-PDF Chatbot</h1>
    <p style='text-align:center; font-size:17px; color:gray;'>
    Chat with multiple PDFs using Gemini 2.5 Pro — fast, beautiful & reliable.
    </p>
    """,
    unsafe_allow_html=True
)

# -------------------------------------------------------------
# Session Variables (Chat history + DB initialization flag)
# -------------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []

if "collection_initialized" not in st.session_state:
    st.session_state.collection_initialized = False

# -------------------------------------------------------------
# PDF Upload Section
# -------------------------------------------------------------
st.subheader("📄 Upload PDFs")

uploaded_files = st.file_uploader(
    "Upload one or more PDF files", type=["pdf"], accept_multiple_files=True
)

if uploaded_files:

    # Create or reset ChromaDB collection (only once per session)
    if not st.session_state.collection_initialized:
        try:
            client.delete_collection(collection_name)
        except:
            pass

        collection = client.create_collection(
            name=collection_name,
            embedding_function=embedding_func
        )
        st.session_state.collection_initialized = True

    else:
        # Load existing collection if already initialized
        collection = client.get_collection(collection_name)

    # ---------------------------------------------------------
    # Process each uploaded PDF → extract text → chunk → embed
    # ---------------------------------------------------------
    for uploaded_file in uploaded_files:

        st.info(f"⏳ Extracting: {uploaded_file.name} ...")

        pdf_reader = PdfReader(uploaded_file)
        text = ""

        # Extract raw text from PDF pages
        for page in pdf_reader.pages:
            text += page.extract_text() or ""

        # Create text chunks for embedding
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        chunks = splitter.split_text(text)

        # Create IDs + metadata
        ids = [f"{uploaded_file.name}_chunk_{i}" for i in range(len(chunks))]
        metadatas = [{"source": uploaded_file.name} for _ in range(len(chunks))]

        # Store chunks into ChromaDB
        collection.add(documents=chunks, metadatas=metadatas, ids=ids)

        st.success(f"📌 {uploaded_file.name}: Added Successfully!")

    # Save collection to session
    st.session_state.collection = collection
    st.session_state.pdf_ready = True


# -------------------------------------------------------------
# Show Count of Unique PDFs Stored in ChromaDB
# -------------------------------------------------------------
if "collection" in st.session_state:

    meta = st.session_state.collection.get(include=["metadatas"])
    sources = [m["source"] for m in meta["metadatas"]] if meta["metadatas"] else []

    unique_pdf_count = len(set(sources))

    st.markdown(
        f"""
        <div style="padding:10px; background:#E8F4FA; border-radius:10px; width:260px;">
        <h4>📦 PDFs Stored: <span style='color:#1E90FF;'>{unique_pdf_count}</span></h4>
        </div>
        """,
        unsafe_allow_html=True
    )


# -------------------------------------------------------------
# Two-Column Layout (Chat Screen + History Sidebar)
# -------------------------------------------------------------
left, right = st.columns([2, 1])

# ---------------- LEFT: CHAT SECTION -------------------------
with left:
    st.subheader("💬 Ask a Question")

    query = st.text_input("Your Question:")

    # Handle chat request
    if st.button("Send") and query:

        if not st.session_state.get("pdf_ready", False):
            st.warning("Please upload PDFs first.")

        else:
            collection = st.session_state.collection

            # Retrieve best matching chunks for the user's query
            results = collection.query(query_texts=[query], n_results=3)
            context = " ".join(results["documents"][0]) if results["documents"] else "No relevant context."

            # Format previous history for the LLM prompt
            history_txt = "\n".join(
                [f"User: {h['user']}\nAI: {h['ai']}" for h in st.session_state.history]
            )

            # LLM prompt for Gemini
            prompt = f"""
            Answer only using the context.

            Context:
            {context}

            History:
            {history_txt}

            User: {query}
            BOT:
            """

            # Get response from Gemini model
            response = llm.invoke(prompt)

            # Save chat history
            st.session_state.history.append({"user": query, "ai": response.content})

            # Display AI response
            st.markdown(f"### 🤖 Response")
            st.write(response.content)

# ---------------- RIGHT: CHAT HISTORY -------------------------
with right:
    st.subheader("🗂️ Chat History")

    if st.session_state.history:
        for h in reversed(st.session_state.history):
            st.markdown(
                f"""
                <div style='background:#F8FAFC; padding:10px; border-radius:8px; margin-bottom:8px;'>
                <b>You:</b> {h['user']}<br>
                <b>Bot:</b> {h['ai']}
                </div>
                """,
                unsafe_allow_html=True
            )
