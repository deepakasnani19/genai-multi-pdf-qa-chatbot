from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
import chromadb
import os
from dotenv import load_dotenv

# -------------------------------------------------------------
# Load environment variables (Google API Key)
# -------------------------------------------------------------
load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")
persistent_dir_path=os.getenv("persistent_directory_path")
# -------------------------------------------------------
# Initialize Gemini model (LLM)
# -------------------------------------------------------
# Using Gemini 2.5 Pro model with low temperature for accurate, factual answers.
llm = ChatGoogleGenerativeAI(
    model='gemini-2.5-pro',
    temperature=0.1,      # Low = less hallucination
    max_output_tokens=500
)

# -------------------------------------------------------
# Create a retriever function from existing ChromaDB
# -------------------------------------------------------
def get_retriever_from_chroma(persist_directory):
    """
    Connects to an existing ChromaDB and returns a retriever function.
    
    The returned function takes a user question, searches the vector DB,
    and returns the most relevant chunks joined as text.
    """

    # Connect to Chroma persistent database
    client = chromadb.PersistentClient(path=persist_directory)

    # Load the collection where embeddings are stored
    collection = client.get_collection("internal_docs_collection")

    def chroma_retriever(question):
        """
        Performs semantic search on ChromaDB for the given question.
        Returns 3 most relevant text chunks.
        """
        results = collection.query(
            query_texts=[question],
            n_results=3
        )

        # If relevant chunks exist, join them as context
        if results['documents'] and results['documents'][0]:
            context = "\n\n".join(results['documents'][0])
            return context

        # If no match found
        return "No relevant information found."
    
    return chroma_retriever


# -------------------------------------------------------
# Create a strict RAG Chain using Gemini
# -------------------------------------------------------
def create_gemini_rag_chain(llm, retriever):
    """
    Creates a RAG pipeline:
    1. Retrieve best context from ChromaDB
    2. Insert into prompt template
    3. Pass through Gemini model
    4. Parse the LLM output
    """

    # Prompt template with strict rules to avoid hallucination
    template = """You are a precise assistant. Answer based ONLY on the provided context.

STRICT RULES:
1. Use ONLY information from the context
2. If answer not in context, say "I cannot find this information in the provided documents"
3. NEVER hallucinate or add external knowledge
4. Keep answers concise and factual

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:"""

    # Build prompt
    prompt = ChatPromptTemplate.from_template(template)
    
    # Build RAG chain: retriever → prompt → LLM → output parser
    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain


# -------------------------------------------------------
# Initialize RAG System
# -------------------------------------------------------
persist_directory_main = persistent_dir_path

# Convert ChromaDB collection into retriever
retriever = get_retriever_from_chroma(persist_directory_main)

# Create complete RAG pipeline
gemini_rag_chain = create_gemini_rag_chain(llm, retriever)



