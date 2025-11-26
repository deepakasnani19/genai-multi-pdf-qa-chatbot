from utils.get_pdf import get_pdf_text
from utils.get_pdf import get_text_chunks
from utils.get_embeddings import create_chroma_db
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from utils.get_query_chroma import query_chroma
from langchain_ollama import OllamaLLM
import chromadb
import os
from dotenv import load_dotenv

# -------------------------------------------------------------
# Load environment variables (Google API Key)
# -------------------------------------------------------------
load_dotenv()
persistent_dir_path=os.getenv("persistent_directory_path")
collection_name=os.getenv("collection")



# -------------------------------------------------------------
# Initialize Ollama LLM (local model)
# -------------------------------------------------------------
# tinyllama model will run locally through Ollama (very lightweight)
llm = OllamaLLM(model="tinyllama", temperature=0.2)

# -------------------------------------------------------------
# Load Existing ChromaDB (persistent vector database)
# -------------------------------------------------------------
persist_directory_main = persistent_dir_path


# Connect to existing ChromaDB
client = chromadb.PersistentClient(path=persist_directory_main)

# Load the collection created earlier during PDF embedding
collection = client.get_collection(collection_name)


# -------------------------------------------------------------
# Strict RAG Chain (Anti-hallucination)
# -------------------------------------------------------------
def create_strict_rag_chain(llm, retriever):
    """
    Creates a strict RAG pipeline where:
    - Retriever gets the most relevant chunks from ChromaDB
    - Prompt enforces strict anti-hallucination rules
    - LLM answers only using context from retriever
    """

    template = """You are a precise AI assistant that answers questions based ONLY on the provided context.

STRICT RULES:
1. ANSWER ONLY using information from the context below
2. If the answer is not in the context, say "I cannot find this information in the documents"
3. NEVER make up information, names, numbers, or facts
4. NEVER add information not present in the context
5. If context is unclear, say "The documents do not provide clear information about this"
6. Keep answers concise and factual

CONTEXT:
{context}

QUESTION: 
{question}

STRICT ANSWER:"""

    # Prompt template for RAG pipeline
    prompt = ChatPromptTemplate.from_template(template)

    # Build complete RAG pipeline
    rag_chain = (
        {
            "context": retriever,           # retrieve relevant chunks
            "question": RunnablePassthrough()  # pass question directly
        }
        | prompt     # insert into prompt
        | llm        # send to LLM
        | StrOutputParser()   # convert LLM output to plain string
    )
    
    return rag_chain


# -------------------------------------------------------------
# Retriever: Connects to ChromaDB and returns cleaned context
# -------------------------------------------------------------
def get_retriever_from_chroma(persist_directory):
    """
    Connect to persistent ChromaDB and return
    a retriever function that fetches top-3 relevant chunks.
    """

    client = chromadb.PersistentClient(path=persist_directory)
    collection = client.get_collection("internal_docs_collection")
    
    def chroma_retriever(question):
        """
        Takes a user question, performs semantic search,
        returns clean text chunks (removes Q/A patterns)
        """
        results = collection.query(
            query_texts=[question],
            n_results=3
        )
        
        if results['documents'] and results['documents'][0]:

            # Remove "Human:", "AI:", "Question:", "Answer:" etc.
            cleaned_docs = []
            for doc in results['documents'][0]:
                import re

                # remove unwanted tags
                cleaned = re.sub(
                    r'^(Human:|AI:|Question:|Answer:).*$',
                    '',
                    doc,
                    flags=re.MULTILINE
                )

                # remove multiple empty lines
                cleaned = re.sub(r'\n\s*\n', '\n', cleaned)

                # keep only real text
                if cleaned.strip():
                    cleaned_docs.append(cleaned.strip())
            
            # join all chunks as final context
            context = "\n\n".join(cleaned_docs)
            return context
        
        return "No relevant documents found."
    
    return chroma_retriever


# -------------------------------------------------------------
# Initialize Retriever & Build Strict RAG Chain
# -------------------------------------------------------------
retriever = get_retriever_from_chroma(persist_directory_main)

rag_chain = create_strict_rag_chain(llm, retriever)




