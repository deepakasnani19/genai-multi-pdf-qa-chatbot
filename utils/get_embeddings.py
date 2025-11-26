import os
import chromadb
from chromadb import Client
from chromadb.utils import embedding_functions
from chromadb.config import Settings
from dotenv import load_dotenv

# -------------------------------------------------------------
# Load environment variables (Google API Key)
# -------------------------------------------------------------
load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")
persistent_dir_path=os.getenv("persistent_directory_path")
collection_name=os.getenv("collection")





# Initialize a persistent ChromaDB client
# This creates/saves the database at the given path (vector store)
client = chromadb.PersistentClient(
    path=persistent_dir_path
)


def create_chroma_db(all_chunks, persist_directory=persistent_dir_path):
    """
    Creates and populates ChromaDB with text chunks.

    Args:
        all_chunks (list): List of split text chunks generated from PDF/files.
        persist_directory (str): Directory where ChromaDB should be stored.

    Returns:
        tuple: (client, collection) objects to interact with the vector DB.
    """

    # Create a persistent ChromaDB client at the given directory
    # This ensures the DB is saved locally and reused later
    client = chromadb.PersistentClient(path=persist_directory)

    # Create or load an existing collection for storing document embeddings
    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name='all-MiniLM-L6-v2'  # Embedding model used for vectorization
        )
    )

    # Generate unique IDs and metadata for each chunk
    ids = [f"doc_{i}" for i in range(len(all_chunks))]
    metadatas = [{"source": f"doc_{i}"} for i in range(len(all_chunks))]

    # Store all chunks into the collection (batch insert is faster)
    collection.add(
        documents=all_chunks,
        metadatas=metadatas,
        ids=ids
    )

    # Log the DB location and total items stored
    print("ChromaDB saved to:", persist_directory)
    print("Total chunks in ChromaDB:", len(collection.get()["ids"]))

    return client, collection


# Example usage:
# client, collection = create_chroma_db(all_chunks)
