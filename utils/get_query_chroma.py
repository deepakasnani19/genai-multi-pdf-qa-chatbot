def query_chroma(collection, query_text, top_k=5):
    """
    Queries ChromaDB to retrieve the most relevant text chunks
    based on the user's input query.

    Args:
        collection: ChromaDB collection object used for semantic search.
        query_text (str): User query to match against stored embeddings.
        top_k (int): Number of similar chunks to retrieve.

    Returns:
        list: A list of the most relevant text chunks.
    """

    # Perform semantic search on the vector database
    results = collection.query(
        query_texts=[query_text],
        n_results=top_k
    )

    # The API returns documents as a nested list — extract the first list
    relevant_chunks = results['documents'][0]

    return relevant_chunks
