📘 Multi-PDF Chatbot (RAG + ChromaDB + Gemini / Ollama)

A Retrieval-Augmented Generation (RAG) based chatbot that allows users to upload multiple PDFs, extract content, store embeddings in ChromaDB, and ask questions with strict anti-hallucination responses using Gemini or Ollama (TinyLlama).

🚀 Features

Upload multiple PDF files

Extract text automatically using PyPDF2

Create chunked text using RecursiveCharacterTextSplitter

Generate embeddings and store them in ChromaDB Persistent DB

Strict RAG system (no hallucination / only context-based answers)

Option to use:

Google Gemini (via API key)

Ollama local models (TinyLlama)

Clean retriever with noise removal

Fully persistent vector database
