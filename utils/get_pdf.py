from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter 


# -----------------------------------------------------------
# Function: Extract text from multiple PDF files
# -----------------------------------------------------------
def get_pdf_text(pdf_docs):
    """
    Reads and extracts text from a list of PDF files.

    Args:
        pdf_docs (list): List of uploaded PDF file objects.

    Returns:
        str: Combined text extracted from all PDF pages.
    """
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        
        # Extract text from each page of the PDF
        for page in pdf_reader.pages:
            text += page.extract_text()

    return text


# -----------------------------------------------------------
# Function: Split extracted text into smaller overlapping chunks
# -----------------------------------------------------------
def get_text_chunks(text):
    """
    Splits long text into smaller chunks for embedding.

    Args:
        text (str): Raw text extracted from PDFs.

    Returns:
        list: List of text chunks.
    """

    # Creates chunks of size 500 characters with 50-character overlap
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = text_splitter.split_text(text)
    return chunks
