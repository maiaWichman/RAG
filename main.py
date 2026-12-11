from pypdf import PdfReader
import os
import ollama
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

def read_pdfs(dir_path) -> dict:
    """
    Get a dictionary of PDF files in the specified directory with their text content.
    
    params
    -----
    dir_path: str 
        The path to the directory to search for PDF files.

    returns
    -----
    dict: A dictionary where keys are PDF file names and values are lists of text from each page.
    """
    paths = os.listdir(dir_path)
    pdf_names = [f for f in paths if f.endswith('.pdf')]

    pdf_pages = {}
    for pdf in pdf_names:
        print(pdf)
        reader = PdfReader(os.path.join(dir_path, pdf))
        print(f"Number of pages in {pdf}: {len(reader.pages)}")
        
        pages = [page.extract_text().strip() for page in reader.pages]
        pdf_pages[pdf] = pages

    return pdf_pages


def text_splitter(pdf_pages_dict, chunk_size=1000, overlap=100) -> dict:
    """
    Split text from PDFs into chunks.
    
    params
    -----
    pdf_pages_dict: dict
        A dictionary where keys are PDF file names and values are lists of text from each page.
    chunk_size: int
        The maximum character size of each text chunk.
    overlap: int
        The number of characters to overlap between chunks.

    returns
    -----
    dict: A dictionary where keys are PDF file names and values are lists of text chunks.
    """
    pdf_chunks_dict = {}
    for pdf, pages in pdf_pages_dict.items():
        combined_text = ''
        print(f"Number of pages: {len(pages)}")
        for page in pages:
            combined_text += ' ' + page
       
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            length_function=len,
            is_separator_regex=False,
        )
        chunks = splitter.create_documents([combined_text])
        chunk_content = [chunk.page_content for chunk in chunks]
        pdf_chunks_dict[pdf] = chunk_content

    return pdf_chunks_dict


def embed(text: str) -> list:
    """
    Embed text using the Ollama embedding model.
    
    params
    -----
    text: str
        The text to be embedded.

    return 
    -----
    list: A list of the embedding for the input text.
    """
    embedding = ollama.embed(
        model='embeddinggemma',
        input=text
    ) # These are L2-normalized embeddings

    return embedding['embeddings']


def embed_batch(texts: list) -> list:
    """
    Embed a batch of texts using the Ollama embedding model.
    
    params
    -----
    texts: list
        A list of strings to be embedded.

    return 
    -----
    list: A list of embeddings for the input texts.
    """
    batch = ollama.embed(
        model='embeddinggemma',
        input=texts
    )

    return batch['embeddings']


def embed_pdf_chunks(pdf_chunks_dict, batch_size=50) -> dict:
    """
    Embed chunks of text from PDFs using the Ollama embedding model.
    
    params
    -----
    pdf_chunks_dict: dict
        A dictionary where keys are PDF file names and values are lists of text chunks.

    return 
    -----
    dict: A dictionary where keys are PDF file names and values are lists of embeddings for the text chunks.
    """
    pdf_embeddings_dict = {}
    for pdf, chunks in pdf_chunks_dict.items():
        embeddings = []
        # Ran into some errors when trying to embed all
        # chunks at once, so we will batch
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i+batch_size]
            batch_embeddings = embed_batch(batch)
            embeddings.extend(batch_embeddings)
        pdf_embeddings_dict[pdf] = embeddings

    return pdf_embeddings_dict
    

def cosine_similarity(a, b) -> float:
    """
    Calculates the cosine similarity between two vectors.
    https://en.wikipedia.org/wiki/Cosine_similarity
    """
    a_mag = np.linalg.norm(a)
    b_mag = np.linalg.norm(b)
    ab_dot = np.dot(a,b)

    return ab_dot / (a_mag * b_mag)


def search(query: str, pdf_chunks: dict, pdf_embedded_chunks: dict, top_k=5) -> dict:
    """
    Takes a query along with the PDF chunks and their embeddings
    and returns the top_k most similar chunks for each PDF based on
    cosine similarity.

    params
    -----
    query: str
        The search query string.
    pdf_chunks: dict
        A dictionary where keys are PDF file names and values are lists of text chunks.
    pdf_embedded_chunks: dict
        A dictionary where keys are PDF file names and values are lists of embeddings for the text chunks
    top_k: int
        The number of top similar chunks to return for each PDF.

    return
    -----
    dict: A dictionary where keys are the PDf file names and the values are a list of tuples
          containing the top_k most similar chunks and their cosine similarity scores.
          e.g. {'pdf_name.pdf': [('chunk1', score1), ('chunk2', score2), ...]}

    example
    -----


    """
    embedded_query = embed(query)[0]

    results = {}
    for pdf, embeddings in pdf_embedded_chunks.items():
        cosims = [cosine_similarity(embedded_query, emb) for emb in embeddings]
        top_i = np.argsort(cosims)[-top_k:] # argsort returns indices
        pdf_chunks = pdf_chunks[pdf]
        top_chunks = [(pdf_chunks[i], cosims[i]) for i in top_i]
        results[pdf] = top_chunks

    return results
    

def process_pdfs(dir_path: str):
    """
    Read in PDF files, chunk their text, and embed each chunk.
    
    params
    -----
    dir_path: str 
        The path to the directory to search for PDF files.

    returns
    -----
    dict: A dictionary where keys are PDF file names and values are lists of text from each page.
    """
    pdf_pages = read_pdfs(dir_path)
    pdf_chunks = text_splitter(pdf_pages)
    pdf_embedded_chunks = embed_pdf_chunks(pdf_chunks, 50)

    return pdf_chunks, pdf_embedded_chunks

if __name__ == "__main__":
    # Read PDFs from the 'Data' directory
    pdf_pages = read_pdfs('Data')

    # Split text from the PDFs into chunks
    pdf_chunks = text_splitter(pdf_pages)

    # Embed the chunks of text from the PDFs
    pdf_embedded_chunks = embed_pdf_chunks(pdf_chunks, 50)

    # Example
    pdf_name = 'An Introduction to Statistical Learning with Applications in Python.pdf'
    example_chunks = pdf_chunks[pdf_name]
    example_embeddings = pdf_embedded_chunks[pdf_name]

    #print(example_embeddings[0])
    #print(type(example_embeddings[0]))

    search_results = search("What does a dog do?", pdf_chunks, pdf_embedded_chunks, top_k=5)

    print("Search Results:")
    for pdf, chunks in search_results.items():
        print(f"\nPDF: {pdf}")
        print()
        for i, chunk in enumerate(chunks):
            print(f"Chunk {i+1}: {chunk[0]} (Cosine Similarity: {chunk[1]:.4f})...")
            print()