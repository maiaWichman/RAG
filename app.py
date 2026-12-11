import streamlit as st
import os
from main import read_pdfs

st.title("Simple RAG")

data_folder = "Data"
pdf_files = [f for f in os.listdir(data_folder) if f.endswith('.pdf')]

if st.button("Read in PDFs", help="May take a while."):
    with st.spinner("Reading PDFs..."):
        pdf_pages = read_pdfs(data_folder)
        st.write(f"Done reading PDFs. Found {len(pdf_pages)} PDFs.")