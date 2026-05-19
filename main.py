import os
import streamlit as st
import time
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_classic.chains import RetrievalQAWithSourcesChain
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_classic.document_loaders import UnstructuredURLLoader
from langchain_classic.vectorstores import FAISS


from dotenv import load_dotenv
load_dotenv()  # Loads environment variables from .env (Make sure to use GOOGLE_API_KEY)

st.title("News Research Tool 📈")
st.sidebar.title("News Article URLs")

urls = []
for i in range(3):
    url = st.sidebar.text_input(f"URL {i+1}")
    urls.append(url)

process_url_clicked = st.sidebar.button("Process URLs")
folder_path = "faiss_index_store"

main_placeholder = st.empty()
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")


llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0.9, max_tokens=500)

if process_url_clicked:
    # load data
    loader = UnstructuredURLLoader(urls=urls)
    main_placeholder.text("Data Loading...Started...✅✅✅")
    data = loader.load()
    
    # split data
    text_splitter = RecursiveCharacterTextSplitter(
        separators=['\n\n', '\n', '.', ','],
        chunk_size=1000
    )
    main_placeholder.text("Text Splitter...Started...✅✅✅")
    docs = text_splitter.split_documents(data)
    
    # Create Gemini embeddings and save them to FAISS index
    text_embeddings = []
    metadatas = []
    
    for doc in docs:
        # embed_query always targets a single string, meaning it never triggers the batch error
        vector = embeddings.embed_query(doc.page_content)
        text_embeddings.append((doc.page_content, vector))
        metadatas.append(doc.metadata)
        
    
    vectorstore_gemini = FAISS.from_embeddings(text_embeddings, embeddings, metadatas=metadatas)
    
    main_placeholder.text("Embedding Vector Started Building...✅✅✅")
    time.sleep(2)

    # Save the FAISS index to a local folder
    vectorstore_gemini.save_local(folder_path)

query = main_placeholder.text_input("Question: ")
if query:
    if os.path.exists(folder_path):
        vectorstore = FAISS.load_local(folder_path, embeddings, allow_dangerous_deserialization=True)
        chain = RetrievalQAWithSourcesChain.from_llm(llm=llm, retriever=vectorstore.as_retriever())
        result = chain({"question": query}, return_only_outputs=True)
        
        # result will be a dictionary format --> {"answer": "", "sources": [] }
        st.header("Answer")
        st.write(result["answer"])

        # Display sources, if available
        sources = result.get("sources", "")
        if sources:
            st.subheader("Sources:")
            sources_list = sources.split("\n")  # Split the sources by newline
            for source in sources_list:
                st.write(source)