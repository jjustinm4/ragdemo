import os
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import LlamaCpp
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA

def main():
    """
    Main function to set up and run the RAG pipeline for the Indian Penal Code.
    """
    print("Step 1: Setting up the Environment...")
    pdf_path = "bns_english.pdf"
    gguf_model_path = "Qwen3-1.7B-Q4_K_M.gguf"
    embedding_model_name = "Qwen/Qwen3-Embedding-0.6B"
    vector_store_path = "ipc_vector_store"

    # --- 2. Data Loading and Processing ---
    print("Step 2: Loading and Processing the PDF...")
    loader = PyPDFLoader(file_path=pdf_path)
    documents = loader.load()
    
    # Chunking the document
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,  # The size of each chunk in characters
        chunk_overlap=150   # Overlap between chunks to maintain context
    )
    docs = text_splitter.split_documents(documents)
    print(f"PDF split into {len(docs)} chunks.")

    # --- 3. Embedding Model ---
    print("\nStep 3: Loading the Embedding Model...")
    # This will download the model from Hugging Face Hub if not cached
    embeddings = HuggingFaceEmbeddings(
        model_name=embedding_model_name,
        model_kwargs={'device': 'cpu'} # Use 'cuda' if you have a GPU
    )

    # --- 4. Vector Store Creation ---
    # Create and save the vector store if it doesn't exist
    if not os.path.exists(vector_store_path):
        print("\nStep 4: Creating and saving the Vector Store...")
        vector_store = FAISS.from_documents(docs, embeddings)
        vector_store.save_local(vector_store_path)
        print("Vector Store created and saved.")
    else:
        print("\nStep 4: Loading existing Vector Store...")
        vector_store = FAISS.load_local(vector_store_path, embeddings, allow_dangerous_deserialization=True)
        print("Vector Store loaded.")

    # --- 5. LLM Setup (Qwen3-1.7B-GGUF) ---
    print("\nStep 5: Setting up the LLM...")
    llm = LlamaCpp(
        model_path=gguf_model_path,
        n_gpu_layers=16,      # Set to a value > 0 if you want to offload layers to GPU
        n_batch=512,         # Should be between 1 and n_ctx
        n_ctx=4096,          # Context window size
        verbose=False,       # Set to True for detailed LLM output
    )

    # --- 6. RAG Chain Setup ---
    print("\nStep 6: Setting up the RAG Chain...")
    
    # Define the retriever which fetches documents from the vector store
    retriever = vector_store.as_retriever(search_kwargs={'k': 4}) # Retrieve top 4 relevant chunks

    # Create a custom prompt template
    prompt_template = """
    ### INSTRUCTIONS:
    You are a helpful legal assistant. Use the following pieces of context from the Indian Penal Code to answer the user's question.
    If you don't know the answer from the provided context, just say that you don't know. Do not try to make up an answer.
    Provide a concise and accurate answer based only on the given text.

    ### CONTEXT:
    {context}

    ### QUESTION:
    {question}

    ### ANSWER:
    """
    
    QA_PROMPT = PromptTemplate(
        template=prompt_template, input_variables=["context", "question"]
    )

    # Create the RetrievalQA chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff", # "stuff" puts all retrieved text into the context
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": QA_PROMPT}
    )

    # --- 7. Querying the System ---
    print("\n--- RAG System Ready. Ask a question about the Indian Penal Code. ---")
    print("--- Type 'exit' to quit. ---")
    
    while True:
        query = input("\nYour Question: ")
        if query.lower() == 'exit':
            break
        
        print("Thinking...")
        result = qa_chain.invoke({"query": query})
        
        print("\n--- Answer ---")
        print(result["result"].strip())
        
        # Optional: Print the sources it used
        print("\n--- Sources ---")
        for i, doc in enumerate(result["source_documents"]):
            print(f"Source {i+1}: (Page {doc.metadata.get('page', 'N/A')})")
            # print(doc.page_content[:200] + "...") # Uncomment to see content snippet

if __name__ == "__main__":
    main()