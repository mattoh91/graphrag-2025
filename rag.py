import os
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
# Updated imports for modern LangChain API (modular structure)
from langchain_text_splitters import CharacterTextSplitter 
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.embeddings import HuggingFaceEmbeddings

def load_environment():
    """Loads environment variables and configures OpenRouter."""
    load_dotenv()
    
    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
    if not OPENROUTER_API_KEY:
        raise ValueError("OPENROUTER_API_KEY not found in .env file")
    
    # Configure OpenRouter
    openrouter_base_url = "https://openrouter.ai/api/v1"
    
    # Use a fast, free model on OpenRouter for this task
    llm = ChatOpenAI(
        model="meta-llama/llama-3.3-70b-instruct:free",
        openai_api_key=OPENROUTER_API_KEY,
        openai_api_base=openrouter_base_url,
        temperature=0.1,
        max_tokens=300
    )
   
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    return llm, embeddings

def setup_buggy_rag_pipeline(embeddings):
    """Creates the buggy RAG pipeline."""
    
    print("Setting up RAG pipeline...")
    print("Loading documents...")
    doc_path = os.path.join(os.path.dirname(__file__), "documents")
    loader = DirectoryLoader(
        doc_path,
        glob="**/*.md",
        show_progress=True,
        use_multithreading=True
    )
    
    try:
        docs = loader.load()
    except Exception as e:
        print(f"Error loading documents: {e}")
        print("Please ensure the 'documents' folder exists.")
        return None

    if not docs:
        print("No documents loaded! Did you create the 'documents' folder and add files?")
        return None
    
    print(f"Loaded {len(docs)} documents.")


    print("Splitting documents...")
    # RecursiveCharacterTextSplitter respects document structure (paragraphs, sentences, words)
    text_splitter = CharacterTextSplitter (
        chunk_size=250,
        chunk_overlap=10
    )
    splits = text_splitter.split_documents(docs)
    print(f"Split into {len(splits)} chunks. {splits}")

    # Create vector store
    print("Creating vector store...")
    try:
        vectorstore = FAISS.from_documents(documents=splits, embedding=embeddings)
    except Exception as e:
        print(f"Error creating vector store. Is your API key valid? {e}")
        return None
    

    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
    
    print("Pipeline setup complete.")
    return retriever

def create_chain(llm, retriever):
    """Creates the LLM chain with a naive prompt."""

    prompt_template_str = """
    {context}

    Answer the question below.
    {question}
    """
    
    prompt = PromptTemplate(
        template=prompt_template_str,
        input_variables=["context", "question"]
    )

    def format_docs(docs):
        """Prepares retrieved documents for the prompt."""
        return "\n\n---\n\n".join([d.page_content for d in docs])

    # Create the RAG chain using LangChain Expression Language (LCEL)
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain

def get_rag_answerer():
    """Initializes the RAG pipeline and returns an answer_question function."""
    try:
        llm, embeddings = load_environment()
    except ValueError as e:
        raise RuntimeError(str(e))
    retriever = setup_buggy_rag_pipeline(embeddings)
    if not retriever:
        raise RuntimeError("Failed to initialize RAG pipeline.")
    rag_chain = create_chain(llm, retriever)
    def answer_question(question: str) -> str:
        return rag_chain.invoke(question)
    return answer_question

def main():
    """Main function to run the RAG bot in interactive mode."""
    try:
        llm, embeddings = load_environment()
    except ValueError as e:
        print(e)
        return

    retriever = setup_buggy_rag_pipeline(embeddings)
    if not retriever:
        print("Failed to initialize RAG pipeline. Exiting.")
        return

    rag_chain = create_chain(llm, retriever)

    print("\n✅ NexusTech RAG Bot (Buggy Version) is ready.")
    print("   Test it with questions like:")
    print("   - 'What is MonoCore?'")
    print("   - 'How many vacation days does a project manager get?' (This will fail)")
    print("   - 'Who is Alice Johnson's manager?' (This will also fail)")
    print("   - 'How many active users were there in 2021?' (This will also fail)")
    print("   - 'What was the answer to the first question I asked?' (This will fail too)")
    print("\nType 'exit' to quit.")

    while True:
        query = input("\nAsk a question: ")
        if query.lower().strip() == 'exit':
            break
        if not query.strip():
            continue
        print("Thinking...", flush=True)
        try:
            answer = rag_chain.invoke(query)
            print("\nAnswer:", answer)
        except Exception as e:
            print(f"An error occurred: {e}")
            print("This might be an API key or connection issue.")

if __name__ == "__main__":
    main()