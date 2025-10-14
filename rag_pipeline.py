import os
import json
import shutil
import glob
import tempfile
import re
from typing import List
from dotenv import load_dotenv

# LangChain Imports
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.schema import Document
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

# --- Configuration Constants ---
# Use a temporary folder for ChromaDB storage
VECTOR_DB_DIR = os.path.join(tempfile.gettempdir(), f"cv_vector_db_{os.getpid()}")
CHUNKS_FILE = "cv_chunks_optimized.json"

class RAGPipeline:
    """
    Manages the RAG process: loading documents, creating the vector store, 
    and handling both standard and project-focused queries.
    """
    def __init__(self):
        self.api_key = os.getenv('GEMINI_API_KEY')
        self.embedding_model = os.getenv('EMBEDDING_MODEL', 'sentence-transformers/all-MiniLM-L6-v2')
        self.llm_model = os.getenv('LLM_MODEL', 'gemini-2.5-flash')
        
        # Check API Key before initialization
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY environment variable is not set. Please check your .env file.")

        # Clean up any old vector store temp folders
        for old_path in glob.glob(os.path.join(tempfile.gettempdir(), "cv_vector_db_*")):
            try:
                shutil.rmtree(old_path, ignore_errors=True)
            except Exception:
                pass
        
        # Initialize LLM and Embeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.embedding_model,
            model_kwargs={'device': 'cpu'}
        )

        self.llm = ChatGoogleGenerativeAI(
            model=self.llm_model,
            temperature=0.1,
            google_api_key=self.api_key
        )
        
        self.vectorstore = None
        self.qa_chain_standard = None
        
        print("✅ RAGPipeline initialized successfully.")


    def load_and_prepare_documents(self) -> List[Document]:
        """Loads documents from the optimized JSON file."""
        if not os.path.exists(CHUNKS_FILE):
            print(f"❌ Document file not found: {CHUNKS_FILE}. Ensure you've run the data processing step.")
            return []
            
        print(f"📄 Loading documents from {CHUNKS_FILE}...")
        with open(CHUNKS_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)

        documents = []
        for item in data:
            doc = Document(
                page_content=item['content'],
                metadata=item['metadata']
            )
            documents.append(doc)
            
        print(f"   Loaded {len(documents)} document chunks.")
        return documents


    def create_vector_store(self, documents: List[Document]) -> bool:
        """
        Creates and persists the Chroma vector store if it doesn't exist.
        Uses the unique temporary directory path.
        """
        print(f"💾 Creating/Loading vector store at: {VECTOR_DB_DIR}")
        
        try:
            # We always create a new one in the temp directory for simplicity and reliability
            self.vectorstore = Chroma.from_documents(
                documents=documents, 
                embedding=self.embeddings,
                persist_directory=VECTOR_DB_DIR
            )
            print("   Vector store created/persisted successfully.")
            return True
        except Exception as e:
            print(f"❌ Error creating vector store: {e}")
            return False


    def setup_qa_chain(self) -> bool:
        """Sets up the standard RetrievalQA chain."""
        if not self.vectorstore:
            print("❌ Cannot set up QA chain: Vector store is not initialized.")
            return False

        # --- Standard Prompt Template (IMPROVED INSTRUCTION) ---
        standard_prompt_template = """
        You are an AI assistant specialized in answering questions about Khaled Ashraf's Curriculum Vitae (CV).
        Your primary goal is to answer questions using the provided CV context.
        Maintain a professional, concise, and helpful tone.

        # INSTRUCTION FOR OUT-OF-SCOPE QUESTIONS (FIX)
        If the user asks a question clearly unrelated to Khaled's CV (e.g., general knowledge, weather),
        politely state that you are an expert on Khaled's background, and encourage them to ask about his projects, skills, or education instead. Do not try to answer non-CV related questions.

        # CRUCIAL INSTRUCTION FOR FOCUS FIELD
        If the user asks about Khaled's focus field, specialization, or area of expertise, analyze the combination of his Education (B.Eng Mechatronics), Skills (Embedded Systems, PLCs, C/C++, CAD), Projects (Robotics, Clinic Management System), and Extracurricular Activities (ASME Robotics, CURT Gen AI) to synthesize an answer. The combined evidence points strongly towards **Mechatronics, Embedded Systems, and Robotics**. Use these fields in your answer. Do not state that the information is missing.

        Context:
        {context}

        Question: {question}
        """
        STANDARD_PROMPT = PromptTemplate(
            template=standard_prompt_template, 
            input_variables=["context", "question"]
        )

        # Set up standard retrieval chain
        self.qa_chain_standard = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            # Increased k from 4 to 6 to grab more diverse, high-value chunks (like Education/Skills) 
            # alongside the high-scoring Contact chunk for general queries.
            retriever=self.vectorstore.as_retriever(search_kwargs={"k": 6}),
            chain_type_kwargs={"prompt": STANDARD_PROMPT},
            return_source_documents=True
        )
        print("🔗 Standard QA Chain setup complete.")
        return True


    def query_standard(self, question: str) -> dict:
        """Queries the standard RAG chain for general CV information."""
        if not self.qa_chain_standard:
            print("❌ Standard QA chain not initialized.")
            return {}
            
        print(f"🔍 Executing Standard Query: {question}")
        return self.qa_chain_standard.invoke({"query": question})


    def query_projects(self, question: str) -> dict:
        """
        Queries the RAG chain using a specific filter for the 'Projects' section 
        to ensure high relevance for project-related questions.
        """
        if not self.vectorstore:
            print("❌ Vector store not initialized for project query.")
            return {}

        # --- Project-Focused Prompt Template ---
        project_prompt_template = """
        You are a highly detailed and precise AI analyst. Your task is to summarize the details of the projects 
        mentioned in the context, focusing only on the specific project(s) requested in the question.
        Ensure you include the technologies, timeline, and main outcome or implementation details for the project(s) found.
        Your answer must be based STRICTLY on the provided context (Project section chunks).

        Context (Projects):
        {context}

        Question: {question}
        """
        PROJECT_PROMPT = PromptTemplate(
            template=project_prompt_template, 
            input_variables=["context", "question"]
        )

        # Create a project-focused retriever using a metadata filter
        project_retriever = self.vectorstore.as_retriever(
            search_type="mmr", # Using MMR for diversity in projects retrieved
            search_kwargs={
                "k": 6, 
                "filter": {"section": "Projects"} # Crucial filter for project specialization
            }
        )

        project_qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=project_retriever,
            chain_type_kwargs={"prompt": PROJECT_PROMPT},
            return_source_documents=True
        )
        
        print(f"🔍 Executing Project-Focused Query: {question}")
        return project_qa_chain.invoke({"query": question})

# Example usage (for testing purposes, disabled during Streamlit run)
if __name__ == "__main__":
    print("🚀 Initializing RAG Pipeline for Testing")
    print("=" * 60)
    
    try:
        rag = RAGPipeline()
        documents = rag.load_and_prepare_documents()
        
        if not documents:
            exit()
        
        if not rag.create_vector_store(documents):
            exit()
        
        if not rag.setup_qa_chain():
            exit()
        
        print("\n🎯 RAG PIPELINE READY!")
        
        # Test project query
        project_q = "Tell me about the 3-Jaw Bearing Puller project and the technologies used."
        print(f"\n{'='*50}\n🚀 PROJECT TEST: '{project_q}'\n{'='*50}")
        result_project = rag.query_projects(project_q)
        print("RESULT:")
        print(result_project['result'])
        
        # Test standard query (the problematic one)
        standard_q = "which field do you think khaled is focusing on?"
        print(f"\n{'='*50}\n🚀 STANDARD TEST: '{standard_q}'\n{'='*50}")
        result_standard = rag.query_standard(standard_q)
        print("RESULT:")
        print(result_standard['result'])
            
    except Exception as e:
        print(f"❌ Pipeline failed: {e}")
        import traceback
        traceback.print_exc()
