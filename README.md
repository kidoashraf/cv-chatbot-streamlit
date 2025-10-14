# **📄 CV RAG Assistant | Dual-Retriever Logic**

An intelligent Streamlit chatbot using **LangChain** and **Google Gemini** to answer questions about Khaled's CV. Features specialized **Dual-Retriever Logic** (standard/project) for high-accuracy RAG. This project demonstrates NLP/VectorDB expertise.

## **🚀 Tech Stack**

| Component | Technology | Role |
| ----- | ----- | ----- |
| **Frontend** | `Streamlit` | Interactive web interface for the chatbot. |
| **Framework** | `LangChain` | Orchestrates the RAG pipeline, chains, and prompt engineering. |
| **LLM** | `Google Gemini` | Generative AI model for synthesizing answers from retrieved context. |
| **Embeddings** | `HuggingFaceEmbeddings` | Converts text chunks into numerical vectors. |
| **Vector DB** | `ChromaDB` | Stores and retrieves document chunks based on semantic similarity. |
| **Data Processing** | `PyPDFLoader`, `pdfplumber` | Extracts, cleans, and structures text from the PDF CV. |
| **Environment** | `Python`, `.env` | Primary language and configuration management. |

## **🛠️ Setup and Installation**

Follow these steps to get the project running locally.

### **Prerequisites**

* Python 3.9+  
* A Google AI API Key (Get one from [Google AI Studio](https://ai.google.dev/))

### **1\. Clone the repository**

git clone \[https://github.com/YourUsername/khaled-cv-rag-assistant.git\](https://github.com/YourUsername/khaled-cv-rag-assistant.git)  
cd khaled-cv-rag-assistant

### **2\. Set up the environment**

Create a virtual environment and install the required dependencies:

\# Create and activate a virtual environment (optional but recommended)  
python \-m venv venv  
source venv/bin/activate  \# On Windows: venv\\Scripts\\activate

\# Install all dependencies  
pip install \-r requirements.txt

### **3\. Configure API Key**

Create a file named **`.env`** in the root directory of the project and add your API key and model configurations:

\# .env  
GEMINI\_API\_KEY="YOUR\_GEMINI\_API\_KEY\_HERE"  
EMBEDDING\_MODEL="sentence-transformers/all-MiniLM-L6-v2"  
LLM\_MODEL="gemini-2.5-flash"

### **4\. Prepare the Data**

You must run the data processing script first to chunk the CV and create the essential `cv_chunks_optimized.json` file. (Note: You'll need the original PDF file, `KhaledAshraf_CV .pdf`, in the directory for this step).

python data\_processing\_Recursive.py

### **5\. Run the Application**

Start the Streamlit application:

streamlit run app.py

The application will open in your browser, where you can start asking questions about Khaled's background, skills, and projects

