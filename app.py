import streamlit as st
import os
import json
from rag_pipeline import RAGPipeline
from dotenv import load_dotenv
import re

load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Khaled's CV Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .response-box {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 1rem 0;
    }
    .project-focus-tag {
        background-color: #ff9900;
        color: white;
        padding: 0.2rem 0.5rem;
        border-radius: 5px;
        font-size: 0.8rem;
        font-weight: bold;
        margin-left: 10px;
        display: inline-block;
    }
    .source-box {
        background-color: #e8f4fd;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
        font-size: 0.9rem;
    }
    .stButton button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

class StreamlitApp:
    def __init__(self):
        self.rag_pipeline = None
        self.initialize_rag()
    
    def initialize_rag(self):
        """Initialize the RAG pipeline"""
        try:
            # We assume RAGPipeline now exposes query_standard and query_projects
            with st.spinner("🔄 Loading CV Assistant..."):
                self.rag_pipeline = RAGPipeline()
                documents = self.rag_pipeline.load_and_prepare_documents()
                
                if not documents:
                    st.error("❌ Failed to load documents")
                    return False
                
                # Check for existing vector store, or create a new one
                if not self.rag_pipeline.create_vector_store(documents):
                    st.error("❌ Failed to create vector store")
                    return False
                
                # Setup QA Chain (used for standard RAG)
                if not self.rag_pipeline.setup_qa_chain():
                    st.error("❌ Failed to setup QA chain")
                    return False
            
            return True
        except Exception as e:
            st.error(f"❌ Initialization failed: {e}")
            return False

    def _is_project_query(self, question: str) -> bool:
        """Heuristic to detect if the question is primarily about projects."""
        project_keywords = ['project', 'work', 'built', 'designed', 'robotics', 'car', 'calculator', 'app', 'system', 'watch', 'sumo']
        question_lower = question.lower()
        
        # Check if any strong project keyword is present
        if any(keyword in question_lower for keyword in project_keywords):
            return True
        
        # Check for verbs often used when asking about projects
        if any(verb in question_lower for verb in ['worked on', 'done', 'created', 'developed']):
            return True

        return False

    def display_sidebar(self):
        """Display sidebar with information and sample questions"""
        st.sidebar.title("ℹ️ About")
        st.sidebar.markdown("""
        This AI assistant can answer questions about **Khaled Ashraf's CV** including:
        - 🎓 Education & Background
        - 💻 Skills & Technologies  
        - 🚀 Projects & Experience
        - 📜 Certificates & Certifications
        - 🏆 Achievements & Activities
        """)
        
        st.sidebar.markdown("---")
        st.sidebar.subheader("💡 Sample Questions")
        
        sample_questions = [
            "What projects has Khaled worked on?",
            "Tell me about the Autonomous RC car project.",
            "What programming languages does Khaled know?",
            "What is his education background?",
            "What certificates does Khaled have?",
        ]
        
        for question in sample_questions:
            if st.sidebar.button(question, key=f"btn_{question}"):
                st.session_state.user_question = question
        
        st.sidebar.markdown("---")
        st.sidebar.markdown("**🔧 Built with:**")
        st.sidebar.markdown("- Streamlit")
        st.sidebar.markdown("- LangChain")
        st.sidebar.markdown("- Gemini AI")
        st.sidebar.markdown("- ChromaDB")
    
    def display_main_content(self):
        """Display the main chat interface"""
        st.markdown('<div class="main-header">📄 Khaled\'s CV AI Assistant</div>', unsafe_allow_html=True)
        
        # Initialize session state
        if 'conversation_history' not in st.session_state:
            st.session_state.conversation_history = []
        
        if 'user_question' not in st.session_state:
            st.session_state.user_question = ""
        
        # Display conversation history
        for question, answer, sources, is_project_result in st.session_state.conversation_history:
            with st.chat_message("user"):
                st.write(f"**You:** {question}")
            
            with st.chat_message("assistant"):
                header_text = f"**Assistant:**"
                if is_project_result:
                    header_text += '<span class="project-focus-tag">PROJECT FOCUS</span>'
                st.markdown(header_text, unsafe_allow_html=True)
                
                # Display the answer
                st.markdown(answer)
                
                if sources:
                    with st.expander("📚 View Sources"):
                        for i, source in enumerate(sources, 1):
                            st.markdown(f"**Source {i}:** {source}")
        
        # Question input
        col1, col2 = st.columns([4, 1])
        with col1:
            question = st.text_input(
                "Ask a question about Khaled's CV:",
                value=st.session_state.user_question,
                placeholder="e.g., What programming languages does Khaled know?",
                key="question_input"
            )
        with col2:
            ask_button = st.button("Ask", type="primary")
        
        # Clear conversation button
        if st.button("🗑️ Clear Conversation"):
            st.session_state.conversation_history = []
            st.session_state.user_question = ""
            st.rerun()
        
        # Process question
        if ask_button and question:
            st.session_state.user_question = question
            self.process_question(question)
    
    def process_question(self, question):
        """Process a question and display the response using specialized logic."""
        if not self.rag_pipeline:
            st.error("❌ RAG pipeline not initialized")
            return
        
        # Check if it's a project question
        is_project_result = self._is_project_query(question)
        
        with st.spinner("🔍 Searching CV..."):
            try:
                if is_project_result:
                    # Use specialized project retrieval
                    result = self.rag_pipeline.query_projects(question)
                else:
                    # Use standard RAG retrieval
                    result = self.rag_pipeline.query_standard(question)
                
                if result:
                    answer = result.get('result', 'No answer found.')
                    
                    # Extract sources in a readable format
                    sources = []
                    if 'source_documents' in result:
                        for doc in result['source_documents']:
                            section = doc.metadata.get('section', 'Unknown')
                            content_preview = doc.page_content[:100].replace('\n', ' ') + "..." if len(doc.page_content) > 100 else doc.page_content.replace('\n', ' ')
                            sources.append(f"[{section}] {content_preview}")
                    
                    # Add to conversation history
                    st.session_state.conversation_history.append((question, answer, sources, is_project_result))
                    
                    # Rerun to update the display
                    st.rerun()
                else:
                    st.error("❌ Failed to get response from the assistant")
            
            except Exception as e:
                st.error(f"❌ Error processing question: {e}")
    
    def display_quick_facts(self):
        """Display quick facts about the CV"""
        st.markdown("---")
        st.subheader("📊 Quick CV Facts")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Programming Languages", "4+")
            st.metric("Projects Completed", "7") # Adjusted to 7 based on successful retrieval
        
        with col2:
            st.metric("Certificates", "8+")
            st.metric("Technologies", "15+")
        
        with col3:
            st.metric("Education", "B.Eng Mechatronics")
            st.metric("Experience", "2+ years")

def main():
    app = StreamlitApp()
    
    # Display sidebar
    app.display_sidebar()
    
    # Display main content
    app.display_main_content()
    
    # Display quick facts
    app.display_quick_facts()

if __name__ == "__main__":
    main()
