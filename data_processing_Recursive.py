import re
import pdfplumber
from typing import Dict, List
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain.schema import Document

def extract_sections_careful(pdf_path: str) -> Dict[str, str]:
    """
    Our working section extraction function (keeping this as base)
    """
    sections = {}
    current_section = None
    current_content = []
    
    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages):
            text = page.extract_text()
            if not text:
                continue
                
            lines = text.split('\n')
            
            for i, line in enumerate(lines):
                line = line.strip()
                if not line:
                    continue
                
                # Check if this is a continuation line
                is_continuation = (
                    current_content and 
                    (line.startswith(('boarding', '•', '-')) or
                     (len(line) < 25 and line[0].islower()) or
                     line.startswith(('in the', 'for ', 'with ', 'and ', 'or ')))
                )
                
                if is_continuation:
                    # Merge with previous line
                    if current_content:
                        current_content[-1] = current_content[-1] + " " + line
                    continue
                
                # Check if this is the very first line (Personal_Info)
                if page_num == 0 and i == 0 and not current_section:
                    current_section = "Personal_Info"
                    current_content = [line]
                    continue
                
                # Section detection heuristics
                is_likely_section = (
                    (3 <= len(line) <= 35) and
                    not line.startswith('•') and
                    not '@' in line and
                    not 'http' in line.lower() and
                    not any(char.isdigit() for char in line.replace(' ', '')) and
                    not line.endswith(('.', ',', ';', ':', '!', '?')) and
                    not line.lower().startswith(('in the', 'for', 'with', 'and', 'or', 'the ')) and
                    not any(word in line.lower() for word in [
                        'built', 'developed', 'implemented', 'designed', 'analyzed',
                        'recognized', 'promoted', 'learning', 'facilitated', 'applied'
                    ])
                )
                
                if is_likely_section:
                    # Save previous section
                    if current_section and current_content:
                        sections[current_section] = '\n'.join(current_content).strip()
                    
                    # Start new section
                    current_section = line
                    current_content = []
                elif current_section:
                    current_content.append(line)
    
    # Save final section
    if current_section and current_content:
        sections[current_section] = '\n'.join(current_content).strip()
    
    return normalize_all_sections(sections)

def normalize_all_sections(sections: Dict[str, str]) -> Dict[str, str]:
    """Normalize section names"""
    normalized = {}
    
    for section_name, content in sections.items():
        norm_name = normalize_section_name(section_name)
        normalized[norm_name] = content
    
    return normalized

def normalize_section_name(section_name: str) -> str:
    """Convert detected section names to standard names"""
    section_lower = section_name.lower()
    
    if 'personal' in section_lower or section_name == "Khaled Ashraf Wafa":
        return "Personal_Info"
    elif 'certificate' in section_lower:
        return "Certificates"
    elif 'project' in section_lower:
        return "Projects"
    elif 'education' in section_lower or 'cairo university' in section_lower:
        return "Education"
    elif 'skill' in section_lower or 'boarding' in section_lower:
        return "Skills"
    elif 'extracurricular' in section_lower:
        return "Extracurricular Activities"
    elif 'award' in section_lower or 'achievement' in section_lower:
        return "Awards & Achievements"
    else:
        return section_name

# ========== LANGCHAIN IMPLEMENTATIONS ==========

def test_langchain_loader_only(pdf_path: str):
    """
    Test 1: Pure LangChain approach - load and split without our section detection
    """
    print("🧪 TEST 1: PURE LANGCHAIN APPROACH")
    print("=" * 50)
    
    try:
        # 1. Load PDF using LangChain
        loader = PyPDFLoader(pdf_path)
        pages = loader.load()
        
        print(f"📄 Loaded {len(pages)} pages")
        for i, page in enumerate(pages):
            print(f"   Page {i+1}: {len(page.page_content)} chars")
        
        # 2. Split using RecursiveCharacterTextSplitter
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            length_function=len,
        )
        
        chunks = text_splitter.split_documents(pages)
        
        print(f"📊 Created {len(chunks)} chunks")
        for i, chunk in enumerate(chunks[:3]):  # Show first 3 chunks
            print(f"   Chunk {i+1}: {len(chunk.page_content)} chars")
            print(f"      Preview: {chunk.page_content[:80]}...")
            print(f"      Metadata: {chunk.metadata}")
            print()
        
        return chunks
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return None


def test_hybrid_approach(pdf_path: str):
    """
    Test 2: Hybrid approach - our section detection + LangChain splitting
    """
    print("🧪 TEST 2: HYBRID APPROACH")
    print("=" * 50)
    
    try:
        # 1. Get our clean sections
        sections = extract_sections_careful(pdf_path)
        print(f"🎯 Detected {len(sections)} sections: {list(sections.keys())}")
        
        # 2. Process each section with LangChain
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=400,  # Smaller chunks for CV content
            chunk_overlap=30,
            length_function=len,
        )
        
        all_chunks = []
        
        for section_name, content in sections.items():
            # Create LangChain Document for each section
            doc = Document(
                page_content=content,
                metadata={
                    "section": section_name, 
                    "source": "CV",
                    "document_type": "CV_Section"
                }
            )
            
            # Split the section
            section_chunks = text_splitter.split_documents([doc])
            all_chunks.extend(section_chunks)
            
            print(f"   📂 {section_name}: {len(section_chunks)} chunks")
            for i, chunk in enumerate(section_chunks):
                print(f"      Chunk {i+1}: {len(chunk.page_content)} chars")
                print(f"         Preview: {chunk.page_content[:60]}...")
        
        print(f"\n📊 TOTAL: {len(all_chunks)} chunks across all sections")
        return all_chunks
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return None


def test_smart_chunking(pdf_path: str):
    """
    Test 3: Smart chunking with different strategies per section type
    """
    print("🧪 TEST 3: SMART CHUNKING BY SECTION TYPE")
    print("=" * 50)
    
    try:
        sections = extract_sections_careful(pdf_path)
        all_chunks = []
        
        # Different chunking strategies for different section types
        strategies = {
            "list_sections": RecursiveCharacterTextSplitter(
                chunk_size=300,  # Smaller for list items
                chunk_overlap=20,
                length_function=len,
            ),
            "text_sections": RecursiveCharacterTextSplitter(
                chunk_size=500,  # Larger for descriptive text
                chunk_overlap=50,
                length_function=len,
            )
        }
        
        for section_name, content in sections.items():
            # Choose strategy based on section type
            if section_name in ["Certificates", "Skills", "Projects"]:
                splitter = strategies["list_sections"]
                section_type = "list"
            else:
                splitter = strategies["text_sections"] 
                section_type = "text"
            
            doc = Document(
                page_content=content,
                metadata={
                    "section": section_name,
                    "source": "CV", 
                    "section_type": section_type,
                    "chunk_strategy": "smart"
                }
            )
            
            section_chunks = splitter.split_documents([doc])
            all_chunks.extend(section_chunks)
            
            print(f"   🎯 {section_name} ({section_type}): {len(section_chunks)} chunks")
        
        print(f"\n📊 TOTAL SMART CHUNKS: {len(all_chunks)}")
        
        # Show chunk distribution
        from collections import Counter
        section_counts = Counter([chunk.metadata["section"] for chunk in all_chunks])
        print(f"\n📈 CHUNK DISTRIBUTION:")
        for section, count in section_counts.items():
            print(f"   {section}: {count} chunks")
        
        return all_chunks
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return None


def compare_all_methods(pdf_path: str):
    """
    Compare all three methods and their outputs
    """
    print("🔍 COMPARING ALL METHODS")
    print("=" * 60)
    
    results = {}
    
    # Test each method
    results["pure_langchain"] = test_langchain_loader_only(pdf_path)
    print("\n" + "="*50 + "\n")
    
    results["hybrid"] = test_hybrid_approach(pdf_path) 
    print("\n" + "="*50 + "\n")
    
    results["smart_chunking"] = test_smart_chunking(pdf_path)
    
    # Summary
    print("\n📋 SUMMARY")
    print("=" * 30)
    for method, chunks in results.items():
        if chunks:
            print(f"   {method}: {len(chunks)} chunks")
        else:
            print(f"   {method}: Failed")
    
    return results


def save_chunks_for_rag(chunks: List[Document], filename: str):
    """
    Save chunks for use in RAG pipeline
    """
    import json
    
    # Convert to serializable format
    serializable_chunks = []
    for chunk in chunks:
        serializable_chunks.append({
            "content": chunk.page_content,
            "metadata": chunk.metadata,
            "content_length": len(chunk.page_content)
        })
    
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(serializable_chunks, f, indent=2, ensure_ascii=False)
    
    print(f"💾 Saved {len(chunks)} chunks to {filename}")


def create_smart_project_chunks(pdf_path: str):
    """
    Smart project chunking using pattern recognition and NLP techniques
    """
    print("🧠 CREATING SMART PROJECT CHUNKS")
    print("=" * 50)
    
    try:
        # Get sections using our existing function
        sections = extract_sections_careful(pdf_path)
        
        if 'Projects' not in sections:
            print("❌ No Projects section found")
            return None
        
        projects_content = sections['Projects']
        print(f"📝 Projects content: {len(projects_content)} chars")
        
        # Use a more sophisticated text splitter for project detection
        from langchain.text_splitter import RecursiveCharacterTextSplitter
        
        # First, split by bullet points but keep context
        project_splitter = RecursiveCharacterTextSplitter(
            separators=["• ", "\n•", "\n\n", "\n", "  "],  # Prioritize bullet points
            chunk_size=300,  # Smaller chunks for projects
            chunk_overlap=50,
            length_function=len,
            keep_separator=True
        )
        
        # Split the projects content
        initial_chunks = project_splitter.split_text(projects_content)
        print(f"🔍 Initial split: {len(initial_chunks)} chunks")
        
        # Smart merging: Combine chunks that belong to the same project
        merged_projects = []
        current_project = ""
        
        for chunk in initial_chunks:
            chunk = chunk.strip()
            if not chunk:
                continue
                
            # Check if this chunk starts a new project
            is_new_project = (
                chunk.startswith('•') or
                any(keyword in chunk.lower() for keyword in 
                    ['calculator', 'app', 'system', 'puller', 'car', 'watch', 'robot', 'competition']) or
                any(tech in chunk for tech in ['Logisim', 'Quartus', 'C++', 'OOP', 'SolidWorks', 'AVR', 'ESP32'])
            )
            
            if is_new_project and current_project:
                # Save the completed project
                merged_projects.append(current_project.strip())
                current_project = chunk
            else:
                # Continue building the current project
                if current_project:
                    current_project += " " + chunk
                else:
                    current_project = chunk
        
        # Add the last project
        if current_project:
            merged_projects.append(current_project.strip())
        
        print(f"🎯 After smart merging: {len(merged_projects)} projects")
        
        # Further refine: Use regex to detect complete projects
        refined_projects = []
        for project in merged_projects:
            # Use regex to find project boundaries
            import re
            
            # Pattern to detect project entries with technologies and dates
            project_pattern = r'•\s+([^—]+)—\s+([^A-Za-z]*[A-Za-z][^•]*)'
            matches = re.findall(project_pattern, project)
            
            if matches:
                # This contains complete project(s)
                for match in matches:
                    project_name = match[0].strip()
                    project_details = match[1].strip()
                    complete_project = f"• {project_name} — {project_details}"
                    refined_projects.append(complete_project)
            else:
                # Keep as is if no clear pattern
                refined_projects.append(project)
        
        # Final cleanup: Remove duplicates and very short chunks
        final_projects = []
        seen = set()
        
        for project in refined_projects:
            # Normalize and check length
            normalized = ' '.join(project.split())
            if len(normalized) > 30 and normalized not in seen:
                seen.add(normalized)
                final_projects.append(normalized)
        
        print(f"✅ Final smart projects: {len(final_projects)}")
        
        # Create documents
        project_documents = []
        for i, project_text in enumerate(final_projects):
            doc = Document(
                page_content=project_text,
                metadata={
                    "section": "Projects",
                    "source": "CV",
                    "project_index": i,
                    "chunk_strategy": "smart_pattern"
                }
            )
            project_documents.append(doc)
            print(f"   Project {i+1}: {project_text[:80]}...")
        
        return project_documents
        
    except Exception as e:
        print(f"❌ Error in smart project chunking: {e}")
        import traceback
        traceback.print_exc()
        return None
    

def manual_project_splitting(projects_content: str):
    """
    Manual splitting for projects when automatic detection fails
    """
    print("🔧 Using manual project splitting...")
    
    # Define project patterns based on your CV structure
    project_patterns = [
        "Logic Gate Calculator",
        "Painting for Kids App", 
        "Clinic Management System",
        "3 Jaw-Bearing Puller",
        "Autonomous RC car",
        "Smart Watch",
        "Sumo Robot Competition"
    ]
    
    projects_list = []
    current_text = projects_content
    
    for i, pattern in enumerate(project_patterns):
        if pattern in current_text:
            # Find the start of this project
            start_idx = current_text.find(pattern)
            
            # Find the start of next project (if any)
            next_patterns = project_patterns[i+1:]
            end_idx = len(current_text)
            
            for next_pattern in next_patterns:
                if next_pattern in current_text:
                    next_idx = current_text.find(next_pattern)
                    if next_idx > start_idx:
                        end_idx = next_idx
                        break
            
            # Extract the project text
            project_text = current_text[start_idx:end_idx].strip()
            if project_text:
                projects_list.append(project_text)
                print(f"   ✅ Extracted: {pattern}")
    
    # If manual extraction failed, fall back to simple bullet splitting
    if len(projects_list) <= 1:
        print("⚠️  Manual extraction failed, using bullet point splitting...")
        # Simple split by bullet points
        projects_list = []
        for line in projects_content.split('•'):
            if line.strip() and len(line.strip()) > 10:
                projects_list.append('• ' + line.strip())
    
    return projects_list


# -------------------------------------------------------------
# NEW: Dedicated Project Splitter
# -------------------------------------------------------------
def split_project_section(content: str, section_name: str) -> List[Document]:
    """
    Specifically splits the Projects section by bullet points (•) into individual
    LangChain Documents, ensuring each project is its own chunk.
    This replaces RecursiveCharacterTextSplitter for projects.
    """
    # Use regex to split content by bullet points (•) and capture the project content
    # Look for a bullet point followed by a space and a capital letter (start of a project name)
    # The first element is often empty or residual text before the first bullet point
    project_entries = re.split(r'•\s*(?=[A-Z])', content)
    
    # Clean and filter empty entries
    project_entries = [entry.strip() for entry in project_entries if entry.strip()]
    
    documents = []
    for i, entry in enumerate(project_entries):
        # Re-add the bullet point and structure the final content
        full_content = f"• {entry}"
        
        # Create a document for each project
        doc = Document(
            page_content=full_content,
            metadata={
                "section": section_name, 
                "source": "CV",
                "document_type": "CV_Project",
                "project_index": i
            }
        )
        documents.append(doc)

    return documents

# -------------------------------------------------------------
# MODIFIED: Hybrid Chunking Function
# (Ensure your __main__ block calls this new logic)
# -------------------------------------------------------------


def create_hybrid_chunks_with_optimized_projects(pdf_path: str): 
    """
    Hybrid approach: Section detection + Dedicated splitter for Projects, 
    and Recursive splitter for other sections.
    """
    print("🧪 TEST: SMART CHUNKING BY SECTION TYPE (Projects Optimized)")
    print("=" * 50)
    
    try:
        sections = extract_sections_careful(pdf_path) # Assumes this is your existing extractor
        all_chunks = []
        
        # Default recursive splitter for long-form text (e.g., Education, Extracurricular)
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            length_function=len,
        )
        
        for section_name, content in sections.items():
            
            if section_name == "Projects":
                # === CRITICAL CHANGE: Use the dedicated project splitter ===
                section_chunks = split_project_section(content, section_name)
                all_chunks.extend(section_chunks)
                print(f"   🎯 {section_name} (Smart Project Split): {len(section_chunks)} chunks")
                continue 

            # Default chunking for all other sections
            doc = Document(
                page_content=content,
                metadata={
                    "section": section_name, 
                    "source": "CV",
                    "document_type": "CV_Section",
                    "chunk_strategy": "recursive"
                }
            )
            section_chunks = text_splitter.split_documents([doc])
            all_chunks.extend(section_chunks)
            print(f"   📂 {section_name} (Recursive Split): {len(section_chunks)} chunks")
            
        return all_chunks
        
    except Exception as e:
        print(f"❌ Error in smart project chunking: {e}")
        return None

# Main test function
if __name__ == "__main__":
    pdf_path = r"C:\Python\Python_VS_Workspace\CV_RAG_TASK\KhaledAshraf_CV .pdf"
    
    print("🚀 CREATING OPTIMIZED CHUNKS FOR RAG PIPELINE")
    print("=" * 60)
    
    # Create optimized chunks
    optimized_chunks = create_hybrid_chunks_with_optimized_projects(pdf_path)
    
    if optimized_chunks:
        # Save the optimized chunks
        save_chunks_for_rag(optimized_chunks, "cv_chunks_optimized.json")
        
        print(f"\n✅ OPTIMIZED CHUNKS CREATED SUCCESSFULLY!")
        print(f"   Total chunks: {len(optimized_chunks)}")
        print(f"   Saved to: cv_chunks_optimized.json")
        
        # Show project chunks specifically
        project_chunks = [chunk for chunk in optimized_chunks if chunk.metadata.get('section') == 'Projects']
        print(f"\n🎯 PROJECT CHUNKS: {len(project_chunks)}")
        for i, chunk in enumerate(project_chunks):
            print(f"   {i+1}. {chunk.page_content[:100]}...")
    
    else:
        print("❌ Failed to create optimized chunks")