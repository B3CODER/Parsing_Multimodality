"""
Voyage Multimodal RAG with Streamlit UI
========================================
A beautiful Streamlit interface for the Voyage multimodal processor
with Gemini 2.5 Flash for answer generation.
"""

import os
import streamlit as st
from PIL import Image
from google import genai
from dotenv import load_dotenv
from voyage_multimodal_processor import VoyageMultimodalProcessor

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Voyage Multimodal RAG",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for premium design
st.markdown("""
<style>
    /* Import modern font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    /* Main container styling */
    .main {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
        color: #ffffff;
    }
    
    /* Header styling */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.3);
        animation: fadeIn 0.8s ease-in;
    }
    
    .main-header h1 {
        color: white;
        font-weight: 700;
        margin: 0;
        font-size: 2.5rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
    }
    
    .main-header p {
        color: rgba(255, 255, 255, 0.9);
        margin: 0.5rem 0 0 0;
        font-size: 1.1rem;
    }
    
    /* Card styling */
    .info-card {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .info-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 40px rgba(102, 126, 234, 0.2);
    }
    
    /* Result card */
    .result-card {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.1) 0%, rgba(118, 75, 162, 0.1) 100%);
        border-left: 4px solid #667eea;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
        animation: slideIn 0.5s ease-out;
    }
    
    /* Answer box */
    .answer-box {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        color: white;
        padding: 2rem;
        border-radius: 15px;
        margin: 1.5rem 0;
        box-shadow: 0 10px 30px rgba(17, 153, 142, 0.3);
        animation: fadeIn 0.8s ease-in;
    }
    
    .answer-box h3 {
        margin-top: 0;
        font-weight: 600;
        font-size: 1.5rem;
    }
    
    /* Stats badge */
    .stat-badge {
        display: inline-block;
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        margin: 0.5rem;
        font-weight: 500;
        box-shadow: 0 4px 15px rgba(245, 87, 108, 0.3);
    }
    
    /* Animations */
    @keyframes fadeIn {
        from {
            opacity: 0;
            transform: translateY(20px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    @keyframes slideIn {
        from {
            opacity: 0;
            transform: translateX(-20px);
        }
        to {
            opacity: 1;
            transform: translateX(0);
        }
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background: linear-gradient(180deg, #2b2b52 0%, #1a1a2e 100%);
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
    }
    
    /* Input fields */
    .stTextInput > div > div > input,
    .stTextArea > div > div > textarea {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.2);
        border-radius: 8px;
        color: white;
    }
    
    /* Success/Error messages */
    .stSuccess {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        border-radius: 10px;
    }
    
    .stError {
        background: linear-gradient(135deg, #eb3349 0%, #f45c43 100%);
        border-radius: 10px;
    }
    
    /* File uploader */
    .stFileUploader {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 10px;
        padding: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'processor' not in st.session_state:
    st.session_state.processor = None
if 'gemini_model' not in st.session_state:
    st.session_state.gemini_model = None
if 'initialized' not in st.session_state:
    st.session_state.initialized = False
if 'search_results' not in st.session_state:
    st.session_state.search_results = None

def initialize_system():
    """Initialize Voyage processor and Gemini model"""
    try:
        # Initialize Voyage processor
        with st.spinner("🚀 Initializing Voyage Multimodal Processor..."):
            st.session_state.processor = VoyageMultimodalProcessor(
                milvus_host=st.session_state.milvus_host,
                milvus_port=st.session_state.milvus_port,
                database_name=st.session_state.database_name
            )
        
        # Initialize Gemini
        with st.spinner("🤖 Initializing Gemini 2.5 Flash..."):
            gemini_api_key = os.getenv("GEMINI_API_KEY")
            if not gemini_api_key:
                st.error("❌ GEMINI_API_KEY not found in environment variables!")
                return False
            
            client = genai.Client(api_key=gemini_api_key)
            st.session_state.gemini_model = client
        
        st.session_state.initialized = True
        st.success("✅ System initialized successfully!")
        return True
        
    except Exception as e:
        st.error(f"❌ Initialization failed: {str(e)}")
        return False

def generate_answer_with_gemini(query, retrieved_contexts):
    """Generate answer using Gemini 2.5 Flash with retrieved contexts"""
    try:
        # Prepare context from retrieved documents
        context_text = "\n\n".join([
            f"[Source {i+1}] {ctx['type'].upper()} from {ctx['source']} (Page {ctx['page']}):\n{ctx['content']}"
            for i, ctx in enumerate(retrieved_contexts)
        ])
        
        # Create prompt for Gemini
        prompt = f"""You are a helpful AI assistant with access to a knowledge base. Answer the user's question based on the retrieved context below.

**Retrieved Context:**
{context_text}

**User Question:**
{query}

**Instructions:**
- Provide a comprehensive, accurate answer based on the retrieved context
- If the context contains relevant information, use it to answer the question
- If the context is insufficient, acknowledge this and provide the best answer you can
- Cite sources when possible (e.g., "According to Source 1...")
- Be clear, concise, and helpful

**Answer:**"""

        # Generate response using new API
        response = st.session_state.gemini_model.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt
        )
        return response.text
        
    except Exception as e:
        return f"Error generating answer: {str(e)}"

def format_search_results(results):
    """Format search results for display and context extraction"""
    contexts = []
    
    for hits in results:
        for hit in hits:
            content_type = hit.entity.get('content_type')
            
            context = {
                'type': content_type,
                'source': hit.entity.get('source_file'),
                'page': hit.entity.get('page_number'),
                'score': hit.score,
                'content': ''
            }
            
            if content_type == 'text':
                context['content'] = hit.entity.get('text_content', '')
            else:
                context['content'] = f"[Image: {hit.entity.get('image_path')}]"
                context['image_path'] = hit.entity.get('image_path')
            
            contexts.append(context)
    
    return contexts

# Main UI
st.markdown("""
<div class="main-header">
    <h1>🚀 Voyage Multimodal RAG</h1>
    <p>Powered by Voyage AI Embeddings + Gemini 2.5 Flash</p>
</div>
""", unsafe_allow_html=True)

# Sidebar - Configuration
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    
    st.session_state.milvus_host = st.text_input(
        "Milvus Host",
        value="localhost",
        help="Milvus server hostname"
    )
    
    st.session_state.milvus_port = st.text_input(
        "Milvus Port",
        value="19530",
        help="Milvus server port"
    )
    
    st.session_state.database_name = st.text_input(
        "Database Name",
        value="IMAGE_TEST",
        help="Milvus database name"
    )
    
    if st.button("🔌 Initialize System", use_container_width=True):
        initialize_system()
    
    st.markdown("---")
    
    # Display stats if initialized
    if st.session_state.initialized:
        st.markdown("### 📊 Collection Stats")
        try:
            stats = st.session_state.processor.get_stats()
            st.markdown(f"""
            <div class="info-card">
                <div class="stat-badge">📚 Total: {stats['total_entities']}</div>
                <div class="stat-badge">📝 Text: {stats['text_entries']}</div>
                <div class="stat-badge">🖼️ Images: {stats['image_entries']}</div>
            </div>
            """, unsafe_allow_html=True)
        except Exception as e:
            st.error(f"Error loading stats: {str(e)}")

# Main content area
if not st.session_state.initialized:
    st.info("👈 Please configure and initialize the system using the sidebar.")
else:
    # Tabs for different functionalities
    tab1, tab2, tab3 = st.tabs(["🔍 Search & Ask", "📄 Process PDF", "➕ Add Content"])
    
    # Tab 1: Search and Ask Questions
    with tab1:
        st.markdown("### 🔍 Search & Ask Questions")
        
        col1, col2 = st.columns([3, 1])
        
        with col1:
            query = st.text_input(
                "Enter your question or search query:",
                placeholder="e.g., What is the main topic of the document?",
                key="search_query"
            )
        
        with col2:
            top_k = st.number_input(
                "Results",
                min_value=1,
                max_value=20,
                value=5,
                help="Number of documents to retrieve"
            )
        
        search_type = st.radio(
            "Search in:",
            ["All (Text + Images)", "Text Only", "Images Only"],
            horizontal=True
        )
        
        if st.button("🚀 Search & Generate Answer", use_container_width=True):
            if query:
                with st.spinner("🔎 Searching knowledge base..."):
                    # Determine filter
                    filter_type = None
                    if search_type == "Text Only":
                        filter_type = "text"
                    elif search_type == "Images Only":
                        filter_type = "image"
                    
                    # Search
                    results = st.session_state.processor.search(
                        query,
                        query_type="text",
                        top_k=top_k,
                        filter_content_type=filter_type
                    )
                    
                    # Format results
                    contexts = format_search_results(results)
                    st.session_state.search_results = contexts
                
                if contexts:
                    # Generate answer with Gemini
                    with st.spinner("🤖 Generating answer with Gemini 2.5 Flash..."):
                        answer = generate_answer_with_gemini(query, contexts)
                    
                    # Display answer
                    st.markdown(f"""
                    <div class="answer-box">
                        <h3>💡 AI-Generated Answer</h3>
                        <p>{answer}</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Display retrieved sources
                    st.markdown("### 📚 Retrieved Sources")
                    
                    for i, ctx in enumerate(contexts):
                        with st.expander(f"Source {i+1}: {ctx['type'].upper()} - Score: {ctx['score']:.4f}"):
                            st.markdown(f"**File:** {ctx['source']}")
                            st.markdown(f"**Page:** {ctx['page']}")
                            
                            if ctx['type'] == 'text':
                                st.markdown("**Content:**")
                                st.text_area(
                                    "Text Content",
                                    value=ctx['content'],
                                    height=150,
                                    key=f"ctx_{i}",
                                    label_visibility="collapsed"
                                )
                            else:
                                st.markdown(f"**Image Path:** {ctx.get('image_path', 'N/A')}")
                                if 'image_path' in ctx and os.path.exists(ctx['image_path']):
                                    try:
                                        img = Image.open(ctx['image_path'])
                                        st.image(img, caption=f"Retrieved Image {i+1}", use_container_width=True)
                                    except:
                                        st.warning("Could not load image")
                else:
                    st.warning("No results found for your query.")
            else:
                st.warning("Please enter a query.")
    
    # Tab 2: Process PDF
    with tab2:
        st.markdown("### 📄 Process PDF Document")
        
        uploaded_file = st.file_uploader(
            "Upload PDF file",
            type=['pdf'],
            help="Upload a PDF to extract text and images"
        )
        
        extract_images = st.checkbox("Extract and index images", value=True)
        
        if uploaded_file is not None:
            # Save uploaded file temporarily
            temp_pdf_path = f"/tmp/{uploaded_file.name}"
            with open(temp_pdf_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            if st.button("📤 Process PDF", use_container_width=True):
                with st.spinner("Processing PDF..."):
                    try:
                        result = st.session_state.processor.process_pdf(
                            temp_pdf_path,
                            extract_images=extract_images
                        )
                        
                        st.success("✅ PDF processed successfully!")
                        
                        st.markdown(f"""
                        <div class="info-card">
                            <h4>📊 Processing Results</h4>
                            <div class="stat-badge">📝 Text Chunks: {result['text_chunks_inserted']}</div>
                            <div class="stat-badge">🖼️ Images: {result['images_inserted']}</div>
                            <div class="stat-badge">📏 Total Text Length: {result['total_text_length']}</div>
                        </div>
                        """, unsafe_allow_html=True)
                        
                    except Exception as e:
                        st.error(f"❌ Error processing PDF: {str(e)}")
                    finally:
                        # Clean up temp file
                        if os.path.exists(temp_pdf_path):
                            os.remove(temp_pdf_path)
    
    # Tab 3: Add Content
    with tab3:
        st.markdown("### ➕ Add Individual Content")
        
        content_type = st.radio(
            "Content Type:",
            ["Text", "Image"],
            horizontal=True
        )
        
        if content_type == "Text":
            text_input = st.text_area(
                "Enter text to add:",
                height=150,
                placeholder="Enter your text content here..."
            )
            
            source_name = st.text_input(
                "Source name (optional):",
                value="manual_input",
                help="Identifier for this text entry"
            )
            
            if st.button("➕ Add Text", use_container_width=True):
                if text_input:
                    try:
                        with st.spinner("Adding text..."):
                            st.session_state.processor.insert_single_text(
                                text_input,
                                source_name=source_name
                            )
                        st.success("✅ Text added successfully!")
                    except Exception as e:
                        st.error(f"❌ Error adding text: {str(e)}")
                else:
                    st.warning("Please enter some text.")
        
        else:  # Image
            uploaded_image = st.file_uploader(
                "Upload image",
                type=['png', 'jpg', 'jpeg', 'webp'],
                help="Upload an image to index"
            )
            
            if uploaded_image is not None:
                # Display preview
                img = Image.open(uploaded_image)
                st.image(img, caption="Preview", use_container_width=True)
                
                if st.button("➕ Add Image", use_container_width=True):
                    # Save temporarily
                    temp_img_path = f"/tmp/{uploaded_image.name}"
                    with open(temp_img_path, "wb") as f:
                        f.write(uploaded_image.getbuffer())
                    
                    try:
                        with st.spinner("Adding image..."):
                            st.session_state.processor.insert_single_image(
                                temp_img_path,
                                source_name=uploaded_image.name
                            )
                        st.success("✅ Image added successfully!")
                    except Exception as e:
                        st.error(f"❌ Error adding image: {str(e)}")
                    finally:
                        if os.path.exists(temp_img_path):
                            os.remove(temp_img_path)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: rgba(255, 255, 255, 0.6); padding: 1rem;">
    <p>🚀 Voyage Multimodal RAG | Powered by Voyage AI + Gemini 2.5 Flash</p>
</div>
""", unsafe_allow_html=True)
