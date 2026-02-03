"""
ColPali PDF Document Search System
===================================
This script implements ColPali for efficient document retrieval:
1. Upload PDF documents
2. Convert PDF pages to images
3. Create multi-vector embeddings using ColPali
4. Store embeddings in Milvus for fast retrieval
5. Search documents using natural language queries

Based on: https://huggingface.co/blog/manu/colpali
"""

import torch
import os
import numpy as np
from pathlib import Path
from PIL import Image
from typing import List, Tuple, Optional
import tempfile
import shutil

try:
    from pdf2image import convert_from_path
except ImportError:
    print("pdf2image not installed. Run: pip install pdf2image")
    print("Also install poppler: sudo apt-get install poppler-utils")

try:
    from colpali_engine.models import ColQwen2, ColQwen2Processor
    from transformers.utils.import_utils import is_flash_attn_2_available
except ImportError:
    print("colpali-engine not installed. Run: pip install colpali-engine")

from pymilvus import (
    connections,
    FieldSchema,
    CollectionSchema,
    DataType,
    Collection,
    utility,
)


class ColPaliPDFSearch:
    """
    ColPali-based PDF Document Search System
    
    ColPali leverages Vision Language Models to create rich embeddings
    directly from document images, eliminating the need for OCR pipelines.
    It uses late interaction (ColBERT-style) for efficient retrieval.
    """
    
    def __init__(
        self,
        milvus_host: str = "localhost",
        milvus_port: str = "19530",
        database_name: str = "colpali_db",
        collection_name: str = "colpali_documents",
        model_name: str = "vidore/colqwen2-v1.0",
        device: Optional[str] = None,
    ):
        """
        Initialize the ColPali PDF Search System
        
        Args:
            milvus_host: Milvus server host
            milvus_port: Milvus server port
            database_name: Name of the database
            collection_name: Name of the collection
            model_name: ColPali model name (vidore/colqwen2-v1.0 or vidore/colpali-v1.3)
            device: Device to use (cuda, mps, cpu). Auto-detected if None
        """
        self.database_name = database_name
        self.collection_name = collection_name
        self.milvus_host = milvus_host
        self.milvus_port = milvus_port
        self.model_name = model_name
        
        # Determine device
        if device is None:
            if torch.cuda.is_available():
                self.device = "cuda:0"
            elif torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device
            
        print(f"🔧 Using device: {self.device}")
        
        # Load ColPali model
        self._load_model()
        
        # Connect to Milvus
        print(f"\n📦 Connecting to Milvus at {milvus_host}:{milvus_port}")
        self._connect_to_milvus()
        
        # Setup database and collection
        self._setup_database_and_collection()
    
    def _load_model(self):
        """Load the ColPali model and processor"""
        print(f"\n🤖 Loading ColPali model: {self.model_name}")
        print("   This may take a few minutes on first run...")
        
        # Check if using ColQwen2 or ColPali model
        if "colqwen" in self.model_name.lower():
            from colpali_engine.models import ColQwen2, ColQwen2Processor
            
            self.model = ColQwen2.from_pretrained(
                self.model_name,
                torch_dtype=torch.bfloat16 if self.device != "cpu" else torch.float32,
                device_map=self.device,
                attn_implementation="flash_attention_2" if is_flash_attn_2_available() and self.device != "cpu" else None,
            ).eval()
            
            self.processor = ColQwen2Processor.from_pretrained(self.model_name)
        else:
            from colpali_engine.models import ColPali, ColPaliProcessor
            
            self.model = ColPali.from_pretrained(
                self.model_name,
                torch_dtype=torch.bfloat16 if self.device != "cpu" else torch.float32,
                device_map=self.device,
            ).eval()
            
            self.processor = ColPaliProcessor.from_pretrained(self.model_name)
        
        # Get embedding dimension from model - ColPali uses multi-vector embeddings
        # We'll store the mean embedding for efficient retrieval
        self.embedding_dim = 128  # ColPali projects to 128 dimensions
        
        print(f"✅ Model loaded successfully!")
        print(f"   Embedding dimension: {self.embedding_dim}")
    
    def _connect_to_milvus(self):
        """Connect to Milvus server"""
        try:
            connections.connect(
                alias="default",
                host=self.milvus_host,
                port=self.milvus_port
            )
            print("✅ Connected to Milvus successfully")
        except Exception as e:
            print(f"❌ Failed to connect to Milvus: {e}")
            raise
    
    def _setup_database_and_collection(self):
        """Create database and collection if they don't exist"""
        try:
            from pymilvus import db
            databases = db.list_database()
            print(f"\n📚 Existing databases: {databases}")
            
            if self.database_name not in databases:
                print(f"   Creating database: {self.database_name}")
                db.create_database(self.database_name)
                print(f"✅ Database '{self.database_name}' created")
            
            # Reconnect with the target database
            connections.disconnect(alias="default")
            connections.connect(
                alias="default",
                host=self.milvus_host,
                port=self.milvus_port,
                db_name=self.database_name
            )
            print(f"✅ Connected to database: {self.database_name}")
            
        except Exception as e:
            print(f"⚠️  Database operations error: {e}")
            print("   Using default database...")
        
        # Create or load collection
        if utility.has_collection(self.collection_name):
            print(f"📂 Collection '{self.collection_name}' already exists")
            self.collection = Collection(self.collection_name)
            self.collection.load()
        else:
            print(f"📂 Creating collection: {self.collection_name}")
            self._create_collection()
    
    def _create_collection(self):
        """Create a new collection for ColPali embeddings"""
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="pdf_path", dtype=DataType.VARCHAR, max_length=500),
            FieldSchema(name="pdf_name", dtype=DataType.VARCHAR, max_length=200),
            FieldSchema(name="page_number", dtype=DataType.INT32),
            FieldSchema(name="total_pages", dtype=DataType.INT32),
            # ColPali uses multi-vector representations, we store each patch embedding
            # For efficiency, we store the pooled (mean) embedding for initial retrieval
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=self.embedding_dim),
        ]
        
        schema = CollectionSchema(
            fields=fields,
            description="ColPali document embeddings for visual document retrieval"
        )
        
        self.collection = Collection(
            name=self.collection_name,
            schema=schema
        )
        
        # Create index
        index_params = {
            "metric_type": "COSINE",
            "index_type": "IVF_FLAT",
            "params": {"nlist": 128}
        }
        
        self.collection.create_index(
            field_name="embedding",
            index_params=index_params
        )
        
        print("✅ Collection created and indexed")
        self.collection.load()
    
    def pdf_to_images(self, pdf_path: str, dpi: int = 150) -> List[Image.Image]:
        """
        Convert PDF pages to PIL Images
        
        Args:
            pdf_path: Path to the PDF file
            dpi: Resolution for conversion (higher = better quality but slower)
            
        Returns:
            List of PIL Images, one per page
        """
        print(f"\n📄 Converting PDF to images: {os.path.basename(pdf_path)}")
        
        try:
            images = convert_from_path(pdf_path, dpi=dpi)
            print(f"   Converted {len(images)} pages")
            return images
        except Exception as e:
            print(f"❌ Error converting PDF: {e}")
            raise
    
    def encode_image(self, image: Image.Image) -> np.ndarray:
        """
        Encode a single image using ColPali
        
        Args:
            image: PIL Image
            
        Returns:
            Mean-pooled embedding vector (for efficient storage/retrieval)
        """
        # Process image
        batch_images = self.processor.process_images([image]).to(self.model.device)
        
        with torch.no_grad():
            # Get multi-vector embeddings (patches)
            image_embeddings = self.model(**batch_images)
            
            # Mean pool across patches for storage efficiency
            # Shape: (1, num_patches, embedding_dim) -> (1, embedding_dim)
            pooled_embedding = image_embeddings.mean(dim=1)
            
            # Normalize
            pooled_embedding = pooled_embedding / pooled_embedding.norm(dim=-1, keepdim=True)
        
        return pooled_embedding.cpu().float().numpy().flatten()
    
    def encode_query(self, query: str) -> Tuple[np.ndarray, torch.Tensor]:
        """
        Encode a text query using ColPali
        
        Args:
            query: Text query string
            
        Returns:
            Tuple of (pooled_embedding for Milvus search, full_embeddings for reranking)
        """
        # Process query
        batch_queries = self.processor.process_queries([query]).to(self.model.device)
        
        with torch.no_grad():
            # Get multi-vector embeddings (tokens)
            query_embeddings = self.model(**batch_queries)
            
            # Mean pool for initial retrieval
            pooled_embedding = query_embeddings.mean(dim=1)
            pooled_embedding = pooled_embedding / pooled_embedding.norm(dim=-1, keepdim=True)
        
        return pooled_embedding.cpu().float().numpy().flatten(), query_embeddings
    
    def process_pdf(self, pdf_path: str, dpi: int = 150) -> int:
        """
        Process a PDF file: convert to images, encode, and store in Milvus
        
        Args:
            pdf_path: Path to the PDF file
            dpi: Resolution for PDF to image conversion
            
        Returns:
            Number of pages processed
        """
        pdf_path = os.path.abspath(pdf_path)
        pdf_name = os.path.basename(pdf_path)
        
        print(f"\n{'='*60}")
        print(f"📥 Processing: {pdf_name}")
        print(f"{'='*60}")
        
        # Convert PDF to images
        images = self.pdf_to_images(pdf_path, dpi=dpi)
        total_pages = len(images)
        
        print(f"\n🔄 Encoding {total_pages} pages with ColPali...")
        
        # Process each page
        for page_num, image in enumerate(images, 1):
            print(f"   Page {page_num}/{total_pages}...", end=" ")
            
            # Encode image
            embedding = self.encode_image(image)
            
            # Prepare data for insertion
            data = [
                [pdf_path],          # pdf_path
                [pdf_name],          # pdf_name
                [page_num],          # page_number
                [total_pages],       # total_pages
                [embedding.tolist()] # embedding
            ]
            
            # Insert into Milvus
            self.collection.insert(data)
            print("✅")
        
        # Flush to persist
        self.collection.flush()
        print(f"\n✅ Successfully processed {total_pages} pages from {pdf_name}")
        
        return total_pages
    
    def process_directory(self, directory_path: str, dpi: int = 150) -> int:
        """
        Process all PDFs in a directory
        
        Args:
            directory_path: Path to directory containing PDFs
            dpi: Resolution for PDF to image conversion
            
        Returns:
            Total number of pages processed
        """
        directory = Path(directory_path)
        pdf_files = list(directory.glob("*.pdf"))
        
        print(f"\n📁 Found {len(pdf_files)} PDF files in {directory_path}")
        
        total_pages = 0
        for pdf_path in pdf_files:
            try:
                pages = self.process_pdf(str(pdf_path), dpi=dpi)
                total_pages += pages
            except Exception as e:
                print(f"❌ Error processing {pdf_path}: {e}")
        
        print(f"\n📊 Total: {total_pages} pages from {len(pdf_files)} PDFs")
        return total_pages
    
    def search(self, query: str, top_k: int = 5) -> List[dict]:
        """
        Search for documents using a text query
        
        Args:
            query: Natural language query
            top_k: Number of results to return
            
        Returns:
            List of search results with metadata
        """
        print(f"\n🔍 Searching for: \"{query}\"")
        
        # Encode query
        query_embedding, _ = self.encode_query(query)
        
        # Search parameters
        search_params = {
            "metric_type": "COSINE",
            "params": {"nprobe": 10}
        }
        
        # Perform search
        results = self.collection.search(
            data=[query_embedding.tolist()],
            anns_field="embedding",
            param=search_params,
            limit=top_k,
            output_fields=["pdf_path", "pdf_name", "page_number", "total_pages"]
        )
        
        # Format results
        search_results = []
        for hits in results:
            for hit in hits:
                result = {
                    "score": float(hit.score),
                    "pdf_path": hit.entity.get("pdf_path"),
                    "pdf_name": hit.entity.get("pdf_name"),
                    "page_number": hit.entity.get("page_number"),
                    "total_pages": hit.entity.get("total_pages"),
                    "id": hit.id
                }
                search_results.append(result)
        
        return search_results
    
    def display_results(self, query: str, results: List[dict]):
        """Display search results in a formatted way"""
        print(f"\n{'='*60}")
        print(f"🔍 Query: \"{query}\"")
        print(f"{'='*60}")
        
        if not results:
            print("\n   No results found.")
            return
        
        print(f"\n📋 Top {len(results)} Results:\n")
        
        for i, result in enumerate(results, 1):
            print(f"   Rank {i}: (Score: {result['score']:.4f})")
            print(f"   📄 {result['pdf_name']}")
            print(f"   📖 Page {result['page_number']} of {result['total_pages']}")
            print(f"   📁 {result['pdf_path']}")
            print()
        
        print(f"{'='*60}")
    
    def get_collection_stats(self) -> dict:
        """Get collection statistics"""
        self.collection.flush()
        return {
            "total_pages": self.collection.num_entities,
            "collection_name": self.collection_name,
            "database_name": self.database_name
        }
    
    def clear_collection(self):
        """Delete all data from the collection"""
        self.collection.drop()
        print(f"🗑️  Collection '{self.collection_name}' dropped")
        self._create_collection()
        print("✅ New empty collection created")


def main():
    """Main function with interactive CLI"""
    print("\n" + "="*60)
    print("🔮 ColPali PDF Document Search System")
    print("   Visual Document Retrieval with Vision Language Models")
    print("="*60)
    
    # Get Milvus connection details
    print("\n📡 Milvus Connection Settings")
    print("-" * 40)
    host = input("   Milvus host (default: localhost): ").strip() or "localhost"
    port = input("   Milvus port (default: 19530): ").strip() or "19530"
    database = input("   Database name (default: colpali_db): ").strip() or "colpali_db"
    
    # Model selection
    print("\n🤖 Model Selection")
    print("-" * 40)
    print("   Available models:")
    print("   1. vidore/colqwen2-v1.0 (recommended, Qwen2-VL based)")
    print("   2. vidore/colpali-v1.3 (PaliGemma based)")
    print("   3. vidore/colSmol-500M (smaller, faster)")
    model_choice = input("   Select model (1-3, default: 1): ").strip() or "1"
    
    model_map = {
        "1": "vidore/colqwen2-v1.0",
        "2": "vidore/colpali-v1.3",
        "3": "vidore/colSmol-500M"
    }
    model_name = model_map.get(model_choice, "vidore/colqwen2-v1.0")
    
    # Initialize system
    try:
        system = ColPaliPDFSearch(
            milvus_host=host,
            milvus_port=port,
            database_name=database,
            model_name=model_name
        )
    except Exception as e:
        print(f"\n❌ Failed to initialize: {e}")
        print("\n💡 Make sure:")
        print("   1. Milvus server is running")
        print("   2. Required packages are installed:")
        print("      pip install colpali-engine pdf2image pymilvus torch")
        print("   3. Poppler is installed (for PDF conversion):")
        print("      sudo apt-get install poppler-utils")
        return
    
    # Main menu
    while True:
        print("\n" + "="*60)
        print("📋 MENU")
        print("="*60)
        print("1. 📄 Process a single PDF")
        print("2. 📁 Process all PDFs in a directory")
        print("3. 🔍 Search documents")
        print("4. 📊 View collection statistics")
        print("5. 🗑️  Clear collection")
        print("6. 🚪 Exit")
        
        choice = input("\nSelect option (1-6): ").strip()
        
        if choice == "1":
            pdf_path = input("\n📄 Enter PDF path: ").strip()
            if os.path.exists(pdf_path) and pdf_path.endswith('.pdf'):
                dpi = input("   Resolution DPI (default: 150): ").strip()
                dpi = int(dpi) if dpi.isdigit() else 150
                system.process_pdf(pdf_path, dpi=dpi)
            else:
                print("❌ Invalid PDF path or not a PDF file")
        
        elif choice == "2":
            dir_path = input("\n📁 Enter directory path: ").strip()
            if os.path.isdir(dir_path):
                dpi = input("   Resolution DPI (default: 150): ").strip()
                dpi = int(dpi) if dpi.isdigit() else 150
                system.process_directory(dir_path, dpi=dpi)
            else:
                print("❌ Invalid directory path")
        
        elif choice == "3":
            query = input("\n🔍 Enter your query: ").strip()
            if query:
                top_k = input("   Number of results (default: 5): ").strip()
                top_k = int(top_k) if top_k.isdigit() else 5
                results = system.search(query, top_k=top_k)
                system.display_results(query, results)
            else:
                print("❌ Please enter a query")
        
        elif choice == "4":
            stats = system.get_collection_stats()
            print(f"\n📊 Collection Statistics:")
            print(f"   Database: {stats['database_name']}")
            print(f"   Collection: {stats['collection_name']}")
            print(f"   Total pages indexed: {stats['total_pages']}")
        
        elif choice == "5":
            confirm = input("\n⚠️  This will delete all data. Type 'yes' to confirm: ").strip()
            if confirm.lower() == 'yes':
                system.clear_collection()
        
        elif choice == "6":
            print("\n👋 Goodbye!")
            break
        
        else:
            print("❌ Invalid option. Please select 1-6.")


if __name__ == "__main__":
    main()
