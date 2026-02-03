"""
Voyage Multimodal PDF Processor
================================
Uses Voyage AI's multimodal embedding model (voyage-multimodal-3)
to create embeddings for both text and images in a SINGLE collection.

Key Features:
- Single model for both text AND images
- Unified embedding space (text and images are directly comparable)
- Uses Voyage AI API (requires API key in .env)
"""

import os
import io
from PIL import Image
import numpy as np
from pathlib import Path
from dotenv import load_dotenv
import voyageai
from pymilvus import (
    connections,
    FieldSchema,
    CollectionSchema,
    DataType,
    Collection,
    utility,
    db,
)
from tika import parser as tika_parser
import re

# Load environment variables
load_dotenv()


class VoyageMultimodalProcessor:
    """PDF Processor using Voyage AI multimodal embeddings"""
    
    def __init__(
        self,
        milvus_host="localhost",
        milvus_port="19530",
        database_name="IMAGE_TEST",
        collection_name="voyage_multimodal",
        voyage_model="voyage-multimodal-3"
    ):
        """
        Initialize the Voyage multimodal processor
        
        Args:
            milvus_host: Milvus server host
            milvus_port: Milvus server port
            database_name: Database name
            collection_name: Collection name for multimodal embeddings
            voyage_model: Voyage model name
        """
        self.database_name = database_name
        self.collection_name = collection_name
        self.milvus_host = milvus_host
        self.milvus_port = milvus_port
        self.voyage_model = voyage_model
        
        # Voyage multimodal-3 embedding dimension
        self.embedding_dim = 1024
        
        # Initialize Voyage AI client
        api_key = os.getenv("VOYAGE_API_KEY")
        if not api_key:
            raise ValueError("VOYAGE_API_KEY not found in environment variables. Please add it to .env file.")
        
        print(f"Initializing Voyage AI client with model: {voyage_model}")
        self.voyage_client = voyageai.Client(api_key=api_key)
        print("✓ Voyage AI client initialized")
        
        # Connect to Milvus
        print(f"\nConnecting to Milvus at {milvus_host}:{milvus_port}")
        self._connect_to_milvus()
        
        # Setup collection
        self._setup_collection()
    
    def _connect_to_milvus(self):
        """Connect to Milvus server and select database"""
        try:
            connections.connect(
                alias="default",
                host=self.milvus_host,
                port=self.milvus_port
            )
            print("✓ Connected to Milvus successfully")
            
            # List and create database if needed
            databases = db.list_database()
            print(f"Existing databases: {databases}")
            
            if self.database_name not in databases:
                print(f"Creating database: {self.database_name}")
                db.create_database(self.database_name)
                print(f"✓ Database '{self.database_name}' created")
            
            # Reconnect with database
            connections.disconnect(alias="default")
            connections.connect(
                alias="default",
                host=self.milvus_host,
                port=self.milvus_port,
                db_name=self.database_name
            )
            print(f"✓ Connected to database: {self.database_name}")
            
        except Exception as e:
            print(f"✗ Connection error: {e}")
            raise
    
    def _setup_collection(self):
        """Create or load the multimodal collection"""
        if utility.has_collection(self.collection_name):
            print(f"✓ Collection '{self.collection_name}' already exists")
            self.collection = Collection(self.collection_name)
            self.collection.load()
        else:
            print(f"Creating collection: {self.collection_name}")
            
            fields = [
                FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
                FieldSchema(name="source_file", dtype=DataType.VARCHAR, max_length=500),
                FieldSchema(name="content_type", dtype=DataType.VARCHAR, max_length=50),  # "text" or "image"
                FieldSchema(name="page_number", dtype=DataType.INT64),
                FieldSchema(name="content_index", dtype=DataType.INT64),
                FieldSchema(name="text_content", dtype=DataType.VARCHAR, max_length=65535),  # For text
                FieldSchema(name="image_path", dtype=DataType.VARCHAR, max_length=500),  # For images
                FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=self.embedding_dim)
            ]
            
            schema = CollectionSchema(
                fields=fields,
                description="Voyage multimodal embeddings for text and images"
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
            
            self.collection.load()
            print(f"✓ Collection created and indexed")
    
    def encode_text(self, text, input_type="document"):
        """
        Encode text using Voyage multimodal model
        
        Args:
            text: Text string to encode
            input_type: "document" for indexing, "query" for searching
            
        Returns:
            Embedding vector
        """
        result = self.voyage_client.multimodal_embed(
            inputs=[[text]],  # List of lists
            model=self.voyage_model,
            input_type=input_type
        )
        return np.array(result.embeddings[0])
    
    def encode_image(self, image, input_type="document"):
        """
        Encode image using Voyage multimodal model
        
        Args:
            image: PIL Image object or path to image
            input_type: "document" for indexing, "query" for searching
            
        Returns:
            Embedding vector
        """
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        elif isinstance(image, bytes):
            image = Image.open(io.BytesIO(image)).convert("RGB")
        
        # Resize if too large (Voyage has pixel limits)
        max_pixels = 16000000  # 16 million
        current_pixels = image.width * image.height
        if current_pixels > max_pixels:
            scale = (max_pixels / current_pixels) ** 0.5
            new_size = (int(image.width * scale), int(image.height * scale))
            image = image.resize(new_size, Image.LANCZOS)
            print(f"  Resized image to {new_size}")
        
        result = self.voyage_client.multimodal_embed(
            inputs=[[image]],  # List containing PIL Image
            model=self.voyage_model,
            input_type=input_type
        )
        return np.array(result.embeddings[0])
    
    def encode_mixed(self, text, image, input_type="document"):
        """
        Encode mixed text + image input (interleaved)
        
        Args:
            text: Text string
            image: PIL Image object
            input_type: "document" or "query"
            
        Returns:
            Embedding vector
        """
        result = self.voyage_client.multimodal_embed(
            inputs=[[text, image]],  # Interleaved text + image
            model=self.voyage_model,
            input_type=input_type
        )
        return np.array(result.embeddings[0])
    
    def chunk_text(self, text, chunk_size=500, overlap=50):
        """Split text into chunks"""
        if not text or len(text.strip()) == 0:
            return []
        
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), chunk_size - overlap):
            chunk = " ".join(words[i:i + chunk_size])
            if chunk.strip():
                chunks.append(chunk)
        
        return chunks
    
    def extract_from_pdf(self, pdf_path, output_images_dir=None):
        """Extract text and images from PDF using Apache Tika"""
        print(f"\nParsing PDF with Apache Tika: {pdf_path}")
        
        # Parse PDF with Tika
        parsed = tika_parser.from_file(pdf_path, xmlContent=True)
        
        # Get text content
        text_content = parsed.get('content', '')
        metadata = parsed.get('metadata', {})
        
        # Clean text
        if text_content:
            text_content = re.sub(r'<[^>]+>', ' ', text_content)
            text_content = re.sub(r'\s+', ' ', text_content).strip()
        
        print(f"✓ Extracted {len(text_content)} characters of text")
        
        # Extract images
        images = []
        if output_images_dir:
            images = self._extract_images_from_pdf(pdf_path, output_images_dir)
        
        return {
            'text': text_content,
            'metadata': metadata,
            'images': images,
            'source_file': os.path.basename(pdf_path)
        }
    
    def _extract_images_from_pdf(self, pdf_path, output_dir):
        """Extract images from PDF using PyMuPDF"""
        images = []
        os.makedirs(output_dir, exist_ok=True)
        
        try:
            import fitz
            
            doc = fitz.open(pdf_path)
            img_count = 0
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                image_list = page.get_images(full=True)
                
                for img_index, img in enumerate(image_list):
                    xref = img[0]
                    
                    try:
                        base_image = doc.extract_image(xref)
                        image_bytes = base_image["image"]
                        image_ext = base_image["ext"]
                        
                        # Save image
                        image_path = os.path.join(
                            output_dir,
                            f"{os.path.basename(pdf_path)}_page{page_num + 1}_img{img_index + 1}.{image_ext}"
                        )
                        
                        with open(image_path, "wb") as f:
                            f.write(image_bytes)
                        
                        images.append({
                            'path': image_path,
                            'page_number': page_num + 1,
                            'image_index': img_index + 1,
                            'bytes': image_bytes
                        })
                        img_count += 1
                        
                    except Exception as e:
                        print(f"  ✗ Error extracting image: {e}")
            
            doc.close()
            print(f"✓ Extracted {img_count} images from PDF")
            
        except ImportError:
            print("PyMuPDF not installed. Install with: pip install pymupdf")
        
        return images
    
    def process_pdf(self, pdf_path, extract_images=True, images_output_dir=None):
        """
        Process PDF: extract text and images, store embeddings in Milvus
        
        Args:
            pdf_path: Path to PDF file
            extract_images: Whether to extract and store images
            images_output_dir: Directory to save extracted images
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        
        # Create output directory for images
        if images_output_dir is None:
            images_output_dir = os.path.join(
                os.path.dirname(pdf_path),
                "extracted_images",
                os.path.splitext(os.path.basename(pdf_path))[0]
            )
        
        # Extract content
        extracted = self.extract_from_pdf(
            pdf_path,
            output_images_dir=images_output_dir if extract_images else None
        )
        
        source_file = extracted['source_file']
        text_inserted = 0
        images_inserted = 0
        
        # Process and store text
        if extracted['text']:
            print(f"\nProcessing text content with Voyage multimodal...")
            chunks = self.chunk_text(extracted['text'])
            print(f"Split into {len(chunks)} chunks")
            
            for i, chunk in enumerate(chunks):
                try:
                    embedding = self.encode_text(chunk, input_type="document")
                    
                    # Truncate if too long
                    text_to_store = chunk[:65000] if len(chunk) > 65000 else chunk
                    
                    data = [
                        [source_file],      # source_file
                        ["text"],           # content_type
                        [1],                # page_number
                        [i + 1],            # content_index
                        [text_to_store],    # text_content
                        [""],               # image_path (empty for text)
                        [embedding.tolist()]  # embedding
                    ]
                    
                    self.collection.insert(data)
                    text_inserted += 1
                    print(f"  ✓ Inserted text chunk {i + 1}/{len(chunks)}")
                    
                except Exception as e:
                    print(f"  ✗ Error inserting text chunk {i}: {e}")
            
            self.collection.flush()
            print(f"✓ Inserted {text_inserted} text chunks")
        
        # Process and store images
        if extract_images and extracted['images']:
            print(f"\nProcessing {len(extracted['images'])} images with Voyage multimodal...")
            
            for img_data in extracted['images']:
                try:
                    # Load and encode image
                    if 'bytes' in img_data and img_data['bytes']:
                        image = Image.open(io.BytesIO(img_data['bytes'])).convert("RGB")
                    else:
                        image = Image.open(img_data['path']).convert("RGB")
                    
                    embedding = self.encode_image(image, input_type="document")
                    
                    data = [
                        [source_file],                  # source_file
                        ["image"],                       # content_type
                        [img_data['page_number']],      # page_number
                        [img_data['image_index']],      # content_index
                        [""],                            # text_content (empty for image)
                        [img_data['path']],             # image_path
                        [embedding.tolist()]            # embedding
                    ]
                    
                    self.collection.insert(data)
                    images_inserted += 1
                    print(f"  ✓ Inserted image: {os.path.basename(img_data['path'])}")
                    
                except Exception as e:
                    print(f"  ✗ Error inserting image: {e}")
            
            self.collection.flush()
            print(f"✓ Inserted {images_inserted} images")
        
        return {
            'source_file': source_file,
            'text_chunks_inserted': text_inserted,
            'images_inserted': images_inserted,
            'total_text_length': len(extracted['text']) if extracted['text'] else 0
        }
    
    def insert_single_image(self, image_path, source_name=None):
        """Insert a single image into the collection"""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        source = source_name or os.path.basename(image_path)
        
        image = Image.open(image_path).convert("RGB")
        embedding = self.encode_image(image, input_type="document")
        
        data = [
            [source],           # source_file
            ["image"],          # content_type
            [1],                # page_number
            [1],                # content_index
            [""],               # text_content
            [image_path],       # image_path
            [embedding.tolist()]  # embedding
        ]
        
        result = self.collection.insert(data)
        self.collection.flush()
        
        print(f"✓ Inserted image: {image_path} (ID: {result.primary_keys[0]})")
        return result
    
    def insert_single_text(self, text, source_name="manual_input"):
        """Insert a single text into the collection"""
        embedding = self.encode_text(text, input_type="document")
        
        text_to_store = text[:65000] if len(text) > 65000 else text
        
        data = [
            [source_name],      # source_file
            ["text"],           # content_type
            [1],                # page_number
            [1],                # content_index
            [text_to_store],    # text_content
            [""],               # image_path
            [embedding.tolist()]  # embedding
        ]
        
        result = self.collection.insert(data)
        self.collection.flush()
        
        print(f"✓ Inserted text (ID: {result.primary_keys[0]})")
        return result
    
    def search(self, query, query_type="text", top_k=5, filter_content_type=None):
        """
        Search the collection using text or image query
        
        Args:
            query: Text string or image path
            query_type: "text" or "image"
            top_k: Number of results
            filter_content_type: Optional filter for "text" or "image" results only
            
        Returns:
            Search results
        """
        # Encode query
        if query_type == "text":
            query_embedding = self.encode_text(query, input_type="query")
        else:
            query_embedding = self.encode_image(query, input_type="query")
        
        # Build filter expression
        expr = None
        if filter_content_type:
            expr = f'content_type == "{filter_content_type}"'
        
        # Search
        results = self.collection.search(
            data=[query_embedding.tolist()],
            anns_field="embedding",
            param={"metric_type": "COSINE", "params": {"nprobe": 10}},
            limit=top_k,
            expr=expr,
            output_fields=["source_file", "content_type", "page_number", "content_index", "text_content", "image_path"]
        )
        
        return results
    
    def display_results(self, query, results, query_type="text"):
        """Display search results"""
        print(f"\n{'='*70}")
        print(f"Search Query ({query_type}): {query if query_type == 'text' else os.path.basename(query)}")
        print(f"{'='*70}")
        
        for hits in results:
            if len(hits) == 0:
                print("No results found.")
                return
            
            for i, hit in enumerate(hits):
                content_type = hit.entity.get('content_type')
                print(f"\n[Rank {i+1}] Score: {hit.score:.4f} | Type: {content_type.upper()}")
                print(f"  Source: {hit.entity.get('source_file')}")
                print(f"  Page: {hit.entity.get('page_number')}, Index: {hit.entity.get('content_index')}")
                
                if content_type == "text":
                    text = hit.entity.get('text_content', '')
                    print(f"  Text: {text[:200]}..." if len(text) > 200 else f"  Text: {text}")
                else:
                    print(f"  Image Path: {hit.entity.get('image_path')}")
        
        print(f"\n{'='*70}")
    
    def get_stats(self):
        """Get collection statistics"""
        self.collection.flush()
        
        # Count by content type
        text_count = 0
        image_count = 0
        
        try:
            # Query for counts
            text_results = self.collection.query(
                expr='content_type == "text"',
                output_fields=["id"]
            )
            text_count = len(text_results)
            
            image_results = self.collection.query(
                expr='content_type == "image"',
                output_fields=["id"]
            )
            image_count = len(image_results)
        except Exception as e:
            print(f"Error getting detailed stats: {e}")
        
        return {
            'collection_name': self.collection_name,
            'total_entities': self.collection.num_entities,
            'text_entries': text_count,
            'image_entries': image_count
        }


def main():
    """Main interactive function"""
    print("="*70)
    print("Voyage Multimodal PDF Processor")
    print("(Text + Images in ONE unified embedding space)")
    print("="*70)
    
    # Connection settings
    print("\nMilvus Connection Settings")
    print("-" * 70)
    host = input("Enter Milvus host (default: localhost): ").strip() or "localhost"
    port = input("Enter Milvus port (default: 19530): ").strip() or "19530"
    database = input("Enter database name (default: IMAGE_TEST): ").strip() or "IMAGE_TEST"
    
    # Initialize
    try:
        processor = VoyageMultimodalProcessor(
            milvus_host=host,
            milvus_port=port,
            database_name=database
        )
    except Exception as e:
        print(f"\n✗ Failed to initialize: {e}")
        print("\nMake sure:")
        print("1. VOYAGE_API_KEY is set in .env file")
        print("2. Milvus server is running")
        return
    
    # Menu
    while True:
        print("\n" + "="*70)
        print("MENU OPTIONS")
        print("="*70)
        print("1. Process a PDF (extract text + images)")
        print("2. Insert a single image")
        print("3. Insert text manually")
        print("4. Search (unified text + image)")
        print("5. Search text only")
        print("6. Search images only")
        print("7. Search using an image")
        print("8. View collection statistics")
        print("9. Exit")
        
        choice = input("\nEnter your choice (1-9): ").strip()
        
        if choice == "1":
            pdf_path = input("Enter PDF path: ").strip()
            if os.path.exists(pdf_path):
                extract_imgs = input("Extract images? (y/n, default: y): ").strip().lower() != 'n'
                result = processor.process_pdf(pdf_path, extract_images=extract_imgs)
                print(f"\n✓ Processing complete:")
                print(f"  Text chunks: {result['text_chunks_inserted']}")
                print(f"  Images: {result['images_inserted']}")
            else:
                print(f"✗ File not found: {pdf_path}")
        
        elif choice == "2":
            image_path = input("Enter image path: ").strip()
            if os.path.exists(image_path):
                processor.insert_single_image(image_path)
            else:
                print(f"✗ Image not found: {image_path}")
        
        elif choice == "3":
            text = input("Enter text to insert: ").strip()
            if text:
                processor.insert_single_text(text)
            else:
                print("✗ Text cannot be empty")
        
        elif choice == "4":
            query = input("Enter text query: ").strip()
            top_k = input("Number of results (default: 5): ").strip()
            top_k = int(top_k) if top_k.isdigit() else 5
            
            results = processor.search(query, query_type="text", top_k=top_k)
            processor.display_results(query, results, query_type="text")
        
        elif choice == "5":
            query = input("Enter text query: ").strip()
            top_k = input("Number of results (default: 5): ").strip()
            top_k = int(top_k) if top_k.isdigit() else 5
            
            results = processor.search(query, query_type="text", top_k=top_k, filter_content_type="text")
            processor.display_results(query, results, query_type="text")
        
        elif choice == "6":
            query = input("Enter text query for images: ").strip()
            top_k = input("Number of results (default: 5): ").strip()
            top_k = int(top_k) if top_k.isdigit() else 5
            
            results = processor.search(query, query_type="text", top_k=top_k, filter_content_type="image")
            processor.display_results(query, results, query_type="text")
        
        elif choice == "7":
            image_path = input("Enter query image path: ").strip()
            if os.path.exists(image_path):
                top_k = input("Number of results (default: 5): ").strip()
                top_k = int(top_k) if top_k.isdigit() else 5
                
                results = processor.search(image_path, query_type="image", top_k=top_k)
                processor.display_results(image_path, results, query_type="image")
            else:
                print(f"✗ Image not found: {image_path}")
        
        elif choice == "8":
            stats = processor.get_stats()
            print(f"\nCollection Statistics:")
            print(f"  Collection: {stats['collection_name']}")
            print(f"  Total entities: {stats['total_entities']}")
            print(f"  Text entries: {stats['text_entries']}")
            print(f"  Image entries: {stats['image_entries']}")
        
        elif choice == "9":
            print("Goodbye!")
            break
        
        else:
            print("✗ Invalid choice. Please enter 1-9.")


if __name__ == "__main__":
    main()
