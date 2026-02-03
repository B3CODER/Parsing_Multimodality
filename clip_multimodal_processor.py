"""
PDF Processing System with CLIP Unified Embeddings
===================================================
This script:
1. Uses Apache Tika to extract text and images from PDFs
2. Uses CLIP model for BOTH text and image embeddings (unified space)
3. Stores everything in a SINGLE collection
4. Enables cross-modal search (text ↔ images)
"""

import torch
import os
import io
from PIL import Image
import numpy as np
from pathlib import Path
from pymilvus import (
    connections,
    FieldSchema,
    CollectionSchema,
    DataType,
    Collection,
    utility,
    db,
)
from transformers import CLIPProcessor, CLIPModel
from tika import parser as tika_parser
import re


class PDFProcessor:
    """PDF Processing system with CLIP unified embeddings for text and images"""
    
    def __init__(
        self,
        milvus_host="localhost",
        milvus_port="19530",
        database_name="IMAGE_TEST",
        collection_name="clip_multimodal",
        clip_model_name="openai/clip-vit-base-patch32"
    ):
        """
        Initialize the PDF processor
        
        Args:
            milvus_host: Milvus server host
            milvus_port: Milvus server port
            database_name: Database name
            collection_name: Unified collection for text + images
            clip_model_name: CLIP model name
        """
        self.database_name = database_name
        self.collection_name = collection_name
        self.milvus_host = milvus_host
        self.milvus_port = milvus_port
        
        # Device
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        
        # Load CLIP model for BOTH text and images
        print(f"\nLoading CLIP model: {clip_model_name}")
        self.clip_model = CLIPModel.from_pretrained(clip_model_name).to(self.device)
        self.clip_processor = CLIPProcessor.from_pretrained(clip_model_name)
        self.embedding_dim = self.clip_model.config.projection_dim
        print(f"✓ CLIP loaded. Embedding dimension: {self.embedding_dim}")
        print("  Using CLIP for both text AND image embeddings (unified space)")
        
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
        """Create or load the unified collection"""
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
                description="CLIP unified embeddings for text and images"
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
    
    def encode_text(self, text):
        """Encode text using CLIP"""
        inputs = self.clip_processor(text=text, return_tensors="pt", padding=True, truncation=True, max_length=77).to(self.device)
        
        with torch.no_grad():
            text_features = self.clip_model.get_text_features(**inputs)
        
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        return text_features.cpu().numpy().flatten()
    
    def encode_image(self, image):
        """Encode image using CLIP"""
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        elif isinstance(image, bytes):
            image = Image.open(io.BytesIO(image)).convert("RGB")
        
        inputs = self.clip_processor(images=image, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            image_features = self.clip_model.get_image_features(**inputs)
        
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        return image_features.cpu().numpy().flatten()
    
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
        
        # Process and store text using CLIP
        if extracted['text']:
            print(f"\nProcessing text content with CLIP...")
            chunks = self.chunk_text(extracted['text'])
            print(f"Split into {len(chunks)} chunks")
            
            for i, chunk in enumerate(chunks):
                try:
                    embedding = self.encode_text(chunk)
                    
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
                    
                except Exception as e:
                    print(f"  ✗ Error inserting text chunk {i}: {e}")
            
            self.collection.flush()
            print(f"✓ Inserted {text_inserted} text chunks")
        
        # Process and store images using CLIP
        if extract_images and extracted['images']:
            print(f"\nProcessing {len(extracted['images'])} images with CLIP...")
            
            for img_data in extracted['images']:
                try:
                    # Encode image
                    if 'bytes' in img_data and img_data['bytes']:
                        embedding = self.encode_image(img_data['bytes'])
                    else:
                        embedding = self.encode_image(img_data['path'])
                    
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
        embedding = self.encode_image(image)
        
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
        embedding = self.encode_text(text)
        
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
            query_embedding = self.encode_text(query)
        else:
            query_embedding = self.encode_image(query)
        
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
    print("PDF Processing System (CLIP Unified Embeddings)")
    print("Text + Images in ONE unified embedding space")
    print("="*70)
    
    # Connection settings
    print("\nMilvus Connection Settings")
    print("-" * 70)
    host = input("Enter Milvus host (default: localhost): ").strip() or "localhost"
    port = input("Enter Milvus port (default: 19530): ").strip() or "19530"
    database = input("Enter database name (default: IMAGE_TEST): ").strip() or "IMAGE_TEST"
    
    # Initialize
    try:
        processor = PDFProcessor(
            milvus_host=host,
            milvus_port=port,
            database_name=database
        )
    except Exception as e:
        print(f"\n✗ Failed to initialize: {e}")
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
        print("5. Search using an image")
        print("6. View collection statistics")
        print("7. Exit")
        
        choice = input("\nEnter your choice (1-7): ").strip()
        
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
            image_path = input("Enter query image path: ").strip()
            if os.path.exists(image_path):
                top_k = input("Number of results (default: 5): ").strip()
                top_k = int(top_k) if top_k.isdigit() else 5
                
                results = processor.search(image_path, query_type="image", top_k=top_k)
                processor.display_results(image_path, results, query_type="image")
            else:
                print(f"✗ Image not found: {image_path}")
        
        elif choice == "6":
            stats = processor.get_stats()
            print(f"\nCollection Statistics:")
            print(f"  Collection: {stats['collection_name']}")
            print(f"  Total entities: {stats['total_entities']}")
            print(f"  Text entries: {stats['text_entries']}")
            print(f"  Image entries: {stats['image_entries']}")
        
        elif choice == "7":
            print("Goodbye!")
            break
        
        else:
            print("✗ Invalid choice. Please enter 1-7.")


if __name__ == "__main__":
    main()
