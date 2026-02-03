"""
Text-to-Image Search System using CLIP and Milvus Server
=========================================================
This script demonstrates how to:
1. Connect to a Milvus server
2. Create a database and collection
3. Store images with CLIP embeddings
4. Search images using text queries (e.g., "a cat sitting on a chair")
"""

import torch
import os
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
)
from transformers import CLIPProcessor, CLIPModel


class CLIPImageSearch:
    """Text-to-Image search system using CLIP and Milvus"""
    
    def __init__(
        self,
        milvus_host="localhost",
        milvus_port="19530",
        database_name="image_db",
        collection_name="clip_images",
        model_name="openai/clip-vit-base-patch32"
    ):
        """
        Initialize the text-to-image search system
        
        Args:
            milvus_host: Milvus server host
            milvus_port: Milvus server port
            database_name: Name of the database to create/use
            collection_name: Name of the collection
            model_name: CLIP model name from HuggingFace
        """
        self.database_name = database_name
        self.collection_name = collection_name
        self.milvus_host = milvus_host
        self.milvus_port = milvus_port
        
        # Load CLIP model
        print(f"Loading CLIP model: {model_name}")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.embedding_dim = self.model.config.projection_dim
        print(f"Model loaded on {self.device}. Embedding dimension: {self.embedding_dim}")
        
        # Connect to Milvus
        print(f"\nConnecting to Milvus at {milvus_host}:{milvus_port}")
        self._connect_to_milvus(milvus_host, milvus_port)
        
        # Create database and collection
        self._setup_database_and_collection()
    
    def _connect_to_milvus(self, host, port):
        """Connect to Milvus server"""
        try:
            connections.connect(
                alias="default",
                host=host,
                port=port
            )
            print("✓ Connected to Milvus successfully")
        except Exception as e:
            print(f"✗ Failed to connect to Milvus: {e}")
            raise
    
    def _setup_database_and_collection(self):
        """Create database and collection if they don't exist"""
        # List existing databases
        try:
            from pymilvus import db
            databases = db.list_database()
            print(f"\nExisting databases: {databases}")
            
            # Create database if it doesn't exist
            if self.database_name not in databases:
                print(f"Creating database: {self.database_name}")
                db.create_database(self.database_name)
                print(f"✓ Database '{self.database_name}' created successfully")
            
            # Disconnect and reconnect with the specified database
            connections.disconnect(alias="default")
            connections.connect(
                alias="default",
                host=self.milvus_host,
                port=self.milvus_port,
                db_name=self.database_name
            )
            print(f"✓ Connected to database: {self.database_name}")
            
        except Exception as e:
            print(f"✗ Error with database operations: {e}")
            print("Attempting to use default database...")
            # Try reconnecting with db_name parameter anyway
            try:
                connections.disconnect(alias="default")
                connections.connect(
                    alias="default",
                    host=self.milvus_host,
                    port=self.milvus_port,
                    db_name=self.database_name
                )
                print(f"✓ Connected to database: {self.database_name}")
            except Exception as e2:
                print(f"✗ Failed to connect to {self.database_name}: {e2}")
                print("Using default database")
        
        # Check if collection exists
        if utility.has_collection(self.collection_name):
            print(f"Collection '{self.collection_name}' already exists")
            self.collection = Collection(self.collection_name)
            self.collection.load()
        else:
            print(f"Creating collection: {self.collection_name}")
            self._create_collection()
    
    def _create_collection(self):
        """Create a new collection with proper schema"""
        # Define schema
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="filepath", dtype=DataType.VARCHAR, max_length=500),
            FieldSchema(name="filename", dtype=DataType.VARCHAR, max_length=200),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=self.embedding_dim)
        ]
        
        schema = CollectionSchema(
            fields=fields,
            description="CLIP image embeddings for text-to-image search"
        )
        
        # Create collection
        self.collection = Collection(
            name=self.collection_name,
            schema=schema
        )
        
        # Create index for vector field
        index_params = {
            "metric_type": "COSINE",
            "index_type": "IVF_FLAT",
            "params": {"nlist": 128}
        }
        
        self.collection.create_index(
            field_name="embedding",
            index_params=index_params
        )
        
        print("✓ Collection created and indexed successfully")
        
        # Load collection
        self.collection.load()
    
    def encode_image(self, image_path):
        """
        Encode an image using CLIP
        
        Args:
            image_path: Path to the image
            
        Returns:
            Normalized embedding vector
        """
        image = Image.open(image_path).convert("RGB")
        
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            image_features = self.model.get_image_features(**inputs)
        
        # Normalize
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        return image_features.cpu().numpy().flatten()
    
    def encode_text(self, text_query):
        """
        Encode text query using CLIP
        
        Args:
            text_query: Text query string
            
        Returns:
            Normalized embedding vector
        """
        inputs = self.processor(text=text_query, return_tensors="pt", padding=True).to(self.device)
        
        with torch.no_grad():
            text_features = self.model.get_text_features(**inputs)
        
        # Normalize
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        return text_features.cpu().numpy().flatten()
    
    def insert_image(self, image_path):
        """
        Insert a single image into the collection
        
        Args:
            image_path: Path to the image
            
        Returns:
            Insert result
        """
        # Encode image
        embedding = self.encode_image(image_path)
        
        # Prepare data
        data = [
            [str(image_path)],  # filepath
            [os.path.basename(image_path)],  # filename
            [embedding.tolist()]  # embedding
        ]
        
        # Insert
        result = self.collection.insert(data)
        
        # Flush to ensure data is persisted
        self.collection.flush()
        
        print(f"✓ Inserted: {image_path} (ID: {result.primary_keys[0]})")
        print(f"✓ Data flushed and persisted to collection")
        
        return result
    
    def insert_directory(self, directory_path, recursive=True, extensions=[".jpg", ".jpeg", ".png", ".bmp"]):
        """
        Insert all images from a directory
        
        Args:
            directory_path: Path to directory
            recursive: Search recursively
            extensions: List of image extensions
            
        Returns:
            Number of images inserted
        """
        directory = Path(directory_path)
        
        # Find all image files
        if recursive:
            image_files = []
            for ext in extensions:
                image_files.extend(directory.rglob(f"*{ext}"))
        else:
            image_files = []
            for ext in extensions:
                image_files.extend(directory.glob(f"*{ext}"))
        
        print(f"\nFound {len(image_files)} images in {directory_path}")
        
        count = 0
        for image_path in image_files:
            try:
                self.insert_image(str(image_path))
                count += 1
            except Exception as e:
                print(f"✗ Error processing {image_path}: {e}")
        
        # Flush to ensure data is persisted
        self.collection.flush()
        print(f"\n✓ Successfully inserted {count} images")
        
        return count
    
    def search_by_text(self, text_query, top_k=5):
        """
        Search for images using a text query
        
        Args:
            text_query: Text description (e.g., "a cat sitting on a chair")
            top_k: Number of results to return
            
        Returns:
            Search results
        """
        # Encode text query
        query_embedding = self.encode_text(text_query)
        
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
            output_fields=["filepath", "filename"]
        )
        
        return results
    
    def search_by_image(self, image_path, top_k=5):
        """
        Search for similar images using an image query
        
        Args:
            image_path: Path to query image
            top_k: Number of results to return
            
        Returns:
            Search results
        """
        # Encode image query
        query_embedding = self.encode_image(image_path)
        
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
            output_fields=["filepath", "filename"]
        )
        
        return results
    
    def display_results(self, query, results, query_type="text"):
        """
        Display search results
        
        Args:
            query: The query (text or image path)
            results: Search results from Milvus
            query_type: "text" or "image"
        """
        print(f"\n{'='*70}")
        print(f"Query ({query_type}): {query}")
        print(f"{'='*70}")
        
        for hits in results:
            if len(hits) == 0:
                print("\nNo results found.")
                return
            
            print(f"\nTop {len(hits)} Results:")
            for i, hit in enumerate(hits):
                print(f"\n  Rank {i+1}:")
                print(f"    Similarity Score: {hit.score:.4f}")
                print(f"    Filepath: {hit.entity.get('filepath')}")
                print(f"    Filename: {hit.entity.get('filename')}")
                print(f"    ID: {hit.id}")
        
        print(f"\n{'='*70}")
    
    def get_collection_stats(self):
        """Get collection statistics"""
        self.collection.flush()
        stats = self.collection.num_entities
        return stats
    
    def drop_collection(self):
        """Drop the collection"""
        self.collection.drop()
        print(f"✓ Collection '{self.collection_name}' dropped")


def main():
    """Main function with interactive CLI"""
    print("="*70)
    print("Text-to-Image Search System (CLIP + Milvus)")
    print("="*70)
    
    # Get Milvus connection details
    print("\nMilvus Connection Settings")
    print("-" * 70)
    host = input("Enter Milvus host (default: localhost): ").strip() or "localhost"
    port = input("Enter Milvus port (default: 19530): ").strip() or "19530"
    database = input("Enter database name (default: IMAGE_TEST): ").strip() or "IMAGE_TEST"
    
    # Initialize system
    try:
        system = CLIPImageSearch(
            milvus_host=host,
            milvus_port=port,
            database_name=database,
            collection_name="clip_images"
        )
    except Exception as e:
        print(f"\n✗ Failed to initialize system: {e}")
        print("\nMake sure Milvus server is running!")
        print("You can start Milvus with: docker-compose up -d")
        return
    
    # Main menu
    while True:
        print("\n" + "="*70)
        print("MENU OPTIONS")
        print("="*70)
        print("1. Insert images from a directory")
        print("2. Insert a single image")
        print("3. Search using text query")
        print("4. Search using image")
        print("5. View collection statistics")
        print("6. Clear collection")
        print("7. Exit")
        
        choice = input("\nEnter your choice (1-7): ").strip()
        
        if choice == "1":
            directory = input("Enter directory path: ").strip()
            if os.path.exists(directory):
                recursive = input("Search recursively? (y/n): ").strip().lower() == 'y'
                count = system.insert_directory(directory, recursive=recursive)
            else:
                print(f"✗ Directory not found: {directory}")
        
        elif choice == "2":
            image_path = input("Enter image path: ").strip()
            if os.path.exists(image_path):
                system.insert_image(image_path)
            else:
                print(f"✗ Image not found: {image_path}")
        
        elif choice == "3":
            text_query = input("Enter text query (e.g., 'a cat', 'red car'): ").strip()
            top_k = input("Number of results (default 5): ").strip()
            top_k = int(top_k) if top_k.isdigit() else 5
            
            results = system.search_by_text(text_query, top_k=top_k)
            system.display_results(text_query, results, query_type="text")
        
        elif choice == "4":
            image_path = input("Enter query image path: ").strip()
            if os.path.exists(image_path):
                top_k = input("Number of results (default 5): ").strip()
                top_k = int(top_k) if top_k.isdigit() else 5
                
                results = system.search_by_image(image_path, top_k=top_k)
                system.display_results(image_path, results, query_type="image")
            else:
                print(f"✗ Image not found: {image_path}")
        
        elif choice == "5":
            count = system.get_collection_stats()
            print(f"\nTotal images in collection: {count}")
        
        elif choice == "6":
            confirm = input("Are you sure? This will delete all data (yes/no): ").strip().lower()
            if confirm == "yes":
                system.drop_collection()
                print("Collection dropped. Please restart the program.")
                break
        
        elif choice == "7":
            print("Goodbye!")
            break
        
        else:
            print("✗ Invalid choice. Please enter 1-7.")


if __name__ == "__main__":
    main()
