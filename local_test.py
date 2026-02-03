"""
Image Search System using Timm and Milvus
==========================================
This script demonstrates how to:
1. Extract image embeddings using timm (PyTorch Image Models)
2. Store embeddings in Milvus vector database
3. Retrieve similar images using vector similarity search
"""

import torch
import os
import timm
from sklearn.preprocessing import normalize
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform
from pymilvus import MilvusClient
from PIL import Image
import numpy as np
from pathlib import Path


class FeatureExtractor:
    """Extract image embeddings using timm models"""
    
    def __init__(self, modelname="resnet34"):
        """
        Initialize the feature extractor
        
        Args:
            modelname: Name of the timm model to use (default: resnet34)
        """
        print(f"Loading model: {modelname}")
        # Load the pre-trained model
        self.model = timm.create_model(
            modelname,
            pretrained=True,
            num_classes=0,  # Remove classification head
            global_pool="avg"  # Global average pooling
        )
        self.model.eval()
        
        # Get model configuration
        self.input_size = self.model.default_cfg["input_size"]
        config = resolve_data_config({}, model=modelname)
        self.preprocess = create_transform(**config)
        
        print(f"Model loaded successfully. Input size: {self.input_size}")
    
    def __call__(self, imagepath):
        """
        Extract features from an image
        
        Args:
            imagepath: Path to the image file
            
        Returns:
            Normalized feature vector
        """
        # Load and preprocess image
        input_image = Image.open(imagepath).convert("RGB")
        input_image = self.preprocess(input_image)
        
        # Add batch dimension
        input_tensor = input_image.unsqueeze(0)
        
        # Extract features
        with torch.no_grad():
            output = self.model(input_tensor)
        
        # Normalize and flatten
        feature_vector = output.squeeze().numpy()
        return normalize(feature_vector.reshape(1, -1), norm="l2").flatten()


class ImageSearchSystem:
    """Image search system using Milvus"""
    
    def __init__(self, db_path="image_search.db", collection_name="image_embeddings", model_name="resnet34"):
        """
        Initialize the image search system
        
        Args:
            db_path: Path to the Milvus database file
            collection_name: Name of the collection to create/use
            model_name: Name of the timm model to use
        """
        self.collection_name = collection_name
        self.db_path = db_path
        
        # Initialize feature extractor
        self.extractor = FeatureExtractor(model_name)
        
        # Get embedding dimension from model output
        dummy_embedding = self.extractor.model(torch.randn(1, 3, *self.extractor.input_size[1:]))
        self.dimension = dummy_embedding.shape[1]
        print(f"Embedding dimension: {self.dimension}")
        
        # Initialize Milvus client
        print(f"Connecting to Milvus database: {db_path}")
        self.client = MilvusClient(uri=db_path)
        
        # Create collection if it doesn't exist
        self._create_collection()
    
    def _create_collection(self):
        """Create Milvus collection for storing image embeddings"""
        # Check if collection exists
        collections = self.client.list_collections()
        
        if self.collection_name in collections:
            print(f"Collection '{self.collection_name}' already exists")
            # Get collection info
            stats = self.client.get_collection_stats(collection_name=self.collection_name)
            print(f"Collection stats: {stats}")
        else:
            print(f"Creating collection: {self.collection_name}")
            self.client.create_collection(
                collection_name=self.collection_name,
                vector_field_name="vector",
                dimension=self.dimension,
                auto_id=True,
                enable_dynamic_field=True,
                metric_type="COSINE",
            )
            print("Collection created successfully")
    
    def insert_image(self, image_path, metadata=None):
        """
        Insert a single image into the database
        
        Args:
            image_path: Path to the image file
            metadata: Optional dictionary of additional metadata
            
        Returns:
            Insert result
        """
        # Extract features
        embedding = self.extractor(image_path)
        
        # Prepare data
        data = {
            "vector": embedding,
            "filename": str(image_path),
        }
        
        # Add custom metadata
        if metadata:
            data.update(metadata)
        
        # Insert into Milvus
        result = self.client.insert(self.collection_name, data)
        print(f"Inserted: {image_path}")
        return result
    
    def insert_directory(self, directory_path, recursive=True, extensions=[".jpg", ".jpeg", ".png"]):
        """
        Insert all images from a directory
        
        Args:
            directory_path: Path to the directory
            recursive: Whether to search recursively
            extensions: List of image file extensions to process
            
        Returns:
            Number of images inserted
        """
        directory = Path(directory_path)
        count = 0
        
        # Find all image files
        if recursive:
            image_files = []
            for ext in extensions:
                image_files.extend(directory.rglob(f"*{ext}"))
        else:
            image_files = []
            for ext in extensions:
                image_files.extend(directory.glob(f"*{ext}"))
        
        print(f"Found {len(image_files)} images in {directory_path}")
        
        # Process each image
        for image_path in image_files:
            try:
                self.insert_image(str(image_path))
                count += 1
            except Exception as e:
                print(f"Error processing {image_path}: {e}")
        
        print(f"Successfully inserted {count} images")
        return count
    
    def search(self, query_image_path, top_k=5, output_fields=["filename"]):
        """
        Search for similar images
        
        Args:
            query_image_path: Path to the query image
            top_k: Number of similar images to retrieve
            output_fields: Fields to return in results
            
        Returns:
            Search results
        """
        # Extract features from query image
        query_embedding = self.extractor(query_image_path)
        
        # Search in Milvus
        results = self.client.search(
            self.collection_name,
            data=[query_embedding],
            limit=top_k,
            output_fields=output_fields,
            search_params={"metric_type": "COSINE"},
        )
        
        return results
    
    def display_results(self, query_image_path, results):
        """
        Display search results
        
        Args:
            query_image_path: Path to the query image
            results: Search results from Milvus
        """
        print(f"\n{'='*60}")
        print(f"Query Image: {query_image_path}")
        print(f"{'='*60}")
        
        for i, hits in enumerate(results):
            print(f"\nTop {len(hits)} Similar Images:")
            for j, hit in enumerate(hits):
                print(f"\n  Rank {j+1}:")
                print(f"    Similarity Score: {hit['distance']:.4f}")
                print(f"    Filename: {hit['entity']['filename']}")
                if 'id' in hit:
                    print(f"    ID: {hit['id']}")
        
        print(f"\n{'='*60}")
    
    def get_stats(self):
        """Get collection statistics"""
        stats = self.client.get_collection_stats(collection_name=self.collection_name)
        return stats
    
    def clear_collection(self):
        """Drop the collection"""
        self.client.drop_collection(collection_name=self.collection_name)
        print(f"Collection '{self.collection_name}' dropped")


def main():
    """Main test function"""
    print("Image Search System Test")
    print("=" * 60)
    
    # Initialize the system
    system = ImageSearchSystem(
        db_path="image_search.db",
        collection_name="image_embeddings",
        model_name="resnet34"
    )
    
    print("\n" + "=" * 60)
    print("TEST OPTIONS")
    print("=" * 60)
    print("1. Insert images from a directory")
    print("2. Insert a single image")
    print("3. Search for similar images")
    print("4. View collection statistics")
    print("5. Clear collection")
    print("6. Exit")
    
    while True:
        print("\n" + "-" * 60)
        choice = input("\nEnter your choice (1-6): ").strip()
        
        if choice == "1":
            # Insert images from directory
            directory = input("Enter directory path: ").strip()
            if os.path.exists(directory):
                recursive = input("Search recursively? (y/n): ").strip().lower() == 'y'
                count = system.insert_directory(directory, recursive=recursive)
                print(f"\nInserted {count} images successfully!")
            else:
                print(f"Directory not found: {directory}")
        
        elif choice == "2":
            # Insert single image
            image_path = input("Enter image path: ").strip()
            if os.path.exists(image_path):
                system.insert_image(image_path)
                print("Image inserted successfully!")
            else:
                print(f"Image not found: {image_path}")
        
        elif choice == "3":
            # Search for similar images
            query_image = input("Enter query image path: ").strip()
            if os.path.exists(query_image):
                top_k = input("Number of results (default 5): ").strip()
                top_k = int(top_k) if top_k.isdigit() else 5
                
                results = system.search(query_image, top_k=top_k)
                system.display_results(query_image, results)
            else:
                print(f"Query image not found: {query_image}")
        
        elif choice == "4":
            # View statistics
            stats = system.get_stats()
            print(f"\nCollection Statistics:")
            print(f"{stats}")
        
        elif choice == "5":
            # Clear collection
            confirm = input("Are you sure you want to clear the collection? (yes/no): ").strip().lower()
            if confirm == "yes":
                system.clear_collection()
                print("Collection cleared. Reinitializing...")
                system._create_collection()
            else:
                print("Operation cancelled")
        
        elif choice == "6":
            # Exit
            print("Exiting...")
            break
        
        else:
            print("Invalid choice. Please enter 1-6.")


if __name__ == "__main__":
    main()
