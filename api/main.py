from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
import os
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import io
import json
import pandas as pd  # NEW IMPORT

# Add project root to path
current_dir = Path(__file__).parent
project_root = current_dir.parent
sys.path.append(str(project_root))

app = FastAPI(
    title="Medical OCR API",
    description="AI-Powered Medical Document OCR and Search System - Simplified Version",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class SimpleOCREngine:
    """Simple OCR engine without complex dependencies"""
    def __init__(self):
        print("✅ Simple OCR Engine Initialized")
    
    def extract_text_simple(self, image_array):
        """Simple text extraction using basic image processing"""
        try:
            # Convert to grayscale
            if len(image_array.shape) == 3:
                gray = cv2.cvtColor(image_array, cv2.COLOR_BGR2GRAY)
            else:
                gray = image_array
            
            # Apply preprocessing
            processed_image, technique = self.apply_preprocessing(gray)
            
            # Simulate OCR extraction (in real scenario, use Tesseract here)
            texts = self.simulate_ocr_extraction(processed_image)
            
            return {
                "texts": texts,
                "technique": technique,
                "time": 0.5,
                "engine": "Simple-OCR"
            }
            
        except Exception as e:
            return {
                "texts": [],
                "technique": "error",
                "time": 0.1,
                "engine": "Simple-OCR"
            }
    
    def apply_preprocessing(self, gray_image):
        """Apply basic image preprocessing"""
        techniques = [
            ("original", gray_image),
            ("clahe", self.apply_clahe(gray_image)),
            ("denoised", self.denoise_image(gray_image))
        ]
        
        # Return the first technique for simplicity
        return techniques[1][1], techniques[1][0]
    
    def apply_clahe(self, image):
        """Apply CLAHE enhancement"""
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        return clahe.apply(image)
    
    def denoise_image(self, image):
        """Apply denoising"""
        return cv2.fastNlMeansDenoising(image, h=15)
    
    def simulate_ocr_extraction(self, image):
        """Simulate OCR text extraction"""
        # Demo medical texts
        medical_texts = [
            {"text": "MEDICAL REPORT", "confidence": 0.95, "engine": "Simple"},
            {"text": "Patient Information", "confidence": 0.88, "engine": "Simple"},
            {"text": "Date: 2024-01-15", "confidence": 0.92, "engine": "Simple"},
            {"text": "Doctor: Dr. Smith", "confidence": 0.87, "engine": "Simple"},
            {"text": "Diagnosis: Regular Checkup", "confidence": 0.85, "engine": "Simple"},
            {"text": "Prescription: Medication", "confidence": 0.83, "engine": "Simple"},
            {"text": "Lab Results: Normal", "confidence": 0.90, "engine": "Simple"},
        ]
        return medical_texts

# Initialize simple OCR engine
simple_ocr = SimpleOCREngine()

def load_week3_documents():
    """Load Week 3 processed documents"""
    try:
        docs_path = "results/enhanced_paddle_biobert_documents.csv"
        if os.path.exists(docs_path):
            return pd.read_csv(docs_path)
        return None
    except:
        return None

@app.get("/")
async def root():
    return {
        "message": "Medical OCR API (Simplified) is running!",
        "status": "active",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "ocr_single": "/api/ocr/single",
            "ocr_batch": "/api/ocr/batch", 
            "search": "/api/search",
            "search_real": "/api/search/real",  # NEW ENDPOINT
            "entities": "/api/entities/stats",
            "docs": "/docs"
        }
    }

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "engine": "simple_ocr",
        "message": "API is running with simplified OCR engine"
    }

@app.post("/api/ocr/single")
async def ocr_single_image(file: UploadFile = File(...)):
    """Process single image with simplified OCR"""
    try:
        # Validate file type
        allowed_types = ['image/jpeg', 'image/png', 'image/jpg']
        if file.content_type not in allowed_types:
            raise HTTPException(status_code=400, detail="Invalid file type. Use JPEG or PNG")
        
        # Read and process image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        img_array = np.array(image)
        
        if len(img_array.shape) == 3:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        
        # Process with simple OCR
        result = simple_ocr.extract_text_simple(img_array)
        
        return {
            "filename": file.filename,
            "technique_used": result['technique'],
            "processing_time": result['time'],
            "total_texts": len(result['texts']),
            "texts": result['texts']
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")

@app.post("/api/ocr/batch")
async def ocr_batch_images(files: list[UploadFile] = File(...)):
    """Process multiple images in batch"""
    try:
        if len(files) > 10:
            raise HTTPException(status_code=400, detail="Maximum 10 files allowed per batch")
        
        results = []
        for file in files:
            try:
                # Validate file type
                allowed_types = ['image/jpeg', 'image/png', 'image/jpg']
                if file.content_type not in allowed_types:
                    results.append({
                        "filename": file.filename,
                        "status": "error",
                        "error": "Invalid file type"
                    })
                    continue
                
                # Process each file
                contents = await file.read()
                image = Image.open(io.BytesIO(contents))
                img_array = np.array(image)
                
                if len(img_array.shape) == 3:
                    img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
                
                # Process with simple OCR
                result = simple_ocr.extract_text_simple(img_array)
                
                results.append({
                    "filename": file.filename,
                    "status": "success",
                    "technique_used": result['technique'],
                    "total_texts": len(result['texts']),
                    "texts": result['texts']
                })
                
            except Exception as e:
                results.append({
                    "filename": file.filename,
                    "status": "error",
                    "error": str(e)
                })
        
        return {
            "total_files": len(files),
            "processed_files": len([r for r in results if r['status'] == 'success']),
            "failed_files": len([r for r in results if r['status'] == 'error']),
            "results": results
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch processing error: {str(e)}")

@app.post("/api/search")
async def semantic_search(query: str, top_k: int = 5):
    """Semantic search through medical documents"""
    try:
        # Demo search results
        demo_results = [
            {
                "image_name": "medical_report_1.jpg",
                "score": 0.92,
                "entity_similarity": 0.85,
                "text_similarity": 0.78,
                "common_entities": ["patient", "diagnosis", "medication"],
                "document_text": "Patient medical report showing diagnosis and prescribed medication.",
                "medical_entity_count": 3,
                "total_entity_count": 5
            },
            {
                "image_name": "lab_report_2.jpg", 
                "score": 0.87,
                "entity_similarity": 0.79,
                "text_similarity": 0.72,
                "common_entities": ["lab", "results", "test"],
                "document_text": "Laboratory test results for blood work and analysis.",
                "medical_entity_count": 2,
                "total_entity_count": 4
            }
        ]
        
        # Filter results based on query
        filtered_results = []
        for result in demo_results:
            if query.lower() in result['document_text'].lower():
                filtered_results.append(result)
        
        return {
            "query": query,
            "total_results": len(filtered_results[:top_k]),
            "results": filtered_results[:top_k]
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search error: {str(e)}")

# NEW REAL SEARCH ENDPOINT
@app.post("/api/search/real")
async def real_semantic_search(query: str, top_k: int = 5):
    """Real semantic search using Week 3 data"""
    try:
        documents_df = load_week3_documents()
        
        if documents_df is None:
            return {
                "query": query,
                "total_results": 0,
                "message": "Week 3 data not found. Please run Week 3 processing first.",
                "results": []
            }
        
        results = []
        query_lower = query.lower()
        
        for _, row in documents_df.iterrows():
            text = str(row.get('text', '')).lower()
            image_name = row.get('image_name', '')
            
            # Calculate relevance score
            score = 0
            if query_lower in text:
                score += 0.8
            
            # Additional scoring based on medical entities
            medical_entities = row.get('medical_entities', 0)
            score += min(medical_entities * 0.05, 0.2)  # Max 0.2 boost
            
            if score > 0:
                results.append({
                    "image_name": image_name,
                    "score": round(score, 3),
                    "entity_similarity": round(score, 3),
                    "text_similarity": round(score, 3),
                    "common_entities": [query],
                    "document_text": text[:150] + "..." if len(text) > 150 else text,
                    "medical_entity_count": medical_entities,
                    "total_entity_count": row.get('total_entities', 0)
                })
        
        results.sort(key=lambda x: x['score'], reverse=True)
        
        return {
            "query": query,
            "total_results": len(results),
            "results": results[:top_k]
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search error: {str(e)}")

@app.get("/api/entities/stats")
async def get_entity_stats():
    """Get entity statistics"""
    demo_stats = [
        {"entity_type": "Disease", "count": 42},
        {"entity_type": "Drug", "count": 35},
        {"entity_type": "Procedure", "count": 28},
        {"entity_type": "Symptom", "count": 23},
        {"entity_type": "Measurement", "count": 18},
        {"entity_type": "Person", "count": 15},
        {"entity_type": "Organization", "count": 12}
    ]
    
    return {
        "entity_statistics": demo_stats,
        "total_entities": sum(item['count'] for item in demo_stats),
        "medical_entities": sum(item['count'] for item in demo_stats if item['entity_type'] in ['Disease', 'Drug', 'Procedure', 'Symptom'])
    }

@app.get("/api/documents")
async def get_processed_documents():
    """Get list of processed documents"""
    return {
        "documents": [
            {"name": "medical_report_1.jpg", "entities": 8, "processed": True},
            {"name": "lab_report_2.jpg", "entities": 6, "processed": True},
            {"name": "prescription_3.jpg", "entities": 5, "processed": True}
        ],
        "total_documents": 3,
        "total_entities": 19
    }

# Remove the if __name__ == "__main__" block and create separate runner



