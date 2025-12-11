import uvicorn
import os

if __name__ == "__main__":
    print("🚀 Starting Medical OCR API (Simplified Version)...")
    print("📝 Access API documentation at: http://localhost:8000/docs")
    
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )