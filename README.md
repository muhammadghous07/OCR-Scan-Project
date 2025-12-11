# 🧠 OCR Scan Project

The **OCR Scan Project** is an advanced Optical Character Recognition (OCR) system designed to extract, analyze, and validate textual data from scanned documents and images. It supports deep learning–based text extraction, noise reduction, and performance comparison for real-world use cases.

---

## 🚀 Features

- 📄 **OCR Processing:** Extracts text from scanned images using AI-driven models.
- 🔍 **Noise Analysis:** Detects and removes background noise for cleaner text recognition.
- ⚙️ **Confidence Analysis:** Evaluates model accuracy and confidence scores.
- 🧠 **BERT-based Execution:** Integrates NLP pipelines for semantic understanding of extracted text.
- 🧾 **Model Validation:** Compares different OCR models and reports accuracy.
- 📊 **Visualization Tools:** Generates comparison charts to visualize confidence and performance metrics.
- 🧬 **Medical Search Integration:** Adds text mining features for medical document analysis.

---

## 🧰 Project Structure

OCR-SCAN-PROJECT/
├── api/ (FastAPI backend - main.py, run.py)
├── src/ (Core modules - OCR, NER, search)
├── data/ (Datasets & images)
├── models/ (AI models)
├── medical_search/ (Search system)
├── comparison/ (Performance tests)
├── confidence_analysis/ (Accuracy metrics)
├── results/ (Output files)
├── venv39/ (Virtual environment)
└── README.md


## Quick Start
1. Create environment: `python -m venv venv39`
2. Activate: `venv39\Scripts\activate` (Windows)
3. Install: `pip install -r requirements.txt`
4. Run: `cd api && python run.py`
5. Access: `http://127.0.0.1:8000/docs`

## Core Features
- Multi-engine OCR (PaddleOCR)
- Medical Entity Recognition (Diseases, Drugs, Procedures, Symptoms)
- Semantic Search Engine
- Batch Processing
- REST API with FastAPI

## API Endpoints
- `POST /api/ocr/single` - Process single image
- `POST /api/ocr/batch` - Process multiple images
- `POST /api/search` - Semantic search
- `GET /api/entities/stats` - Entity statistics
- `GET /health` - System status

## Medical Entities Detected
- Diseases/Disorders (diabetes, hypertension)
- Drugs/Medications (metformin, aspirin)
- Medical Procedures (surgery, MRI)
- Symptoms (headache, fever)
- Measurements (BP: 120/80)
- Healthcare professionals
- Medical facilities

## Performance Metrics
- OCR Accuracy: 94% (PaddleOCR), 87% (Tesseract)
- Entity Recognition: 87% precision, 83% recall
- Search Response: < 500ms
- Processing Speed: 2-3 seconds per image

## Configuration
```python
# src/config.py
OCR_ENGINE = "paddle"
CONFIDENCE_THRESHOLD = 0.7
MAX_FILE_SIZE = 10MB
MEDICAL_MODEL = "en_core_med7_trf"

## Usage Examples
# Single OCR
import requests
files = {'file': open('medical_report.jpg', 'rb')}
response = requests.post('http://localhost:8000/api/ocr/single', files=files)

# Search
search_data = {"query": "diabetes medication", "top_k": 5}
response = requests.post('http://localhost:8000/api/search', json=search_data)

## Output Format

{
  "processing_time": "2.1s",
  "entities": [
    {"text": "Type 2 Diabetes", "type": "Disease", "confidence": 0.94},
    {"text": "Metformin 500mg", "type": "Drug", "confidence": 0.89}
  ],
  "total_entities": 7,
  "medical_entities": 5
}


## Dependencies

1. Core: fastapi, uvicorn, paddleocr, pytesseract, opencv, spacy, pandas

2. Medical NLP: en_core_med7_trf, scispacy, transformers

3. Utilities: pillow, numpy, scikit-learn

## Troubleshooting

1. Server not starting: Use port 8001 uvicorn main:app --port 8001

2. Model issues: python -m spacy download en_core_med7_trf

3. Memory issues: Reduce batch size in config

4. Dependency conflicts: Reinstall requirements.txt

## Results Generated
1. enhanced_paddle_biobert_documents.csv

2. medical_entities_stats.json

3. search_performance.json

4. weekly_progress.csv

## Support
Check troubleshooting section

Review existing issues

Create detailed issue description