import pandas as pd
import numpy as np
import torch
from transformers import pipeline, AutoTokenizer, AutoModelForTokenClassification
import paddle
import paddleocr
import os
import cv2
import re
import warnings
from pathlib import Path
from collections import Counter
import time
import json
warnings.filterwarnings('ignore')

class EnhancedPaddleBioBERTAnalyzer:
    def __init__(self):
        print("🚀 Enhanced PaddleOCR + BioBERT Medical Analyzer")
        print("=" * 60)
        
        # Initialize PaddleOCR
        self.setup_paddle_ocr()
        
        # Initialize BioBERT with better settings
        self.setup_enhanced_biobert()
        
        # Complete entity categories including Measurement
        self.entity_categories = {
            'Disease': ['Disease', 'MedicalCondition', 'Pathology', 'DiseaseOrSyndrome'],
            'Drug': ['Drug', 'Medication', 'Chemical', 'PharmacologicSubstance'],
            'Procedure': ['Procedure', 'Treatment', 'Test', 'LabTest'],
            'Symptom': ['Symptom', 'Sign'],
            'Anatomy': ['Anatomy', 'BodyPart', 'Organ'],
            'Person': ['Person', 'Patient', 'Doctor'],
            'Organization': ['Organization', 'Hospital'],
            'Measurement': ['Measurement', 'Value', 'Level'],  # Added Measurement category
            'Other': ['Other']
        }
        
        # Enhanced medical keywords for fallback classification
        self.medical_keywords = {
            'Disease': [
                'diabetes', 'hypertension', 'asthma', 'arthritis', 'cancer', 'stroke',
                'heart disease', 'pneumonia', 'bronchitis', 'migraine', 'depression',
                'infection', 'uti', 'cholesterol', 'allergy', 'fever', 'cough',
                'tb', 'tuberculosis', 'covid', 'malaria', 'dengue', 'headache',
                'heart attack', 'cardiac', 'respiratory', 'pulmonary', 'renal'
            ],
            'Drug': [
                'aspirin', 'ibuprofen', 'paracetamol', 'metformin', 'insulin',
                'lisinopril', 'atorvastatin', 'amlodipine', 'omeprazole',
                'albuterol', 'warfarin', 'antibiotics', 'tablet', 'mg', 'dose',
                'medicine', 'drug', 'prescription', 'injection', 'vaccine'
            ],
            'Procedure': [
                'surgery', 'x-ray', 'mri', 'ct scan', 'blood test', 'urine test',
                'ecg', 'physical examination', 'scan', 'test', 'ultrasound',
                'biopsy', 'endoscopy', 'operation'
            ],
            'Symptom': [
                'fever', 'headache', 'nausea', 'vomiting', 'fatigue', 'pain',
                'cough', 'dizziness', 'rash', 'chest pain', 'back pain',
                'shortness of breath', 'sweating', 'weakness'
            ],
            'Measurement': [  # Added Measurement keywords
                'blood pressure', 'blood sugar', 'cholesterol', 'levels',
                'weight', 'height', 'temperature', 'pulse', 'bp', 'heart rate',
                'glucose', 'sugar', 'hba1c', 'a1c', 'creatinine'
            ],
            'Person': [
                'dr', 'doctor', 'patient', 'mr', 'mrs', 'name', 'age', 'nurse'
            ],
            'Organization': [
                'hospital', 'clinic', 'medical', 'lab', 'bajaj', 'insurance'
            ]
        }
        
        print("✅ Enhanced PaddleOCR + BioBERT Ready!")
    
    def setup_paddle_ocr(self):
        """Initialize PaddleOCR for text extraction."""
        print("🔄 Initializing PaddleOCR...")
        try:
            self.ocr = paddleocr.PaddleOCR(
                use_angle_cls=True,
                lang='en',
                use_gpu=False,
                show_log=False
            )
            print("✅ PaddleOCR Initialized Successfully!")
        except Exception as e:
            print(f"❌ PaddleOCR initialization failed: {e}")
            self.ocr = None
    
    def setup_enhanced_biobert(self):
        """Setup BioBERT with enhanced settings."""
        print("🔄 Loading Enhanced BioBERT Medical Model...")
        try:
            self.ner_pipeline = pipeline(
                "token-classification",
                model="d4data/biomedical-ner-all",
                tokenizer="d4data/biomedical-ner-all",
                aggregation_strategy="simple",
                device=-1,
                batch_size=2,
                ignore_labels=[]
            )
            print("✅ Enhanced BioBERT Model Loaded Successfully!")
        except Exception as e:
            print(f"❌ BioBERT loading failed: {e}")
            self.ner_pipeline = None
    
    def extract_text_from_images(self, image_folder):
        """Extract text from all images in folder using PaddleOCR."""
        if not self.ocr:
            print("❌ PaddleOCR not initialized")
            return []
        
        print(f"\n📁 Processing images from: {image_folder}")
        
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
        image_files = []
        for ext in image_extensions:
            image_files.extend(Path(image_folder).glob(f'*{ext}'))
            image_files.extend(Path(image_folder).glob(f'*{ext.upper()}'))
        
        print(f"📷 Found {len(image_files)} image files")
        
        extracted_texts = []
        
        for i, image_path in enumerate(image_files):
            try:
                print(f"🔍 Processing {i+1}/{len(image_files)}: {image_path.name}")
                
                result = self.ocr.ocr(str(image_path), cls=True)
                
                text_lines = []
                if result and result[0]:
                    for line in result[0]:
                        if line and len(line) == 2:
                            text = line[1][0]
                            confidence = line[1][1]
                            if confidence > 0.3:
                                text_lines.append(text)
                
                full_text = ' '.join(text_lines)
                
                if full_text.strip():
                    extracted_texts.append({
                        'image_name': image_path.name,
                        'text': full_text,
                        'text_length': len(full_text),
                        'lines_found': len(text_lines)
                    })
                    print(f"   ✅ Extracted {len(text_lines)} lines, {len(full_text)} characters")
                else:
                    print(f"   ⚠️ No text found in {image_path.name}")
                    
            except Exception as e:
                print(f"   ❌ Error processing {image_path.name}: {e}")
                continue
        
        print(f"✅ Successfully processed {len(extracted_texts)} images")
        return extracted_texts
    
    def clean_medical_text(self, text):
        """Clean medical text while preserving important information."""
        if not text or not isinstance(text, str):
            return ""
        
        text = re.sub(r'[^\x20-\x7E\u0900-\u097F]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        
        if len(text) < 15:
            return ""
        
        return text
    
    def extract_medical_entities_enhanced(self, text):
        """Enhanced entity extraction with proper category handling."""
        # Initialize all entity categories including Measurement
        entities = {
            'Disease': [], 'Drug': [], 'Procedure': [], 'Symptom': [],
            'Anatomy': [], 'Person': [], 'Organization': [], 
            'Measurement': [], 'Other': []  # Added Measurement
        }
        
        clean_text = self.clean_medical_text(text)
        if not clean_text:
            return entities
        
        # BioBERT extraction
        biobert_entities = self.extract_with_biobert_enhanced(clean_text)
        
        # Keyword-based extraction as fallback
        keyword_entities = self.extract_with_keywords_enhanced(clean_text)
        
        # Combine entities
        all_entities = biobert_entities + keyword_entities
        seen_entities = set()
        
        for entity in all_entities:
            entity_key = (entity['text'].lower(), entity['type'])
            if entity_key not in seen_entities:
                seen_entities.add(entity_key)
                # Ensure the entity type exists in our categories
                if entity['type'] in entities:
                    entities[entity['type']].append(entity)
                else:
                    # If unknown type, put in Other
                    entity['type'] = 'Other'
                    entities['Other'].append(entity)
        
        return entities
    
    def extract_with_biobert_enhanced(self, text):
        """Enhanced BioBERT extraction with better entity mapping."""
        entities = []
        
        if not self.ner_pipeline:
            return entities
        
        try:
            text_chunk = text[:1000]
            
            with torch.no_grad():
                ner_results = self.ner_pipeline(text_chunk)
            
            for entity in ner_results:
                if (entity['score'] > 0.3 and
                    len(entity['word'].strip()) > 1 and
                    not self.is_obvious_garbage(entity['word'])):
                    
                    entity_text = self.clean_entity_text(entity['word'])
                    entity_type = self.enhanced_entity_mapping(entity, text)
                    
                    entities.append({
                        'text': entity_text,
                        'type': entity_type,
                        'confidence': round(entity['score'], 3),
                        'source': 'BioBERT'
                    })
                        
        except Exception as e:
            print(f"⚠️ BioBERT extraction error: {e}")
        
        return entities
    
    def enhanced_entity_mapping(self, entity, context):
        """Enhanced entity type mapping with context analysis."""
        entity_text = entity['word'].lower()
        entity_group = entity.get('entity_group', '').lower()
        
        # Map based on BioBERT's entity group
        if any(term in entity_group for term in ['disease', 'condition', 'syndrome']):
            return 'Disease'
        elif any(term in entity_group for term in ['drug', 'chemical', 'medication', 'pharmacologic']):
            return 'Drug'
        elif any(term in entity_group for term in ['procedure', 'test', 'treatment', 'lab']):
            return 'Procedure'
        elif any(term in entity_group for term in ['symptom', 'sign']):
            return 'Symptom'
        elif any(term in entity_group for term in ['anatomy', 'body', 'organ']):
            return 'Anatomy'
        elif any(term in entity_group for term in ['person', 'patient', 'doctor']):
            return 'Person'
        elif any(term in entity_group for term in ['organization', 'hospital']):
            return 'Organization'
        elif any(term in entity_group for term in ['value', 'level', 'measurement']):
            return 'Measurement'
        
        # If BioBERT classification is unclear, use keyword matching
        for category, keywords in self.medical_keywords.items():
            for keyword in keywords:
                if keyword in entity_text:
                    return category
        
        return 'Other'
    
    def extract_with_keywords_enhanced(self, text):
        """Enhanced keyword-based entity extraction."""
        entities = []
        text_lower = text.lower()
        
        for entity_type, keywords in self.medical_keywords.items():
            for keyword in keywords:
                pattern = r'\b' + re.escape(keyword) + r'\b'
                if re.search(pattern, text_lower):
                    matches = re.finditer(pattern, text, re.IGNORECASE)
                    for match in matches:
                        entity_text = match.group()
                        entities.append({
                            'text': entity_text,
                            'type': entity_type,
                            'confidence': 0.8,
                            'source': 'Keyword'
                        })
        
        return entities
    
    def is_obvious_garbage(self, text):
        """Check for obvious garbage only."""
        if not text or len(text) < 2:
            return True
        
        obvious_garbage = [
            r'^[0-9\s\.\-]+$',
            r'^[^\w\s]+$', 
            r'(.)\1{6,}',
        ]
        
        for pattern in obvious_garbage:
            if re.match(pattern, text):
                return True
        
        return False
    
    def clean_entity_text(self, text):
        """Clean entity text."""
        text = re.sub(r'[^\w\s\-\.]', '', text).strip()
        
        medical_terms = {
            'ct': 'CT', 'mri': 'MRI', 'ecg': 'ECG', 'uti': 'UTI',
            'x-ray': 'X-Ray', 'bp': 'BP', 'hba1c': 'HbA1c',
            'a1c': 'A1C', 'opd': 'OPD', 'ipd': 'IPD',
            'dr': 'Dr', 'doc': 'Doctor', 'bpm': 'BPM'
        }
        
        return medical_terms.get(text.lower(), text)
    
    def enhanced_semantic_search(self, query, documents, top_k=5):
        """Enhanced semantic search with better matching."""
        if not documents:
            return []
        
        clean_query = self.clean_medical_text(query)
        if not clean_query:
            return []
        
        try:
            query_entities = self.extract_medical_entities_enhanced(clean_query)
            query_medical_terms = set()
            
            for entity_type, entities_list in query_entities.items():
                for entity in entities_list:
                    query_medical_terms.add(entity['text'].lower())
            
            results = []
            for doc in documents:
                doc_text = doc['text']
                doc_entities = self.extract_medical_entities_enhanced(doc_text)
                
                doc_medical_terms = set()
                medical_entity_count = 0
                
                for entity_type, entities_list in doc_entities.items():
                    for entity in entities_list:
                        doc_medical_terms.add(entity['text'].lower())
                        if entity_type in ['Disease', 'Drug', 'Procedure', 'Symptom']:
                            medical_entity_count += 1
                
                common_terms = query_medical_terms.intersection(doc_medical_terms)
                entity_similarity = len(common_terms) / max(len(query_medical_terms), 1)
                
                text_similarity = self.calculate_text_similarity(clean_query, doc_text)
                
                medical_boost = min(medical_entity_count / 10, 1.0) * 0.2
                
                final_score = (entity_similarity * 0.6) + (text_similarity * 0.2) + medical_boost
                
                if final_score > 0.05:
                    results.append({
                        'image_name': doc['image_name'],
                        'document_text': doc_text,
                        'score': round(final_score, 4),
                        'entity_similarity': round(entity_similarity, 4),
                        'text_similarity': round(text_similarity, 4),
                        'common_entities': list(common_terms),
                        'medical_entity_count': medical_entity_count,
                        'total_entity_count': sum(len(doc_entities[cat]) for cat in self.entity_categories.keys())
                    })
            
            results.sort(key=lambda x: x['score'], reverse=True)
            return results[:top_k]
            
        except Exception as e:
            print(f"Search error: {e}")
            return []
    
    def calculate_text_similarity(self, text1, text2):
        """Calculate improved text similarity."""
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        if not words1 or not words2:
            return 0.0
        
        common_words = words1.intersection(words2)
        return len(common_words) / max(len(words1), len(words2))
    
    def process_all_images_enhanced(self, image_folder):
        """Enhanced complete pipeline."""
        print("\n🎯 Starting Enhanced Medical Document Processing Pipeline")
        print("=" * 70)
        
        print("\n📷 Step 1: Extracting text from images using PaddleOCR...")
        documents = self.extract_text_from_images(image_folder)
        
        if not documents:
            print("❌ No text extracted from images")
            return None, None, None
        
        print("\n🔬 Step 2: Enhanced Medical Entity Extraction...")
        processed_docs = []
        entity_stats = Counter()
        
        for i, doc in enumerate(documents):
            if i % 10 == 0:
                print(f"   Processing document {i+1}/{len(documents)}...")
            
            entities = self.extract_medical_entities_enhanced(doc['text'])
            
            total_entities = 0
            medical_entities = 0
            for entity_type, entity_list in entities.items():
                count = len(entity_list)
                entity_stats[entity_type] += count
                total_entities += count
            
            medical_entities = sum(len(entities[cat]) for cat in ['Disease', 'Drug', 'Procedure', 'Symptom'])
            
            processed_docs.append({
                'image_name': doc['image_name'],
                'text': doc['text'],
                'text_length': doc['text_length'],
                'entities': entities,
                'total_entities': total_entities,
                'medical_entities': medical_entities
            })
        
        print("\n🔍 Step 3: Testing Enhanced Semantic Search System...")
        test_queries = [
            "diabetes medication",
            "heart disease blood pressure", 
            "fever cough pneumonia",
            "cholesterol test report",
            "patient doctor consultation",
            "blood test results",
            "blood pressure high",
            "chest pain heart"
        ]
        
        search_results = {}
        for query in test_queries:
            results = self.enhanced_semantic_search(query, documents, top_k=3)
            search_results[query] = results
            print(f"   📋 '{query}': {len(results)} results")
        
        return processed_docs, entity_stats, search_results
    
    def save_enhanced_results(self, processed_docs, entity_stats, search_results):
        """Save enhanced results."""
        os.makedirs('results', exist_ok=True)
        
        doc_data = []
        for doc in processed_docs:
            entity_counts = {f"{cat}_count": len(doc['entities'][cat]) for cat in self.entity_categories.keys()}
            doc_data.append({
                'image_name': doc['image_name'],
                'text': doc['text'],
                'text_length': doc['text_length'],
                'total_entities': doc['total_entities'],
                'medical_entities': doc['medical_entities'],
                **entity_counts
            })
        
        df_docs = pd.DataFrame(doc_data)
        df_docs.to_csv('results/enhanced_paddle_biobert_documents.csv', index=False)
        
        stats_df = pd.DataFrame({
            'entity_type': list(entity_stats.keys()),
            'count': list(entity_stats.values())
        })
        stats_df.to_csv('results/enhanced_paddle_biobert_entity_stats.csv', index=False)
        
        with open('results/enhanced_paddle_biobert_search_results.json', 'w') as f:
            json.dump(search_results, f, indent=2)
        
        print(f"\n💾 Enhanced results saved:")
        print(f"   - Documents: results/enhanced_paddle_biobert_documents.csv")
        print(f"   - Entity Stats: results/enhanced_paddle_biobert_entity_stats.csv")
        print(f"   - Search Results: results/enhanced_paddle_biobert_search_results.json")
    
    def print_enhanced_summary(self, processed_docs, entity_stats):
        """Print enhanced processing summary."""
        total_docs = len(processed_docs)
        total_entities = sum(entity_stats.values())
        medical_entities = sum(entity_stats[cat] for cat in ['Disease', 'Drug', 'Procedure', 'Symptom'])
        
        print(f"\n📊 ENHANCED PROCESSING SUMMARY")
        print("=" * 50)
        print(f"📷 Images Processed: {total_docs}")
        print(f"🏷️ Total Entities Found: {total_entities}")
        print(f"🏥 Medical Entities: {medical_entities}")
        if total_entities > 0:
            print(f"📈 Medical Percentage: {medical_entities/total_entities*100:.1f}%")
        else:
            print(f"📈 Medical Percentage: 0.0%")
        print(f"📊 Entities per Document: {total_entities/total_docs:.1f}")
        
        print(f"\n🔍 Enhanced Entity Distribution:")
        for entity_type, count in entity_stats.most_common():
            if total_entities > 0:
                percentage = (count / total_entities) * 100
                print(f"   {entity_type}: {count} ({percentage:.1f}%)")
            else:
                print(f"   {entity_type}: {count} (0.0%)")

def main():
    """Main execution function."""
    print("🎯 Enhanced PaddleOCR + BioBERT Medical Analysis")
    print("=" * 70)
    
    analyzer = EnhancedPaddleBioBERTAnalyzer()
    
    image_folder = "data/bajaj_reports"
    
    if not os.path.exists(image_folder):
        print(f"❌ Image folder not found: {image_folder}")
        return
    
    processed_docs, entity_stats, search_results = analyzer.process_all_images_enhanced(image_folder)
    
    if processed_docs:
        analyzer.save_enhanced_results(processed_docs, entity_stats, search_results)
        analyzer.print_enhanced_summary(processed_docs, entity_stats)
        
        print(f"\n✅ ENHANCED PIPELINE COMPLETED SUCCESSFULLY!")
        print(f"🚀 Better entity classification achieved!")
    else:
        print("❌ Enhanced pipeline failed")

if __name__ == "__main__":
    main()