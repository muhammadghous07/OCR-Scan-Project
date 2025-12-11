# ocr_noise_app.py
import streamlit as st
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import tempfile
import os
from PIL import Image
import io
import time
import logging

# Disable logging
logging.disable(logging.CRITICAL)

# Import your OCR classes
try:
    from main_ocr_v2 import HybridOCREngine
    from main_ocr import HybridOCREngine as HybridOCREngineWeek1
    OCR_AVAILABLE = True
except ImportError as e:
    st.warning(f"OCR modules not available - running in demo mode: {e}")
    OCR_AVAILABLE = False

class MedicalOCRAnalyzer:
    def __init__(self):
        self.setup_page()
        self.initialize_ocr_engines()
        
    def setup_page(self):
        st.set_page_config(
            page_title="Medical OCR Analyzer",
            page_icon="🏥",
            layout="wide",
            initial_sidebar_state="expanded"
        )
        
        st.title("🏥 Medical Document OCR & Noise Analysis")
        st.markdown("""
        **Upload medical documents for comprehensive OCR analysis including text detection, confidence scoring, and preprocessing comparison**
        """)
    
    def initialize_ocr_engines(self):
        """Initialize both Week 1 and Week 2 OCR engines."""
        self.week1_engine = None
        self.week2_engine = None
        
        if OCR_AVAILABLE:
            try:
                with st.spinner("Initializing Week 1 OCR Engine..."):
                    self.week1_engine = HybridOCREngineWeek1()
                st.sidebar.success("✅ Week 1 OCR Engine Ready")
            except Exception as e:
                st.sidebar.error(f"❌ Week 1 Engine Failed: {e}")
            
            try:
                with st.spinner("Initializing Week 2 OCR Engine..."):
                    self.week2_engine = HybridOCREngine()
                st.sidebar.success("✅ Week 2 OCR Engine Ready")
            except Exception as e:
                st.sidebar.error(f"❌ Week 2 Engine Failed: {e}")
        else:
            st.sidebar.warning("⚠️ Running in Demo Mode")
    
    def apply_week1_preprocessing(self, image):
        """Apply Week 1 preprocessing techniques."""
        techniques = []
        
        if image is None:
            return techniques
            
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Resize if too large (Week 1 logic)
        h, w = gray.shape[:2]
        if max(w, h) > 1600:
            scale = 1600 / max(w, h)
            new_w, new_h = int(w * scale), int(h * scale)
            gray = cv2.resize(gray, (new_w, new_h), cv2.INTER_CUBIC)
        
        # Week 1 techniques
        techniques.append(('original', gray))
        
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        techniques.append(('clahe', clahe.apply(gray)))
        
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        techniques.append(('threshold', thresh))
        
        return techniques
    
    def apply_week2_preprocessing(self, image):
        """Apply Week 2 advanced preprocessing techniques."""
        techniques = []
        
        if image is None:
            return techniques
            
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Resize if needed (Week 2 logic)
        h, w = gray.shape[:2]
        if max(w, h) > 1600:
            scale = 1600 / max(w, h)
            new_w, new_h = int(w * scale), int(h * scale)
            gray = cv2.resize(gray, (new_w, new_h), cv2.INTER_CUBIC)
        
        # Week 2 advanced techniques
        techniques.append(('original', gray))
        
        # CLAHE variations
        clahe1 = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        techniques.append(('clahe_2.0', clahe1.apply(gray)))
        
        clahe2 = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        techniques.append(('clahe_3.0', clahe2.apply(gray)))
        
        # Denoising
        denoised = cv2.fastNlMeansDenoising(gray, h=15)
        techniques.append(('denoised', denoised))
        
        # Thresholding
        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        techniques.append(('otsu', otsu))
        
        adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                       cv2.THRESH_BINARY, 11, 2)
        techniques.append(('adaptive', adaptive))
        
        return techniques
    
    def analyze_image_quality(self, image):
        """Comprehensive image quality and noise analysis."""
        if image is None:
            return None
            
        # Convert to grayscale for analysis
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Calculate quality metrics
        brightness = np.mean(gray)
        contrast = np.std(gray)
        sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
        noise_level = np.median(np.abs(gray - np.median(gray)))
        
        # Calculate blur using FFT
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1)
        blur_level = np.mean(magnitude_spectrum)
        
        # Calculate quality score
        brightness_score = min(100, (brightness / 128.0) * 100)
        contrast_score = min(100, (contrast / 64.0) * 100)
        sharpness_score = min(100, (sharpness / 1000.0) * 100)
        noise_score = max(0, 100 - (noise_level / 2.0))
        
        quality_score = (brightness_score * 0.2 + 
                        contrast_score * 0.3 + 
                        sharpness_score * 0.3 + 
                        noise_score * 0.2)
        
        metrics = {
            'resolution': f"{image.shape[1]} x {image.shape[0]}",
            'brightness': round(brightness, 2),
            'contrast': round(contrast, 2),
            'sharpness': round(sharpness, 2),
            'noise_level': round(noise_level, 2),
            'blur_level': round(blur_level, 2),
            'quality_score': round(quality_score, 1)
        }
        
        return metrics
    
    def run_ocr_analysis(self, image, technique_name, engine_type='week2'):
        """Run OCR analysis using specified engine."""
        try:
            if not OCR_AVAILABLE:
                # Demo data for testing
                demo_texts = [
                    {'text': f'Medical Report Sample 1 ({technique_name})', 'confidence': 0.95, 'engine': 'CPU'},
                    {'text': f'Patient: John Doe ({technique_name})', 'confidence': 0.87, 'engine': 'CPU'},
                    {'text': f'Diagnosis: Sample Text ({technique_name})', 'confidence': 0.92, 'engine': 'CPU'},
                    {'text': f'Prescription: Medicine XYZ ({technique_name})', 'confidence': 0.88, 'engine': 'CPU'},
                    {'text': f'Lab Results: Normal ({technique_name})', 'confidence': 0.91, 'engine': 'CPU'},
                ]
                # Simulate fewer texts for 'adaptive' to match image 2
                if technique_name == 'adaptive':
                    demo_texts = demo_texts[:3]
                    
                return {
                    'texts': demo_texts,
                    'engine': 'CPU',
                    'time': 1.5 + (len(demo_texts) * 0.05), # Slightly vary time
                    'technique': technique_name
                }
            
            # Select appropriate engine
            if engine_type == 'week1' and self.week1_engine:
                engine = self.week1_engine
            elif engine_type == 'week2' and self.week2_engine:
                engine = self.week2_engine
            else:
                # Fallback to available engine
                engine = self.week2_engine if self.week2_engine else self.week1_engine
            
            if engine:
                # Convert to RGB for OCR (PaddleOCR expects 3-channel images)
                if len(image.shape) == 2:
                    image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                else:
                    image_rgb = image
                
                # Run OCR using the engine's smart detection
                result = engine.smart_ocr_detection(image_rgb, technique_name)
                return result
            
        except Exception as e:
            st.error(f"OCR Error in {technique_name}: {str(e)}")
        
        # Fallback demo data
        return {
            'texts': [{'text': f'Demo text ({technique_name})', 'confidence': 0.8, 'engine': 'CPU'}],
            'engine': 'CPU',
            'time': 1.0,
            'technique': technique_name
        }
    
    def create_preprocessing_comparison(self, original_image, week1_techniques, week2_techniques):
        """Create visual comparison of preprocessing techniques."""
        all_techniques = []
        
        # Add Week 1 techniques with prefix
        for tech_name, processed_img in week1_techniques:
            all_techniques.append((f"Week1_{tech_name}", processed_img))
        
        # Add Week 2 techniques with prefix
        for tech_name, processed_img in week2_techniques:
            all_techniques.append((f"Week2_{tech_name}", processed_img))
        
        n_techniques = len(all_techniques)
        
        if n_techniques == 0:
            return None
        
        # Create subplots - 2 rows (original + processed)
        fig, axes = plt.subplots(2, n_techniques, figsize=(4*n_techniques, 8))
        
        if n_techniques == 1:
            axes = axes.reshape(2, 1)
        
        for i, (tech_name, processed_img) in enumerate(all_techniques):
            # Original image (top row)
            axes[0, i].imshow(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
            axes[0, i].set_title(f'Original\n{tech_name}', fontweight='bold', fontsize=10)
            axes[0, i].axis('off')
            
            # Processed image (bottom row)
            if len(processed_img.shape) == 2:
                display_img = cv2.cvtColor(processed_img, cv2.COLOR_GRAY2RGB)
            else:
                display_img = cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB)
            
            axes[1, i].imshow(display_img)
            axes[1, i].set_title(f'Processed\n{tech_name}', fontweight='bold', fontsize=10)
            axes[1, i].axis('off')
        
        plt.tight_layout()
        return fig
    
    def display_quality_metrics(self, metrics):
        """Display image quality metrics in a nice format."""
        st.subheader("📊 Image Quality Analysis")
        
        # Create columns for metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Brightness", f"{metrics['brightness']:.1f}")
            st.metric("Resolution", metrics['resolution'])
        
        with col2:
            st.metric("Contrast", f"{metrics['contrast']:.1f}")
            st.metric("Sharpness", f"{metrics['sharpness']:.1f}")
        
        with col3:
            st.metric("Noise Level", f"{metrics['noise_level']:.1f}")
            st.metric("Blur Level", f"{metrics['blur_level']:.1f}")
        
        with col4:
            # Quality score with color coding
            quality_score = metrics['quality_score']
            if quality_score > 80:
                quality_color = "green"
                assessment = "🟢 Excellent"
            elif quality_score > 60:
                quality_color = "orange"
                assessment = "🟡 Good"
            elif quality_score > 40:
                quality_color = "orange"
                assessment = "🟠 Fair"
            else:
                quality_color = "red"
                assessment = "🔴 Poor"
            
            st.metric("Quality Score", f"{quality_score:.1f}%")
            st.write(f"**Assessment:** {assessment}")
    
    def display_ocr_results(self, ocr_results, technique_name):
        """Display OCR results for a specific technique."""
        if not ocr_results or not ocr_results.get('texts'):
            st.warning(f"❌ No text detected using {technique_name}")
            return
        
        texts = ocr_results['texts']
        engine = ocr_results.get('engine', 'Unknown')
        processing_time = ocr_results.get('time', 0)
        
        st.write(f"**Engine:** {engine} | **Processing Time:** {processing_time:.2f}s | **Texts Found:** {len(texts)}")
        
        # Display all texts with confidence
        for i, text_item in enumerate(texts):
            if isinstance(text_item, dict):
                text = text_item.get('text', '')
                confidence = text_item.get('confidence', 0.0)
                item_engine = text_item.get('engine', engine)
            else:
                text = str(text_item)
                confidence = 0.8
                item_engine = engine
            
            if not text.strip():
                continue
            
            # Determine confidence color
            if confidence >= 0.8:
                border_color = "#28a745"
                confidence_text = "🟢 High"
            elif confidence >= 0.6:
                border_color = "#ffc107" 
                confidence_text = "🟡 Medium"
            else:
                border_color = "#dc3545"
                confidence_text = "🔴 Low"
            
            # Display text card
            st.markdown(f"""
            <div style='
                border-left: 4px solid {border_color};
                background-color: transparent; /* Changed from #f8f9fa to transparent for dark mode compatibility */
                padding: 10px;
                margin: 5px 0;
                border-radius: 5px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            '>
                <div style='font-weight: bold; font-size: 14px; color: var(--text-color);'>📝 Text {i+1}</div>
                <div style='font-size: 16px; margin: 8px 0; color: var(--text-color);'><b>"{text}"</b></div>
                <div style='font-size: 12px; color: var(--text-color);'>
                    Confidence: <b>{confidence:.3f}</b> | {confidence_text} | Engine: {item_engine}
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        # Show statistics
        if texts:
            confidences = []
            for text_item in texts:
                if isinstance(text_item, dict):
                    confidences.append(text_item.get('confidence', 0.0))
                else:
                    confidences.append(0.8)
            
            if confidences:
                avg_confidence = np.mean(confidences)
                confidences_array = np.array(confidences)
                
                st.subheader("📈 Confidence Statistics")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Average Confidence", f"{avg_confidence:.3f}")
                with col2:
                    high_conf = (confidences_array >= 0.8).sum()
                    st.metric("High Confidence (≥0.8)", f"{high_conf}")
                with col3:
                    medium_low = (confidences_array < 0.8).sum()
                    st.metric("Medium/Low Confidence", f"{medium_low}")
    
    def main_interface(self):
        """Main Streamlit interface."""
        st.sidebar.header("⚙️ Analysis Settings")
        
        # File upload
        uploaded_file = st.sidebar.file_uploader(
            "Upload Medical Document",
            type=['jpg', 'jpeg', 'png', 'tiff', 'bmp'],
            help="Upload a medical document image for comprehensive analysis"
        )
        
        # Analysis options
        st.sidebar.subheader("🔧 Analysis Options")
        show_quality_metrics = st.sidebar.checkbox("Show Quality Metrics", True)
        show_preprocessing = st.sidebar.checkbox("Show Preprocessing Comparison", True)
        run_week1_analysis = st.sidebar.checkbox("Run Week 1 Analysis", True)
        run_week2_analysis = st.sidebar.checkbox("Run Week 2 Analysis", True)
        
        # OCR Engine selection
        st.sidebar.subheader("🎯 OCR Engine")
        selected_engine = st.sidebar.radio(
            "Select OCR Engine",
            ["Week 2 (Advanced)", "Week 1 (Basic)", "Auto Select"],
            index=0
        )
        
        if uploaded_file is not None:
            self.analyze_uploaded_image(
                uploaded_file, 
                show_quality_metrics, 
                show_preprocessing,
                run_week1_analysis,
                run_week2_analysis,
                selected_engine
            )
        else:
            self.show_demo_interface()
    
    def analyze_uploaded_image(self, uploaded_file, show_quality, show_preprocess, 
                             run_week1, run_week2, selected_engine):
        """Analyze the uploaded image."""
        # Read and process image
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        original_image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        if original_image is None:
            st.error("❌ Could not read the uploaded image")
            return
        
        # Display original image
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("📷 Uploaded Medical Document")
            st.image(original_image, channels="BGR", use_container_width=True)
        
        with col2:
            st.subheader("📋 Document Information")
            st.write(f"**File Name:** {uploaded_file.name}")
            st.write(f"**File Size:** {uploaded_file.size / 1024:.1f} KB")
            st.write(f"**Resolution:** {original_image.shape[1]} x {original_image.shape[0]}")
            st.write(f"**Color Channels:** {original_image.shape[2]}")
        
        # Quality Analysis
        if show_quality:
            st.markdown("---")
            with st.spinner("Analyzing image quality..."):
                metrics = self.analyze_image_quality(original_image)
                if metrics:
                    self.display_quality_metrics(metrics)
        
        # Preprocessing Comparison
        if show_preprocess and (run_week1 or run_week2):
            st.markdown("---")
            st.subheader("🔄 Preprocessing Techniques Comparison")
            
            with st.spinner("Applying preprocessing techniques..."):
                week1_techniques = self.apply_week1_preprocessing(original_image) if run_week1 else []
                week2_techniques = self.apply_week2_preprocessing(original_image) if run_week2 else []
                
                if week1_techniques or week2_techniques:
                    fig = self.create_preprocessing_comparison(original_image, week1_techniques, week2_techniques)
                    if fig:
                        st.pyplot(fig)
                        
                        # Download comparison image
                        buf = io.BytesIO()
                        fig.savefig(buf, format="png", dpi=150, bbox_inches='tight')
                        buf.seek(0)
                        
                        st.download_button(
                            label="📥 Download Preprocessing Comparison",
                            data=buf,
                            file_name="preprocessing_comparison.png",
                            mime="image/png"
                        )
                else:
                    st.info("No preprocessing techniques selected")
        
        # OCR Analysis Section
        st.markdown("---")
        st.subheader("🔍 OCR Text Extraction & Analysis")
        
        if st.button("🚀 Run Comprehensive OCR Analysis", type="primary"):
            with st.spinner("Performing comprehensive OCR analysis..."):
                # Determine engine type
                engine_type = 'week2'
                if selected_engine == "Week 1 (Basic)":
                    engine_type = 'week1'
                elif selected_engine == "Auto Select":
                    engine_type = 'week2' if self.week2_engine else 'week1'
                
                # Collect all techniques to process
                all_techniques = []
                if run_week1:
                    week1_techs = self.apply_week1_preprocessing(original_image)
                    all_techniques.extend(week1_techs)
                
                if run_week2:
                    week2_techs = self.apply_week2_preprocessing(original_image)
                    all_techniques.extend(week2_techs)
                
                if not all_techniques:
                    st.warning("No preprocessing techniques selected for OCR analysis")
                    return
                
                # Process each technique
                ocr_results = {}
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                for i, (tech_name, processed_img) in enumerate(all_techniques):
                    status_text.text(f"🔬 Processing {tech_name}...")
                    
                    result = self.run_ocr_analysis(processed_img, tech_name, engine_type)
                    ocr_results[tech_name] = result
                    
                    progress_bar.progress((i + 1) / len(all_techniques))
                
                status_text.text("✅ OCR Analysis Complete!")
                
                # Display results in tabs
                st.subheader("📄 OCR Results by Technique")
                
                # Create tabs for each technique
                tabs = st.tabs([f"**{tech}**" for tech in ocr_results.keys()])
                
                for i, (tech_name, result) in enumerate(ocr_results.items()):
                    with tabs[i]:
                        self.display_ocr_results(result, tech_name)
                
                # Performance Summary
                st.markdown("---")
                st.subheader("📊 Performance Summary")
                
                comparison_data = []
                for tech_name, result in ocr_results.items():
                    texts = result.get('texts', [])
                    avg_conf = 0.0
                    if texts:
                        confidences = [t.get('confidence', 0.0) if isinstance(t, dict) else 0.8 for t in texts]
                        avg_conf = np.mean(confidences) if confidences else 0.0
                    
                    comparison_data.append({
                        'Technique': tech_name,
                        'Texts Found': len(texts),
                        'Avg Confidence': round(avg_conf, 5), # Increased precision for Avg Confidence to match image
                        'Processing Time (s)': f"{result.get('time', 0):.2f}",
                        'Engine Used': result.get('engine', 'Unknown')
                    })
                
                if comparison_data:
                    df_comparison = pd.DataFrame(comparison_data)
                    
                    # Highlight best technique
                    def highlight_best(row):
                        # Find the technique with the max texts found
                        max_texts = df_comparison['Texts Found'].max()
                        
                        # Filter rows that have the max texts found
                        best_texts_df = df_comparison[df_comparison['Texts Found'] == max_texts]
                        
                        # Among those, find the one with the highest Avg Confidence
                        if not best_texts_df.empty:
                            best_avg_conf = best_texts_df['Avg Confidence'].max()
                            
                            if row['Texts Found'] == max_texts and row['Avg Confidence'] == best_avg_conf:
                                return ['background-color: #0d3d1f'] * len(row) # Darker green background for dark theme
                        return [''] * len(row)
                    
                    st.dataframe(
                        df_comparison.style.apply(highlight_best, axis=1),
                        use_container_width=True
                    )
                    
                    # Show best technique based on max texts found (tie-breaker: highest avg confidence)
                    best_texts_df = df_comparison[df_comparison['Texts Found'] == df_comparison['Texts Found'].max()]
                    best_idx = best_texts_df['Avg Confidence'].idxmax()
                    
                    if best_idx is not None and df_comparison.loc[best_idx, 'Texts Found'] > 0:
                        best_tech = df_comparison.loc[best_idx]
                        st.success(
                            f"🎯 **Best Performing Technique:** {best_tech['Technique']} "
                            f"(Found {best_tech['Texts Found']} texts with {best_tech['Avg Confidence']:.3f} avg confidence)"
                        )

    
    def show_demo_interface(self):
        """Show demo interface when no file is uploaded."""
        st.info("👆 Please upload a medical document image to begin analysis")
        
        st.markdown("---")
        st.subheader("🎯 How It Works")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            ### 📷 Upload Document
            - Medical reports
            - Prescriptions  
            - Lab reports
            - Insurance forms
            - Handwritten notes
            """)
            
        with col2:
            st.markdown("""
            ### 🔧 Automatic Analysis
            - Image quality assessment
            - Noise level detection
            - Multiple preprocessing
            - OCR text extraction
            """)
            
        with col3:
            st.markdown("""
            ### 📊 Results
            - Extracted text with confidence
            - Technique comparison
            - Performance metrics
            - Downloadable reports
            """)

def main():
    app = MedicalOCRAnalyzer()
    app.main_interface()

if __name__ == "__main__":
    main()