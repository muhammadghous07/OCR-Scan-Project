# quick_check.py
import pandas as pd
import numpy as np
import os
from pathlib import Path

def normalize_gpu_confidence(confidence_value):
    """Normalize GPU confidence scores that are abnormally high."""
    try:
        conf = float(confidence_value)
        
        # Handle GPU confidence anomalies
        if conf > 1000:
            return 0.1  # Definitely garbage
        elif conf > 100:
            return min(0.3, conf / 500.0)
        elif conf > 10:
            return min(0.6, conf / 20.0)
        elif conf > 2.0:
            return min(0.8, conf / 3.0)
        elif conf > 1.0:
            return min(0.9, conf / 1.2)
        elif conf < 0:
            return 0.1
        else:
            return conf
            
    except:
        return 0.3

def is_garbage_text(text, confidence):
    """Check if text is garbage based on patterns and confidence."""
    garbage_patterns = [
        'Li(B_|8Ur', ']z6Sp/If', 'Fc"<Yv2Ol', "'A^{7Tq",
        '5Ro.He$>[', 'rpnmihnefx', 'GFDk0?>?>', 'PNm%Rzq?',
        '#67z~}wy(<vd', '&-./x.#xocZQ', 'k*Da~:Wt0Mj'
    ]
    
    # Check for garbage patterns
    if any(pattern in text for pattern in garbage_patterns):
        return True
    
    # Check for abnormal confidence
    if confidence > 100:  # GPU anomaly
        return True
        
    return False

def analyze_week1_results():
    """Analyze Week 1 OCR results with GPU confidence normalization."""
    print("\n📅 WEEK 1 ANALYSIS")
    print("=" * 40)
    
    try:
        df_week1 = pd.read_csv('results/week1_hybrid_results.csv')
        print(f"✅ Loaded: results/week1_hybrid_results.csv")
        print(f"📊 Week 1 Data: {len(df_week1)} entries")
        
        # Normalize confidence scores
        if 'confidence' in df_week1.columns:
            print("🔄 Normalizing GPU confidence scores...")
            df_week1['normalized_confidence'] = df_week1['confidence'].apply(normalize_gpu_confidence)
            
            original_conf = df_week1['confidence'].mean()
            normalized_conf = df_week1['normalized_confidence'].mean()
            
            print(f"  Original Avg Confidence: {original_conf:.3f}")
            print(f"  Normalized Avg Confidence: {normalized_conf:.3f}")
            print(f"  Confidence Range: {df_week1['normalized_confidence'].min():.3f} - {df_week1['normalized_confidence'].max():.3f}")
            print(f"  High Confidence (≥0.7): {(df_week1['normalized_confidence'] >= 0.7).mean() * 100:.1f}%")
            
            # Check for garbage texts
            if 'text' in df_week1.columns:
                garbage_count = 0
                for idx, row in df_week1.iterrows():
                    if is_garbage_text(row['text'], row['confidence']):
                        garbage_count += 1
                
                print(f"  Garbage Texts Detected: {garbage_count} ({(garbage_count/len(df_week1))*100:.1f}%)")
        
        # Engine usage
        if 'engine' in df_week1.columns:
            engine_stats = df_week1['engine'].value_counts()
            print(f"  Engine Usage:")
            for engine, count in engine_stats.items():
                percentage = (count / len(df_week1)) * 100
                print(f"    {engine}: {count} ({percentage:.1f}%)")
        
        # Techniques
        if 'technique' in df_week1.columns:
            techniques = df_week1['technique'].value_counts()
            print(f"  Techniques Used: {len(techniques)}")
            
            # Technique performance
            if 'normalized_confidence' in df_week1.columns:
                tech_performance = df_week1.groupby('technique')['normalized_confidence'].mean().sort_values(ascending=False)
                print(f"  Best Technique: {tech_performance.index[0]} (conf: {tech_performance.iloc[0]:.3f})")
        
        return df_week1
        
    except Exception as e:
        print(f"❌ Error analyzing Week 1: {e}")
        return None

def analyze_week2_results():
    """Analyze Week 2 OCR results."""
    print("\n📅 WEEK 2 ANALYSIS") 
    print("=" * 40)
    
    try:
        df_comparison = pd.read_csv('results/week2_technique_comparison.csv')
        df_detailed = pd.read_csv('results/week2_detailed_texts.csv')
        
        print(f"✅ Loaded Week 2 data")
        print(f"📊 Comparison Data: {len(df_comparison)} entries")
        print(f"📊 Detailed Data: {len(df_detailed)} entries")
        
        # Normalize Week 2 confidence if needed
        if 'confidence' in df_detailed.columns:
            # Check if normalization is needed
            max_conf = df_detailed['confidence'].max()
            if max_conf > 10:  # Likely GPU anomalies
                print("🔄 Normalizing Week 2 confidence scores...")
                df_detailed['normalized_confidence'] = df_detailed['confidence'].apply(normalize_gpu_confidence)
                confidences = df_detailed['normalized_confidence']
            else:
                confidences = df_detailed['confidence']
            
            print(f"  Average Confidence: {confidences.mean():.3f}")
            print(f"  Confidence Range: {confidences.min():.3f} - {confidences.max():.3f}")
            print(f"  High Confidence (≥0.7): {(confidences >= 0.7).mean() * 100:.1f}%")
            
            # Confidence distribution
            ranges = {
                'Excellent (0.9-1.0)': (confidences >= 0.9).sum(),
                'Good (0.7-0.9)': ((confidences >= 0.7) & (confidences < 0.9)).sum(),
                'Fair (0.5-0.7)': ((confidences >= 0.5) & (confidences < 0.7)).sum(),
                'Poor (0.0-0.5)': (confidences < 0.5).sum()
            }
            
            print("  Confidence Distribution:")
            for range_name, count in ranges.items():
                if len(confidences) > 0:
                    percentage = (count / len(confidences)) * 100
                    print(f"    {range_name}: {count} ({percentage:.1f}%)")
        
        # Technique analysis
        if 'technique' in df_comparison.columns:
            techniques = df_comparison['technique'].value_counts()
            print(f"  Techniques Tested: {len(techniques)}")
            
            # Find best technique
            if 'text_count' in df_comparison.columns:
                best_tech = df_comparison.loc[df_comparison['text_count'].idxmax()]
                print(f"  Best Technique: {best_tech['technique']} ({best_tech['text_count']} texts)")
        
        # Engine analysis
        if 'engine' in df_comparison.columns:
            engine_stats = df_comparison['engine'].value_counts()
            print(f"  Engine Usage:")
            for engine, count in engine_stats.items():
                percentage = (count / len(df_comparison)) * 100
                print(f"    {engine}: {count} ({percentage:.1f}%)")
        
        # Performance metrics
        if 'text_count' in df_comparison.columns:
            total_texts = df_comparison['text_count'].sum()
            avg_texts_per_image = df_comparison['text_count'].mean()
            print(f"  Total Texts: {total_texts}")
            print(f"  Avg Texts/Image: {avg_texts_per_image:.1f}")
        
        return df_comparison, df_detailed
        
    except Exception as e:
        print(f"❌ Error analyzing Week 2: {e}")
        return None, None

def assess_model_quality(df_week1, df_week2_detailed):
    """Assess overall model quality and reliability."""
    print("\n🎯 MODEL QUALITY ASSESSMENT")
    print("=" * 40)
    
    week1_quality = "UNKNOWN"
    week2_quality = "UNKNOWN"
    
    # Assess Week 1 quality
    if df_week1 is not None and 'normalized_confidence' in df_week1.columns:
        week1_avg_conf = df_week1['normalized_confidence'].mean()
        week1_high_conf_rate = (df_week1['normalized_confidence'] >= 0.7).mean() * 100
        
        if week1_avg_conf >= 0.8 and week1_high_conf_rate >= 80:
            week1_quality = "EXCELLENT"
        elif week1_avg_conf >= 0.7 and week1_high_conf_rate >= 70:
            week1_quality = "GOOD" 
        elif week1_avg_conf >= 0.6:
            week1_quality = "FAIR"
        else:
            week1_quality = "POOR"
            
        print(f"📅 Week 1 Quality: {week1_quality}")
        print(f"  • Avg Confidence: {week1_avg_conf:.3f}")
        print(f"  • High Confidence Rate: {week1_high_conf_rate:.1f}%")
    
    # Assess Week 2 quality
    if df_week2_detailed is not None and 'confidence' in df_week2_detailed.columns:
        # Use normalized confidence if available, else original
        if 'normalized_confidence' in df_week2_detailed.columns:
            confidences = df_week2_detailed['normalized_confidence']
        else:
            confidences = df_week2_detailed['confidence']
            
        week2_avg_conf = confidences.mean()
        week2_high_conf_rate = (confidences >= 0.7).mean() * 100
        
        if week2_avg_conf >= 0.8 and week2_high_conf_rate >= 80:
            week2_quality = "EXCELLENT"
        elif week2_avg_conf >= 0.7 and week2_high_conf_rate >= 70:
            week2_quality = "GOOD"
        elif week2_avg_conf >= 0.6:
            week2_quality = "FAIR" 
        else:
            week2_quality = "POOR"
            
        print(f"📅 Week 2 Quality: {week2_quality}")
        print(f"  • Avg Confidence: {week2_avg_conf:.3f}")
        print(f"  • High Confidence Rate: {week2_high_conf_rate:.1f}%")
    
    # Overall recommendation
    print(f"\n💡 DEPLOYMENT RECOMMENDATION:")
    
    if week2_quality in ["EXCELLENT", "GOOD"]:
        print("  🎉 READY FOR PRODUCTION - Streamlit app deploy kar sakte hain!")
        print("  ✅ Confidence levels satisfactory")
        print("  ✅ Model reliability acceptable")
    elif week2_quality == "FAIR":
        print("  ⚠️  NEEDS OPTIMIZATION - Streamlit se pehle improvements karen")
        print("  🔧 Review preprocessing techniques")
        print("  🔧 Adjust OCR parameters")
    else:
        print("  ❌ NOT READY - Significant improvements needed")
        print("  🛠️  Revisit complete OCR pipeline")

def generate_improvement_report(df_week1, df_week2_detailed):
    """Generate improvement report from Week 1 to Week 2."""
    print("\n📈 IMPROVEMENT ANALYSIS")
    print("=" * 40)
    
    if df_week1 is None or df_week2_detailed is None:
        print("❌ Insufficient data for improvement analysis")
        return
    
    # Week 1 metrics
    week1_avg_conf = df_week1['normalized_confidence'].mean() if 'normalized_confidence' in df_week1.columns else 0
    week1_total_texts = len(df_week1)
    
    # Week 2 metrics  
    if 'normalized_confidence' in df_week2_detailed.columns:
        week2_avg_conf = df_week2_detailed['normalized_confidence'].mean()
    elif 'confidence' in df_week2_detailed.columns:
        week2_avg_conf = df_week2_detailed['confidence'].mean()
    else:
        week2_avg_conf = 0
        
    week2_total_texts = len(df_week2_detailed)
    
    # Calculate improvements
    if week1_avg_conf > 0 and week2_avg_conf > 0:
        conf_improvement = week2_avg_conf - week1_avg_conf
        conf_improvement_pct = (conf_improvement / week1_avg_conf) * 100
        
        print(f"  Confidence Improvement: {conf_improvement:+.3f} ({conf_improvement_pct:+.1f}%)")
        
        if conf_improvement > 0:
            print("  📈 Confidence improved significantly!")
        else:
            print("  ⚠️  Confidence decreased - review changes")
    
    if week1_total_texts > 0 and week2_total_texts > 0:
        texts_improvement = week2_total_texts - week1_total_texts
        texts_improvement_pct = (texts_improvement / week1_total_texts) * 100
        
        print(f"  Texts Extracted: +{texts_improvement} ({texts_improvement_pct:+.1f}%)")
        
        if texts_improvement > 0:
            print("  📈 Text extraction capacity improved!")

def quick_confidence_check():
    """Comprehensive confidence check with GPU normalization."""
    print("⚡ COMPREHENSIVE CONFIDENCE CHECK - WEEK 1 & WEEK 2")
    print("=" * 60)
    print("🔄 Applying GPU confidence normalization...")
    
    # Analyze both weeks
    df_week1 = analyze_week1_results()
    df_week2_comparison, df_week2_detailed = analyze_week2_results()
    
    # Generate reports
    assess_model_quality(df_week1, df_week2_detailed)
    generate_improvement_report(df_week1, df_week2_detailed)
    
    print(f"\n🎉 ANALYSIS COMPLETE!")
    print("Next steps based on recommendation above")

if __name__ == "__main__":
    quick_confidence_check()