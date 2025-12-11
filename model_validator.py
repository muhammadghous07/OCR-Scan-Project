# model_validator.py
import pandas as pd
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score
import matplotlib.pyplot as plt

class ModelValidator:
    def __init__(self):
        print("🎯 MODEL PERFORMANCE VALIDATOR")
        print("=" * 50)
    
    def calculate_quality_metrics(self, df):
        """Calculate quality metrics for OCR results."""
        # Assuming confidence > 0.7 as "good" detection
        df['is_high_quality'] = df['confidence'] >= 0.7
        
        metrics = {
            'high_quality_rate': (df['is_high_quality'].sum() / len(df)) * 100,
            'avg_confidence': df['confidence'].mean(),
            'consistency_score': 100 - (df['confidence'].std() * 100),  # Lower std = more consistent
            'reliability_score': self.calculate_reliability(df)
        }
        
        return metrics
    
    def calculate_reliability(self, df):
        """Calculate overall reliability score."""
        # Weighted score based on confidence distribution
        weights = {
            'excellent': len(df[df['confidence'] >= 0.9]) * 1.0,
            'good': len(df[(df['confidence'] >= 0.7) & (df['confidence'] < 0.9)]) * 0.8,
            'fair': len(df[(df['confidence'] >= 0.5) & (df['confidence'] < 0.7)]) * 0.5,
            'poor': len(df[df['confidence'] < 0.5]) * 0.2
        }
        
        total_weight = sum(weights.values())
        max_possible = len(df) * 1.0  # All excellent
        reliability = (total_weight / max_possible) * 100
        
        return reliability
    
    def validate_techniques(self, df):
        """Compare performance across different techniques."""
        techniques = df['technique'].unique()
        technique_metrics = {}
        
        for tech in techniques:
            tech_data = df[df['technique'] == tech]
            metrics = self.calculate_quality_metrics(tech_data)
            technique_metrics[tech] = metrics
        
        return technique_metrics
    
    def generate_validation_report(self, df, output_file='model_validation_report.txt'):
        """Generate comprehensive validation report."""
        print("\n📋 GENERATING MODEL VALIDATION REPORT...")
        print("=" * 50)
        
        overall_metrics = self.calculate_quality_metrics(df)
        technique_metrics = self.validate_techniques(df)
        
        with open(output_file, 'w') as f:
            f.write("MODEL VALIDATION REPORT\n")
            f.write("=" * 30 + "\n\n")
            
            f.write("OVERALL PERFORMANCE:\n")
            f.write("-" * 20 + "\n")
            for metric, value in overall_metrics.items():
                f.write(f"{metric.replace('_', ' ').title()}: {value:.2f}\n")
            
            f.write("\nTECHNIQUE COMPARISON:\n")
            f.write("-" * 20 + "\n")
            for tech, metrics in technique_metrics.items():
                f.write(f"\n{tech.upper()}:\n")
                for metric, value in metrics.items():
                    f.write(f"  {metric.replace('_', ' ').title()}: {value:.2f}\n")
        
        # Print summary to console
        print("\n🎯 VALIDATION SUMMARY:")
        print(f"  • High Quality Rate: {overall_metrics['high_quality_rate']:.1f}%")
        print(f"  • Average Confidence: {overall_metrics['avg_confidence']:.3f}")
        print(f"  • Consistency Score: {overall_metrics['consistency_score']:.1f}%")
        print(f"  • Reliability Score: {overall_metrics['reliability_score']:.1f}%")
        
        # Best technique
        best_tech = max(technique_metrics.items(), key=lambda x: x[1]['reliability_score'])
        print(f"  • Recommended Technique: {best_tech[0]} ({best_tech[1]['reliability_score']:.1f}%)")
        
        print(f"\n✅ Full report saved to: {output_file}")

# Usage
if __name__ == "__main__":
    validator = ModelValidator()
    
    try:
        df = pd.read_csv('results/week2_detailed_texts.csv')
        validator.generate_validation_report(df)
    except FileNotFoundError:
        print("❌ Week 2 results not found")