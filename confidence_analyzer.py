# confidence_analyzer.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import os 

class ConfidenceAnalyzer:
    def __init__(self):
        print("🔍 MODEL CONFIDENCE ANALYZER")
        print("=" * 50)
        
    def analyze_confidence_distribution(self, results_file):
        """Analyze confidence score distribution."""
        df = pd.read_csv(results_file)
        
        print("📊 CONFIDENCE ANALYSIS REPORT")
        print("=" * 40)
        
        # Basic statistics
        confidences = df['confidence']
        print(f"Total Texts: {len(df)}")
        print(f"Average Confidence: {confidences.mean():.3f}")
        print(f"Median Confidence: {confidences.median():.3f}")
        print(f"Standard Deviation: {confidences.std():.3f}")
        print(f"Minimum Confidence: {confidences.min():.3f}")
        print(f"Maximum Confidence: {confidences.max():.3f}")
        
        # Confidence ranges
        ranges = {
            'Excellent (0.9-1.0)': len(confidences[confidences >= 0.9]),
            'Good (0.7-0.9)': len(confidences[(confidences >= 0.7) & (confidences < 0.9)]),
            'Fair (0.5-0.7)': len(confidences[(confidences >= 0.5) & (confidences < 0.7)]),
            'Poor (0.0-0.5)': len(confidences[confidences < 0.5])
        }
        
        print("\n🎯 CONFIDENCE DISTRIBUTION:")
        for range_name, count in ranges.items():
            percentage = (count / len(confidences)) * 100
            print(f"  {range_name}: {count} texts ({percentage:.1f}%)")
        
        return confidences, ranges
    
    def create_confidence_visualizations(self, df, output_dir='confidence_analysis'):
        """Create comprehensive confidence visualizations."""
        os.makedirs(output_dir, exist_ok=True)
        
        plt.figure(figsize=(15, 10))
        
        # Plot 1: Confidence Distribution Histogram
        plt.subplot(2, 2, 1)
        plt.hist(df['confidence'], bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        plt.axvline(df['confidence'].mean(), color='red', linestyle='--', label=f'Mean: {df["confidence"].mean():.3f}')
        plt.axvline(0.7, color='orange', linestyle='--', label='Threshold: 0.7')
        plt.xlabel('Confidence Score')
        plt.ylabel('Frequency')
        plt.title('Confidence Score Distribution')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot 2: Confidence by Technique
        plt.subplot(2, 2, 2)
        technique_conf = df.groupby('technique')['confidence'].mean().sort_values(ascending=False)
        bars = plt.bar(technique_conf.index, technique_conf.values, color='lightgreen', alpha=0.7, edgecolor='black')
        plt.title('Average Confidence by Technique')
        plt.xticks(rotation=45)
        plt.ylabel('Average Confidence')
        
        # Add value labels on bars
        for bar, value in zip(bars, technique_conf.values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # Plot 3: Confidence by Engine
        plt.subplot(2, 2, 3)
        engine_conf = df.groupby('engine')['confidence'].mean()
        plt.pie(engine_conf.values, labels=engine_conf.index, autopct='%1.1f%%', 
                colors=['lightcoral', 'lightblue'], startangle=90)
        plt.title('Confidence Distribution by Engine')
        
        # Plot 4: Cumulative Confidence
        plt.subplot(2, 2, 4)
        sorted_conf = np.sort(df['confidence'])
        cumulative = np.cumsum(sorted_conf) / np.sum(sorted_conf)
        plt.plot(sorted_conf, cumulative, linewidth=2, color='purple')
        plt.axhline(0.9, color='red', linestyle='--', alpha=0.7, label='90% of total confidence')
        plt.xlabel('Confidence Score')
        plt.ylabel('Cumulative Proportion')
        plt.title('Cumulative Confidence Distribution')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/confidence_analysis.png', dpi=300, bbox_inches='tight')
        print(f"✅ Confidence visualizations saved to {output_dir}/")
        
        # Save detailed report
        self.generate_confidence_report(df, output_dir)
    
    def generate_confidence_report(self, df, output_dir):
        """Generate detailed confidence analysis report."""
        report = {
            'summary': {
                'total_texts': len(df),
                'mean_confidence': float(df['confidence'].mean()),
                'median_confidence': float(df['confidence'].median()),
                'std_confidence': float(df['confidence'].std())
            },
            'by_technique': df.groupby('technique')['confidence'].agg(['mean', 'std', 'count']).to_dict(),
            'by_engine': df.groupby('engine')['confidence'].agg(['mean', 'std', 'count']).to_dict(),
            'confidence_ranges': {
                'excellent_0.9_1.0': len(df[df['confidence'] >= 0.9]),
                'good_0.7_0.9': len(df[(df['confidence'] >= 0.7) & (df['confidence'] < 0.9)]),
                'fair_0.5_0.7': len(df[(df['confidence'] >= 0.5) & (df['confidence'] < 0.7)]),
                'poor_0.0_0.5': len(df[df['confidence'] < 0.5])
            }
        }
        
        with open(f'{output_dir}/confidence_report.json', 'w') as f:
            json.dump(report, f, indent=2)
        
        print("✅ Detailed confidence report saved")
        
        # Print key findings
        print("\n🔑 KEY FINDINGS:")
        best_technique = df.groupby('technique')['confidence'].mean().idxmax()
        best_engine = df.groupby('engine')['confidence'].mean().idxmax()
        high_confidence_rate = (len(df[df['confidence'] >= 0.7]) / len(df)) * 100
        
        print(f"  • Best Performing Technique: {best_technique}")
        print(f"  • Best Performing Engine: {best_engine}")
        print(f"  • High Confidence (≥0.7) Rate: {high_confidence_rate:.1f}%")
        print(f"  • Reliability Score: {(len(df[df['confidence'] >= 0.5]) / len(df)) * 100:.1f}%")

# Usage
if __name__ == "__main__":
    analyzer = ConfidenceAnalyzer()
    
    # Analyze Week 2 results
    try:
        df = pd.read_csv('results/week2_detailed_texts.csv')
        confidences, ranges = analyzer.analyze_confidence_distribution('results/week2_detailed_texts.csv')
        analyzer.create_confidence_visualizations(df)
    except FileNotFoundError:
        print("❌ Week 2 results not found. Please run Week 2 processing first.")