# week_compare.py
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

class WeeklyComparator:
    def __init__(self):
        self.colors = ['#FF9999', '#66B2FF', '#99FF99', '#FFB366', '#FF99FF']
    
    def create_weekly_trend_chart(self):
        """Create weekly progress trend chart."""
        # Sample data - replace with actual data
        weeks = ['Week 1', 'Week 2', 'Week 3', 'Week 4']
        accuracy = [75, 82, 88, 92]
        speed = [2.5, 1.8, 1.2, 0.8]
        texts_processed = [500, 1200, 2500, 5000]
        
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
        
        # Accuracy trend
        ax1.plot(weeks, accuracy, marker='o', linewidth=3, markersize=8, color=self.colors[0])
        ax1.set_title('OCR Accuracy Trend', fontweight='bold', fontsize=14)
        ax1.set_ylabel('Accuracy (%)')
        ax1.grid(True, alpha=0.3)
        
        # Speed trend
        ax2.plot(weeks, speed, marker='s', linewidth=3, markersize=8, color=self.colors[1])
        ax2.set_title('Processing Speed Trend', fontweight='bold', fontsize=14)
        ax2.set_ylabel('Time per Image (seconds)')
        ax2.grid(True, alpha=0.3)
        
        # Volume trend
        ax3.bar(weeks, texts_processed, color=self.colors[2:], alpha=0.8, edgecolor='black')
        ax3.set_title('Texts Processed', fontweight='bold', fontsize=14)
        ax3.set_ylabel('Number of Texts')
        
        plt.tight_layout()
        plt.savefig('comparison/weekly_progress_trend.png', dpi=300, bbox_inches='tight')
        print("✅ Weekly progress chart saved")

if __name__ == "__main__":
    comparator = WeeklyComparator()
    comparator.create_weekly_trend_chart()