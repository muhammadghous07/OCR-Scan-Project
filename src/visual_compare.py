# visual_comparison.py
import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

class VisualComparison:
    def __init__(self):
        print("📊 OCR VISUAL COMPARISON DASHBOARD")
        print("=" * 50)
        os.makedirs('comparison/visualizations', exist_ok=True)
        
        # Set style for better visuals
        plt.style.use('seaborn-v0_8')
        self.colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD']
    
    def load_week1_data(self):
        """Load Week 1 results."""
        try:
            week1_file = 'results/week1_hybrid_results.csv'
            if os.path.exists(week1_file):
                df_week1 = pd.read_csv(week1_file)
                print(f"✅ Loaded Week 1 data: {len(df_week1)} entries")
                return df_week1
            else:
                print("⚠️  Week 1 data not found, generating sample data...")
                return self.generate_sample_week1_data()
        except Exception as e:
            print(f"❌ Error loading Week 1 data: {e}")
            return self.generate_sample_week1_data()
    
    def load_week2_data(self):
        """Load Week 2 results."""
        try:
            comparison_file = 'results/week2_technique_comparison.csv'
            detailed_file = 'results/week2_detailed_texts.csv'
            
            if os.path.exists(comparison_file):
                df_comparison = pd.read_csv(comparison_file)
                df_detailed = pd.read_csv(detailed_file) if os.path.exists(detailed_file) else None
                print(f"✅ Loaded Week 2 data: {len(df_comparison)} technique comparisons")
                return df_comparison, df_detailed
            else:
                print("⚠️  Week 2 data not found, generating sample data...")
                return self.generate_sample_week2_data()
        except Exception as e:
            print(f"❌ Error loading Week 2 data: {e}")
            return self.generate_sample_week2_data()
    
    def generate_sample_week1_data(self):
        """Generate sample Week 1 data for testing."""
        images = ['image_1.jpg', 'image_2.jpg', 'image_3.jpg', 'image_4.jpg', 'image_5.jpg']
        techniques = ['original', 'clahe', 'threshold']
        engines = ['GPU', 'CPU']
        
        data = []
        for img in images:
            for tech in techniques:
                for engine in engines:
                    data.append({
                        'image': img,
                        'technique': tech,
                        'engine': engine,
                        'text': f'Sample text from {tech}',
                        'confidence': np.random.uniform(0.6, 0.95)
                    })
        
        return pd.DataFrame(data)
    
    def generate_sample_week2_data(self):
        """Generate sample Week 2 data for testing."""
        images = [f'medical_report_{i}.jpg' for i in range(1, 11)]
        techniques = ['original', 'clahe_2.0', 'clahe_3.0', 'denoised', 'otsu', 'adaptive']
        
        comparison_data = []
        detailed_data = []
        
        for img in images:
            for tech in techniques:
                text_count = np.random.randint(5, 25)
                processing_time = np.random.uniform(0.5, 3.0)
                engine = np.random.choice(['GPU', 'CPU'], p=[0.7, 0.3])
                
                comparison_data.append({
                    'image': img,
                    'technique': tech,
                    'engine': engine,
                    'text_count': text_count,
                    'processing_time': processing_time,
                    'avg_confidence': np.random.uniform(0.7, 0.95)
                })
                
                for i in range(text_count):
                    detailed_data.append({
                        'image': img,
                        'technique': tech,
                        'engine': engine,
                        'text': f'Medical text sample {i} from {tech}',
                        'confidence': np.random.uniform(0.6, 0.98)
                    })
        
        return pd.DataFrame(comparison_data), pd.DataFrame(detailed_data)
    
    def create_week1_visualizations(self, df_week1):
        """Create Week 1 visualizations."""
        print("\n🎨 Creating Week 1 Visualizations...")
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('WEEK 1: BASIC OCR PERFORMANCE ANALYSIS', fontsize=16, fontweight='bold')
        
        # Plot 1: Confidence Distribution
        axes[0, 0].hist(df_week1['confidence'], bins=20, color=self.colors[0], alpha=0.7, edgecolor='black')
        axes[0, 0].set_title('Confidence Score Distribution', fontweight='bold')
        axes[0, 0].set_xlabel('Confidence')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Engine Usage
        engine_counts = df_week1['engine'].value_counts()
        axes[0, 1].pie(engine_counts.values, labels=engine_counts.index, autopct='%1.1f%%', 
                      colors=self.colors[:2], startangle=90)
        axes[0, 1].set_title('Engine Usage Distribution', fontweight='bold')
        
        # Plot 3: Technique Performance
        tech_performance = df_week1.groupby('technique')['confidence'].mean().sort_values(ascending=False)
        bars = axes[0, 2].bar(tech_performance.index, tech_performance.values, 
                             color=self.colors[2], alpha=0.7, edgecolor='black')
        axes[0, 2].set_title('Average Confidence by Technique', fontweight='bold')
        axes[0, 2].set_ylabel('Average Confidence')
        axes[0, 2].tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, value in zip(bars, tech_performance.values):
            axes[0, 2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                           f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # Plot 4: Text Length Analysis
        df_week1['text_length'] = df_week1['text'].str.len()
        text_length_stats = df_week1.groupby('technique')['text_length'].mean()
        axes[1, 0].bar(text_length_stats.index, text_length_stats.values, 
                      color=self.colors[3], alpha=0.7, edgecolor='black')
        axes[1, 0].set_title('Average Text Length by Technique', fontweight='bold')
        axes[1, 0].set_ylabel('Average Text Length')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Plot 5: Engine vs Technique Heatmap
        engine_tech_matrix = pd.crosstab(df_week1['engine'], df_week1['technique'])
        sns.heatmap(engine_tech_matrix, annot=True, fmt='d', cmap='YlOrRd', ax=axes[1, 1])
        axes[1, 1].set_title('Engine-Technique Distribution', fontweight='bold')
        
        # Plot 6: Cumulative Performance
        cumulative_data = df_week1.groupby(['engine', 'technique']).size().unstack(fill_value=0)
        cumulative_data.plot(kind='bar', ax=axes[1, 2], color=self.colors[:len(cumulative_data.columns)])
        axes[1, 2].set_title('Cumulative Performance Analysis', fontweight='bold')
        axes[1, 2].set_ylabel('Number of Texts')
        axes[1, 2].tick_params(axis='x', rotation=45)
        axes[1, 2].legend(title='Technique')
        
        plt.tight_layout()
        plt.savefig('comparison/visualizations/week1_performance_dashboard.png', dpi=300, bbox_inches='tight')
        plt.savefig('results/week1_visualization.png', dpi=300, bbox_inches='tight')
        print("✅ Week 1 visualizations saved")
        
        # Create interactive Plotly chart for Week 1
        self.create_interactive_week1_chart(df_week1)
    
    def create_week2_visualizations(self, df_comparison, df_detailed):
        """Create Week 2 visualizations."""
        print("\n🎨 Creating Week 2 Visualizations...")
        
        fig, axes = plt.subplots(3, 2, figsize=(20, 18))
        fig.suptitle('WEEK 2: ADVANCED TECHNIQUE COMPARISON', fontsize=18, fontweight='bold')
        
        # Plot 1: Text Count by Technique
        tech_text_counts = df_comparison.groupby('technique')['text_count'].mean().sort_values(ascending=False)
        bars1 = axes[0, 0].bar(tech_text_counts.index, tech_text_counts.values, 
                              color=self.colors, alpha=0.8, edgecolor='black')
        axes[0, 0].set_title('Average Text Count by Technique', fontweight='bold', fontsize=14)
        axes[0, 0].set_ylabel('Average Text Count')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar, value in zip(bars1, tech_text_counts.values):
            axes[0, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                           f'{value:.1f}', ha='center', va='bottom', fontweight='bold', fontsize=10)
        
        # Plot 2: Processing Time Comparison
        tech_times = df_comparison.groupby('technique')['processing_time'].mean().sort_values(ascending=False)
        bars2 = axes[0, 1].bar(tech_times.index, tech_times.values, 
                              color='lightcoral', alpha=0.8, edgecolor='black')
        axes[0, 1].set_title('Average Processing Time by Technique', fontweight='bold', fontsize=14)
        axes[0, 1].set_ylabel('Time (seconds)')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        for bar, value in zip(bars2, tech_times.values):
            axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                           f'{value:.2f}s', ha='center', va='bottom', fontweight='bold', fontsize=10)
        
        # Plot 3: Confidence by Technique and Engine
        if 'avg_confidence' in df_comparison.columns:
            confidence_heatmap = df_comparison.pivot_table(values='avg_confidence', 
                                                         index='engine', 
                                                         columns='technique', 
                                                         aggfunc='mean')
            sns.heatmap(confidence_heatmap, annot=True, fmt='.3f', cmap='RdYlGn', 
                       ax=axes[1, 0], cbar_kws={'label': 'Confidence'})
            axes[1, 0].set_title('Confidence Heatmap (Engine vs Technique)', fontweight='bold', fontsize=14)
        
        # Plot 4: Success Rate Analysis
        success_rates = []
        for tech in df_comparison['technique'].unique():
            tech_data = df_comparison[df_comparison['technique'] == tech]
            success_rate = (tech_data['text_count'] > 0).mean() * 100
            success_rates.append(success_rate)
        
        bars4 = axes[1, 1].bar(df_comparison['technique'].unique(), success_rates,
                              color='lightgreen', alpha=0.8, edgecolor='black')
        axes[1, 1].set_title('Success Rate by Technique (%)', fontweight='bold', fontsize=14)
        axes[1, 1].set_ylabel('Success Rate (%)')
        axes[1, 1].tick_params(axis='x', rotation=45)
        axes[1, 1].set_ylim(0, 100)
        
        for bar, value in zip(bars4, success_rates):
            axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                           f'{value:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=10)
        
        # Plot 5: Engine Performance Comparison
        engine_performance = df_comparison.groupby('engine').agg({
            'text_count': 'mean',
            'processing_time': 'mean',
            'avg_confidence': 'mean'
        }).reset_index()
        
        x = np.arange(len(engine_performance))
        width = 0.25
        
        axes[2, 0].bar(x - width, engine_performance['text_count'], width, label='Text Count', color=self.colors[0])
        axes[2, 0].bar(x, engine_performance['processing_time'], width, label='Time (s)', color=self.colors[1])
        axes[2, 0].bar(x + width, engine_performance['avg_confidence'], width, label='Confidence', color=self.colors[2])
        
        axes[2, 0].set_title('Engine Performance Comparison', fontweight='bold', fontsize=14)
        axes[2, 0].set_xticks(x)
        axes[2, 0].set_xticklabels(engine_performance['engine'])
        axes[2, 0].legend()
        axes[2, 0].grid(True, alpha=0.3)
        
        # Plot 6: Detailed Text Analysis
        if df_detailed is not None and not df_detailed.empty:
            detailed_conf_stats = df_detailed.groupby(['technique', 'engine'])['confidence'].mean().unstack()
            detailed_conf_stats.plot(kind='bar', ax=axes[2, 1], color=['#FF6B6B', '#4ECDC4'])
            axes[2, 1].set_title('Detailed Confidence by Technique & Engine', fontweight='bold', fontsize=14)
            axes[2, 1].set_ylabel('Average Confidence')
            axes[2, 1].tick_params(axis='x', rotation=45)
            axes[2, 1].legend(title='Engine')
        
        plt.tight_layout()
        plt.savefig('comparison/visualizations/week2_technique_comparison.png', dpi=300, bbox_inches='tight')
        plt.savefig('results/week2_visualization.png', dpi=300, bbox_inches='tight')
        print("✅ Week 2 visualizations saved")
        
        # Create interactive Plotly chart for Week 2
        self.create_interactive_week2_chart(df_comparison, df_detailed)
    
    def create_interactive_week1_chart(self, df_week1):
        """Create interactive Plotly chart for Week 1."""
        print("📈 Creating interactive Week 1 chart...")
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Confidence Distribution', 'Engine Usage', 
                          'Technique Performance', 'Text Length Analysis'),
            specs=[[{"type": "histogram"}, {"type": "pie"}],
                   [{"type": "bar"}, {"type": "bar"}]]
        )
        
        # Histogram for confidence
        fig.add_trace(go.Histogram(x=df_week1['confidence'], name='Confidence', 
                                 marker_color=self.colors[0]), row=1, col=1)
        
        # Pie chart for engine usage
        engine_counts = df_week1['engine'].value_counts()
        fig.add_trace(go.Pie(labels=engine_counts.index, values=engine_counts.values,
                           name='Engine Usage', marker_colors=self.colors[1:3]), row=1, col=2)
        
        # Bar chart for technique performance
        tech_performance = df_week1.groupby('technique')['confidence'].mean().sort_values(ascending=False)
        fig.add_trace(go.Bar(x=tech_performance.index, y=tech_performance.values,
                           name='Technique Performance', marker_color=self.colors[3]), row=2, col=1)
        
        # Bar chart for text length
        df_week1['text_length'] = df_week1['text'].str.len()
        text_length_stats = df_week1.groupby('technique')['text_length'].mean()
        fig.add_trace(go.Bar(x=text_length_stats.index, y=text_length_stats.values,
                           name='Text Length', marker_color=self.colors[4]), row=2, col=2)
        
        fig.update_layout(height=800, title_text="WEEK 1: INTERACTIVE OCR DASHBOARD", showlegend=False)
        fig.write_html('comparison/visualizations/week1_interactive_dashboard.html')
        print("✅ Interactive Week 1 dashboard saved")
    
    def create_interactive_week2_chart(self, df_comparison, df_detailed):
        """Create interactive Plotly chart for Week 2."""
        print("📈 Creating interactive Week 2 chart...")
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Text Count by Technique', 'Processing Time Comparison',
                          'Engine Performance', 'Success Rate Analysis'),
            specs=[[{"type": "bar"}, {"type": "bar"}],
                   [{"type": "bar"}, {"type": "bar"}]]
        )
        
        # Text count by technique
        tech_text_counts = df_comparison.groupby('technique')['text_count'].mean().sort_values(ascending=False)
        fig.add_trace(go.Bar(x=tech_text_counts.index, y=tech_text_counts.values,
                           name='Text Count', marker_color=self.colors[0]), row=1, col=1)
        
        # Processing time comparison
        tech_times = df_comparison.groupby('technique')['processing_time'].mean().sort_values(ascending=True)
        fig.add_trace(go.Bar(x=tech_times.index, y=tech_times.values,
                           name='Processing Time', marker_color=self.colors[1]), row=1, col=2)
        
        # Engine performance
        engine_stats = df_comparison.groupby('engine').agg({
            'text_count': 'mean',
            'processing_time': 'mean'
        }).reset_index()
        
        fig.add_trace(go.Bar(x=engine_stats['engine'], y=engine_stats['text_count'],
                           name='Avg Text Count', marker_color=self.colors[2]), row=2, col=1)
        
        fig.add_trace(go.Bar(x=engine_stats['engine'], y=engine_stats['processing_time'],
                           name='Avg Time', marker_color=self.colors[3], yaxis='y2'), row=2, col=1)
        
        # Success rate analysis
        success_rates = []
        for tech in df_comparison['technique'].unique():
            tech_data = df_comparison[df_comparison['technique'] == tech]
            success_rate = (tech_data['text_count'] > 0).mean() * 100
            success_rates.append(success_rate)
        
        fig.add_trace(go.Bar(x=df_comparison['technique'].unique(), y=success_rates,
                           name='Success Rate', marker_color=self.colors[4]), row=2, col=2)
        
        fig.update_layout(height=800, title_text="WEEK 2: INTERACTIVE TECHNIQUE COMPARISON", showlegend=True)
        fig.update_yaxes(title_text="Success Rate (%)", row=2, col=2)
        fig.write_html('comparison/visualizations/week2_interactive_dashboard.html')
        print("✅ Interactive Week 2 dashboard saved")
    
    def create_comparison_report(self, df_week1, df_comparison):
        """Create comprehensive comparison report."""
        print("\n📋 GENERATING COMPREHENSIVE COMPARISON REPORT...")
        
        report_data = []
        
        # Week 1 Statistics
        week1_stats = {
            'Period': 'Week 1',
            'Total_Texts': len(df_week1),
            'Avg_Confidence': df_week1['confidence'].mean(),
            'GPU_Usage': (df_week1['engine'] == 'GPU').mean() * 100,
            'CPU_Usage': (df_week1['engine'] == 'CPU').mean() * 100,
            'Top_Technique': df_week1.groupby('technique')['confidence'].mean().idxmax()
        }
        report_data.append(week1_stats)
        
        # Week 2 Statistics
        week2_stats = {
            'Period': 'Week 2',
            'Total_Texts': df_comparison['text_count'].sum(),
            'Avg_Confidence': df_comparison['avg_confidence'].mean(),
            'GPU_Usage': (df_comparison['engine'] == 'GPU').mean() * 100,
            'CPU_Usage': (df_comparison['engine'] == 'CPU').mean() * 100,
            'Top_Technique': df_comparison.groupby('technique')['text_count'].mean().idxmax()
        }
        report_data.append(week2_stats)
        
        # Create comparison DataFrame
        report_df = pd.DataFrame(report_data)
        report_df.to_csv('comparison/weekly_comparison_report.csv', index=False)
        
        # Print report
        print("\n" + "="*60)
        print("📊 WEEKLY COMPARISON REPORT")
        print("="*60)
        for _, row in report_df.iterrows():
            print(f"\n{row['Period']}:")
            print(f"  Total Texts: {row['Total_Texts']}")
            print(f"  Average Confidence: {row['Avg_Confidence']:.3f}")
            print(f"  GPU Usage: {row['GPU_Usage']:.1f}%")
            print(f"  CPU Usage: {row['CPU_Usage']:.1f}%")
            print(f"  Best Technique: {row['Top_Technique']}")
        
        print("\n" + "="*60)
        print("✅ Comparison report saved: comparison/weekly_comparison_report.csv")
    
    def run_complete_analysis(self):
        """Run complete visual analysis for both weeks."""
        print("🚀 STARTING COMPLETE VISUAL ANALYSIS")
        
        # Load data
        df_week1 = self.load_week1_data()
        df_comparison, df_detailed = self.load_week2_data()
        
        # Create visualizations
        self.create_week1_visualizations(df_week1)
        self.create_week2_visualizations(df_comparison, df_detailed)
        
        # Create comparison report
        self.create_comparison_report(df_week1, df_comparison)
        
        print("\n🎉 VISUAL ANALYSIS COMPLETE!")
        print("📁 Output Files:")
        print("   - comparison/visualizations/week1_performance_dashboard.png")
        print("   - comparison/visualizations/week2_technique_comparison.png")
        print("   - comparison/visualizations/week1_interactive_dashboard.html")
        print("   - comparison/visualizations/week2_interactive_dashboard.html")
        print("   - comparison/weekly_comparison_report.csv")

# Run the visual comparison
if __name__ == "__main__":
    visualizer = VisualComparison()
    visualizer.run_complete_analysis()