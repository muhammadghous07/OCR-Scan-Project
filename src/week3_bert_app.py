import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import json
from collections import Counter
import re
import os

# Set page config
st.set_page_config(
    page_title="Medical NLP Analyzer - Week 3",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

class MedicalNLPDashboard:
    def __init__(self):
        self.entity_colors = {
            'Disease': '#FF6B6B',
            'Drug': '#4ECDC4', 
            'Procedure': '#45B7D1',
            'Symptom': '#96CEB4',
            'Anatomy': '#FFEAA7',
            'Person': '#DDA0DD',
            'Organization': '#98D8C8',
            'Measurement': '#F7DC6F',
            'Other': '#BB8FCE'
        }
    
    def load_enhanced_data(self):
        """Load enhanced BioBERT analysis results."""
        try:
            documents_df = pd.read_csv('results/enhanced_paddle_biobert_documents.csv')
            entity_stats_df = pd.read_csv('results/enhanced_paddle_biobert_entity_stats.csv')
            
            with open('results/enhanced_paddle_biobert_search_results.json', 'r') as f:
                search_results = json.load(f)
            
            st.success("✅ Enhanced BioBERT results loaded successfully!")
            return documents_df, entity_stats_df, search_results
        except Exception as e:
            st.error(f"❌ Could not load enhanced results: {e}")
            
            # Try to load original results as fallback
            try:
                documents_df = pd.read_csv('results/paddle_biobert_documents.csv')
                entity_stats_df = pd.read_csv('results/paddle_biobert_entity_stats.csv')
                st.info("📋 Loaded original results as fallback")
                return documents_df, entity_stats_df, {}
            except:
                return None, None, None
    
    def create_entity_pie_chart(self, entity_stats):
        """Create pie chart for entity distribution."""
        fig = px.pie(
            entity_stats,
            values='count',
            names='entity_type',
            title="Medical Entity Distribution (BioBERT)",
            color='entity_type',
            color_discrete_map=self.entity_colors
        )
        fig.update_traces(textposition='inside', textinfo='percent+label')
        fig.update_layout(showlegend=True, height=500)
        return fig
    
    def create_entity_bar_chart(self, entity_stats):
        """Create bar chart for entity distribution."""
        fig = px.bar(
            entity_stats.sort_values('count', ascending=False),
            x='entity_type',
            y='count',
            title="Entity Count by Type",
            color='entity_type',
            color_discrete_map=self.entity_colors
        )
        fig.update_layout(
            xaxis_title="Entity Type", 
            yaxis_title="Count",
            showlegend=False,
            height=500
        )
        return fig
    
    def create_medical_vs_non_medical_chart(self, documents_df):
        """Create chart showing medical vs non-medical entities."""
        total_medical = documents_df['medical_entities'].sum()
        total_entities = documents_df['total_entities'].sum()
        total_non_medical = total_entities - total_medical
        
        categories = ['Medical Entities', 'Non-Medical Entities']
        counts = [total_medical, total_non_medical]
        
        fig = px.pie(
            names=categories,
            values=counts,
            title="Medical vs Non-Medical Entities",
            color=categories,
            color_discrete_map={'Medical Entities': '#2E8B57', 'Non-Medical Entities': '#FF6347'}
        )
        fig.update_traces(textposition='inside', textinfo='percent+label')
        return fig
    
    def display_dashboard(self, documents_df, entity_stats_df):
        """Display main dashboard."""
        st.title("🏥 Medical NLP Analyzer - Week 3")
        st.markdown("### PaddleOCR + BioBERT Powered Medical Intelligence")
        st.markdown("---")
        
        # Key metrics
        total_docs = len(documents_df)
        total_entities = documents_df['total_entities'].sum()
        medical_entities = documents_df['medical_entities'].sum()
        avg_entities_per_doc = documents_df['total_entities'].mean()
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("📊 Total Reports", total_docs)
        with col2:
            st.metric("🏷️ Total Entities", f"{total_entities:,}")
        with col3:
            st.metric("🏥 Medical Entities", f"{medical_entities:,}")
        with col4:
            medical_percent = (medical_entities / total_entities * 100) if total_entities > 0 else 0
            st.metric("📈 Medical %", f"{medical_percent:.1f}%")
        
        st.markdown("---")
        
        # Entity distribution charts
        col1, col2 = st.columns(2)
        with col1:
            fig_pie = self.create_entity_pie_chart(entity_stats_df)
            st.plotly_chart(fig_pie, use_container_width=True)
        
        with col2:
            fig_bar = self.create_entity_bar_chart(entity_stats_df)
            st.plotly_chart(fig_bar, use_container_width=True)
        
        # Medical vs Non-Medical
        st.subheader("🔬 Medical Content Analysis")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            fig_medical = self.create_medical_vs_non_medical_chart(documents_df)
            st.plotly_chart(fig_medical, use_container_width=True)
        
        with col2:
            st.metric("📊 Avg Entities per Doc", f"{avg_entities_per_doc:.1f}")
            st.metric("📄 Docs with Medical Entities", 
                     len(documents_df[documents_df['medical_entities'] > 0]))
        
        with col3:
            max_entities = documents_df['total_entities'].max()
            max_medical = documents_df['medical_entities'].max()
            st.metric("📈 Max Entities in Doc", max_entities)
            st.metric("💊 Max Medical Entities", max_medical)
        
        # Top documents preview
        st.subheader("📋 Top Documents Overview")
        top_docs = documents_df.nlargest(5, 'total_entities')[['image_name', 'text_length', 'total_entities', 'medical_entities']]
        st.dataframe(top_docs, use_container_width=True)
    
    def display_semantic_search(self, documents_df, search_results):
        """Display semantic search interface."""
        st.header("🔍 Semantic Medical Search")
        st.markdown("Search through medical reports using AI-powered semantic understanding")
        
        # Search input
        col1, col2 = st.columns([3, 1])
        with col1:
            search_query = st.text_input(
                "Enter medical search query:",
                placeholder="e.g., diabetes medication, heart disease, blood test results...",
                key="search_input"
            )
        with col2:
            top_k = st.slider("Results to show", 1, 10, 5, key="search_slider")
        
        # Popular medical queries
        st.subheader("💡 Popular Medical Queries")
        popular_queries = [
            "diabetes insulin treatment",
            "heart disease blood pressure", 
            "fever cough infection",
            "cholesterol test report",
            "arthritis pain medication",
            "patient doctor consultation",
            "blood test results",
            "medical prescription drugs"
        ]
        
        # Create buttons for popular queries
        cols = st.columns(4)
        for i, query in enumerate(popular_queries):
            with cols[i % 4]:
                if st.button(f"🔍 {query}", use_container_width=True, key=f"btn_{i}"):
                    st.session_state.search_query = query
                    st.rerun()
        
        # Use session state for search query
        if 'search_query' in st.session_state:
            search_query = st.session_state.search_query
            st.text_input("Enter medical search query:", value=search_query, key="search_input_active")
        
        # Perform search
        if search_query:
            with st.spinner("🔬 Searching medical reports..."):
                results = self.enhanced_semantic_search(search_query, documents_df, top_k)
                
                if results:
                    st.success(f"🎯 Found {len(results)} relevant reports")
                    
                    for i, result in enumerate(results, 1):
                        with st.expander(f"📄 Report {i}: {result['image_name']} (Score: {result['score']:.3f})", 
                                       expanded=i == 1):
                            
                            col1, col2 = st.columns([3, 1])
                            
                            with col1:
                                st.write("**Report Content:**")
                                # Display text with better formatting
                                text_preview = result['document_text']
                                if len(text_preview) > 500:
                                    text_preview = text_preview[:500] + "..."
                                st.text_area("", text_preview, height=150, 
                                           label_visibility="collapsed", key=f"text_{i}")
                                
                                # Show entity breakdown
                                st.subheader("🏷️ Entity Breakdown")
                                entity_cols = st.columns(5)
                                entity_types = ['Disease', 'Drug', 'Procedure', 'Symptom', 'Measurement']
                                
                                for j, entity_type in enumerate(entity_types):
                                    count = result.get(f'{entity_type.lower()}_count', 0)
                                    color = self.entity_colors.get(entity_type, '#888888')
                                    with entity_cols[j]:
                                        st.markdown(
                                            f"<div style='text-align: center;'>"
                                            f"<div style='color: {color}; font-size: 24px;'>{count}</div>"
                                            f"<div style='font-size: 12px;'>{entity_type}</div>"
                                            f"</div>", 
                                            unsafe_allow_html=True
                                        )
                                
                                # Show common entities if any
                                if result['common_entities']:
                                    st.info(f"**Matching Entities:** {', '.join(result['common_entities'][:5])}")
                            
                            with col2:
                                st.metric("Relevance Score", f"{result['score']:.3f}")
                                st.metric("Entity Similarity", f"{result['entity_similarity']:.3f}")
                                st.metric("Text Similarity", f"{result['text_similarity']:.3f}")
                                st.metric("Total Entities", result['total_entity_count'])
                                st.metric("Medical Entities", result['medical_entity_count'])
                else:
                    st.warning("❌ No relevant reports found. Try a different search term.")
        
        # Show pre-computed search results
        if search_results and not search_query:
            st.subheader("📊 Pre-computed Search Results")
            for query, results in search_results.items():
                with st.expander(f"Query: '{query}' ({len(results)} results)"):
                    if results:
                        for i, result in enumerate(results):
                            st.write(f"**Result {i+1}:** {result['image_name']} (Score: {result['score']:.3f})")
                            if result['common_entities']:
                                st.info(f"Matching: {', '.join(result['common_entities'])}")
    
    def enhanced_semantic_search(self, query, documents_df, top_k=5):
        """Enhanced semantic search implementation."""
        query_lower = query.lower()
        results = []
        
        for _, doc in documents_df.iterrows():
            text = doc['text'].lower()
            
            # Calculate relevance score
            score = 0
            
            # Exact phrase matches
            if query_lower in text:
                score += 0.6
            
            # Individual word matches
            query_words = set(query_lower.split())
            text_words = set(text.split())
            word_overlap = len(query_words.intersection(text_words))
            score += word_overlap * 0.1
            
            # Medical entity boost
            medical_entity_ratio = doc['medical_entities'] / max(doc['total_entities'], 1)
            score += medical_entity_ratio * 0.3
            
            # Text length normalization
            length_factor = min(len(text) / 1000, 1.0)  # Prefer longer, more detailed texts
            score += length_factor * 0.1
            
            if score > 0.1:  # Threshold
                # Find common entities (simplified)
                common_entities = []
                for word in query_words:
                    if word in text and len(word) > 3:  # Only meaningful words
                        common_entities.append(word)
                
                results.append({
                    'image_name': doc['image_name'],
                    'document_text': doc['text'],
                    'score': min(score, 1.0),
                    'entity_similarity': word_overlap / max(len(query_words), 1),
                    'text_similarity': score,
                    'common_entities': common_entities[:5],
                    'total_entity_count': doc['total_entities'],
                    'medical_entity_count': doc['medical_entities'],
                    'disease_count': doc.get('disease_count', 0),
                    'drug_count': doc.get('drug_count', 0),
                    'procedure_count': doc.get('procedure_count', 0),
                    'symptom_count': doc.get('symptom_count', 0),
                    'measurement_count': doc.get('measurement_count', 0)
                })
        
        # Sort by score and return top_k
        results.sort(key=lambda x: x['score'], reverse=True)
        return results[:top_k]
    
    def display_entity_analytics(self, documents_df, entity_stats_df):
        """Display advanced entity analytics."""
        st.header("📈 Advanced Entity Analytics")
        
        # Entity correlation heatmap
        st.subheader("Entity Type Correlation Matrix")
        entity_columns = [col for col in documents_df.columns if col.endswith('_count') and col != 'total_entities']
        
        if len(entity_columns) > 1:
            correlation_data = documents_df[entity_columns].corr()
            
            # Create correlation heatmap
            fig = px.imshow(
                correlation_data,
                title="Entity Type Correlation Matrix",
                color_continuous_scale="RdBu",
                aspect="auto",
                text_auto=True
            )
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
        
        # Entity distribution across documents
        st.subheader("Entity Distribution Across Documents")
        
        # Prepare data for box plot
        box_data = []
        for entity_type in entity_stats_df['entity_type']:
            col_name = f"{entity_type.lower()}_count"
            if col_name in documents_df.columns:
                for count in documents_df[col_name]:
                    if count > 0:  # Only include documents with this entity type
                        box_data.append({
                            'entity_type': entity_type,
                            'count': count
                        })
        
        if box_data:
            box_df = pd.DataFrame(box_data)
            fig = px.box(
                box_df,
                x='entity_type',
                y='count',
                title="Entity Count Distribution by Type",
                color='entity_type',
                color_discrete_map=self.entity_colors
            )
            fig.update_layout(
                xaxis_title="Entity Type",
                yaxis_title="Count",
                showlegend=False,
                height=500
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Top entities analysis
        st.subheader("📊 Document Entity Statistics")
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Documents with Entities", len(documents_df[documents_df['total_entities'] > 0]))
            st.metric("Avg Medical Entities", f"{documents_df['medical_entities'].mean():.1f}")
        
        with col2:
            st.metric("Max Entities Single Doc", documents_df['total_entities'].max())
            st.metric("Documents Zero Entities", len(documents_df[documents_df['total_entities'] == 0]))
    
    def display_report_explorer(self, documents_df):
        """Display individual report explorer."""
        st.header("📄 Medical Report Explorer")
        
        # Report selector
        report_names = documents_df['image_name'].tolist()
        selected_report = st.selectbox("Select Medical Report:", report_names)
        
        if selected_report:
            report_data = documents_df[documents_df['image_name'] == selected_report].iloc[0]
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.subheader("📝 Report Content")
                # Display text with scroll
                st.text_area("", report_data['text'], height=400, label_visibility="collapsed")
            
            with col2:
                st.subheader("🏷️ Entity Analysis")
                
                # Entity counts
                entity_counts = {}
                total_entities = 0
                medical_entities = 0
                
                for col in documents_df.columns:
                    if col.endswith('_count') and col != 'total_entities':
                        entity_type = col.replace('_count', '').title()
                        count = report_data[col]
                        entity_counts[entity_type] = count
                        total_entities += count
                        if entity_type in ['Disease', 'Drug', 'Procedure', 'Symptom']:
                            medical_entities += count
                
                # Display entity summary with colors
                st.markdown("### Entity Breakdown")
                for entity_type, count in entity_counts.items():
                    if count > 0:
                        color = self.entity_colors.get(entity_type, '#888888')
                        st.markdown(
                            f"<div style='display: flex; justify-content: space-between; margin: 5px 0;'>"
                            f"<span style='color: {color}; font-weight: bold;'>● {entity_type}</span>"
                            f"<span>{count}</span>"
                            f"</div>", 
                            unsafe_allow_html=True
                        )
                
                # Metrics
                st.markdown("---")
                st.metric("📊 Total Entities", total_entities)
                st.metric("🏥 Medical Entities", medical_entities)
                st.metric("📏 Text Length", report_data['text_length'])
                
                # Medical entity percentage
                if total_entities > 0:
                    medical_percent = (medical_entities / total_entities) * 100
                    st.metric("📈 Medical Entity %", f"{medical_percent:.1f}%")
                
                # Entity density
                if report_data['text_length'] > 0:
                    entity_density = (total_entities / report_data['text_length']) * 100
                    st.metric("📝 Entity Density", f"{entity_density:.2f}%")

def main():
    """Main Streamlit application."""
    dashboard = MedicalNLPDashboard()
    
    # Sidebar navigation
    st.sidebar.title("🏥 Medical NLP Analyzer")
    st.sidebar.markdown("### Week 3 - Search Enrichment & NLP Integration")
    st.sidebar.markdown("---")
    
    app_mode = st.sidebar.selectbox(
        "Navigation",
        ["📊 Dashboard", "🔍 Semantic Search", "📈 Entity Analytics", "📄 Report Explorer"]
    )
    
    # Load data
    with st.spinner("Loading enhanced medical analytics data..."):
        documents_df, entity_stats_df, search_results = dashboard.load_enhanced_data()
    
    if documents_df is None:
        st.error("""
        ❌ Medical data not found!
        
        Please run the enhanced PaddleOCR + BioBERT processing script first:
        ```bash
        python src/week3_bert_execution.py
        ```
        
        This will process your medical report images and extract entities using BioBERT.
        """)
        return
    
    # Display selected view
    if app_mode == "📊 Dashboard":
        dashboard.display_dashboard(documents_df, entity_stats_df)
    elif app_mode == "🔍 Semantic Search":
        dashboard.display_semantic_search(documents_df, search_results)
    elif app_mode == "📈 Entity Analytics":
        dashboard.display_entity_analytics(documents_df, entity_stats_df)
    elif app_mode == "📄 Report Explorer":
        dashboard.display_report_explorer(documents_df)
    
    # Footer
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 System Info")
    st.sidebar.metric("Documents Processed", len(documents_df))
    st.sidebar.metric("Total Entities", f"{documents_df['total_entities'].sum():,}")
    st.sidebar.metric("Medical Entities", f"{documents_df['medical_entities'].sum():,}")
    
    st.markdown("---")
    st.markdown("🏥 **Medical NLP Analyzer - Week 3** | Powered by PaddleOCR + BioBERT")

if __name__ == "__main__":
    main()