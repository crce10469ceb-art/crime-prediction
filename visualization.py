"""
Crime Data Visualization Module
Provides charts and graphs for crime analysis and hotspot mapping.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from datetime import datetime
import json

class CrimeVisualizer:
    """
    Visualization tools for crime prediction analysis.
    """
    
    def __init__(self, style='seaborn-v0_8-darkgrid'):
        plt.style.use('default')
        sns.set_palette("husl")
        self.colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6']
        
    def plot_crime_distribution(self, crime_data, save_path='crime_distribution.png'):
        """
        Plot distribution of crime types.
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Bar chart
        crime_counts = crime_data['crime_type'].value_counts()
        crime_counts.plot(kind='bar', ax=ax1, color=self.colors)
        ax1.set_title('Crime Type Distribution', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Crime Type')
        ax1.set_ylabel('Count')
        ax1.tick_params(axis='x', rotation=45)
        
        # Pie chart
        ax2.pie(crime_counts.values, labels=crime_counts.index, autopct='%1.1f%%',
                colors=self.colors, startangle=90)
        ax2.set_title('Crime Type Percentage', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Crime distribution plot saved to {save_path}")
        plt.close()
        
    def plot_hotspot_map(self, predictions, save_path='hotspot_map.png'):
        """
        Create a scatter plot showing crime hotspots.
        """
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Color mapping for risk levels
        risk_colors = {
            'HIGH': '#e74c3c',
            'MEDIUM': '#f39c12', 
            'LOW': '#2ecc71'
        }
        
        risk_markers = {
            'HIGH': 'X',
            'MEDIUM': 'o',
            'LOW': 's'
        }
        
        for pred in predictions:
            loc = pred['location']
            risk = pred['risk_level']
            ax.scatter(loc['longitude'], loc['latitude'], 
                      c=risk_colors.get(risk, '#3498db'),
                      marker=risk_markers.get(risk, 'o'),
                      s=200,
                      alpha=0.7,
                      edgecolors='black',
                      linewidth=1,
                      label=f"{pred['predicted_crime']} ({risk})")
            
            ax.annotate(f"{pred['predicted_crime']}", 
                       (loc['longitude'], loc['latitude']),
                       xytext=(5, 5), textcoords='offset points',
                       fontsize=8)
        
        ax.set_xlabel('Longitude', fontsize=12)
        ax.set_ylabel('Latitude', fontsize=12)
        ax.set_title('Crime Hotspot Prediction Map', fontsize=16, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Remove duplicate labels
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), loc='upper right')
        
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Hotspot map saved to {save_path}")
        plt.close()
        
    def plot_feature_importance(self, feature_importance, save_path='feature_importance.png'):
        """
        Plot feature importance from the model.
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        features = list(feature_importance.keys())
        importance = list(feature_importance.values())
        
        # Sort by importance
        sorted_indices = np.argsort(importance)
        features = [features[i] for i in sorted_indices]
        importance = [importance[i] for i in sorted_indices]
        
        colors = plt.cm.viridis(np.linspace(0, 1, len(features)))
        bars = ax.barh(features, importance, color=colors)
        
        ax.set_xlabel('Importance Score', fontsize=12)
        ax.set_title('Feature Importance in Crime Prediction', fontsize=14, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        
        # Add value labels
        for i, (bar, val) in enumerate(zip(bars, importance)):
            ax.text(val + 0.005, i, f'{val:.3f}', va='center', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Feature importance plot saved to {save_path}")
        plt.close()
        
    def plot_temporal_analysis(self, crime_data, save_path='temporal_analysis.png'):
        """
        Analyze crime patterns by time.
        """
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # Hourly distribution
        hourly_crimes = crime_data.groupby('hour')['crime_type'].count()
        ax1.plot(hourly_crimes.index, hourly_crimes.values, marker='o', linewidth=2, color='#e74c3c')
        ax1.set_title('Crimes by Hour of Day', fontweight='bold')
        ax1.set_xlabel('Hour')
        ax1.set_ylabel('Number of Crimes')
        ax1.grid(True, alpha=0.3)
        
        # Day of week distribution
        day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        daily_crimes = crime_data.groupby('day_of_week')['crime_type'].count()
        ax2.bar(range(7), [daily_crimes.get(i, 0) for i in range(7)], color='#3498db')
        ax2.set_title('Crimes by Day of Week', fontweight='bold')
        ax2.set_xlabel('Day')
        ax2.set_ylabel('Number of Crimes')
        ax2.set_xticks(range(7))
        ax2.set_xticklabels(day_names)
        
        # Monthly distribution
        monthly_crimes = crime_data.groupby('month')['crime_type'].count()
        ax3.bar(monthly_crimes.index, monthly_crimes.values, color='#2ecc71')
        ax3.set_title('Crimes by Month', fontweight='bold')
        ax3.set_xlabel('Month')
        ax3.set_ylabel('Number of Crimes')
        
        # Heatmap of hour vs day
        pivot = crime_data.pivot_table(values='crime_type', index='hour', 
                                      columns='day_of_week', aggfunc='count', fill_value=0)
        sns.heatmap(pivot, ax=ax4, cmap='YlOrRd', cbar_kws={'label': 'Crime Count'})
        ax4.set_title('Crime Heatmap: Hour vs Day', fontweight='bold')
        ax4.set_xlabel('Day of Week')
        ax4.set_ylabel('Hour')
        ax4.set_xticklabels(day_names)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Temporal analysis plot saved to {save_path}")
        plt.close()
        
    def plot_confidence_distribution(self, predictions, save_path='confidence_dist.png'):
        """
        Plot distribution of prediction confidence scores.
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        confidences = [p['confidence'] for p in predictions]
        crime_types = [p['predicted_crime'] for p in predictions]
        
        df_plot = pd.DataFrame({'Confidence': confidences, 'Crime Type': crime_types})
        
        for crime_type in df_plot['Crime Type'].unique():
            data = df_plot[df_plot['Crime Type'] == crime_type]['Confidence']
            ax.hist(data, alpha=0.6, label=crime_type, bins=20)
        
        ax.set_xlabel('Prediction Confidence', fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.set_title('Distribution of Prediction Confidence by Crime Type', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Confidence distribution plot saved to {save_path}")
        plt.close()


def generate_sample_visualizations():
    """
    Generate all visualizations with sample data.
    """
    from crime_predictor import CrimePredictionSystem
    
    print("=" * 60)
    print("GENERATING CRIME DATA VISUALIZATIONS")
    print("=" * 60)
    
    # Initialize and train
    cps = CrimePredictionSystem()
    df = cps.generate_sample_data(5000)
    cps.train(df)
    
    # Initialize visualizer
    viz = CrimeVisualizer()
    
    # Generate plots
    print("\n[1] Crime Distribution Plot...")
    viz.plot_crime_distribution(df)
    
    print("\n[2] Feature Importance Plot...")
    viz.plot_feature_importance(cps.get_feature_importance())
    
    print("\n[3] Temporal Analysis Plot...")
    viz.plot_temporal_analysis(df)
    
    print("\n[4] Hotspot Map...")
    locations = []
    for _ in range(50):
        locations.append({
            'latitude': np.random.uniform(40.7, 40.8),
            'longitude': np.random.uniform(-74.0, -73.9),
            'hour': np.random.randint(0, 24),
            'day_of_week': np.random.randint(0, 7),
            'population_density': np.random.uniform(1000, 50000),
            'unemployment_rate': np.random.uniform(2.0, 15.0),
            'avg_income': np.random.uniform(20000, 150000),
            'police_station_distance': np.random.uniform(0.1, 5.0),
            'street_light_density': np.random.uniform(5, 100)
        })
    
    predictions = cps.predict_hotspot(locations)
    viz.plot_hotspot_map(predictions)
    
    print("\n[5] Confidence Distribution Plot...")
    viz.plot_confidence_distribution(predictions)
    
    print("\n" + "=" * 60)
    print("ALL VISUALIZATIONS GENERATED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    generate_sample_visualizations()

