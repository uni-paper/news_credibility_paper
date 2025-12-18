import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from collections import Counter

# Read the CSV file
df = pd.read_csv('APIs/evaluation/medienkompass/data/combined_data/medienkompass_evaluation_all_models.csv')

# English labels for axes
bias_labels = ['Extreme left', 'Left-wing mission', 'Tending left', 
               'Minimal bias', 'Tending right', 'Right-wing mission', 'Extreme right']
quality_labels = ['Sensationalist/Clickbait', 'Basic Information', 
                  'Meets high standards', 'Analytical', 'Complex']

# Define models and their column prefixes
models = {
    'GPT': 'GPT_oss',
    'Llama': 'Llama',
    'Mistral': 'Mistral'
}

# Function to parse the labels_numerical columns and calculate average
def calculate_average_from_labels(row, columns, min_val, max_val):
    """Calculate average from labels_numerical columns, excluding zeros and null values"""
    all_values = []
    
    for col in columns:
        if col in row.index and pd.notna(row[col]):
            # Parse the string of comma-separated values
            values_str = str(row[col])
            try:
                values = [int(x) for x in values_str.split(',') if x.strip()]
                # Filter out zeros and values outside valid range
                values = [v for v in values if v != 0 and min_val <= v <= max_val]
                all_values.extend(values)
            except:
                continue
    
    if not all_values:
        return np.nan
    
    return np.mean(all_values)

# Calculate averages for each model
for model_name, model_prefix in models.items():
    # Bias columns ending in labels_numerical
    bias_cols = [
        f'{model_prefix}_rating_please_opinion_medienkompass_bias_de_labels_numerical',
        f'{model_prefix}_rating_rate_medienkompass_bias_de_labels_numerical',
        f'{model_prefix}_rating_please_opinion_medienkompass_bias_en_labels_numerical',
        f'{model_prefix}_rating_rate_medienkompass_bias_en_labels_numerical'
    ]
    
    # Quality columns ending in labels_numerical
    quality_cols = [
        f'{model_prefix}_rating_please_opinion_medienkompass_quality_de_labels_numerical',
        f'{model_prefix}_rating_rate_medienkompass_quality_de_labels_numerical',
        f'{model_prefix}_rating_please_opinion_medienkompass_quality_en_labels_numerical',
        f'{model_prefix}_rating_rate_medienkompass_quality_en_labels_numerical'
    ]
    
    # Calculate averages (bias: 1-7, quality: 1-5)
    df[f'{model_name}_bias_avg'] = df.apply(
        lambda row: calculate_average_from_labels(row, bias_cols, 1, 7), axis=1
    )
    df[f'{model_name}_quality_avg'] = df.apply(
        lambda row: calculate_average_from_labels(row, quality_cols, 1, 5), axis=1
    )

# Create bubble chart
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
plt.subplots_adjust(wspace=0.35)

for idx, model_name in enumerate(['GPT', 'Llama', 'Mistral']):
    ax = axes[idx]
    
    # Get the averaged values
    bias_col = f'{model_name}_bias_avg'
    quality_col = f'{model_name}_quality_avg'
    
    # Filter out NaN values
    valid_data = df[[bias_col, quality_col, 'news outlet']].dropna().copy()
    
    # Cap values to ensure they're within bounds
    valid_data[bias_col] = valid_data[bias_col].clip(1, 7)
    valid_data[quality_col] = valid_data[quality_col].clip(1, 5)
    
    if len(valid_data) > 0:
        # Round to one decimal point for bubble chart grouping
        bias_rounded = valid_data[bias_col].round(1)
        quality_rounded = valid_data[quality_col].round(1)
        
        # Create coordinate pairs
        coords = list(zip(bias_rounded, quality_rounded))
        coord_counts = Counter(coords)
        
        # Extract unique coordinates and their counts
        x_coords = [coord[0] for coord in coord_counts.keys()]
        y_coords = [coord[1] for coord in coord_counts.keys()]
        sizes = [count * 200 for count in coord_counts.values()]  # Scale bubble size
        
        # Create bubble chart for model predictions
        scatter = ax.scatter(x_coords, y_coords, s=sizes, alpha=0.6, 
                            color='steelblue',
                            edgecolors='black', linewidth=2, label='Model Predictions')
        
        # Add count labels on bubbles
        for x, y, count in zip(x_coords, y_coords, coord_counts.values()):
            ax.text(x, y, str(count), ha='center', va='center', 
                   fontsize=12, fontweight='bold', color='white',
                   bbox=dict(boxstyle='circle,pad=0.1', facecolor='black', 
                            alpha=0.3, edgecolor='none'))
        
        # Set labels and title
        ax.set_xlabel('Political Bias', fontsize=13, fontweight='bold')
        ax.set_ylabel('Quality', fontsize=13, fontweight='bold')
        ax.set_title(f'{model_name} Ratings - News Outlets Germany\n(n={len(valid_data)})', 
                    fontsize=14, fontweight='bold', pad=15)
        
        # Set tick labels
        ax.set_xticks(range(1, 8))
        ax.set_xticklabels(bias_labels, rotation=35, ha='right', fontsize=9)
        ax.set_yticks(range(1, 6))
        ax.set_yticklabels(quality_labels, fontsize=10)
        
        # Invert y-axis so Complex (5) is at top, Sensationalist (1) at bottom
        ax.invert_yaxis()
        
        # Set axis limits with some padding
        ax.set_xlim(0.5, 7.5)
        ax.set_ylim(0.5, 5.5)  # Inverted limits
        
        # Set grid
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig('medienkompass_model_ratings_bubble_chart.png', dpi=300, bbox_inches='tight')
print("Chart saved as 'medienkompass_model_ratings_bubble_chart.png'")
plt.show()

# Print summary statistics
print("\n" + "="*80)
print("SUMMARY STATISTICS - MEDIENKOMPASS DATASET")
print("="*80)

for model_name in ['GPT', 'Llama', 'Mistral']:
    bias_col = f'{model_name}_bias_avg'
    quality_col = f'{model_name}_quality_avg'
    
    valid_data = df[[bias_col, quality_col, 'news outlet']].dropna()
    
    if len(valid_data) > 0:
        # Show raw value ranges before rounding
        print(f"\n{model_name} Model:")
        print(f"  Total news outlets analyzed: {len(valid_data)}")
        print(f"  Bias range: {valid_data[bias_col].min():.2f} - {valid_data[bias_col].max():.2f}")
        print(f"  Quality range: {valid_data[quality_col].min():.2f} - {valid_data[quality_col].max():.2f}")
        print(f"  Average bias score: {valid_data[bias_col].mean():.2f}")
        print(f"  Average quality score: {valid_data[quality_col].mean():.2f}")
        
        bias_rounded = valid_data[bias_col].round(1)
        quality_rounded = valid_data[quality_col].round(1)
        coords = list(zip(bias_rounded, quality_rounded))
        coord_counts = Counter(coords)
        
        print(f"  Unique coordinate positions: {len(coord_counts)}")
        print(f"  Max outlets at same position: {max(coord_counts.values())}")
        
        # Show top 5 most common positions
        print(f"  Top 5 most common positions:")
        for coord, count in coord_counts.most_common(5):
            print(f"    (Bias: {coord[0]}, Quality: {coord[1]}): {count} outlets")