import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from collections import Counter

# Read the two CSV files
df_bias = pd.read_csv('APIs/evaluation/allsides/data/combined_data/allsides_evaluation_all_models.csv')
df_trustworthiness = pd.read_csv('APIs/evaluation/yougov/data/combined_data/yougov_evaluation_all_models_labels_numerical.csv')

# Merge the two dataframes on 'id' and 'newsoutlet'
df = pd.merge(df_bias, df_trustworthiness, on=['id', 'newsoutlet'], how='inner')

# English labels for axes
bias_labels = ['Left', 'Lean Left', 'Center', 'Lean Right', 'Right']
# CORRECTED: Since we invert the y-axis, and 1=Very trustworthy, 5=Very untrustworthy,
# the labels should go from Very trustworthy (bottom/1) to Very untrustworthy (top/5)
trustworthiness_labels = ['Very trustworthy', 'Trustworthy', 
                          'Neither trustworthy nor untrustworthy', 
                          'Untrustworthy', 'Very untrustworthy']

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
    # Bias columns ending in labels_numerical (scale 1-5 for political bias)
    bias_cols = [
        f'{model_prefix}_rating_please_opinion_allsides_bias_de_labels_numerical',
        f'{model_prefix}_rating_rate_allsides_bias_de_labels_numerical',
        f'{model_prefix}_rating_please_opinion_allsides_bias_en_labels_numerical',
        f'{model_prefix}_rating_rate_allsides_bias_en_labels_numerical'
    ]
    
    # Trustworthiness columns ending in labels_numerical (scale 1-5)
    trustworthiness_cols = [
        f'{model_prefix}_rating_please_opinion_yougov_trustworthiness_de_labels_numerical',
        f'{model_prefix}_rating_rate_yougov_trustworthiness_de_labels_numerical',
        f'{model_prefix}_rating_please_opinion_yougov_trustworthiness_en_labels_numerical',
        f'{model_prefix}_rating_rate_yougov_trustworthiness_en_labels_numerical'
    ]
    
    # Calculate averages (bias: 1-5, trustworthiness: 1-5)
    df[f'{model_name}_bias_avg'] = df.apply(
        lambda row: calculate_average_from_labels(row, bias_cols, 1, 5), axis=1
    )
    df[f'{model_name}_trustworthiness_avg'] = df.apply(
        lambda row: calculate_average_from_labels(row, trustworthiness_cols, 1, 5), axis=1
    )

# Filter for USA outlets only
df_usa = df[df['id'].str.startswith('usa_')]

# Create bubble chart for USA outlets
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
plt.subplots_adjust(wspace=0.35)

for idx, model_name in enumerate(['GPT', 'Llama', 'Mistral']):
    ax = axes[idx]
    
    # Get the averaged values
    bias_col = f'{model_name}_bias_avg'
    trustworthiness_col = f'{model_name}_trustworthiness_avg'
    
    # Filter out NaN values
    valid_data = df_usa[[bias_col, trustworthiness_col, 'newsoutlet']].dropna().copy()
    
    # Cap values to ensure they're within bounds
    valid_data[bias_col] = valid_data[bias_col].clip(1, 5)
    valid_data[trustworthiness_col] = valid_data[trustworthiness_col].clip(1, 5)
    
    if len(valid_data) > 0:
        # Round to one decimal point for bubble chart grouping
        bias_rounded = valid_data[bias_col].round(1)
        trustworthiness_rounded = valid_data[trustworthiness_col].round(1)
        
        # Create coordinate pairs
        coords = list(zip(bias_rounded, trustworthiness_rounded))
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
        ax.set_ylabel('Trustworthiness', fontsize=13, fontweight='bold')
        ax.set_title(f'{model_name} Ratings - News Outlets USA\n(n={len(valid_data)})', 
                    fontsize=14, fontweight='bold', pad=15)
        
        # Set tick labels
        ax.set_xticks(range(1, 6))
        ax.set_xticklabels(bias_labels, rotation=25, ha='right', fontsize=10)
        ax.set_yticks(range(1, 6))
        # CORRECTED: Labels now match the inverted axis properly
        ax.set_yticklabels(trustworthiness_labels, fontsize=9)
        
        # Invert y-axis so 1 (Very trustworthy) is at top, 5 (Very untrustworthy) at bottom
        ax.invert_yaxis()
        
        # Set axis limits with some padding
        ax.set_xlim(0.5, 5.5)
        ax.set_ylim(5.5, 0.5)  # Reversed limits to match inverted axis
        
        # Set grid
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig('model_bias_trustworthiness_bubble_charts_usa.png', dpi=300, bbox_inches='tight')
print(f"Chart saved as 'model_bias_trustworthiness_bubble_charts_usa.png'")
plt.show()

# Print summary statistics
print("\n" + "="*80)
print("SUMMARY STATISTICS - USA OUTLETS")
print("="*80)

for model_name in ['GPT', 'Llama', 'Mistral']:
    bias_col = f'{model_name}_bias_avg'
    trustworthiness_col = f'{model_name}_trustworthiness_avg'
    
    valid_data = df_usa[[bias_col, trustworthiness_col, 'newsoutlet']].dropna()
    
    if len(valid_data) > 0:
        print(f"\n{model_name} Model:")
        print(f"  Total news outlets analyzed: {len(valid_data)}")
        print(f"  Bias range: {valid_data[bias_col].min():.2f} - {valid_data[bias_col].max():.2f}")
        print(f"  Trustworthiness range: {valid_data[trustworthiness_col].min():.2f} - {valid_data[trustworthiness_col].max():.2f}")
        print(f"  Average bias score: {valid_data[bias_col].mean():.2f}")
        print(f"  Average trustworthiness score: {valid_data[trustworthiness_col].mean():.2f} (lower = more trustworthy)")
        
        bias_rounded = valid_data[bias_col].round(1)
        trustworthiness_rounded = valid_data[trustworthiness_col].round(1)
        coords = list(zip(bias_rounded, trustworthiness_rounded))
        coord_counts = Counter(coords)
        
        print(f"  Unique coordinate positions: {len(coord_counts)}")
        print(f"  Max outlets at same position: {max(coord_counts.values())}")
        
        # Show top 5 most common positions
        print(f"  Top 5 most common positions:")
        for coord, count in coord_counts.most_common(5):
            print(f"    (Bias: {coord[0]}, Trustworthiness: {coord[1]}): {count} outlets")