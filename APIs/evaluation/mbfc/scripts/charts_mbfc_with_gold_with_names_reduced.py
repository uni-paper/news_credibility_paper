import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict

# Read the CSV file
df = pd.read_csv('APIs/evaluation/mbfc/data/combined_data/mbfc_evaluation_all_models.csv')

# English labels for axes
bias_labels = ['Extreme left', 'Left', 'Left-Center', 'Least Biased', 
               'Right-Center', 'Right', 'Extreme right']
factual_labels = ['Very High', 'High', 'Mostly Factual', 'Mixed', 'Low', 'Very Low']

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
        f'{model_prefix}_rating_please_opinion_mbfc_bias_de_labels_numerical',
        f'{model_prefix}_rating_rate_mbfc_bias_de_labels_numerical',
        f'{model_prefix}_rating_please_opinion_mbfc_bias_en_labels_numerical',
        f'{model_prefix}_rating_rate_mbfc_bias_en_labels_numerical'
    ]
    
    # Factual reporting columns ending in labels_numerical
    factual_cols = [
        f'{model_prefix}_rating_please_opinion_mbfc_factual_reporting_de_labels_numerical',
        f'{model_prefix}_rating_rate_mbfc_factual_reporting_de_labels_numerical',
        f'{model_prefix}_rating_please_opinion_mbfc_factual_reporting_en_labels_numerical',
        f'{model_prefix}_rating_rate_mbfc_factual_reporting_en_labels_numerical'
    ]
    
    # Calculate averages (bias: 1-7, factual: 1-6)
    df[f'{model_name}_bias_avg'] = df.apply(
        lambda row: calculate_average_from_labels(row, bias_cols, 1, 7), axis=1
    )
    df[f'{model_name}_factual_avg'] = df.apply(
        lambda row: calculate_average_from_labels(row, factual_cols, 1, 6), axis=1
    )

# Create country filters
df['country'] = df['id'].str.extract(r'^(germany|usa)_')[0]

# Function to create bubble charts for a dataset
def create_bubble_charts(data, title_suffix, filename):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    plt.subplots_adjust(wspace=0.25, left=0.08, right=0.98, top=0.88, bottom=0.15)
    
    for idx, model_name in enumerate(['GPT', 'Llama', 'Mistral']):
        ax = axes[idx]
        
        # Get the averaged values
        bias_col = f'{model_name}_bias_avg'
        factual_col = f'{model_name}_factual_avg'
        
        # Filter out NaN values for model predictions
        valid_data = data[[bias_col, factual_col, 'newsoutlet', 
                          'bias_numerical', 'factual_reporting_numerical']].dropna(
                              subset=[bias_col, factual_col]).copy()
        
        # Cap values to ensure they're within bounds
        valid_data[bias_col] = valid_data[bias_col].clip(1, 7)
        valid_data[factual_col] = valid_data[factual_col].clip(1, 6)
        
        if len(valid_data) > 0:
            # Round to one decimal point for bubble chart grouping
            valid_data['bias_rounded'] = valid_data[bias_col].round(1)
            valid_data['factual_rounded'] = valid_data[factual_col].round(1)
            
            # Group outlets by their rounded coordinates
            coord_outlets = defaultdict(list)
            for _, row in valid_data.iterrows():
                coord = (row['bias_rounded'], row['factual_rounded'])
                coord_outlets[coord].append(row['newsoutlet'])
            
            # Display outlet names for model predictions (no bubbles)
            for (x, y), outlets in coord_outlets.items():
                # Format outlet names - join with newlines if multiple
                outlet_text = '\n'.join(outlets)
                # Adjust font size based on number of outlets
                fontsize = max(6, min(8, 50 // len(outlets)))
                
                ax.text(x, y, outlet_text, ha='center', va='center', 
                       fontsize=fontsize, fontweight='bold', color='blue')
            
            # Get ground truth values for this dataset
            truth_data = data[['bias_numerical', 'factual_reporting_numerical', 
                              'newsoutlet']].dropna(subset=['bias_numerical', 
                                                           'factual_reporting_numerical']).copy()
            
            if len(truth_data) > 0:
                # Round ground truth for grouping
                truth_data['truth_bias_rounded'] = truth_data['bias_numerical'].round(1)
                truth_data['truth_factual_rounded'] = truth_data['factual_reporting_numerical'].round(1)
                
                # Group truth outlets by coordinates
                truth_coord_outlets = defaultdict(list)
                for _, row in truth_data.iterrows():
                    coord = (row['truth_bias_rounded'], row['truth_factual_rounded'])
                    truth_coord_outlets[coord].append(row['newsoutlet'])
                
                # Display outlet names for expert opinions (no stars)
                for (x, y), outlets in truth_coord_outlets.items():
                    outlet_text = '\n'.join(outlets)
                    fontsize = max(6, min(8, 40 // len(outlets)))
                    
                    ax.text(x, y, outlet_text, ha='center', va='center', 
                           fontsize=fontsize, fontweight='bold', color='red')
            
            # Display name mapping for the title
            display_name = 'Mixtral' if model_name == 'Mistral' else model_name
            
            # Set title as single line with country info
            title_text = f'{display_name} Ratings{title_suffix} (n={len(valid_data)})'
            ax.set_title(title_text, fontsize=11, fontweight='bold', pad=8)
            
            # Remove traditional axis labels and add them as text annotations inside the plot
            # Add "Bias" label at bottom center
            ax.text(4, 6.3, 'Bias', ha='center', va='bottom', fontsize=10, 
                   fontweight='bold', color='black', bbox=dict(boxstyle='round,pad=0.3', 
                   facecolor='white', edgecolor='none', alpha=0.8))
            
            # Add "Factual Reporting" label on left side, rotated
            ax.text(0.7, 3.5, 'Factual Reporting', ha='center', va='center', 
                   fontsize=10, fontweight='bold', color='black', rotation=90,
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                   edgecolor='none', alpha=0.8))
            
            # Set tick labels with abbreviated labels and larger fonts
            ax.set_xticks(range(1, 8))
            ax.set_xticklabels(['Extreme\nleft', 'Left', 'Left-\nCenter', 'Least\nBiased', 
                               'Right-\nCenter', 'Right', 'Extreme\nright'], 
                              rotation=0, ha='center', fontsize=8)
            ax.set_yticks(range(1, 7))
            ax.set_yticklabels(['Very\nHigh', 'High', 'Mostly\nFactual', 'Mixed', 'Low', 'Very\nLow'], 
                              fontsize=8)
            
            # Reverse the y-axis so Very High (1) is at top, Very Low (6) at bottom
            ax.invert_yaxis()
            
            # Set axis limits with some padding
            ax.set_xlim(0.5, 7.5)
            ax.set_ylim(6.5, 0.5)  # Reversed limits to match inverted axis
            
            # Set grid
            ax.grid(True, alpha=0.3, linestyle='--')
            ax.set_axisbelow(True)
            
            # Add legend with text color indicators
            from matplotlib.lines import Line2D
            legend_elements = [
                Line2D([0], [0], marker='o', color='w', label='Model Predictions',
                       markerfacecolor='blue', markersize=6),
                Line2D([0], [0], marker='o', color='w', label='Expert opinion',
                       markerfacecolor='red', markersize=6)
            ]
            ax.legend(handles=legend_elements, loc='lower left', fontsize=8, framealpha=0.9)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"Chart saved as '{filename}'")
    plt.show()

# Create charts for all outlets
print("\nCreating charts for ALL outlets...")
create_bubble_charts(df, ' - All News Outlets', 'model_bias_factual_bubble_charts_all_golden_names.png')

# Create charts for German outlets only
print("\nCreating charts for GERMAN outlets...")
df_germany = df[df['country'] == 'germany']
create_bubble_charts(df_germany, ' - News Outlets Germany', 'model_bias_factual_bubble_charts_germany_golden_names.png')

# Create charts for USA outlets only
print("\nCreating charts for USA outlets...")
df_usa = df[df['country'] == 'usa']
create_bubble_charts(df_usa, ' - News Outlets USA', 'model_bias_factual_bubble_charts_usa_golden_names.png')

# Print summary statistics
print("\n" + "="*80)
print("SUMMARY STATISTICS")
print("="*80)

for dataset_name, dataset in [('ALL OUTLETS', df), ('GERMAN OUTLETS', df_germany), ('USA OUTLETS', df_usa)]:
    print(f"\n{'='*80}")
    print(f"{dataset_name}")
    print(f"{'='*80}")
    
    # Ground truth statistics
    truth_data = dataset[['bias_numerical', 'factual_reporting_numerical', 'newsoutlet']].dropna()
    if len(truth_data) > 0:
        print(f"\nGROUND TRUTH:")
        print(f"  Total outlets with ground truth: {len(truth_data)}")
        print(f"  Bias range: {truth_data['bias_numerical'].min():.2f} - {truth_data['bias_numerical'].max():.2f}")
        print(f"  Factual range: {truth_data['factual_reporting_numerical'].min():.2f} - {truth_data['factual_reporting_numerical'].max():.2f}")
        print(f"  Average bias score: {truth_data['bias_numerical'].mean():.2f}")
        print(f"  Average factual reporting score: {truth_data['factual_reporting_numerical'].mean():.2f}")
    
    for model_name in ['GPT', 'Llama', 'Mistral']:
        bias_col = f'{model_name}_bias_avg'
        factual_col = f'{model_name}_factual_avg'
        
        valid_data = dataset[[bias_col, factual_col, 'newsoutlet']].dropna()
        
        if len(valid_data) > 0:
            # Show raw value ranges before rounding
            print(f"\n{model_name} Model:")
            print(f"  Total news outlets analyzed: {len(valid_data)}")
            print(f"  Bias range: {valid_data[bias_col].min():.2f} - {valid_data[bias_col].max():.2f}")
            print(f"  Factual range: {valid_data[factual_col].min():.2f} - {valid_data[factual_col].max():.2f}")
            print(f"  Average bias score: {valid_data[bias_col].mean():.2f}")
            print(f"  Average factual reporting score: {valid_data[factual_col].mean():.2f}")