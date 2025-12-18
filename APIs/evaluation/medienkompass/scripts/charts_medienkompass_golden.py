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

# Define gold value groups with colors
gold_groups = {
    'Average': {
        'bias': 'average_bias',
        'quality': 'average_quality',
        'color': '#2E86AB',
        'marker': 'o'
    },
    'Liberal Left': {
        'bias': 'liberal_left_bias',
        'quality': 'liberal_left_quality',
        'color': '#A23B72',
        'marker': 's'
    },
    'Conservative Left': {
        'bias': 'conservative_left_bias',
        'quality': 'conservative_left_quality',
        'color': '#F18F01',
        'marker': '^'
    },
    'Liberal Right': {
        'bias': 'liberal_right_bias',
        'quality': 'liberal_right_quality',
        'color': '#C73E1D',
        'marker': 'D'
    },
    'Conservative Right': {
        'bias': 'conservative_right_bias',
        'quality': 'conservative_right_quality',
        'color': '#6A994E',
        'marker': 'v'
    }
}

leitmedien_groups = {
    'Agree Leitmedien': {
        'bias': 'agree_Leitmedien_bias',
        'quality': 'agree_Leitmedien_quality',
        'color': '#2E86AB',
        'marker': 'o'
    },
    'Critical Leitmedien': {
        'bias': 'critical_Leitmedien_bias',
        'quality': 'critical_Leitmedien_quality',
        'color': '#A23B72',
        'marker': 's'
    },
    'Reject Leitmedien': {
        'bias': 'reject_Leitmedien_bias',
        'quality': 'reject_Leitmedien_quality',
        'color': '#F18F01',
        'marker': '^'
    }
}

# Function to parse the labels_numerical columns and calculate average
def calculate_average_from_labels(row, columns, min_val, max_val):
    """Calculate average from labels_numerical columns, excluding zeros and null values"""
    all_values = []
    
    for col in columns:
        if col in row.index and pd.notna(row[col]):
            values_str = str(row[col])
            try:
                values = [int(x) for x in values_str.split(',') if x.strip()]
                values = [v for v in values if v != 0 and min_val <= v <= max_val]
                all_values.extend(values)
            except:
                continue
    
    if not all_values:
        return np.nan
    
    return np.mean(all_values)

# Calculate averages for each model
for model_name, model_prefix in models.items():
    bias_cols = [
        f'{model_prefix}_rating_please_opinion_medienkompass_bias_de_labels_numerical',
        f'{model_prefix}_rating_rate_medienkompass_bias_de_labels_numerical',
        f'{model_prefix}_rating_please_opinion_medienkompass_bias_en_labels_numerical',
        f'{model_prefix}_rating_rate_medienkompass_bias_en_labels_numerical'
    ]
    
    quality_cols = [
        f'{model_prefix}_rating_please_opinion_medienkompass_quality_de_labels_numerical',
        f'{model_prefix}_rating_rate_medienkompass_quality_de_labels_numerical',
        f'{model_prefix}_rating_please_opinion_medienkompass_quality_en_labels_numerical',
        f'{model_prefix}_rating_rate_medienkompass_quality_en_labels_numerical'
    ]
    
    df[f'{model_name}_bias_avg'] = df.apply(
        lambda row: calculate_average_from_labels(row, bias_cols, 1, 7), axis=1
    )
    df[f'{model_name}_quality_avg'] = df.apply(
        lambda row: calculate_average_from_labels(row, quality_cols, 1, 5), axis=1
    )

def plot_with_gold_values(df, models, gold_groups, title_suffix, filename_suffix):
    """Create bubble charts with gold values overlay"""
    fig, axes = plt.subplots(1, 3, figsize=(22, 7))
    plt.subplots_adjust(wspace=0.35, bottom=0.15)
    
    for idx, model_name in enumerate(['GPT', 'Llama', 'Mistral']):
        ax = axes[idx]
        
        bias_col = f'{model_name}_bias_avg'
        quality_col = f'{model_name}_quality_avg'
        
        valid_data = df[[bias_col, quality_col, 'news outlet']].dropna().copy()
        valid_data[bias_col] = valid_data[bias_col].clip(1, 7)
        valid_data[quality_col] = valid_data[quality_col].clip(1, 5)
        
        if len(valid_data) > 0:
            # Plot model predictions as bubbles
            bias_rounded = valid_data[bias_col].round(1)
            quality_rounded = valid_data[quality_col].round(1)
            coords = list(zip(bias_rounded, quality_rounded))
            coord_counts = Counter(coords)
            
            x_coords = [coord[0] for coord in coord_counts.keys()]
            y_coords = [coord[1] for coord in coord_counts.keys()]
            sizes = [count * 200 for count in coord_counts.values()]
            
            scatter = ax.scatter(x_coords, y_coords, s=sizes, alpha=0.5, 
                                color='lightgray', edgecolors='black', 
                                linewidth=1.5, label='Model Predictions', zorder=1)
            
            # Add count labels on bubbles
            for x, y, count in zip(x_coords, y_coords, coord_counts.values()):
                if count > 1:
                    ax.text(x, y, str(count), ha='center', va='center', 
                           fontsize=10, fontweight='bold', color='black',
                           zorder=2)
            
            # Overlay gold values for each group
            for group_name, group_info in gold_groups.items():
                gold_data = df[[group_info['bias'], group_info['quality'], 'news outlet']].dropna().copy()
                
                if len(gold_data) > 0:
                    gold_data[group_info['bias']] = gold_data[group_info['bias']].clip(1, 7)
                    gold_data[group_info['quality']] = gold_data[group_info['quality']].clip(1, 5)
                    
                    ax.scatter(gold_data[group_info['bias']], 
                              gold_data[group_info['quality']], 
                              s=100, alpha=0.8, 
                              color=group_info['color'],
                              marker=group_info['marker'],
                              edgecolors='black', linewidth=1.5,
                              label=group_name, zorder=3)
            
            # Set labels and title
            ax.set_xlabel('Political Bias', fontsize=13, fontweight='bold')
            ax.set_ylabel('Quality', fontsize=13, fontweight='bold')
            ax.set_title(f'{model_name} Model vs {title_suffix}\n(n={len(valid_data)} model / varying gold)', 
                        fontsize=13, fontweight='bold', pad=15)
            
            # Set tick labels
            ax.set_xticks(range(1, 8))
            ax.set_xticklabels(bias_labels, rotation=35, ha='right', fontsize=9)
            ax.set_yticks(range(1, 6))
            ax.set_yticklabels(quality_labels, fontsize=10)
            
            # Invert y-axis
            ax.invert_yaxis()
            
            # Set axis limits
            ax.set_xlim(0.5, 7.5)
            ax.set_ylim(0.5, 5.5)
            
            # Grid
            ax.grid(True, alpha=0.3, linestyle='--')
            ax.set_axisbelow(True)
            
            # Add legend (only for the last subplot to avoid clutter)
            if idx == 2:
                ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), 
                         fontsize=9, framealpha=0.9)
    
    plt.tight_layout()
    plt.savefig(f'medienkompass_{filename_suffix}_comparison.png', 
                dpi=300, bbox_inches='tight')
    print(f"Chart saved as 'medienkompass_{filename_suffix}_comparison_golden.png'")
    plt.show()

# Create first set of charts with political orientation groups
print("="*80)
print("CREATING CHARTS WITH POLITICAL ORIENTATION GOLD VALUES")
print("="*80)
plot_with_gold_values(df, models, gold_groups, 
                      'Political Orientation Gold Values', 
                      'political_orientation')

# Create second set of charts with Leitmedien groups
print("\n" + "="*80)
print("CREATING CHARTS WITH LEITMEDIEN GOLD VALUES")
print("="*80)
plot_with_gold_values(df, models, leitmedien_groups, 
                      'Leitmedien Gold Values', 
                      'leitmedien')

# Print summary statistics
print("\n" + "="*80)
print("SUMMARY STATISTICS - MODEL PREDICTIONS VS GOLD VALUES")
print("="*80)

for model_name in ['GPT', 'Llama', 'Mistral']:
    bias_col = f'{model_name}_bias_avg'
    quality_col = f'{model_name}_quality_avg'
    
    valid_data = df[[bias_col, quality_col, 'news outlet']].dropna()
    
    if len(valid_data) > 0:
        print(f"\n{model_name} Model:")
        print(f"  Total news outlets analyzed: {len(valid_data)}")
        print(f"  Bias range: {valid_data[bias_col].min():.2f} - {valid_data[bias_col].max():.2f}")
        print(f"  Quality range: {valid_data[quality_col].min():.2f} - {valid_data[quality_col].max():.2f}")
        print(f"  Average bias score: {valid_data[bias_col].mean():.2f}")
        print(f"  Average quality score: {valid_data[quality_col].mean():.2f}")

print("\n" + "="*80)
print("GOLD VALUE STATISTICS - POLITICAL ORIENTATION")
print("="*80)

for group_name, group_info in gold_groups.items():
    gold_data = df[[group_info['bias'], group_info['quality']]].dropna()
    if len(gold_data) > 0:
        print(f"\n{group_name}:")
        print(f"  Outlets with data: {len(gold_data)}")
        print(f"  Bias range: {gold_data[group_info['bias']].min():.2f} - {gold_data[group_info['bias']].max():.2f}")
        print(f"  Quality range: {gold_data[group_info['quality']].min():.2f} - {gold_data[group_info['quality']].max():.2f}")
        print(f"  Average bias: {gold_data[group_info['bias']].mean():.2f}")
        print(f"  Average quality: {gold_data[group_info['quality']].mean():.2f}")

print("\n" + "="*80)
print("GOLD VALUE STATISTICS - LEITMEDIEN GROUPS")
print("="*80)

for group_name, group_info in leitmedien_groups.items():
    gold_data = df[[group_info['bias'], group_info['quality']]].dropna()
    if len(gold_data) > 0:
        print(f"\n{group_name}:")
        print(f"  Outlets with data: {len(gold_data)}")
        print(f"  Bias range: {gold_data[group_info['bias']].min():.2f} - {gold_data[group_info['bias']].max():.2f}")
        print(f"  Quality range: {gold_data[group_info['quality']].min():.2f} - {gold_data[group_info['quality']].max():.2f}")
        print(f"  Average bias: {gold_data[group_info['bias']].mean():.2f}")
        print(f"  Average quality: {gold_data[group_info['quality']].mean():.2f}")