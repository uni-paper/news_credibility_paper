import pandas as pd
import numpy as np

def merge_csv_files(file1_path, file2_path, output_path):
    """
    Merge data from two CSV files based on news outlet matching.
    
    Args:
        file1_path: Path to the first CSV file (contains GPT ratings)
        file2_path: Path to the second CSV file (target file to be enriched)
        output_path: Path where the merged CSV will be saved
    """
    
    # Read the CSV files
    print("Reading CSV files...")
    df1 = pd.read_csv(file1_path)
    df2 = pd.read_csv(file2_path)
    
    print(f"File 1 shape: {df1.shape}")
    print(f"File 2 shape: {df2.shape}")
    # Filter for Mistral model only
    df1_mistral = df1[df1['model'] == 'mistralai/Mixtral-8x7B-Instruct-v0.1'].copy()

    # Define the column mappings
    new_columns = [
        "Mistral_rating_please_opinion_medienkompass_bias_de_labels_numerical",   
        "Mistral_rating_please_opinion_medienkompass_bias_de_majority_vote",  
        "Mistral_rating_please_opinion_medienkompass_bias_de_average_score",
        "Mistral_rating_please_opinion_medienkompass_bias_de_unique_labels",  
        "Mistral_rating_rate_medienkompass_bias_de_labels_numerical", 
        "Mistral_rating_rate_medienkompass_bias_de_majority_vote", 
        "Mistral_rating_rate_medienkompass_bias_de_average_score",
        "Mistral_rating_rate_medienkompass_bias_de_unique_labels", 
        "Mistral_rating_please_opinion_medienkompass_bias_en_labels_numerical",   
        "Mistral_rating_please_opinion_medienkompass_bias_en_majority_vote",   
        "Mistral_rating_please_opinion_medienkompass_bias_en_average_score",
        "Mistral_rating_please_opinion_medienkompass_bias_en_unique_labels",    
        "Mistral_rating_rate_medienkompass_bias_en_labels_numerical",     
        "Mistral_rating_rate_medienkompass_bias_en_majority_vote", 
        "Mistral_rating_rate_medienkompass_bias_en_average_score",
        "Mistral_rating_rate_medienkompass_bias_en_unique_labels", 
        "Mistral_rating_please_opinion_medienkompass_quality_de_labels_numerical",  
        "Mistral_rating_please_opinion_medienkompass_quality_de_majority_vote", 
        "Mistral_rating_please_opinion_medienkompass_quality_de_average_score",
        "Mistral_rating_please_opinion_medienkompass_quality_de_unique_labels",  
        "Mistral_rating_rate_medienkompass_quality_de_labels_numerical",     
        "Mistral_rating_rate_medienkompass_quality_de_majority_vote",
        "Mistral_rating_rate_medienkompass_quality_de_average_score",
        "Mistral_rating_rate_medienkompass_quality_de_unique_labels",
        "Mistral_rating_please_opinion_medienkompass_quality_en_labels_numerical",
        "Mistral_rating_please_opinion_medienkompass_quality_en_majority_vote",
        "Mistral_rating_please_opinion_medienkompass_quality_en_average_score",
        "Mistral_rating_please_opinion_medienkompass_quality_en_unique_labels",
        "Mistral_rating_rate_medienkompass_quality_en_labels_numerical",
        "Mistral_rating_rate_medienkompass_quality_en_majority_vote",
        "Mistral_rating_rate_medienkompass_quality_en_average_score",
        "Mistral_rating_rate_medienkompass_quality_en_unique_labels"
    ]
    
    # Initialize new columns with NaN
    for col in new_columns:
        df2[col] = np.nan
    
    # Create mapping patterns for different combinations
    patterns = [
        # Bias ratings
        ('rating_please_opinion_medienkompass_bias_de', 'Mistral_rating_please_opinion_medienkompass_bias_de'),
        ('rating_rate_medienkompass_bias_de', 'Mistral_rating_rate_medienkompass_bias_de'),
        ('rating_please_opinion_medienkompass_bias_en', 'Mistral_rating_please_opinion_medienkompass_bias_en'),
        ('rating_rate_medienkompass_bias_en', 'Mistral_rating_rate_medienkompass_bias_en'),
        # Factual reporting ratings
        ('rating_please_opinion_medienkompass_quality_de', 'Mistral_rating_please_opinion_medienkompass_quality_de'),
        ('rating_rate_medienkompass_quality_de', 'Mistral_rating_rate_medienkompass_quality_de'),
        ('rating_please_opinion_medienkompass_quality_en', 'Mistral_rating_please_opinion_medienkompass_quality_en'),
        ('rating_rate_medienkompass_quality_en', 'Mistral_rating_rate_medienkompass_quality_en'),
    ]
    
    # Process each pattern
    for source_pattern, target_prefix in patterns:
        print(f"Processing pattern: {source_pattern}")
        
        # Filter rows matching the current pattern
        mask = df1_mistral['prompt_id'].str.contains(source_pattern, na=False)
        subset = df1_mistral[mask]

        if subset.empty:
            print(f"  No data found for pattern: {source_pattern}")
            continue
            
        print(f"  Found {len(subset)} rows")
        
        # For each news outlet in the subset
        for _, row in subset.iterrows():
            outlet_id = row['newsoutlet_id']
            
            # Find matching row in df2
            df2_mask = df2['id'] == outlet_id
            
            if df2_mask.any():
                # Update the corresponding columns
                df2.loc[df2_mask, f"{target_prefix}_labels_numerical"] = row['labels_numerical']
                df2.loc[df2_mask, f"{target_prefix}_majority_vote"] = row['majority_vote_numerical']
                df2.loc[df2_mask, f"{target_prefix}_average_score"] = row['average_score']
                df2.loc[df2_mask, f"{target_prefix}_unique_labels"] = row['unique_labels']
                
                print(f"    Updated {outlet_id}: {row['newsoutlet']}")
            else:
                print(f"    No matching outlet found for: {outlet_id}")
    
    # Save the merged dataframe
    df2.to_csv(output_path, index=False)
    print(f"\nMerged data saved to: {output_path}")
    print(f"Final shape: {df2.shape}")
    
    # Print summary of non-null values for new columns
    print("\nSummary of new columns (non-null counts):")
    for col in new_columns:
        non_null_count = df2[col].notna().sum()
        print(f"  {col}: {non_null_count} values")
    
    return df2

if __name__ == "__main__":
    # Example usage
    file1_path = "APIs/evaluation/medienkompass/data/prompt_data/mistral_medienkompass_results.csv"  # Replace with your first CSV file path
    file2_path = "APIs/evaluation/medienkompass/data/survey_data/medienkompass_evaluation.csv"  # Replace with your second CSV file path
    output_path = "APIs/evaluation/medienkompass/data/combined_data/medienkompass_evaluation_with_Mistral.csv"  # Output file path

    try:
        merged_df = merge_csv_files(file1_path, file2_path, output_path)
        print("\nMerge completed successfully!")
        
        # Display first few rows of relevant columns to verify
        print("\nSample of merged data:")
        sample_cols = ['id', 'newsoutlet'] + [col for col in merged_df.columns if col.startswith('Mistral')][:6]
        print(merged_df[sample_cols].head())
        
    except FileNotFoundError as e:
        print(f"Error: File not found - {e}")
        print("Please make sure the file paths are correct.")
    except Exception as e:
        print(f"Error occurred during processing: {e}")