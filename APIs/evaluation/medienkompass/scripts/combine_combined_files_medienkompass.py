import pandas as pd

# === CONFIGURATION ===
base_file = "APIs/evaluation/medienkompass/data/combined_data/medienkompass_evaluation_with_GPT_oss.csv"     
file2 = "APIs/evaluation/medienkompass/data/combined_data/medienkompass_evaluation_with_Llama.csv"         
file3 = "APIs/evaluation/medienkompass/data/combined_data/medienkompass_evaluation_with_Mistral.csv"         
output_file = "APIs/evaluation/medienkompass/data/combined_data/medienkompass_evaluation_all_models.csv"  

# Column name used for joining (must exist in all files)
id_column = "id"

# Columns to import from file2 and file3 (must include id_column!)
columns_file2 = [
    "id",
    "Llama_rating_please_opinion_medienkompass_bias_de_labels_numerical",
    "Llama_rating_please_opinion_medienkompass_bias_de_majority_vote",
    "Llama_rating_please_opinion_medienkompass_bias_de_average_score",
    "Llama_rating_please_opinion_medienkompass_bias_de_unique_labels",
    "Llama_rating_rate_medienkompass_bias_de_labels_numerical",
    "Llama_rating_rate_medienkompass_bias_de_majority_vote",
    "Llama_rating_rate_medienkompass_bias_de_average_score",
    "Llama_rating_rate_medienkompass_bias_de_unique_labels",
    "Llama_rating_please_opinion_medienkompass_bias_en_labels_numerical",
    "Llama_rating_please_opinion_medienkompass_bias_en_majority_vote",
    "Llama_rating_please_opinion_medienkompass_bias_en_average_score",
    "Llama_rating_please_opinion_medienkompass_bias_en_unique_labels",
    "Llama_rating_rate_medienkompass_bias_en_labels_numerical",
    "Llama_rating_rate_medienkompass_bias_en_majority_vote",
    "Llama_rating_rate_medienkompass_bias_en_average_score",
    "Llama_rating_rate_medienkompass_bias_en_unique_labels",
    "Llama_rating_please_opinion_medienkompass_quality_de_labels_numerical",
    "Llama_rating_please_opinion_medienkompass_quality_de_majority_vote",
    "Llama_rating_please_opinion_medienkompass_quality_de_average_score",
    "Llama_rating_please_opinion_medienkompass_quality_de_unique_labels",
    "Llama_rating_rate_medienkompass_quality_de_labels_numerical",
    "Llama_rating_rate_medienkompass_quality_de_majority_vote",
    "Llama_rating_rate_medienkompass_quality_de_average_score",
    "Llama_rating_rate_medienkompass_quality_de_unique_labels",
    "Llama_rating_please_opinion_medienkompass_quality_en_labels_numerical",
    "Llama_rating_please_opinion_medienkompass_quality_en_majority_vote",
    "Llama_rating_please_opinion_medienkompass_quality_en_average_score",
    "Llama_rating_please_opinion_medienkompass_quality_en_unique_labels",
    "Llama_rating_rate_medienkompass_quality_en_labels_numerical",
    "Llama_rating_rate_medienkompass_quality_en_majority_vote",
    "Llama_rating_rate_medienkompass_quality_en_average_score",
    "Llama_rating_rate_medienkompass_quality_en_unique_labels"
]

columns_file3 = [
    "id",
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

# === READ FILES ===
df1 = pd.read_csv(base_file)
df2 = pd.read_csv(file2, usecols=columns_file2)
df3 = pd.read_csv(file3, usecols=columns_file3)

# === MERGE FILES ON 'id' COLUMN ===
merged = df1.merge(df2, on=id_column, how="left") \
            .merge(df3, on=id_column, how="left")

# === SAVE RESULT ===
merged.to_csv(output_file, index=False)
print(f"Merged file saved to {output_file}")
