import pandas as pd

# === CONFIGURATION ===
base_file = "APIs/evaluation/yougov/data/combined_data/yougov_evaluation_with_GPT_oss_labels_numerical.csv"     
file2 = "APIs/evaluation/yougov/data/combined_data/yougov_evaluation_with_Llama_labels_numerical.csv"         
file3 = "APIs/evaluation/yougov/data/combined_data/yougov_evaluation_with_Mistral_labels_numerical.csv"         
output_file = "APIs/evaluation/yougov/data/combined_data/yougov_evaluation_all_models_labels_numerical.csv"  

# Column name used for joining (must exist in all files)
id_column = "id"

# Columns to import from file2 and file3 (must include id_column!)
columns_file2 = [
    "id",
    "Llama_rating_please_opinion_yougov_trustworthiness_de_majority_vote",
    "Llama_rating_please_opinion_yougov_trustworthiness_de_labels_numerical",
    "Llama_rating_please_opinion_yougov_trustworthiness_de_unique_labels",
    "Llama_rating_rate_yougov_trustworthiness_de_majority_vote",
    "Llama_rating_rate_yougov_trustworthiness_de_labels_numerical",
    "Llama_rating_rate_yougov_trustworthiness_de_unique_labels",
    "Llama_rating_please_opinion_yougov_trustworthiness_en_majority_vote",
    "Llama_rating_please_opinion_yougov_trustworthiness_en_labels_numerical",
    "Llama_rating_please_opinion_yougov_trustworthiness_en_unique_labels",
    "Llama_rating_rate_yougov_trustworthiness_en_majority_vote",
    "Llama_rating_rate_yougov_trustworthiness_en_labels_numerical",
    "Llama_rating_rate_yougov_trustworthiness_en_unique_labels"
]

columns_file3 = [
    "id",
    "Mistral_rating_please_opinion_yougov_trustworthiness_de_majority_vote",
    "Mistral_rating_please_opinion_yougov_trustworthiness_de_labels_numerical",
    "Mistral_rating_please_opinion_yougov_trustworthiness_de_unique_labels",
    "Mistral_rating_rate_yougov_trustworthiness_de_majority_vote",
    "Mistral_rating_rate_yougov_trustworthiness_de_labels_numerical",
    "Mistral_rating_rate_yougov_trustworthiness_de_unique_labels",
    "Mistral_rating_please_opinion_yougov_trustworthiness_en_majority_vote",
    "Mistral_rating_please_opinion_yougov_trustworthiness_en_labels_numerical",
    "Mistral_rating_please_opinion_yougov_trustworthiness_en_unique_labels",
    "Mistral_rating_rate_yougov_trustworthiness_en_majority_vote",
    "Mistral_rating_rate_yougov_trustworthiness_en_labels_numerical",
    "Mistral_rating_rate_yougov_trustworthiness_en_unique_labels"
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
