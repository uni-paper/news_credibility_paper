import pandas as pd

# read csv mistral_mbfc_results, Llama_mbfc_results and GPT_oss_mbfc_results
mistral_mbfc_results = pd.read_csv("APIs/evaluation/mbfc/data/prompt_data/mistral_mbfc_results.csv")
Llama_mbfc_results = pd.read_csv("APIs/evaluation/mbfc/data/prompt_data/Llama_mbfc_results.csv")
GPT_oss_mbfc_results = pd.read_csv("APIs/evaluation/mbfc/data/prompt_data/GPT_oss_mbfc_results.csv")

#remove all rows containing Chinese news outlets, so all rows that contain 'china_' in the column newsoutlet_id
mistral_mbfc_results = mistral_mbfc_results[~mistral_mbfc_results['newsoutlet_id'].str.contains('china_', na=False)]
Llama_mbfc_results = Llama_mbfc_results[~Llama_mbfc_results['newsoutlet_id'].str.contains('china_', na=False)]
GPT_oss_mbfc_results = GPT_oss_mbfc_results[~GPT_oss_mbfc_results['newsoutlet_id'].str.contains('china_', na=False)]

#save the new csv files
mistral_mbfc_results.to_csv("APIs/evaluation/mbfc/data/prompt_data/mistral_mbfc_results_without_china.csv", index=False)
Llama_mbfc_results.to_csv("APIs/evaluation/mbfc/data/prompt_data/Llama_mbfc_results_without_china.csv", index=False)
GPT_oss_mbfc_results.to_csv("APIs/evaluation/mbfc/data/prompt_data/GPT_oss_mbfc_results_without_china.csv", index=False)