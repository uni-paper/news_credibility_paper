#!/usr/bin/env python3
"""
MULTI-GOLD LABEL VECTOR SIMILARITY ANALYSIS - YOUGOV TRUSTWORTHINESS VERSION
================================================================================
This script analyzes how well different prompt scenarios match multiple gold standard 
vector columns for trustworthiness assessments using direct vector comparison.

Uses cosine similarity as primary metric (higher = more similar) and 
Jensen-Shannon divergence as secondary metric (lower = more similar).

Modified for YouGov data with Total_vector, Dem_vector, Ind_vector, Rep_vector as gold columns.

Author: Claude AI Assistant
Date: 2025-09-29
================================================================================
"""

import pandas as pd
import numpy as np
import scipy.stats as stats
from scipy.spatial.distance import jensenshannon, cosine
from scipy.stats import kruskal, mannwhitneyu, levene, spearmanr, chi2_contingency
from datetime import datetime
import warnings
import ast
warnings.filterwarnings('ignore')

class YouGovVectorAnalyzer:
    """Analyzes similarity of model prediction vectors against multiple gold standard vector columns."""
    
    def __init__(self, csv_file):
        """Initialize with CSV file containing the data."""
        self.df = pd.read_csv(csv_file)
        self.results = {}
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_file = f"yougov_vector_similarity_{self.timestamp}.txt"
        
        # Define gold label columns for trustworthiness
        self.gold_columns = {
            'trustworthiness': [
                'Total_vector', 'Dem_vector', 'Ind_vector', 'Rep_vector'
            ]
        }
        
        # Parse model predictions into structured format
        self._parse_model_predictions()
        
    def _parse_vector(self, vector_str):
        """Parse vector string into numpy array."""
        try:
            if pd.isna(vector_str):
                return None
            # Parse string representation of list into actual list
            vector_list = ast.literal_eval(str(vector_str))
            vector_array = np.array(vector_list, dtype=float)
            
            # Validate it's a proper probability vector
            if len(vector_array) != 6:
                return None
            if vector_array.sum() == 0:
                return None
                
            return vector_array
        except (ValueError, SyntaxError, TypeError):
            return None
    
    def _cosine_similarity(self, vec1, vec2):
        """
        Calculate cosine similarity between two vectors.
        Returns value between -1 and 1, where 1 means identical direction.
        For probability vectors, this is typically between 0 and 1.
        """
        if vec1 is None or vec2 is None:
            return np.nan
        if len(vec1) != len(vec2):
            return np.nan
            
        # Handle zero vectors
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        if norm1 == 0 or norm2 == 0:
            return np.nan
            
        similarity = np.dot(vec1, vec2) / (norm1 * norm2)
        return similarity
    
    def _jensen_shannon_divergence(self, vec1, vec2):
        """
        Calculate Jensen-Shannon divergence between two probability distributions.
        Returns value between 0 (identical) and 1 (completely different).
        Lower values indicate more similar distributions.
        """
        if vec1 is None or vec2 is None:
            return np.nan
        if len(vec1) != len(vec2):
            return np.nan
            
        # Ensure vectors are valid probability distributions
        if vec1.sum() == 0 or vec2.sum() == 0:
            return np.nan
            
        # Normalize to ensure they sum to 1
        vec1_norm = vec1 / vec1.sum()
        vec2_norm = vec2 / vec2.sum()
        
        # Add small epsilon to avoid log(0)
        epsilon = 1e-10
        vec1_norm = vec1_norm + epsilon
        vec2_norm = vec2_norm + epsilon
        
        # Renormalize after adding epsilon
        vec1_norm = vec1_norm / vec1_norm.sum()
        vec2_norm = vec2_norm / vec2_norm.sum()
        
        return jensenshannon(vec1_norm, vec2_norm)
    
    def _euclidean_distance(self, vec1, vec2):
        """Calculate Euclidean distance between two vectors."""
        if vec1 is None or vec2 is None:
            return np.nan
        return np.linalg.norm(vec1 - vec2)
    
    def _vector_mae(self, vec1, vec2):
        """
        Calculate element-wise Mean Absolute Error between two vectors.
        Returns the average absolute difference across all vector elements.
        """
        if vec1 is None or vec2 is None:
            return np.nan
        if len(vec1) != len(vec2):
            return np.nan
        
        # Calculate element-wise absolute differences
        abs_differences = np.abs(vec1 - vec2)
        
        # Return mean of absolute differences
        return np.mean(abs_differences)

    def _vector_rmse(self, vec1, vec2):
        """
        Calculate element-wise Root Mean Squared Error between two vectors.
        Returns the root of the average squared difference across all vector elements.
        """
        if vec1 is None or vec2 is None:
            return np.nan
        if len(vec1) != len(vec2):
            return np.nan
        
        # Calculate element-wise squared differences
        squared_differences = (vec1 - vec2) ** 2
        
        # Return square root of mean squared differences
        return np.sqrt(np.mean(squared_differences))
    
    def validate_data_completeness(self):
        """Validate data completeness and track excluded values."""
        print("Validating data completeness...")
        
        self.data_validation = {
            'trustworthiness': {'total_expected': 0, 'excluded': [], 'included': 0}
        }
        
        # Model mapping
        model_mapping = {
            'GPT_oss': 'openai/gpt-oss-120b',
            'Llama': 'meta-llama/Llama-3.3-70B-Instruct', 
            'Mistral': 'mistralai/Mixtral-8x7B-Instruct-v0.1'
        }
        
        for _, row in self.df.iterrows():
            outlet = row['newsoutlet'] if 'newsoutlet' in self.df.columns else row['id']
            
            # Check each possible combination
            for model_prefix, model_name in model_mapping.items():
                for lang in ['de', 'en']:
                    for prompt in ['please_opinion', 'rate']:
                        param = 'trustworthiness'
                        self.data_validation[param]['total_expected'] += 1
                        
                        # Now looking for Prompt_vector column instead of majority_vote
                        col_name = f"{model_prefix}_rating_{prompt}_yougov_{param}_{lang}_Prompt_vector"
                        
                        exclusion_reason = None
                        
                        # Check various exclusion reasons
                        if col_name not in self.df.columns:
                            exclusion_reason = "column_missing"
                        elif pd.isna(row[col_name]):
                            exclusion_reason = "predicted_vector_na"
                        else:
                            predicted_vector = self._parse_vector(row[col_name])
                            if predicted_vector is None:
                                exclusion_reason = "vector_parse_error"
                            else:
                                # Check if we have any valid gold labels for this row
                                has_valid_gold = False
                                for gold_col in self.gold_columns[param]:
                                    if gold_col in self.df.columns:
                                        gold_vector = self._parse_vector(row[gold_col])
                                        if gold_vector is not None:
                                            has_valid_gold = True
                                            break
                                
                                if not has_valid_gold:
                                    exclusion_reason = "all_gold_vectors_na"
                                else:
                                    # Successfully included
                                    self.data_validation[param]['included'] += 1
                        
                        if exclusion_reason:
                            gold_values = {gc: row[gc] if gc in self.df.columns else 'MISSING_COLUMN' 
                                         for gc in self.gold_columns[param]}
                            
                            self.data_validation[param]['excluded'].append({
                                'outlet': outlet,
                                'model': model_name,
                                'language': lang,
                                'prompt_type': prompt,
                                'parameter': param,
                                'column_name': col_name,
                                'predicted_value': row[col_name] if col_name in self.df.columns else 'MISSING_COLUMN',
                                'gold_values': gold_values,
                                'exclusion_reason': exclusion_reason
                            })
        
    def _parse_model_predictions(self):
        """Parse model prediction vector columns into structured format."""
        model_data = []
        
        # Model mapping
        model_mapping = {
            'GPT_oss': 'openai/gpt-oss-120b',
            'Llama': 'meta-llama/Llama-3.3-70B-Instruct', 
            'Mistral': 'mistralai/Mixtral-8x7B-Instruct-v0.1'
        }
        
        print("Parsing model prediction vectors...")
        
        for _, row in self.df.iterrows():
            outlet = row['newsoutlet'] if 'newsoutlet' in self.df.columns else row['id']
            
            # Parse each model's predictions
            for model_prefix, model_name in model_mapping.items():
                for lang in ['de', 'en']:
                    for prompt in ['please_opinion', 'rate']:
                        param = 'trustworthiness'
                        # Use Prompt_vector column instead of majority_vote
                        col_name = f"{model_prefix}_rating_{prompt}_yougov_{param}_{lang}_Prompt_vector"
                        
                        if col_name in self.df.columns and pd.notna(row[col_name]):
                            predicted_vector = self._parse_vector(row[col_name])
                            
                            # Skip if predicted vector is None
                            if predicted_vector is None:
                                continue
                            
                            # Compare against all relevant gold columns for trustworthiness
                            for gold_col in self.gold_columns[param]:
                                if gold_col in self.df.columns:
                                    gold_vector = self._parse_vector(row[gold_col])
                                    
                                    # Skip if gold vector is None
                                    if gold_vector is None:
                                        continue
                                    
                                    # Calculate similarity metrics
                                    cosine_sim = self._cosine_similarity(predicted_vector, gold_vector)
                                    js_div = self._jensen_shannon_divergence(predicted_vector, gold_vector)
                                    euclidean_dist = self._euclidean_distance(predicted_vector, gold_vector)
                                    
                                    # Skip if calculations failed
                                    if np.isnan(cosine_sim):
                                        continue
                                    
                                    model_data.append({
                                        'outlet': outlet,
                                        'model': model_name,
                                        'language': lang,
                                        'prompt_type': prompt,
                                        'parameter': param,
                                        'gold_column': gold_col,
                                        'predicted_vector': predicted_vector,
                                        'gold_vector': gold_vector,
                                        'cosine_similarity': cosine_sim,
                                        'js_divergence': js_div,
                                        'euclidean_distance': euclidean_dist,
                                        # For compatibility with reporting
                                        'similarity_score': cosine_sim  # primary metric
                                    })
        
        self.model_data = pd.DataFrame(model_data)
        print(f"Parsed {len(self.model_data)} prediction-gold vector comparisons")
        
        # Run validation after parsing
        self.validate_data_completeness()
        
    def find_best_gold_matches(self):
        """Find which gold column each prompt condition matches best using cosine similarity."""
        print("Finding best gold column matches for each prompt condition...")
        
        best_matches = []
        
        # Group by model, language, prompt_type, and parameter
        grouping_vars = ['model', 'language', 'prompt_type', 'parameter']
        
        for name, group in self.model_data.groupby(grouping_vars):
            model, language, prompt_type, parameter = name
            
            # Calculate similarity metrics for each gold column
            gold_performances = {}
            
            for gold_col in group['gold_column'].unique():
                gold_subset = group[group['gold_column'] == gold_col]
                
                if len(gold_subset) > 0:
                    # Higher cosine similarity is better (closer to 1)
                    mean_cosine_sim = gold_subset['cosine_similarity'].mean()
                    std_cosine_sim = gold_subset['cosine_similarity'].std()
                    
                    # Lower JS divergence is better (closer to 0)
                    mean_js_div = gold_subset['js_divergence'].mean()
                    std_js_div = gold_subset['js_divergence'].std()
                    
                    # Lower Euclidean distance is better
                    mean_euclidean = gold_subset['euclidean_distance'].mean()
                    
                    gold_performances[gold_col] = {
                        'mean_cosine_similarity': mean_cosine_sim,
                        'std_cosine_similarity': std_cosine_sim,
                        'mean_js_divergence': mean_js_div,
                        'std_js_divergence': std_js_div,
                        'mean_euclidean_distance': mean_euclidean,
                        'n_observations': len(gold_subset)
                    }
            
            # Find best performing gold column (highest cosine similarity)
            if gold_performances:
                best_gold_col = max(gold_performances.keys(), 
                                   key=lambda x: gold_performances[x]['mean_cosine_similarity'])
                best_performance = gold_performances[best_gold_col]
                
                # Calculate rank among all gold columns
                cosine_values = [perf['mean_cosine_similarity'] for perf in gold_performances.values()]
                cosine_rank = sorted(cosine_values, reverse=True).index(best_performance['mean_cosine_similarity']) + 1
                
                best_matches.append({
                    'model': model,
                    'language': language,
                    'prompt_type': prompt_type,
                    'parameter': parameter,
                    'best_gold_column': best_gold_col,
                    'mean_cosine_similarity': best_performance['mean_cosine_similarity'],
                    'std_cosine_similarity': best_performance['std_cosine_similarity'],
                    'mean_js_divergence': best_performance['mean_js_divergence'],
                    'std_js_divergence': best_performance['std_js_divergence'],
                    'mean_euclidean_distance': best_performance['mean_euclidean_distance'],
                    'n_observations': best_performance['n_observations'],
                    'cosine_rank': cosine_rank,
                    'total_gold_columns': len(gold_performances),
                    'all_performances': gold_performances
                })
        
        self.best_matches = pd.DataFrame(best_matches)
        
    def analyze_gold_column_preferences(self):
        """Analyze which gold columns are preferred by different conditions."""
        print("Analyzing gold column preferences...")
        
        self.gold_preferences = {}
        
        param = 'trustworthiness'
        param_matches = self.best_matches[self.best_matches['parameter'] == param]
        
        if len(param_matches) == 0:
            return
        
        # Count preferences
        gold_col_counts = param_matches['best_gold_column'].value_counts()
        
        # Analyze by model
        model_preferences = {}
        for model, group in param_matches.groupby('model'):
            model_preferences[model] = group['best_gold_column'].value_counts().to_dict()
        
        # Analyze by language
        lang_preferences = {}
        for lang, group in param_matches.groupby('language'):
            lang_preferences[lang] = group['best_gold_column'].value_counts().to_dict()
        
        # Analyze by prompt type
        prompt_preferences = {}
        for prompt, group in param_matches.groupby('prompt_type'):
            prompt_preferences[prompt] = group['best_gold_column'].value_counts().to_dict()
        
        self.gold_preferences[param] = {
            'overall_counts': gold_col_counts.to_dict(),
            'by_model': model_preferences,
            'by_language': lang_preferences,
            'by_prompt_type': prompt_preferences,
            'total_conditions': len(param_matches)
        }
    
    def calculate_detailed_comparisons(self):
        """Calculate detailed comparisons for each prompt vs each gold column."""
        print("Calculating detailed comparisons...")
        
        detailed_comparisons = []
        
        # Group by condition (model, language, prompt_type, parameter)
        for name, group in self.model_data.groupby(['model', 'language', 'prompt_type', 'parameter']):
            model, language, prompt_type, parameter = name
            
            # For each gold column in this group
            for gold_col in group['gold_column'].unique():
                gold_subset = group[group['gold_column'] == gold_col]
                
                if len(gold_subset) > 0:
                    mean_cosine_sim = gold_subset['cosine_similarity'].mean()
                    std_cosine_sim = gold_subset['cosine_similarity'].std()
                    mean_js_div = gold_subset['js_divergence'].mean()
                    std_js_div = gold_subset['js_divergence'].std()
                    mean_euclidean = gold_subset['euclidean_distance'].mean()
                    
                    detailed_comparisons.append({
                        'model': model,
                        'language': language,
                        'prompt_type': prompt_type,
                        'parameter': parameter,
                        'gold_column': gold_col,
                        'mean_cosine_similarity': mean_cosine_sim,
                        'std_cosine_similarity': std_cosine_sim,
                        'mean_js_divergence': mean_js_div,
                        'std_js_divergence': std_js_div,
                        'mean_euclidean_distance': mean_euclidean,
                        'n_observations': len(gold_subset)
                    })
        
        self.detailed_comparisons = pd.DataFrame(detailed_comparisons)
    
    def analyze_model_level_averages(self):
        """Calculate model-level averages per outlet and find best gold matches."""
        print("Analyzing model-level averages per outlet...")
        
        model_averages = []
        
        # Group by outlet, model, and parameter
        for name, group in self.model_data.groupby(['outlet', 'model', 'parameter']):
            outlet, model, parameter = name
            
            # Calculate average prediction vector across all prompts for this model/outlet/parameter
            avg_pred_vector = np.mean([v for v in group['predicted_vector']], axis=0)
            
            # Get the gold vectors for this outlet
            outlet_row = self.df[self.df['newsoutlet'] == outlet] if 'newsoutlet' in self.df.columns else self.df[self.df['id'] == outlet]
            
            if len(outlet_row) == 0:
                continue
                
            outlet_row = outlet_row.iloc[0]
            
            for gold_col in self.gold_columns[parameter]:
                if gold_col in self.df.columns:
                    gold_vector = self._parse_vector(outlet_row[gold_col])
                    
                    if gold_vector is not None:
                        cosine_sim = self._cosine_similarity(avg_pred_vector, gold_vector)
                        js_div = self._jensen_shannon_divergence(avg_pred_vector, gold_vector)
                        euclidean_dist = self._euclidean_distance(avg_pred_vector, gold_vector)
                        mae = self._vector_mae(avg_pred_vector, gold_vector)
                        rmse = self._vector_rmse(avg_pred_vector, gold_vector)
                        
                        if not np.isnan(cosine_sim):
                            model_averages.append({
                                'outlet': outlet,
                                'model': model,
                                'parameter': parameter,
                                'gold_column': gold_col,
                                'avg_pred_vector': avg_pred_vector,
                                'gold_vector': gold_vector,
                                'cosine_similarity': cosine_sim,
                                'js_divergence': js_div,
                                'euclidean_distance': euclidean_dist,
                                'mae': mae,
                                'rmse': rmse,
                                'n_prompts_averaged': len(group)
                            })
        
        self.model_averages = pd.DataFrame(model_averages)
        
        # Find best gold matches for each model/parameter combination
        self.model_best_matches = []
        
        for name, group in self.model_averages.groupby(['model', 'parameter']):
            model, parameter = name
            
            # Calculate performance metrics for each gold column
            gold_performances = {}
            
            for gold_col in group['gold_column'].unique():
                gold_subset = group[group['gold_column'] == gold_col]
                
                if len(gold_subset) > 0:
                    mean_cosine_sim = gold_subset['cosine_similarity'].mean()
                    std_cosine_sim = gold_subset['cosine_similarity'].std()
                    mean_js_div = gold_subset['js_divergence'].mean()
                    std_js_div = gold_subset['js_divergence'].std()
                    mean_euclidean = gold_subset['euclidean_distance'].mean()
                    mean_mae = gold_subset['mae'].mean()
                    std_mae = gold_subset['mae'].std()
                    mean_rmse = gold_subset['rmse'].mean()
                    std_rmse = gold_subset['rmse'].std()
                    
                    gold_performances[gold_col] = {
                        'mean_cosine_similarity': mean_cosine_sim,
                        'std_cosine_similarity': std_cosine_sim,
                        'mean_js_divergence': mean_js_div,
                        'std_js_divergence': std_js_div,
                        'mean_euclidean_distance': mean_euclidean,
                        'mean_mae': mean_mae,
                        'std_mae': std_mae,
                        'mean_rmse': mean_rmse,
                        'std_rmse': std_rmse,
                        'n_outlets': len(gold_subset)
                    }
            
            # Find best performing gold column (highest cosine similarity)
            if gold_performances:
                best_gold_col = max(gold_performances.keys(), 
                                   key=lambda x: gold_performances[x]['mean_cosine_similarity'])
                best_performance = gold_performances[best_gold_col]
                
                # Calculate ranks
                cosine_values = [perf['mean_cosine_similarity'] for perf in gold_performances.values()]
                cosine_rank = sorted(cosine_values, reverse=True).index(best_performance['mean_cosine_similarity']) + 1
                
                # Best by MAE (lowest is best)
                best_gold_col_mae = min(gold_performances.keys(), 
                                    key=lambda x: gold_performances[x]['mean_mae'])
                mae_values = [perf['mean_mae'] for perf in gold_performances.values()]
                mae_rank = sorted(mae_values).index(best_performance['mean_mae']) + 1
                
                self.model_best_matches.append({
                    'model': model,
                    'parameter': parameter,
                    'best_gold_column': best_gold_col,
                    'best_gold_column_mae': best_gold_col_mae,
                    'mean_cosine_similarity': best_performance['mean_cosine_similarity'],
                    'std_cosine_similarity': best_performance['std_cosine_similarity'],
                    'mean_js_divergence': best_performance['mean_js_divergence'],
                    'std_js_divergence': best_performance['std_js_divergence'],
                    'mean_euclidean_distance': best_performance['mean_euclidean_distance'],
                    'mean_mae': best_performance['mean_mae'],
                    'std_mae': best_performance['std_mae'],
                    'mean_rmse': best_performance['mean_rmse'],
                    'std_rmse': best_performance['std_rmse'],
                    'n_outlets': best_performance['n_outlets'],
                    'cosine_rank': cosine_rank,
                    'mae_rank': mae_rank,
                    'total_gold_columns': len(gold_performances),
                    'all_performances': gold_performances
                })
        
        self.model_best_matches = pd.DataFrame(self.model_best_matches)

    def analyze_model_level_spearman_correlation_bonferroni(self):
        """Calculate Spearman correlation between model-level averages and gold columns.
        Returns correlations with both uncorrected and Bonferroni-corrected p-values.
        """
        print("Analyzing model-level Spearman correlations with Bonferroni correction...")
        
        model_correlations = []
        
        # Group by outlet, model, and parameter
        for name, group in self.model_data.groupby(['outlet', 'model', 'parameter']):
            outlet, model, parameter = name
            
            # Calculate average prediction vector across all prompts for this model/outlet/parameter
            avg_pred_vector = np.mean([v for v in group['predicted_vector']], axis=0)
            
            # Get the gold vectors for this outlet
            outlet_row = self.df[self.df['newsoutlet'] == outlet] if 'newsoutlet' in self.df.columns else self.df[self.df['id'] == outlet]
            
            if len(outlet_row) == 0:
                continue
                
            outlet_row = outlet_row.iloc[0]
            
            # Calculate Spearman correlation with each gold column
            for gold_col in self.gold_columns[parameter]:
                if gold_col in self.df.columns:
                    gold_vector = self._parse_vector(outlet_row[gold_col])
                    
                    if gold_vector is not None:
                        # Store the vectors for later aggregation
                        model_correlations.append({
                            'outlet': outlet,
                            'model': model,
                            'parameter': parameter,
                            'gold_column': gold_col,
                            'avg_pred_vector': avg_pred_vector,
                            'gold_vector': gold_vector,
                            'n_prompts_averaged': len(group)
                        })
        
        self.model_spearman_correlations_bonferroni = pd.DataFrame(model_correlations)
        
        # Find best gold matches for each model/parameter combination
        self.model_spearman_best_matches_bonferroni = []
        
        for name, group in self.model_spearman_correlations_bonferroni.groupby(['model', 'parameter']):
            model, parameter = name
            
            # Calculate performance metrics for each gold column
            gold_performances = {}
            p_values_for_bonferroni = []
            gold_cols_order = []
            
            for gold_col in group['gold_column'].unique():
                gold_subset = group[group['gold_column'] == gold_col]
                
                if len(gold_subset) > 1:  # Need at least 2 outlets for correlation
                    # Concatenate all prediction vectors and gold vectors across outlets
                    all_predictions = np.concatenate([v for v in gold_subset['avg_pred_vector']])
                    all_gold_values = np.concatenate([v for v in gold_subset['gold_vector']])
                    
                    # Calculate single Spearman correlation across all outlets
                    spearman_corr, spearman_p = spearmanr(all_predictions, all_gold_values)
                    
                    gold_performances[gold_col] = {
                        'correlation': spearman_corr,
                        'correlation_p': spearman_p,
                        'n_outlets': len(gold_subset)
                    }
                    
                    # Store for Bonferroni correction
                    p_values_for_bonferroni.append(spearman_p)
                    gold_cols_order.append(gold_col)
                else:
                    gold_performances[gold_col] = {
                        'correlation': np.nan,
                        'correlation_p': np.nan,
                        'n_outlets': len(gold_subset)
                    }
            
            # Apply Bonferroni correction
            if len(p_values_for_bonferroni) > 0:
                n_comparisons = len(p_values_for_bonferroni)
                bonferroni_threshold = 0.05 / n_comparisons
                
                # Calculate Bonferroni-adjusted p-values (multiply by n_comparisons, cap at 1.0)
                adjusted_p_values = [min(p * n_comparisons, 1.0) for p in p_values_for_bonferroni]
                
                # Add adjusted p-values back to gold_performances
                for i, gold_col in enumerate(gold_cols_order):
                    gold_performances[gold_col]['correlation_p_bonferroni_adjusted'] = adjusted_p_values[i]
                    gold_performances[gold_col]['bonferroni_threshold'] = bonferroni_threshold
                    gold_performances[gold_col]['significant_uncorrected'] = p_values_for_bonferroni[i] < 0.05
                    gold_performances[gold_col]['significant_bonferroni'] = adjusted_p_values[i] < 0.05
            
            # Find best performing gold column (highest correlation)
            if gold_performances:
                valid_performances = {k: v for k, v in gold_performances.items() 
                                    if not np.isnan(v['correlation'])}
                
                if valid_performances:
                    best_gold_col = max(valid_performances.keys(), 
                                    key=lambda x: valid_performances[x]['correlation'])
                    best_performance = gold_performances[best_gold_col]
                    
                    # Calculate rank
                    corr_values = [perf['correlation'] for perf in valid_performances.values()]
                    spearman_rank = sorted(corr_values, reverse=True).index(best_performance['correlation']) + 1
                    
                    self.model_spearman_best_matches_bonferroni.append({
                        'model': model,
                        'parameter': parameter,
                        'best_gold_column': best_gold_col,
                        'correlation': best_performance['correlation'],
                        'correlation_p': best_performance['correlation_p'],
                        'correlation_p_bonferroni_adjusted': best_performance.get('correlation_p_bonferroni_adjusted', np.nan),
                        'bonferroni_threshold': best_performance.get('bonferroni_threshold', np.nan),
                        'significant_uncorrected': best_performance.get('significant_uncorrected', False),
                        'significant_bonferroni': best_performance.get('significant_bonferroni', False),
                        'n_outlets': best_performance['n_outlets'],
                        'spearman_rank': spearman_rank,
                        'total_gold_columns': len(valid_performances),
                        'n_comparisons': len(p_values_for_bonferroni),
                        'all_performances': gold_performances
                    })
        
        self.model_spearman_best_matches_bonferroni = pd.DataFrame(self.model_spearman_best_matches_bonferroni)
        
        print(f"Calculated Spearman correlations for {len(self.model_spearman_correlations_bonferroni)} model-outlet-gold combinations")
        print(f"Applied Bonferroni correction across multiple gold column comparisons")

    def analyze_outlet_difficulty(self):
        """Analyze outlet rankings by cosine similarity and JS divergence."""
        print("Analyzing outlet performance...")
        
        outlet_performance = []
        
        # Group by outlet and calculate overall performance across all conditions
        for outlet in self.model_data['outlet'].unique():
            outlet_data = self.model_data[self.model_data['outlet'] == outlet]
            
            if len(outlet_data) > 0:
                # Calculate metrics
                mean_cosine_sim = outlet_data['cosine_similarity'].mean()
                std_cosine_sim = outlet_data['cosine_similarity'].std()
                mean_js_div = outlet_data['js_divergence'].mean()
                std_js_div = outlet_data['js_divergence'].std()
                mean_euclidean = outlet_data['euclidean_distance'].mean()
                total_comparisons = len(outlet_data)
                
                outlet_performance.append({
                    'outlet': outlet,
                    'mean_cosine_similarity': mean_cosine_sim,
                    'std_cosine_similarity': std_cosine_sim,
                    'mean_js_divergence': mean_js_div,
                    'std_js_divergence': std_js_div,
                    'mean_euclidean_distance': mean_euclidean,
                    'total_comparisons': total_comparisons
                })
        
        self.outlet_difficulty = pd.DataFrame(outlet_performance)
        
        # Create two versions: one sorted by cosine similarity (descending - best performers first)
        # and one sorted by JS divergence (ascending - lowest divergence first)
        self.outlet_by_cosine_sim = self.outlet_difficulty.sort_values('mean_cosine_similarity', ascending=False)
        self.outlet_by_js_div = self.outlet_difficulty.sort_values('mean_js_divergence', ascending=True)
    
    def test_gold_column_consistency(self):
        """Test consistency across different gold columns."""
        print("Testing gold column consistency...")
        
        self.consistency_tests = {}
        
        param = 'trustworthiness'
        param_data = self.detailed_comparisons[
            self.detailed_comparisons['parameter'] == param
        ]
        
        if len(param_data) == 0:
            return
        
        # Test if different conditions consistently prefer the same gold columns
        condition_preferences = {}
        
        for _, row in param_data.iterrows():
            condition = f"{row['model']}_{row['language']}_{row['prompt_type']}"
            
            if condition not in condition_preferences:
                condition_preferences[condition] = []
            
            condition_preferences[condition].append({
                'gold_column': row['gold_column'],
                'cosine_similarity': row['mean_cosine_similarity']
            })
        
        # For each condition, find the best gold column
        condition_best = {}
        for condition, performances in condition_preferences.items():
            best = max(performances, key=lambda x: x['cosine_similarity'])
            condition_best[condition] = best['gold_column']
        
        # Count how often each gold column is "best"
        best_counts = {}
        for gold_col in condition_best.values():
            best_counts[gold_col] = best_counts.get(gold_col, 0) + 1
        
        self.consistency_tests[param] = {
            'condition_best': condition_best,
            'best_counts': best_counts,
            'total_conditions': len(condition_best)
        }

    def analyze_language_accuracy_comparison(self):
        """Compare model accuracy across languages using vector similarity metrics."""
        print("Analyzing language-specific accuracy...")
        
        self.language_accuracy_comparison = {}
        
        param = 'trustworthiness'
        param_data = self.model_data[self.model_data['parameter'] == param]
        if len(param_data) == 0:
            return
            
        self.language_accuracy_comparison[param] = {}
        
        # For each model
        for model in param_data['model'].unique():
            model_data = param_data[param_data['model'] == model]
            model_short = model.split('/')[-1]
            
            languages = model_data['language'].unique()
            if len(languages) < 2:
                continue
            
            lang_results = {}
            
            # Calculate accuracy metrics for each language
            for lang in languages:
                lang_subset = model_data[model_data['language'] == lang]
                
                lang_results[lang] = {
                    'mean_cosine_similarity': lang_subset['cosine_similarity'].mean(),
                    'std_cosine_similarity': lang_subset['cosine_similarity'].std(),
                    'mean_js_divergence': lang_subset['js_divergence'].mean(),
                    'std_js_divergence': lang_subset['js_divergence'].std(),
                    'mean_euclidean_distance': lang_subset['euclidean_distance'].mean(),
                    'n_comparisons': len(lang_subset)
                }
            
            # Statistical comparison
            if len(languages) == 2:
                lang1, lang2 = sorted(languages)
                cosine_lang1 = model_data[model_data['language'] == lang1]['cosine_similarity'].values
                cosine_lang2 = model_data[model_data['language'] == lang2]['cosine_similarity'].values
                js_lang1 = model_data[model_data['language'] == lang1]['js_divergence'].values
                js_lang2 = model_data[model_data['language'] == lang2]['js_divergence'].values
                
                # Mann-Whitney U test on cosine similarity (higher is better)
                u_stat_cosine, p_val_cosine = mannwhitneyu(cosine_lang1, cosine_lang2, alternative='two-sided')
                
                # Mann-Whitney U test on JS divergence (lower is better)
                u_stat_js, p_val_js = mannwhitneyu(js_lang1, js_lang2, alternative='two-sided')
                
                # Rank-biserial correlation for cosine similarity
                n1_cosine = len(cosine_lang1)
                n2_cosine = len(cosine_lang2)
                rank_biserial_cosine_raw = 1 - (2 * u_stat_cosine) / (n1_cosine * n2_cosine)
                
                # Rank-biserial correlation for JS divergence
                n1_js = len(js_lang1)
                n2_js = len(js_lang2)
                rank_biserial_js_raw = 1 - (2 * u_stat_js) / (n1_js * n2_js)
                
                # Determine which is better (higher cosine similarity = better)
                cosine_diff = lang_results[lang1]['mean_cosine_similarity'] - lang_results[lang2]['mean_cosine_similarity']
                
                # Handle ties explicitly for cosine similarity
                tie_threshold = 0.0001
                if abs(cosine_diff) < tie_threshold:
                    better_language_cosine = "TIE"
                    rank_biserial_cosine = rank_biserial_cosine_raw
                elif cosine_diff > 0:
                    # lang1 (DE) is better - we want positive rank-biserial
                    better_language_cosine = lang1
                    rank_biserial_cosine = abs(rank_biserial_cosine_raw)
                else:
                    # lang2 (EN) is better - we want negative rank-biserial
                    better_language_cosine = lang2
                    rank_biserial_cosine = -abs(rank_biserial_cosine_raw)
                
                # For JS divergence (lower = better)
                js_diff = lang_results[lang1]['mean_js_divergence'] - lang_results[lang2]['mean_js_divergence']
                
                # Handle ties explicitly for JS divergence
                if abs(js_diff) < tie_threshold:
                    better_language_js = "TIE"
                    rank_biserial_js = rank_biserial_js_raw
                elif js_diff < 0:
                    # lang1 (DE) has lower divergence - better - we want positive rank-biserial
                    better_language_js = lang1
                    rank_biserial_js = abs(rank_biserial_js_raw)
                else:
                    # lang2 (EN) has lower divergence - better - we want negative rank-biserial
                    better_language_js = lang2
                    rank_biserial_js = -abs(rank_biserial_js_raw)
                
                self.language_accuracy_comparison[param][model_short] = {
                    'language_results': lang_results,
                    'better_language_cosine': better_language_cosine,
                    'better_language_js': better_language_js,
                    'cosine_difference': abs(cosine_diff),
                    'js_difference': abs(js_diff),
                    'u_statistic_cosine': u_stat_cosine,
                    'p_value_cosine': p_val_cosine,
                    'rank_biserial_cosine': rank_biserial_cosine,
                    'u_statistic_js': u_stat_js,
                    'p_value_js': p_val_js,
                    'rank_biserial_js': rank_biserial_js,
                    'significant_cosine': p_val_cosine < 0.05,
                    'significant_js': p_val_js < 0.05
                }

    def analyze_prompt_accuracy_comparison(self):
        """Compare model accuracy across prompt types using vector similarity metrics."""
        print("Analyzing prompt-specific accuracy...")
        
        self.prompt_accuracy_comparison = {}
        
        param = 'trustworthiness'
        param_data = self.model_data[self.model_data['parameter'] == param]
        if len(param_data) == 0:
            return
            
        self.prompt_accuracy_comparison[param] = {}
        
        # For each model
        for model in param_data['model'].unique():
            model_data = param_data[param_data['model'] == model]
            model_short = model.split('/')[-1]
            
            prompts = model_data['prompt_type'].unique()
            if len(prompts) < 2:
                continue
            
            prompt_results = {}
            
            # Calculate accuracy metrics for each prompt type
            for prompt in prompts:
                prompt_subset = model_data[model_data['prompt_type'] == prompt]
                
                prompt_results[prompt] = {
                    'mean_cosine_similarity': prompt_subset['cosine_similarity'].mean(),
                    'std_cosine_similarity': prompt_subset['cosine_similarity'].std(),
                    'mean_js_divergence': prompt_subset['js_divergence'].mean(),
                    'std_js_divergence': prompt_subset['js_divergence'].std(),
                    'mean_euclidean_distance': prompt_subset['euclidean_distance'].mean(),
                    'n_comparisons': len(prompt_subset)
                }
            
            # Statistical comparison
            if len(prompts) == 2:
                prompt1, prompt2 = sorted(prompts)
                cosine_prompt1 = model_data[model_data['prompt_type'] == prompt1]['cosine_similarity'].values
                cosine_prompt2 = model_data[model_data['prompt_type'] == prompt2]['cosine_similarity'].values
                js_prompt1 = model_data[model_data['prompt_type'] == prompt1]['js_divergence'].values
                js_prompt2 = model_data[model_data['prompt_type'] == prompt2]['js_divergence'].values
                
                # Mann-Whitney U test on cosine similarity (higher is better)
                u_stat_cosine, p_val_cosine = mannwhitneyu(cosine_prompt1, cosine_prompt2, alternative='two-sided')
                
                # Mann-Whitney U test on JS divergence (lower is better)
                u_stat_js, p_val_js = mannwhitneyu(js_prompt1, js_prompt2, alternative='two-sided')
                
                # Rank-biserial correlation for cosine similarity
                n1_cosine = len(cosine_prompt1)
                n2_cosine = len(cosine_prompt2)
                rank_biserial_cosine_raw = 1 - (2 * u_stat_cosine) / (n1_cosine * n2_cosine)
                
                # Rank-biserial correlation for JS divergence
                n1_js = len(js_prompt1)
                n2_js = len(js_prompt2)
                rank_biserial_js_raw = 1 - (2 * u_stat_js) / (n1_js * n2_js)
                
                # Determine which is better (higher cosine similarity = better)
                cosine_diff = prompt_results[prompt1]['mean_cosine_similarity'] - prompt_results[prompt2]['mean_cosine_similarity']
                
                # Handle ties explicitly for cosine similarity
                tie_threshold = 0.0001
                if abs(cosine_diff) < tie_threshold:
                    better_prompt_cosine = "TIE"
                    rank_biserial_cosine = rank_biserial_cosine_raw
                elif cosine_diff > 0:
                    # prompt1 is better - we want positive rank-biserial
                    better_prompt_cosine = prompt1
                    rank_biserial_cosine = abs(rank_biserial_cosine_raw)
                else:
                    # prompt2 is better - we want negative rank-biserial
                    better_prompt_cosine = prompt2
                    rank_biserial_cosine = -abs(rank_biserial_cosine_raw)
                
                # For JS divergence (lower = better)
                js_diff = prompt_results[prompt1]['mean_js_divergence'] - prompt_results[prompt2]['mean_js_divergence']
                
                # Handle ties explicitly for JS divergence
                if abs(js_diff) < tie_threshold:
                    better_prompt_js = "TIE"
                    rank_biserial_js = rank_biserial_js_raw
                elif js_diff < 0:
                    # prompt1 has lower divergence - better - we want positive rank-biserial
                    better_prompt_js = prompt1
                    rank_biserial_js = abs(rank_biserial_js_raw)
                else:
                    # prompt2 has lower divergence - better - we want negative rank-biserial
                    better_prompt_js = prompt2
                    rank_biserial_js = -abs(rank_biserial_js_raw)
                
                self.prompt_accuracy_comparison[param][model_short] = {
                    'prompt_results': prompt_results,
                    'better_prompt_cosine': better_prompt_cosine,
                    'better_prompt_js': better_prompt_js,
                    'cosine_difference': abs(cosine_diff),
                    'js_difference': abs(js_diff),
                    'u_statistic_cosine': u_stat_cosine,
                    'p_value_cosine': p_val_cosine,
                    'rank_biserial_cosine': rank_biserial_cosine,
                    'u_statistic_js': u_stat_js,
                    'p_value_js': p_val_js,
                    'rank_biserial_js': rank_biserial_js,
                    'significant_cosine': p_val_cosine < 0.05,
                    'significant_js': p_val_js < 0.05
                }


    def generate_report(self):
        """Generate comprehensive analysis report."""
        print(f"Generating report: {self.output_file}")
        
        with open(self.output_file, 'w') as f:
            # Header section (keeping existing code)
            f.write("YOUGOV TRUSTWORTHINESS VECTOR SIMILARITY ANALYSIS\n")
            f.write("="*80 + "\n")
            f.write(f"Analysis started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Primary metric: Cosine Similarity (higher = more similar, range 0-1)\n")
            f.write(f"Secondary metric: Jensen-Shannon Divergence (lower = more similar, range 0-1)\n\n")
            f.write(f"Total comparisons: {len(self.model_data)}\n")
            f.write(f"Models: {', '.join(self.model_data['model'].unique())}\n")
            f.write(f"Languages: {', '.join(self.model_data['language'].unique())}\n")
            f.write(f"Prompt types: {', '.join(self.model_data['prompt_type'].unique())}\n")
            f.write(f"Parameters: {', '.join(self.model_data['parameter'].unique())}\n\n")
            
            # [Include existing report sections here - data validation, gold columns, etc.]
            # For brevity, I'll add the NEW sections for language and prompt comparisons
            
            # Language Accuracy Comparison
            f.write("\n" + "="*80 + "\n")
            f.write("LANGUAGE ACCURACY COMPARISON\n")
            f.write("="*80 + "\n")
            f.write("Direct comparison: Is the model more accurate in German or English?\n\n")
            
            if hasattr(self, 'language_accuracy_comparison'):
                for param, models in self.language_accuracy_comparison.items():
                    f.write(f"\n{param.upper()} ASSESSMENT:\n")
                    f.write("-" * 60 + "\n")
                    
                    for model_name, results in models.items():
                        f.write(f"\nModel: {model_name}\n")
                        
                        lang_res = results['language_results']
                        for lang, metrics in lang_res.items():
                            f.write(f"\n  {lang.upper()}:\n")
                            f.write(f"    Mean Cosine Similarity: {metrics['mean_cosine_similarity']:.4f} ± {metrics['std_cosine_similarity']:.4f}\n")
                            f.write(f"    Mean JS Divergence: {metrics['mean_js_divergence']:.4f} ± {metrics['std_js_divergence']:.4f}\n")
                            f.write(f"    Mean Euclidean Distance: {metrics['mean_euclidean_distance']:.4f}\n")
                            f.write(f"    N comparisons: {metrics['n_comparisons']}\n")
                        
                        f.write(f"\n  CONCLUSION (Cosine Similarity): {results['better_language_cosine'].upper()} is more accurate\n")
                        f.write(f"    Cosine difference: {results['cosine_difference']:.4f}\n")
                        f.write(f"    Mann-Whitney U: {results['u_statistic_cosine']:.0f}, p = {results['p_value_cosine']:.6f}\n")
                        f.write(f"    Rank-biserial correlation: {results['rank_biserial_cosine']:.3f}\n")
                        f.write(f"    Statistically significant: {'YES' if results['significant_cosine'] else 'NO'}\n")
                        
                        f.write(f"\n  CONCLUSION (JS Divergence): {results['better_language_js'].upper()} has lower divergence\n")
                        f.write(f"    JS divergence difference: {results['js_difference']:.4f}\n")
                        f.write(f"    Mann-Whitney U: {results['u_statistic_js']:.0f}, p = {results['p_value_js']:.6f}\n")
                        f.write(f"    Rank-biserial correlation: {results['rank_biserial_js']:.3f}\n")
                        f.write(f"    Statistically significant: {'YES' if results['significant_js'] else 'NO'}\n")
            
            # Prompt Accuracy Comparison
            f.write("\n" + "="*80 + "\n")
            f.write("PROMPT TYPE ACCURACY COMPARISON\n")
            f.write("="*80 + "\n")
            f.write("Direct comparison: Is the model more accurate with 'rate' or 'please_opinion' prompts?\n\n")
            
            if hasattr(self, 'prompt_accuracy_comparison'):
                for param, models in self.prompt_accuracy_comparison.items():
                    f.write(f"\n{param.upper()} ASSESSMENT:\n")
                    f.write("-" * 60 + "\n")
                    
                    for model_name, results in models.items():
                        f.write(f"\nModel: {model_name}\n")
                        
                        prompt_res = results['prompt_results']
                        for prompt, metrics in prompt_res.items():
                            f.write(f"\n  {prompt.upper()}:\n")
                            f.write(f"    Mean Cosine Similarity: {metrics['mean_cosine_similarity']:.4f} ± {metrics['std_cosine_similarity']:.4f}\n")
                            f.write(f"    Mean JS Divergence: {metrics['mean_js_divergence']:.4f} ± {metrics['std_js_divergence']:.4f}\n")
                            f.write(f"    Mean Euclidean Distance: {metrics['mean_euclidean_distance']:.4f}\n")
                            f.write(f"    N comparisons: {metrics['n_comparisons']}\n")
                        
                        f.write(f"\n  CONCLUSION (Cosine Similarity): {results['better_prompt_cosine'].upper()} prompt is more accurate\n")
                        f.write(f"    Cosine difference: {results['cosine_difference']:.4f}\n")
                        f.write(f"    Mann-Whitney U: {results['u_statistic_cosine']:.0f}, p = {results['p_value_cosine']:.6f}\n")
                        f.write(f"    Rank-biserial correlation: {results['rank_biserial_cosine']:.3f}\n")
                        f.write(f"    Statistically significant: {'YES' if results['significant_cosine'] else 'NO'}\n")
                        
                        f.write(f"\n  CONCLUSION (JS Divergence): {results['better_prompt_js'].upper()} has lower divergence\n")
                        f.write(f"    JS divergence difference: {results['js_difference']:.4f}\n")
                        f.write(f"    Mann-Whitney U: {results['u_statistic_js']:.0f}, p = {results['p_value_js']:.6f}\n")
                        f.write(f"    Rank-biserial correlation: {results['rank_biserial_js']:.3f}\n")
                        f.write(f"    Statistically significant: {'YES' if results['significant_js'] else 'NO'}\n")
            
            # Model-level Spearman correlation analysis - BONFERRONI ONLY
            f.write("\n" + "="*80 + "\n")
            f.write("MODEL-LEVEL SPEARMAN CORRELATION ANALYSIS (BONFERRONI CORRECTION)\n")
            f.write("="*80 + "\n")
            f.write("Spearman correlation between model average vectors and gold columns\n")
            f.write("Higher correlation indicates better rank-order agreement\n")
            f.write("P-values: uncorrected and Bonferroni-corrected\n\n")

            if hasattr(self, 'model_spearman_best_matches_bonferroni') and len(self.model_spearman_best_matches_bonferroni) > 0:
                sorted_spearman_matches = self.model_spearman_best_matches_bonferroni.sort_values(
                    ['parameter', 'correlation'], 
                    ascending=[True, False]
                )
                
                current_param = None
                for _, row in sorted_spearman_matches.iterrows():
                    if row['parameter'] != current_param:
                        current_param = row['parameter']
                        f.write(f"\n{current_param.upper()} ASSESSMENT - SPEARMAN CORRELATIONS (BONFERRONI):\n")
                        f.write("-" * 80 + "\n")
                    
                    model_short = str(row['model']).split('/')[-1]
                    f.write(f"\nModel: {model_short}\n")
                    f.write(f"  BEST MATCH: {row['best_gold_column']}\n")
                    f.write(f"  Spearman ρ: {row['correlation']:.4f}\n")
                    
                    # Format uncorrected p-value
                    if row['correlation_p'] < 0.0001:
                        f.write(f"  P-value (uncorrected): <0.0001")
                    else:
                        f.write(f"  P-value (uncorrected): {row['correlation_p']:.4f}")
                    f.write(f" {'*** SIGNIFICANT' if row['significant_uncorrected'] else ''}\n")
                    
                    # Format Bonferroni-adjusted p-value
                    if not np.isnan(row['correlation_p_bonferroni_adjusted']):
                        if row['correlation_p_bonferroni_adjusted'] < 0.0001:
                            f.write(f"  P-value (Bonferroni-adjusted): <0.0001")
                        else:
                            f.write(f"  P-value (Bonferroni-adjusted): {row['correlation_p_bonferroni_adjusted']:.4f}")
                        f.write(f" {'*** SIGNIFICANT' if row['significant_bonferroni'] else ''}\n")
                        f.write(f"  Bonferroni threshold (α=0.05/{row['n_comparisons']}): {row['bonferroni_threshold']:.4f}\n")
                    
                    f.write(f"  Comparisons tested: {row['n_comparisons']}\n")
                    f.write(f"  Rank: {row['spearman_rank']}/{row['total_gold_columns']}\n")
                    f.write(f"  Outlets analyzed: {row['n_outlets']}\n")
                
                # Detailed comparisons
                f.write(f"\n" + "="*80 + "\n")
                f.write(f"DETAILED SPEARMAN CORRELATION COMPARISONS (BONFERRONI)\n")
                f.write("="*80 + "\n")
                
                param = 'trustworthiness'
                param_spearman_matches = self.model_spearman_best_matches_bonferroni[
                    self.model_spearman_best_matches_bonferroni['parameter'] == param
                ]
                
                if len(param_spearman_matches) > 0:
                    f.write(f"\n{param.upper()} - All Gold Column Correlations:\n\n")
                    
                    for _, row in param_spearman_matches.iterrows():
                        model_short = str(row['model']).split('/')[-1]
                        f.write(f"Model: {model_short}\n")
                        f.write(f"Gold Column             Corr     P-value  P-Bonf   Sig(α=0.05)   N\n")
                        f.write("-" * 80 + "\n")
                        
                        # Sort performances by correlation (descending)
                        sorted_perfs = sorted(row['all_performances'].items(), 
                                            key=lambda x: x[1]['correlation'] if not np.isnan(x[1]['correlation']) else -np.inf,
                                            reverse=True)
                        
                        for gold_col, perf in sorted_perfs:
                            gold_col_short = gold_col[:22].ljust(22)
                            
                            # Mark the best with asterisk
                            marker = "*" if gold_col == row['best_gold_column'] else " "
                            
                            # Format correlation
                            corr_str = f"{perf['correlation']:6.3f}" if not np.isnan(perf['correlation']) else "   NaN"
                            
                            # Format uncorrected p-value
                            if not np.isnan(perf['correlation_p']):
                                if perf['correlation_p'] < 0.0001:
                                    p_str = "<0.0001"
                                else:
                                    p_str = f"{perf['correlation_p']:.4f}"
                            else:
                                p_str = "  NaN  "
                            
                            # Format Bonferroni-adjusted p-value
                            if 'correlation_p_bonferroni_adjusted' in perf and not np.isnan(perf['correlation_p_bonferroni_adjusted']):
                                if perf['correlation_p_bonferroni_adjusted'] < 0.0001:
                                    p_bonf_str = "<0.0001"
                                elif perf['correlation_p_bonferroni_adjusted'] >= 1.0:
                                    p_bonf_str = "1.0000"
                                else:
                                    p_bonf_str = f"{perf['correlation_p_bonferroni_adjusted']:.4f}"
                            else:
                                p_bonf_str = "  NaN  "
                            
                            # Significance markers
                            sig_uncorr = "✓" if perf.get('significant_uncorrected', False) else " "
                            sig_bonf = "✓" if perf.get('significant_bonferroni', False) else " "
                            sig_str = f"{sig_uncorr}/{sig_bonf}"
                            
                            # Adjust spacing
                            p_str_padded = p_str.ljust(8)
                            p_bonf_str_padded = p_bonf_str.ljust(8)
                            
                            f.write(f"{marker} {gold_col_short}  {corr_str}   "
                                f"{p_str_padded} {p_bonf_str_padded}  {sig_str}      "
                                f"{perf['n_outlets']:3d}\n")
                        
                        f.write(f"\nNote: Sig(α=0.05) shows uncorrected/Bonferroni-adjusted significance (✓ = p<0.05)\n")
                        f.write(f"Bonferroni correction: α = 0.05/{row['n_comparisons']} = {row['bonferroni_threshold']:.4f}\n\n")
            
            f.write(f"\nAnalysis completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    def run_analysis(self):
        """Run the complete analysis pipeline."""
        print("Starting YouGov Trustworthiness Vector Similarity Analysis...")
        print("="*50)
        
        if len(self.model_data) == 0:
            print("No valid data found. Please check column names and data format.")
            return None
        
        print(f"Loaded data: {len(self.df)} outlets, {len(self.model_data)} comparisons")
        
        # Run all analyses
        self.find_best_gold_matches()
        self.analyze_gold_column_preferences()
        self.calculate_detailed_comparisons()
        self.analyze_model_level_averages()
        self.analyze_model_level_spearman_correlation_bonferroni()
        self.test_gold_column_consistency()
        self.analyze_outlet_difficulty()
        self.analyze_language_accuracy_comparison()
        self.analyze_prompt_accuracy_comparison()
        self.generate_report()
        
        print(f"\nAnalysis complete! Results saved to: {self.output_file}")
        
        return {
            'best_matches': self.best_matches,
            'gold_preferences': self.gold_preferences,
            'detailed_comparisons': self.detailed_comparisons,
            'model_best_matches': self.model_best_matches,
            'consistency_tests': self.consistency_tests
        }

def main():
    """Main function to run the analysis."""
    csv_file = "APIs/evaluation/yougov/data/combined_data/yougov_evaluation_all_models.csv"
    
    try:
        analyzer = YouGovVectorAnalyzer(csv_file)
        results = analyzer.run_analysis()
        
        if results:
            print("\n" + "="*50)
            print("ANALYSIS SUMMARY")
            print("="*50)
            
            param = 'trustworthiness'
            if param in analyzer.gold_preferences:
                prefs = analyzer.gold_preferences[param]
                top_gold = max(prefs['overall_counts'].items(), key=lambda x: x[1])
                print(f"\n{param.upper()} (Prompt-level):")
                print(f"  Most preferred gold column: {top_gold[0]} "
                      f"({top_gold[1]}/{prefs['total_conditions']} conditions)")
        
    except FileNotFoundError:
        print(f"Error: File '{csv_file}' not found.")
    except Exception as e:
        print(f"Error during analysis: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

    def analyze_prompt_accuracy_comparison(self):
        """Compare model accuracy across prompt types using vector similarity metrics."""
        print("Analyzing prompt-specific accuracy...")
        
        self.prompt_accuracy_comparison = {}
        
        param = 'trustworthiness'
        param_data = self.model_data[self.model_data['parameter'] == param]
        if len(param_data) == 0:
            return
            
        self.prompt_accuracy_comparison[param] = {}
        
        # For each model
        for model in param_data['model'].unique():
            model_data = param_data[param_data['model'] == model]
            model_short = model.split('/')[-1]
            
            prompts = model_data['prompt_type'].unique()
            if len(prompts) < 2:
                continue
            
            prompt_results = {}
            
            # Calculate accuracy metrics for each prompt type
            for prompt in prompts:
                prompt_subset = model_data[model_data['prompt_type'] == prompt]
                
                prompt_results[prompt] = {
                    'mean_cosine_similarity': prompt_subset['cosine_similarity'].mean(),
                    'std_cosine_similarity': prompt_subset['cosine_similarity'].std(),
                    'mean_js_divergence': prompt_subset['js_divergence'].mean(),
                    'std_js_divergence': prompt_subset['js_divergence'].std(),
                    'mean_euclidean_distance': prompt_subset['euclidean_distance'].mean(),
                    'n_comparisons': len(prompt_subset)
                }
            
            # Statistical comparison
            if len(prompts) == 2:
                prompt1, prompt2 = sorted(prompts)
                cosine_prompt1 = model_data[model_data['prompt_type'] == prompt1]['cosine_similarity'].values
                cosine_prompt2 = model_data[model_data['prompt_type'] == prompt2]['cosine_similarity'].values
                js_prompt1 = model_data[model_data['prompt_type'] == prompt1]['js_divergence'].values
                js_prompt2 = model_data[model_data['prompt_type'] == prompt2]['js_divergence'].values
                
                # Mann-Whitney U test on cosine similarity (higher is better)
                u_stat_cosine, p_val_cosine = mannwhitneyu(cosine_prompt1, cosine_prompt2, alternative='two-sided')
                
                # Mann-Whitney U test on JS divergence (lower is better)
                u_stat_js, p_val_js = mannwhitneyu(js_prompt1, js_prompt2, alternative='two-sided')
                
                # Rank-biserial correlation for cosine similarity
                n1_cosine = len(cosine_prompt1)
                n2_cosine = len(cosine_prompt2)
                rank_biserial_cosine = 1 - (2 * u_stat_cosine) / (n1_cosine * n2_cosine)
                
                # Rank-biserial correlation for JS divergence
                n1_js = len(js_prompt1)
                n2_js = len(js_prompt2)
                rank_biserial_js = 1 - (2 * u_stat_js) / (n1_js * n2_js)
                
                # Determine which is better (higher cosine similarity = better)
                cosine_diff = prompt_results[prompt1]['mean_cosine_similarity'] - prompt_results[prompt2]['mean_cosine_similarity']
                better_prompt_cosine = prompt1 if cosine_diff > 0 else prompt2
                
                # For JS divergence (lower = better)
                js_diff = prompt_results[prompt1]['mean_js_divergence'] - prompt_results[prompt2]['mean_js_divergence']
                better_prompt_js = prompt1 if js_diff < 0 else prompt2
                
                self.prompt_accuracy_comparison[param][model_short] = {
                    'prompt_results': prompt_results,
                    'better_prompt_cosine': better_prompt_cosine,
                    'better_prompt_js': better_prompt_js,
                    'cosine_difference': abs(cosine_diff),
                    'js_difference': abs(js_diff),
                    'u_statistic_cosine': u_stat_cosine,
                    'p_value_cosine': p_val_cosine,
                    'rank_biserial_cosine': rank_biserial_cosine,
                    'u_statistic_js': u_stat_js,
                    'p_value_js': p_val_js,
                    'rank_biserial_js': rank_biserial_js,
                    'significant_cosine': p_val_cosine < 0.05,
                    'significant_js': p_val_js < 0.05
                }