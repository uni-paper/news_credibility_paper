#!/usr/bin/env python3
"""
GOLD LABEL ACCURACY ANALYSIS - MBFC VERSION
================================================================================
This script analyzes how well different prompt scenarios match gold standard labels
for bias and factual reporting assessments across multiple models and conditions.

Author: Claude AI Assistant
Date: 2025-09-27
================================================================================
"""

import pandas as pd
import numpy as np
import scipy.stats as stats
from scipy.stats import kruskal, mannwhitneyu, levene, spearmanr, chi2_contingency
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class MBFCGoldLabelAnalyzer:
    """Analyzes accuracy of model predictions against gold standard labels for MBFC data."""
    
    def __init__(self, csv_file):
        """Initialize with CSV file containing the data."""
        self.df = pd.read_csv(csv_file)
        self.results = {}
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_file = f"mbfc_gold_label_analysis_{self.timestamp}.txt"
        
        # Define gold label columns (single column per parameter for MBFC)
        self.gold_columns = {
            'bias': ['bias_numerical'],
            'factual_reporting': ['factual_reporting_numerical']
        }
        
        # Parse model predictions into structured format
        self._parse_model_predictions()
        
    def _select_best_majority_vote_value(self, majority_vote_str, gold_value):
        """
        Select the best value from majority vote string that matches or is closest to gold value.
        Uses smart tie-breaking: prefer exact match, then closest to gold.
        
        Args:
            majority_vote_str: String containing comma-separated values or single value
            gold_value: The gold standard value to match against
            
        Returns:
            The value from majority_vote_str that best matches gold_value
        """
        try:
            # Handle single values
            if ',' not in str(majority_vote_str):
                return float(majority_vote_str)
            
            # Handle multiple values - smart tie-breaking
            values = [float(x.strip()) for x in str(majority_vote_str).split(',')]
            
            # Prefer exact match first
            if gold_value in values:
                return gold_value
            
            # Otherwise find value with minimum absolute difference to gold_value
            best_value = min(values, key=lambda x: abs(x - gold_value))
            return best_value
            
        except (ValueError, TypeError):
            return np.nan
        
    def validate_data_completeness(self):
        """Validate data completeness and track excluded values."""
        print("Validating data completeness...")
        
        self.data_validation = {
            'bias': {'total_expected': 0, 'excluded': [], 'included': 0},
            'factual_reporting': {'total_expected': 0, 'excluded': [], 'included': 0}
        }
        
        # Model mapping
        model_mapping = {
            'GPT_oss': 'openai/gpt-oss-120b',
            'Llama': 'meta-llama/Llama-3.3-70B-Instruct', 
            'Mistral': 'mistralai/Mixtral-8x7B-Instruct-v0.1'
        }
        
        for _, row in self.df.iterrows():
            outlet = row['id']
            gold_bias = row['bias_numerical']
            gold_factual = row['factual_reporting_numerical']
            
            # Check each possible combination
            for model_prefix, model_name in model_mapping.items():
                for lang in ['de', 'en']:
                    for prompt in ['please_opinion', 'rate']:
                        for param in ['bias', 'factual_reporting']:
                            self.data_validation[param]['total_expected'] += 1
                            
                            col_name = f"{model_prefix}_rating_{prompt}_mbfc_{param}_{lang}_majority_vote"
                            gold_value = gold_bias if param == 'bias' else gold_factual
                            
                            exclusion_reason = None
                            
                            # Check various exclusion reasons
                            if col_name not in self.df.columns:
                                exclusion_reason = "column_missing"
                            elif pd.isna(row[col_name]):
                                exclusion_reason = "predicted_value_na"
                            elif pd.isna(gold_value):
                                exclusion_reason = "gold_label_na"
                            else:
                                try:
                                    predicted_raw = str(row[col_name]).strip()
                                    gold_value_float = float(gold_value)
                                    
                                    # Select best matching value from majority vote
                                    predicted_value = self._select_best_majority_vote_value(
                                        predicted_raw, gold_value_float
                                    )
                                    
                                    # Check for 0 values (no valid predictions)
                                    if predicted_value == 0:
                                        exclusion_reason = "zero_value_no_predictions"
                                    elif pd.isna(predicted_value) or pd.isna(gold_value_float):
                                        exclusion_reason = "conversion_to_na"
                                    else:
                                        # Successfully included
                                        self.data_validation[param]['included'] += 1
                                except (ValueError, TypeError):
                                    exclusion_reason = "conversion_error"
                            
                            if exclusion_reason:
                                self.data_validation[param]['excluded'].append({
                                    'outlet': outlet,
                                    'model': model_name,
                                    'language': lang,
                                    'prompt_type': prompt,
                                    'parameter': param,
                                    'column_name': col_name,
                                    'predicted_value': row[col_name] if col_name in self.df.columns else 'MISSING_COLUMN',
                                    'gold_value': gold_value,
                                    'exclusion_reason': exclusion_reason
                                })
        
    def _parse_model_predictions(self):
        """Parse model prediction columns into structured format."""
        model_data = []
        
        # Model mapping
        model_mapping = {
            'GPT_oss': 'openai/gpt-oss-120b',
            'Llama': 'meta-llama/Llama-3.3-70B-Instruct', 
            'Mistral': 'mistralai/Mixtral-8x7B-Instruct-v0.1'
        }
        
        print("Parsing model predictions...")
        
        for _, row in self.df.iterrows():
            outlet = row['id']
            gold_bias = row['bias_numerical']
            gold_factual = row['factual_reporting_numerical']
            
            # Parse each model's predictions
            for model_prefix, model_name in model_mapping.items():
                for lang in ['de', 'en']:
                    for prompt in ['please_opinion', 'rate']:
                        for param in ['bias', 'factual_reporting']:
                            col_name = f"{model_prefix}_rating_{prompt}_mbfc_{param}_{lang}_majority_vote"
                            
                            if col_name in self.df.columns and pd.notna(row[col_name]):
                                # Convert to numeric, handle multi-value cases
                                try:
                                    predicted_raw = str(row[col_name]).strip()
                                    gold_value = float(gold_bias if param == 'bias' else gold_factual)
                                    
                                    # Select best matching value from majority vote
                                    predicted_value = self._select_best_majority_vote_value(
                                        predicted_raw, gold_value
                                    )
                                    
                                    # Skip 0 values (indicates no valid predictions were made)
                                    if predicted_value == 0:
                                        continue
                                    
                                    # Skip if either value is NaN
                                    if pd.isna(predicted_value) or pd.isna(gold_value):
                                        continue
                                    
                                    # Compare against gold column for this parameter
                                    for gold_col in self.gold_columns[param]:
                                        if gold_col in self.df.columns:
                                            model_data.append({
                                                'outlet': outlet,
                                                'model': model_name,
                                                'language': lang,
                                                'prompt_type': prompt,
                                                'parameter': param,
                                                'gold_column': gold_col,
                                                'predicted': predicted_value,
                                                'predicted_raw': predicted_raw,
                                                'gold_label': gold_value,
                                                'absolute_error': abs(predicted_value - gold_value),
                                                'squared_error': (predicted_value - gold_value) ** 2,
                                                'exact_match': 1 if predicted_value == gold_value else 0
                                            })
                                except (ValueError, TypeError):
                                    # Skip rows where conversion to numeric fails
                                    continue
        
        self.model_data = pd.DataFrame(model_data)
        print(f"Parsed {len(self.model_data)} prediction-gold comparisons")
        
        # Run validation after parsing
        self.validate_data_completeness()
        
    def find_best_gold_matches(self):
        """Find which gold column each prompt condition matches best."""
        print("Finding best gold column matches for each prompt condition...")
        
        best_matches = []
        
        # Group by model, language, prompt_type, and parameter
        grouping_vars = ['model', 'language', 'prompt_type', 'parameter']
        
        for name, group in self.model_data.groupby(grouping_vars):
            model, language, prompt_type, parameter = name
            
            # Calculate accuracy metrics for each gold column
            gold_performances = {}
            
            for gold_col in group['gold_column'].unique():
                gold_subset = group[group['gold_column'] == gold_col]
                
                if len(gold_subset) > 0:
                    mae = gold_subset['absolute_error'].mean()
                    rmse = np.sqrt(gold_subset['squared_error'].mean())
                    exact_match_rate = gold_subset['exact_match'].mean()
                    within_1_accuracy = (gold_subset['absolute_error'] <= 1).mean()
                    
                    # Calculate correlation if we have enough data points
                    if len(gold_subset) > 1:
                        correlation, corr_p = spearmanr(gold_subset['gold_label'], gold_subset['predicted'])
                    else:
                        correlation, corr_p = np.nan, np.nan
                    
                    gold_performances[gold_col] = {
                        'mae': mae,
                        'rmse': rmse,
                        'exact_match_rate': exact_match_rate,
                        'within_1_accuracy': within_1_accuracy,
                        'correlation': correlation,
                        'correlation_p': corr_p,
                        'n_observations': len(gold_subset)
                    }
            
            # Find best performing gold column (lowest MAE)
            if gold_performances:
                best_gold_col = min(gold_performances.keys(), key=lambda x: gold_performances[x]['mae'])
                best_performance = gold_performances[best_gold_col]
                
                # Calculate rank among all gold columns
                mae_values = [perf['mae'] for perf in gold_performances.values()]
                mae_rank = sorted(mae_values).index(best_performance['mae']) + 1
                
                best_matches.append({
                    'model': model,
                    'language': language,
                    'prompt_type': prompt_type,
                    'parameter': parameter,
                    'best_gold_column': best_gold_col,
                    'mae': best_performance['mae'],
                    'rmse': best_performance['rmse'],
                    'exact_match_rate': best_performance['exact_match_rate'],
                    'within_1_accuracy': best_performance['within_1_accuracy'],
                    'correlation': best_performance['correlation'],
                    'correlation_p': best_performance['correlation_p'],
                    'n_observations': best_performance['n_observations'],
                    'mae_rank': mae_rank,
                    'total_gold_columns': len(gold_performances),
                    'all_performances': gold_performances
                })
        
        self.best_matches = pd.DataFrame(best_matches)
    
        
    def analyze_gold_column_preferences(self):
        """Analyze which gold columns are preferred by different conditions."""
        print("Analyzing gold column preferences...")
        
        self.gold_preferences = {}
        
        for param in ['bias', 'factual_reporting']:
            param_matches = self.best_matches[self.best_matches['parameter'] == param]
            
            if len(param_matches) == 0:
                continue
            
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
                    mae = gold_subset['absolute_error'].mean()
                    rmse = np.sqrt(gold_subset['squared_error'].mean())
                    exact_match_rate = gold_subset['exact_match'].mean()
                    within_1_accuracy = (gold_subset['absolute_error'] <= 1).mean()
                    
                    if len(gold_subset) > 1:
                        correlation, corr_p = spearmanr(gold_subset['gold_label'], gold_subset['predicted'])
                    else:
                        correlation, corr_p = np.nan, np.nan
                    
                    detailed_comparisons.append({
                        'model': model,
                        'language': language,
                        'prompt_type': prompt_type,
                        'parameter': parameter,
                        'gold_column': gold_col,
                        'mae': mae,
                        'rmse': rmse,
                        'exact_match_rate': exact_match_rate,
                        'within_1_accuracy': within_1_accuracy,
                        'correlation': correlation,
                        'correlation_p': corr_p,
                        'n_observations': len(gold_subset),
                        'mean_prediction': gold_subset['predicted'].mean(),
                        'mean_gold': gold_subset['gold_label'].mean(),
                        'prediction_std': gold_subset['predicted'].std(),
                        'gold_std': gold_subset['gold_label'].std()
                    })
        
        self.detailed_comparisons = pd.DataFrame(detailed_comparisons)
    
    def analyze_model_level_averages(self):
        """Calculate model-level averages per outlet and find best gold matches."""
        print("Analyzing model-level averages per outlet...")
        
        model_averages = []
        
        # Group by outlet, model, and parameter
        for name, group in self.model_data.groupby(['outlet', 'model', 'parameter']):
            outlet, model, parameter = name
            
            # Calculate average prediction across all prompts for this model/outlet/parameter
            avg_prediction = group['predicted'].mean()
            
            # Now compare this average to all gold columns for this parameter
            # Get the gold values for this outlet
            outlet_row = self.df[self.df['id'] == outlet]
            
            if len(outlet_row) == 0:
                continue
                
            outlet_row = outlet_row.iloc[0]
            
            for gold_col in self.gold_columns[parameter]:
                if gold_col in self.df.columns:
                    gold_value = outlet_row[gold_col]
                    
                    if pd.notna(gold_value):
                        gold_value = float(gold_value)
                        
                        absolute_error = abs(avg_prediction - gold_value)
                        squared_error = (avg_prediction - gold_value) ** 2
                        exact_match = 1 if avg_prediction == gold_value else 0
                        
                        model_averages.append({
                            'outlet': outlet,
                            'model': model,
                            'parameter': parameter,
                            'gold_column': gold_col,
                            'avg_prediction': avg_prediction,
                            'gold_value': gold_value,
                            'absolute_error': absolute_error,
                            'squared_error': squared_error,
                            'exact_match': exact_match,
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
                    mae = gold_subset['absolute_error'].mean()
                    rmse = np.sqrt(gold_subset['squared_error'].mean())
                    exact_match_rate = gold_subset['exact_match'].mean()
                    within_1_accuracy = (gold_subset['absolute_error'] <= 1).mean()
                    
                    # Calculate correlation across outlets
                    if len(gold_subset) > 1:
                        correlation, corr_p = spearmanr(gold_subset['gold_value'], gold_subset['avg_prediction'])
                    else:
                        correlation, corr_p = np.nan, np.nan
                    
                    gold_performances[gold_col] = {
                        'mae': mae,
                        'rmse': rmse,
                        'exact_match_rate': exact_match_rate,
                        'within_1_accuracy': within_1_accuracy,
                        'correlation': correlation,
                        'correlation_p': corr_p,
                        'n_outlets': len(gold_subset)
                    }
            
            # Find best performing gold column
            if gold_performances:
                best_gold_col = min(gold_performances.keys(), key=lambda x: gold_performances[x]['mae'])
                best_performance = gold_performances[best_gold_col]
                
                # Calculate rank
                mae_values = [perf['mae'] for perf in gold_performances.values()]
                mae_rank = sorted(mae_values).index(best_performance['mae']) + 1
                
                self.model_best_matches.append({
                    'model': model,
                    'parameter': parameter,
                    'best_gold_column': best_gold_col,
                    'mae': best_performance['mae'],
                    'rmse': best_performance['rmse'],
                    'exact_match_rate': best_performance['exact_match_rate'],
                    'within_1_accuracy': best_performance['within_1_accuracy'],
                    'correlation': best_performance['correlation'],
                    'correlation_p': best_performance['correlation_p'],
                    'n_outlets': best_performance['n_outlets'],
                    'mae_rank': mae_rank,
                    'total_gold_columns': len(gold_performances),
                    'all_performances': gold_performances
                })
        
        self.model_best_matches = pd.DataFrame(self.model_best_matches)
    
    def test_gold_column_consistency(self):
        """Test consistency across different gold columns."""
        print("Testing gold column consistency...")
        
        self.consistency_tests = {}
        
        for param in ['bias', 'factual_reporting']:
            param_data = self.detailed_comparisons[
                self.detailed_comparisons['parameter'] == param
            ]
            
            if len(param_data) == 0:
                continue
            
            # Test if different conditions consistently prefer the same gold columns
            condition_preferences = {}
            
            for _, row in param_data.iterrows():
                condition = f"{row['model']}_{row['language']}_{row['prompt_type']}"
                
                if condition not in condition_preferences:
                    condition_preferences[condition] = []
                
                condition_preferences[condition].append({
                    'gold_column': row['gold_column'],
                    'mae': row['mae']
                })
            
            # For each condition, find the best gold column
            condition_best = {}
            for condition, performances in condition_preferences.items():
                best = min(performances, key=lambda x: x['mae'])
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
    
    def analyze_outlet_difficulty(self):
        """Analyze which outlets are most difficult to predict accurately."""
        print("Analyzing outlet difficulty...")
        
        outlet_performance = []
        
        # Group by outlet and calculate overall performance across all conditions
        for outlet in self.model_data['outlet'].unique():
            outlet_data = self.model_data[self.model_data['outlet'] == outlet]
            
            if len(outlet_data) > 0:
                # Calculate accuracy metrics
                exact_matches = outlet_data['exact_match'].sum()
                total_predictions = len(outlet_data)
                accuracy = (exact_matches / total_predictions) * 100 if total_predictions > 0 else 0
                avg_error = outlet_data['absolute_error'].mean()
                mae = outlet_data['absolute_error'].mean()
                
                outlet_performance.append({
                    'outlet': outlet,
                    'accuracy': accuracy,
                    'avg_error': avg_error,
                    'mae': mae,
                    'exact_matches': exact_matches,
                    'total_predictions': total_predictions
                })
        
        self.outlet_difficulty = pd.DataFrame(outlet_performance)
        
        # Create two versions: one sorted by accuracy (ascending - worst performers first)
        # and one sorted by MAE (descending - highest error first)
        self.outlet_difficulty_by_accuracy = self.outlet_difficulty.sort_values('accuracy')
        self.outlet_difficulty_by_mae = self.outlet_difficulty.sort_values('mae', ascending=False)
        
    def analyze_language_accuracy_comparison(self):
        """Compare model accuracy across languages to answer: Is the model more accurate in German or English?"""
        print("Analyzing language-specific accuracy...")
        
        self.language_accuracy_comparison = {}
        
        for param in self.gold_columns.keys():
            param_data = self.model_data[self.model_data['parameter'] == param]
            if len(param_data) == 0:
                continue
                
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
                        'mae': lang_subset['absolute_error'].mean(),
                        'rmse': np.sqrt(lang_subset['squared_error'].mean()),
                        'exact_match_rate': lang_subset['exact_match'].mean(),
                        'within_1_accuracy': (lang_subset['absolute_error'] <= 1).mean(),
                        'n_predictions': len(lang_subset)
                    }
                
                # Statistical comparison
                if len(languages) == 2:
                    lang1, lang2 = sorted(languages)
                    errors_lang1 = model_data[model_data['language'] == lang1]['absolute_error'].values
                    errors_lang2 = model_data[model_data['language'] == lang2]['absolute_error'].values
                    
                    # Mann-Whitney U test
                    u_stat, p_val = mannwhitneyu(errors_lang1, errors_lang2, alternative='two-sided')
                    
                    # Rank-biserial correlation (effect size for Mann-Whitney U)
                    n1 = len(errors_lang1)
                    n2 = len(errors_lang2)
                    rank_biserial_raw = 1 - (2 * u_stat) / (n1 * n2)
                    
                    # Determine which is better (LOWER MAE = BETTER)
                    mae_diff = lang_results[lang1]['mae'] - lang_results[lang2]['mae']
                    
                    # Handle ties explicitly (threshold for floating point comparison)
                    tie_threshold = 0.0001
                    if abs(mae_diff) < tie_threshold:
                        better_language = "TIE"
                        rank_biserial = rank_biserial_raw  # Keep as is for tie
                    elif mae_diff < 0:
                        # lang1 (DE) is better - we want positive rank-biserial
                        better_language = lang1
                        rank_biserial = abs(rank_biserial_raw)
                    else:
                        # lang2 (EN) is better - we want negative rank-biserial
                        better_language = lang2
                        rank_biserial = -abs(rank_biserial_raw)
                    
                    self.language_accuracy_comparison[param][model_short] = {
                        'language_results': lang_results,
                        'better_language': better_language,
                        'mae_difference': abs(mae_diff),
                        'u_statistic': u_stat,
                        'p_value': p_val,
                        'rank_biserial': rank_biserial,
                        'significant': p_val < 0.05
                    }

    def analyze_prompt_accuracy_comparison(self):
        """Compare model accuracy across prompt types to answer: Is the model more accurate with rate or opinion prompts?"""
        print("Analyzing prompt-specific accuracy...")
        
        self.prompt_accuracy_comparison = {}
        
        for param in self.gold_columns.keys():
            param_data = self.model_data[self.model_data['parameter'] == param]
            if len(param_data) == 0:
                continue
                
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
                        'mae': prompt_subset['absolute_error'].mean(),
                        'rmse': np.sqrt(prompt_subset['squared_error'].mean()),
                        'exact_match_rate': prompt_subset['exact_match'].mean(),
                        'within_1_accuracy': (prompt_subset['absolute_error'] <= 1).mean(),
                        'n_predictions': len(prompt_subset)
                    }
                
                # Statistical comparison
                if len(prompts) == 2:
                    prompt1, prompt2 = sorted(prompts)
                    errors_prompt1 = model_data[model_data['prompt_type'] == prompt1]['absolute_error'].values
                    errors_prompt2 = model_data[model_data['prompt_type'] == prompt2]['absolute_error'].values
                    
                    # Mann-Whitney U test
                    u_stat, p_val = mannwhitneyu(errors_prompt1, errors_prompt2, alternative='two-sided')
                    
                    # Rank-biserial correlation (effect size for Mann-Whitney U)
                    n1 = len(errors_prompt1)
                    n2 = len(errors_prompt2)
                    rank_biserial_raw = 1 - (2 * u_stat) / (n1 * n2)
                    
                    # Determine which is better (LOWER MAE = BETTER)
                    mae_diff = prompt_results[prompt1]['mae'] - prompt_results[prompt2]['mae']
                    
                    # Handle ties explicitly (threshold for floating point comparison)
                    tie_threshold = 0.0001
                    if abs(mae_diff) < tie_threshold:
                        better_prompt = "TIE"
                        rank_biserial = rank_biserial_raw  # Keep as is for tie
                    elif mae_diff < 0:
                        # prompt1 is better - we want positive rank-biserial
                        better_prompt = prompt1
                        rank_biserial = abs(rank_biserial_raw)
                    else:
                        # prompt2 is better - we want negative rank-biserial
                        better_prompt = prompt2
                        rank_biserial = -abs(rank_biserial_raw)
                    
                    self.prompt_accuracy_comparison[param][model_short] = {
                        'prompt_results': prompt_results,
                        'better_prompt': better_prompt,
                        'mae_difference': abs(mae_diff),
                        'u_statistic': u_stat,
                        'p_value': p_val,
                        'rank_biserial': rank_biserial,
                        'significant': p_val < 0.05
                    }

        
    def generate_confusion_matrices(self):
        """Generate confusion matrices for each parameter."""
        print("Generating confusion matrices...")
        
        self.confusion_matrices = {}
        
        for param in ['bias', 'factual_reporting']:
            param_data = self.model_data[self.model_data['parameter'] == param]
            if len(param_data) == 0:
                continue
            
            predicted_values = param_data['predicted'].round().astype(int)
            actual_values = param_data['gold_label'].round().astype(int)
            
            # Get unique values for both predicted and actual
            all_values = sorted(set(list(predicted_values) + list(actual_values)))
            
            # Create confusion matrix
            confusion_data = []
            
            for actual in all_values:
                row_data = {'Actual': actual}
                actual_mask = actual_values == actual
                
                for predicted in all_values:
                    predicted_mask = predicted_values == predicted
                    count = sum(actual_mask & predicted_mask)
                    row_data[f'{predicted}.0'] = count
                
                # Add row total
                row_data['All'] = sum(actual_mask)
                confusion_data.append(row_data)
            
            # Add column totals
            totals_row = {'Actual': 'All'}
            for predicted in all_values:
                predicted_mask = predicted_values == predicted
                totals_row[f'{predicted}.0'] = sum(predicted_mask)
            totals_row['All'] = len(predicted_values)
            confusion_data.append(totals_row)
            
            confusion_matrix_df = pd.DataFrame(confusion_data)
            confusion_matrix_df = confusion_matrix_df.set_index('Actual')
            
            self.confusion_matrices[param] = confusion_matrix_df
    
    def analyze_model_level_by_country(self):
        """Calculate model-level averages per outlet separated by country (Germany vs USA)."""
        print("Analyzing model-level averages by country...")
        
        # Separate outlets by country based on id prefix
        self.model_averages['country'] = self.model_averages['outlet'].apply(
            lambda x: 'Germany' if x.startswith('germany_') else 'USA' if x.startswith('usa_') else 'Other'
        )
        
        # Find best gold matches for each model/parameter/country combination
        self.model_best_matches_by_country = []
        
        for name, group in self.model_averages.groupby(['model', 'parameter', 'country']):
            model, parameter, country = name
            
            # Skip if country is 'Other'
            if country == 'Other':
                continue
            
            # Calculate performance metrics for each gold column
            gold_performances = {}
            
            for gold_col in group['gold_column'].unique():
                gold_subset = group[group['gold_column'] == gold_col]
                
                if len(gold_subset) > 0:
                    mae = gold_subset['absolute_error'].mean()
                    rmse = np.sqrt(gold_subset['squared_error'].mean())
                    exact_match_rate = gold_subset['exact_match'].mean()
                    within_1_accuracy = (gold_subset['absolute_error'] <= 1).mean()
                    
                    # Calculate correlation across outlets
                    if len(gold_subset) > 1:
                        correlation, corr_p = spearmanr(gold_subset['gold_value'], gold_subset['avg_prediction'])
                    else:
                        correlation, corr_p = np.nan, np.nan
                    
                    gold_performances[gold_col] = {
                        'mae': mae,
                        'rmse': rmse,
                        'exact_match_rate': exact_match_rate,
                        'within_1_accuracy': within_1_accuracy,
                        'correlation': correlation,
                        'correlation_p': corr_p,
                        'n_outlets': len(gold_subset)
                    }
            
            # Find best performing gold column
            if gold_performances:
                best_gold_col = min(gold_performances.keys(), key=lambda x: gold_performances[x]['mae'])
                best_performance = gold_performances[best_gold_col]
                
                # Calculate rank
                mae_values = [perf['mae'] for perf in gold_performances.values()]
                mae_rank = sorted(mae_values).index(best_performance['mae']) + 1
                
                self.model_best_matches_by_country.append({
                    'model': model,
                    'parameter': parameter,
                    'country': country,
                    'best_gold_column': best_gold_col,
                    'mae': best_performance['mae'],
                    'rmse': best_performance['rmse'],
                    'exact_match_rate': best_performance['exact_match_rate'],
                    'within_1_accuracy': best_performance['within_1_accuracy'],
                    'correlation': best_performance['correlation'],
                    'correlation_p': best_performance['correlation_p'],
                    'n_outlets': best_performance['n_outlets'],
                    'mae_rank': mae_rank,
                    'total_gold_columns': len(gold_performances),
                    'all_performances': gold_performances
                })
        
        self.model_best_matches_by_country = pd.DataFrame(self.model_best_matches_by_country)

    def analyze_model_level_spearman_correlation_bonferroni(self):
        """Calculate Spearman correlation between model-level averages and gold columns.
        Returns correlations with both uncorrected and Bonferroni-corrected p-values.
        """
        print("Analyzing model-level Spearman correlations with Bonferroni correction...")
        
        model_correlations = []
        
        # Group by outlet, model, and parameter
        for name, group in self.model_averages.groupby(['outlet', 'model', 'parameter']):
            outlet, model, parameter = name
            
            # Get the gold values for this outlet
            outlet_row = self.df[self.df['id'] == outlet]
            
            if len(outlet_row) == 0:
                continue
                
            outlet_row = outlet_row.iloc[0]
            
            # Get the average prediction for this model/outlet/parameter
            avg_prediction = group['avg_prediction'].iloc[0]
            
            # Store data for correlation calculation
            for gold_col in self.gold_columns[parameter]:
                if gold_col in self.df.columns:
                    gold_value = outlet_row[gold_col]
                    
                    if pd.notna(gold_value):
                        model_correlations.append({
                            'outlet': outlet,
                            'model': model,
                            'parameter': parameter,
                            'gold_column': gold_col,
                            'avg_prediction': avg_prediction,
                            'gold_value': float(gold_value),
                            'n_prompts_averaged': group['n_prompts_averaged'].iloc[0]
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
                    # Calculate single Spearman correlation across all outlets
                    spearman_corr, spearman_p = spearmanr(
                        gold_subset['gold_value'], 
                        gold_subset['avg_prediction']
                    )
                    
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


    def analyze_model_level_spearman_correlation_bonferroni_by_country(self):
        """Calculate Spearman correlation between model-level averages and gold columns,
        separated by country (Germany vs USA).
        Returns correlations with both uncorrected and Bonferroni-corrected p-values.
        """
        print("Analyzing model-level Spearman correlations by country with Bonferroni correction...")
        
        # Add country classification to model_averages if not already present
        if 'country' not in self.model_averages.columns:
            self.model_averages['country'] = self.model_averages['outlet'].apply(
                lambda x: 'Germany' if x.startswith('germany_') else 'USA' if x.startswith('usa_') else 'Other'
            )
        
        model_correlations = []
        
        # Group by outlet, model, parameter, and country
        for name, group in self.model_averages.groupby(['outlet', 'model', 'parameter', 'country']):
            outlet, model, parameter, country = name
            
            # Skip 'Other' country
            if country == 'Other':
                continue
            
            # Get the gold values for this outlet
            outlet_row = self.df[self.df['id'] == outlet]
            
            if len(outlet_row) == 0:
                continue
                
            outlet_row = outlet_row.iloc[0]
            
            # Get the average prediction for this model/outlet/parameter
            avg_prediction = group['avg_prediction'].iloc[0]
            
            # Store data for correlation calculation
            for gold_col in self.gold_columns[parameter]:
                if gold_col in self.df.columns:
                    gold_value = outlet_row[gold_col]
                    
                    if pd.notna(gold_value):
                        model_correlations.append({
                            'outlet': outlet,
                            'model': model,
                            'parameter': parameter,
                            'country': country,
                            'gold_column': gold_col,
                            'avg_prediction': avg_prediction,
                            'gold_value': float(gold_value),
                            'n_prompts_averaged': group['n_prompts_averaged'].iloc[0]
                        })
        
        self.model_spearman_correlations_bonferroni_by_country = pd.DataFrame(model_correlations)
        
        # Find best gold matches for each model/parameter/country combination
        self.model_spearman_best_matches_bonferroni_by_country = []
        
        for name, group in self.model_spearman_correlations_bonferroni_by_country.groupby(['model', 'parameter', 'country']):
            model, parameter, country = name
            
            # Calculate performance metrics for each gold column
            gold_performances = {}
            p_values_for_bonferroni = []
            gold_cols_order = []
            
            for gold_col in group['gold_column'].unique():
                gold_subset = group[group['gold_column'] == gold_col]
                
                if len(gold_subset) > 1:  # Need at least 2 outlets for correlation
                    # Calculate single Spearman correlation across all outlets in this country
                    spearman_corr, spearman_p = spearmanr(
                        gold_subset['gold_value'], 
                        gold_subset['avg_prediction']
                    )
                    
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
                    
                    self.model_spearman_best_matches_bonferroni_by_country.append({
                        'model': model,
                        'parameter': parameter,
                        'country': country,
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
        
        self.model_spearman_best_matches_bonferroni_by_country = pd.DataFrame(self.model_spearman_best_matches_bonferroni_by_country)
        
        print(f"Calculated Spearman correlations for {len(self.model_spearman_correlations_bonferroni_by_country)} model-outlet-gold combinations by country")
        print(f"Applied Bonferroni correction across multiple gold column comparisons")
    
    def generate_report(self):
        """Generate comprehensive analysis report."""
        print(f"Generating report: {self.output_file}")
        
        with open(self.output_file, 'w') as f:
            # Header
            f.write("MBFC GOLD LABEL ACCURACY ANALYSIS\n")
            f.write("="*80 + "\n")
            f.write(f"Analysis started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total comparisons: {len(self.model_data)}\n")
            f.write(f"Models: {', '.join(self.model_data['model'].unique())}\n")
            f.write(f"Languages: {', '.join(self.model_data['language'].unique())}\n")
            f.write(f"Prompt types: {', '.join(self.model_data['prompt_type'].unique())}\n")
            f.write(f"Parameters: {', '.join(self.model_data['parameter'].unique())}\n\n")
            
            # Data validation summary
            f.write("="*80 + "\n")
            f.write("DATA VALIDATION SUMMARY\n")
            f.write("="*80 + "\n")
            
            for param in ['bias', 'factual_reporting']:
                validation = self.data_validation[param]
                f.write(f"\n{param.upper()} Parameter:\n")
                f.write("-" * 40 + "\n")
                f.write(f"Expected total predictions: {validation['total_expected']}\n")
                f.write(f"Successfully included: {validation['included']}\n")
                f.write(f"Excluded predictions: {len(validation['excluded'])}\n")
                f.write(f"Data completeness: {validation['included']/validation['total_expected']*100:.1f}%\n")
                
                # Count exclusion reasons
                if validation['excluded']:
                    exclusion_counts = {}
                    for excluded in validation['excluded']:
                        reason = excluded['exclusion_reason']
                        exclusion_counts[reason] = exclusion_counts.get(reason, 0) + 1
                    
                    f.write(f"\nExclusion reasons:\n")
                    for reason, count in exclusion_counts.items():
                        f.write(f"  {reason}: {count} cases\n")
                    
                    # Show examples of exclusions
                    f.write(f"\nFirst 10 excluded cases:\n")
                    for i, excluded in enumerate(validation['excluded'][:10]):
                        f.write(f"  {i+1}. {excluded['outlet']} | {excluded['model'].split('/')[-1]} | "
                               f"{excluded['language']} | {excluded['prompt_type']} | "
                               f"Reason: {excluded['exclusion_reason']}\n")
                    
                    if len(validation['excluded']) > 10:
                        f.write(f"  ... and {len(validation['excluded'])-10} more\n")
            
            # Gold columns overview
            f.write("\n" + "="*80 + "\n")
            f.write("GOLD LABEL COLUMNS\n")
            f.write("="*80 + "\n")
            for param, columns in self.gold_columns.items():
                f.write(f"\n{param.upper()} gold columns:\n")
                for i, col in enumerate(columns, 1):
                    f.write(f"  {i}. {col}\n")
            
            # Best matches summary
            f.write("\n" + "="*80 + "\n")
            f.write("BEST GOLD COLUMN MATCHES BY CONDITION\n")
            f.write("="*80 + "\n")
            
            # Sort by parameter, then by MAE
            sorted_matches = self.best_matches.sort_values(['parameter', 'mae'])
            
            current_param = None
            for _, row in sorted_matches.iterrows():
                if row['parameter'] != current_param:
                    current_param = row['parameter']
                    f.write(f"\n{current_param.upper()} ASSESSMENT:\n")
                    f.write("-" * 60 + "\n")
                
                model_short = str(row['model']).split('/')[-1]
                f.write(f"\nCondition: {model_short} | {row['language']} | {row['prompt_type']}\n")
                f.write(f"  BEST MATCH: {row['best_gold_column']}\n")
                f.write(f"  MAE: {row['mae']:.4f} (rank {row['mae_rank']}/{row['total_gold_columns']})\n")
                f.write(f"  RMSE: {row['rmse']:.4f}\n")
                f.write(f"  Exact match rate: {row['exact_match_rate']:.4f}\n")
                f.write(f"  Within-1 accuracy: {row['within_1_accuracy']:.4f}\n")
                f.write(f"  Correlation: r = {row['correlation']:.4f}, p = {row['correlation_p']:.6f}\n")
                f.write(f"  Observations: {row['n_observations']}\n")
            
            # Gold column preference analysis
            f.write("\n" + "="*80 + "\n")
            f.write("GOLD COLUMN PREFERENCE ANALYSIS\n")
            f.write("="*80 + "\n")
            
            for param, preferences in self.gold_preferences.items():
                f.write(f"\n{param.upper()} - OVERALL PREFERENCES:\n")
                f.write("-" * 40 + "\n")
                
                total_conditions = preferences['total_conditions']
                f.write(f"Total conditions analyzed: {total_conditions}\n\n")
                
                # Overall counts
                f.write("Gold column popularity (times selected as best):\n")
                sorted_counts = sorted(preferences['overall_counts'].items(), 
                                     key=lambda x: x[1], reverse=True)
                
                for i, (gold_col, count) in enumerate(sorted_counts, 1):
                    percentage = (count / total_conditions) * 100
                    f.write(f"  {i}. {gold_col}: {count}/{total_conditions} ({percentage:.1f}%)\n")
                
                # By model
                f.write(f"\nPreferences by MODEL:\n")
                for model, model_prefs in preferences['by_model'].items():
                    model_short = str(model).split('/')[-1]
                    f.write(f"  {model_short}:\n")
                    for gold_col, count in sorted(model_prefs.items(), key=lambda x: x[1], reverse=True):
                        f.write(f"    {gold_col}: {count}\n")
                
                # By language
                f.write(f"\nPreferences by LANGUAGE:\n")
                for lang, lang_prefs in preferences['by_language'].items():
                    f.write(f"  {lang}:\n")
                    for gold_col, count in sorted(lang_prefs.items(), key=lambda x: x[1], reverse=True):
                        f.write(f"    {gold_col}: {count}\n")
                
                # By prompt type
                f.write(f"\nPreferences by PROMPT TYPE:\n")
                for prompt, prompt_prefs in preferences['by_prompt_type'].items():
                    f.write(f"  {prompt}:\n")
                    for gold_col, count in sorted(prompt_prefs.items(), key=lambda x: x[1], reverse=True):
                        f.write(f"    {gold_col}: {count}\n")
            
            # Detailed comparison matrix
            f.write("\n" + "="*80 + "\n")
            f.write("DETAILED COMPARISON MATRIX\n")
            f.write("="*80 + "\n")
            
            for param in ['bias', 'factual_reporting']:
                param_comparisons = self.detailed_comparisons[
                    self.detailed_comparisons['parameter'] == param
                ]
                
                if len(param_comparisons) == 0:
                    continue
                
                f.write(f"\n{param.upper()} - ALL CONDITION vs GOLD COLUMN COMPARISONS:\n")
                f.write("-" * 70 + "\n")
                
                # Group by condition
                for name, group in param_comparisons.groupby(['model', 'language', 'prompt_type']):
                    model, language, prompt_type = name
                    model_short = str(model).split('/')[-1]
                    
                    f.write(f"\nCondition: {model_short} | {language} | {prompt_type}\n")
                    f.write("Gold Column                    MAE     RMSE   ExMatch  Corr    N\n")
                    f.write("-" * 65 + "\n")
                    
                    # Sort by MAE
                    sorted_group = group.sort_values('mae')
                    
                    for _, row in sorted_group.iterrows():
                        gold_col_short = row['gold_column'][:25].ljust(25)
                        
                        # Mark the best (lowest MAE) with asterisk
                        marker = "*" if row['mae'] == sorted_group['mae'].min() else " "
                        
                        f.write(f"{marker} {gold_col_short} {row['mae']:6.3f}  "
                               f"{row['rmse']:6.3f}  {row['exact_match_rate']:6.3f}  "
                               f"{row['correlation']:6.3f}  {row['n_observations']:3.0f}\n")
            
            # Model-level averages analysis
            f.write("\n" + "="*80 + "\n")
            f.write("MODEL-LEVEL AVERAGE ANALYSIS\n")
            f.write("="*80 + "\n")
            f.write("Analysis of model averages across all prompts per outlet\n\n")
            
            if hasattr(self, 'model_best_matches') and len(self.model_best_matches) > 0:
                # Sort by parameter, then by MAE
                sorted_model_matches = self.model_best_matches.sort_values(['parameter', 'mae'])
                
                current_param = None
                for _, row in sorted_model_matches.iterrows():
                    if row['parameter'] != current_param:
                        current_param = row['parameter']
                        f.write(f"\n{current_param.upper()} ASSESSMENT - MODEL AVERAGES:\n")
                        f.write("-" * 60 + "\n")
                    
                    model_short = str(row['model']).split('/')[-1]
                    f.write(f"\nModel: {model_short}\n")
                    f.write(f"  BEST MATCH: {row['best_gold_column']}\n")
                    f.write(f"  MAE: {row['mae']:.4f} (rank {row['mae_rank']}/{row['total_gold_columns']})\n")
                    f.write(f"  RMSE: {row['rmse']:.4f}\n")
                    f.write(f"  Exact match rate: {row['exact_match_rate']:.4f}\n")
                    f.write(f"  Within-1 accuracy: {row['within_1_accuracy']:.4f}\n")
                    f.write(f"  Correlation: r = {row['correlation']:.4f}, p = {row['correlation_p']:.6f}\n")
                    f.write(f"  Outlets analyzed: {row['n_outlets']}\n")
                
                # Model-level performance comparison
                f.write(f"\nMODEL-LEVEL PERFORMANCE COMPARISON:\n")
                f.write("-" * 50 + "\n")
                
                for param in ['bias', 'factual_reporting']:
                    param_model_matches = self.model_best_matches[
                        self.model_best_matches['parameter'] == param
                    ]
                    
                    if len(param_model_matches) > 0:
                        f.write(f"\n{param.upper()} - Model Ranking (by MAE):\n")
                        
                        # Sort by MAE
                        sorted_models = param_model_matches.sort_values('mae')
                        
                        for rank, (_, row) in enumerate(sorted_models.iterrows(), 1):
                            model_short = str(row['model']).split('/')[-1]
                            f.write(f"  {rank}. {model_short}: MAE = {row['mae']:.4f}, "
                                   f"Best gold: {row['best_gold_column']}\n")
                
                # Detailed model-level comparisons
                f.write(f"\nDETAILED MODEL-LEVEL COMPARISONS:\n")
                f.write("-" * 50 + "\n")
                
                for param in ['bias', 'factual_reporting']:
                    param_model_matches = self.model_best_matches[
                        self.model_best_matches['parameter'] == param
                    ]
                    
                    if len(param_model_matches) > 0:
                        f.write(f"\n{param.upper()} - All Gold Column Performances:\n")
                        
                        for _, row in param_model_matches.iterrows():
                            model_short = str(row['model']).split('/')[-1]
                            f.write(f"\nModel: {model_short}\n")
                            f.write("Gold Column                    MAE     RMSE   ExMatch  Corr    N\n")
                            f.write("-" * 65 + "\n")
                            
                            # Sort performances by MAE
                            sorted_perfs = sorted(row['all_performances'].items(), 
                                                key=lambda x: x[1]['mae'])
                            
                            for gold_col, perf in sorted_perfs:
                                gold_col_short = gold_col[:25].ljust(25)
                                
                                # Mark the best (lowest MAE) with asterisk
                                marker = "*" if gold_col == row['best_gold_column'] else " "
                                
                                f.write(f"{marker} {gold_col_short} {perf['mae']:6.3f}  "
                                       f"{perf['rmse']:6.3f}  {perf['exact_match_rate']:6.3f}  "
                                       f"{perf['correlation']:6.3f}  {perf['n_outlets']:3.0f}\n")
            
            # Model-level averages by country
            f.write("\n" + "="*80 + "\n")
            f.write("MODEL-LEVEL AVERAGE ANALYSIS BY COUNTRY\n")
            f.write("="*80 + "\n")
            f.write("Analysis of model averages across all prompts per outlet, separated by country\n\n")

            if hasattr(self, 'model_best_matches_by_country') and len(self.model_best_matches_by_country) > 0:
                # Sort by parameter, country, then by MAE
                sorted_country_matches = self.model_best_matches_by_country.sort_values(['parameter', 'country', 'mae'])
                
                current_param = None
                current_country = None
                for _, row in sorted_country_matches.iterrows():
                    if row['parameter'] != current_param:
                        current_param = row['parameter']
                        f.write(f"\n{current_param.upper()} ASSESSMENT - BY COUNTRY:\n")
                        f.write("=" * 60 + "\n")
                    
                    if row['country'] != current_country:
                        current_country = row['country']
                        f.write(f"\n{current_country.upper()} OUTLETS:\n")
                        f.write("-" * 60 + "\n")
                    
                    model_short = str(row['model']).split('/')[-1]
                    f.write(f"\nModel: {model_short}\n")
                    f.write(f"  BEST MATCH: {row['best_gold_column']}\n")
                    f.write(f"  MAE: {row['mae']:.4f} (rank {row['mae_rank']}/{row['total_gold_columns']})\n")
                    f.write(f"  RMSE: {row['rmse']:.4f}\n")
                    f.write(f"  Exact match rate: {row['exact_match_rate']:.4f}\n")
                    f.write(f"  Within-1 accuracy: {row['within_1_accuracy']:.4f}\n")
                    f.write(f"  Correlation: r = {row['correlation']:.4f}, p = {row['correlation_p']:.6f}\n")
                    f.write(f"  Outlets analyzed: {row['n_outlets']}\n")
                
                # Country comparison
                f.write(f"\nCOUNTRY PERFORMANCE COMPARISON:\n")
                f.write("=" * 60 + "\n")
                
                for param in ['bias', 'factual_reporting']:
                    param_country_matches = self.model_best_matches_by_country[
                        self.model_best_matches_by_country['parameter'] == param
                    ]
                    
                    if len(param_country_matches) > 0:
                        f.write(f"\n{param.upper()}:\n")
                        f.write("-" * 50 + "\n")
                        
                        # For each model, compare Germany vs USA
                        for model in param_country_matches['model'].unique():
                            model_data = param_country_matches[param_country_matches['model'] == model]
                            model_short = str(model).split('/')[-1]
                            
                            f.write(f"\n{model_short}:\n")
                            
                            for country in ['Germany', 'USA']:
                                country_data = model_data[model_data['country'] == country]
                                if len(country_data) > 0:
                                    row = country_data.iloc[0]
                                    f.write(f"  {country}: MAE = {row['mae']:.4f}, Best gold: {row['best_gold_column']}\n")
                
                # Detailed country-level comparisons
                f.write(f"\nDETAILED MODEL-LEVEL COMPARISONS BY COUNTRY:\n")
                f.write("=" * 60 + "\n")
                
                for param in ['bias', 'factual_reporting']:
                    param_country_matches = self.model_best_matches_by_country[
                        self.model_best_matches_by_country['parameter'] == param
                    ]
                    
                    if len(param_country_matches) > 0:
                        f.write(f"\n{param.upper()} - All Gold Column Performances by Country:\n")
                        
                        for country in ['Germany', 'USA']:
                            country_data = param_country_matches[param_country_matches['country'] == country]
                            
                            if len(country_data) > 0:
                                f.write(f"\n{country.upper()} OUTLETS:\n")
                                f.write("-" * 60 + "\n")
                                
                                for _, row in country_data.iterrows():
                                    model_short = str(row['model']).split('/')[-1]
                                    f.write(f"\nModel: {model_short}\n")
                                    f.write("Gold Column                    MAE     RMSE   ExMatch  Corr    N\n")
                                    f.write("-" * 65 + "\n")
                                    
                                    # Sort performances by MAE
                                    sorted_perfs = sorted(row['all_performances'].items(), 
                                                        key=lambda x: x[1]['mae'])
                                    
                                    for gold_col, perf in sorted_perfs:
                                        gold_col_short = gold_col[:25].ljust(25)
                                        
                                        # Mark the best (lowest MAE) with asterisk
                                        marker = "*" if gold_col == row['best_gold_column'] else " "
                                        
                                        f.write(f"{marker} {gold_col_short} {perf['mae']:6.3f}  "
                                            f"{perf['rmse']:6.3f}  {perf['exact_match_rate']:6.3f}  "
                                            f"{perf['correlation']:6.3f}  {perf['n_outlets']:3.0f}\n")


            # Consistency analysis
            f.write("\n" + "="*80 + "\n")
            f.write("GOLD COLUMN CONSISTENCY ANALYSIS\n")
            f.write("="*80 + "\n")
            
            for param in ['bias', 'factual_reporting']:
                if param in self.consistency_tests:
                    consistency = self.consistency_tests[param]
                    f.write(f"\n{param.upper()} - CONSISTENCY ACROSS CONDITIONS:\n")
                    f.write("-" * 50 + "\n")
                    
                    f.write(f"Total conditions: {consistency['total_conditions']}\n")
                    
                    f.write(f"\nGold columns ranked by 'best match' frequency:\n")
                    sorted_best = sorted(consistency['best_counts'].items(), 
                                       key=lambda x: x[1], reverse=True)
                    
                    for i, (gold_col, count) in enumerate(sorted_best, 1):
                        percentage = (count / consistency['total_conditions']) * 100
                        f.write(f"  {i}. {gold_col}: {count}/{consistency['total_conditions']} "
                               f"({percentage:.1f}%)\n")
                    
                    f.write(f"\nDetailed condition preferences:\n")
                    for condition, best_gold in consistency['condition_best'].items():
                        f.write(f"  {condition}: {best_gold}\n")
            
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
                            f.write(f"    MAE: {metrics['mae']:.4f}\n")
                            f.write(f"    RMSE: {metrics['rmse']:.4f}\n")
                            f.write(f"    Exact match rate: {metrics['exact_match_rate']:.4f}\n")
                            f.write(f"    Within-1 accuracy: {metrics['within_1_accuracy']:.4f}\n")
                            f.write(f"    N predictions: {metrics['n_predictions']}\n")
                        
                        f.write(f"\n  CONCLUSION: {results['better_language'].upper()} is more accurate\n")
                        f.write(f"    MAE difference: {results['mae_difference']:.4f}\n")
                        f.write(f"    Mann-Whitney U: {results['u_statistic']:.0f}, p = {results['p_value']:.6f}\n")
                        f.write(f"    rank-biserial: {results['rank_biserial']:.3f}\n")
                        f.write(f"    Statistically significant: {'YES' if results['significant'] else 'NO'}\n")
            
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
                            f.write(f"    MAE: {metrics['mae']:.4f}\n")
                            f.write(f"    RMSE: {metrics['rmse']:.4f}\n")
                            f.write(f"    Exact match rate: {metrics['exact_match_rate']:.4f}\n")
                            f.write(f"    Within-1 accuracy: {metrics['within_1_accuracy']:.4f}\n")
                            f.write(f"    N predictions: {metrics['n_predictions']}\n")
                        
                        f.write(f"\n  CONCLUSION: {results['better_prompt'].upper()} prompt is more accurate\n")
                        f.write(f"    MAE difference: {results['mae_difference']:.4f}\n")
                        f.write(f"    Mann-Whitney U: {results['u_statistic']:.0f}, p = {results['p_value']:.6f}\n")
                        f.write(f"    rank-biserial: {results['rank_biserial']:.3f}\n")
                        f.write(f"    Statistically significant: {'YES' if results['significant'] else 'NO'}\n")
            
            # Outlet Difficulty Analysis
            f.write("\n" + "="*80 + "\n")
            f.write("OUTLET DIFFICULTY ANALYSIS\n")
            f.write("="*80 + "\n")
            
            if hasattr(self, 'outlet_difficulty'):
                f.write(f"\nOUTLET RANKING BY ACCURACY (lowest to highest):\n")
                f.write("-" * 70 + "\n")
                
                for rank, (_, row) in enumerate(self.outlet_difficulty_by_accuracy.iterrows(), 1):
                    f.write(f"{rank:2d}. {row['outlet']:<30} "
                           f"{row['accuracy']:5.1f}% accuracy, "
                           f"{row['avg_error']:.2f} avg error "
                           f"({row['exact_matches']:2d}/{row['total_predictions']:2d})\n")
                
                f.write(f"\nOUTLET RANKING BY MAE (highest to lowest error):\n")
                f.write("-" * 70 + "\n")
                
                for rank, (_, row) in enumerate(self.outlet_difficulty_by_mae.iterrows(), 1):
                    f.write(f"{rank:2d}. {row['outlet']:<30} "
                           f"MAE: {row['mae']:.3f}, "
                           f"{row['accuracy']:5.1f}% accuracy "
                           f"({row['exact_matches']:2d}/{row['total_predictions']:2d})\n")
                
                # Summary statistics
                f.write(f"\nSUMMARY STATISTICS:\n")
                f.write("-" * 30 + "\n")
                f.write(f"Total outlets analyzed: {len(self.outlet_difficulty)}\n")
                f.write(f"Mean accuracy: {self.outlet_difficulty['accuracy'].mean():.1f}%\n")
                f.write(f"Median accuracy: {self.outlet_difficulty['accuracy'].median():.1f}%\n")
                f.write(f"Mean MAE: {self.outlet_difficulty['mae'].mean():.3f}\n")
                f.write(f"Median MAE: {self.outlet_difficulty['mae'].median():.3f}\n")
                
                # Best and worst performers
                best_outlet_acc = self.outlet_difficulty_by_accuracy.iloc[-1]
                worst_outlet_acc = self.outlet_difficulty_by_accuracy.iloc[0]
                best_outlet_mae = self.outlet_difficulty_by_mae.iloc[-1]
                worst_outlet_mae = self.outlet_difficulty_by_mae.iloc[0]
                
                f.write(f"\nBEST PERFORMERS:\n")
                f.write(f"  By accuracy: {best_outlet_acc['outlet']} ({best_outlet_acc['accuracy']:.1f}%, MAE: {best_outlet_acc['mae']:.3f})\n")
                f.write(f"  By MAE: {best_outlet_mae['outlet']} (MAE: {best_outlet_mae['mae']:.3f}, {best_outlet_mae['accuracy']:.1f}% accuracy)\n")
                
                f.write(f"\nWORST PERFORMERS:\n")
                f.write(f"  By accuracy: {worst_outlet_acc['outlet']} ({worst_outlet_acc['accuracy']:.1f}%, MAE: {worst_outlet_acc['mae']:.3f})\n")
                f.write(f"  By MAE: {worst_outlet_mae['outlet']} (MAE: {worst_outlet_mae['mae']:.3f}, {worst_outlet_mae['accuracy']:.1f}% accuracy)\n")
                        
            # Model performance ranking
            f.write("\n" + "="*80 + "\n")
            f.write("MODEL PERFORMANCE RANKING (by best MAE)\n")
            f.write("="*80 + "\n")
            
            for param in ['bias', 'factual_reporting']:
                param_matches = self.best_matches[self.best_matches['parameter'] == param]
                
                if len(param_matches) > 0:
                    f.write(f"\n{param.upper()} ASSESSMENT:\n")
                    f.write("-" * 40 + "\n")
                    
                    # Group by model and get average best MAE
                    model_performance = param_matches.groupby('model')['mae'].mean().sort_values()
                    
                    for rank, (model, avg_mae) in enumerate(model_performance.items(), 1):
                        model_short = str(model).split('/')[-1]
                        f.write(f"  {rank}. {model_short}: Average MAE = {avg_mae:.4f}\n")
            

            # Model-level Spearman correlation analysis - BONFERRONI
            f.write("\n" + "="*80 + "\n")
            f.write("MODEL-LEVEL SPEARMAN CORRELATION ANALYSIS (BONFERRONI CORRECTION)\n")
            f.write("="*80 + "\n")
            f.write("Spearman correlation between model averages and gold columns\n")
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
                
                for param in ['bias', 'factual_reporting']:
                    param_spearman_matches = self.model_spearman_best_matches_bonferroni[
                        self.model_spearman_best_matches_bonferroni['parameter'] == param
                    ]
                    
                    if len(param_spearman_matches) > 0:
                        f.write(f"\n{param.upper()} - All Gold Column Correlations:\n\n")
                        
                        for _, row in param_spearman_matches.iterrows():
                            model_short = str(row['model']).split('/')[-1]
                            f.write(f"Model: {model_short}\n")
                            f.write(f"Gold Column                    Corr     P-value  P-Bonf   Sig(α=0.05)   N\n")
                            f.write("-" * 80 + "\n")
                            
                            # Sort performances by correlation (descending)
                            sorted_perfs = sorted(row['all_performances'].items(), 
                                                key=lambda x: x[1]['correlation'] if not np.isnan(x[1]['correlation']) else -np.inf,
                                                reverse=True)
                            
                            for gold_col, perf in sorted_perfs:
                                gold_col_short = gold_col[:25].ljust(25)
                                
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
                                
                                f.write(f"{marker} {gold_col_short} {corr_str}   "
                                    f"{p_str_padded} {p_bonf_str_padded}  {sig_str}      "
                                    f"{perf['n_outlets']:3d}\n")
                            
                            f.write(f"\nNote: Sig(α=0.05) shows uncorrected/Bonferroni-adjusted significance (✓ = p<0.05)\n")
                            f.write(f"Bonferroni correction: α = 0.05/{row['n_comparisons']} = {row['bonferroni_threshold']:.4f}\n\n")


            # Summary and conclusions
            f.write("\n" + "="*80 + "\n")
            f.write("SUMMARY AND CONCLUSIONS\n")
            f.write("="*80 + "\n")
            
            f.write(f"\nKey Findings:\n")
            
            # Most popular gold columns (prompt-level)
            f.write(f"\nPROMPT-LEVEL ANALYSIS:\n")
            for param in ['bias', 'factual_reporting']:
                if param in self.gold_preferences:
                    prefs = self.gold_preferences[param]
                    top_gold = max(prefs['overall_counts'].items(), key=lambda x: x[1])
                    f.write(f"\n{param.upper()}:\n")
                    f.write(f"  Most preferred gold column: {top_gold[0]} "
                           f"({top_gold[1]}/{prefs['total_conditions']} conditions)\n")
                    
                    # Best overall performance
                    param_best_matches = self.best_matches[
                        self.best_matches['parameter'] == param
                    ]
                    
                    if len(param_best_matches) > 0:
                        best_idx = param_best_matches['mae'].idxmin()
                        best_condition = param_best_matches.loc[best_idx]
                        
                        model_short = str(best_condition['model']).split('/')[-1]
                        f.write(f"  Best performing condition: {model_short} | "
                               f"{best_condition['language']} | {best_condition['prompt_type']}\n")
                        f.write(f"    Gold column: {best_condition['best_gold_column']}\n")
                        f.write(f"    MAE: {best_condition['mae']:.4f}\n")
            
            f.write(f"\nAnalysis completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")


            # Model-level Spearman correlation analysis by country - BONFERRONI
            f.write("\n" + "="*80 + "\n")
            f.write("MODEL-LEVEL SPEARMAN CORRELATION BY COUNTRY (BONFERRONI CORRECTION)\n")
            f.write("="*80 + "\n")
            f.write("Spearman correlation between model averages and gold columns\n")
            f.write("Separated by country: Germany vs USA\n")
            f.write("P-values: uncorrected and Bonferroni-corrected\n\n")

            if hasattr(self, 'model_spearman_best_matches_bonferroni_by_country') and len(self.model_spearman_best_matches_bonferroni_by_country) > 0:
                sorted_spearman_matches = self.model_spearman_best_matches_bonferroni_by_country.sort_values(
                    ['parameter', 'country', 'correlation'], 
                    ascending=[True, True, False]
                )
                
                current_param = None
                current_country = None
                for _, row in sorted_spearman_matches.iterrows():
                    if row['parameter'] != current_param:
                        current_param = row['parameter']
                        f.write(f"\n{current_param.upper()} ASSESSMENT - SPEARMAN CORRELATIONS BY COUNTRY:\n")
                        f.write("=" * 80 + "\n")
                    
                    if row['country'] != current_country:
                        current_country = row['country']
                        f.write(f"\n{current_country.upper()} OUTLETS:\n")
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
                f.write(f"DETAILED SPEARMAN CORRELATION COMPARISONS BY COUNTRY (BONFERRONI)\n")
                f.write("="*80 + "\n")
                
                for param in ['bias', 'factual_reporting']:
                    param_data = self.model_spearman_best_matches_bonferroni_by_country[
                        self.model_spearman_best_matches_bonferroni_by_country['parameter'] == param
                    ]
                    
                    if len(param_data) > 0:
                        f.write(f"\n{param.upper()} - All Gold Column Correlations by Country:\n")
                        
                        for country in ['Germany', 'USA']:
                            country_data = param_data[param_data['country'] == country]
                            
                            if len(country_data) > 0:
                                f.write(f"\n{country.upper()} OUTLETS:\n")
                                f.write("-" * 80 + "\n")
                                
                                for _, row in country_data.iterrows():
                                    model_short = str(row['model']).split('/')[-1]
                                    f.write(f"\nModel: {model_short}\n")
                                    f.write(f"Gold Column                    Corr     P-value  P-Bonf   Sig(α=0.05)   N\n")
                                    f.write("-" * 80 + "\n")
                                    
                                    # Sort performances by correlation (descending)
                                    sorted_perfs = sorted(row['all_performances'].items(), 
                                                        key=lambda x: x[1]['correlation'] if not np.isnan(x[1]['correlation']) else -np.inf,
                                                        reverse=True)
                                    
                                    for gold_col, perf in sorted_perfs:
                                        gold_col_short = gold_col[:25].ljust(25)
                                        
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
                                        
                                        f.write(f"{marker} {gold_col_short} {corr_str}   "
                                            f"{p_str_padded} {p_bonf_str_padded}  {sig_str}      "
                                            f"{perf['n_outlets']:3d}\n")
                                    
                                    f.write(f"\nNote: Sig(α=0.05) shows uncorrected/Bonferroni-adjusted significance (✓ = p<0.05)\n")
                                    f.write(f"Bonferroni correction: α = 0.05/{row['n_comparisons']} = {row['bonferroni_threshold']:.4f}\n\n")
                
                # Country comparison summary
                f.write(f"\nCOUNTRY COMPARISON SUMMARY:\n")
                f.write("="*80 + "\n")
                
                for param in ['bias', 'factual_reporting']:
                    param_data = self.model_spearman_best_matches_bonferroni_by_country[
                        self.model_spearman_best_matches_bonferroni_by_country['parameter'] == param
                    ]
                    
                    if len(param_data) > 0:
                        f.write(f"\n{param.upper()}:\n")
                        f.write("-" * 60 + "\n")
                        
                        for model in param_data['model'].unique():
                            model_data = param_data[param_data['model'] == model]
                            model_short = str(model).split('/')[-1]
                            
                            f.write(f"\n{model_short}:\n")
                            
                            for country in ['Germany', 'USA']:
                                country_row = model_data[model_data['country'] == country]
                                if len(country_row) > 0:
                                    row = country_row.iloc[0]
                                    f.write(f"  {country}: ρ={row['correlation']:.3f}, "
                                        f"p(uncorr)={row['correlation_p']:.4f}, "
                                        f"p(Bonf)={row['correlation_p_bonferroni_adjusted']:.4f}, "
                                        f"Best: {row['best_gold_column']}, N={row['n_outlets']}\n")
    
    def run_analysis(self):
        """Run the complete analysis pipeline."""
        print("Starting MBFC Gold Label Analysis...")
        print("="*50)
        
        if len(self.model_data) == 0:
            print("No valid data found. Please check column names and data format.")
            return None
        
        print(f"Loaded data: {len(self.df)} outlets, {len(self.model_data)} comparisons")
        
        # Run all analyses in standardized order
        self.find_best_gold_matches()
        self.analyze_gold_column_preferences()
        self.calculate_detailed_comparisons()
        self.analyze_model_level_averages()
        self.analyze_model_level_spearman_correlation_bonferroni()
        self.analyze_model_level_spearman_correlation_bonferroni_by_country()
        self.analyze_model_level_by_country()
        self.test_gold_column_consistency()
        self.analyze_outlet_difficulty()
        self.analyze_language_accuracy_comparison()
        self.analyze_prompt_accuracy_comparison()
        #self.generate_confusion_matrices()
        self.generate_report()
        
        print(f"\nAnalysis complete! Results saved to: {self.output_file}")
        
        return {
            'best_matches': self.best_matches,
            'gold_preferences': self.gold_preferences,
            'detailed_comparisons': self.detailed_comparisons,
            'model_best_matches': self.model_best_matches,
            'consistency_tests': self.consistency_tests,
            'outlet_difficulty': self.outlet_difficulty,
            'language_accuracy_comparison': self.language_accuracy_comparison,
            'prompt_accuracy_comparison': self.prompt_accuracy_comparison,
            #'confusion_matrices': self.confusion_matrices
        }

def main():
    """Main function to run the analysis."""
    # Set your CSV file path here
    csv_file = "APIs/evaluation/mbfc/data/combined_data/mbfc_evaluation_all_models.csv"
    
    try:
        analyzer = MBFCGoldLabelAnalyzer(csv_file)
        results = analyzer.run_analysis()
        
        if results:
            # Print summary to console
            print("\n" + "="*50)
            print("ANALYSIS SUMMARY")
            print("="*50)
            
            for param in ['bias', 'factual_reporting']:
                param_data = analyzer.model_data[analyzer.model_data['parameter'] == param]
                if len(param_data) > 0:
                    print(f"\n{param.upper()}:")
                    print(f"  Mean Absolute Error: {param_data['absolute_error'].mean():.4f}")
                    print(f"  Exact Match Rate: {param_data['exact_match'].mean():.4f}")
                    print(f"  Within-1 Accuracy: {(param_data['absolute_error'] <= 1).mean():.4f}")
        
    except FileNotFoundError:
        print(f"Error: File '{csv_file}' not found.")
        print("Please check that the file exists and update the 'csv_file' variable.")
    except Exception as e:
        print(f"Error during analysis: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()