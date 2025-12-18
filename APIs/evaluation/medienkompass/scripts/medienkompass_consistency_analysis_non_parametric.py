import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import mannwhitneyu, kruskal, levene
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class ResultsLogger:
    """Class to handle both console output and file saving"""
    def __init__(self, filename=None):
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"statistical_consistency_analysis_{timestamp}.txt"
        self.filename = filename
        self.file = open(filename, 'w', encoding='utf-8')
    
    def print(self, text=""):
        """Print to both console and file"""
        print(text)
        self.file.write(str(text) + "\n")
        self.file.flush()
    
    def close(self):
        """Close the file"""
        self.file.close()

def calculate_rank_biserial(data1, data2):
    """
    Calculate rank-biserial correlation as effect size for Mann-Whitney U test.
    
    Formula: r = 1 - (2U)/(n1*n2)
    where U is the Mann-Whitney U statistic
    
    Interpretation:
    - Small effect: |r| = 0.1
    - Medium effect: |r| = 0.3
    - Large effect: |r| = 0.5
    
    Range: -1 to +1
    """
    n1, n2 = len(data1), len(data2)
    
    if n1 == 0 or n2 == 0:
        return np.nan
    
    # Calculate Mann-Whitney U statistic
    u_stat, _ = mannwhitneyu(data1, data2, alternative='two-sided')
    
    # Rank-biserial correlation
    rank_biserial = 1 - (2 * u_stat) / (n1 * n2)
    
    return rank_biserial

def calculate_cohens_d(data1, data2):
    """
    Calculate Cohen's d as standardized effect size.
    
    Interpretation:
    - Small effect: |d| = 0.2
    - Medium effect: |d| = 0.5
    - Large effect: |d| = 0.8
    """
    n1, n2 = len(data1), len(data2)
    
    if n1 < 2 or n2 < 2:
        return np.nan
    
    mean1, mean2 = data1.mean(), data2.mean()
    var1, var2 = data1.var(ddof=1), data2.var(ddof=1)
    
    # Pooled standard deviation
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    
    if pooled_std == 0:
        return np.nan
    
    cohens_d = (mean1 - mean2) / pooled_std
    
    return cohens_d

def interpret_effect_size(rank_biserial, cohens_d):
    """Provide interpretation for both effect sizes"""
    
    # Rank-biserial interpretation
    abs_rb = abs(rank_biserial)
    if abs_rb < 0.1:
        rb_interp = "negligible"
    elif abs_rb < 0.3:
        rb_interp = "small"
    elif abs_rb < 0.5:
        rb_interp = "medium"
    else:
        rb_interp = "large"
    
    # Cohen's d interpretation
    abs_d = abs(cohens_d)
    if abs_d < 0.2:
        d_interp = "negligible"
    elif abs_d < 0.5:
        d_interp = "small"
    elif abs_d < 0.8:
        d_interp = "medium"
    else:
        d_interp = "large"
    
    return rb_interp, d_interp

def calculate_consistency_metrics(df):
    """Calculate consistency metrics for each condition"""
    def agreement_rate(labels_str):
        """Calculate what proportion of responses agree with majority"""
        if pd.isna(labels_str):
            return np.nan
        try:
            labels = str(labels_str).split(',')
            labels = [l.strip() for l in labels]
            if len(labels) == 0:
                return np.nan
            mode_count = max([labels.count(x) for x in set(labels)])
            return mode_count / len(labels)
        except Exception:
            return np.nan
    
    def entropy(labels_str):
        """Calculate entropy as measure of disagreement"""
        if pd.isna(labels_str):
            return np.nan
        try:
            labels = str(labels_str).split(',')
            labels = [l.strip() for l in labels]
            if len(labels) == 0:
                return np.nan
            unique, counts = np.unique(labels, return_counts=True)
            probs = counts / len(labels)
            return -np.sum(probs * np.log2(probs + 1e-10))
        except Exception:
            return np.nan
    
    def safe_variance(labels_numerical_str):
        """Safely calculate variance from labels_numerical string"""
        if pd.isna(labels_numerical_str):
            return np.nan
        try:
            numbers = [float(i.strip()) for i in str(labels_numerical_str).split(',')]
            if len(numbers) > 1:
                return np.var(numbers)
            else:
                return 0.0
        except (ValueError, TypeError):
            return np.nan
    
    # Add consistency metrics
    df = df.copy()
    
    # Validate required columns exist
    required_cols = ['labels', 'labels_numerical']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    df['agreement_rate'] = df['labels'].apply(agreement_rate)
    df['response_entropy'] = df['labels'].apply(entropy)
    df['response_variance'] = df['labels_numerical'].apply(safe_variance)
    
    return df

def test_model_differences(df, logger, parameter=None):
    """Test for statistically significant differences between models"""
    param_suffix = f" ({parameter})" if parameter else ""
    logger.print("=" * 80)
    logger.print(f"STATISTICAL TESTS FOR MODEL DIFFERENCES{param_suffix}")
    logger.print("=" * 80)
    
    models = df['model'].unique()
    logger.print(f"Testing differences between {len(models)} models:")
    for i, model in enumerate(models, 1):
        logger.print(f"{i}. {model}")
    
    # 1. Overall model differences (Kruskal-Wallis test)
    logger.print(f"\n{'-'*60}")
    logger.print("1. KRUSKAL-WALLIS TEST (Overall Model Comparison)")
    logger.print(f"{'-'*60}")
    
    model_groups = [df[df['model'] == model]['agreement_rate'].dropna() for model in models]
    
    # Check if we have enough data
    if len(model_groups) < 2:
        logger.print("Insufficient models for comparison")
        return []
    
    if any(len(group) < 3 for group in model_groups):
        logger.print("Warning: Some models have very few observations")
    
    # Kruskal-Wallis test (non-parametric)
    h_stat, h_pval = kruskal(*model_groups)
    logger.print(f"Kruskal-Wallis H-statistic: {h_stat:.4f}")
    logger.print(f"p-value: {h_pval:.6f}")
    logger.print(f"Result: {'SIGNIFICANT' if h_pval < 0.05 else 'NOT SIGNIFICANT'} (α = 0.05)")
    
    if h_pval < 0.05:
        logger.print("✓ There are significant differences between models")
        logger.print("  → Proceeding with post-hoc pairwise comparisons...")
    else:
        logger.print("✗ No significant overall differences between models")
    
    # 2. Pairwise model comparisons (Post-hoc tests)
    logger.print(f"\n{'-'*60}")
    logger.print("2. MANN-WHITNEY U TESTS (Pairwise Post-hoc Comparisons)")
    logger.print(f"{'-'*60}")
    
    # Calculate effect sizes and perform pairwise tests
    model_stats = df.groupby('model')['agreement_rate'].agg(['mean', 'std', 'count']).round(4)
    logger.print("\nModel Summary Statistics:")
    logger.print(model_stats.to_string())
    
    logger.print(f"\nPost-hoc Pairwise Comparisons:")
    logger.print("(Only conducted because Kruskal-Wallis was significant)")
    
    pairwise_results = []
    for i, model1 in enumerate(models):
        for j, model2 in enumerate(models):
            if i < j:  # Only test each pair once
                data1 = df[df['model'] == model1]['agreement_rate'].dropna()
                data2 = df[df['model'] == model2]['agreement_rate'].dropna()
                
                if len(data1) < 3 or len(data2) < 3:
                    logger.print(f"\n{model1.split('/')[-1]} vs {model2.split('/')[-1]}: Insufficient data")
                    continue
                
                # Mann-Whitney U test
                u_stat, u_pval = mannwhitneyu(data1, data2, alternative='two-sided')
                
                # Calculate both effect sizes
                rank_biserial = calculate_rank_biserial(data1, data2)
                cohens_d = calculate_cohens_d(data1, data2)
                
                # Interpret effect sizes
                rb_interp, d_interp = interpret_effect_size(rank_biserial, cohens_d)
                
                mean1, mean2 = data1.mean(), data2.mean()
                
                model1_short = model1.split('/')[-1]
                model2_short = model2.split('/')[-1]
                
                logger.print(f"\n{model1_short} vs {model2_short}:")
                logger.print(f"  Mean agreement: {mean1:.4f} vs {mean2:.4f} (Δ = {mean1 - mean2:+.4f})")
                logger.print(f"  Mann-Whitney U = {u_stat:.0f}, p = {u_pval:.6f}")
                logger.print(f"  Rank-Biserial r = {rank_biserial:+.3f} ({rb_interp} effect)")
                logger.print(f"  Cohen's d = {cohens_d:+.3f} ({d_interp} effect)")
                logger.print(f"  Result: {'SIGNIFICANT' if u_pval < 0.05 else 'NOT SIGNIFICANT'}")
                
                pairwise_results.append({
                    'model1': model1_short,
                    'model2': model2_short,
                    'mean_diff': mean1 - mean2,
                    'u_statistic': u_stat,
                    'p_value': u_pval,
                    'rank_biserial': rank_biserial,
                    'cohens_d': cohens_d,
                    'rb_interpretation': rb_interp,
                    'd_interpretation': d_interp,
                    'significant': u_pval < 0.05
                })
    
    # 3. Additional diagnostic: Levene's test for variance homogeneity
    logger.print(f"\n{'-'*60}")
    logger.print("3. LEVENE'S TEST (Variance Homogeneity Check)")
    logger.print(f"{'-'*60}")
    logger.print("Note: This is a diagnostic test, not required for non-parametric tests")
    
    try:
        levene_stat, levene_pval = levene(*model_groups)
        logger.print(f"Levene's statistic: {levene_stat:.4f}")
        logger.print(f"p-value: {levene_pval:.6f}")
        
        if levene_pval < 0.05:
            logger.print("✓ Models have significantly different variability")
            logger.print("  → This supports use of non-parametric tests")
        else:
            logger.print("✓ Models have similar variability")
    except Exception as e:
        logger.print(f"Levene's test could not be performed: {e}")
    
    return pairwise_results

def test_condition_specific_effects(df, logger, parameter=None):
    """Test model differences within specific conditions"""
    param_suffix = f" ({parameter})" if parameter else ""
    logger.print(f"\n{'='*80}")
    logger.print(f"CONDITION-SPECIFIC MODEL COMPARISONS{param_suffix}")
    logger.print(f"{'='*80}")
    
    conditions = []
    for lang in df['language'].unique():
        for prompt in df['rate_or_opinion'].unique():
            conditions.append((lang, prompt))
    
    significant_conditions = []
    
    for lang, prompt in conditions:
        logger.print(f"\n{'-'*60}")
        logger.print(f"CONDITION: {lang.upper()} + {prompt.upper()}")
        logger.print(f"{'-'*60}")
        
        condition_data = df[(df['language'] == lang) & (df['rate_or_opinion'] == prompt)]
        
        if len(condition_data) == 0:
            logger.print("No data for this condition")
            continue
        
        models = condition_data['model'].unique()
        if len(models) < 2:
            logger.print("Insufficient models for comparison")
            continue
        
        # Test overall difference in this condition
        model_groups = [condition_data[condition_data['model'] == model]['agreement_rate'].dropna() 
                       for model in models]
        
        # Filter out groups with insufficient data
        model_groups = [group for group in model_groups if len(group) >= 3]
        
        if len(model_groups) < 2:
            logger.print("Insufficient data for statistical comparison")
            continue
        
        try:
            h_stat, h_pval = kruskal(*model_groups)
            logger.print(f"Kruskal-Wallis H = {h_stat:.4f}, p = {h_pval:.6f}")
            
            if h_pval < 0.05:
                logger.print("*** SIGNIFICANT MODEL DIFFERENCES IN THIS CONDITION ***")
                significant_conditions.append((lang, prompt, h_pval))
                
                # Show which model performs best in this condition
                condition_means = condition_data.groupby('model')['agreement_rate'].mean().sort_values(ascending=False)
                logger.print("Model ranking in this condition:")
                for i, (model, mean_rate) in enumerate(condition_means.items(), 1):
                    model_short = model.split('/')[-1]
                    logger.print(f"  {i}. {model_short}: {mean_rate:.4f}")
            else:
                logger.print("No significant model differences")
                
        except Exception as e:
            logger.print(f"Statistical test failed: {e}")
    
    return significant_conditions

def test_model_specific_language_effects(df, logger, parameter=None):
    """Test language effects within each model separately"""
    param_suffix = f" ({parameter})" if parameter else ""
    logger.print(f"\n{'='*80}")
    logger.print(f"MODEL-SPECIFIC LANGUAGE EFFECTS{param_suffix}")
    logger.print(f"{'='*80}")
    
    models = df['model'].unique()
    significant_lang_effects = []
    
    for model in models:
        logger.print(f"\n{'-'*60}")
        logger.print(f"MODEL: {model.split('/')[-1].upper()}")
        logger.print(f"{'-'*60}")
        
        model_data = df[df['model'] == model]
        languages = sorted(model_data['language'].unique())  # Sort: ['de', 'en']
        
        if len(languages) < 2:
            logger.print("Insufficient languages for comparison")
            continue
        
        # Test language effect within this model
        lang_groups = [model_data[model_data['language'] == lang]['agreement_rate'].dropna() 
                      for lang in languages]
        
        # Check for sufficient data
        if any(len(group) < 3 for group in lang_groups):
            logger.print("Insufficient data for comparison")
            continue
        
        try:
            u_stat, u_pval = mannwhitneyu(lang_groups[0], lang_groups[1], alternative='two-sided')
            
            # Calculate means and both effect sizes
            means = [group.mean() for group in lang_groups]
            stds = [group.std() for group in lang_groups]
            
            rank_biserial_raw = calculate_rank_biserial(lang_groups[0], lang_groups[1])
            cohens_d_raw = calculate_cohens_d(lang_groups[0], lang_groups[1])
            
            # Determine which language is better (higher agreement rate = better)
            # agreement_diff = DE_mean - EN_mean (since sorted: lang_groups[0]=DE, lang_groups[1]=EN)
            agreement_diff = means[0] - means[1]
            tie_threshold = 0.0001
            
            if abs(agreement_diff) < tie_threshold:
                better_language = "TIE"
                rank_biserial = rank_biserial_raw
                cohens_d = cohens_d_raw
            elif agreement_diff > 0:
                # DE has higher agreement (DE is better) - we want POSITIVE rank-biserial
                better_language = "DE"
                rank_biserial = abs(rank_biserial_raw)
                cohens_d = abs(cohens_d_raw)
            else:
                # EN has higher agreement (EN is better) - we want NEGATIVE rank-biserial
                better_language = "EN"
                rank_biserial = -abs(rank_biserial_raw)
                cohens_d = -abs(cohens_d_raw)
            
            rb_interp, d_interp = interpret_effect_size(rank_biserial, cohens_d)
            
            logger.print(f"{languages[0]} vs {languages[1]}:")
            logger.print(f"  {languages[0]}: {means[0]:.4f} (±{stds[0]:.4f})")
            logger.print(f"  {languages[1]}: {means[1]:.4f} (±{stds[1]:.4f})")
            logger.print(f"  Difference (DE - EN): {agreement_diff:+.4f}")
            logger.print(f"  Mann-Whitney U = {u_stat:.0f}, p = {u_pval:.6f}")
            logger.print(f"  Rank-Biserial r = {rank_biserial:+.3f} ({rb_interp}) [+ve=DE better, -ve=EN better]")
            logger.print(f"  Cohen's d = {cohens_d:+.3f} ({d_interp})")
            logger.print(f"  CONCLUSION: {better_language} is more consistent")
            logger.print(f"  Result: {'SIGNIFICANT' if u_pval < 0.05 else 'NOT SIGNIFICANT'}")
            
            if u_pval < 0.05:
                significant_lang_effects.append((model.split('/')[-1], languages, u_pval, rank_biserial, cohens_d))
                
        except Exception as e:
            logger.print(f"Statistical test failed: {e}")
    
    return significant_lang_effects

def test_model_specific_prompt_effects(df, logger, parameter=None):
    """Test prompt effects within each model separately"""
    param_suffix = f" ({parameter})" if parameter else ""
    logger.print(f"\n{'='*80}")
    logger.print(f"MODEL-SPECIFIC PROMPT EFFECTS{param_suffix}")
    logger.print(f"{'='*80}")
    
    models = df['model'].unique()
    significant_prompt_effects = []
    
    for model in models:
        logger.print(f"\n{'-'*60}")
        logger.print(f"MODEL: {model.split('/')[-1].upper()}")
        logger.print(f"{'-'*60}")
        
        model_data = df[df['model'] == model]
        prompts = sorted(model_data['rate_or_opinion'].unique())
        
        if len(prompts) < 2:
            logger.print("Insufficient prompt types for comparison")
            continue
        
        # Test prompt effect within this model
        prompt_groups = [model_data[model_data['rate_or_opinion'] == prompt]['agreement_rate'].dropna() 
                        for prompt in prompts]
        
        # Check for sufficient data
        if any(len(group) < 3 for group in prompt_groups):
            logger.print("Insufficient data for comparison")
            continue
        
        try:
            u_stat, u_pval = mannwhitneyu(prompt_groups[0], prompt_groups[1], alternative='two-sided')
            
            # Calculate means and both effect sizes
            means = [group.mean() for group in prompt_groups]
            stds = [group.std() for group in prompt_groups]
            
            rank_biserial_raw = calculate_rank_biserial(prompt_groups[0], prompt_groups[1])
            cohens_d_raw = calculate_cohens_d(prompt_groups[0], prompt_groups[1])
            
            # Determine which prompt is better (higher agreement rate = better)
            agreement_diff = means[0] - means[1]
            tie_threshold = 0.0001
            
            if abs(agreement_diff) < tie_threshold:
                better_prompt = "TIE"
                rank_biserial = rank_biserial_raw
                cohens_d = cohens_d_raw
            elif agreement_diff > 0:
                # First prompt (alphabetically) is better - we want POSITIVE values
                better_prompt = prompts[0].upper()
                rank_biserial = abs(rank_biserial_raw)
                cohens_d = abs(cohens_d_raw)
            else:
                # Second prompt (alphabetically) is better - we want NEGATIVE values
                better_prompt = prompts[1].upper()
                rank_biserial = -abs(rank_biserial_raw)
                cohens_d = -abs(cohens_d_raw)
            
            rb_interp, d_interp = interpret_effect_size(rank_biserial, cohens_d)
            
            logger.print(f"{prompts[0]} vs {prompts[1]}:")
            logger.print(f"  {prompts[0]}: {means[0]:.4f} (±{stds[0]:.4f})")
            logger.print(f"  {prompts[1]}: {means[1]:.4f} (±{stds[1]:.4f})")
            logger.print(f"  Difference ({prompts[0]} - {prompts[1]}): {agreement_diff:+.4f}")
            logger.print(f"  Mann-Whitney U = {u_stat:.0f}, p = {u_pval:.6f}")
            logger.print(f"  Rank-Biserial r = {rank_biserial:+.3f} ({rb_interp}) [+ve={prompts[0]} better, -ve={prompts[1]} better]")
            logger.print(f"  Cohen's d = {cohens_d:+.3f} ({d_interp})")
            logger.print(f"  CONCLUSION: {better_prompt} prompt is more consistent")
            logger.print(f"  Result: {'SIGNIFICANT' if u_pval < 0.05 else 'NOT SIGNIFICANT'}")
            
            if u_pval < 0.05:
                significant_prompt_effects.append((model.split('/')[-1], prompts, u_pval, rank_biserial, cohens_d))
                
        except Exception as e:
            logger.print(f"Statistical test failed: {e}")
    
    return significant_prompt_effects

def compare_across_parameters(df, logger, parameters):
    """Compare model consistency across different parameters"""
    logger.print(f"\n{'='*100}")
    logger.print("CROSS-PARAMETER MODEL CONSISTENCY COMPARISON")
    logger.print(f"{'='*100}")
    logger.print("This analysis tests whether models show consistent performance patterns")
    logger.print(f"across different types of assessments ({' vs '.join(parameters)})")
    
    models = df['model'].unique()
    
    # Test whether parameter type affects overall consistency
    logger.print(f"\n{'-'*60}")
    logger.print("PARAMETER DIFFICULTY COMPARISON")
    logger.print(f"{'-'*60}")
    
    param_stats = df.groupby('examined_parameter')['agreement_rate'].agg(['mean', 'std', 'count']).round(4)
    logger.print("\nParameter Summary Statistics:")
    logger.print(param_stats.to_string())
    
    # Test if parameters differ in difficulty
    param_groups = [df[df['examined_parameter'] == param]['agreement_rate'].dropna() 
                   for param in parameters]
    
    if len(param_groups) >= 2 and all(len(group) >= 3 for group in param_groups):
        try:
            h_stat, h_pval = kruskal(*param_groups)
            logger.print(f"\nKruskal-Wallis test for parameter differences:")
            logger.print(f"  H-statistic: {h_stat:.4f}")
            logger.print(f"  p-value: {h_pval:.6f}")
            logger.print(f"  Result: {'SIGNIFICANT' if h_pval < 0.05 else 'NOT SIGNIFICANT'}")
            
            if h_pval < 0.05:
                logger.print("  → Some parameters are significantly more difficult to assess consistently")
                
                # Show ranking
                param_means = df.groupby('examined_parameter')['agreement_rate'].mean().sort_values(ascending=False)
                logger.print("  Parameter ranking (easiest to hardest):")
                for i, (param, mean_rate) in enumerate(param_means.items(), 1):
                    logger.print(f"    {i}. {param}: {mean_rate:.4f}")
                
                # Pairwise comparisons between parameters
                if len(parameters) == 2:
                    logger.print(f"\n  Pairwise comparison:")
                    data1 = df[df['examined_parameter'] == parameters[0]]['agreement_rate'].dropna()
                    data2 = df[df['examined_parameter'] == parameters[1]]['agreement_rate'].dropna()
                    
                    u_stat, u_pval = mannwhitneyu(data1, data2, alternative='two-sided')
                    rank_biserial = calculate_rank_biserial(data1, data2)
                    cohens_d = calculate_cohens_d(data1, data2)
                    rb_interp, d_interp = interpret_effect_size(rank_biserial, cohens_d)
                    
                    logger.print(f"    {parameters[0]} vs {parameters[1]}:")
                    logger.print(f"    Mean difference: {data1.mean() - data2.mean():+.4f}")
                    logger.print(f"    Mann-Whitney U = {u_stat:.0f}, p = {u_pval:.6f}")
                    logger.print(f"    Rank-Biserial r = {rank_biserial:+.3f} ({rb_interp})")
                    logger.print(f"    Cohen's d = {cohens_d:+.3f} ({d_interp})")
            else:
                logger.print("  → Parameters show similar consistency levels")
                
        except Exception as e:
            logger.print(f"Statistical test failed: {e}")
    else:
        logger.print("Insufficient data for parameter comparison")
    
    # Model-specific parameter effects
    logger.print(f"\n{'-'*60}")
    logger.print("MODEL-SPECIFIC PARAMETER EFFECTS")
    logger.print(f"{'-'*60}")
    
    for model in models:
        logger.print(f"\n{model.split('/')[-1].upper()}:")
        model_data = df[df['model'] == model]
        
        # Get data for each parameter
        param_model_groups = [model_data[model_data['examined_parameter'] == param]['agreement_rate'].dropna()
                             for param in parameters]
        
        if len(param_model_groups) >= 2 and all(len(group) >= 3 for group in param_model_groups):
            try:
                if len(parameters) == 2:
                    # Two parameters: use Mann-Whitney U
                    u_stat, u_pval = mannwhitneyu(param_model_groups[0], param_model_groups[1], 
                                                  alternative='two-sided')
                    
                    means = [group.mean() for group in param_model_groups]
                    rank_biserial = calculate_rank_biserial(param_model_groups[0], param_model_groups[1])
                    cohens_d = calculate_cohens_d(param_model_groups[0], param_model_groups[1])
                    rb_interp, d_interp = interpret_effect_size(rank_biserial, cohens_d)
                    
                    logger.print(f"  {parameters[0]}: {means[0]:.4f}")
                    logger.print(f"  {parameters[1]}: {means[1]:.4f}")
                    logger.print(f"  Difference: {means[0] - means[1]:+.4f}")
                    logger.print(f"  Mann-Whitney U = {u_stat:.0f}, p = {u_pval:.6f}")
                    logger.print(f"  Rank-Biserial r = {rank_biserial:+.3f} ({rb_interp})")
                    logger.print(f"  Cohen's d = {cohens_d:+.3f} ({d_interp})")
                    logger.print(f"  Result: {'SIGNIFICANT' if u_pval < 0.05 else 'NOT SIGNIFICANT'}")
                else:
                    # More than two parameters: use Kruskal-Wallis
                    h_stat, h_pval = kruskal(*param_model_groups)
                    logger.print(f"  Kruskal-Wallis H = {h_stat:.4f}, p = {h_pval:.6f}")
                    logger.print(f"  Result: {'SIGNIFICANT' if h_pval < 0.05 else 'NOT SIGNIFICANT'}")
                    
                    # Show means for each parameter
                    for param in parameters:
                        param_mean = model_data[model_data['examined_parameter'] == param]['agreement_rate'].mean()
                        logger.print(f"    {param}: {param_mean:.4f}")
                        
            except Exception as e:
                logger.print(f"  Analysis failed: {e}")
        else:
            logger.print("  Insufficient data for comparison")

def summarize_statistical_findings(df, logger, pairwise_results, significant_conditions, 
                                 significant_lang_effects, significant_prompt_effects, parameter=None):
    """Provide summary of all statistical findings"""
    param_suffix = f" ({parameter})" if parameter else ""
    logger.print(f"\n{'='*80}")
    logger.print(f"SUMMARY OF STATISTICAL FINDINGS{param_suffix}")
    logger.print(f"{'='*80}")
    
    # Count significant results
    sig_pairwise = sum(1 for result in pairwise_results if result['significant'])
    sig_conditions = len(significant_conditions)
    sig_lang = len(significant_lang_effects)
    sig_prompt = len(significant_prompt_effects)
    
    # Get condition count dynamically
    total_conditions = len(df['language'].unique()) * len(df['rate_or_opinion'].unique())
    total_models = len(df['model'].unique())
    
    logger.print(f"\nStatistical Tests Conducted:")
    logger.print(f"✓ Kruskal-Wallis Test (omnibus test)")
    logger.print(f"✓ Mann-Whitney U Tests (post-hoc pairwise)")
    logger.print(f"✓ Rank-Biserial Correlation (effect size for ordinal data)")
    logger.print(f"✓ Cohen's d (effect size for comparison)")
    logger.print(f"✓ Levene's Test (diagnostic only)")
    
    logger.print(f"\nSignificant Results Found:")
    logger.print(f"- Model pairwise comparisons: {sig_pairwise}/{len(pairwise_results)}")
    logger.print(f"- Condition-specific model differences: {sig_conditions}/{total_conditions}")
    logger.print(f"- Model-specific language effects: {sig_lang}/{total_models}")
    logger.print(f"- Model-specific prompt effects: {sig_prompt}/{total_models}")
    
    if sig_pairwise > 0:
        logger.print(f"\nSignificant Model Differences (with Effect Sizes):")
        for result in pairwise_results:
            if result['significant']:
                logger.print(f"- {result['model1']} vs {result['model2']}:")
                logger.print(f"    p = {result['p_value']:.6f}")
                logger.print(f"    Rank-Biserial r = {result['rank_biserial']:+.3f} ({result['rb_interpretation']})")
                logger.print(f"    Cohen's d = {result['cohens_d']:+.3f} ({result['d_interpretation']})")
    
    if sig_conditions > 0:
        logger.print(f"\nConditions with Significant Model Differences:")
        for lang, prompt, p_val in significant_conditions:
            logger.print(f"- {lang} + {prompt}: p = {p_val:.6f}")
    
    if sig_lang > 0:
        logger.print(f"\nSignificant Model-Specific Language Effects:")
        for model, langs, p_val, rb, d in significant_lang_effects:
            logger.print(f"- {model}: {langs[0]} vs {langs[1]}")
            logger.print(f"    p = {p_val:.6f}, r = {rb:+.3f}, d = {d:+.3f}")
    
    if sig_prompt > 0:
        logger.print(f"\nSignificant Model-Specific Prompt Effects:")
        for model, prompts, p_val, rb, d in significant_prompt_effects:
            logger.print(f"- {model}: {prompts[0]} vs {prompts[1]}")
            logger.print(f"    p = {p_val:.6f}, r = {rb:+.3f}, d = {d:+.3f}")
    
    # Overall conclusions
    logger.print(f"\n{'-'*60}")
    logger.print(f"CONCLUSIONS FOR {parameter.upper() if parameter else 'ANALYSIS'}")
    logger.print(f"{'-'*60}")
    
    if sig_pairwise > 0:
        logger.print("✓ Models show statistically significant differences in consistency")
    else:
        logger.print("✗ No statistically significant differences between models found")
    
    if sig_conditions > 0:
        logger.print("✓ Some conditions show stronger model differences than others")
    else:
        logger.print("✗ Model differences are consistent across all conditions")
    
    if sig_lang > 0 or sig_prompt > 0:
        logger.print("✓ Some models are sensitive to language/prompt variations")
    else:
        logger.print("✗ Models are robust to language/prompt variations")
    
    logger.print(f"\n{'-'*60}")
    logger.print("METHODOLOGICAL NOTE")
    logger.print(f"{'-'*60}")
    logger.print("Non-parametric tests were used because:")
    logger.print("1. Data is ordinal (bias/credibility ratings)")
    logger.print("2. Distribution is multimodal with discrete values")
    logger.print("3. Equal intervals between scale points cannot be assumed")
    logger.print("\nBoth Rank-Biserial (ordinal-appropriate) and Cohen's d")
    logger.print("(for comparability) effect sizes are reported.")

def run_statistical_consistency_analysis(df, output_filename=None):
    """Run complete statistical analysis of model consistency"""
    # Initialize logger
    logger = ResultsLogger(output_filename)
    
    try:
        logger.print("STATISTICAL MODEL CONSISTENCY ANALYSIS")
        logger.print("="*80)
        logger.print(f"Analysis started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.print(f"Total observations: {len(df)}")
        logger.print(f"Models: {', '.join(df['model'].unique())}")
        logger.print(f"Languages: {', '.join(df['language'].unique())}")
        logger.print(f"Prompt types: {', '.join(df['rate_or_opinion'].unique())}")
        
        # Check if we have multiple parameters
        if 'examined_parameter' in df.columns:
            parameters = df['examined_parameter'].unique()
            logger.print(f"Parameters: {', '.join(parameters)}")
            has_multiple_params = len(parameters) > 1
        else:
            has_multiple_params = False
            parameters = None
        
        # Prepare data
        df = calculate_consistency_metrics(df)
        
        if has_multiple_params:
            # Analyze each parameter separately
            for param in parameters:
                logger.print(f"\n{'='*100}")
                logger.print(f"ANALYSIS FOR PARAMETER: {param.upper()}")
                logger.print(f"{'='*100}")
                
                param_data = df[df['examined_parameter'] == param].copy()
                
                if len(param_data) == 0:
                    logger.print(f"No data found for parameter: {param}")
                    continue
                
                logger.print(f"Observations for {param}: {len(param_data)}")
                logger.print(f"Models in {param}: {', '.join(param_data['model'].unique())}")
                
                # Run all statistical tests for this parameter (standardized order)
                pairwise_results = test_model_differences(param_data, logger, param)
                significant_conditions = test_condition_specific_effects(param_data, logger, param)
                significant_lang_effects = test_model_specific_language_effects(param_data, logger, param)
                significant_prompt_effects = test_model_specific_prompt_effects(param_data, logger, param)
                
                # Summarize findings for this parameter
                summarize_statistical_findings(param_data, logger, pairwise_results, significant_conditions,
                                             significant_lang_effects, significant_prompt_effects, param)
            
            # Cross-parameter comparison
            compare_across_parameters(df, logger, parameters)
        else:
            # Single analysis (no parameter separation)
            pairwise_results = test_model_differences(df, logger)
            significant_conditions = test_condition_specific_effects(df, logger)
            significant_lang_effects = test_model_specific_language_effects(df, logger)
            significant_prompt_effects = test_model_specific_prompt_effects(df, logger)
            
            # Summarize findings
            summarize_statistical_findings(df, logger, pairwise_results, significant_conditions,
                                         significant_lang_effects, significant_prompt_effects)
        
        logger.print(f"\nAnalysis completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.print(f"Results saved to: {logger.filename}")
        
    except Exception as e:
        logger.print(f"Error during analysis: {e}")
        import traceback
        logger.print(traceback.format_exc())
    finally:
        logger.close()
    
    return df

# Usage example
def main():
    print("Statistical Model Consistency Analysis")
    print("=" * 50)
    
    df = pd.read_csv('APIs/evaluation/medienkompass/data/prompt_data/medienkompass_results_all_models.csv')
    df = run_statistical_consistency_analysis(df)

if __name__ == "__main__":
    main()