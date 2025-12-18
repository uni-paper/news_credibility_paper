import pandas as pd

# Load data
df = pd.read_csv("APIs/results/run_statistics/run_metadata.csv")

# Convert success_rate from string (%) to float
df["success_rate"] = df["success_rate"].str.replace("%", "").astype(float)

# 1. Average success_rate per model
avg_per_model = df.groupby("model")["success_rate"].mean().sort_values(ascending=False)

# 2. Average success_rate by survey
avg_per_survey = df.groupby("survey")["success_rate"].mean().sort_values(ascending=False)

# 3. Average success_rate by parameter
avg_per_parameter = df.groupby("parameter")["success_rate"].mean()

# 4. German vs. English comparison
avg_lang = df.groupby("language")["success_rate"].mean()

# 5. opinion vs. rate prompt style comparison
avg_prompt_style = df.groupby("opinion_rate")["success_rate"].mean()

# 6. Lowest success rate (find row(s))
lowest = df.loc[df["success_rate"].idxmin()]

# Print results
print("=== Average Success Rate per Model ===")
print(avg_per_model, "\n")

print("=== Average Success Rate by Survey ===")
print(avg_per_survey, "\n")

print("=== Average Success Rate by Parameter ===")
print(avg_per_parameter, "\n")

print("=== German vs. English Success Rate ===")
print(avg_lang, "\n")

print("=== Opinion vs. Rate Prompt Style Success Rate ===")
print(avg_prompt_style, "\n")

print("=== Lowest Success Rate ===")
print(lowest, "\n")
