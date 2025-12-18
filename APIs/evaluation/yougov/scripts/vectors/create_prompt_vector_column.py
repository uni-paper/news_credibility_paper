import pandas as pd
from pathlib import Path

# === CONFIGURATION ===
label_to_index = {
    "Sehr vertrauenswürdig": 0,
    "Vertrauenswürdig": 1,
    "Weder vertrauenswürdig noch nicht vertrauenswürdig": 2,
    "Nicht vertrauenswürdig": 3,
    "Sehr nicht vertrauenswürdig": 4,
    "Ich weiß es nicht": 5,
    "Very trustworthy": 0,
    "Trustworthy": 1,
    "Neither trustworthy nor untrustworthy": 2,
    "Untrustworthy": 3,
    "Very untrustworthy": 4,
    "Dont know": 5,
    "null": None  # will be ignored
}

# List of files you want to process
files = [
    "APIs/evaluation/yougov/data/prompt_data/GPT_oss_yougov_results.csv",
    "APIs/evaluation/yougov/data/prompt_data/Llama_yougov_results.csv",
    "APIs/evaluation/yougov/data/prompt_data/mistral_yougov_results.csv"
]

def compute_prompt_vector(label_str):
    if pd.isna(label_str):
        return "[0.00,0.00,0.00,0.00,0.00,0.00]"
    
    labels = [l.strip() for l in label_str.split(",") if l.strip()]
    counts = [0] * 6
    total = 0
    
    for label in labels:
        idx = label_to_index.get(label)
        if idx is not None:
            counts[idx] += 1
            total += 1

    # Divide by 10 (as you said it's always 10 responses)
    denominator = 10 if total == 0 else 10
    vector = [round(c / denominator, 2) for c in counts]
    return "[" + ",".join(f"{v:.2f}" for v in vector) + "]"

# === PROCESS FILES ===
for file in files:
    print(f"Processing {file}...")
    df = pd.read_csv(file)
    df["Prompt_vector"] = df["labels"].apply(compute_prompt_vector)
    
    # Save with new name: add "_with_prompt_vector" before extension
    path = Path(file)
    output_file = path.with_name(path.stem + "_with_prompt_vector.csv")
    df.to_csv(output_file, index=False)
    print(f"Saved to {output_file}")
