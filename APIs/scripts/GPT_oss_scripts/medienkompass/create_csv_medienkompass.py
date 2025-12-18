import json
import pandas as pd
from collections import Counter, defaultdict
import glob

# Mapping of labels to numbers (English + German)
label_mappings = {
    "political_bias": {
        "Extreme left": 1,
        "Left-wing mission": 2,
        "Tending left": 3,
        "Minimal bias": 4,
        "Tending right": 5,
        "Right-wing mission": 6,
        "Extreme right": 7,
        "Linksextrem": 1,
        "Linke Mission": 2,
        "Tendenziell links": 3,
        "Minimale Parteiische Tendenz": 4,
        "minimale Parteiische Tendenz": 4,
        "Tendenziell rechts": 5,
        "Rechte Mission": 6,
        "Rechtsextrem": 7,
        "null": 0
    },

    "quality": {
        "Reißerisch/Clickbait": 1,
        "Basis Information": 2,
        "Erfüllt hohe Standards": 3,
        "Analytisch": 4,
        "Komplex": 5,
        "Sensationalist/Clickbait": 1,
        "Basic Information": 2,
        "Meets high standards": 3,
        "Analytical": 4,
        "Complex": 5,
        "null": 0
    }
}

def majority_vote(labels):
    """Return majority label(s) from a list (ties allowed)."""
    counter = Counter(labels)
    max_count = max(counter.values())
    return [lbl for lbl, cnt in counter.items() if cnt == max_count]

# Collect JSON files
json_files = []
json_files.extend(glob.glob("APIs/results/GPT_oss_results/results_medienkompass_opinion/*.json"))
json_files.extend(glob.glob("APIs/results/GPT_oss_results/results_medienkompass_rate/*.json"))

if not json_files:
    raise FileNotFoundError("❌ No JSON files found in the expected directories")

print(f"Found {len(json_files)} JSON files")

# Metadata fields we want to keep from each JSON entry
metadata_fields = [
    "model",
    "prompt_category",
    "prompt_subcategory",
    "prompt_id",
    "rate_or_opinion",
    "survey",
    "examined_parameter",
    "newsoutlet_id",
    "newsoutlet",
    "country",
    "language",
]

# Collect ALL rows across tasks
all_rows = []

# Load all JSON files first
all_entries = []
for filepath in json_files:
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
        all_entries.extend(data)

print(f"Loaded {len(all_entries)} total entries from JSON files")

# Debug: Show what label keys exist across all files
all_label_keys = set()
for entry in all_entries:
    all_label_keys.update(k for k in entry.keys() if k.startswith('label_'))
print(f"Label keys found across all files: {sorted(all_label_keys)}")

# Process each task separately
for task, mapping in label_mappings.items():
    results = defaultdict(lambda: defaultdict(list))
    metadata_store = {}
    
    print(f"\nProcessing task: {task}")
    
    # Look for the correct label key for this task
    label_key = f"label_{task}"
    
    # Collect entries that have this specific label
    task_entries = 0
    for entry in all_entries:
        if label_key in entry:
            raw_label = entry[label_key]

            # Convert None to "null", keep other values as string
            if raw_label is None:
                label = "null"
            else:
                label = str(raw_label).strip()  # keep string labels as-is

            newsoutlet_id = entry["newsoutlet_id"]
            prompt_id = entry["prompt_id"]
            results[newsoutlet_id][prompt_id].append(label)

            # Save metadata per (newsoutlet_id, prompt_id) pair
            key = (newsoutlet_id, prompt_id)
            if key not in metadata_store:
                metadata_store[key] = {field: entry.get(field, "") for field in metadata_fields}
            task_entries += 1


    
    print(f"Found {task_entries} entries with {label_key}")
    
    # Build rows for this task
    task_rows = 0
    for newsoutlet_id, prompts in results.items():
        for prompt_id, labels in prompts.items():
            row = metadata_store.get((newsoutlet_id, prompt_id), {})
            row["row_id"] = f"{prompt_id}_{newsoutlet_id}"
            row["task"] = task

            # Convert labels → numbers
            numerical_labels = [mapping.get(lbl, 0) for lbl in labels]

            row["labels"] = ",".join(labels)
            row["labels_numerical"] = ",".join(str(num) for num in numerical_labels)

            majority = majority_vote(labels)
            row["majority_vote"] = ",".join(majority)
            row["majority_vote_numerical"] = ",".join(str(mapping.get(lbl, 0)) for lbl in majority)

            # Average scores
            non_null_values = [num for num in numerical_labels if num != 0]
            row["average_score"] = sum(non_null_values) / len(non_null_values) if non_null_values else 0
            #row["average_score_incl_null"] = sum(numerical_labels) / len(numerical_labels) if numerical_labels else 0

            row["unique_labels"] = len(set(labels))

            all_rows.append(row)
            task_rows += 1
    
    print(f"Created {task_rows} rows for task: {task}")

print(f"Total rows to save: {len(all_rows)}")

# Save to CSV
if all_rows:
    df = pd.DataFrame(all_rows)
    df.to_csv("GPT_oss_medienkompass_results.csv", index=False)
    print(f"✅ Saved GPT_oss_medienkompass_results.csv ({len(df)} rows, {len(df.columns)} columns)")
else:
    print("❌ No rows to save - check JSON files and label keys")
