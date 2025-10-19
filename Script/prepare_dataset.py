# Script/prepare_dataset.py

import json
from datasets import Dataset

# Load your dataset
with open("Data/combined_data_unique.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# Convert to a conversational text format
formatted_data = []
for record in data:
    system_msg = record["system"]["content"]
    user_msg = record["user"]["content"]
    assistant_msg = record["assistant"]["content"]

    # Build a single formatted conversation string
    prompt = f"<|system|>\n{system_msg}\n<|user|>\n{user_msg}\n<|assistant|>\n{assistant_msg}"
    formatted_data.append({"text": prompt})

# Convert into Hugging Face dataset
dataset = Dataset.from_list(formatted_data)
dataset.save_to_disk("/Data/marketing_dataset_prepared")

print(f"✅ Dataset prepared with {len(dataset)} records.")
