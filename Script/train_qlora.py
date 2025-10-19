# ---------------------------------------------------------
# Fine-tune Phi-3 Mini (3.8B) on your marketing dataset
# Optimized for low VRAM (≈4 GB) using QLoRA + GPU Training
# ---------------------------------------------------------
from peft.tuners.tuners_utils import _get_submodules
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_dataset
import torch
import os
import psutil
import time

# ---------------------------------------------------------
# 0. Utility: Monitor GPU and RAM usage
# ---------------------------------------------------------
def print_memory_usage(stage=""):
    if torch.cuda.is_available():
        gpu_mem = torch.cuda.memory_allocated() / 1024**2
        gpu_total = torch.cuda.get_device_properties(0).total_memory / 1024**2
        print(f"🧠 [{stage}] GPU Memory: {gpu_mem:.2f} MB / {gpu_total:.2f} MB")
    else:
        print("⚠️ GPU not available — running on CPU.")
    ram_used = psutil.virtual_memory().used / 1024**2
    print(f"💾 System RAM Used: {ram_used:.2f} MB\n")

# ---------------------------------------------------------
# 1. Load Dataset
# ---------------------------------------------------------
dataset_path = "C:/Users/Mujtaba/Desktop/Marketing_bot/Data/combined_data_unique.json"  # replace with your path
print(f"📂 Loading dataset from: {dataset_path}")

dataset = load_dataset("json", data_files=dataset_path)
dataset = dataset["train"].train_test_split(test_size=0.1, seed=42)

print(f"✅ Dataset loaded: {len(dataset['train'])} training samples, {len(dataset['test'])} eval samples.")
print_memory_usage("After dataset load")

# ---------------------------------------------------------
# 2. Load Base Model (Phi-3 Mini)
# ---------------------------------------------------------
model_name = "microsoft/Phi-3-mini-4k-instruct"
print(f"🚀 Loading base model: {model_name}")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True
)

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

print_memory_usage("After model load")

# ---------------------------------------------------------
# 3. Prepare Model for LoRA Fine-Tuning (Fixed for Phi-3)
# ---------------------------------------------------------
from peft.tuners.tuners_utils import _get_submodules

# Ensure gradients can flow through quantized model
model.gradient_checkpointing_enable()
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

# Automatically detect LoRA target modules
target_modules = []
for name, module in model.named_modules():
    if any(x in name.lower() for x in ["wq", "wv", "qkv", "c_attn", "proj"]):
        target_modules.append(name.split('.')[-1])
target_modules = list(set(target_modules))

print(f"🧩 Detected LoRA target modules: {target_modules}")

# Define LoRA configuration
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=target_modules,
    lora_dropout=0.1,
    bias="none",
    task_type="CAUSAL_LM"
)

# Attach LoRA adapters
model = get_peft_model(model, lora_config)

# ✅ Make sure LoRA params are trainable
for name, param in model.named_parameters():
    if param.requires_grad:
        print(f"Trainable layer: {name}")
print(f"Total trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

# ---------------------------------------------------------
# 4. Tokenization Function
# ---------------------------------------------------------
def format_prompt(example):
    prompt = (
        f"System: {example['system']['content']}\n"
        f"User: {example['user']['content']}\n"
        f"Assistant: {example['assistant']['content']}"
    )
    return {"text": prompt}

dataset = dataset.map(format_prompt)

def tokenize_function(example):
    return tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=512
    )

tokenized_datasets = dataset.map(tokenize_function, batched=True)
print("✅ Tokenization complete.")
print_memory_usage("After tokenization")

# ---------------------------------------------------------
# 5. Data Collator (for Causal LM)
# ---------------------------------------------------------
data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

# ---------------------------------------------------------
# 6. Optimized Training Arguments (4 GB VRAM)
# ---------------------------------------------------------
training_output_dir = "C:/Users/Mujtaba/Desktop/Marketing_bot/Data/phi3_marketing_qlora" #replace with your path
print(f"📁 Training outputs will be saved to: {training_output_dir}")

training_args = TrainingArguments(
    output_dir=training_output_dir,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,
    learning_rate=2e-4,
    num_train_epochs=3,
    warmup_ratio=0.03,
    lr_scheduler_type="cosine",
    fp16=True,
    optim="paged_adamw_8bit",
    gradient_checkpointing=True,
    save_strategy="epoch",
    logging_dir=f"{training_output_dir}/logs",
    logging_steps=10,
    report_to="none",
    load_best_model_at_end=False
)

# ---------------------------------------------------------
# 7. Trainer Setup
# ---------------------------------------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["test"],
    tokenizer=tokenizer,
    data_collator=data_collator
)

print("✅ Trainer initialized. Beginning fine-tuning...")
print_memory_usage("Before training")

# ---------------------------------------------------------
# 8. Train the Model (with time tracking)
# ---------------------------------------------------------
start_time = time.time()
trainer.train()
end_time = time.time()

print_memory_usage("After training")
print(f"⏱️ Training completed in {(end_time - start_time)/60:.2f} minutes.")

# ---------------------------------------------------------
# 9. Save Fine-Tuned Model (LoRA Adapters)
# ---------------------------------------------------------
save_path = os.path.join(training_output_dir, "adapter")
trainer.model.save_pretrained(save_path)
tokenizer.save_pretrained(save_path)

print(f"✅ Fine-tuning complete! LoRA adapters saved at: {save_path}")
print("🎉 Training successfully finished.")
