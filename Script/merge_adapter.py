# -------------------------------------------------------------
# Merge Fine-Tuned LoRA Adapters with Base Phi-3 Mini Model
# Output: A single merged model ready for inference or upload
# -------------------------------------------------------------
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import AutoPeftModelForCausalLM, PeftModel
import os

# -------------------------------------------------------------
# 1. Paths
# -------------------------------------------------------------
base_model_name = "microsoft/Phi-3-mini-4k-instruct"
adapter_path = r"C:/Users/Mujtaba/Desktop/Marketing_bot/Data/phi3_marketing_qlora/adapter"
output_dir = r"C:/Users/Mujtaba/Desktop/Marketing_bot/Data/phi3_marketing_merged"
# replace with your own paths
os.makedirs(output_dir, exist_ok=True)

# -------------------------------------------------------------
# 2. Load base model and adapter in 4-bit mode
# -------------------------------------------------------------
print("🚀 Loading base model...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16
)

base_model = AutoModelForCausalLM.from_pretrained(
    base_model_name,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
)
print("✅ Base model loaded.")

print("🔗 Loading fine-tuned LoRA adapter...")
model = PeftModel.from_pretrained(base_model, adapter_path)
print("✅ Adapter loaded and attached.")

# -------------------------------------------------------------
# 3. Merge LoRA weights into base model
# -------------------------------------------------------------
print("🧩 Merging LoRA weights into base model...")
merged_model = model.merge_and_unload()
print("✅ Merge complete — all adapter layers integrated.")

# -------------------------------------------------------------
# 4. Save the merged model
# -------------------------------------------------------------
print(f"💾 Saving merged model to: {output_dir}")
merged_model.save_pretrained(output_dir)
tokenizer = AutoTokenizer.from_pretrained(base_model_name)
tokenizer.save_pretrained(output_dir)

print("🎉 Done! Merged model is ready for inference or upload.")
print("\n✅ Example usage:")
print(f"""
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model = AutoModelForCausalLM.from_pretrained("{output_dir}", torch_dtype=torch.float16, device_map="auto")
tokenizer = AutoTokenizer.from_pretrained("{output_dir}")

prompt = "Write a catchy Instagram caption for an eco-friendly skincare brand."
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
outputs = model.generate(**inputs, max_new_tokens=100)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
""")
