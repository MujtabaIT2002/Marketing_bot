import torch
from transformers import AutoTokenizer, BitsAndBytesConfig, TextStreamer
from peft import AutoPeftModelForCausalLM
import time
import os

# ---------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------
adapter_path = r"C:/Users/Mujtaba/Desktop/Marketing_bot/Data/phi3_marketing_qlora/adapter"
base_model_name = "microsoft/Phi-3-mini-4k-instruct"
#replace with your own path
prompt = """
User: Generate a short and catchy Instagram caption for a new organic lip balm.
"""

# ---------------------------------------------------------
# 2. Load Fine-Tuned LoRA Model with Quantization + Offload
# ---------------------------------------------------------
print("🚀 Loading fine-tuned LoRA model in 4-bit mode...")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16
)

model = AutoPeftModelForCausalLM.from_pretrained(
    adapter_path,
    device_map="auto",
    torch_dtype=torch.float16,
    quantization_config=bnb_config,
    offload_folder="offload_cache",  # will store swapped layers here if VRAM full
)

tokenizer = AutoTokenizer.from_pretrained(base_model_name)
tokenizer.pad_token = tokenizer.eos_token

print("✅ Model and tokenizer loaded successfully!")

# ---------------------------------------------------------
# 3. Prepare input and enable token streaming
# ---------------------------------------------------------
inputs = tokenizer(prompt, return_tensors="pt").to("cuda" if torch.cuda.is_available() else "cpu")

# Streamer prints tokens as they’re generated
streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

# ---------------------------------------------------------
# 4. Generate response (with timing)
# ---------------------------------------------------------
print("🧠 Generating response...\n")
start_time = time.time()

with torch.inference_mode():
    output = model.generate(
        **inputs,
        max_new_tokens=120,
        temperature=0.7,
        top_p=0.9,
        do_sample=True,
        streamer=streamer
    )

end_time = time.time()

# ---------------------------------------------------------
# 5. Decode & Report Stats
# ---------------------------------------------------------
decoded = tokenizer.decode(output[0], skip_special_tokens=True)
response_text = decoded[len(prompt):].strip()

elapsed = end_time - start_time
tokens_generated = len(tokenizer.tokenize(response_text))
tps = tokens_generated / elapsed if elapsed > 0 else 0

print("\n" + "=" * 50)
print(f"🕒 Generation Time: {elapsed:.2f} sec")
print(f"🧩 Tokens Generated: {tokens_generated}")
print(f"⚡ Speed: {tps:.2f} tokens/sec")
print("=" * 50)

print("\n🗣️ Model Response:\n")
print(response_text)
