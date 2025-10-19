# -------------------------------------------------------------
# Compare Base Phi-3 Mini vs Fine-Tuned LoRA — Sequentially
# Optimized for Low VRAM GPUs (e.g. GTX 1650, 4 GB)
# -------------------------------------------------------------
import torch, os, json, textwrap, gc, time
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import AutoPeftModelForCausalLM

# -------------------------------------------------------------
# Configuration
# -------------------------------------------------------------
base_model_name = "microsoft/Phi-3-mini-4k-instruct"
adapter_path = r"C:/Users/Mujtaba/Desktop/Marketing_bot/Data/phi3_marketing_qlora/adapter"
offload_dir = r"C:/Users/Mujtaba/Desktop/Marketing_bot/offload_cache"
os.makedirs(offload_dir, exist_ok=True)
# replace with your own path
prompt = """System: You are a professional marketing assistant.
User: Write a witty Instagram caption promoting an eco-friendly skincare line launch in Lahore.
Assistant:"""

dtype = torch.float16 if torch.cuda.is_available() else torch.float32
device = "cuda" if torch.cuda.is_available() else "cpu"

# -------------------------------------------------------------
# Helper: generate response from model
# -------------------------------------------------------------
def generate_response(model, tokenizer, prompt, name):
    print(f"\n🧠 Generating response using {name}...\n")
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    start = time.time()
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            temperature=0.8,
            top_p=0.9,
            do_sample=True
        )
    end = time.time()
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    text = text.replace(prompt, "").strip()
    elapsed = end - start
    print(f"✅ {name} done in {elapsed:.2f}s\n")
    return text

# -------------------------------------------------------------
# Helper: cleanup GPU memory
# -------------------------------------------------------------
def clear_memory():
    torch.cuda.empty_cache()
    gc.collect()

# -------------------------------------------------------------
# STEP 1 — Base Model
# -------------------------------------------------------------
print("🚀 Loading Base Phi-3 Mini (4-bit)...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=dtype
)
tokenizer = AutoTokenizer.from_pretrained(base_model_name)
tokenizer.pad_token = tokenizer.eos_token

base_model = AutoModelForCausalLM.from_pretrained(
    base_model_name,
    torch_dtype=dtype,
    device_map="auto",
    quantization_config=bnb_config,
    offload_folder=offload_dir
)
base_output = generate_response(base_model, tokenizer, prompt, "Base Phi-3 Mini")

# Save base result
with open("base_result.json", "w", encoding="utf-8") as f:
    json.dump({"response": base_output}, f, ensure_ascii=False, indent=2)

# Free VRAM
del base_model
clear_memory()
print("🧹 Base model unloaded.\n")

# -------------------------------------------------------------
# STEP 2 — Fine-Tuned LoRA Model
# -------------------------------------------------------------
print("🚀 Loading Fine-Tuned LoRA Model (4-bit)...")
ft_model = AutoPeftModelForCausalLM.from_pretrained(
    adapter_path,
    torch_dtype=dtype,
    device_map="auto",
    quantization_config=bnb_config,
    offload_folder=offload_dir,
)
ft_output = generate_response(ft_model, tokenizer, prompt, "Fine-Tuned LoRA")

with open("ft_result.json", "w", encoding="utf-8") as f:
    json.dump({"response": ft_output}, f, ensure_ascii=False, indent=2)

del ft_model
clear_memory()
print("🧹 Fine-tuned model unloaded.\n")

# -------------------------------------------------------------
# STEP 3 — Comparison
# -------------------------------------------------------------
print("\n" + "=" * 120)
print("📊 COMPARISON RESULTS\n")
print("🧩 PROMPT:\n")
print(textwrap.fill(prompt, width=110))
print("\n" + "-" * 120)

print("\n💡 BASE MODEL RESPONSE:\n")
print(textwrap.fill(base_output, width=110))
print("\n" + "-" * 120)

print("\n🔥 FINE-TUNED MODEL RESPONSE:\n")
print(textwrap.fill(ft_output, width=110))
print("\n" + "=" * 120)

# Optional HTML output for side-by-side comparison
html_path = "comparison_result.html"
html = f"""
<html><body style="font-family:Arial;margin:30px;">
<h2>Marketing Model Comparison</h2>
<h4>Prompt</h4><pre>{prompt}</pre>
<hr>
<table border="1" cellspacing="0" cellpadding="10" width="100%">
<tr>
<th>Base Phi-3 Mini</th>
<th>Fine-Tuned Marketing LoRA</th>
</tr>
<tr>
<td style="vertical-align:top">{base_output}</td>
<td style="vertical-align:top">{ft_output}</td>
</tr>
</table>
</body></html>
"""
with open(html_path, "w", encoding="utf-8") as f:
    f.write(html)
print(f"\n📄 Visual comparison saved as: {os.path.abspath(html_path)}")
