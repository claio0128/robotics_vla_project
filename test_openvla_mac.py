import torch
from transformers import AutoModelForVision2Seq, AutoProcessor
from PIL import Image
import requests
import os

# --- 1. CONFIGURATION ---
MODEL_ID = "openvla/openvla-7b"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
# Note: You need torchao for 4-bit quantization on Apple Silicon
# pip install torchao

# --- 2. LOAD MODEL AND PROCESSOR ---
print(f"Loading {MODEL_ID} to {DEVICE}...")
print("Note: This requires ~15GB of RAM (standard) or ~7GB (with quantization).")

# We load the processor first
processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)

# Load the model. 
# On Mac, we use torch_dtype=torch.float16 for the best balance of speed/memory.
model = AutoModelForVision2Seq.from_pretrained(
    MODEL_ID, 
    torch_dtype=torch.float16, 
    low_cpu_mem_usage=True, 
    trust_remote_code=True
)

# --- 3. QUANTIZATION (Optional but highly recommended for Mac Mini) ---
# To use this, run: pip install torchao
try:
    from torchao.quantization import quantize_, Int8WeightOnlyConfig
    print("Applying 8-bit weight-only quantization for Mac...")
    # Use version 2 as suggested by the warning
    quantize_(model, Int8WeightOnlyConfig(version=2))
except ImportError as e:
    print(f"Warning: 'torchao' import issue: {e}. Running in standard float16 mode.")
except Exception as e:
    print(f"Warning: Quantization error: {e}. Running in standard float16 mode.")

model.to(DEVICE)
print("Model loaded and ready.")

# --- 4. PREPARE INPUT ---
# Reliable sample image (a generic kitchen/tabletop scene)
url = "http://images.cocodataset.org/val2017/000000039769.jpg"
headers = {"User-Agent": "Mozilla/5.0"}

try:
    print(f"Downloading sample image from {url}...")
    response = requests.get(url, headers=headers, stream=True, timeout=10)
    response.raise_for_status()
    image = Image.open(response.raw)
except Exception as e:
    print(f"Warning: Could not download image: {e}. Creating a dummy image.")
    image = Image.new("RGB", (224, 224), color=(73, 109, 137))

# Example Instruction
instruction = "Pick up the object."

# Format the prompt correctly for OpenVLA
# Prompt format: "In: [instruction]\nOut:"
prompt = f"In: {instruction}\nOut:"

# --- 5. INFERENCE ---
print(f"\nInstruction: {instruction}")
print("Running inference...")

# Preprocess image and text
inputs = processor(text=prompt, images=image, return_tensors="pt").to(DEVICE, dtype=torch.float16)

# Generate action
with torch.inference_mode():
    # OpenVLA's predict_action expects 'input_ids' and 'pixel_values'
    # The indexing error in your log happens because it's trying to index the 'inputs' object directly.
    # We'll pass the components explicitly.
    action = model.predict_action(
        input_ids=inputs["input_ids"],
        pixel_values=inputs["pixel_values"],
        unnorm_key="bridge_orig"
    )

print("\n--- GENERATED ACTION ---")
print(f"Delta X:      {action[0]:.4f}")
print(f"Delta Y:      {action[1]:.4f}")
print(f"Delta Z:      {action[2]:.4f}")
print(f"Delta Roll:   {action[3]:.4f}")
print(f"Delta Pitch:  {action[4]:.4f}")
print(f"Delta Yaw:    {action[5]:.4f}")
print(f"Gripper:      {action[6]:.4f} (Close < 0.5, Open > 0.5)")
