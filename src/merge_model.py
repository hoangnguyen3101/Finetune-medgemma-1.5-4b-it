import torch
from transformers import AutoProcessor, AutoModelForImageTextToText
from peft import PeftModel
from config import MODEL_ID, OUTPUT_DIR, MERGED_MODEL_DIR
import os

def merge_lora():
    print(f"Loading base model: {MODEL_ID}")
    
    # Load processor
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    
    # Load base model in BF16
    base_model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="cpu", # Use CPU for merging to avoid OOM if GPU is small, or "auto" if enough VRAM
        trust_remote_code=True
    )
    
    print(f"Loading LoRA adapters from: {OUTPUT_DIR}")
    # Load Peft model
    model = PeftModel.from_pretrained(
        base_model,
        OUTPUT_DIR,
        torch_dtype=torch.bfloat16,
    )
    
    print("Merging weights...")
    # Merge and unload
    merged_model = model.merge_and_unload()
    
    print(f"Saving merged model to: {MERGED_MODEL_DIR}")
    # Save merged model and processor
    merged_model.save_pretrained(MERGED_MODEL_DIR)
    processor.save_pretrained(MERGED_MODEL_DIR)
    
    print("✅ Merge completed successfully!")

if __name__ == "__main__":
    if not os.path.exists(MERGED_MODEL_DIR):
        os.makedirs(MERGED_MODEL_DIR)
    merge_lora()
