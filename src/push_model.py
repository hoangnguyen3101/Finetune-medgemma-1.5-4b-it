from huggingface_hub import login, upload_folder

# (optional) Login with your Hugging Face credentials
login()

# Push your model files
upload_folder(folder_path="/home/hoangnv/AICD_HA/Medgemma/checkpoints/medgemma-1.5-4b-it-sft-lora-crc100k", repo_id="hoangnguyen311111/finetune-medgemma-1.5-4b-it-sft-lora-crc100k", repo_type="model")
