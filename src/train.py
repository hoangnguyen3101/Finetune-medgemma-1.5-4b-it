import os
import torch
from trl import SFTConfig, SFTTrainer

from config import (
    NUM_TRAIN_EPOCHS, LEARNING_RATE, PER_DEVICE_TRAIN_BATCH_SIZE,
    PER_DEVICE_EVAL_BATCH_SIZE, GRADIENT_ACCUMULATION_STEPS,
    MAX_GRAD_NORM, WARMUP_RATIO, OUTPUT_DIR
)
from dataset import load_health_dataset, collate_fn, processor
from model import get_model_and_peft_config

def main():
    print("Loading dataset...")
    data = load_health_dataset()
    
    print("Loading model and PEFT configuration...")
    model, peft_config = get_model_and_peft_config()

    print("Configuring SFTTrainer arguments...")
    args = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_TRAIN_EPOCHS,
        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        gradient_checkpointing=True,
        optim="adamw_torch_fused",
        logging_steps=50,
        save_strategy="epoch",
        eval_strategy="steps",
        eval_steps=50,
        learning_rate=LEARNING_RATE,
        bf16=True,
        max_grad_norm=MAX_GRAD_NORM,
        warmup_ratio=WARMUP_RATIO,
        lr_scheduler_type="linear",
        push_to_hub=True,
        report_to="tensorboard",
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataset_kwargs={"skip_prepare_dataset": True},
        remove_unused_columns=False,
        label_names=["labels"],
    )

    print("Initializing SFTTrainer...")
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=data["train"],
        eval_dataset=data["validation"].shuffle().select(range(200)),  # Use subset of validation set for faster run
        peft_config=peft_config,
        processing_class=processor,
        data_collator=collate_fn,
    )

    print("Starting training...")
    trainer.train()

    print("Saving the final model...")
    trainer.save_model()
    
    print("Cleaning up memory...")
    del model
    del trainer
    torch.cuda.empty_cache()

    print("Fine-tuning completed successfully!")

if __name__ == "__main__":
    main()
