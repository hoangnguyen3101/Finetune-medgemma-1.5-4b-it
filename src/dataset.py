import torch
from datasets import load_dataset, ClassLabel
from typing import Any
from config import (
    DATASET_PATH, PROMPT, TISSUE_CLASSES, TRAIN_SIZE, VALIDATION_SIZE, MODEL_ID, TEST_DATASET_PATH
)
from transformers import AutoProcessor

processor = AutoProcessor.from_pretrained(MODEL_ID)
processor.tokenizer.padding_side = "right"


def format_data(example: dict[str, Any]) -> dict[str, Any]:
    example["messages"] = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                },
                {
                    "type": "text",
                    "text": PROMPT,
                },
            ],
        },
        {
            "role": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": TISSUE_CLASSES[example["label"]],
                },
            ],
        },
    ]
    return example


def format_test_data(example: dict[str, Any]) -> dict[str, Any]:
    example["messages"] = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                },
                {
                    "type": "text",
                    "text": PROMPT,
                },
            ],
        },
    ]
    return example


def load_health_dataset():
    data = load_dataset(DATASET_PATH, split="train")
    data = data.train_test_split(
        train_size=TRAIN_SIZE,
        test_size=VALIDATION_SIZE,
        shuffle=True,
        seed=42,
    )
    # Use the test split as the validation set
    data["validation"] = data.pop("test")
    # Apply format_data
    data = data.map(format_data)
    return data


def load_test_dataset():
    test_data = load_dataset(TEST_DATASET_PATH, split="train")
    test_data = test_data.shuffle(seed=42).select(range(1000))
    test_data = test_data.map(format_test_data)
    return test_data


def collate_fn(examples: list[dict[str, Any]]):
    texts = []
    images = []
    for example in examples:
        images.append([example["image"].convert("RGB")])
        texts.append(processor.apply_chat_template(
            example["messages"], add_generation_prompt=False, tokenize=False
        ).strip())

    # Tokenize the texts and process the images
    batch = processor(text=texts, images=images, return_tensors="pt", padding=True)

    # The labels are the input_ids, with the padding and image tokens masked in
    # the loss computation
    labels = batch["input_ids"].clone()

    # Mask image tokens
    image_token_id = [
        processor.tokenizer.convert_tokens_to_ids(
            processor.tokenizer.special_tokens_map["boi_token"]
        )
    ]
    # Mask tokens that are not used in the loss computation
    labels[labels == processor.tokenizer.pad_token_id] = -100
    labels[labels == image_token_id] = -100
    labels[labels == 262144] = -100

    batch["labels"] = labels
    return batch
