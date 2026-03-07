import os
import torch
import evaluate
from transformers import pipeline
from datasets import ClassLabel
from dataset import load_test_dataset, processor
from config import MODEL_ID, TISSUE_CLASSES, OUTPUT_DIR

# Metric configurations
accuracy_metric = evaluate.load("accuracy")
f1_metric = evaluate.load("f1")

ALT_LABELS = dict([
    (label, f"({label.replace(': ', ') ')}") for label in TISSUE_CLASSES
])

def postprocess(prediction: list[dict[str, str]], label_feature, do_full_match: bool=False) -> int:
    response_text = prediction[0]["generated_text"]
    if do_full_match:
        try:
            return label_feature.str2int(response_text)
        except ValueError:
            return -1
    for label in TISSUE_CLASSES:
        if label in response_text or ALT_LABELS[label] in response_text:
            return label_feature.str2int(label)
    return -1

def compute_metrics(predictions: list[int], references):
    metrics = {}
    metrics.update(accuracy_metric.compute(
        predictions=predictions,
        references=references,
    ))
    metrics.update(f1_metric.compute(
        predictions=predictions,
        references=references,
        average="weighted",
    ))
    return metrics

def evaluate_baseline(test_data, label_feature, references):
    print("Evaluating Baseline Model...")
    
    pt_pipe = pipeline(
        "image-text-to-text",
        model=MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )

    pt_pipe.model.generation_config.do_sample = False
    pt_pipe.model.generation_config.pad_token_id = processor.tokenizer.eos_token_id
    
    images = [[img.convert("RGB")] for img in test_data["image"]]
    texts = [
        processor.apply_chat_template(msg, add_generation_prompt=True, tokenize=False).strip()
        for msg in test_data["messages"]
    ]

    pt_outputs = pt_pipe(
        text=texts,
        images=images,
        max_new_tokens=40,
        batch_size=64,
        return_full_text=False,
    )

    pt_predictions = [postprocess(out, label_feature) for out in pt_outputs]
    pt_metrics = compute_metrics(pt_predictions, references)
    print(f"Baseline metrics: {pt_metrics}")
    
    del pt_pipe
    torch.cuda.empty_cache()


def evaluate_finetuned(test_data, label_feature, references):
    print("Evaluating Fine-tuned Model...")
    
    ft_pipe = pipeline(
        "image-text-to-text",
        model=OUTPUT_DIR,
        processor=processor,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )

    ft_pipe.model.generation_config.do_sample = False
    ft_pipe.model.generation_config.pad_token_id = processor.tokenizer.eos_token_id
    processor.tokenizer.padding_side = "left"
    
    images = [[img.convert("RGB")] for img in test_data["image"]]
    texts = [
        processor.apply_chat_template(msg, add_generation_prompt=True, tokenize=False).strip()
        for msg in test_data["messages"]
    ]

    ft_outputs = ft_pipe(
        text=texts,
        images=images,
        max_new_tokens=20,
        batch_size=1,
        return_full_text=False,
    )

    ft_predictions = [postprocess(out, label_feature, do_full_match=True) for out in ft_outputs]
    ft_metrics = compute_metrics(ft_predictions, references)
    print(f"Fine-tuned metrics: {ft_metrics}")
    
    del ft_pipe
    torch.cuda.empty_cache()

def main():
    print("Loading test dataset...")
    test_data = load_test_dataset()

    test_data = test_data.cast_column(
        "label",
        ClassLabel(names=TISSUE_CLASSES)
    )

    label_feature = test_data.features["label"]
    references = test_data["label"]

    evaluate_baseline(test_data, label_feature, references)
    evaluate_finetuned(test_data, label_feature, references)

if __name__ == "__main__":
    main()
