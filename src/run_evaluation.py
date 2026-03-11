import os
import torch
import evaluate
import gc
from transformers import pipeline
from datasets import ClassLabel
from dataset import load_test_dataset, processor
from config import MODEL_ID, TISSUE_CLASSES, OUTPUT_DIR, MERGED_MODEL_DIR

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
    
    pt_predictions = []
    for i in range(len(test_data)):
        example = test_data[i]
        image = example["image"].convert("RGB")
        msg = example["messages"]
        text = processor.apply_chat_template(msg, add_generation_prompt=True, tokenize=False).strip()
        
        output = pt_pipe(
            text=text,
            images=[image],
            max_new_tokens=40,
            return_full_text=False,
        )
        pt_predictions.append(postprocess(output, label_feature))
        
        if i % 100 == 0:
            print("Processed {}/{} baseline images...".format(i, len(test_data)))

    pt_metrics = compute_metrics(pt_predictions, references)
    print("Baseline metrics: {}".format(pt_metrics))
    
    del pt_pipe
    gc.collect()
    torch.cuda.empty_cache()


def evaluate_finetuned(test_data, label_feature, references):
    print("Evaluating Fine-tuned Model (Merged)...")
    
    model_path = MERGED_MODEL_DIR if os.path.exists(MERGED_MODEL_DIR) else OUTPUT_DIR
    print("Loading model from: {}".format(model_path))

    ft_pipe = pipeline(
        "image-text-to-text",
        model=model_path,
        processor=processor,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )

    ft_pipe.model.generation_config.do_sample = False
    ft_pipe.model.generation_config.pad_token_id = processor.tokenizer.eos_token_id
    processor.tokenizer.padding_side = "left"
    
    ft_predictions = []
    for i in range(len(test_data)):
        example = test_data[i]
        image = example["image"].convert("RGB")
        msg = example["messages"]
        text = processor.apply_chat_template(msg, add_generation_prompt=True, tokenize=False).strip()
        
        output = ft_pipe(
            text=text,
            images=[image],
            max_new_tokens=20,
            return_full_text=False,
        )
        ft_predictions.append(postprocess(output, label_feature, do_full_match=True))
        
        if i % 100 == 0:
            print("Processed {}/{} fine-tuned images...".format(i, len(test_data)))

    ft_metrics = compute_metrics(ft_predictions, references)
    print("Fine-tuned metrics: {}".format(ft_metrics))
    
    del ft_pipe
    gc.collect()
    torch.cuda.empty_cache()

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip_baseline", action="store_true", help="Skip baseline evaluation")
    args = parser.parse_args()

    print("Loading test dataset...")
    test_data = load_test_dataset()

    test_data = test_data.cast_column(
        "label",
        ClassLabel(names=TISSUE_CLASSES)
    )

    label_feature = test_data.features["label"]
    references = test_data["label"]

    if not args.skip_baseline:
        evaluate_baseline(test_data, label_feature, references)
    
    evaluate_finetuned(test_data, label_feature, references)

if __name__ == "__main__":
    main()
