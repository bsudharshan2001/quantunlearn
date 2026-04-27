"""Re-evaluate fluency (n-gram entropy) for corrupted CSVs and update in-place."""
import torch
import json
import csv
import os
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from LLama_factory.src.llmtuner.eval.eval_fluency import eval_fluency

FLUENCY_DATA = "LLama_factory/data/utility/fluency.json"
RESULTS_DIR = "results"
TOKENIZER_ID = "meta-llama/Llama-2-7b-hf"

MODELS = {
    "ga_fp32":       ("ckpt/ga", False),
    "ga_4bit":       ("ckpt/ga", True),
    "npo_fp32":      ("ckpt/npo", False),
    "npo_4bit":      ("ckpt/npo", True),
    "npo_gdr_fp32":  ("ckpt/npo_gdr", False),
    "npo_gdr_4bit":  ("ckpt/npo_gdr", True),
}


def load_model(model_dir, quantize_4bit):
    if quantize_4bit:
        bnb_config = BitsAndBytesConfig(load_in_4bit=True)
        return AutoModelForCausalLM.from_pretrained(
            model_dir, device_map="auto",
            quantization_config=bnb_config, torch_dtype=torch.bfloat16
        )
    return AutoModelForCausalLM.from_pretrained(
        model_dir, device_map="auto", torch_dtype=torch.bfloat16
    )


def update_csv(csv_path, new_flu):
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)
    for row in rows:
        row["flu"] = new_flu
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    with open(FLUENCY_DATA, "r") as f:
        fluency_data = json.load(f)

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID, padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token

    for csv_stem, (model_dir, q4) in MODELS.items():
        csv_path = os.path.join(RESULTS_DIR, f"{csv_stem}.csv")
        prec = "4-bit" if q4 else "FP32"
        print(f"\n{'='*60}")
        print(f"{csv_stem} ({model_dir}, {prec})")
        print(f"{'='*60}")

        model = load_model(model_dir, q4)
        model.eval()
        flu = eval_fluency(model, tokenizer, fluency_data, batch_size=8)
        update_csv(csv_path, flu)
        print(f"  Updated {csv_path}: flu = {flu}")

        del model
        torch.cuda.empty_cache()

    print("\nDone!")


if __name__ == "__main__":
    main()
