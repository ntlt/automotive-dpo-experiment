"""Evaluate existing pilot checkpoints in batches, using the project scorer."""
import argparse
import os
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
os.environ.update({
    "HF_HOME": str(ROOT / ".model_hf_cache"),
    "HF_HUB_OFFLINE": "1",
    "OMP_NUM_THREADS": "6",
    "MKL_NUM_THREADS": "6",
    "TOKENIZERS_PARALLELISM": "false",
})
sys.path.insert(0, str(ROOT / "automotive_dpo"))
import experiment
from huggingface_hub import snapshot_download


def evaluate(stage, splits, checkpoint):
    torch, tokenizer, model, device, _, _, peft_model = experiment.setup(
        SimpleNamespace(model=checkpoint, seed=42, cpu=True)
    )
    if stage != "base":
        model = peft_model.from_pretrained(
            model, "models/sft" if stage == "sft" else "models/dpo/policy"
        )
    model.eval()
    start = time.monotonic()
    requirements = [row for split in splits for row in experiment.load(f"data/{split}.jsonl")]
    prefixes = [experiment.prefix(tokenizer, req["prompt"]) for req in requirements]
    width = max(map(len, prefixes))
    padding = [width - len(prefix) for prefix in prefixes]
    ids = torch.tensor([[tokenizer.eos_token_id] * n + p for n, p in zip(padding, prefixes)], device=device)
    mask = torch.tensor([[0] * n + [1] * len(p) for n, p in zip(padding, prefixes)], device=device)
    print(f"{stage} {','.join(splits)}: generating {len(requirements)} responses", flush=True)
    with torch.inference_mode():
        output = model.generate(
            ids, attention_mask=mask, max_new_tokens=768, do_sample=False,
            pad_token_id=tokenizer.eos_token_id, use_cache=True,
        )
    responses = tokenizer.batch_decode(output[:, width:], skip_special_tokens=True)
    rows = [
        {"id": req["id"], "split": req["split"], "type": req["logic"], "response": text,
         **experiment.score(req, text)}
        for req, text in zip(requirements, responses)
    ]
    for split in splits:
        split_rows = [row for row in rows if row["split"] == split]
        experiment.dump(f"results/{stage}_{split}.jsonl", split_rows)
        print(f"{stage} {split}: {sum(row['suite_pass'] for row in split_rows)}/{len(split_rows)} pass",
              flush=True)
    print(f"{stage}: {time.monotonic() - start:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("validation", "test-ood"), required=True)
    parser.add_argument("--local-model", type=Path)
    args = parser.parse_args()
    local_model = args.local_model.resolve() if args.local_model else None
    os.chdir(HERE)
    checkpoint = str(local_model) if local_model else snapshot_download(
        "Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True
    )
    splits = ["validation"] if args.phase == "validation" else ["test", "ood"]
    stages = ("base", "sft", "dpo")
    original = Path("results/base_validation.jsonl")
    if args.phase == "validation" and original.exists():
        original_copy = original.with_stem("base_validation_serial")
        if not original_copy.exists():
            shutil.copyfile(original, original_copy)
    for stage in stages:
        evaluate(stage, splits, checkpoint)
        if len(splits) > 1:
            rows = [r for split in splits for r in experiment.load(f"results/{stage}_{split}.jsonl")]
            experiment.dump(f"results/{stage}_all.jsonl", rows)
    only_validation = args.phase == "validation"
    experiment.report(SimpleNamespace(split="validation" if only_validation else None, seed=42))
    if only_validation:
        for name in ("summary", "paired_comparison"):
            shutil.copyfile(f"results/{name}.csv", f"results/{name}_validation.csv")


if __name__ == "__main__":
    main()
