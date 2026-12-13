# Automotive DPO experiment (pilot)
Python 3.10 or 3.11 recommended. Run all commands from this directory. Internet required for model download. Install a PyTorch build compatible with your GPU/driver first (GTX 1060 needs Pascal sm_61 support; CUDA 12.4 PyTorch 2.5.1 is one candidate, verify locally). CPU fallback: add --cpu to train/evaluate. No quantization or Flash Attention needed. Default model Qwen2.5-0.5B-Instruct, FP32, LoRA q/v rank 8, batch 1, gradient checkpointing. GPU memory not measured; if OOM use CPU or cloud GPU. 

## Install
```
python -m venv .venv
# Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python experiment.py selftest
```
## Pilot (smoke test, not publishable results)
```
python experiment.py generate --n-train 20 --n-val 10 --n-test 5
python experiment.py train --stage sft --limit 10
python experiment.py train --stage dpo --limit 10
python experiment.py evaluate --stage base
python experiment.py evaluate --stage sft
python experiment.py evaluate --stage dpo
python experiment.py report
```
## Main experiment (overwrite pilot outputs)
```
python experiment.py generate --n-train 500 --n-val 60 --n-test 100 --seed 42
python experiment.py train --stage sft --epochs 2 --seed 42
python experiment.py train --stage dpo --epochs 1 --beta 0.1 --seed 42
python experiment.py evaluate --stage base
python experiment.py evaluate --stage sft
python experiment.py evaluate --stage dpo
python experiment.py report
```
For validation use --split validation on each evaluation and report. Select beta/epochs on validation before running test. For each beta and training seed preserve models and results in a separate directory; defaults overwrite previous outputs. Keep generated data fixed across training seeds. Use the same model argument for every stage if changing model. DPO uses the SFT adapter as a frozen reference, separate from the policy adapter. DPO loss follows Eq. 7 of Rafailov et al.; sequence log probabilities sum completion tokens including EOS, prompt tokens excluded. The memory-saving two-pass gradient is mathematically equivalent with dropout disabled. No separate reward model or PPO.

## Output
- data/{train,validation,test,ood}.jsonl: synthetic requirements and oracle reference suites.
- data/preferences.jsonl: chosen vs four corrupted variants per train requirement.
- models/sft and models/dpo/policy: LoRA adapters.
- results/*_training.jsonl: loss per update.
- results/*_all.jsonl: raw outputs, per-requirement metrics and counts.
- results/summary.csv: macro averages (%) by model/split/logic.
- results/paired_comparison.csv: paired mean differences in percentage points and percentile bootstrap 95% intervals across requirements (not across training seeds).

Metrics: strict JSON format, correct logic label, ERA (correct cases / all produced cases; invalid/empty response scores zero), BVC (correctly tested threshold +/-1 and equal with other condition non-masking), truth-combination coverage (correct cases only), hallucination (any extra input signal), suite_pass (all correctness and coverage criteria). ERA is macro averaged in report. Higher is better except hallucination. Exact reference rows are not required for coverage. The generator deliberately restricts integer inputs to [0,250]. OOD is a signal-name/domain vocabulary shift only, not novel system behavior. No timing, state machines, ambiguous requirements, real ECU execution, structural MC/DC or safety certification. Synthetic reference and evaluator share an oracle; independent expert review and real authorized requirements are needed for stronger validity. Base vs SFT vs SFT+DPO measures incremental training, not DPO vs equally budgeted extra SFT or generic DPO. Add matched controls and repeated seeds before causal conclusions. Model training was not executed in the packaging environment; only generator and oracle self-tests were run.
