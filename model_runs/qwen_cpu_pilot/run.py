import argparse, os, subprocess, sys, time
from pathlib import Path
root=Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser()
parser.add_argument('--local-model', type=Path)
args=parser.parse_args()
os.environ.update({
    'HF_HOME': str(root/'.model_hf_cache'),
    'HF_HUB_OFFLINE': '1',
    'OMP_NUM_THREADS': '6',
    'MKL_NUM_THREADS': '6',
    'TOKENIZERS_PARALLELISM': 'false',
    'PYTHONUNBUFFERED': '1',
})
from huggingface_hub import snapshot_download
work=root/'model_runs/qwen_cpu_pilot'
entry=root/'automotive_dpo/experiment.py'
repo='Qwen/Qwen2.5-0.5B-Instruct'
model_dir=args.local_model.resolve() if args.local_model else Path(snapshot_download(repo, local_files_only=True))
if not (model_dir/'model.safetensors').is_file():
    raise SystemExit(f'Weights missing in {model_dir}. Provide the complete Qwen checkpoint directory.')
print(f'Checkpoint: {model_dir}', flush=True)
model=['--model', str(model_dir), '--cpu', '--seed', '42']
def invoke(label, args, script=entry):
    print(label, flush=True)
    start=time.monotonic()
    with (work/f'{label}.log').open('w', encoding='utf-8') as log:
        with subprocess.Popen([sys.executable, '-u', str(script)]+args,cwd=work,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,encoding='utf-8',errors='replace') as process:
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end='', flush=True)
            rc=process.wait()
    if rc:
        raise SystemExit(rc)
    print(f'{label}: {time.monotonic()-start:.1f}s', flush=True)
invoke('selftest', ['selftest'])
invoke('base_smoke', ['evaluate','--stage','base','--split','validation','--limit','1']+model)
invoke('sft_training', ['train','--stage','sft','--epochs','2']+model)
invoke('dpo_training', ['train','--stage','dpo','--epochs','1','--beta','0.1']+model)
for phase in ('validation', 'test-ood'):
    invoke(phase, ['--phase', phase, '--local-model', str(model_dir)], script=work/'evaluate_batch.py')
