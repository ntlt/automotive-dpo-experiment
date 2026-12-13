import argparse, json, random, csv, itertools, pathlib, statistics
P=pathlib.Path
SYSTEM='You are an automotive software test engineer. Return only valid JSON: {"logic":"AND or OR or SINGLE","tests":[{"inputs":{"signal":integer},"expected":0 or 1}]}. Cover each boundary at threshold-1, threshold, threshold+1 while other conditions permit its effect, and all truth combinations. Do not invent signals.'
def dump(path, rows):
    P(path).parent.mkdir(parents=True,exist_ok=True)
    P(path).write_text(''.join(json.dumps(r)+'\n' for r in rows))
def load(path): return [json.loads(x) for x in P(path).read_text().splitlines() if x]
def truth(c,v): return v>c['threshold'] if c['op']=='>' else v>=c['threshold'] if c['op']=='>=' else v<c['threshold'] if c['op']=='<' else v<=c['threshold']
def oracle(r, inputs):
    vals=[truth(c,inputs[c['signal']]) for c in r['conditions']]
    return int(any(vals) if r['logic']=='OR' else all(vals))
def representative(c, target):
    return next(v for v in [c['threshold']-1,c['threshold']+1] if truth(c,v)==target)
def obligations(r):
    cs=r['conditions']; points=set()
    for bits in itertools.product([False,True],repeat=len(cs)):
        points.add(tuple(representative(c,b) for c,b in zip(cs,bits)))
    for i,c in enumerate(cs):
        for delta in [-1,0,1]:
            points.add(tuple(c['threshold']+delta if j==i else representative(d,r['logic']!='OR') for j,d in enumerate(cs)))
    return sorted(points)
def inputs_for(r,p): return dict(zip([c['signal'] for c in r['conditions']],p))
def reference(r): return {'logic':r['logic'],'tests':[{'inputs':inputs_for(r,p),'expected':oracle(r,inputs_for(r,p))} for p in obligations(r)]}
def generate(a):
    rng=random.Random(a.seed); rows=[]; pairs=[]; seen=set()
    for split,n,signals in [('train',a.n_train,['EngineSpeed','CoolantTemp','TorqueRequest']),('validation',a.n_val,['EngineSpeed','CoolantTemp','TorqueRequest']),('test',a.n_test,['EngineSpeed','CoolantTemp','TorqueRequest']),('ood',a.n_test,['GearboxSpeed','ClutchTemp','ShiftTorque'])]:
        for i in range(n):
            while True:
                logic=rng.choice(['SINGLE','AND','OR']); cs=[{'signal':s,'op':rng.choice(['>','>=','<','<=']),'threshold':rng.randint(10,200)} for s in rng.sample(signals,1 if logic=='SINGLE' else 2)]
                key=json.dumps([logic,sorted(cs,key=lambda c:c['signal'])],sort_keys=True)
                if key not in seen: seen.add(key); break
            rid=f'{split.upper()}_{i:04d}'; expr=(' '+logic+' ').join(f"{c['signal']} {c['op']} {c['threshold']}" for c in cs)
            r={'id':rid,'split':split,'logic':logic,'conditions':cs,'prompt':f'{rid}: The software shall set LimitationActive to 1 if {expr}; otherwise set it to 0. Inputs are integer values with valid range 0 to 250 and resolution 1. Design software unit tests.'}
            r['chosen']=json.dumps(reference(r),separators=(',',':')); rows.append(r)
            if split=='train':
                for kind in ['wrong_expected','missing_boundary','wrong_logic','invented_signal']:
                    bad=reference(r)
                    if kind=='wrong_expected': t=rng.choice(bad['tests']); t['expected']=1-t['expected']
                    elif kind=='missing_boundary': bad['tests'].pop(next(j for j,t in enumerate(bad['tests']) if any(t['inputs'][c['signal']]==c['threshold'] for c in cs)))
                    elif kind=='wrong_logic': bad['logic']='OR' if logic!='OR' else 'AND'
                    else: bad['tests'][0]['inputs']['UnknownSignal']=1
                    pairs.append({'id':rid,'prompt':r['prompt'],'chosen':r['chosen'],'rejected':json.dumps(bad,separators=(',',':')),'error':kind})
        dump(f'data/{split}.jsonl',[r for r in rows if r['split']==split])
    dump('data/preferences.jsonl',pairs); print('Generated',len(rows),'requirements and',len(pairs),'pairs')
def score(r,text):
    m={'format':0,'logic':0,'era':0.,'bvc':0.,'truth_coverage':0.,'hallucination':0,'invalid_cases':0,'test_count':0,'correct_cases':0,'suite_pass':0}
    try: obj=json.loads(text.strip()); tests=obj['tests']; assert isinstance(tests,list) and tests
    except (ValueError,KeyError,TypeError,AssertionError): return m
    m['format']=1; m['logic']=int(obj.get('logic')==r['logic']); cs=r['conditions']; names={c['signal'] for c in cs}; correct=set(); combos=set(); boundary=set()
    m['test_count']=len(tests)
    for t in tests:
        try:
            inp=t['inputs']; out=t['expected']; assert isinstance(inp,dict)
            if set(inp)-names: m['hallucination']=1
            assert set(inp)==names and all(type(v)==int and 0<=v<=250 for v in inp.values()) and type(out)==int and out in (0,1)
        except (TypeError,KeyError,AssertionError): m['invalid_cases']+=1; continue
        if out!=oracle(r,inp): continue
        m['correct_cases']+=1; bits=tuple(truth(c,inp[c['signal']]) for c in cs); combos.add(bits)
        for i,c in enumerate(cs):
            delta=inp[c['signal']]-c['threshold']
            if delta in (-1,0,1) and all(bits[j]==(r['logic']!='OR') for j in range(len(cs)) if j!=i): boundary.add((i,delta))
    m['era']=m['correct_cases']/len(tests); m['bvc']=len(boundary)/(3*len(cs)); m['truth_coverage']=len(combos)/(2**len(cs)); m['suite_pass']=int(m['logic']==1 and m['era']==m['bvc']==m['truth_coverage']==1); return m
def setup(a):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from peft import LoraConfig, get_peft_model, PeftModel
    set_seed(a.seed); device='cuda' if torch.cuda.is_available() and not a.cpu else 'cpu'; print('Device:',device)
    tok=AutoTokenizer.from_pretrained(a.model); base=AutoModelForCausalLM.from_pretrained(a.model,torch_dtype=torch.float32,attn_implementation='eager').to(device)
    return torch,tok,base,device,LoraConfig,get_peft_model,PeftModel

def prefix(tok,prompt): return tok.apply_chat_template([{'role':'system','content':SYSTEM},{'role':'user','content':prompt}],tokenize=True,add_generation_prompt=True)
def seq_logp(torch,model,tok,row,answer,device):
    pre=prefix(tok,row['prompt']); tail=tok.encode(answer,add_special_tokens=False)+[tok.eos_token_id]; ids=torch.tensor([pre+tail],device=device)
    logits=model(input_ids=ids,use_cache=False).logits[0,len(pre)-1:-1].float(); targets=ids[0,len(pre):]; lp=-torch.nn.functional.cross_entropy(logits,targets,reduction='none'); return lp.sum(),len(tail)
def train(a):
    torch,tok,base,dev,LC,get,PM=setup(a); sft=a.stage=='sft'; rows=load('data/train.jsonl' if sft else 'data/preferences.jsonl'); rng=random.Random(a.seed)
    if sft: model=get(base,LC(r=8,lora_alpha=16,lora_dropout=0.,target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
    else: model=PM.from_pretrained(base,'models/sft',adapter_name='policy',is_trainable=True); model.load_adapter('models/sft',adapter_name='reference',is_trainable=False); model.set_adapter('policy')
    model.config.use_cache=False; model.gradient_checkpointing_enable(); model.enable_input_require_grads(); model.print_trainable_parameters()
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=a.lr or (2e-4 if sft else 5e-5)); logs=[]; step=0
    for epoch in range(a.epochs):
        rng.shuffle(rows); selected=rows[:a.limit] if a.limit else rows
        for row in selected:
            opt.zero_grad(set_to_none=True)
            if sft:
                model.train(); lp,n=seq_logp(torch,model,tok,row,row['chosen'],dev); loss=-lp/n; loss.backward()
            else:
                model.set_adapter('reference'); model.eval()
                with torch.no_grad(): rw,_=seq_logp(torch,model,tok,row,row['chosen'],dev); rl,_=seq_logp(torch,model,tok,row,row['rejected'],dev)
                model.set_adapter('policy'); model.train()
                # Two separate forward/backward passes give exact DPO gradient with dropout disabled.
                with torch.no_grad(): pw,_=seq_logp(torch,model,tok,row,row['chosen'],dev); pl,_=seq_logp(torch,model,tok,row,row['rejected'],dev); z=a.beta*((pw-pl)-(rw-rl)); loss=-torch.nn.functional.logsigmoid(z); weight=a.beta*torch.sigmoid(-z)
                pw,_=seq_logp(torch,model,tok,row,row['chosen'],dev); (-weight*pw).backward(); pl,_=seq_logp(torch,model,tok,row,row['rejected'],dev); (weight*pl).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); step+=1; logs.append({'step':step,'epoch':epoch+1,'loss':float(loss.detach())})
            if step%10==0: print(a.stage,step,logs[-1]['loss'],flush=True)
    out=P('models')/a.stage; out.mkdir(parents=True,exist_ok=True); model.save_pretrained(out,selected_adapters=['default' if sft else 'policy']); tok.save_pretrained(out); dump(f'results/{a.stage}_training.jsonl',logs)
def evaluate(a):
    torch,tok,base,dev,LC,get,PM=setup(a)
    model=base if a.stage=='base' else PM.from_pretrained(base,'models/sft' if a.stage=='sft' else 'models/dpo/policy'); model.eval(); results=[]
    for split in ['test','ood'] if not a.split else [a.split]:
        rows=load(f'data/{split}.jsonl'); rows=rows[:a.limit] if a.limit else rows
        for r in rows:
            ids=torch.tensor([prefix(tok,r['prompt'])],device=dev)
            with torch.inference_mode(): output=model.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=a.max_new_tokens,do_sample=False,pad_token_id=tok.eos_token_id,use_cache=True)
            text=tok.decode(output[0,ids.shape[1]:],skip_special_tokens=True); results.append({'id':r['id'],'split':split,'type':r['logic'],'response':text,**score(r,text)}); print(a.stage,r['id'],results[-1]['suite_pass'],flush=True)
    dump(f'results/{a.stage}_{a.split or "all"}.jsonl',results)
def report(a):
    metrics=['format','logic','era','bvc','truth_coverage','hallucination','suite_pass']; groups=[]; allrows={}
    for model in ['base','sft','dpo']:
        path=P(f'results/{model}_{a.split or "all"}.jsonl')
        if not path.exists(): continue
        rows=load(path); allrows[model]={r['id']:r for r in rows}
        for split in sorted({r['split'] for r in rows}):
            for kind in ['ALL','SINGLE','AND','OR']:
                sub=[r for r in rows if r['split']==split and (kind=='ALL' or r['type']==kind)]
                if sub: groups.append({'model':model,'split':split,'type':kind,'n':len(sub),**{k:round(statistics.mean(r[k] for r in sub)*100,2) for k in metrics}})
    if not groups: raise SystemExit('No evaluation results')
    with open('results/summary.csv','w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(groups[0])); w.writeheader(); w.writerows(groups)
    changes=[]; rng=random.Random(a.seed)
    for left,right in [('base','sft'),('sft','dpo'),('base','dpo')]:
        if left not in allrows or right not in allrows: continue
        for split in ['test','ood','validation']:
            ids=sorted(i for i in allrows[left].keys() & allrows[right].keys() if allrows[left][i]['split']==split)
            if not ids: continue
            for k in metrics:
                d=[allrows[right][i][k]-allrows[left][i][k] for i in ids]; boots=sorted(statistics.mean(rng.choices(d,k=len(d)))*100 for _ in range(2000)); changes.append({'comparison':f'{right}-{left}','split':split,'metric':k,'n':len(d),'delta_pp':100*statistics.mean(d),'ci_low':boots[50],'ci_high':boots[1949]})
    if changes:
        with open('results/paired_comparison.csv','w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(changes[0])); w.writeheader(); w.writerows(changes)
    print('Wrote results/summary.csv and paired comparisons when available')
def selftest(a):
    for logic in ['SINGLE','AND','OR']:
        for ops in itertools.product(['>','>=','<','<='],repeat=1 if logic=='SINGLE' else 2):
            r={'logic':logic,'conditions':[{'signal':str(i),'op':op,'threshold':50} for i,op in enumerate(ops)]}; good=reference(r); assert score(r,json.dumps(good))['suite_pass']==1; good['tests'][0]['expected']^=1; assert score(r,json.dumps(good))['suite_pass']==0
    print('Oracle and metric self-tests passed')
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('command',choices=['generate','train','evaluate','report','selftest']); p.add_argument('--stage',choices=['base','sft','dpo'],default='sft'); p.add_argument('--model',default='Qwen/Qwen2.5-0.5B-Instruct'); p.add_argument('--seed',type=int,default=42); p.add_argument('--n-train',type=int,default=120); p.add_argument('--n-val',type=int,default=30); p.add_argument('--n-test',type=int,default=40); p.add_argument('--epochs',type=int,default=1); p.add_argument('--limit',type=int,default=0); p.add_argument('--lr',type=float); p.add_argument('--beta',type=float,default=.1); p.add_argument('--cpu',action='store_true'); p.add_argument('--split',choices=['test','ood','validation']); p.add_argument('--max-new-tokens',type=int,default=768); a=p.parse_args(); globals()[a.command](a)
