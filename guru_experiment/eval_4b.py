"""Held-out GURU evaluation for Qwen3-4B and its LoRA checkpoints."""
import argparse,collections,json,subprocess,sys,time
from pathlib import Path
from transformers import AutoTokenizer
from base_fast_vllm_rollout import _worker_environment
from guru_experiment.sandbox_verifier import score
p=argparse.ArgumentParser();p.add_argument('--method',required=True);a=p.parse_args()
model='Qwen/Qwen3-4B';rev='1cfa9a7208912126459214e8b04321603b3df60c';tok=AutoTokenizer.from_pretrained(model,revision=rev)
rows=[json.loads(x) for x in Path('runs/guru_1p5b/prepared/test_4k.jsonl').open() if json.loads(x)['domain']!='science']
if a.method=='base':adapter=None; step=0
else:
 root=Path('runs/guru_4b')/a.method/'seed-42';step=json.loads((root/'resume_meta.json').read_text())['step'];adapter=str((root/f'checkpoint-{step}').resolve());assert Path(adapter,'adapter_config.json').is_file()
out=Path('runs/guru_4b/evaluation')/a.method/f'step-{step}';out.mkdir(parents=True,exist_ok=True)
items=[{'name':row['domain'],'index':i,'ids':tok(tok.apply_chat_template([{'role':'user','content':row['prompt']}],tokenize=False,add_generation_prompt=True,enable_thinking=True),add_special_tokens=False).input_ids} for i,row in enumerate(rows)]
req={'model':model,'revision':rev,'adapter':adapter,'items':items,'max_model_len':max(len(x['ids']) for x in items)+16384,'eos':tok.eos_token_id,'output':str((out/'tokens.jsonl').resolve())}
(out/'request.json').write_text(json.dumps(req));t=time.monotonic()
subprocess.run(['/scratch/tsa5252/.venvs/vllm-pilot/bin/python','guru_experiment/eval_4b_worker.py',str((out/'request.json').resolve())],env=_worker_environment(),check=True)
stats=collections.defaultdict(lambda:collections.Counter())
with (out/'tokens.jsonl').open() as src,(out/'results.jsonl').open('w') as dest:
 for line in src:
  x=json.loads(line);row=rows[x['index']];assert row['domain']==x['name'];text=tok.decode(x['tokens'],skip_special_tokens=True)
  try:reward=score(row['data_source'],text,row['ground_truth'],row['extra_info']);error=None
  except Exception as e:reward=None;error=str(e)
  record={'id':row['id'],'domain':row['domain'],'data_source':row['data_source'],'gold':row['ground_truth'],'completion':text,'reward':reward,'error':error,'finish_reason':x['finish_reason'],'completion_tokens':len(x['tokens'])}
  dest.write(json.dumps(record,ensure_ascii=False)+'\n');dest.flush();st=stats[row['domain']];st['count']+=1;st['truncated']+=x['finish_reason']=='length';st['errors']+=reward is None
  if reward is not None:st['reward_sum']+=reward;st['exact_success']+=reward==1
summary={k:{**v,'mean_reward':v['reward_sum']/(v['count']-v['errors']) if v['count']>v['errors'] else None} for k,v in stats.items()}
(out/'summary.json').write_text(json.dumps({'model':model,'revision':rev,'method':a.method,'checkpoint_step':step,'decode':'greedy','max_completion_tokens':16384,'science':'excluded','seconds':time.monotonic()-t,'domains':summary},indent=2))
