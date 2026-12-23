from pathlib import Path
from collections import defaultdict,Counter
import sys,json,re,math
d=Path(sys.argv[1]);S=Path((d/'service').read_text().strip())
recs={};groups={}
for name in ('focus','burst'):
 records=list(map(json.loads,open(d/name/'results.jsonl')))
 for x in records:
  assert x['id'] not in recs
  recs[x['id']]=(name,x)
 groups[name]=dict(n=len(records),complete=sum(x['done'] and x['status']==200 for x in records),reasons=dict(Counter(x['reason'] for x in records)))
stats=defaultdict(Counter);rows=defaultdict(list);first=defaultdict(list)
for rank in range(3):
 active={}
 for l in (S/'logs'/f'decode_{rank}.log').open(errors='replace'):
  if 'PD PLE graph read=' in l:
   a=dict(re.findall(r'(\w+)=([^,\s]+)',l));active[int(a['read'])]=(a['request_id'],int(a['position']))
  if 'QWEN4_K2_DIAG] bs=' not in l:continue
  a=dict(re.findall(r'(\w+)=([^,\s]+)',l));slot=int(a['slot'])
  if slot not in active:continue
  k,pos=active.pop(slot)
  name,x=recs.get(k,('c24',None));o=stats[name]
  adv=int(a['advance']);idx=int(a['row']);bs=int(a['bs'])
  peak=float(a['target_peak']);score=float(a['proposed_score']);draft=float(a['draft_peak'])
  o['rows']+=1;o['invalid_proposal']+=int(a['valid']=='0')
  o['bad_target_peak']+=int(not math.isfinite(peak));o['bad_draft_peak']+=int(not math.isfinite(draft))
  o['masked_proposal']+=int(score==-math.inf)
  o['top1_match']+=int(a['top1_match']);o['bs9']+=int(idx==0 and bs==9)
  o['advance_'+str(adv)]+=1
  if rows[k] and pos-rows[k][-1][0]!=rows[k][-1][1]:o['advance_mismatch']+=1
  if not rows[k]:
   o['first']+=1;o['first_top1_match']+=int(a['top1_match']);o['first_accept']+=int(adv>1)
   if name=='focus' or (name=='burst' and x['usage']['prompt_tokens'] in (23553,17971,24525,25820,27953)):
    first[name].append(dict(prompt=pos,rank=rank,slot=slot,bs=bs,row=idx,peak=peak,draft_peak=draft,proposal_score=score if math.isfinite(score) else 'masked',top1_match=int(a['top1_match']),advance=adv))
  rows[k].append((pos,adv))
for k,seq in rows.items():
 o=stats[recs.get(k,('c24',None))[0]]
 run=0
 for p,a in seq:
  run=run+1 if a==1 else 0
  o['max_advance_one']=max(run,o['max_advance_one'])
print(groups,dict(stats))
(d/'k2.json').write_text(json.dumps(dict(groups=groups,stats=stats,first=first),indent=2,allow_nan=False))
