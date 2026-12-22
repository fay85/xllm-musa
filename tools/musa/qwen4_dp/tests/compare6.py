#!/usr/bin/env python3
"""CPU-only paired evidence comparison. Never deserializes object arrays or runs models."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np

def arrays(a,b):
    a=np.asarray(a,np.float64)
    b=np.asarray(b,np.float64)
    if not a.shape or a.shape!=b.shape or a.size==0 or not (np.isfinite(a).all() and np.isfinite(b).all()):raise ValueError('Need matched nonempty finite tensors')
    d=np.abs(a-b)
    denom=np.linalg.norm(a)*np.linalg.norm(b)
    return {'shape':list(a.shape),'mae':float(d.mean()),'max_abs':float(d.max()),
      'rmse':float(np.sqrt(np.mean((a-b)**2))),
      'cosine':float(np.sum(a*b)/denom) if denom else None}

def logits(a,b):
    stats=arrays(a,b)
    if a.ndim!=2 or a.shape[1]<2:raise ValueError('Expected [positions, vocab]')
    a,b=a.astype(np.float64),b.astype(np.float64)
    stats['top1_agreement']=float(np.mean(a.argmax(-1)==b.argmax(-1)))
    def log_softmax(x):
        x=x-x.max(-1,keepdims=True)
        return x-np.log(np.exp(x).sum(-1,keepdims=True))
    p,q=log_softmax(a),log_softmax(b)
    stats['kl_reference_to_candidate']=float((np.exp(p)*(p-q)).sum(-1).mean())
    return stats

def overlap(a,b):
    if a.shape!=b.shape or a.ndim!=2 or not a.size or a.dtype.kind not in 'iu' or b.dtype.kind not in 'iu':raise ValueError('Expected [positions, k] integer route IDs')
    if not all(len(set(x))==len(x) for x in [*a,*b]):raise ValueError('Duplicate expert within one top-k')
    return {'ordered_agreement':float((a==b).all(-1).mean()),'set_agreement':float((np.sort(a)==np.sort(b)).all(-1).mean()),
      'mean_overlap':float(np.mean([len(set(x)&set(y))/len(x) for x,y in zip(a,b)]))}

def compare(ref,cand):
    identity=['token_ids','positions','case_id','image_sha256','vocab_sha256','checkpoint_id']
    for key in identity:
        if key not in ref or key not in cand or not np.array_equal(ref[key],cand[key]):raise ValueError('Input or identity mismatch: '+key)
    if ref['positions'].ndim!=1 or ref['token_ids'].ndim!=1:raise ValueError('Expected 1-D token IDs and positions')
    if not ref['positions'].size or np.any(ref['positions']<0) or np.any(ref['positions']>=len(ref['token_ids'])):raise ValueError('Positions outside input sequence')
    result={'matched_inputs':True,'tokens':len(ref['token_ids']),'positions':ref['positions'].tolist()}
    observed=[]
    for key,fn in [('logits',logits),('vision_pixels',arrays),('vision_embeddings',arrays),('gdn_prefill',arrays),('router_logits',logits),('expert_ids',overlap)]:
        if key in ref or key in cand:
            if key not in ref or key not in cand:raise ValueError('Unpaired evidence: '+key)
            if key in ('logits','router_logits','expert_ids') and ref[key].shape[0]!=len(ref['positions']):raise ValueError('Row count mismatch: '+key)
            result[key]=fn(ref[key],cand[key])
            observed.append(key)
    if not observed:raise ValueError('No comparable outputs')
    result['observed']=observed
    return result

def tool_scores(ref,cand):
    def rows(path):
        d={}
        for line in path.read_text().splitlines():
            row=json.loads(line)
            for k in ('case_id','request_sha256','checkpoint_id','forbid_tool','called_tool','status','correct'):
                if k not in row:raise ValueError('Missing '+k)
            if row['case_id'] in d:raise ValueError('Duplicate item')
            if row['status']!=200 or any(type(row[k])!=bool for k in ('forbid_tool','called_tool','correct')):raise ValueError('Bad or unscored item')
            d[row['case_id']]=row
        return d
    a,b=rows(ref),rows(cand)
    if not a or set(a)!=set(b):raise ValueError('Case IDs differ or missing')
    for k in a:
        for field in ['forbid_tool','request_sha256','checkpoint_id']:
            if a[k][field]!=b[k][field]:raise ValueError('Mismatch: '+field)
    neg=[k for k in a if a[k]['forbid_tool']]
    def measure(d):
        n=sum(d[k]['called_tool'] for k in neg)
        return {'forbidden_calls':n,'false_positive_rate':n/len(neg) if neg else None,
                'unweighted_accuracy':sum(row['correct'] for row in d.values())/len(d)}
    return {'n':len(a),'forbidden_n':len(neg),'reference':measure(a),'candidate':measure(b),
      'new_false_positives':[k for k in neg if not a[k]['called_tool'] and b[k]['called_tool']],
      'removed_false_positives':[k for k in neg if a[k]['called_tool'] and not b[k]['called_tool']]}
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ref',type=Path,required=True)
    p.add_argument('--candidate',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--scores',action='store_true',help='Compare paired per-item JSONL scores instead of NPZ tensors')
    args=p.parse_args()
    if args.scores: result=tool_scores(args.ref,args.candidate)
    else:
        with np.load(args.ref,allow_pickle=False) as a,np.load(args.candidate,allow_pickle=False) as b:
            result=compare(a,b)
    args.out.mkdir(parents=True,exist_ok=True)
    result['ref_sha256']=digest(args.ref)
    result['candidate_sha256']=digest(args.candidate)
    with (args.out/('scores.json' if args.scores else 'tensors.json')).open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
