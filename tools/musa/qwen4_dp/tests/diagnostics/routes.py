"""Read Qwen4 27-token graph diagnostics. Preserve the row snapshot only for anomalies."""
import os,sys,json,time,collections,struct
import numpy as np
from pathlib import Path
os.umask(0o077)
def verify(row):
 ids=row[16:232]; fw=row[544:760];rev=row[768:984];sorted_ids=row[1024:1456].view('<i8');count=row[1472:1728];errors=[]
 if np.any(row[256:283]):errors.append('hidden_nonfinite')
 if np.any(row[288:315]):errors.append('router_nonfinite')
 if not np.array_equal(ids,row[320:536]):errors.append('topk_changed')
 if ids.min()<0 or ids.max()>=256:errors.append('expert_range')
 elif not np.array_equal(np.bincount(ids,minlength=256),count):errors.append('histogram')
 if not np.array_equal(np.sort(fw),np.arange(216)):errors.append('src_dst')
 if not np.array_equal(np.sort(rev),np.arange(216)):errors.append('dst_src')
 elif not np.array_equal(fw[rev],np.arange(216)):errors.append('inverse')
 elif not np.array_equal(ids[rev],np.sort(ids)):errors.append('expert_order')
 if not np.array_equal(sorted_ids,rev.astype('int64')//8):errors.append('division')
 if sorted_ids.min()<0 or sorted_ids.max()>=27:errors.append('token_range')
 return errors
def report(row):
 return dict(serial=int(row[0]),layer=int(row[1]),n=int(row[2]),expert_ids=row[16:232].reshape(27,8).tolist(),hidden_bad=row[256:283].tolist(),router_bad=row[288:315].tolist(),post_ids=row[320:536].tolist(),src_dst=row[544:760].tolist(),dst_src=row[768:984].tolist(),token_ids_after_division=row[1024:1456].view('<i8').tolist(),histogram=row[1472:1728].tolist())
def main(d,tag):
 svc=Path((d/'service').read_text().strip());result={}
 for rank in range(3):
  pid=int((svc/f'decode_{rank}.pid').read_text())
  p=svc/'tmp'/f'qwen4-route-{pid}.bin'
  x=np.memmap(p,dtype='<i4',mode='r').reshape(-1,2048)
  head=x[0,:40].copy()
  rows=x[1:].reshape(128,40,2048)
  indices=np.argwhere(rows[:,:,0]>0)
  bad=[];part=[];good=0;sample=None;tot=collections.Counter()
  for slot,layer in indices:
   row=rows[slot,layer,:].copy()
   if row[0]<=0 or row[1]!=layer or row[0]%128!=slot or row[3]!=row[0] or row[4]!=row[0]:
    part.append([int(layer),row[:5].tolist()]);continue
   err=verify(row)
   if err:
    tot.update(err)
    if len(bad)<4:bad.append(dict(errors=err,**report(row)))
   else:
    good+=1
    if layer==0 and row[0]==head[0]:sample=report(row)
  result[str(rank)]=dict(min_serial=int(head.min()),max_serial=int(head.max()),head=head.tolist(),checked=int(len(indices)-len(part)),good=good,incomplete=part,failures=dict(tot),examples=bad)
  print(rank,'serial',head.min(),head.max(),'OK',good,'incomplete',len(part),'issues',tot)
  if sample:(d/f'{tag}_layer0_d{rank}.json').write_text(json.dumps(sample,indent=1))
 (d/f'{tag}_routes.json').write_text(json.dumps(result,indent=1))
if __name__=='__main__': main(Path(sys.argv[1]),sys.argv[2])
