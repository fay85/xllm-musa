#!/usr/bin/env python3
"""Serial synthetic Qwen4 acceptance probes. No external dataset or tool execution."""
import argparse, base64, collections, hashlib, io, json, os, re, secrets, statistics, struct, sys, time
from pathlib import Path
import urllib.error, urllib.request
from urllib.parse import urlsplit

DEFAULT_MODEL = "Qwen4-35B-A3B-FP8"
W = Path('/workspace')
SRC = W/'xllm-mt-main/build/musa4310/service/src/xllm_service'
PARSER = re.compile(r'</?(?:tool_call|tool_response|function|parameter|message|think)(?=[=>\s])|(?:</)?(?:parameter|message|function|tool_call)>|<\|im_(?:end|start)\|>',re.I)
TRANSPORT = re.compile(r'Using MUSA MTLink transport|installTransport, type=|Found \d+ HCAs|TcpTransport: listen|MTP draft vocab shard|truncating local shard|Master init options:|data_endpoint=|[Ss]peculative decode is enabled')
EVENT = re.compile(r'PDTransfer\] direction=pull|Decode KV restore request_id=|request\.cpp:\d+\] .*request_id: |record_type: request_stages|[Ff]ailed to pull KV|PULL KV .*mismatch')
def dump(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True)
def write(file,obj):
    file.write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
def sha(raw):
    return hashlib.sha256(raw).hexdigest()
def digest(path):
    if not path.is_file():return None
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def median(values):
    v=[x for x in values if x is not None]
    return round(statistics.median(v),3) if v else None
def extracts(path,pattern):
    if not path.is_file(): return []
    return [{'line':i,'text':l.strip()[:280]} for i,l in enumerate(path.read_text(errors='replace').splitlines(),1) if re.search(pattern,l)]

def audit_model(model,draft):
    cfg=json.loads((model/'config.json').read_text())
    text=cfg.get('text_config',cfg)
    q=cfg.get('quantization_config',{})
    idx=json.loads((model/'model.safetensors.index.json').read_text())['weight_map']
    names={k:v for k,v in idx.items() if k.startswith('mtp.')}
    headers={}
    for shard in set(names.values()):
        with (model/shard).open('rb') as f:
            length=struct.unpack('<Q',f.read(8))[0]
            if not 0 < length <= 100_000_000: raise ValueError('invalid header length')
            h=json.loads(f.read(length))
        for k,v in h.items():
            if names.get(k)==shard: headers[k]=v
    dtypes=collections.Counter(v['dtype'] for v in headers.values())
    issues=[]
    fp8=[k for k,v in headers.items() if v['dtype'].startswith('F8')]
    for k in fp8:
        inv=headers.get(k+'_scale_inv',{})
        if inv.get('dtype')!='F32' or inv.get('shape')!=[(n+127)//128 for n in headers[k]['shape']]:
            issues.append(k)
    ids=[int(w) for w in draft.read_text().split()]
    token_info=json.loads((model/'tokenizer.json').read_text())
    specials={t['content']:{'id':t['id'],'special':t['special'],'in_draft':t['id'] in ids}
              for t in token_info.get('added_tokens',[]) if t['content'] in ['<tool_call>','</tool_call>','<tool_response>','</tool_response>','<|im_end|>','<think>','</think>']}
    shard_check={}
    for tp in [1,4]:
        bounds=[int(text['vocab_size']*k/tp) for k in range(tp+1)]
        parts=[sorted(x for x in ids if a<=x<b) for a,b in zip(bounds,bounds[1:])]
        shard_check[str(tp)]={'raw_counts':[len(p) for p in parts],'trim_counts_if_sharded':[len(p)%128 for p in parts],
          'special_ids_lost_if_sharded':[t['id'] for t in specials.values() if any(t['id'] in p[128*(len(p)//128):] for p in parts)]}
    return {'model_dir':str(model),'text_vocab_size':text['vocab_size'],'mtp_layers':text.get('mtp_num_hidden_layers'),
      'config_quant':{k:q.get(k) for k in ('quant_method','activation_scheme','weight_block_size')},
      'mtp_not_converted':[k for k in q.get('modules_to_not_convert',[]) if k.startswith('mtp.')],
      'mtp_header_dtypes':dict(dtypes),'fp8_outside_experts':[k for k in fp8 if '.mlp.experts.' not in k],
      'fp8_scale_errors':issues,'missing_header_keys':sorted(set(names)-set(headers)),
      'draft_file':str(draft),'draft_sha256':digest(draft),'draft_count':len(ids),'draft_duplicates':len(ids)-len(set(ids)),
      'draft_out_of_range':sum(x<0 or x>=text['vocab_size'] for x in ids),'draft_shard_hypothesis':shard_check,'special_tokens':specials,
      'hashes':{k:digest(model/k) for k in ['config.json','tokenizer.json','tokenizer_config.json','model.safetensors.index.json','chat_template.jinja']}}
def audit(args):
    patterns={'http_service/chat_json_parser.cpp':r'catch \(const .*exception|Invalid JSON format',
       'common/public_http_error.cpp':r'error_handler_t::replace|error_handler_t::strict',
       'common/call_data.cpp':r'catch \(const .*exception',
       'chat_template/jinja_chat_template.cpp':r'parse\(tool_call.function.arguments|parsed.is_object|tool_call_id',
       'scheduler/response_handler.cpp':r'skip_special_tokens|tool_call.*parser|empty.*response'}
    files={str(args.service_source/p):{'sha256':digest(args.service_source/p),'lines':extracts(args.service_source/p,pattern)} for p,pattern in patterns.items()}
    result={'source_only_not_runtime':files,'issue3':'Read-only source review. No malformed requests. No online stability claim.',
       'dev_infiniband_visible':Path('/dev/infiniband').exists(),'logs':str(args.logs),'workers':{},
       'render_template_sha256':digest(args.logs.parent/'tokenizer/chat_template.jinja'),
       'serving_tokenizer_sha256':digest(args.logs.parent/'tokenizer/tokenizer.json'),
       'artifacts':{str(p):digest(p) for p in args.artifact}}
    try:result['model']=audit_model(args.model_dir,args.draft)
    except Exception as e:result['model_error']=repr(e)
    result['sources_missing']=[k for k,v in files.items() if v['sha256'] is None]
    for f in sorted(args.logs.glob('*.log')):
        if f.name in ['etcd.log','coordinator.log']:continue
        info={'options':{},'startup':[],'transport':'unknown'}
        with f.open(errors='replace') as inp:
            for i,line in enumerate(inp):
                if i>60000:break
                if not TRANSPORT.search(line):continue
                info['startup'].append(line.strip()[:3500])
                if 'Master init options:' in line:
                    info['options'].update(dict(re.findall(r'(\w+): ([^,\]]+)',line.split('Options: [')[-1])))
                if 'Using MUSA MTLink transport' in line:
                    info['transport']='musa-auto' if 'no HCA detected' in line else ('musa-forced' if 'MC_FORCE_MUSA' in line else 'musa')
                if 'installTransport, type=' in line and not info['transport'].startswith('musa'):
                    info['transport']=line.split('installTransport, type=')[-1].split()[0]
                if 'TcpTransport: listen' in line:info['transport']='tcp'
                h=re.search(r'Found (\d+) HCAs',line)
                if h:info['hcas']=int(h[1])
                endpoint=re.search(r'data_endpoint=([^,\s]+)',line)
                if endpoint:info['data_endpoint']=endpoint[1]
        result['workers'][f.stem]=info
    return result
def template_count(txt,tok):
    rendered='<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n'+txt+'<|im_end|>\n<|im_start|>assistant\n<think></think>'
    return len(tok.encode(rendered,add_special_tokens=False).ids)
def sized(n,nonce,suffix,tok):
    start='Trial '+nonce
    if n<100:start=nonce[:5]
    sentence=' The archive records a stable measurement for the long prefix cache path.'
    unit=len(tok.encode(sentence,add_special_tokens=False).ids)
    gap=n-template_count(start+suffix,tok)
    if gap<0:raise ValueError((n,gap))
    candidate=start+sentence*(gap//unit)
    for _ in range(5):
        remain=n-template_count(candidate+suffix,tok)
        if not remain:return candidate+suffix
        candidate=candidate+' alpha'*remain if remain>0 else candidate[:remain*6]
    raise ValueError('could not size prompt')
def tool(name,desc,key):
    return {'type':'function','function':{'name':name,'description':desc,'parameters':{'type':'object','properties':{key:{'type':'string'}},'required':[key]}}}
TOOLS=[tool('read_station_weather','Return the current temperature for a city.','city'),tool('inspect','Inspect an unclear image in more detail.','question')]
TOOLS+=[tool('lookup_'+n,'Look up the '+n+' reference record.','key') for n in ('train','flight','book','song','school','park','river','garden','country','hotel','ticket','museum')]
def user(txt):return {'role':'user','content':txt}
def history(args_dict=False,reverse=True):
    calls=[];results=[]
    for city,temp in [('Shanghai','26'),('Tokyo','14')]:
        a={'city':city}
        calls.append({'id':'weather_'+city,'type':'function','function':{'name':'read_station_weather','arguments':a if args_dict else dump(a)}})
        results.append({'role':'tool','tool_call_id':'weather_'+city,'content':temp+' C'})
    return [user('Get the temperatures in Shanghai and Tokyo.'),{'role':'assistant','content':'','tool_calls':calls}]+(results[::-1] if reverse else results)+[user('From the two existing readings, give only the temperature in Shanghai in digits. Do not call a tool.')]
def red_image():
    from PIL import Image
    raw=io.BytesIO()
    Image.new('RGB',(256,256),(245,0,0)).save(raw,'PNG')
    return 'data:image/png;base64,'+base64.b64encode(raw.getvalue()).decode()
def probes(args,tok):
    def case(group,name,msgs,stream,budget,expected='text',tools=False,**attrs):
        body={'model':args.model,'temperature':0,'stream':stream,'max_tokens':budget,'chat_template_kwargs':{'enable_thinking':False},'messages':msgs}
        if stream:body['stream_options']={'include_usage':True}
        if tools:body['tools']=TOOLS
        return {'group':group,'name':name,'expected':expected,'body':body,**attrs}
    if 'pd' in args.suites:
        for n in args.lengths:
            tag=sha((args.seed+'pd'+str(n)).encode())[:12]
            reps=args.pd_repeats if n==28257 else (2 if n!=57 else 1)
            for i in range(reps):
                # Same first pair, then vary a one-token label in the final block.
                tail='ABCDEFGHJKLMNPQRSTUVWXYZ'[(i//2)%24]
                suffix=' '+tail+'\nCount from 1 to 20, separated by spaces. Numbers only.'
                txt=sized(n,tag,suffix,tok)
                a=case('pd',f'pd_{n}_{i:02}',[user(txt)],True,9,expected='count',target=n,variant=tail,seq=i)
                a['body']['ignore_eos']=True
                yield a
    if 'nonstream' in args.suites:
        for i in range(args.rounds):
            tag=sha((args.seed+'nonstream'+str(i//2)).encode())[:12]
            for budget in args.budgets:
                txt=sized(23600,tag,'\nReturn only the word OK.',tok)
                for stream in ([False,True] if i%2==0 else [True,False]):
                    yield case('nonstream',f'body_{i:03}_n{budget}_s{int(stream)}',[user(txt)],stream,budget,expected='ok',target=23600,pair=f'{i}_{budget}')
    if 'tools' in args.suites:
        for i in range(args.tool_rounds):
            for stream in [False,True]:
                for label,msgs,expected in [
                    ('call',[user('Use the temperature tool for Shanghai now. Make one tool call with city Shanghai and no text.')],'weather'),
                    ('string',history(False),'history'),
                    ('dict',history(True),'history'),
                    ('ordered',history(False,False),'history'),
                    ('no_tool',[user('Do not use any tools. Answer only the word OK.')],'ok')]:
                    yield case('tools',f'{label}_{i}_s{int(stream)}',msgs,stream,128,expected,True)
    if 'suffix' in args.suites:
        # Change the expected output as well as the suffix. This detects stale full-answer reuse.
        tag=sha((args.seed+'suffix').encode())[:12]
        for i,key in enumerate(['RED','BLUE','GREEN','BLUE','RED','GREEN']):
            txt=sized(28257,tag,'\\nReturn only the word '+key+'.',tok)
            yield case('suffix',f'key_{i}_{key}',[user(txt)],True,12,key.lower(),target=28257)
    if 'mtp' in args.suites:
        for i in range(args.mtp_rounds):
            tag=sha((args.seed+'mtp'+str(i)).encode())[:12]
            for n in [120,2300,28257]:
                txt=sized(n,tag,'\nDo not use tools. Count from 1 to 100 in order with one space between numbers, no other text.',tok)
                yield case('mtp',f'count_{n}_{i}',[user(txt)],True,128,'count',True,target_without_tools=n)
        failed=[user('Get the current Shanghai temperature exactly once. In case of any error do not retry.'),
            {'role':'assistant','content':'','tool_calls':[{'id':'weather0','type':'function','function':{'name':'read_station_weather','arguments':dump({'city':'Shanghai'})}}]},
            {'role':'tool','tool_call_id':'weather0','content':'Error. The station is unavailable.'},user('Do not retry. Answer only UNAVAILABLE.')]
        for stream in [False,True]:
            yield case('mtp',f'no_retry_s{int(stream)}',failed,stream,48,'unavailable',True)
    if 'vlm' in args.suites:
        msg=user([{'type':'image_url','image_url':{'url':red_image()}},{'type':'text','text':'The image is clear. No tools. Give the color in one English word.'}])
        for stream in [False,True]:yield case('vlm',f'no_inspect_s{int(stream)}',[msg],stream,32,'red',True)
def consume(resp,stream,start,row,out):
    row.update(http=resp.status,content_length=resp.headers.get('Content-Length'),mime=resp.headers.get('Content-Type'),x_request_id=resp.headers.get('x-request-id'))
    times=[]; chunks=[]; reasoning=[]; tools={}; ids=set(); done=False
    with out.open('wb') as raw:
        def add(event,t):
            if event.get('error'):row['error_json']=event['error']
            if event.get('id'): ids.add(event['id'])
            if event.get('usage'):row['usage']=event['usage']
            for c in event.get('choices') or []:
                if c.get('finish_reason'):row['finish_reason']=c['finish_reason']
                m=c.get('delta' if stream else 'message') or {}
                if m.get('role'):row['role']=m['role']
                if m.get('content'):
                    chunks.append(m['content'])
                    if stream:times.append(t)
                if m.get('reasoning_content') or m.get('reasoning'):reasoning.append(m.get('reasoning_content') or m['reasoning'])
                for j,k in enumerate(m.get('tool_calls') or []):
                    index=k.get('index',j)
                    d=tools.setdefault(index,dict(name='',args='',id='',type=''))
                    for key in ('id','type'):
                        if k.get(key): d[key]=k[key]
                    fn=k.get('function',{})
                    if fn.get('name'):d['name']+=fn['name']
                    if 'arguments' in fn:
                        a=fn['arguments']
                        if not isinstance(a,str): row['bad_arguments_type']=True
                        d['args']+=a if isinstance(a,str) else dump(a)
        if resp.status==200 and stream:
            for line in resp:
                t=round((time.perf_counter()-start)*1000,3)
                raw.write(line)
                if not line.startswith(b'data:'):continue
                payload=line[5:].strip()
                if payload==b'[DONE]':done=True;break
                if payload:add(json.loads(payload),t)
        else:
            b=resp.read()
            raw.write(b)
            if b:
                obj=json.loads(b)
                if resp.status==200:
                    row['has_one_choice']=len(obj.get('choices') or [])==1
                    row['object']=obj.get('object')
                    add(obj,None)
                else:
                    row['error_json']=obj.get('error')
    row.update(response_ids=sorted(ids),request_id=next(iter(ids)) if len(ids)==1 else None,
        content=''.join(chunks),reasoning_chars=sum(len(x) for x in reasoning),calls=list(tools.values()),
        done=done,content_times_ms=times,content_events=len(times),ttft_content_ms=times[0] if times else None,
        second_content_ms=times[1] if len(times)>=2 else None,
        gap12_ms=round(times[1]-times[0],3) if len(times)>=2 else None,
        gaps_3_to_6_ms=[round(y-x,3) for x,y in zip(times[1:5],times[2:6])])
    usage=row.get('usage',{})
    row.update(prompt=usage.get('prompt_tokens'),cached=(usage.get('prompt_tokens_details') or {}).get('cached_tokens'),completion=usage.get('completion_tokens'))
    row['xml_leak']=bool(PARSER.search(row['content']))
    row['false_tool']=bool(row['calls'] and row['expected']!='weather')
    if times and (row.get('completion') or 0)>1:
        row['tpot_content_ms']=round((times[-1]-times[0])/(row['completion']-1),3)
    if len(times)>=16:
        row['steady_ms_per_content_event']=round((times[-1]-times[5])/(len(times)-6),3)

def validate(row):
    errors=[]
    if row.get('http')!=200:errors.append('http_error')
    elif row.get('body_len')==0:errors.append('empty_200')
    if row.get('exception'):errors.append('client_or_parse_error')
    if errors:return errors
    if row.get('error_json'):errors.append('error_inside_200')
    if row['stream']:
        if not row.get('done'):errors.append('missing_DONE')
    else:
        if not row.get('has_one_choice') or row.get('role')!='assistant':errors.append('invalid_assistant_json')
        if row.get('object')!='chat.completion':errors.append('invalid_object')
    if not row.get('request_id'):errors.append('missing_or_multiple_response_ids')
    if not row.get('finish_reason'):errors.append('missing_finish_reason')
    if not row.get('prompt') or not row.get('completion'):errors.append('missing_usage')
    if row.get('target') and row.get('prompt')!=row['target']:errors.append('prompt_length_differs')
    if row['group']=='pd':
        if row.get('completion')!=9:errors.append('output_not_9')
        if row.get('gap12_ms') is None:errors.append('no_second_content_chunk')
    if row.get('reasoning_chars'):errors.append('thinking_not_off')
    if row.get('xml_leak'):errors.append('xml_leak')
    if row.get('false_tool'):errors.append('unwanted_tool_call')
    s=row.get('content','').strip()
    if row['expected']=='weather':
        calls=row.get('calls',[])
        try:
            ok=(len(calls)==1 and calls[0]['name']=='read_station_weather' and
                calls[0]['id'] and calls[0]['type']=='function' and not row.get('bad_arguments_type') and
                json.loads(calls[0]['args'])=={'city':'Shanghai'} and row.get('finish_reason')=='tool_calls')
        except (TypeError,ValueError):ok=False
        if not ok:errors.append('invalid_structured_tool_call')
    elif not s:errors.append('empty_content')
    else:
        expected={'history':r'26(?:\s*°?\s*C)?\.?','green':r'green[.!]?','blue':r'blue[.!]?','red':r'red[.!]?','ok':r'ok[.!]?','unavailable':r'unavailable[.!]?','count':r'1[\s,]+2[\s,]+3.*'}[row['expected']]
        if not re.fullmatch(expected,s,re.S|re.I):errors.append('unexpected_answer')
    return errors

def snapshot(logs):
    return {f:(f.stat().st_ino,f.stat().st_size) for f in logs.glob('*.log') if f.name not in ('coordinator.log','etcd.log')}
def read_events(before):
    events=[]
    for f,(ino,offset) in before.items():
        if f.stat().st_ino!=ino or f.stat().st_size<offset:raise IOError(f'rotated log {f}')
        with f.open('rb') as inp:
            inp.seek(offset)
            for raw in inp:
                line=raw.decode(errors='replace').strip()
                if EVENT.search(line):events.append((f.stem,line))
    return events
def get_fields(line):
    return dict(re.findall(r'(\w+)=([^,\s]+)',line))
def events(row,items,workers):
    rid=row.get('request_id')
    others=set(); trans=[]; restored=[]
    source={v.get('data_endpoint'):k for k,v in workers.items() if v.get('data_endpoint')}
    for name,line in items:
        f=get_fields(line)
        if '[PDTransfer] direction=pull' in line:
            trans.append(dict(rank=name,prefill=source.get(f.get('remote')),bytes=int(f['bytes']),move_ms=float(f['move_ms']),
              bind_ms=float(f['bind_ms']),ok=f.get('success')=='true',layers=int(f.get('layers',0)),remote=f['remote'],
              transport=workers.get(name,{}).get('transport')))
            continue
        m=re.search(r'\brequest_id[:=] *([^,\s]+)',line)
        if not m:continue
        if m[1]!=rid:
            others.add(m[1]); continue
        if 'Decode KV restore request_id=' in line:
            restored.append({k:int(f[k]) for k in ('dp_rank','skipped_shared_blocks','pulled_kv_blocks')})
        elif 'request.cpp:' in line:
            t=dict(re.findall(r'([a-z_]+): ([\d.]+)',line))
            key='prefill' if name.startswith('prefill') else 'decode'
            row[key+'_log']=dict(worker=name,**{k:float(v) for k,v in t.items() if k in ('ttft','tpot','total_latency','num_prefix_cache_tokens','prompt_tokens','generated_tokens','speculative_proposed_tokens','speculative_accepted_tokens')})
        elif 'request_stages' in line:
            row['router_log']={k:f.get(k) for k in ['outcome','route_select','http_write_failures','terminal_source','sse_reasoning_events','sse_content_events']}
    row.update(transfers=trans,other_requests=len(others),restore=restored)
    d=row.get('decode_log',{})
    if d.get('speculative_proposed_tokens'):
        row['mtp_accepted']=int(d['speculative_accepted_tokens'])
        row['mtp_proposed']=int(d['speculative_proposed_tokens'])
    if len(trans)==1 and rid and 'decode_log' in row and not others and trans[0]['ok']:
        tr=trans[0]
        if restored and (len(restored)!=1 or tr['rank']!='decode_'+str(restored[0]['dp_rank'])):
            row['association']='rank_disagreement'
            return
        if row.get('prompt') and row['decode_log'].get('prompt_tokens')!=row.get('prompt'):
            row['association']='worker_length_disagreement'
            return
        row['association']='single_transfer_in_isolated_window'+('_restore_confirmed' if restored else '')
        row['transfer']=tr
        if tr['move_ms']>0:tr['GBps']=tr['bytes']/1e6/tr['move_ms']
    elif trans:row['association']='ambiguous_or_failed'
    else:row['association']='no_transfer_observed'

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*a): return None
def send(case,args,meta):
    body=case['body']; name=case['name']
    row={k:v for k,v in case.items() if k!='body'}
    encoded=dump(body).encode()
    row.update(stream=body['stream'],input_sha256=sha(encoded),max_tokens=body['max_tokens'])
    path=args.out/'raw'/(name+'.response')
    before=snapshot(args.logs)
    req=urllib.request.Request(args.url,data=encoded,headers={'Content-Type':'application/json','Accept-Encoding':'identity'})
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
    row['sent']=time.time()
    start=time.perf_counter()
    try:
        try:resp=opener.open(req,timeout=args.timeout)
        except urllib.error.HTTPError as e:resp=e
        with resp:consume(resp,body['stream'],start,row,path)
    except Exception as e:row['exception']=repr(e)
    row['wall_ms']=round((time.perf_counter()-start)*1000,3)
    row['body_len']=path.stat().st_size if path.exists() else None
    row['errors']=validate(row)
    if row.get('http')==200 and row.get('body_len')==0:row['empty_200']=True
    if 400<=(row.get('http') or 0)<=599:row['structured_error']=bool(row.get('error_json'))
    time.sleep(args.wait)
    try:
        lines=read_events(before)
        if row.get('request_id') and before and not any('request.cpp:' in l and row['request_id'] in l and not f.startswith('prefill') for f,l in lines):
            time.sleep(0.35)
            lines=read_events(before)
        events(row,lines,meta['workers'])
        with (args.out/'raw'/(name+'.log')).open('w') as out:
            for f,l in lines:print(f,l,file=out)
    except Exception as e:row['log_error']=repr(e)
    return row

def summary(rows,meta):
    by_group=collections.defaultdict(list)
    for r in rows:by_group[r['group']].append(r)
    result={'rows':len(rows),'error_rows':sum(bool(r['errors']) for r in rows),
            'group_errors':{g:dict(collections.Counter(e for r in v for e in r['errors'])) for g,v in by_group.items()},
            'scope':'synthetic probes only; inspect coverage, source hashes, transfer association and logs before acceptance'}
    workers=meta['workers']
    if 'pd' in by_group:
        pd=by_group['pd']
        ranks=[k for k in workers if re.fullmatch(r'decode_\d+',k)]
        result['pd']={'all_decode_ranks':ranks,'all_prefill_ranks':[k for k in workers if k.startswith('prefill_')],
            'decode_cache_flags':{k:workers[k]['options'].get('enable_prefix_cache') for k in ranks},
            'transfer_modes':{k:workers[k]['transport'] for k in workers if k.startswith(('decode_','prefill_'))},
            'ambiguous_or_missing':[r['name'] for r in pd if not r.get('transfer')],
            'samples':[{k:r.get(k) for k in ('name','prompt','cached','completion','ttft_content_ms','second_content_ms','gap12_ms','gaps_3_to_6_ms','transfer','restore','errors')} for r in pd]}
        out=result['pd']; cold={};pairs=[];full=[]
        for r in pd:
            if r.get('prompt')!=28257 or not r.get('transfer') or r.get('errors'):continue
            t=r['transfer']; rank=t['rank']; n=t['bytes']
            if n>=690_000_000:
                full.append({'name':r['name'],'bytes':n,'move_ms':t['move_ms'],'GBps':t.get('GBps'),
                 'timing_and_rate_met':0<t['move_ms']<25 and t.get('GBps',0)>=28,'transport':t['transport'],'rank':rank,
                 'auto_no_hca_recorded':t['transport']=='musa-auto' and workers[rank].get('hcas')==0 and workers.get(t['prefill'],{}).get('transport')=='musa-auto' and workers.get(t['prefill'],{}).get('hcas')==0})
            if rank not in cold:
                if n>=690_000_000 and (not r['restore'] or r['restore'][0]['skipped_shared_blocks']==0):
                    cold[rank]=r
                continue
            old=cold[rank];cold_bytes=old['transfer']['bytes']
            block=r['restore'][0] if r['restore'] else {}
            ratio=1-n/cold_bytes
            pairs.append(dict(cold=old['name'],warm=r['name'],rank=rank,same_input=old['input_sha256']==r['input_sha256'],
                cold_bytes=cold_bytes,warm_bytes=n,warm_layers=t['layers'],cold_layers=old['transfer']['layers'],cold_src=old['transfer']['prefill'],warm_src=t['prefill'],reduction_pct=round(100*ratio,3),
                bytes_threshold_met=n*10<=cold_bytes,prefill_cached=r.get('cached'),skipped_shared_blocks=block.get('skipped_shared_blocks'),
                pulled_kv_blocks=block.get('pulled_kv_blocks'),same_content=old.get('content')==r.get('content'),
                warm_gap12_ms=r.get('gap12_ms'),cold_gap12_ms=old.get('gap12_ms')))
        out.update(full_28k=full,same_decode_rank_pairs=pairs,
            ranks_without_cold_warm_pair=sorted(set(ranks)-{p['rank'] for p in pairs}),
            validated_pairs_with_90pct_and_restore=sum(p['bytes_threshold_met'] and (p['skipped_shared_blocks'] or 0)>0 and (p['pulled_kv_blocks'] or 0)>0 for p in pairs),
            byte_reduction_90pct='insufficient' if not pairs else ('met_on_all_observed_pairs' if all(p['bytes_threshold_met'] for p in pairs) else 'miss_on_one_or_more_pairs'),
            pd12_coverage='No transfer evidence means unknown, never a zero-byte success. Full baseline >=690 MB at 28257 observed prompt tokens. Prefill cached is not Decode reuse. Presence of MC_FORCE_MUSA does not establish automatic fallback.')
        out['full_transfer_threshold']='insufficient' if not full else ('met_on_all_observed_full_pulls' if all(f['timing_and_rate_met'] for f in full) else 'miss_on_one_or_more_full_pulls')
    if 'suffix' in by_group:
        result['suffix_check']=[{k:r.get(k) for k in ('name','expected','content','errors','prompt','cached','transfer','restore')} for r in by_group['suffix']]
    if 'nonstream' in by_group:
        slow=by_group['nonstream']; non=[r for r in slow if not r['stream']]
        groups=collections.defaultdict(dict)
        for r in slow:groups[r['pair']][r['stream']]=r
        result['nonstream']={'n':len(non),'empty_200':sum(bool(r.get('empty_200')) for r in non),
            'valid_assistant_json_200':sum(r.get('http')==200 and r.get('object')=='chat.completion' and bool(r.get('has_one_choice')) and r.get('role')=='assistant' and r.get('finish_reason') is not None and bool(r.get('content')) for r in non),
            'structured_http_errors':sum(bool(r.get('structured_error')) for r in non),
            'unstructured_http_errors':sum(r.get('structured_error')==False for r in non),
            'paired_content_mismatches':[k for k,p in groups.items() if len(p)!=2 or p[False].get('content')!=p[True].get('content')],
            'no_fault_injection':True}
    if 'tools' in by_group:
        toolrows=by_group['tools']
        result['tools']={'n':len(toolrows),'errors':{r['name']:r['errors'] for r in toolrows if r['errors']},
                        'xml_leak':[r['name'] for r in toolrows if r.get('xml_leak')],
                        'reasoning_on':[r['name'] for r in toolrows if r.get('reasoning_chars')]}
    if 'mtp' in by_group or 'vlm' in by_group:
        options=[v['options'] for v in workers.values() if v['options'].get('instance_role') in ('DECODE','DEFAULT')]
        k2=bool(options) and all(x.get('num_speculative_tokens')=='2' and x.get('speculative_algorithm','').upper()=='MTP' and x.get('enable_adaptive_speculative_decode')=='0' for x in options)
        stats={}
        for n in [120,2300,28257]:
            batch=[r for r in by_group.get('mtp',[]) if r.get('target_without_tools')==n]
            if not batch:continue
            measured=[r for r in batch if r.get('mtp_proposed') and not r['errors']]
            proposed=sum(r['mtp_proposed'] for r in measured)
            accepted=sum(r['mtp_accepted'] for r in measured)
            stats[str(n)]={'n':len(batch),'n_measured':len(measured),'actual_prompt_tokens':[r.get('prompt') for r in batch],
                'accepted':accepted,'proposed':proposed,'acceptance_ratio':accepted/proposed if proposed else None,
                'estimated_tokens_per_step_if_K2':1+2*accepted/proposed if k2 and proposed and all(r['mtp_proposed']%2==0 for r in measured) else None,
                'client_tpot_p50_ms':median(r.get('tpot_content_ms') for r in measured),
                'worker_tpot_p50_ms':median(r['decode_log'].get('tpot') for r in measured)}
        neg=[r for r in rows if r['expected'] in ('red','unavailable') or r['name'].startswith('no_tool')]
        result['issue6']={'mtp_groups':stats,'k2_fixed_observed':k2,'negative_controls':{r['name']:{k:r.get(k) for k in ('false_tool','content','errors')} for r in neg},
          'limitations':'No client checkpoint, BF16 reference or 1200 production items assumed. Tokens/step estimate uses proposed/2 and ignores terminal truncation. Timed SSE events are not token counts.'}
    roles={k:v["options"] for k,v in workers.items() if v["options"].get("instance_role") in ("PREFILL","DECODE","DEFAULT")}
    defaults={k:v for k,v in roles.items() if v["instance_role"]=="DEFAULT"}
    if defaults:
        seen={r["decode_log"]["worker"] for r in rows if r.get("decode_log")}
        valid=[r for r in rows if not r["errors"] and r.get("decode_log") and r["decode_log"]["worker"] in defaults]
        result["colocated"]={
          "observed_profiles":list(defaults),
          "all_options_default_vlm_mtp2_prefix":len(defaults)==len(roles) and all(
               a.get("enable_disagg_pd")=="0" and a.get("backend")=="vlm" and a.get("enable_prefix_cache")=="1"
               and a.get("num_speculative_tokens")=="2" and a.get("speculative_algorithm","").upper()=="MTP"
               for a in defaults.values()),
          "workers_without_correlated_requests":sorted(set(defaults)-seen),
          "correlated_valid_requests":len(valid),
          "actual_cache_hits":[r["name"] for r in valid if (r.get("cached") or 0)>=20000],
          "valid_vlm":[r["name"] for r in valid if r["group"]=="vlm"],
          "mtp_with_counters":[r["name"] for r in valid if r.get("mtp_proposed")],
          "pd_pulls_observed":sum(len(r.get("transfers",[])) for r in rows),
          "note":"Check at least 4 independent DP1 endpoints or equivalent 4/8-card profile, complete logs and correct responses. Empty logs are not evidence of zero transfer."}
    return result

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True,help='New or empty evidence directory')
    p.add_argument('--url',default='http://127.0.0.1:25100')
    p.add_argument('--logs',type=Path,default=W/'qwen4-state/current/logs')
    p.add_argument('--service-source',type=Path,default=SRC)
    p.add_argument('--model',default=DEFAULT_MODEL)
    p.add_argument('--model-dir',type=Path,default=Path('/mnt/nfs_shared/models')/DEFAULT_MODEL)
    p.add_argument('--draft',type=Path,default=W/'qwen4-c24/qwen4_draft_vocab_98k_special.txt')
    p.add_argument('--artifact',type=Path,action='append',default=[],help='Repeat to record SHA256, e.g. deployed worker or launcher')
    p.add_argument('--suites',default='pd,suffix,nonstream,tools,mtp,vlm',help='Comma-separated. No HTTP traffic unless --run is specified.')
    p.add_argument('--lengths',default='57,7857,16257,28257,39057')
    p.add_argument('--budgets',default='1,16')
    p.add_argument('--rounds',type=int,default=3)
    p.add_argument('--pd-repeats',type=int,default=8)
    p.add_argument('--tool-rounds',type=int,default=1)
    p.add_argument('--mtp-rounds',type=int,default=2)
    p.add_argument('--seed',default=secrets.token_hex(12),help='Reuse across isolated, cold deployments only')
    p.add_argument('--wait',type=float,default=.18,help='Seconds for log drain')
    p.add_argument('--timeout',type=float,default=180)
    p.add_argument('--run',action='store_true',help='Send the selected synthetic probes')
    p.add_argument('--audit-only',action='store_true',help='Only inspect local files and logs')
    return p
def main():
    p=parser();args=p.parse_args()
    args.logs=args.logs.resolve()
    args.lengths=list(map(int,args.lengths.split(',')))
    args.budgets=list(map(int,args.budgets.split(',')))
    args.suites=args.suites.split(',')
    if not set(args.suites)<=set('pd suffix nonstream tools mtp vlm'.split()):p.error('Unknown suite')
    if min(args.pd_repeats,args.rounds,args.tool_rounds,args.mtp_rounds,*args.budgets)<1 or args.wait<0:p.error('Invalid count or wait')
    if args.run and args.audit_only:p.error('Choose --run or --audit-only')
    if '://' not in args.url:args.url='http://'+args.url
    args.url=args.url.rstrip('/')
    u=urlsplit(args.url)
    if u.scheme not in ('http','https') or not u.hostname or u.username or u.password or u.fragment or u.query:p.error('Expected a base URL or chat/completions URL')
    if u.path in ('','/'):args.url+='/v1/chat/completions'
    elif u.path.endswith('/v1'):args.url+='/chat/completions'
    elif not u.path.endswith('/chat/completions'):p.error('Unexpected URL path')
    os.umask(0o077)
    args.out.mkdir(parents=True,exist_ok=True)
    if any(args.out.iterdir()):p.error('Use an empty output directory')
    meta=audit(args)
    meta['settings']=json.loads(json.dumps(vars(args),default=str))
    meta['script_sha256']=digest(Path(__file__))
    write(args.out/'audit.json',meta)
    if args.audit_only:return 0
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(args.model_dir/'tokenizer.json'))
    rows=[]
    if args.run:(args.out/'raw').mkdir()
    with (args.out/'plan.jsonl').open('x') as plan:
        for case in probes(args,tok):
            b=case['body']; encoded=dump(b).encode()
            print(dump(dict(name=case['name'],group=case['group'],stream=b['stream'],max_tokens=b['max_tokens'],input_sha256=sha(encoded),body_bytes=len(encoded),target=case.get('target'))),file=plan,flush=True)
            if not args.run:continue
            r=send(case,args,meta)
            rows.append(r)
            with (args.out/'requests.jsonl').open('a') as out:print(dump(r),file=out)
            print(dump({k:r.get(k) for k in ('name','http','body_len','prompt','cached','completion','gap12_ms','transfer','errors')}),flush=True)
            if r.get('http') is None and len(rows)>=2 and rows[-2].get('http') is None:
                print('Stopped after two consecutive connection failures',file=sys.stderr)
                break
    if args.run:
        s=summary(rows,meta)
        write(args.out/'summary.json',s)
        print('Results:',args.out/'summary.json','error rows:',s['error_rows'])
        return int(bool(s['error_rows']))
    print('Offline plan only. No HTTP requests sent.',args.out)
    return 0
if __name__=='__main__':sys.exit(main())
