#!/usr/bin/env python3
"""In-memory response and log fixtures. No network, model, or GPU access."""
import io, json, time, unittest, tempfile
from pathlib import Path
from accept import consume, validate, events, summary

class Reply(io.BytesIO):
    status=200
    headers={}

def sse(d, finish=None):
    data={'id':'fixture','choices':[{'delta':d,'finish_reason':finish}]}
    return b'data: '+json.dumps(data).encode()+b'\n\n'
USAGE=b'data: {"id":"fixture","choices":[],"usage":{"prompt_tokens":28257,"completion_tokens":9,"prompt_tokens_details":{"cached_tokens":28224}}}\n\ndata: [DONE]\n\n'
class Test(unittest.TestCase):
    def parse(self,reply,group='pd',expect='count',stream=True):
        r=dict(group=group,expected=expect,stream=stream,name='fixture',input_sha256='x')
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as td:
            path=Path(td)/'raw'
            consume(Reply(reply),stream,time.perf_counter(),r,path)
            r['body_len']=path.stat().st_size
        r['errors']=validate(r)
        return r
    def count(self):
        return self.parse(sse({'role':'assistant'})+sse({'content':''})+sse({'content':'1 '})+sse({'content':'2 3 4 5'},'length')+USAGE)
    def test_content(self):
        r=self.count()
        self.assertEqual(r['content_events'],2)
        self.assertEqual(r['errors'],[])
        self.assertEqual(r['cached'],28224)
    def test_empty(self):
        r=self.parse(b'','nonstream','ok',False)
        r.update(empty_200=True,pair='0')
        self.assertIn('empty_200',r['errors'])
        self.assertEqual(summary([r],{'workers':{}})['nonstream']['empty_200'],1)
    def test_aggregate(self):
        body=json.dumps({'id':'fixture','object':'chat.completion','choices':[{'message':{'role':'assistant','content':'OK'},'finish_reason':'stop'}],'usage':{'prompt_tokens':23600,'completion_tokens':2}}).encode()
        r=self.parse(body,'nonstream','ok',False)
        self.assertEqual(r['errors'],[])
    def test_xml(self):
        r=self.parse(sse({'content':'26</para'})+sse({'content':'meter>'},'stop')+USAGE,'tools','history')
        self.assertIn('xml_leak',r['errors'])
    def test_tools(self):
        chunks=[{'tool_calls':[{'index':0,'id':'abc','type':'function','function':{'name':'read_station_weather','arguments':'{"cit'}}]},
                {'tool_calls':[{'index':0,'function':{'arguments':'y":"Shanghai"}'}}]}]
        r=self.parse(sse(chunks[0])+sse(chunks[1],'tool_calls')+USAGE,'tools','weather')
        self.assertEqual(r['errors'],[])
    def test_rank(self):
        def row(rank,size,skipped):
            r=self.count()
            lines=[('decode_0',f'Decode KV restore request_id=fixture, dp_rank={rank}, skipped_shared_blocks={skipped}, pulled_kv_blocks=1, pull_ms=2.0'),
               ('decode_0','request.cpp:161] x-request-id: ok, request_id: fixture, sequence 0, prompt_tokens: 28257, speculative_accepted_tokens: 3, speculative_proposed_tokens: 6'),
               ('decode_'+str(rank),f'[Mooncake][PDTransfer] direction=pull, remote=10.0.0.1:22001, layers=41, bytes={size}, bind_ms=0.5, move_ms=22, success=true')]
            events(r,lines,workers)
            return r,lines
        workers={'prefill_0':dict(data_endpoint='10.0.0.1:22001',hcas=0,transport='musa-auto',options={})}
        workers.update({'decode_'+str(i):dict(hcas=0,transport='musa-auto',options={'enable_prefix_cache':'1'}) for i in [0,1]})
        cold,lines=row(0,702791704,0)
        warm,_=row(0,66961432,441)
        cross,_=row(1,66961432,441)
        s=summary([cold,cross,warm],{'workers':workers})['pd']
        self.assertEqual(len(s['same_decode_rank_pairs']),1)
        self.assertEqual(s['validated_pairs_with_90pct_and_restore'],1)
        self.assertEqual(s['ranks_without_cold_warm_pair'],['decode_1'])
        self.assertTrue(s['full_28k'][0]['auto_no_hca_recorded'])
        self.assertEqual(cold['mtp_proposed'],6)
        r=self.count()
        events(r,lines+[('decode_0','request.cpp:161] request_id: another, sequence 0')],workers)
        self.assertNotIn('transfer',r)
        self.assertEqual(r['other_requests'],1)
        r=self.count()
        events(r,lines+lines,workers)
        self.assertNotIn('transfer',r)
        self.assertEqual(r['association'],'ambiguous_or_failed')
    def test_colocated(self):
        r=self.count()
        r['decode_log']={'worker':'local_0'}
        workers={'local_0':dict(options=dict(enable_disagg_pd='0',instance_role='DEFAULT',backend='vlm',enable_prefix_cache='1',num_speculative_tokens='2',speculative_algorithm='MTP'))}
        s=summary([r],{'workers':workers})['colocated']
        self.assertTrue(s['all_options_default_vlm_mtp2_prefix'])
        self.assertEqual(s['correlated_valid_requests'],1)

if __name__=='__main__':unittest.main(verbosity=2)
