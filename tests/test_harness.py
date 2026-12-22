import argparse
import json
import tempfile
import unittest
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

from channels import as_json, as_prose, parse_json, parse_prose, validate_scene
from harness import Runner, receiver_request, select_tasks, sender_request
from pilot import generate, score
from analyze import analyze, paired_interval


class HarnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        cls.root=Path(cls.temp.name)/'tasks'
        generate(cls.root,20261203)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_same_content_roundtrip_and_unique_questions(self):
        for t in select_tasks(self.root,24):
            f=self.root/t['task_id']
            s=json.loads((f/'private.json').read_text())['scene']
            self.assertEqual(parse_prose(as_prose(s)),validate_scene(s))
            self.assertEqual(parse_json(as_json(s)),validate_scene(s))
            q=json.loads((f/'receiver.json').read_text())['questions']
            edges=[tuple(sorted([x['a'],x['b']])) for x in q if x['relation']=='connected']
            self.assertEqual(len(edges),len(set(edges)))

    def test_observation_boundary(self):
        f=self.root/'n04_00'
        original=(f/'private.json').read_text()
        before=(sender_request(f,True),receiver_request(f,'sentinel'))
        try:
            (f/'private.json').write_text('FORBIDDEN_PRIVATE_SENTINEL')
            self.assertEqual(before,(sender_request(f,True),receiver_request(f,'sentinel')))
        finally:
            (f/'private.json').write_text(original)
        self.assertNotIn('q00',json.dumps(before[0]))
        self.assertNotIn('image_url',json.dumps(before[1]))

    def test_reject_invalid_structure(self):
        for bad in [
            {'nodes':{'A':[True,0]},'edges':[]},
            {'nodes':{'A':[0,0],'B':[0,0]},'edges':[]},
            {'nodes':{'A':[0,0],'B':[3,3]},'edges':[['A','B']]},
            {'nodes':{'A':[0,0]},'edges':[['A','Z']]},
        ]:
            with self.assertRaises(ValueError):validate_scene(bad)
        with self.assertRaises(ValueError):parse_json('{"q00":true,"q00":false}')

    def test_scoring_rejects_numbers_and_missing(self):
        self.assertEqual(score({'a':True,'b':False},{'a':1,'b':0})['accuracy'],0)
        self.assertEqual(score({'a':True,'b':False},{'b':False})['accuracy'],.5)

    def test_balanced_smoke_selection(self):
        self.assertEqual([t['nodes'] for t in select_tasks(self.root,6)],[4,8,12,4,8,12])

    def test_budget_before_transport_and_remote_endpoint_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=argparse.Namespace(endpoint='http://127.0.0.1:8000/v1',output=Path(tmp)/'run',
                                execute=True,model='TEST_FIXTURE',max_calls=0,max_seconds=10,max_output_tokens=20)
            r=Runner(a)
            with self.assertRaises(RuntimeError):r.call('x',receiver_request(self.root/'n04_00'))
            self.assertEqual(r.attempts,0)
            a.endpoint='https://example.com/v1'
            with self.assertRaises(ValueError):Runner(a)

    def test_complete_fixture_pipeline_no_network(self):
        # Deterministic test double. This is not a VLM and cannot validate model ability.
        with tempfile.TemporaryDirectory() as tmp:
            a=argparse.Namespace(endpoint='http://127.0.0.1:8000/v1',output=Path(tmp)/'run',root=self.root,
                                scenes=6,execute=True,model='TEST_FIXTURE',max_calls=42,max_seconds=10,max_output_tokens=1024)
            fixture_scene={'nodes':{'A':[0,0],'B':[1,0]},'edges':[['A','B']]}
            calls=[]
            def fake_call(r,key,packet):
                calls.append(key)
                value=as_json(fixture_scene) if key.endswith('sender_structure') else (
                    'Two connected nodes.' if key.endswith('sender_prose') else json.dumps({f'q{i:02}':True for i in range(12)}))
                (r.out/(key+'.response.json')).write_text(json.dumps({'choices':[{'message':{'content':value}}]}))
                return value
            with patch.object(Runner,'call',fake_call):Runner(a).run()
            self.assertEqual(len(calls),42)
            report=analyze(self.root,a.output)
            self.assertEqual(report['status'],'fixture_transport_test')
            self.assertEqual(report['means']['diagram']['mean_accuracy'],.5)
            self.assertTrue((a.output/'n04_00.message.png').exists())

    def test_bootstrap_pairs(self):
        self.assertEqual(paired_interval([.25]*6)['bootstrap_95_percentile'],[.25,.25])

    def test_real_loopback_transport_and_call_cap(self):
        received=[]
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_POST(self):
                received.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
                data=json.dumps({'choices':[{'message':{'content':'{"q00":true}'}}],
                                 'usage':{'prompt_tokens':12,'completion_tokens':5}}).encode()
                self.send_response(200);self.send_header('Content-Type','application/json')
                self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
        server=HTTPServer(('127.0.0.1',0),Handler)
        worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                a=argparse.Namespace(endpoint=f'http://127.0.0.1:{server.server_port}/v1',output=Path(tmp)/'run',
                                    execute=True,model='TEST_FIXTURE',max_calls=1,max_seconds=10,max_output_tokens=20)
                r=Runner(a)
                self.assertEqual(r.call('first',receiver_request(self.root/'n04_00')),'{"q00":true}')
                with self.assertRaises(RuntimeError):r.call('second',receiver_request(self.root/'n04_00'))
                self.assertEqual(len(received),1)
                self.assertEqual(received[0]['model'],'TEST_FIXTURE')
                self.assertTrue((a.output/'first.response.json').exists())
                self.assertEqual(len((a.output/'attempts.jsonl').read_text().splitlines()),1)
        finally:
            server.shutdown();server.server_close();worker.join()


if __name__=='__main__':unittest.main()
