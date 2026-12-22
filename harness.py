"""Bounded loopback-only inference runner; no training or remote provisioning.

Run without --execute to prepare and audit the observation packets only.
Requires an already-authorized OpenAI-compatible LOCAL VLM endpoint to execute.
"""
import argparse
import base64
import hashlib
import json
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

from channels import SCHEMA, as_json, as_prose, parse_json, validate_scene
from pilot import render, write_json


def image_part(path):
    return {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode()}}


def messages(text, picture=None):
    parts = [{'type': 'text', 'text': text}]
    if picture:
        parts.append(image_part(picture))
    return [{'role': 'user', 'content': parts}]


def sender_request(folder, structured):
    instruction = SCHEMA if structured else (
        'Describe all nodes, their grid positions and direct connections in this diagram in concise natural language. '
        'The receiver cannot see this image and has unknown spatial and direct-edge questions. '
        'Use grid column x and row y from 0 to 3, x right and y down; include all relevant facts. '
        'Do not output JSON or answer imagined questions.')
    return messages(instruction, folder / 'sender.png')


def receiver_request(folder, content='', picture=None):
    public = json.loads((folder / 'receiver.json').read_text())
    return messages(public['instructions'] + '\nMessage: ' + content + '\nQuestions:\n' +
                    json.dumps(public['questions']), picture)


def select_tasks(root, count):
    index = json.loads((root / 'index.json').read_text())
    if index.get('schema_version') != 2:
        raise ValueError('Regenerate tasks with pilot.py generate (schema v2).')
    tasks = index['tasks']
    selected = []
    groups = [[t for t in tasks if t['nodes'] == n] for n in (4, 8, 12)]
    for row in zip(*groups):
        selected.extend(row)
    return selected[:count]


class Runner:
    def __init__(self, args):
        host = urlparse(args.endpoint)
        if host.scheme != 'http' or host.hostname not in {'localhost', '127.0.0.1', '::1'} or host.username:
            raise ValueError('Only a loopback HTTP endpoint is allowed; paid APIs are disabled.')
        self.args = args
        self.start = time.monotonic()
        self.attempts = 0
        self.out = args.output
        self.out.mkdir(parents=True, exist_ok=True)
        if (self.out / 'run.json').exists():
            raise ValueError('Run folder already used. Use a new folder; do not silently mix runs.')
        write_json(self.out / 'run.json', {
            'mode': ('fixture_transport_test' if args.model == 'TEST_FIXTURE' else 'endpoint_execution') if args.execute else 'packet_preparation_only',
            'model': args.model, 'endpoint': args.endpoint,
            'max_calls': args.max_calls, 'max_seconds': args.max_seconds,
            'max_output_tokens': args.max_output_tokens, 'temperature': 0,
            'created_unix': time.time(), 'status': 'started',
        })

    def call(self, key, packet):
        payload = {'model': self.args.model, 'messages': packet,
                   'max_tokens': self.args.max_output_tokens, 'temperature': 0}
        data = json.dumps(payload).encode()
        write_json(self.out / (key + '.request.json'), payload)
        if not self.args.execute:
            return None
        remaining = self.args.max_seconds - (time.monotonic() - self.start)
        if self.attempts >= self.args.max_calls or remaining <= 1:
            raise RuntimeError('Run budget exhausted; no further requests sent.')
        self.attempts += 1
        # Persist count BEFORE a request: interrupted/failed calls still consume budget.
        with (self.out / 'attempts.jsonl').open('a') as f:
            f.write(json.dumps({'key': key, 'attempt': self.attempts, 'sha256': hashlib.sha256(data).hexdigest(),
                                'time': time.time()}) + '\n')
        request = urllib.request.Request(self.args.endpoint.rstrip('/') + '/chat/completions', data=data,
                                         headers={'Content-Type': 'application/json'})
        started = time.monotonic()
        # Disable environment proxies and redirects: local data must stay on loopback.
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *a, **kw):
                return None
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        with opener.open(request, timeout=min(90, remaining)) as response:
            result = json.loads(response.read(8 * 1024 * 1024))
        result['_measurement'] = {'latency_seconds': time.monotonic()-started,
                                  'request_sha256': hashlib.sha256(data).hexdigest(),
                                  'input_png_bytes': sum(len(p['image_url']['url'].split(',')[1]) * 3 // 4
                                                        for m in packet for p in m['content'] if p['type'] == 'image_url')}
        write_json(self.out / (key + '.response.json'), result)
        return result['choices'][0]['message']['content']

    def run(self):
        tasks = select_tasks(self.args.root, self.args.scenes)
        write_json(self.out / 'tasks.json', tasks)
        for task in tasks:
            tid = task['task_id']
            folder = self.args.root / tid
            prose = self.call(tid + '.sender_prose', sender_request(folder, False))
            structure = self.call(tid + '.sender_structure', sender_request(folder, True))
            if self.args.execute:
                self.call(tid + '.free_prose', receiver_request(folder, prose))
                try:
                    scene = validate_scene(parse_json(structure))
                except (ValueError, TypeError, KeyError) as e:
                    write_json(self.out / (tid + '.structure_failure.json'), {'error': str(e)})
                    # All three structured channels fail together; do not repair from truth.
                else:
                    write_json(self.out / (tid + '.extracted.json'), scene)
                    sketch = self.out / (tid + '.message.png')
                    render(scene, sketch)
                    self.call(tid + '.json', receiver_request(folder, as_json(scene)))
                    self.call(tid + '.matched_prose', receiver_request(folder, as_prose(scene)))
                    self.call(tid + '.diagram', receiver_request(folder, 'A diagram of the sender-reported scene.', sketch))
            else:
                # Placeholders audit boundaries, not fabricated sender/model outputs.
                self.call(tid + '.free_prose', receiver_request(folder, '<SENDER_PROSE_PENDING>'))
                self.call(tid + '.json', receiver_request(folder, '<SENDER_STRUCTURE_PENDING>'))
                self.call(tid + '.matched_prose', receiver_request(folder, '<TEMPLATE_FROM_SENDER_STRUCTURE_PENDING>'))
                write_json(self.out / (tid + '.diagram.pending.json'), {'status': 'awaiting sender structure',
                           'receiver_observation': 'receiver.json plus image rendered ONLY from extracted structure'})
            self.call(tid + '.direct_image', receiver_request(folder, 'Direct visual access reference.', folder / 'sender.png'))
        meta = json.loads((self.out / 'run.json').read_text())
        meta.update(status='completed', actual_calls=self.attempts, scenes=len(tasks),
                    elapsed_seconds=time.monotonic()-self.start)
        write_json(self.out / 'run.json', meta)
        print(json.dumps(meta, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('outputs/pilot'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--scenes', type=int, choices=[6, 24], default=6)
    p.add_argument('--endpoint', default='http://127.0.0.1:8000/v1')
    p.add_argument('--model', default='UNCONFIGURED')
    p.add_argument('--execute', action='store_true')
    p.add_argument('--max-calls', type=int, default=42)
    p.add_argument('--max-seconds', type=int, default=1800)
    p.add_argument('--max-output-tokens', type=int, default=1024)
    a = p.parse_args()
    if not 0 < a.max_seconds <= 3500 or not 0 < a.max_calls <= 168:
        p.error('Budget must be 1..3500 seconds and 1..168 calls.')
    if a.execute and a.model == 'UNCONFIGURED':
        p.error('Select the actual served model before execution.')
    runner=Runner(a)
    try:
        runner.run()
    except Exception as error:
        meta=json.loads((runner.out/'run.json').read_text())
        meta.update(status='interrupted_or_failed',actual_calls=runner.attempts,
                    error_type=type(error).__name__,error=str(error),
                    elapsed_seconds=time.monotonic()-runner.start)
        write_json(runner.out/'run.json',meta)
        raise


if __name__ == '__main__':
    main()
