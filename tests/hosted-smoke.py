#!/usr/bin/env python3
"""Hosted-only startup with real services, no GPU, model server or model files."""
import json
import os
from pathlib import Path
import secrets
import subprocess
import time
import urllib.error
import urllib.request

NAME = 'artex-hosted-test-' + secrets.token_hex(4)
VOLUMES = [NAME + '-state', NAME + '-data']
PASSWORD = secrets.token_urlsafe(24)
IMAGE = os.environ.get('CPU_TEST_IMAGE', 'artex-runpod:cpu-test')


def docker(*args):
    return subprocess.check_output(['docker', *args], text=True,
                                   env=dict(os.environ, ARTEX_PASSWORD=PASSWORD)).strip()


def start():
    docker('run', '-d', '--name', NAME, '-p', '127.0.0.1::8787',
           '-e', 'ARTEX_PASSWORD', '-e', 'MODEL_ID=None', '-e', 'ARTEX_WORKERS=6',
           '-e', 'STARTUP_TIMEOUT=90', '-v', VOLUMES[0] + ':/opt/state',
           '-v', VOLUMES[1] + ':/app/data', IMAGE)
    port = docker('port', NAME, '8787/tcp').split(':')[-1]
    base = 'http://127.0.0.1:' + port

    def request(path, body=None, token=None):
        headers = {'Content-Type': 'application/json'}
        if token:
            headers['Authorization'] = 'Bearer ' + token
        req = urllib.request.Request(base + path, headers=headers,
                                     data=None if body is None else json.dumps(body).encode())
        with urllib.request.urlopen(req, timeout=10) as response:
            return json.load(response)

    for _ in range(45):
        if docker('inspect', '-f', '{{.State.Running}}', NAME) != 'true':
            raise AssertionError('Hosted container exited before readiness')
        try:
            if request('/api/ready').get('ready'):
                break
        except OSError:
            pass
        time.sleep(2)
    else:
        raise AssertionError('Hosted readiness timed out')
    token = request('/api/auth/login', {'username': 'ARTEX', 'password': PASSWORD})['token']
    return request, token


def checks(request, token):
    request('/api/tasks', token=token)
    assert request('/api/settings', token=token)['workers'] == 6
    try:
        request('/api/tasks')
        raise AssertionError('Unauthenticated access succeeded')
    except urllib.error.HTTPError as exc:
        assert exc.code == 401
    result = subprocess.run(['docker', 'exec', NAME, 'supervisorctl', '-c',
                             '/opt/runpod/supervisord.conf', 'status', 'vllm'],
                            capture_output=True, text=True)
    assert 'STOPPED' in result.stdout and 'Not started' in result.stdout, result.stdout
    listeners = docker('exec', NAME, 'ss', '-ltnH')
    assert not any(line.split()[3].endswith(':8000') for line in listeners.splitlines())
    docker('exec', NAME, 'python3', '-c',
           'from pathlib import Path; assert not any(Path("/workspace/huggingface").iterdir())')
    docker('exec', NAME, 'python3', '/opt/runpod/service.py', 'health')
    assert 'Starting local inference' not in docker('logs', NAME)


try:
    request, token = start()
    checks(request, token)
    assert request('/api/llm', token=token).get('base_url') != 'http://127.0.0.1:8000/v1'
    profile = {'provider': 'openai', 'model': 'hosted-test-model',
               'base_url': 'https://hosted.example.invalid/v1', 'api_key': 'not-a-real-key',
               'context_window_k': 128, 'reasoning_effort': 'high'}
    request('/api/llm', profile, token)
    before = request('/api/llm', token=token)
    docker('stop', '-t', '120', NAME)
    assert docker('inspect', '-f', '{{.State.ExitCode}}', NAME) == '0'
    docker('rm', NAME)
    # A new container with the README's volumes must preserve login and provider.
    request, token = start()
    checks(request, token)
    after = request('/api/llm', token=token)
    for key in ('provider', 'model', 'base_url', 'configured', 'context_window_k', 'reasoning_effort'):
        assert before[key] == after[key], (key, before[key], after[key])
    assert after['configured'], after
    pid = docker('exec', NAME, 'supervisorctl', '-c', '/opt/runpod/supervisord.conf', 'pid', 'artex')
    docker('exec', NAME, 'kill', '-KILL', pid)
    for _ in range(45):
        if docker('inspect', '-f', '{{.State.Running}}', NAME) == 'false':
            break
        time.sleep(2)
    assert docker('inspect', '-f', '{{.State.ExitCode}}', NAME) == '1'
    print('PASS: hosted-only startup without vLLM/models/GPU, auth, workers, health, '
          'provider and volume persistence, fail-fast shutdown (no paid API calls)')
except Exception:
    subprocess.run(['docker', 'logs', '--tail', '80', NAME])
    raise
finally:
    subprocess.run(['docker', 'rm', '-f', NAME], capture_output=True)
    for volume in VOLUMES:
        subprocess.run(['docker', 'volume', 'rm', volume], capture_output=True)
