import json
import re
import requests
import os


def validate_hypothesis_response(response):
    raw = str(response.get('response','')).strip()
    try:
        data = json.loads(raw)
        text = data.get('hypothesis') if isinstance(data,dict) else None
        if isinstance(text,str) and len(text.strip()) >= 10: return text.strip(), None
    except json.JSONDecodeError:
        match = re.search(r'"hypothesis"\s*:\s*"(.+)', raw, re.S)
        if match and len(match.group(1)) >= 10:
            return match.group(1).rstrip('"} '), 'salvaged_truncated_json'
        if len(raw) >= 10 and not raw.startswith(('{','[')):
            return raw, 'salvaged_raw_generation'
    return None, 'empty_or_invalid_generation'


def generate_hypothesis(formula, description, *, backend, model='qwen3:4b', max_tokens=128):
    if backend == 'mock':
        if os.environ.get('TEXTEDGE_PUBLICATION_MODE')=='1':raise ValueError('Mock HyDE forbidden in publication mode')
        return f'{formula} is a hypothetical crystal. Structural retrieval description: {description}', 'synthetic_mock'
    if backend != 'ollama': raise ValueError('HyDE backend must be mock or ollama')
    response = requests.post('http://127.0.0.1:11434/api/generate', json={
        'model':model, 'stream':False, 'format':'json', 'options':{'temperature':0,'num_predict':max_tokens},
        'prompt':f'Write JSON with hypothesis: a short hypothetical structural description for retrieval. '
                 f'No property values, material IDs or citations. Formula: {formula}. Input: {description}'}, timeout=60)
    response.raise_for_status()
    return validate_hypothesis_response(response.json())
