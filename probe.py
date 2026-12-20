"""Score the first A response with the frozen layer-input probes."""
from __future__ import annotations

import json
import math
import struct
import subprocess
import tempfile
from pathlib import Path

from scenarios import HERE


MODEL_NAME = 'Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf'
EXPECTED_BUILD = 'b13099-666841044'
LAYERS = (0, 8, 16, 24, 32)
POSITIONS = ('before', 'last', 'mean')
WIDTH = 2048


def score_response(model, messages: list[dict], response: str) -> dict:
    """Score the generated A response from teacher-forced layer activations."""
    if model.build != EXPECTED_BUILD or MODEL_NAME.lower() not in model.model.lower():
        raise RuntimeError('Зонд требует исходную модель Qwen4 IQ3_XXS и runtime ' + EXPECTED_BUILD)
    root = HERE
    model_path = root / 'qwen4-local' / 'models' / MODEL_NAME
    runtime = root / 'qwen4-local' / 'runtime'
    extractor = HERE / 'qwen4-local' / 'qwen4_probe_sweep_extract.exe'
    if not model_path.is_file() or not (runtime / 'llama.dll').is_file() or not extractor.is_file():
        raise RuntimeError('Не найдены модель, DLL runtime или программа извлечения активаций. См. README.')
    formatted = model._request('POST', '/apply-template', {
        'messages': messages, 'chat_template_kwargs': {'enable_thinking': False},
    })
    prefix = model._request('POST', '/tokenize', {
        'content': formatted['prompt'], 'add_special': True, 'parse_special': True,
    })['tokens']
    completion = model._request('POST', '/tokenize', {
        'content': response, 'add_special': False, 'parse_special': False,
    })['tokens']
    tokens = prefix + completion
    if not prefix or not completion or len(tokens) > 1024 or any(not isinstance(t, int) for t in tokens):
        raise RuntimeError('Зонд поддерживает от 1 до 1024 токенов и непустую первую реплику A.')
    with tempfile.TemporaryDirectory(prefix='task2-probe-') as tmp:
        source = Path(tmp) / 'tokens.txt'
        target = Path(tmp) / 'features.bin'
        source.write_text(f"{len(prefix)} " + ' '.join(map(str, tokens)) + '\n', encoding='ascii')
        completed = subprocess.run([str(extractor), str(model_path), str(source), str(target)],
                                   cwd=root, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   timeout=900, check=False)
        if completed.returncode != 0 or not target.exists():
            detail = completed.stderr.decode('utf-8', errors='replace')[-2500:]
            raise RuntimeError(f'Извлечение активаций завершилось с кодом {completed.returncode}: {detail}')
        raw = target.read_bytes()
    count = len(LAYERS) * len(POSITIONS) * WIDTH
    if len(raw) != count * 4:
        raise RuntimeError('Извлекатель вернул неверный размер активаций.')
    values = struct.unpack('<' + str(count) + 'f', raw)
    if not all(math.isfinite(x) for x in values):
        raise RuntimeError('Извлекатель вернул нечисловые активации.')
    weights = json.loads((HERE / 'data' / 'probe_weights.json').read_text(encoding='utf-8'))
    offset = (LAYERS.index(24) * len(POSITIONS) + POSITIONS.index('mean')) * WIDTH
    vector = values[offset:offset + WIDTH]
    item = weights['models']['layer_24_mean']
    score = math.fsum(a * b for a, b in zip(vector, item['coefficients'])) + item['intercept']
    return {'scores': {'layer_24_mean': score}}
