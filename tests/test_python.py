"""pytest suite for the fastjson Python extension.

Run:  make python && python3 -m pytest -q tests/test_python.py
Set FASTJSON_DATA=<dir> to also sweep generated datasets (defaults to ./data if present).
"""
import glob
import json
import math
import os
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import fastjson  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, 'tools'))
import gen_ndjson  # noqa: E402

DATA_DIR = os.environ.get('FASTJSON_DATA', os.path.join(ROOT, 'data'))


def gen(workload, n=200, seed=7):
    import random
    fn, ascii_only = gen_ndjson.FACTORIES[workload]
    r = random.Random(seed)
    lines = [json.dumps(fn(r), ensure_ascii=ascii_only, separators=(',', ':')) for _ in range(n)]
    return ('\n'.join(lines) + '\n').encode('utf-8'), [json.loads(l) for l in lines]


@pytest.mark.parametrize('workload', gen_ndjson.WORKLOADS)
@pytest.mark.parametrize('simd', [True, False])
def test_to_pylist_matches_json(workload, simd):
    data, expected = gen(workload)
    for threads in (1, 3):
        b = fastjson.parse_ndjson(data, threads=threads, simd=simd, chunk_kib=1)
        assert len(b) == len(expected)
        assert b.error_count == 0
        assert b.to_pylist() == expected


def test_single_record_access_and_negative_index():
    data, expected = gen('medium', n=10)
    b = fastjson.parse_ndjson(data)
    assert b[0] == expected[0]
    assert b[-1] == expected[-1]
    with pytest.raises(IndexError):
        b[10]


def test_input_types():
    data, expected = gen('small', n=20)
    for obj in (data, bytearray(data), memoryview(data), np.frombuffer(data, dtype=np.uint8)):
        assert fastjson.parse_ndjson(obj).to_pylist() == expected
    with pytest.raises(TypeError):
        fastjson.parse_ndjson(data.decode())


def test_errors_and_blank_lines():
    data = b'{"a":1}\n\n{"a":}\r\n   \n[1,2,]\n"ok"\n42'
    b = fastjson.parse_ndjson(data, threads=2, chunk_kib=1)
    assert len(b) == 5
    assert b.error_count == 2
    assert b.empty_lines == 2
    errs = b.errors()
    assert [i for i, _ in errs] == [1, 2]
    assert all(isinstance(name, str) and name for _, name in errs)
    with pytest.raises(ValueError):
        b.to_pylist()
    assert b.to_pylist(on_error='skip') == [{'a': 1}, 'ok', 42]
    assert b.to_pylist(on_error='none') == [{'a': 1}, None, None, 'ok', 42]
    with pytest.raises(ValueError):
        b[1]
    assert fastjson.validate_ndjson(data) == (3, 2)


def test_validate_counts():
    data, expected = gen('small', n=500)
    assert fastjson.validate_ndjson(data, threads=2) == (500, 0)
    assert fastjson.validate_ndjson(data, threads=1, simd=False) == (500, 0)


def test_column_int_float_bool_str():
    data, expected = gen('small', n=300)
    b = fastjson.parse_ndjson(data)
    st = b.column('status', 'int64')
    assert st.dtype == np.int64 and st.tolist() == [r['status'] for r in expected]
    lat = b.column('latency_ms', 'float64', threads=3)
    assert lat.dtype == np.float64 and lat.tolist() == [r['latency_ms'] for r in expected]
    # ints are accepted for float64 columns
    assert b.column('bytes', 'float64').tolist() == [float(r['bytes']) for r in expected]
    ok = b.column('ok', 'bool')
    assert ok.dtype == np.bool_ and ok.tolist() == [r['ok'] for r in expected]
    assert b.column('method', 'str') == [r['method'] for r in expected]
    with pytest.raises(TypeError):
        b.column('method', 'int64')
    with pytest.raises(KeyError):
        b.column('nope', 'int64')
    assert b.column('nope', 'int64', default=-1).tolist() == [-1] * 300
    assert all(math.isnan(x) for x in b.column('nope', 'float64'))
    assert b.column('nope', 'str') == [None] * 300
    assert b.column('nope', 'str', default='?') == ['?'] * 300
    with pytest.raises(ValueError):
        b.column('status', 'int32')


def test_column_with_errors_and_nulls():
    data = b'{"a":1}\n{"a":null}\n{"a":}\n{"b":2}\n'
    b = fastjson.parse_ndjson(data)
    assert b.column('a', 'int64', default=0).tolist() == [1, 0, 0, 0]
    with pytest.raises(KeyError):          # record 1 is null and no default was given
        b.column('a', 'int64')
    b2 = fastjson.parse_ndjson(b'{"a":}\n{"a":1}\n')
    with pytest.raises(ValueError):        # record 0 failed to parse and no default was given
        b2.column('a', 'int64')
    assert b2.column('a', 'int64', default=7).tolist() == [7, 1]


def test_loads():
    assert fastjson.loads(b'{"a":[1,2.5,"x",true,null],"b":{}}') == {'a': [1, 2.5, 'x', True, None], 'b': {}}
    assert fastjson.loads(b'"\\ud83d\\ude00 caf\\u00e9"') == '\U0001F600 café'
    assert fastjson.loads('"日本語"'.encode()) == '日本語'
    assert fastjson.loads(b'18446744073709551615') == 18446744073709551615
    assert fastjson.loads(b'-9223372036854775808') == -9223372036854775808
    assert fastjson.loads(b'1e400' if False else b'1.5e300') == 1.5e300
    with pytest.raises(ValueError):
        fastjson.loads(b'{"a":1,}')
    with pytest.raises(ValueError):
        fastjson.loads(b'1e400')
    assert fastjson.loads(b'[]', simd=False) == []


def test_unicode_and_escapes_roundtrip():
    objs = [{'kéy': 'naïve \U0001F600 日本', 'q': 'a"b\\c/d\n\t', 'nul': 'a\u0000b'}]
    data = (json.dumps(objs[0], ensure_ascii=True) + '\n' + json.dumps(objs[0], ensure_ascii=False) + '\n').encode()
    assert fastjson.parse_ndjson(data).to_pylist() == objs * 2


def test_duplicate_keys_last_wins_like_json():
    assert fastjson.loads(b'{"a":1,"a":2}') == json.loads('{"a":1,"a":2}')


def test_gil_released_during_parse():
    data, _ = gen('large', n=2000)
    data = data * 8
    progress = {'n': 0, 'stop': False}

    def spin():
        while not progress['stop']:
            progress['n'] += 1
            time.sleep(0)

    t = threading.Thread(target=spin)
    t.start()
    try:
        time.sleep(0.05)
        before = progress['n']
        for _ in range(3):
            fastjson.validate_ndjson(data, threads=1)
        after = progress['n']
    finally:
        progress['stop'] = True
        t.join()
    assert after > before, 'the Python thread made no progress while parsing: GIL was not released'


def test_parse_ndjson_file(tmp_path):
    data, expected = gen('medium', n=50)
    p = tmp_path / 'x.ndjson'
    p.write_bytes(data)
    b = fastjson.parse_ndjson_file(str(p), threads=2)
    assert b.to_pylist() == expected
    assert b.read_seconds >= 0 and b.parse_seconds > 0
    with pytest.raises(RuntimeError):
        fastjson.parse_ndjson_file(str(tmp_path / 'missing'))


@pytest.mark.skipif(not os.path.isdir(DATA_DIR) or not glob.glob(os.path.join(DATA_DIR, '*.ndjson')), reason='no generated data')
def test_generated_datasets_match_json():
    for f in sorted(glob.glob(os.path.join(DATA_DIR, '*.ndjson'))):
        with open(f, 'rb') as fh:
            data = fh.read(8 << 20)
        data = data[:data.rfind(b'\n') + 1]
        expected = [json.loads(l) for l in data.splitlines() if l.strip()]
        b = fastjson.parse_ndjson(data, threads=4)
        assert b.error_count == 0, f
        assert b.to_pylist() == expected, f
