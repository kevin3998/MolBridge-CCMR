"""Explicit paths, immutable bindings, and atomic preparation artifacts."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/language_alignment/ungrouped_interns2.json'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def publish(path, value):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(p)


def config(path=CONFIG):
    return read(path)


def verify_bindings(c):
    if not c['bindings']:
        raise ValueError('Mainline sources have not been registered')
    for item in c['bindings']:
        if sha(ROOT / item['path']) != item['sha256']:
            raise ValueError('Bound source changed: ' + item['path'])


def verify_cache(c, name):
    p = ROOT / c['cache_root'] / name / 'manifest.json'
    m = read(p)
    if m.get('representation') != 'ungrouped' or m['provenance']['stage1b_sha256'] != c['representation']['weights_sha256']:
        raise ValueError('Wrong representation cache: ' + str(p))
    if m.get('formal') is not True or m.get('status') != 'pass':
        raise ValueError('Incomplete cache: ' + str(p))
    return p


def load_legacy_package():
    import importlib.util
    import sys
    name='molbridge_interns2_legacy'
    if name in sys.modules:return
    path=ROOT/'src/molbridge_interns2_legacy'
    spec=importlib.util.spec_from_file_location(name,path/'__init__.py',submodule_search_locations=[str(path)])
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
