"""Check published source identity and final inference assets without importing GPU libraries."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def check(root, registry):
    missing, changed = [], []
    for name, expected in registry.items():
        path = root / name
        if not path.is_file():
            missing.append(name)
        elif path.stat().st_size != expected['bytes'] or digest(path) != expected['sha256']:
            changed.append(name)
    return missing, changed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-only', action='store_true')
    args = p.parse_args()
    registry = json.loads((ROOT / 'assets/runtime_source_manifest.json').read_text())
    missing, changed = check(ROOT, registry)
    for path in ROOT.rglob('*.py'):
        ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    print('Runtime source:', len(registry), 'files; missing:', len(missing), 'changed:', len(changed))
    if missing or changed:
        print(json.dumps({'missing_source': missing, 'changed_source': changed}, indent=2))
        return 1
    if args.source_only:
        return 0
    assets = json.loads((ROOT / 'assets/required_assets.json').read_text())
    missing, changed = check(ROOT, assets)
    print(json.dumps({'required_assets': len(assets), 'missing': missing, 'changed': changed}, indent=2))
    return 2 if missing or changed else 0


if __name__ == '__main__':
    raise SystemExit(main())
