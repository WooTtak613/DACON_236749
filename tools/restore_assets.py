"""Restore only final assets from a ZIP you already own; preserve differing existing files."""
import argparse
import hashlib
import json
import os
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(b)
    return h.hexdigest()


def safe_target(root, name):
    relative = Path(name)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Unsafe asset path: ' + name)
    target = root / relative
    for p in [target] + list(target.parents):
        if p == root.parent:
            break
        if p.is_symlink():
            raise ValueError('Symlink in asset destination: ' + str(p))
    return target


def restore_assets(archive, root, assets):
    root = root.resolve()
    targets = {name: safe_target(root, name) for name in assets}
    ready = set()
    for name, target in targets.items():
        expected = assets[name]
        if target.exists():
            if not target.is_file() or target.stat().st_size != expected['bytes'] or digest(target) != expected['sha256']:
                raise ValueError('Existing asset differs; preserved: ' + name)
            ready.add(name)
    copied = 0
    with zipfile.ZipFile(archive) as z:
        for name, expected in assets.items():
            try:
                info = z.getinfo(expected.get('source_zip_member', name))
            except KeyError:
                raise ValueError('Missing ZIP asset: ' + name)
            if info.file_size != expected['bytes']:
                raise ValueError('ZIP asset size mismatch: ' + name)
        for name, target in targets.items():
            if name in ready:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = None
            try:
                h = hashlib.sha256()
                with tempfile.NamedTemporaryFile(dir=target.parent, prefix='.asset-', delete=False) as dst:
                    temporary = Path(dst.name)
                    with z.open(assets[name].get('source_zip_member', name)) as src:
                        for b in iter(lambda: src.read(8 * 1024**2), b''):
                            h.update(b)
                            dst.write(b)
                if h.hexdigest() != assets[name]['sha256']:
                    raise ValueError('ZIP asset SHA-256 mismatch: ' + name)
                # A hard link publishes the completed file without replacing an
                # existing destination if another writer creates it meanwhile.
                os.link(temporary, target)
                copied += 1
                print('Restored:', name)
            finally:
                if temporary is not None and temporary.exists():
                    temporary.unlink()
    return {'restored': copied, 'already_present': len(ready)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, required=True)
    args = p.parse_args()
    assets = json.loads((ROOT / 'assets/required_assets.json').read_text())
    print(json.dumps(restore_assets(args.archive, ROOT, assets)))


if __name__ == '__main__':
    main()
