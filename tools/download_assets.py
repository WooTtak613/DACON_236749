"""Download verified final Release assets; restore purpose-based paths without a joined ZIP."""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

from restore_assets import ROOT, digest, safe_target


def validate_manifest(manifest, required):
    if manifest['repository'] != 'WooTtak613/DACON_236749' or manifest['tag'] != 'final-model':
        raise ValueError('Unexpected release repository or tag')
    if set(manifest['assets']) != set(required):
        raise ValueError('Release manifest differs from required assets')
    names = set()
    for path, asset in manifest['assets'].items():
        if (asset['bytes'], asset['sha256']) != (required[path]['bytes'], required[path]['sha256']):
            raise ValueError('Release asset differs from final model: ' + path)
        if not asset['parts'] or sum(p['bytes'] for p in asset['parts']) != asset['bytes']:
            raise ValueError('Invalid part sizes: ' + path)
        for part in asset['parts']:
            name = part['name']
            if not re.fullmatch(r'[A-Za-z0-9_.=-]+', name) or name in ('.', '..') or name in names:
                raise ValueError('Unsafe or duplicate release filename')
            names.add(name)
            if not 0 < part['bytes'] < 2 * 1024**3 or not re.fullmatch(r'[0-9a-f]{64}', part['sha256']):
                raise ValueError('Invalid release part metadata: ' + name)


def download_part(manifest, part, destination, transport):
    name = part['name']
    if transport == 'gh':
        subprocess.run(['gh', 'release', 'download', manifest['tag'], '--repo',
                        manifest['repository'], '--pattern', name, '--dir', str(destination.parent)],
                       check=True)
        # gh keeps the release filename; our temporary directory is empty.
        (destination.parent / name).rename(destination)
    else:
        url = 'https://github.com/{}/releases/download/{}/{}'.format(
            manifest['repository'], manifest['tag'], name)
        request = Request(url, headers={'User-Agent': 'DACON236749-final-model-download'})
        with urlopen(request, timeout=120) as response, destination.open('xb') as dst:
            shutil.copyfileobj(response, dst, length=8 * 1024**2)


def restore_release(root, cache, manifest, required, fetch):
    validate_manifest(manifest, required)
    root = root.resolve()
    targets = {name: safe_target(root, name) for name in required}
    ready = set()
    # Check every existing destination before downloading or writing any model.
    for name, target in targets.items():
        if target.exists():
            if not target.is_file() or target.stat().st_size != required[name]['bytes'] or digest(target) != required[name]['sha256']:
                raise ValueError('Existing asset differs; preserved: ' + name)
            ready.add(name)
    if cache.is_symlink():
        raise ValueError('Symlink cache directory is not supported')
    cache.mkdir(parents=True, exist_ok=True)
    copied = 0
    for name, target in targets.items():
        if name in ready:
            continue
        asset = manifest['assets'][name]
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        part_paths = []
        try:
            h = hashlib.sha256()
            with tempfile.NamedTemporaryFile(dir=target.parent, prefix='.asset-', delete=False) as dst:
                temporary = Path(dst.name)
                for part in asset['parts']:
                    p = cache / part['name']
                    if p.is_symlink():
                        raise ValueError('Symlink cache file is not supported')
                    if not p.exists():
                        with tempfile.TemporaryDirectory(dir=cache, prefix='.download-') as staging:
                            staged = Path(staging) / 'payload'
                            print('Downloading:', part['name'], flush=True)
                            fetch(part, staged)
                            if staged.stat().st_size != part['bytes'] or digest(staged) != part['sha256']:
                                raise ValueError('Downloaded part size/SHA-256 mismatch: ' + part['name'])
                            os.link(staged, p)
                    if not p.is_file() or p.stat().st_size != part['bytes'] or digest(p) != part['sha256']:
                        raise ValueError('Existing cached part differs; preserved: ' + part['name'])
                    part_paths.append(p)
                    with p.open('rb') as src:
                        for block in iter(lambda: src.read(8 * 1024**2), b''):
                            h.update(block)
                            dst.write(block)
            if temporary.stat().st_size != asset['bytes'] or h.hexdigest() != asset['sha256']:
                raise ValueError('Final asset size/SHA-256 mismatch: ' + name)
            os.link(temporary, target)
            copied += 1
            # Only verified parts used for a successfully restored asset are removed.
            for p in part_paths:
                p.unlink()
            print('Restored:', name, flush=True)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
    return {'restored': copied, 'already_present': len(ready)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', type=Path, default=ROOT / '.model-downloads')
    parser.add_argument('--transport', choices=('auto', 'gh', 'https'), default='auto')
    args = parser.parse_args()
    transport = args.transport
    if transport == 'auto':
        transport = 'gh' if shutil.which('gh') else 'https'
    if transport == 'gh' and not shutil.which('gh'):
        parser.error('Install GitHub CLI and run gh auth login, or use HTTPS for a public repository.')
    manifest = json.loads((ROOT / 'assets/final_model_release.json').read_text())
    required = json.loads((ROOT / 'assets/required_assets.json').read_text())
    try:
        result = restore_release(ROOT, args.cache_dir, manifest, required,
                                 lambda part, dest: download_part(manifest, part, dest, transport))
    except Exception as error:
        parser.exit(1, str(error) + '\nPrivate releases require gh auth login and repository read access.\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
