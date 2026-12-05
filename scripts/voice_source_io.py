"""Acquire the supplied voice plan and verify source hashes and archive CRCs."""
from collections import defaultdict
import concurrent.futures as cf
import hashlib,io,json,struct,threading,time,zlib
from pathlib import Path
import numpy as np
import requests
import soundfile as sf
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/voice_sources'
RATE_LOCK=threading.Lock()
NEXT_ZENODO=0.

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(b)
    return h.hexdigest()

def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)

def rank(value):
    return hashlib.sha256(('hybrid_v3_seed42/' + str(value)).encode()).hexdigest()

def balanced(rows, count, keys):
    pools = defaultdict(list)
    for row in rows:
        pools[tuple(str(row[k]) for k in keys)].append(row)
    for pool in pools.values():
        pool.sort(key=lambda r: rank(r['id']), reverse=True)
    selected = []
    order = sorted(pools, key=rank)
    while len(selected) < count and any(pools.values()):
        for key in order:
            if pools[key] and len(selected) < count:
                selected.append(pools[key].pop())
    return selected

def get_range(url, start, end):
    global NEXT_ZENODO
    for attempt in range(8):
        try:
            if 'zenodo.org' in url:
                with RATE_LOCK:
                    slot=max(time.monotonic(),NEXT_ZENODO)
                    NEXT_ZENODO=slot+1.5
                delay=slot-time.monotonic()
                if delay>0:
                    time.sleep(delay)
            sep = '&' if '?' in url else '?'
            with requests.get(url + sep + f'v3_range={start}_{end}',
                              headers={'Range': f'bytes={start}-{end}'},
                              timeout=(20, 90), stream=True) as response:
                if response.status_code==429:
                    delay=max(60.,float(response.headers.get('Retry-After','60') or 60))
                    if 'zenodo.org' in url:
                        with RATE_LOCK:
                            NEXT_ZENODO=max(NEXT_ZENODO,time.monotonic()+delay)
                    raise RuntimeError('HTTP 429: backing off before retry')
                response.raise_for_status()
                if response.status_code != 206 or not response.headers.get('Content-Range', '').startswith(f'bytes {start}-{end}/'):
                    raise RuntimeError('Server did not honor exact byte range')
                body = response.raw.read(end - start + 2)
            if len(body) != end - start + 1:
                raise RuntimeError('Range byte count mismatch')
            return body
        except Exception:
            if attempt == 7:
                raise
            time.sleep(min(10, 2**attempt))

def zip_member(url, entry):
    start = entry['offset']
    # Fetch header and payload in one request, allowing the ZIP maximum extra field.
    header = get_range(url, start, start + 29)
    fields = struct.unpack('<4s5H3I2H', header)
    if fields[0] != b'PK\x03\x04' or fields[2] & 1:
        raise ValueError('Invalid or encrypted ZIP entry')
    skip = fields[-2] + fields[-1]
    data = get_range(url, start + 30, start + 30 + skip + entry['compressed_size'] - 1)
    compressed = data[skip:]
    if entry['compression'] == 8:
        raw = zlib.decompress(compressed, -15)
    elif entry['compression'] == 0:
        raw = compressed
    else:
        raise ValueError('Unsupported ZIP compression')
    if len(raw) != entry['size'] or zlib.crc32(raw) & 0xffffffff != entry['crc32']:
        raise ValueError('ZIP CRC/size mismatch')
    return raw

def download_voices(workers, plan):
    save(DATA / 'sources/VOICE_PLAN.json', plan)
    def one(row):
        path = DATA / 'voices' / row['source'] / (row['id'] + '.flac')
        receipt = path.with_suffix('.json')
        if receipt.exists():
            saved = json.loads(receipt.read_text())
            if digest(path) != saved['sha256']:
                raise RuntimeError('Existing downloaded voice changed')
            return saved
        if 'zip_entry' in row:
            raw = zip_member(row['archive_url'], row['zip_entry'])
        else:
            raw = get_range(row['url'], row['range_start'], row['range_start'] + row['range_size'] - 1)
        sha = hashlib.sha256(raw).hexdigest()
        if row.get('expected_sha256', sha) != sha:
            raise ValueError('Publisher/archive source hash mismatch')
        audio, sr = sf.read(io.BytesIO(raw), dtype='float32', always_2d=True)
        if not np.isfinite(audio).all() or len(audio) / sr < 1 or np.sqrt(np.mean(audio.astype(float)**2)) < 1e-5:
            raise ValueError('Invalid/too short/silent voice: ' + row['id'])
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix('.part')
        temp.write_bytes(raw)
        temp.replace(path)
        result = dict(row, path=str(path), sha256=sha, duration_seconds=len(audio)/sr,
                      sample_rate=sr, channels=audio.shape[1], raw_unchanged=True)
        save(receipt, result)
        return result
    rows, errors = [], []
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(one, row): row for row in plan}
        for n, future in enumerate(cf.as_completed(futures),1):
            try:
                rows.append(future.result())
            except Exception as exc:
                errors.append(dict(id=futures[future]['id'],error=repr(exc)))
                save(DATA / 'DOWNLOAD_ERRORS.json',errors)
                print('Voice error',futures[future]['id'],repr(exc),flush=True)
            if n % 40 == 0 or n == len(plan):
                save(DATA / 'DOWNLOAD_STATUS.json', dict(completed=len(rows), checked=n, errors=len(errors), planned=len(plan)))
                print('Voices',len(rows),'checked',n,'/',len(plan),'errors',len(errors),flush=True)
    if errors:
        raise RuntimeError(f'{len(errors)} voice downloads failed; rerun to resume verified files')
    rows.sort(key=lambda r: r['id'])
    save(DATA / 'voices.json', rows)
    return rows
