import copy
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
import download_assets as download


class ReleaseDownloadTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cache = self.root / 'cache'
        self.payloads = {'voice.bin.part01': b'first-part', 'voice.bin.part02': b'second-part'}
        joined = b''.join(self.payloads.values())
        self.required = {'model/voice.bin': {'bytes': len(joined), 'sha256': hashlib.sha256(joined).hexdigest()}}
        parts = [{'name': n, 'bytes': len(b), 'sha256': hashlib.sha256(b).hexdigest()} for n, b in self.payloads.items()]
        self.manifest = {'repository': 'WooTtak613/DACON_236749', 'tag': 'final-model',
                         'assets': {'model/voice.bin': dict(self.required['model/voice.bin'], parts=parts)}}
        self.calls = []

    def tearDown(self):
        self.tmp.cleanup()

    def fetch(self, part, dest):
        self.calls.append(part['name'])
        dest.write_bytes(self.payloads[part['name']])

    def run_restore(self, manifest=None, fetch=None):
        return download.restore_release(self.root, self.cache, manifest or self.manifest,
                                        self.required, fetch or self.fetch)

    def test_split_restore_cleanup_and_idempotence(self):
        self.assertEqual(self.run_restore(), {'restored': 1, 'already_present': 0})
        self.assertEqual((self.root / 'model/voice.bin').read_bytes(), b'first-partsecond-part')
        self.assertEqual(list(self.cache.iterdir()), [])
        self.assertEqual(self.run_restore(), {'restored': 0, 'already_present': 1})
        self.assertEqual(len(self.calls), 2)

    def test_existing_model_preserved_before_network(self):
        path = self.root / 'model/voice.bin'
        path.parent.mkdir()
        path.write_bytes(b'my-own-model')
        with self.assertRaisesRegex(ValueError, 'Existing asset differs'):
            self.run_restore()
        self.assertEqual(path.read_bytes(), b'my-own-model')
        self.assertEqual(self.calls, [])

    def test_corrupt_download_never_installed(self):
        def corrupt(part, dest):
            dest.write_bytes(b'x' * part['bytes'])
        with self.assertRaisesRegex(ValueError, 'Downloaded part'):
            self.run_restore(fetch=corrupt)
        self.assertFalse((self.root / 'model/voice.bin').exists())
        self.assertEqual(list(self.cache.iterdir()), [])
        self.assertFalse(list(self.root.rglob('.asset-*')))

    def test_corrupt_existing_cache_preserved(self):
        self.cache.mkdir()
        path = self.cache / 'voice.bin.part01'
        path.write_bytes(b'bad-cache')
        with self.assertRaisesRegex(ValueError, 'Existing cached part differs'):
            self.run_restore()
        self.assertEqual(path.read_bytes(), b'bad-cache')
        self.assertEqual(self.calls, [])

    def test_interrupted_transfer_can_reuse_verified_part(self):
        def interrupted(part, dest):
            if part['name'].endswith('02'):
                raise OSError('Connection lost')
            self.fetch(part, dest)
        with self.assertRaises(OSError):
            self.run_restore(fetch=interrupted)
        self.assertFalse((self.root / 'model/voice.bin').exists())
        self.assertTrue((self.cache / 'voice.bin.part01').exists())
        self.calls.clear()
        self.run_restore()
        self.assertEqual(self.calls, ['voice.bin.part02'])

    def test_part_order_requires_complete_asset_hash(self):
        manifest = copy.deepcopy(self.manifest)
        manifest['assets']['model/voice.bin']['parts'].reverse()
        with self.assertRaisesRegex(ValueError, 'Final asset'):
            self.run_restore(manifest=manifest)
        self.assertFalse((self.root / 'model/voice.bin').exists())

    def test_path_traversal_and_wrong_release_rejected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest['assets']['model/voice.bin']['parts'][0]['name'] = '../secret'
        with self.assertRaisesRegex(ValueError, 'Unsafe'):
            self.run_restore(manifest=manifest)
        manifest = copy.deepcopy(self.manifest)
        manifest['repository'] = 'someone/else'
        with self.assertRaisesRegex(ValueError, 'Unexpected release'):
            self.run_restore(manifest=manifest)
        self.assertEqual(self.calls, [])

    def test_symlink_model_and_cache_rejected(self):
        elsewhere = self.root / 'elsewhere'
        elsewhere.mkdir()
        (self.root / 'model').symlink_to(elsewhere, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'Symlink'):
            self.run_restore()
        (self.root / 'model').unlink()
        self.cache.symlink_to(elsewhere, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'Symlink'):
            self.run_restore()


if __name__ == '__main__':
    unittest.main()
