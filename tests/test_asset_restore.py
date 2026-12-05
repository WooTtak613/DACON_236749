import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('restore', ROOT / 'tools/restore_assets.py')
restore = importlib.util.module_from_spec(spec)
spec.loader.exec_module(restore)


class RestoreTests(unittest.TestCase):
    def fixture(self, directory, payload=b'checkpoint'):
        archive = directory / 'submit.zip'
        with zipfile.ZipFile(archive, 'w') as z:
            z.writestr('model/expert.pt', payload)
        assets = {'model/expert.pt': {'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()}}
        return archive, assets

    def test_restore_and_idempotent_skip(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp);archive, assets = self.fixture(directory)
            repo = directory / 'repo';repo.mkdir()
            self.assertEqual(restore.restore_assets(archive, repo, assets)['restored'], 1)
            self.assertEqual(restore.restore_assets(archive, repo, assets)['already_present'], 1)
            self.assertEqual((repo / 'model/expert.pt').read_bytes(), b'checkpoint')

    def test_restore_to_purpose_named_path(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp);archive, assets = self.fixture(directory)
            renamed = {'model/original_music/head.pt': {
                **assets['model/expert.pt'], 'source_zip_member': 'model/expert.pt'}}
            repo = directory / 'repo';repo.mkdir()
            self.assertEqual(restore.restore_assets(archive, repo, renamed)['restored'], 1)
            self.assertEqual((repo / 'model/original_music/head.pt').read_bytes(), b'checkpoint')
            self.assertFalse((repo / 'model/expert.pt').exists())
            self.assertEqual(restore.restore_assets(archive, repo, renamed)['already_present'], 1)

    def test_differing_existing_asset_is_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp);archive, assets = self.fixture(directory)
            repo = directory / 'repo';(repo / 'model').mkdir(parents=True)
            target = repo / 'model/expert.pt';target.write_bytes(b'old')
            with self.assertRaisesRegex(ValueError, 'preserved'):
                restore.restore_assets(archive, repo, assets)
            self.assertEqual(target.read_bytes(), b'old')

    def test_bad_hash_is_not_published(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp);archive, assets = self.fixture(directory)
            assets['model/expert.pt']['sha256'] = '0' * 64
            repo = directory / 'repo';repo.mkdir()
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                restore.restore_assets(archive, repo, assets)
            self.assertFalse((repo / 'model/expert.pt').exists())
            self.assertFalse(list(repo.rglob('.asset-*')))

    def test_missing_member_is_detected_before_copy(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp);archive, assets = self.fixture(directory)
            assets['model/missing.pt'] = assets['model/expert.pt']
            repo = directory / 'repo';repo.mkdir()
            with self.assertRaisesRegex(ValueError, 'Missing ZIP asset'):
                restore.restore_assets(archive, repo, assets)
            self.assertFalse((repo / 'model/expert.pt').exists())


if __name__ == '__main__':
    unittest.main()
