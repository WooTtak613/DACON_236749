"""Exercise actual submission decisions without importing neural-network runtimes."""
import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
tree = ast.parse((ROOT / 'script.py').read_text())
nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {'choose_route', 'probability'}]
components = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Components')
nodes.append(next(n for n in components.body if isinstance(n, ast.FunctionDef) and n.name == 'predict'))
namespace = {'np': np, 'COLUMNS': ['ID', 'FILE_FAKE_PROB', 'VOICE_FAKE_PROB', 'MUSIC_FAKE_PROB', 'VOICE_PRESENT_PROB', 'MUSIC_PRESENT_PROB']}
exec(compile(ast.Module(body=nodes, type_ignores=[]), 'submission_decisions', 'exec'), namespace)
spec = importlib.util.spec_from_file_location('fallback', ROOT / 'model/silence_fallback.py')
fallback = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fallback)
namespace.update(spectrum_digest=fallback.spectrum_digest, neutral_probability=fallback.neutral_probability)


class Experts:
    thresholds = (.5, .5)

    def __init__(self):
        self.calls = []

    def voice(self, audio, kind):
        self.calls.append(kind)
        return float(np.log(.6 / .4))

    def music_score(self, audio, kind):
        self.calls.append(kind)
        return float(np.log(.8 / .2))

    def separate(self, path):
        self.calls.append('separate')
        return np.ones(32), np.ones(32)


def predict(audio, for_routing, for_presence=(.95, .05), filename='input.wav'):
    namespace['audio_io'] = SimpleNamespace(load_audio=lambda _: audio, SILENCE_RMS=1e-5,
        calculate_rms=lambda x: float(np.sqrt(np.mean(np.asarray(x) ** 2))))
    expert = Experts()
    row, detail = namespace['predict'](expert, Path(filename), {'for_routing': for_routing, 'for_presence': for_presence})
    return expert, row, detail


class InferenceLogicTests(unittest.TestCase):
    def test_routes_and_tie(self):
        cases = [((.7, .8), ('mixed', False)), ((.5, .1), ('voice_only', False)),
            ((.1, .5), ('music_only', False)), ((.4, .2), ('voice_only', True)),
            ((.2, .4), ('music_only', True)), ((.2, .2), ('voice_only', True))]
        for inputs, expected in cases:
            with self.subTest(inputs=inputs):
                self.assertEqual(namespace['choose_route'](*inputs), expected)

    def test_invalid_routing_probability(self):
        for value in [np.nan, np.inf, -.01, 1.01]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                namespace['choose_route'](.7, value)

    def test_fallback_does_not_inflate_file_score(self):
        with patch.dict(namespace, neutral_probability=lambda *_: .99):
            expert, row, detail = predict(np.ones(32), (.8, .2))
        self.assertEqual(expert.calls, ['voice_only'])
        self.assertAlmostEqual(row['VOICE_FAKE_PROB'], .6)
        self.assertAlmostEqual(row['MUSIC_FAKE_PROB'], .99)
        self.assertAlmostEqual(row['FILE_FAKE_PROB'], .6)
        self.assertEqual(detail['fallback_components'], ['music'])

    def test_submitted_presence_does_not_change_route(self):
        expert, row, _ = predict(np.ones(32), (.8, .2), (.05, .95))
        self.assertEqual(expert.calls, ['voice_only'])
        self.assertEqual((row['VOICE_PRESENT_PROB'], row['MUSIC_PRESENT_PROB']), (.05, .95))

    def test_mixed_uses_separated_experts_and_max(self):
        expert, row, _ = predict(np.ones(32), (.8, .8))
        self.assertEqual(expert.calls, ['separate', 'separated_voice', 'separated_music'])
        self.assertAlmostEqual(row['FILE_FAKE_PROB'], .8)

    def test_silence_skips_experts(self):
        expert, row, detail = predict(np.zeros(32), (.8, .8))
        self.assertEqual(expert.calls, [])
        self.assertEqual(row['FILE_FAKE_PROB'], .5)
        self.assertEqual(set(detail['fallback_components']), {'voice', 'music'})

    def test_fallback_is_independent_of_filename_and_order(self):
        audio = np.linspace(-1, 1, 64)
        _, a, _ = predict(audio, (.8, .2), filename='first.wav')
        predict(np.zeros(32), (.8, .8), filename='between.wav')
        _, b, _ = predict(audio, (.8, .2), filename='renamed.wav')
        self.assertEqual(a['MUSIC_FAKE_PROB'], b['MUSIC_FAKE_PROB'])


if __name__ == '__main__':
    unittest.main()
