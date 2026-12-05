"""Explain actual final routing/aggregation using illustrative expert values.

No audio files, weights, neural-network inference or performance evaluation are
used. The decision code is loaded from the real published inference entrypoint.
"""
import ast
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def decision_code():
    tree = ast.parse((ROOT / 'script.py').read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)
             and n.name in {'choose_route', 'probability'}]
    components = next(n for n in tree.body
                      if isinstance(n, ast.ClassDef) and n.name == 'Components')
    nodes.append(next(n for n in components.body
                      if isinstance(n, ast.FunctionDef) and n.name == 'predict'))
    columns = next(n.value for n in tree.body if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == 'COLUMNS' for t in n.targets))
    namespace = {'np': np, 'COLUMNS': ast.literal_eval(columns)}
    spec = importlib.util.spec_from_file_location('fallback', ROOT / 'model/silence_fallback.py')
    fallback = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fallback)
    namespace.update(spectrum_digest=fallback.spectrum_digest,
                     neutral_probability=fallback.neutral_probability)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'final_decisions', 'exec'), namespace)
    return namespace


class IllustrativeExperts:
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
        return np.ones(64), np.ones(64)


def main():
    print('Illustrative decisions only: expert values are supplied examples, not neural-network predictions.')
    namespace = decision_code()
    cases = [('voice_only', (.8, .2), False), ('music_only', (.2, .8), False),
             ('mixed', (.8, .8), False), ('forced_single', (.2, .4), False),
             ('silence', (.8, .8), True)]
    for name, routing, silent in cases:
        audio = np.zeros(64) if silent else np.linspace(-1, 1, 64)
        namespace['audio_io'] = SimpleNamespace(
            load_audio=lambda _: audio, SILENCE_RMS=1e-5,
            calculate_rms=lambda x: float(np.sqrt(np.mean(np.asarray(x) ** 2))))
        expert = IllustrativeExperts()
        presence = {'for_routing': routing, 'for_presence': routing}
        row, detail = namespace['predict'](expert, Path(name + '.wav'), presence)
        print(json.dumps({'case': name, 'illustrative_only': True, 'executed': expert.calls,
                          'route': detail['route'], 'forced_single': detail['forced_single'],
                          'fallback_components': detail['fallback_components'],
                          'submission_columns': row}, ensure_ascii=False))


if __name__ == '__main__':
    main()
