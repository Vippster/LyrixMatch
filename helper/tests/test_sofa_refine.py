"""End-to-end test of sofa_refine.py with a stand-in SOFA (fake infer.py + fake dictionary)."""
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
import wave

import numpy as np

import _paths

SCRIPT = os.path.join(_paths.HELPER_DIR, 'sofa_refine.py')

FAKE_CMUDICT = textwrap.dedent('''
    def dict():
        return {'hold': [['HH', 'OW1', 'L', 'D']], 'me': [['M', 'IY1']], 'closer': [['K', 'L', 'OW1', 'S', 'ER0']],
                'love': [['L', 'AH1', 'V']], 'today': [['T', 'AH0', 'D', 'EY1']]}
''')

# Writes a TextGrid per .lab like SOFA does (into <folder>/<speaker>/TextGrid/), 0.1 s per sound
# after 0.2 s of silence; sound "l" is held 0.6 s to mimic "llllove".
FAKE_INFER = textwrap.dedent('''
    import argparse, os
    import modules.utils.load_wav as lw
    assert lw.installed_torchaudio is False, 'sofa_launch.py should switch audio loading to librosa'
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt'); ap.add_argument('--folder'); ap.add_argument('--dictionary'); ap.add_argument('--out_formats')
    a = ap.parse_args()
    assert os.path.isfile(a.ckpt) and a.out_formats == 'TextGrid'
    d = dict(l.rstrip('\\n').split('\\t') for l in open(a.dictionary, encoding='utf-8') if l.strip())
    for root, _, files in os.walk(a.folder):
        for f in files:
            if not f.endswith('.lab'):
                continue
            words = open(os.path.join(root, f), encoding='utf-8').read().split()
            t, wiv, piv = 0.2, [(0, 0.2, 'SP')], [(0, 0.2, 'SP')]
            for w in words:
                s = t
                for p in d[w].split():
                    dur = 0.6 if p == 'l' and w == 'love' else 0.1
                    piv.append((t, t + dur, p)); t += dur
                wiv.append((s, t, w))
            def tier(name, ivs):
                out = ['    item [%d]:' % (1 if name == 'words' else 2), '        class = "IntervalTier"', '        name = "%s"' % name,
                       '        xmin = 0', '        xmax = %s' % t, '        intervals: size = %d' % len(ivs)]
                for k, (x0, x1, lab) in enumerate(ivs, 1):
                    out += ['        intervals [%d]:' % k, '            xmin = %s' % x0, '            xmax = %s' % x1, '            text = "%s"' % lab]
                return out
            os.makedirs(os.path.join(root, 'TextGrid'), exist_ok=True)
            with open(os.path.join(root, 'TextGrid', f[:-4] + '.TextGrid'), 'w', encoding='utf-8') as g:
                g.write('\\n'.join(['File type = "ooTextFile"', 'Object class = "TextGrid"', '', 'xmin = 0', 'xmax = %s' % t,
                                   'tiers? <exists>', 'size = 2', 'item []:'] + tier('words', wiv) + tier('phones', piv)) + '\\n')
''')


class SofaRefineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = self.tmp.name
        self.sofa = os.path.join(t, 'sofa')
        os.makedirs(os.path.join(self.sofa, 'SOFA'))
        os.makedirs(os.path.join(self.sofa, 'model'))
        open(os.path.join(self.sofa, 'model', 'combined.ckpt'), 'wb').close()
        with open(os.path.join(self.sofa, 'SOFA', 'infer.py'), 'w') as f:
            f.write(FAKE_INFER)
        utils = os.path.join(self.sofa, 'SOFA', 'modules', 'utils')
        os.makedirs(utils)
        for d in (os.path.dirname(utils), utils):
            open(os.path.join(d, '__init__.py'), 'w').close()
        with open(os.path.join(utils, 'load_wav.py'), 'w') as f:
            f.write('installed_torchaudio = True  # as SOFA sets it when torchaudio imports\n')
        self.fakes = os.path.join(t, 'fakes')
        os.makedirs(self.fakes)
        with open(os.path.join(self.fakes, 'cmudict.py'), 'w') as f:
            f.write(FAKE_CMUDICT)
        self.vocals = os.path.join(t, 'vocals.wav')
        with wave.open(self.vocals, 'wb') as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(44100)
            w.writeframes(np.zeros(44100 * 40, dtype='<i2').tobytes())
        self.lines = os.path.join(t, 'lines.json')

    def tearDown(self):
        self.tmp.cleanup()

    def run_refine(self, lines):
        with open(self.lines, 'w', encoding='utf-8') as f:
            json.dump(lines, f)
        env = {**os.environ, 'PYTHONPATH': self.fakes + os.pathsep + os.environ.get('PYTHONPATH', '')}
        p = subprocess.run([sys.executable, SCRIPT, '--audio', 'song.flac', '--lines-json', self.lines, '--sofa-dir', self.sofa,
                            '--vocals', self.vocals], capture_output=True, text=True, encoding='utf-8', env=env, timeout=120)
        msgs = [json.loads(l) for l in p.stdout.splitlines() if l.strip()]
        return p.returncode, msgs, p.stderr

    def test_words_get_sounds_and_syllables(self):
        code, msgs, err = self.run_refine([{'index': 0, 'time': 10.0, 'text': 'Love today'},
                                           {'index': 1, 'time': 20.0, 'text': 'Hold me closer'}])
        self.assertEqual(code, 0, err)
        result = msgs[-1]
        self.assertTrue(result['sofa'])
        self.assertEqual(result['skipped'], [])
        first = result['lines'][0]
        self.assertEqual(first['time'], 10.0)
        love, today = first['words']
        # clip starts 0.15 s before the stamp; fake SOFA adds 0.2 s silence -> love starts 0.05 s after the stamp
        self.assertEqual(love['w'], 'Love')
        self.assertEqual(love['parts'][0], {'x': 'L', 't': 0.05, 'e': 0.65})
        self.assertEqual([p['x'] for p in love['parts']], ['L', 'o', 've'])
        self.assertEqual([s['x'] for s in today['syl']], ['to', 'day'])

    def test_unknown_word_skips_only_that_line(self):
        code, msgs, err = self.run_refine([{'index': 0, 'time': 10.0, 'text': 'Love today'},
                                           {'index': 1, 'time': 20.0, 'text': 'Hold me zxqvy'}])
        self.assertEqual(code, 0, err)
        result = msgs[-1]
        self.assertEqual([l['index'] for l in result['lines']], [0])
        self.assertEqual(result['skipped'][0]['index'], 1)
        self.assertIn('zxqvy', result['skipped'][0]['reason'])

    def test_sofa_crash_is_a_clean_error(self):
        with open(os.path.join(self.sofa, 'SOFA', 'infer.py'), 'w') as f:
            f.write('import sys\nprint("RuntimeError: something broke", file=sys.stderr)\nsys.exit(2)\n')
        code, msgs, _ = self.run_refine([{'index': 0, 'time': 10.0, 'text': 'Love today'}])
        self.assertEqual(code, 1)
        self.assertEqual(msgs[-1]['code'], 'align_failed')
        self.assertIn('something broke', msgs[-1]['message'])


if __name__ == '__main__':
    unittest.main()
