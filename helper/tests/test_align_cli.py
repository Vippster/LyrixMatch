"""End-to-end tests of the align.py command line, using --words-json so no speech model is needed."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import _paths

ALIGN = os.path.join(_paths.HELPER_DIR, 'align.py')


def run(*args):
    """Runs the helper and returns (exit code, list of JSON messages it printed)."""
    p = subprocess.run([sys.executable, ALIGN, *args], capture_output=True, text=True, encoding='utf-8', timeout=60)
    return p.returncode, [json.loads(l) for l in p.stdout.splitlines() if l.strip()]


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.lyrics = os.path.join(self.tmp.name, 'lyrics.txt')
        self.words = os.path.join(self.tmp.name, 'words.json')
        with open(self.lyrics, 'w', encoding='utf-8') as f:
            f.write('Hello world\n\nGoodbye moon\n')
        with open(self.words, 'w', encoding='utf-8') as f:
            json.dump([{'word': ' Hello', 'start': 1.0, 'end': 1.5}, {'word': ' world', 'start': 1.6, 'end': 2.0},
                       {'word': ' Goodbye', 'start': 4.0, 'end': 4.5}, {'word': ' moon', 'start': 4.6, 'end': 5.0}], f)

    def tearDown(self):
        self.tmp.cleanup()

    def test_then_words_without_the_aligner_still_returns_the_lines(self):
        code, msgs = run('--lyrics', self.lyrics, '--words-json', self.words, '--then-words', '--aligner-dir', os.path.join(self.tmp.name, 'missing'))
        self.assertEqual(code, 0)
        result = msgs[-1]
        self.assertEqual(result['type'], 'result')
        self.assertEqual([(l['index'], l['time']) for l in result['lines']], [(0, 1.0), (2, 4.0)])
        self.assertIsNone(result['words'])
        self.assertIn('not found', result['wordsError'])

    def test_plain_align_has_no_word_pass_fields(self):
        code, msgs = run('--lyrics', self.lyrics, '--words-json', self.words)
        self.assertNotIn('words', msgs[-1])

    def test_align_with_lyrics(self):
        code, msgs = run('--lyrics', self.lyrics, '--words-json', self.words)
        self.assertEqual(code, 0)
        result = msgs[-1]
        self.assertEqual(result['type'], 'result')
        self.assertEqual([(l['index'], l['time']) for l in result['lines']], [(0, 1.0), (2, 4.0)])
        self.assertEqual(result['wordsHeard'], 4)
        self.assertEqual(result['heardPreview'], 'Hello world Goodbye moon')

    def test_output_is_utf8(self):
        with open(self.words, 'w', encoding='utf-8') as f:
            json.dump([{'word': ' Café', 'start': 1.0, 'end': 1.5}, {'word': ' don’t', 'start': 1.6, 'end': 2.0}], f)
        code, msgs = run('--lyrics', self.lyrics, '--words-json', self.words)
        self.assertEqual(code, 0)
        self.assertEqual(msgs[-1]['heardPreview'], 'Café don’t')

    def test_progress_comes_before_the_result(self):
        _, msgs = run('--lyrics', self.lyrics, '--words-json', self.words)
        self.assertEqual(msgs[0], {'type': 'progress', 'stage': 'matching', 'percent': 99})

    def test_window_offsets_word_times(self):
        _, msgs = run('--lyrics', self.lyrics, '--words-json', self.words, '--window-start', '10')
        self.assertEqual([l['time'] for l in msgs[-1]['lines']], [11.0, 14.0])

    def test_dictation(self):
        code, msgs = run('--dictate', '--words-json', self.words)
        self.assertEqual(code, 0)
        self.assertTrue(msgs[-1]['dictation'])
        self.assertEqual([l['text'] for l in msgs[-1]['lines']], ['Hello world', 'Goodbye moon'])

    def test_fill_words_keeps_line_times(self):
        lines = os.path.join(self.tmp.name, 'lines.json')
        with open(lines, 'w', encoding='utf-8') as f:
            json.dump([{'index': 0, 'time': 0.9, 'text': 'Hello world'}, {'index': 2, 'time': 3.95, 'text': 'Goodbye moon'}], f)
        code, msgs = run('--fill-words', '--lines-json', lines, '--words-json', self.words)
        self.assertEqual(code, 0)
        result = msgs[-1]
        self.assertTrue(result['fill'])
        self.assertEqual([(l['index'], l['time']) for l in result['lines']], [(0, 0.9), (2, 3.95)])
        self.assertEqual([w['w'] for w in result['lines'][0]['words']], ['Hello', 'world'])
        self.assertEqual(result['estimated'], 0)

    def test_fill_words_needs_lines(self):
        code, msgs = run('--fill-words', '--words-json', self.words)
        self.assertEqual(code, 1)
        self.assertEqual(msgs[-1]['message'], '--lines-json is required')

    def test_missing_lyrics_is_a_clean_error(self):
        code, msgs = run('--words-json', self.words)
        self.assertEqual(code, 1)
        self.assertEqual(msgs[-1], {'type': 'error', 'code': 'failed', 'message': '--lyrics is required'})

    def test_missing_model_is_a_clean_error(self):
        code, msgs = run('--lyrics', self.lyrics, '--audio', 'song.flac', '--model-dir', os.path.join(self.tmp.name, 'nope'))
        self.assertEqual(code, 1)
        self.assertEqual(msgs[-1]['code'], 'model_missing')


if __name__ == '__main__':
    unittest.main()
