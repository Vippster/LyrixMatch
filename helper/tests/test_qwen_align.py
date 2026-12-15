"""Tests for the Qwen3-ForcedAligner path, with a stand-in model (the real one is 1+ GB and needs torch)."""
import types
import unittest

import numpy as np

import _paths  # noqa: F401
import align
import qwen_align
from matcher import fill_slots, fill_words

RATE = qwen_align.RATE


class Item:
    def __init__(self, text, s, e):
        self.text, self.start_time, self.end_time = text, s, e


class FakeAligner:
    """Pretends every word lasts 0.4 s with 0.1 s gaps, starting 0.5 s into the clip
    (i.e. 0.2 s after the line's stamp, because clips start PAD_BEFORE = 0.3 s early)."""
    def __init__(self, fail_texts=(), fail_batches=False, millis=False):
        self.calls, self.fail_texts, self.fail_batches, self.millis = [], set(fail_texts), fail_batches, millis

    def align(self, audio, text, language):
        self.calls.append((len(audio), list(language)))
        if self.fail_batches and len(audio) > 1:
            raise RuntimeError('out of memory')
        out = []
        for (clip, sr), t in zip(audio, text):
            assert sr == RATE
            if t in self.fail_texts:
                raise RuntimeError('cannot align this one')
            items, pos = [], 0.5
            for w in t.replace(',', '').split():
                s, e = pos, pos + 0.4
                items.append(Item(w, s * 1000 if self.millis else s, e * 1000 if self.millis else e))
                pos += 0.5
            out.append(items)
        return out


SONG = np.zeros(RATE * 60, dtype=np.float32)
LINES = [{'index': 0, 'time': 10.0, 'text': 'Hold me closer, tiny dancer'},
         {'index': 2, 'time': 15.0, 'text': 'Count the headlights on the highway'},
         {'index': 4, 'time': 30.0, 'text': 'Lay me down in sheets of linen'}]


class LanguageTests(unittest.TestCase):
    def test_codes_and_names(self):
        self.assertEqual(qwen_align.language_name('en'), 'English')
        self.assertEqual(qwen_align.language_name('JA'), 'Japanese')
        self.assertEqual(qwen_align.language_name('spanish'), 'Spanish')

    def test_unknown_or_missing_is_english(self):
        self.assertEqual(qwen_align.language_name(None), 'English')
        self.assertEqual(qwen_align.language_name('xx'), 'English')


class ClipTests(unittest.TestCase):
    def test_clip_covers_the_slot_with_padding(self):
        clip, start = qwen_align.clip_for_slot(SONG, 10.0, 15.0)
        self.assertAlmostEqual(start, 9.7)
        self.assertAlmostEqual(len(clip) / RATE, 5.5)

    def test_long_slot_is_capped(self):
        clip, _ = qwen_align.clip_for_slot(SONG, 0.0, 59.0)
        self.assertLessEqual(len(clip) / RATE, qwen_align.MAX_SLOT)

    def test_offset_when_only_part_of_the_song_was_decoded(self):
        part = np.zeros(RATE * 10, dtype=np.float32)   # covers song seconds 100..110
        clip, start = qwen_align.clip_for_slot(part, 102.0, 104.0, offset=100.0)
        self.assertAlmostEqual(start, 101.7)
        self.assertAlmostEqual(len(clip) / RATE, 2.5)


class AlignSlotsTests(unittest.TestCase):
    def test_words_come_back_in_song_seconds(self):
        per_line, failures = qwen_align.align_slots(FakeAligner(), fill_slots(LINES, 60.0), SONG)
        self.assertEqual(failures, 0)
        self.assertEqual(sorted(per_line), [0, 2, 4])
        first = per_line[0][0]
        self.assertEqual(first['word'], 'Hold')
        self.assertAlmostEqual(first['start'], 10.2)
        self.assertAlmostEqual(first['end'], 10.6)

    def test_milliseconds_are_converted(self):
        per_line, _ = qwen_align.align_slots(FakeAligner(millis=True), fill_slots(LINES, 60.0), SONG)
        self.assertAlmostEqual(per_line[0][0]['start'], 10.2)

    def test_lines_are_sent_in_batches_with_the_language(self):
        model = FakeAligner()
        qwen_align.align_slots(model, fill_slots(LINES, 60.0), SONG, language='English', batch=2)
        self.assertEqual(model.calls, [(2, ['English', 'English']), (1, ['English'])])

    def test_a_failing_batch_is_retried_line_by_line(self):
        per_line, failures = qwen_align.align_slots(FakeAligner(fail_batches=True), fill_slots(LINES, 60.0), SONG)
        self.assertEqual(failures, 0)
        self.assertEqual(sorted(per_line), [0, 2, 4])

    def test_one_bad_line_does_not_sink_the_rest(self):
        bad = LINES[1]['text']
        per_line, failures = qwen_align.align_slots(FakeAligner(fail_texts={bad}), fill_slots(LINES, 60.0), SONG)
        self.assertEqual(failures, 1)
        self.assertEqual(sorted(per_line), [0, 4])

    def test_progress_is_reported(self):
        seen = []
        qwen_align.align_slots(FakeAligner(), fill_slots(LINES, 60.0), SONG, progress=seen.append, batch=1)
        self.assertEqual(seen, [33, 66, 99])


class FillWithAlignerTests(unittest.TestCase):
    def test_aligned_words_keep_display_punctuation_and_line_times(self):
        per_line, _ = qwen_align.align_slots(FakeAligner(), fill_slots(LINES, 60.0), SONG)
        out = fill_words(LINES, [], 60.0, per_line=per_line)
        self.assertEqual([(l['index'], l['time']) for l in out], [(0, 10.0), (2, 15.0), (4, 30.0)])
        first = out[0]
        self.assertFalse(first['estimated'])
        self.assertEqual([w['w'] for w in first['words']], ['Hold', 'me', 'closer,', 'tiny', 'dancer'])
        self.assertEqual(first['words'][0], {'w': 'Hold', 't': 0.2, 'e': 0.6})

    def test_line_the_aligner_could_not_do_is_estimated(self):
        per_line, _ = qwen_align.align_slots(FakeAligner(fail_texts={LINES[1]['text']}), fill_slots(LINES, 60.0), SONG)
        out = {l['index']: l for l in fill_words(LINES, [], 60.0, per_line=per_line)}
        self.assertTrue(out[2]['estimated'])
        self.assertFalse(out[0]['estimated'])


class SyllablePassTests(unittest.TestCase):
    LINE = [{'index': 0, 'time': 10.0, 'text': 'Love today'}]

    def pass_one(self, lines, model):
        slots = fill_slots(lines, 60.0)
        per_line, _ = qwen_align.align_slots(model, slots, SONG)
        return slots, fill_words(lines, [], 60.0, per_line=per_line)

    def test_word_keeps_its_span_and_gets_syllables_inside(self):
        model = FakeAligner()
        slots, result = self.pass_one(self.LINE, model)
        love, today = result[0]['words']
        self.assertEqual((today['t'], today['e']), (0.7, 1.1))
        n = qwen_align.add_syllables(model, result, slots, SONG, cmu=None)
        self.assertEqual(n, 1)
        self.assertNotIn('parts', love)                       # one syllable: left alone
        parts = today['parts']
        self.assertEqual([p['x'] for p in parts], ['to', 'day'])
        self.assertEqual((parts[0]['t'], parts[-1]['e']), (0.7, 1.1))   # pass 1 span kept
        # the fake puts "day" after the word's pass-1 end, so the boundary is scaled inside: 0.7 + 0.4 * 5/9
        self.assertEqual(parts[0]['e'], 0.92)
        self.assertEqual(parts[1]['t'], 0.92)
        self.assertEqual(today['syl'], parts)

    def test_punctuation_stays_on_the_display_syllables(self):
        model = FakeAligner()
        lines = [{'index': 0, 'time': 10.0, 'text': '"Beautiful!"'}]
        slots, result = self.pass_one(lines, model)
        self.assertEqual(qwen_align.add_syllables(model, result, slots, SONG, cmu=None), 1)
        parts = result[0]['words'][0]['parts']
        self.assertEqual([p['x'] for p in parts], ['"Beau', 'ti', 'ful!"'])

    def test_word_placed_elsewhere_by_the_syllable_pass_is_left_alone(self):
        # the stand-in spaces every piece 0.5 s apart, so in pass 2 "today" lands well after
        # where pass 1 put it - that word must keep its plain word timing
        model = FakeAligner()
        slots, result = self.pass_one([{'index': 0, 'time': 10.0, 'text': 'Beautiful, today!'}], model)
        qwen_align.add_syllables(model, result, slots, SONG, cmu=None)
        beautiful, today = result[0]['words']
        self.assertEqual(''.join(p['x'] for p in beautiful['parts']), 'Beautiful,')
        self.assertNotIn('parts', today)

    def test_lines_without_long_words_are_not_sent(self):
        model = FakeAligner()
        slots, result = self.pass_one([{'index': 0, 'time': 10.0, 'text': 'Hold me now'}], model)
        calls = len(model.calls)
        self.assertEqual(qwen_align.add_syllables(model, result, slots, SONG, cmu=None), 0)
        self.assertEqual(len(model.calls), calls)

    def test_estimated_lines_are_left_alone(self):
        model = FakeAligner()
        slots, result = self.pass_one(self.LINE, model)
        result[0]['estimated'] = True
        self.assertEqual(qwen_align.add_syllables(model, result, slots, SONG, cmu=None), 0)

    def test_failed_syllable_alignment_keeps_the_words(self):
        slots, result = self.pass_one(self.LINE, FakeAligner())
        before = [dict(w) for w in result[0]['words']]
        self.assertEqual(qwen_align.add_syllables(FakeAligner(fail_texts={'Love to day'}), result, slots, SONG, cmu=None), 0)
        self.assertEqual(result[0]['words'], before)


class BoundaryTests(unittest.TestCase):
    def test_inside_the_word_used_as_is(self):
        self.assertEqual(qwen_align._boundaries(10.0, 11.0, [(10.0, 10.3), (10.4, 11.0)]), [10.4])

    def test_shifted_word_is_scaled_into_the_span(self):
        # boundary at 11.2 is past the word's end (11.0): keep its proportion (1.2 of 2.0 s) inside 10.0-11.0
        self.assertEqual(qwen_align._boundaries(10.0, 11.0, [(10.0, 10.5), (11.2, 12.0)]), [10.6])

    def test_word_somewhere_else_is_rejected(self):
        self.assertIsNone(qwen_align._boundaries(10.0, 11.0, [(20.0, 20.3), (20.4, 21.0)]))

    def test_out_of_order_is_rejected(self):
        self.assertIsNone(qwen_align._boundaries(10.0, 11.0, [(10.6, 10.8), (10.2, 10.5)]))

    def test_boundaries_keep_the_last_syllable_inside_the_word(self):
        # "fum·b·ling": the aligner left "ling" no time, so its marker sat on the word's end
        inner = qwen_align._boundaries(1.9, 2.99, [(1.9, 2.4), (2.44, 2.99), (2.99, 2.99)])
        edges = [1.9] + inner + [2.99]
        for a, b in zip(edges, edges[1:]):
            self.assertGreaterEqual(round(b - a, 6), round(0.5 * 1.09 / 3, 6))


class StubbedHelper(unittest.TestCase):
    """Audio decoding, the model loader and the helper's output stubbed out."""
    def setUp(self):
        self.saved = (align.emit, align.decode_audio_fallback, align.torch_cuda, qwen_align.load_aligner, align.WINDOW, align.log)
        self.msgs = []
        align.emit = self.msgs.append
        align.log = lambda msg: None
        align.decode_audio_fallback = lambda path, rate=16000, channels=1: SONG
        align.WINDOW = None
        self.dir = _paths.HELPER_DIR   # any existing folder stands in for the model folder

    def tearDown(self):
        align.emit, align.decode_audio_fallback, align.torch_cuda, qwen_align.load_aligner, align.WINDOW, align.log = self.saved

    def args(self, **kw):
        a = dict(aligner='qwen3', aligner_dir=self.dir, audio='song.flac', separate=False, language='en', words_json=None, syllables=False)
        a.update(kw)
        return types.SimpleNamespace(**a)


class HelperModeTests(StubbedHelper):
    """align.fill_words_qwen (the --fill-words job)."""
    def test_result_keeps_line_times_and_reports_the_aligner(self):
        align.torch_cuda = lambda: False
        qwen_align.load_aligner = lambda d, device: FakeAligner()
        align.fill_words_qwen(self.args(), LINES)
        result = self.msgs[-1]
        self.assertEqual(result['type'], 'result')
        self.assertEqual(result['aligner'], 'qwen3')
        self.assertEqual([l['time'] for l in result['lines']], [10.0, 15.0, 30.0])
        self.assertEqual(result['estimated'], 0)
        self.assertEqual(result['device']['align'], 'cpu')

    def test_graphics_card_failure_falls_back_to_cpu(self):
        align.torch_cuda = lambda: True
        def loader(d, device):
            if device == 'cuda':
                raise RuntimeError('CUDA out of memory')
            return FakeAligner()
        qwen_align.load_aligner = loader
        align.fill_words_qwen(self.args(), LINES)
        self.assertTrue(any('graphics card failed' in m.get('note', '') for m in self.msgs))
        self.assertEqual(self.msgs[-1]['device']['align'], 'cpu')

    def test_syllable_pass_adds_syllables(self):
        align.torch_cuda = lambda: False
        qwen_align.load_aligner = lambda d, device: FakeAligner()
        align.fill_words_qwen(self.args(syllables=True), [{'index': 0, 'time': 10.0, 'text': 'Love today'}])
        result = self.msgs[-1]
        self.assertEqual(result['syllableWords'], 1)
        today = result['lines'][0]['words'][1]
        self.assertEqual([p['x'] for p in today['parts']], ['to', 'day'])

    def test_missing_model_folder_is_a_clean_error(self):
        with self.assertRaises(SystemExit):
            align.fill_words_qwen(self.args(aligner_dir='Z:/nope'), LINES)
        self.assertEqual(self.msgs[-1]['code'], 'model_missing')

    def test_total_failure_is_a_clean_error(self):
        align.torch_cuda = lambda: False
        qwen_align.load_aligner = lambda d, device: FakeAligner(fail_texts={l['text'] for l in LINES})
        with self.assertRaises(SystemExit):
            align.fill_words_qwen(self.args(), LINES)
        self.assertEqual(self.msgs[-1]['code'], 'align_failed')


class ThenWordsTests(StubbedHelper):
    """Lines + words in one run: align.then_words takes the lines Whisper just timed."""
    LYRICS = ['Hold me closer, tiny dancer', '', 'Count the headlights on the highway', '[Chorus]', 'Lay me down in sheets of linen']
    TIMED = [{'index': 4, 'time': 30.0, 'confidence': 1.0}, {'index': 0, 'time': 10.0, 'confidence': 1.0},
             {'index': 2, 'time': 15.0, 'confidence': 0.5}]

    def setUp(self):
        super().setUp()
        self.saved_vocals = align.VOCAL_SAMPLES
        align.torch_cuda = lambda: False
        qwen_align.load_aligner = lambda d, device: FakeAligner()

    def tearDown(self):
        align.VOCAL_SAMPLES = self.saved_vocals
        super().tearDown()

    def test_reuses_the_vocals_already_in_memory(self):
        align.VOCAL_SAMPLES = SONG
        def no_decoding(*a, **k):
            raise AssertionError('the song was decoded again')
        align.decode_audio_fallback = no_decoding
        words, err = align.then_words(self.args(), self.LYRICS, self.TIMED)
        self.assertIsNone(err)
        self.assertEqual([(l['index'], l['time']) for l in words['lines']], [(0, 10.0), (2, 15.0), (4, 30.0)])
        self.assertEqual(words['aligner'], 'qwen3')
        self.assertTrue(all(l['words'] for l in words['lines']))

    def test_decodes_the_song_when_vocals_were_not_isolated(self):
        align.VOCAL_SAMPLES = None
        words, err = align.then_words(self.args(), self.LYRICS, self.TIMED)
        self.assertIsNone(err)
        self.assertEqual(len(words['lines']), 3)

    def test_section_labels_and_blank_lines_are_never_sent(self):
        align.VOCAL_SAMPLES = SONG
        timed = self.TIMED + [{'index': 1, 'time': 12.0, 'confidence': 0.0}]
        words, err = align.then_words(self.args(), self.LYRICS, timed)
        self.assertNotIn(1, [l['index'] for l in words['lines']])

    def test_word_pass_failure_keeps_the_line_result(self):
        align.VOCAL_SAMPLES = SONG
        qwen_align.load_aligner = lambda d, device: FakeAligner(fail_texts={t for t in self.LYRICS if t})
        words, err = align.then_words(self.args(), self.LYRICS, self.TIMED)   # must not exit
        self.assertIsNone(words)
        self.assertIn('failed', err)

    def test_missing_aligner_is_reported_not_fatal(self):
        words, err = align.then_words(self.args(aligner_dir='Z:/nope'), self.LYRICS, self.TIMED)
        self.assertIsNone(words)
        self.assertIn('not found', err)


if __name__ == '__main__':
    unittest.main()
