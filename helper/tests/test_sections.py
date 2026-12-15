"""Section-by-section word alignment (joint Viterbi decode with a catch-all) and the silence guard."""
import unittest

import numpy as np

import _paths  # noqa: F401
import onsets
import qwen_align
from matcher import fill_slots, fill_words

RATE = qwen_align.RATE
SEG = qwen_align.SEGMENT


def peaked(n_classes, at, width=0.0):
    """A log-probability row with all its mass on class `at` (and some on its neighbours)."""
    p = np.full(n_classes, 1e-9)
    p[at] = 1.0
    if width:
        for d in (-1, 1):
            if 0 <= at + d < n_classes:
                p[at + d] = width
    p /= p.sum()
    return np.log(p)


class ViterbiTests(unittest.TestCase):
    def test_follows_clear_peaks(self):
        lp = np.stack([peaked(50, c) for c in (3, 7, 9, 20)])
        self.assertEqual(qwen_align.viterbi(lp), [3, 7, 9, 20])

    def test_never_goes_backwards(self):
        # Row 2 alone prefers class 2, which would go back in time; the decode keeps order.
        lp = np.stack([peaked(30, 5), peaked(30, 10), peaked(30, 2, 0.3), peaked(30, 15)])
        out = qwen_align.viterbi(lp, catch_all=1e9)
        self.assertEqual(out, sorted(out))
        self.assertEqual(out[0], 5)
        self.assertEqual(out[3], 15)

    def test_catch_all_leaves_an_out_of_order_row_undecided(self):
        lp = np.stack([peaked(30, 5), peaked(30, 10), peaked(30, 2), peaked(30, 15)])
        out = qwen_align.viterbi(lp, catch_all=2.0)
        self.assertEqual(out, [5, 10, None, 15])

    def test_equal_times_are_allowed(self):
        lp = np.stack([peaked(10, 4), peaked(10, 4)])
        self.assertEqual(qwen_align.viterbi(lp), [4, 4])

    def test_smooth_counts_neighbours(self):
        lp = np.log(np.array([[0.1, 0.4, 0.4, 0.1]]))
        np.testing.assert_allclose(np.exp(qwen_align.smooth(lp)), [[0.3, 0.65, 0.65, 0.3]], atol=1e-9)

    def test_smooth_keeps_a_sharp_peak_in_place(self):
        lp = np.stack([peaked(30, 5), peaked(30, 12)])
        self.assertEqual(qwen_align.viterbi(qwen_align.smooth(lp)), [5, 12])

    def test_spread_peak_is_not_undecided(self):
        # 0.12 each in three neighbouring classes: no single class beats the catch-all (e^-2 = 0.135),
        # but "about here" (0.12 + half of 0.12 twice = 0.24) clearly does.
        p = np.full((1, 40), 0.64 / 37)
        p[0, 7:10] = 0.12
        self.assertEqual(qwen_align.viterbi(np.log(p), catch_all=2.0), [None])
        self.assertEqual(qwen_align.viterbi(qwen_align.smooth(np.log(p)), catch_all=2.0), [8])

    def test_empty(self):
        self.assertEqual(qwen_align.viterbi(np.zeros((0, 5))), [])

    def test_fill_undecided(self):
        times, n = qwen_align._fill_undecided([None, 4, None, None, 10, None])
        self.assertEqual(n, 4)
        self.assertEqual(times, [4.0, 4.0, 6.0, 8.0, 10.0, 10.0])
        self.assertEqual(qwen_align._fill_undecided([None, None]), (None, 2))


def slot(i, t0, t1, text='la la'):
    return ({'index': i, 'time': t0, 'text': text}, t0, t1)


class SectionTests(unittest.TestCase):
    def test_gap_starts_a_new_section(self):
        slots = [slot(0, 10, 13), slot(1, 13, 16), slot(2, 30, 33), slot(3, 33, 40)]
        groups = qwen_align.sections_of(slots)
        self.assertEqual([[s[0]['index'] for s in g] for g in groups], [[0, 1], [2, 3]])

    def test_long_section_splits_at_its_largest_gap(self):
        times = [0, 6, 12, 18, 24, 31, 37, 43, 49, 55, 61, 67, 73, 79, 85, 91, 97]
        slots = [slot(i, t, t + 6) for i, t in enumerate(times)]
        groups = qwen_align.sections_of(slots, max_len=60)
        self.assertGreater(len(groups), 1)
        self.assertEqual(sum(len(g) for g in groups), len(slots))
        for g in groups:
            a, b = qwen_align.section_span(g)
            self.assertTrue(len(g) == 1 or b - a <= 60)
        self.assertEqual(groups[0][-1][0]['index'], 4)   # 24 -> 31 is the largest gap

    def test_span_pads_both_sides(self):
        a, b = qwen_align.section_span([slot(0, 10, 12), slot(1, 12, 30)])
        self.assertAlmostEqual(a, 10 - qwen_align.SECTION_BEFORE)
        self.assertAlmostEqual(b, 12 + qwen_align.LAST_LINE + qwen_align.SECTION_AFTER)


class FakeSectionAligner:
    """Puts word k of a clip at 1.0 + 0.5 k seconds into it, 0.4 s long (as clean peaks)."""
    def __init__(self, fail_when=None):
        self.calls = []
        self.fail_when = fail_when

    def timestamp_logprobs(self, clip, words, language):
        self.calls.append(list(words))
        if self.fail_when and self.fail_when(words):
            raise RuntimeError('out of memory')
        n = int(len(clip) / RATE / SEG) + 1
        rows = []
        for k in range(len(words)):
            s = 1.0 + 0.5 * k
            rows += [peaked(n, min(n - 1, int(round(s / SEG)))), peaked(n, min(n - 1, int(round((s + 0.4) / SEG))))]
        return np.stack(rows)


SONG = np.zeros(RATE * 80, dtype=np.float32)
LINES = [{'index': 0, 'time': 10.0, 'text': 'Hold me closer, tiny dancer'},
         {'index': 1, 'time': 13.0, 'text': 'Count the headlights'},
         {'index': 3, 'time': 40.0, 'text': 'Lay me down'}]


class AlignSectionsTests(unittest.TestCase):
    def test_one_pass_per_section_and_words_go_to_their_lines(self):
        model = FakeSectionAligner()
        slots = fill_slots(LINES, 80.0)
        per_line, failures, stats = qwen_align.align_sections(model, slots, SONG)
        self.assertEqual(failures, 0)
        self.assertEqual(len(model.calls), 2)                    # lines 0+1, then line 3
        self.assertEqual(model.calls[0], ['Hold', 'me', 'closer', 'tiny', 'dancer', 'Count', 'the', 'headlights'])
        self.assertEqual([w['word'] for w in per_line[1]], ['Count', 'the', 'headlights'])
        clip_start = 10.0 - qwen_align.SECTION_BEFORE
        self.assertAlmostEqual(per_line[0][0]['start'], clip_start + round(1.0 / SEG) * SEG, places=2)   # on the 80 ms grid
        self.assertAlmostEqual(per_line[1][0]['start'], clip_start + round(3.5 / SEG) * SEG, places=2)
        self.assertEqual(stats['undecided'], 0)

    def test_a_failing_section_is_retried_line_by_line(self):
        model = FakeSectionAligner(fail_when=lambda words: len(words) > 5)
        per_line, failures, _ = qwen_align.align_sections(model, fill_slots(LINES, 80.0), SONG)
        self.assertEqual(failures, 0)
        self.assertEqual(sorted(per_line), [0, 1, 3])

    def test_a_line_the_model_cannot_place_is_left_out(self):
        class Flat(FakeSectionAligner):
            def timestamp_logprobs(self, clip, words, language):
                n = int(len(clip) / RATE / SEG) + 1
                return np.full((2 * len(words), n), -np.log(n))   # no idea at all
        per_line, failures, stats = qwen_align.align_sections(Flat(), fill_slots(LINES, 80.0), SONG)
        self.assertEqual(per_line, {})
        self.assertEqual(failures, 3)

    def test_prior_keeps_a_line_near_its_stamp(self):
        # Line 1's words are equally likely at its stamp and 6 s later; the slot prior decides.
        class TwoPlaces(FakeSectionAligner):
            def timestamp_logprobs(self, clip, words, language):
                n = int(len(clip) / RATE / SEG) + 1
                rows = []
                for k, w in enumerate(words):
                    for d in (0.0, 0.3):
                        p = np.full(n, 1e-6)
                        p[int((3.0 + 0.5 * k + d) / SEG)] = 1.0
                        if k >= 5:                          # line 1: a second, equally strong place later on
                            p[min(n - 1, int((9.0 + 0.5 * k + d) / SEG))] = 1.0
                        rows.append(np.log(p / p.sum()))
                return np.stack(rows)
        lines = [{'index': 0, 'time': 10.0, 'text': 'Hold me closer, tiny dancer'},
                 {'index': 1, 'time': 13.0, 'text': 'Count the headlights'}]
        per_line, _, _ = qwen_align.align_sections(TwoPlaces(), fill_slots(lines, 80.0), SONG)
        self.assertLess(per_line[1][0]['start'], 15.5)
        free, _, _ = qwen_align.align_sections(TwoPlaces(), fill_slots(lines, 80.0), SONG, prior=False)
        self.assertEqual(sorted(free), [0, 1])

    def test_fill_words_keeps_aligned_words_outside_the_slot(self):
        # The aligner heard line 0's last word after line 1's stamp: it is still line 0's word.
        per_line = {0: [{'word': 'a', 'start': 10.1, 'end': 10.5}, {'word': 'b', 'start': 12.1, 'end': 12.4}],
                    1: [{'word': 'c', 'start': 12.6, 'end': 13.0}]}
        lines = [{'index': 0, 'time': 10.0, 'text': 'a b'}, {'index': 1, 'time': 12.0, 'text': 'c'}]
        res = fill_words(lines, [], 20.0, per_line=per_line)
        self.assertFalse(res[0]['estimated'])
        self.assertEqual([w['w'] for w in res[0]['words']], ['a', 'b'])
        self.assertEqual(res[0]['words'][1]['t'], 2.0)         # clamped to the slot's end, not dropped


def tone(seconds, start, stop, level=0.3):
    t = np.arange(int(seconds * RATE)) / RATE
    x = 1e-5 * np.random.default_rng(0).standard_normal(len(t))
    on = (t >= start) & (t < stop)
    x[on] += level * np.sin(2 * np.pi * 220 * t[on])
    return x.astype(np.float32)


class GuardTests(unittest.TestCase):
    def test_word_in_silence_moves_to_where_singing_starts(self):
        db = onsets.loudness_db(tone(6, 2.0, 4.0))
        self.assertAlmostEqual(onsets.guard_start(db, 1.5, 3.0), 2.0, delta=0.03)

    def test_word_in_singing_stays(self):
        db = onsets.loudness_db(tone(6, 2.0, 4.0))
        self.assertEqual(onsets.guard_start(db, 2.5, 3.0), 2.5)

    def test_never_past_the_cap(self):
        db = onsets.loudness_db(tone(6, 2.0, 4.0))
        self.assertEqual(onsets.guard_start(db, 1.0, 1.5), 1.0)

    def test_line_ends_where_the_voice_drops(self):
        db = onsets.loudness_db(tone(6, 2.0, 3.2))
        self.assertAlmostEqual(onsets.quiet_after(db, 2.5, 5.0), 3.2, delta=0.04)
        self.assertEqual(onsets.quiet_after(db, 2.5, 3.0), 3.0)   # the limit comes first

    def test_guard_words(self):
        samples = tone(10, 2.0, 3.5)
        per_line = {0: [{'word': 'a', 'start': 1.2, 'end': 2.4}, {'word': 'b', 'start': 2.6, 'end': 5.0}]}
        moved, ended = onsets.guard_words(per_line, samples)
        self.assertEqual((moved, ended), (1, 1))
        self.assertAlmostEqual(per_line[0][0]['start'], 2.0, delta=0.03)
        self.assertAlmostEqual(per_line[0][1]['end'], 3.5, delta=0.04)


if __name__ == '__main__':
    unittest.main()


class WidenShortWords(unittest.TestCase):
    """Times are from the line's stamp; each line has its own room (to the next stamp)."""
    def w(self, t, e, word='x'):
        return {'w': word, 't': t, 'e': e}

    def run_line(self, ws, room=10.0, **kw):
        return qwen_align.widen_short_words([{'index': 0, 'words': ws}], {0: room}, **kw)

    def spans(self, ws):
        return [(round(x['t'], 3), round(x['e'], 3)) for x in ws]

    def assert_in_order(self, ws, room=10.0):
        for a, b in zip(ws, ws[1:]):
            self.assertLessEqual(a['e'], b['t'] + 1e-9)
        self.assertGreaterEqual(ws[0]['t'], 0)
        self.assertLessEqual(ws[-1]['e'], room + 1e-9)

    def test_takes_silence_after_first(self):
        ws = [self.w(1.0, 1.08, 'a'), self.w(1.5, 2.0)]
        self.assertEqual(self.run_line(ws, share=0), 1)
        self.assertEqual(self.spans(ws), [(1.0, 1.15), (1.5, 2.0)])

    def test_then_silence_before(self):
        ws = [self.w(0.5, 0.9), self.w(1.0, 1.0, 'a'), self.w(1.0, 1.6)]
        self.run_line(ws, share=0)
        # the 0.1 s of silence before it, then 0.05 s from the longer neighbour after it
        self.assertEqual(self.spans(ws), [(0.5, 0.9), (0.9, 1.05), (1.05, 1.6)])

    def test_borrows_from_the_longer_neighbour(self):
        ws = [self.w(0.0, 0.2), self.w(0.2, 0.28, 'in'), self.w(0.28, 1.0)]
        self.run_line(ws, share=0)
        self.assertEqual(self.spans(ws), [(0.0, 0.2), (0.2, 0.35), (0.35, 1.0)])

    def test_first_word_at_the_stamp_with_no_length(self):
        # the singer came in before the stamp: the first word was clipped to nothing
        ws = [self.w(0.0, 0.0, 'I'), self.w(0.0, 0.6, 'know'), self.w(0.6, 1.2, 'you')]
        self.run_line(ws, share=0)
        self.assertAlmostEqual(ws[0]['e'] - ws[0]['t'], 0.15)
        self.assert_in_order(ws)

    def test_a_squeezed_run_is_spaced_out_inside_the_line(self):
        # the last words all landed on the next line's stamp (room = 4.0)
        ws = [self.w(0.0, 3.0, 'nous'), self.w(4.0, 4.0, 'I'), self.w(4.0, 4.0, 'do'), self.w(4.0, 4.0, 'it')]
        self.run_line(ws, room=4.0, share=0)
        for x in ws:
            self.assertGreaterEqual(round(x['e'] - x['t'], 6), 0.15)
        self.assert_in_order(ws, room=4.0)

    def test_never_leaves_the_line(self):
        ws = [self.w(0.0, 0.3), self.w(0.3, 0.32, 'a')]
        self.run_line(ws, room=0.4, share=0)
        self.assert_in_order(ws, room=0.4)

    def test_slow_lines_give_short_words_more(self):
        # the median syllable is 0.5 s, so "a" gets 0.3 s
        ws = [self.w(0.0, 0.5, 'be'), self.w(0.5, 0.58, 'a'), self.w(0.58, 1.5, 'bell')]
        self.run_line(ws)
        self.assertAlmostEqual(ws[1]['e'] - ws[1]['t'], 0.3)
        self.assert_in_order(ws)

    def test_a_held_last_note_does_not_slow_the_line(self):
        ws = [self.w(0.0, 0.2, 'do'), self.w(0.2, 0.26, 'it'), self.w(0.26, 0.46, 'all'), self.w(0.46, 4.0, 'you')]
        self.run_line(ws)
        self.assertAlmostEqual(ws[1]['e'] - ws[1]['t'], 0.15)
        self.assert_in_order(ws)

    def test_a_word_inside_the_next_one_comes_out(self):
        # "a" was placed inside "bell"
        ws = [self.w(0.0, 0.5, 'were'), self.w(0.9, 0.95, 'a'), self.w(0.6, 1.4, 'bell')]
        self.run_line(ws, share=0)
        self.assert_in_order(ws)
        self.assertGreaterEqual(round(ws[1]['e'] - ws[1]['t'], 6), 0.15)

    def test_long_words_untouched(self):
        ws = [self.w(0.0, 0.5), self.w(0.5, 0.9)]
        self.assertEqual(self.run_line(ws, share=0), 0)
        self.assertEqual(self.spans(ws), [(0.0, 0.5), (0.5, 0.9)])


class ClearOffset(unittest.TestCase):
    def test_every_line_late_is_found(self):
        self.assertEqual(qwen_align.clear_offset([0.9, 1.0, 1.05, 0.95, 1.1, 1.0, 0.98, 1.02, 3.5]), 1.0)

    def test_small_offsets_are_normal_stamp_placement(self):
        self.assertEqual(qwen_align.clear_offset([0.2, 0.25, 0.15, 0.22, 0.3, 0.18, 0.2, 0.21]), 0.0)

    def test_lines_that_disagree_are_not_clear(self):
        self.assertEqual(qwen_align.clear_offset([0.5, -0.4, 1.2, 0.6, -0.2, 0.9, 0.0, 1.5]), 0.0)

    def test_too_few_lines(self):
        self.assertEqual(qwen_align.clear_offset([-1.0, -1.0, -1.0]), 0.0)

    def test_early_stamps_give_a_negative_shift(self):
        self.assertEqual(qwen_align.clear_offset([-0.6] * 7 + [-0.5, 2.0]), -0.6)
