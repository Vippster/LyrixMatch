"""Tests for matcher.fill_words: word times for lines whose start times are already known."""
import unittest

import _paths  # noqa: F401
from matcher import fill_words


def heard(*items):
    return [{'word': w, 'start': s, 'end': e} for w, s, e in items]


CHORUS = 'Hold me closer tiny dancer'


class FillWordsTests(unittest.TestCase):
    def test_line_times_are_never_changed(self):
        lines = [{'index': 0, 'time': 1.05, 'text': 'one two'}, {'index': 2, 'time': 4.0, 'text': 'three four'}]
        words = heard(('one', 1.2, 1.5), ('two', 1.6, 2.0), ('three', 4.1, 4.4), ('four', 4.5, 5.0))
        out = fill_words(lines, words)
        self.assertEqual([(l['index'], l['time']) for l in out], [(0, 1.05), (2, 4.0)])

    def test_words_are_relative_to_the_line_start(self):
        out = fill_words([{'index': 0, 'time': 10.0, 'text': 'hello there world'}],
                         heard(('hello', 10.0, 10.4), ('there', 10.5, 10.9), ('world', 11.0, 11.5)))
        self.assertEqual(out[0]['words'], [{'w': 'hello', 't': 0.0, 'e': 0.4},
                                           {'w': 'there', 't': 0.5, 'e': 0.9},
                                           {'w': 'world', 't': 1.0, 'e': 1.5}])
        self.assertFalse(out[0]['estimated'])
        self.assertEqual(out[0]['wordConfidence'], 1.0)

    def test_display_words_keep_their_punctuation(self):
        out = fill_words([{'index': 0, 'time': 0.0, 'text': 'Oh, baby!'}], heard(('oh', 0.0, 0.3), ('baby', 0.4, 0.9)))
        self.assertEqual([w['w'] for w in out[0]['words']], ['Oh,', 'baby!'])

    def test_repeated_chorus_uses_each_lines_own_slot(self):
        lines = [{'index': 0, 'time': 10.0, 'text': CHORUS}, {'index': 5, 'time': 30.0, 'text': CHORUS}]
        words = []
        for start in (10.0, 30.0):
            words += heard(*[(w, start + i * 0.5, start + i * 0.5 + 0.4) for i, w in enumerate(CHORUS.split())])
        for line in fill_words(lines, words):
            self.assertEqual(line['words'][0]['t'], 0.0)
            self.assertEqual(line['words'][-1]['t'], 2.0)

    def test_a_word_heard_just_before_the_stamp_starts_at_the_stamp(self):
        out = fill_words([{'index': 0, 'time': 5.0, 'text': 'early bird'}], heard(('early', 4.8, 5.2), ('bird', 5.3, 5.8)))
        self.assertEqual(out[0]['words'][0]['t'], 0.0)

    def test_unheard_line_is_spread_evenly_and_marked_estimated(self):
        lines = [{'index': 0, 'time': 0.0, 'text': 'nobody heard these four'}, {'index': 1, 'time': 2.0, 'text': 'next'}]
        out = fill_words(lines, heard(('next', 2.0, 2.4)))
        first = out[0]
        self.assertTrue(first['estimated'])
        self.assertEqual(first['wordConfidence'], 0.0)
        self.assertEqual([w['t'] for w in first['words']], [0.0, 0.45, 0.9, 1.35])

    def test_words_never_run_into_the_next_line(self):
        lines = [{'index': 0, 'time': 0.0, 'text': 'a long line with many words in it'},
                 {'index': 1, 'time': 1.0, 'text': 'next'}]
        out = fill_words(lines, [])
        for w in out[0]['words']:
            self.assertLessEqual(w['e'], 1.0)

    def test_last_line_stays_inside_the_song(self):
        out = fill_words([{'index': 0, 'time': 59.0, 'text': 'the very last words'}], [], duration=60.0)
        self.assertLessEqual(max(w['e'] for w in out[0]['words']), 1.0)

    def test_partly_heard_line_fills_the_gaps(self):
        out = fill_words([{'index': 0, 'time': 0.0, 'text': 'one two three four'}],
                         heard(('one', 0.0, 0.3), ('three', 1.0, 1.3), ('four', 1.5, 1.8)))
        words = out[0]['words']
        self.assertFalse(out[0]['estimated'])
        self.assertEqual(out[0]['wordConfidence'], 0.75)
        self.assertTrue(words[0]['t'] < words[1]['t'] < words[2]['t'])

    def test_lines_without_words_are_skipped(self):
        out = fill_words([{'index': 0, 'time': 0.0, 'text': '♪'}, {'index': 1, 'time': None, 'text': 'untimed'}], [])
        self.assertEqual(out, [])


if __name__ == '__main__':
    unittest.main()
