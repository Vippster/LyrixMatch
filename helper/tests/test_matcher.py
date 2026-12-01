"""Tests for matcher.py: lyric <-> heard-word alignment and line splitting (stdlib only)."""
import unittest

import _paths  # noqa: F401
from matcher import (align_lines, align_words, hallucination_kind, normalize_token,
                     split_into_lines, tokenize)


def heard(*items):
    """('word', start, end) tuples -> the word dicts the speech model produces."""
    return [{'word': w, 'start': s, 'end': e} for w, s, e in items]


class TokenizeTests(unittest.TestCase):
    def test_lowercases_and_keeps_apostrophes(self):
        self.assertEqual(tokenize("Don't STOP me now"), ["don't", 'stop', 'me', 'now'])

    def test_curly_apostrophe_is_the_same_as_straight(self):
        self.assertEqual(tokenize('Don’t'), tokenize("Don't"))

    def test_accents_are_removed(self):
        self.assertEqual(normalize_token('Café'), 'cafe')

    def test_punctuation_is_dropped(self):
        self.assertEqual(tokenize('Hey, you! (oh-oh)'), ['hey', 'you', 'oh', 'oh'])


class AlignWordsTests(unittest.TestCase):
    def test_identical_sequences_pair_one_to_one(self):
        toks = ['one', 'two', 'three']
        self.assertEqual(align_words(toks, toks), {0: 0, 1: 1, 2: 2})

    def test_extra_heard_word_is_skipped(self):
        self.assertEqual(align_words(['one', 'two'], ['one', 'yeah', 'two']), {0: 0, 1: 2})

    def test_close_spelling_still_matches(self):
        self.assertEqual(align_words(['tonight'], ['tonite']), {0: 0})

    def test_empty_inputs(self):
        self.assertEqual(align_words([], ['a']), {})
        self.assertEqual(align_words(['a'], []), {})


class AlignLinesTests(unittest.TestCase):
    LYRICS = ['Hello darkness my old friend', '', "I've come to talk with you again"]
    WORDS = heard(('Hello', 1.0, 1.4), ('darkness', 1.5, 2.0), ('my', 2.1, 2.2), ('old', 2.3, 2.5),
                  ('friend', 2.6, 3.0), ("I've", 4.0, 4.2), ('come', 4.3, 4.5), ('to', 4.6, 4.7),
                  ('talk', 4.8, 5.0), ('with', 5.1, 5.2), ('you', 5.3, 5.4), ('again', 5.5, 6.0))

    def test_each_line_starts_at_its_first_word(self):
        out = align_lines(self.LYRICS, self.WORDS)
        self.assertEqual([(r['index'], r['time']) for r in out], [(0, 1.0), (2, 4.0)])

    def test_blank_lines_get_no_time(self):
        out = align_lines(self.LYRICS, self.WORDS)
        self.assertNotIn(1, [r['index'] for r in out])

    def test_fully_heard_lines_have_full_confidence(self):
        for r in align_lines(self.LYRICS, self.WORDS):
            self.assertEqual(r['confidence'], 1.0)
            self.assertFalse(r['interpolated'])

    def test_word_times_are_relative_to_the_line(self):
        out = align_lines(self.LYRICS, self.WORDS)
        first = out[0]['words']
        self.assertEqual([w['w'] for w in first], ['Hello', 'darkness', 'my', 'old', 'friend'])
        self.assertEqual(first[0]['t'], 0.0)
        self.assertEqual(first[1]['t'], 0.5)
        self.assertEqual(first[-1]['e'], 2.0)

    def test_unheard_line_is_interpolated_between_neighbours(self):
        lyrics = ['one two three', 'never heard at all', 'four five six']
        words = heard(('one', 1.0, 1.2), ('two', 1.3, 1.5), ('three', 1.6, 2.0),
                      ('four', 9.0, 9.2), ('five', 9.3, 9.5), ('six', 9.6, 10.0))
        out = {r['index']: r for r in align_lines(lyrics, words)}
        self.assertTrue(out[1]['interpolated'])
        self.assertEqual(out[1]['confidence'], 0.0)
        self.assertTrue(1.0 < out[1]['time'] < 9.0)
        self.assertNotIn('words', out[1])

    def test_lines_after_the_last_match_stay_inside_the_song(self):
        lyrics = ['one two', 'nothing here', 'nor here']
        out = align_lines(lyrics, heard(('one', 50.0, 50.2), ('two', 50.3, 50.5)), duration=51.0)
        for r in out:
            self.assertLessEqual(r['time'], 51.0)

    def test_times_never_go_backwards(self):
        lyrics = ['alpha beta', 'gamma delta', 'alpha beta']
        words = heard(('alpha', 5.0, 5.2), ('beta', 5.3, 5.5), ('gamma', 2.0, 2.2), ('delta', 2.3, 2.5),
                      ('alpha', 8.0, 8.2), ('beta', 8.3, 8.5))
        times = [r['time'] for r in align_lines(lyrics, words)]
        self.assertEqual(times, sorted(times))

    def test_no_heard_words_gives_no_times(self):
        self.assertEqual(align_lines(['a line'], []), [])


class HallucinationTests(unittest.TestCase):
    def test_caption_credits_are_invented(self):
        self.assertEqual(hallucination_kind('Subtitles by the Amara.org community'), 'credit')
        self.assertEqual(hallucination_kind('Thanks for watching!'), 'credit')

    def test_empty_text_is_invented(self):
        self.assertEqual(hallucination_kind('  !!  '), 'credit')

    @unittest.expectedFailure
    def test_dots_only_is_invented(self):
        # Known gap (found during recovery): full stops survive the clean-up, so a segment
        # that is only "..." is not caught here. To be fixed in Phase 1.
        self.assertEqual(hallucination_kind('  ...  '), 'credit')

    def test_bare_thank_you_is_filler(self):
        self.assertEqual(hallucination_kind('Thank you.'), 'filler')

    def test_real_lyrics_pass(self):
        self.assertIsNone(hallucination_kind('Thank you for loving me'))


class SplitIntoLinesTests(unittest.TestCase):
    def test_a_pause_starts_a_new_line(self):
        words = heard((' first', 0.0, 0.4), (' line', 0.5, 0.9), (' second', 3.0, 3.4), (' line', 3.5, 4.0))
        out = split_into_lines(words)
        self.assertEqual([l['text'] for l in out], ['first line', 'second line'])
        self.assertEqual([l['time'] for l in out], [0.0, 3.0])

    def test_full_stop_starts_a_new_line(self):
        words = heard((' Go', 0.0, 0.2), (' home.', 0.3, 0.5), (' Stay', 0.6, 0.8), (' here', 0.9, 1.0))
        self.assertEqual([l['text'] for l in split_into_lines(words)], ['Go home', 'Stay here'])

    def test_capital_letter_mid_line_starts_a_new_line(self):
        words = heard((' we', 0.0, 0.1), (' run', 0.2, 0.3), (' Never', 0.4, 0.5), (' stop', 0.6, 0.7))
        self.assertEqual(len(split_into_lines(words)), 2)
        self.assertEqual(len(split_into_lines(words, capital_breaks=False)), 1)

    def test_I_does_not_start_a_new_line(self):
        words = heard((' and', 0.0, 0.1), (' then', 0.2, 0.3), (' I', 0.4, 0.5), (' ran', 0.6, 0.7))
        self.assertEqual(len(split_into_lines(words)), 1)

    def test_max_words_per_line(self):
        words = heard(*[(' la', i * 0.2, i * 0.2 + 0.1) for i in range(12)])
        self.assertEqual([len(l['words']) for l in split_into_lines(words, max_words=5)], [5, 5, 2])

    def test_whisper_loops_get_low_confidence(self):
        words = []
        for i in range(5):
            words += heard((' oh', i * 2.0, i * 2.0 + 0.3), (' yeah', i * 2.0 + 0.4, i * 2.0 + 0.7))
        for line in split_into_lines(words):
            self.assertLessEqual(line['confidence'], 0.3)

    def test_trailing_punctuation_removed_from_text_and_last_word(self):
        out = split_into_lines(heard((' hello', 0.0, 0.2), (' there!', 0.3, 0.5)))
        self.assertEqual(out[0]['text'], 'hello there')
        self.assertEqual(out[0]['words'][-1]['w'], 'there')


if __name__ == '__main__':
    unittest.main()
