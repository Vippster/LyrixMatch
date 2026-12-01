"""Tests for syllables.py: splitting lyric words into syllables, keeping their display spelling."""
import unittest

import _paths  # noqa: F401
import syllables as sy

CMU = {  # real cmudict.dict() entries
    'today': [['T', 'AH0', 'D', 'EY1']], 'beautiful': [['B', 'Y', 'UW1', 'T', 'AH0', 'F', 'AH0', 'L']],
    'singing': [['S', 'IH1', 'NG', 'IH0', 'NG']], 'little': [['L', 'IH1', 'T', 'AH0', 'L']],
    'butterfly': [['B', 'AH1', 'T', 'ER0', 'F', 'L', 'AY2']], 'hello': [['HH', 'AH0', 'L', 'OW1']],
    'love': [['L', 'AH1', 'V']], 'remember': [['R', 'IH0', 'M', 'EH1', 'M', 'B', 'ER0']],
    'together': [['T', 'AH0', 'G', 'EH1', 'DH', 'ER0']], 'yeah': [['Y', 'AE1']], 'night': [['N', 'AY1', 'T']],
}


def split(word, cmu=CMU):
    return sy.split_word(word, cmu)


class SplitWordTests(unittest.TestCase):
    def test_two_syllables(self):
        self.assertEqual(split('today'), ['to', 'day'])

    def test_three_syllables(self):
        self.assertEqual(split('beautiful'), ['beau', 'ti', 'ful'])
        self.assertEqual(split('remember'), ['re', 'mem', 'ber'])
        self.assertEqual(split('together'), ['to', 'ge', 'ther'])

    def test_ng_never_starts_a_syllable(self):
        self.assertEqual(split('singing'), ['sing', 'ing'])

    def test_legal_onset_goes_to_the_next_syllable(self):
        self.assertEqual(split('butterfly'), ['but', 'ter', 'fly'])

    def test_double_letters_split_between_them(self):
        self.assertEqual(split('little'), ['lit', 'tle'])
        self.assertEqual(split('hello'), ['hel', 'lo'])

    def test_one_syllable_words_stay_whole(self):
        for w in ('love', 'yeah', 'night', 'I', 'a'):
            self.assertEqual(split(w), [w])

    def test_display_spelling_capitals_and_punctuation_are_kept(self):
        self.assertEqual(split('Today,'), ['To', 'day,'])
        self.assertEqual(split('"Beautiful!"'), ['"Beau', 'ti', 'ful!"'])
        for w in ('Today,', '"Beautiful!"', "singin'", 'Hello?!'):
            self.assertEqual(''.join(split(w)), w)

    def test_lyric_spellings_use_the_dictionary_word(self):
        self.assertEqual(split("singin'"), ['sing', "in'"])
        parts = split('todaaay')             # stretched spelling: found as "today"
        self.assertEqual(len(parts), 2)
        self.assertEqual(''.join(parts), 'todaaay')


class RuleSplitTests(unittest.TestCase):
    """Words the dictionary does not know."""
    def test_rules(self):
        cases = {'window': ['win', 'dow'], 'baby': ['ba', 'by'], 'little': ['lit', 'tle'], 'mother': ['mo', 'ther'],
                 'singing': ['sing', 'ing'], 'make': ['make']}
        for word, want in cases.items():
            got = [word[a:b] for a, b in sy.rule_split(word)]
            self.assertEqual(got, want, word)

    def test_without_dictionary_split_word_still_works(self):
        self.assertEqual(sy.split_word('window', None), ['win', 'dow'])
        self.assertEqual(''.join(sy.split_word('Zorbulate!', None)), 'Zorbulate!')


if __name__ == '__main__':
    unittest.main()
