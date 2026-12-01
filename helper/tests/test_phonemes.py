"""Tests for phonemes.py: words to sounds, sounds to letters, syllables, SOFA TextGrid output."""
import unittest

import _paths  # noqa: F401
import phonemes as ph

CMU = {  # a few cmudict.dict() entries (with stress marks, as the real dictionary has them)
    'love': [['L', 'AH1', 'V']], 'today': [['T', 'AH0', 'D', 'EY1']], 'beautiful': [['B', 'Y', 'UW1', 'T', 'AH0', 'F', 'AH0', 'L']],
    'singing': [['S', 'IH1', 'NG', 'IH0', 'NG']], "don't": [['D', 'OW1', 'N', 'T']], 'box': [['B', 'AA1', 'K', 'S']],
    'night': [['N', 'AY1', 'T']], 'yeah': [['Y', 'AE1']],
}


def letters(word, phones):
    return [word[a:b] for a, b in ph.letters_for_phones(word, phones)]


class PronounceTests(unittest.TestCase):
    def test_plain_word_without_stress_marks(self):
        self.assertEqual(ph.pronounce('love', CMU), ('love', ['l', 'ah', 'v']))

    def test_dropped_g(self):
        self.assertEqual(ph.pronounce("singin'", CMU)[0], 'singing')

    def test_stretched_letters(self):
        self.assertEqual(ph.pronounce('loooove', CMU)[0], 'love')
        self.assertEqual(ph.pronounce('yeahhhh', CMU)[0], 'yeah')

    def test_unknown_word(self):
        self.assertIsNone(ph.pronounce('zxqvy', CMU))


class LettersTests(unittest.TestCase):
    def test_love(self):
        self.assertEqual(letters('love', ['l', 'ah', 'v']), ['l', 'o', 've'])

    def test_capitals_and_punctuation_stay_with_the_word(self):
        self.assertEqual(letters('Love,', ['l', 'ah', 'v']), ['L', 'o', 've,'])

    def test_night_silent_gh(self):
        self.assertEqual(''.join(letters('night', ['n', 'ay', 't'])), 'night')
        self.assertEqual(letters('night', ['n', 'ay', 't'])[0], 'n')

    def test_today(self):
        self.assertEqual(letters('today', ['t', 'ah', 'd', 'ey']), ['t', 'o', 'd', 'ay'])

    def test_x_is_two_sounds(self):
        parts = letters('box', ['b', 'aa', 'k', 's'])
        self.assertEqual(''.join(parts), 'box')
        self.assertEqual(parts[:2], ['b', 'o'])

    def test_every_letter_is_covered_once(self):
        for word, key in [('Beautiful!', 'beautiful'), ("don't", "don't"), ('singing', 'singing')]:
            spans = ph.letters_for_phones(word, ph.strip_stress(CMU[key][0]))
            self.assertEqual(''.join(word[a:b] for a, b in spans), word)
            self.assertEqual(spans[0][0], 0)
            self.assertEqual(spans[-1][1], len(word))


class SyllableTests(unittest.TestCase):
    def test_one_vowel_one_syllable(self):
        self.assertEqual(ph.syllable_groups(['l', 'ah', 'v']), [[0, 1, 2]])

    def test_today(self):
        self.assertEqual(ph.syllable_groups(['t', 'ah', 'd', 'ey']), [[0, 1], [2, 3]])

    def test_beautiful_has_three(self):
        self.assertEqual(len(ph.syllable_groups(ph.strip_stress(CMU['beautiful'][0]))), 3)


class WordPartsTests(unittest.TestCase):
    def test_held_l(self):
        # "llllove": the L is held for 0.8 s, then "ove" is quick
        w = ph.word_parts('love', ['l', 'ah', 'v'], [(10.0, 10.8), (10.8, 11.0), (11.0, 11.1)], line_time=10.0)
        self.assertEqual((w['t'], w['e']), (0.0, 1.1))
        self.assertEqual(w['parts'], [{'x': 'l', 't': 0.0, 'e': 0.8}, {'x': 'o', 't': 0.8, 'e': 1.0}, {'x': 've', 't': 1.0, 'e': 1.1}])
        self.assertEqual([s['x'] for s in w['syl']], ['love'])

    def test_today_syllables(self):
        w = ph.word_parts('today', ['t', 'ah', 'd', 'ey'], [(5.0, 5.05), (5.05, 5.2), (5.2, 5.3), (5.3, 7.0)], line_time=5.0)
        self.assertEqual([(s['x'], s['t'], s['e']) for s in w['syl']], [('to', 0.0, 0.2), ('day', 0.2, 2.0)])

    def test_letterless_sound_is_merged(self):
        w = ph.word_parts('box', ['b', 'aa', 'k', 's'], [(0, .1), (.1, .3), (.3, .4), (.4, .5)], line_time=0)
        self.assertEqual(''.join(p['x'] for p in w['parts']), 'box')
        self.assertEqual(w['parts'][-1]['e'], 0.5)


LONG_TG = '''File type = "ooTextFile"
Object class = "TextGrid"

xmin = 0
xmax = 2.0
tiers? <exists>
size = 2
item []:
    item [1]:
        class = "IntervalTier"
        name = "words"
        xmin = 0
        xmax = 2.0
        intervals: size = 3
        intervals [1]:
            xmin = 0
            xmax = 0.2
            text = "SP"
        intervals [2]:
            xmin = 0.2
            xmax = 1.3
            text = "love"
        intervals [3]:
            xmin = 1.3
            xmax = 2.0
            text = "today"
    item [2]:
        class = "IntervalTier"
        name = "phones"
        xmin = 0
        xmax = 2.0
        intervals: size = 8
        intervals [1]:
            xmin = 0
            xmax = 0.2
            text = "SP"
        intervals [2]:
            xmin = 0.2
            xmax = 1.0
            text = "l"
        intervals [3]:
            xmin = 1.0
            xmax = 1.2
            text = "ah"
        intervals [4]:
            xmin = 1.2
            xmax = 1.3
            text = "v"
        intervals [5]:
            xmin = 1.3
            xmax = 1.35
            text = "t"
        intervals [6]:
            xmin = 1.35
            xmax = 1.5
            text = "ah"
        intervals [7]:
            xmin = 1.5
            xmax = 1.6
            text = "d"
        intervals [8]:
            xmin = 1.6
            xmax = 2.0
            text = "ey"
'''


class TextGridTests(unittest.TestCase):
    def test_long_format(self):
        tiers = ph.parse_textgrid(LONG_TG)
        self.assertEqual(sorted(tiers), ['phones', 'words'])
        self.assertEqual(tiers['words'][1], (0.2, 1.3, 'love'))

    def test_short_format(self):
        short = 'File type = "ooTextFile"\nObject class = "TextGrid"\n0\n2\n<exists>\n1\n"IntervalTier"\n"words"\n0\n2\n2\n0\n1\n"a"\n1\n2\n"b"\n'
        self.assertEqual(ph.parse_textgrid(short), {'words': [(0.0, 1.0, 'a'), (1.0, 2.0, 'b')]})

    def test_words_with_their_sounds_in_song_time(self):
        words = ph.words_from_textgrid(ph.parse_textgrid(LONG_TG), clip_start=30.0)
        self.assertEqual([w for w, _ in words], ['love', 'today'])
        self.assertEqual(words[0][1][0], ('l', 30.2, 31.0))
        self.assertEqual(len(words[1][1]), 4)

    def test_line_from_sofa(self):
        sofa = ph.words_from_textgrid(ph.parse_textgrid(LONG_TG), clip_start=30.0)
        out = ph.line_words_from_sofa([('Love', [0]), ('today!', [1])], ['love', 'today'], sofa, line_time=30.0)
        self.assertEqual([w['w'] for w in out], ['Love', 'today!'])
        self.assertEqual(out[0]['parts'][0], {'x': 'L', 't': 0.2, 'e': 1.0})
        self.assertEqual([s['x'] for s in out[1]['syl']], ['to', 'day!'])

    def test_mismatch_gives_none(self):
        sofa = ph.words_from_textgrid(ph.parse_textgrid(LONG_TG), clip_start=0)
        self.assertIsNone(ph.line_words_from_sofa([('Love', [0])], ['love'], sofa, 0))


if __name__ == '__main__':
    unittest.main()
