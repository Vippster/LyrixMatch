"""Tests for onsets.py: vocal onset detection and silent-word removal, on synthetic audio."""
import unittest

import numpy as np

import _paths  # noqa: F401
from onsets import drop_silent_words, find_onsets, loudness_db, snap_lines

RATE = 16000


def song(*parts):
    """('tone' | 'silence', seconds) pieces -> 16 kHz float32 samples."""
    out = []
    for kind, secs in parts:
        n = int(secs * RATE)
        if kind == 'tone':
            t = np.arange(n) / RATE
            out.append(0.5 * np.sin(2 * np.pi * 220 * t))
        else:
            out.append(np.zeros(n))
    return np.concatenate(out).astype(np.float32)


# Voice comes in at 1.0 s and again at 3.0 s.
TWO_PHRASES = song(('silence', 1.0), ('tone', 1.0), ('silence', 1.0), ('tone', 1.0), ('silence', 0.5))


class LoudnessTests(unittest.TestCase):
    def test_one_value_per_10_ms(self):
        self.assertAlmostEqual(len(loudness_db(TWO_PHRASES)), len(TWO_PHRASES) / 160, delta=3)

    def test_too_short_gives_nothing(self):
        self.assertEqual(len(loudness_db(np.zeros(100))), 0)


class FindOnsetsTests(unittest.TestCase):
    def test_finds_each_phrase_start(self):
        onsets = find_onsets(loudness_db(TWO_PHRASES))
        self.assertEqual(len(onsets), 2)
        self.assertAlmostEqual(onsets[0], 1.0, delta=0.05)
        self.assertAlmostEqual(onsets[1], 3.0, delta=0.05)

    def test_flat_audio_has_no_onsets(self):
        self.assertEqual(len(find_onsets(loudness_db(song(('tone', 3.0))))), 0)


class SnapLinesTests(unittest.TestCase):
    def test_early_line_start_moves_to_the_onset(self):
        lines = [{'time': 0.7}, {'time': 3.0}]
        moved = snap_lines(lines, TWO_PHRASES)
        self.assertEqual(moved, 1)
        self.assertAlmostEqual(lines[0]['time'], 1.0, delta=0.05)
        self.assertEqual(lines[1]['time'], 3.0)

    def test_interpolated_lines_are_left_alone(self):
        lines = [{'time': 0.7, 'interpolated': True}]
        self.assertEqual(snap_lines(lines, TWO_PHRASES), 0)
        self.assertEqual(lines[0]['time'], 0.7)

    def test_offset_shifts_the_audio(self):
        lines = [{'time': 10.7}]
        snap_lines(lines, TWO_PHRASES, offset=10.0)
        self.assertAlmostEqual(lines[0]['time'], 11.0, delta=0.05)


class DropSilentWordsTests(unittest.TestCase):
    def test_word_over_silence_is_dropped(self):
        words = [{'word': 'thank you', 'start': 0.1, 'end': 0.8},
                 {'word': 'real', 'start': 1.2, 'end': 1.8}]
        kept, dropped = drop_silent_words(words, TWO_PHRASES)
        self.assertEqual(dropped, 1)
        self.assertEqual([w['word'] for w in kept], ['real'])

    def test_flat_audio_keeps_everything(self):
        words = [{'word': 'x', 'start': 0.0, 'end': 0.5}]
        self.assertEqual(drop_silent_words(words, np.zeros(RATE * 2, dtype=np.float32)), (words, 0))


if __name__ == '__main__':
    unittest.main()
