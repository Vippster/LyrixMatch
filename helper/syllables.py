"""Splitting lyric words into syllables, for syllable-level timing (stdlib + optional cmudict).

Syllables come from how a word is pronounced (CMU Pronouncing Dictionary: "today" = t ah . d ey,
two vowel sounds, two syllables), and are then matched back onto the letters as written, so the
display keeps its own spelling, capitals and punctuation: "Today," -> ["To", "day,"].
Words the dictionary does not know are split by spelling rules instead."""
import re

VOWELS = {'aa', 'ae', 'ah', 'ao', 'aw', 'ay', 'eh', 'er', 'ey', 'ih', 'iy', 'ow', 'oy', 'uh', 'uw'}
SILENCE = {'', 'sp', 'ap', 'sil', 'pau', 'cl', '<sp>', '<ap>'}

# Letter groups each sound is commonly written with (vowels are also matched generically).
SPELLINGS = {
    'b': ['b', 'bb'], 'ch': ['ch', 'tch', 't'], 'd': ['d', 'dd', 'ed'], 'dh': ['th'],
    'f': ['f', 'ff', 'ph', 'gh'], 'g': ['g', 'gg', 'gu', 'gh'], 'hh': ['h', 'wh'],
    'jh': ['j', 'g', 'dg', 'dge', 'ge', 'gi'], 'k': ['k', 'c', 'ck', 'ch', 'q', 'qu', 'cc', 'x', 'kk'],
    'l': ['l', 'll'], 'm': ['m', 'mm', 'mb', 'mn'], 'n': ['n', 'nn', 'kn', 'gn'], 'ng': ['ng', 'n'],
    'p': ['p', 'pp'], 'r': ['r', 'rr', 'wr', 'rh'], 's': ['s', 'ss', 'c', 'ce', 'se', 'sc', 'x'],
    'sh': ['sh', 'ti', 'ci', 's', 'ch', 'ss', 'si'], 't': ['t', 'tt', 'ed', 'th', 'bt'], 'th': ['th'],
    'v': ['v', 've', 'f'], 'w': ['w', 'wh', 'u', 'o'], 'y': ['y', 'i', 'j'], 'z': ['z', 'zz', 's', 'se', 'x', 'ze'],
    'zh': ['s', 'si', 'g', 'ge', 'z'], 'er': ['er', 'ir', 'ur', 'or', 'ear', 'our', 'r', 'ar', 'yr', 're'],
}
VOWEL_LETTERS = set('aeiouy')


# ── Words → sounds ────────────────────────────────────────────────────────────

def strip_stress(phones):
    return [re.sub(r'\d', '', p).lower() for p in phones]


def lookup_variants(token):
    """Spellings to try in the dictionary for a lyric token: as written, without apostrophes,
    singin' -> singing, and with stretched letters squeezed (loooove -> love)."""
    t = token.lower()
    out = [t]
    if "'" in t:
        if t.endswith("in'"):
            out.append(t[:-1] + 'g')
        out.append(t.replace("'", ''))
        out.append(t.strip("'"))
    for base in list(out):
        two = re.sub(r'(.)\1{2,}', r'\1\1', base)
        one = re.sub(r'(.)\1{2,}', r'\1', base)
        out += [two, one, re.sub(r'(.)\1+', r'\1', base)]
    seen, uniq = set(), []
    for v in out:
        if v and v not in seen:
            seen.add(v)
            uniq.append(v)
    return uniq


def pronounce(token, cmu):
    """(dictionary word, [sounds]) for a lyric token, or None if no spelling of it is known.
    cmu: {word: [[sounds with stress], ...]} as returned by cmudict.dict()."""
    for v in lookup_variants(token):
        prons = cmu.get(v)
        if prons:
            return v, strip_stress(prons[0])
    return None


# ── Sounds ↔ letters ──────────────────────────────────────────────────────────

def _cost(phone, chunk):
    """How plausible it is that `phone` is written as the letters `chunk` (lower is better)."""
    if chunk in SPELLINGS.get(phone, ()):
        return 0.0
    if phone in VOWELS:
        if chunk and any(c in VOWEL_LETTERS for c in chunk) and all(c in 'aeiouywrgh' for c in chunk):
            return 0.2 + 0.05 * len(chunk)
        return 3.0 + len(chunk)
    if chunk and not any(c in VOWEL_LETTERS for c in chunk):
        return (0.3 if chunk[0] == phone[0] else 0.8) + 0.2 * (len(chunk) - 1)
    if len(chunk) > 1 and chunk.endswith('e') and chunk[:-1] in SPELLINGS.get(phone, ()):
        return 0.2                                   # silent e: "ve", "le"
    return 3.0 + len(chunk)


def letters_for_phones(word, phones):
    """Split `word`'s letters among its sounds: a list of (start, end) letter ranges, one per
    sound (a range may be empty when two sounds share letters, as k+s in "x"). Leftover letters
    (a silent final e, punctuation) go to the neighbouring sound. Every letter is covered once."""
    core = [i for i, c in enumerate(word) if c.isalpha() or c == "'"]
    if not phones:
        return []
    if not core:
        return [(0, len(word))] + [(len(word), len(word))] * (len(phones) - 1)
    letters = ''.join(word[i] for i in core).lower()
    n, m, INF = len(letters), len(phones), float('inf')
    best = [[INF] * (m + 1) for _ in range(n + 1)]
    back = [[None] * (m + 1) for _ in range(n + 1)]
    best[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m):
            if best[i][j] == INF:
                continue
            for k in range(i, min(n, i + 4) + 1):
                c = 2.0 if k == i else _cost(phones[j], letters[i:k])
                if best[i][j] + c < best[k][j + 1]:
                    best[k][j + 1] = best[i][j] + c
                    back[k][j + 1] = i
    # Letters left over after the last sound (silent endings) belong to the last sound.
    end = min(range(n + 1), key=lambda i: best[i][m] + 1.5 * (n - i))
    spans, i = [], end
    for j in range(m, 0, -1):
        prev = back[i][j]
        spans.append((prev, i))
        i = prev
    spans.reverse()
    spans[-1] = (spans[-1][0], n)
    # Letter positions -> positions in the original word (punctuation goes to the edge sounds).
    pos = core + [len(word)]
    out = []
    for j, (a, b) in enumerate(spans):
        s = 0 if j == 0 else pos[a]
        e = len(word) if j == m - 1 else pos[b]
        out.append((s, e))
    for j in range(1, len(out)):                     # keep ranges contiguous and ordered
        out[j] = (max(out[j][0], out[j - 1][1]), max(out[j][1], out[j - 1][1]))
    return out


# Consonant sequences that can start an English syllable (maximal onset: the next syllable takes
# the longest of these; "ng" can never start one, so "singing" splits as sing-ing).
ONSETS = {
    ('p', 'l'), ('p', 'r'), ('b', 'l'), ('b', 'r'), ('t', 'r'), ('d', 'r'), ('k', 'l'), ('k', 'r'), ('g', 'l'), ('g', 'r'),
    ('f', 'l'), ('f', 'r'), ('th', 'r'), ('sh', 'r'), ('s', 'p'), ('s', 't'), ('s', 'k'), ('s', 'm'), ('s', 'n'), ('s', 'l'),
    ('s', 'w'), ('t', 'w'), ('d', 'w'), ('k', 'w'), ('g', 'w'), ('th', 'w'), ('p', 'y'), ('b', 'y'), ('k', 'y'), ('f', 'y'),
    ('m', 'y'), ('v', 'y'), ('hh', 'y'), ('s', 'p', 'l'), ('s', 'p', 'r'), ('s', 't', 'r'), ('s', 'k', 'r'), ('s', 'k', 'w'),
    ('s', 'k', 'l'), ('s', 'p', 'y'), ('s', 'k', 'y'),
}


def _legal_onset(cons):
    if len(cons) <= 1:
        return not cons or cons[0] not in ('ng',)
    return tuple(cons) in ONSETS


def syllable_groups(phones):
    """Groups sound indices into syllables, one vowel each. Consonants between two vowels go to
    the next syllable as far as English allows a syllable to start with them (maximal onset)."""
    nuclei = [i for i, p in enumerate(phones) if p in VOWELS]
    if len(nuclei) <= 1:
        return [list(range(len(phones)))]
    bounds = [0]
    for a, b in zip(nuclei, nuclei[1:]):
        k = a + 1
        while k < b and not _legal_onset(phones[k:b]):
            k += 1
        bounds.append(k)
    bounds.append(len(phones))
    return [list(range(bounds[k], bounds[k + 1])) for k in range(len(bounds) - 1)]


# ── Rule-based backup (words the dictionary does not know) ────────────────────

_KEEP_WITH_NEXT = ('ch', 'sh', 'th', 'ph', 'wh', 'gh', 'qu', 'wr', 'kn')
_KEEP_WITH_PREV = ('ck', 'ng', 'nk')


def rule_split(letters):
    """Syllable letter ranges [(start, end)] of a lower-case word, from its vowel groups.
    One consonant between vowels starts the next syllable (ba-by); two or more are split after
    the first (lit-tle, win-dow), keeping pairs like th/ch/sh and ck/ng together."""
    n = len(letters)
    is_v = [c in 'aeiou' or (c == 'y' and i > 0) for i, c in enumerate(letters)]
    groups, i = [], 0
    while i < n:
        if is_v[i]:
            j = i
            while j < n and is_v[j]:
                j += 1
            groups.append((i, j))
            i = j
        else:
            i += 1
    # a final silent e (make, love) is not a syllable of its own, but "le" after a consonant is (lit-tle)
    if len(groups) > 1 and groups[-1] == (n - 1, n) and letters[-1] == 'e':
        if not (n >= 3 and letters[-2] == 'l' and not is_v[n - 3]):
            groups.pop()
    if len(groups) <= 1:
        return [(0, n)]
    cuts = []
    for (a0, a1), (b0, b1) in zip(groups, groups[1:]):
        cluster = letters[a1:b0]
        if len(cluster) <= 1:
            cut = a1
        elif cluster[:2] in _KEEP_WITH_PREV:
            cut = a1 + 2
        elif cluster[-2:] in _KEEP_WITH_NEXT or cluster[:2] in _KEEP_WITH_NEXT and len(cluster) == 2:
            cut = b0 - 2
        else:
            cut = a1 + 1
        if a1 <= cut <= b0 and cut > (cuts[-1] if cuts else 0):
            cuts.append(cut)
    bounds = [0] + cuts + [n]
    return [(bounds[k], bounds[k + 1]) for k in range(len(bounds) - 1)]


# ── Words → syllables ─────────────────────────────────────────────────────────

def split_word(word, cmu=None):
    """A display word cut into syllables: substrings that join back into exactly `word`.
    Punctuation stays on the first/last syllable. One-syllable words come back whole."""
    core = [i for i, c in enumerate(word) if c.isalpha() or c == "'"]
    if len(core) < 2:
        return [word]
    letters = ''.join(word[i] for i in core).lower()
    ranges = None
    hit = pronounce(letters, cmu) if cmu else None
    if hit and len(hit[1]) and sum(1 for p in hit[1] if p in VOWELS) > 1:
        phones = hit[1]
        spans = letters_for_phones(letters, phones)
        ranges = [(min(spans[g][0] for g in grp), max(spans[g][1] for g in grp)) for grp in syllable_groups(phones)]
        ranges = [r for r in ranges if r[1] > r[0]]
        # written double consonants split between them: lit-tle, hel-lo, gon-na
        for k in range(1, len(ranges)):
            cut = ranges[k][0]
            if 0 < cut < len(letters) - 1 and letters[cut] == letters[cut + 1] and letters[cut] not in 'aeiouy' \
                    and ranges[k][1] > cut + 1:
                ranges[k - 1] = (ranges[k - 1][0], cut + 1)
                ranges[k] = (cut + 1, ranges[k][1])
    if not ranges:
        ranges = rule_split(letters)
    if len(ranges) <= 1:
        return [word]
    # letter positions -> positions in the display word; punctuation goes to the edge syllables
    pos = core + [len(word)]
    cuts = sorted({pos[a] for a, _ in ranges[1:]})
    bounds = [0] + cuts + [len(word)]
    parts = [word[bounds[k]:bounds[k + 1]] for k in range(len(bounds) - 1)]
    return [p for p in parts if p] or [word]


def load_cmu():
    """The CMU dictionary ({word: [[sounds]]}), or None if the cmudict package is not installed."""
    try:
        import cmudict
        return cmudict.dict()
    except Exception:
        return None
