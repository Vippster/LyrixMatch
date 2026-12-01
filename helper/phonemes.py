"""Sounds and syllables inside words, for the experimental SOFA pass (stdlib only).

SOFA (Singing-Oriented Forced Aligner) times individual sounds (phonemes). The English model
uses the 39 sounds of the CMU Pronouncing Dictionary, lower-case and without stress marks
(l ah v = "love"). This module turns lyric words into those sounds, matches each sound back to
the letters it is written with (so "llllove" can light the L slowly and then "ove"), groups
sounds into syllables, and reads SOFA's TextGrid output."""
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


def syllable_groups(phones):
    """Groups sound indices into syllables, one vowel each. Consonants between two vowels:
    one stays with the first syllable when there are two or more, the rest start the next."""
    nuclei = [i for i, p in enumerate(phones) if p in VOWELS]
    if len(nuclei) <= 1:
        return [list(range(len(phones)))]
    bounds = [0]
    for a, b in zip(nuclei, nuclei[1:]):
        between = b - a - 1
        bounds.append(a + 1 + (1 if between >= 2 else 0))
    bounds.append(len(phones))
    return [list(range(bounds[k], bounds[k + 1])) for k in range(len(bounds) - 1)]


def word_parts(word, phones, times, line_time):
    """One display word's timing pieces from its sounds.
    phones: [sound], times: [(start, end)] in song seconds, one per sound.
    Returns {"w","t","e","parts":[{"x","t","e"}],"syl":[{"x","t","e"}]} with times relative to
    line_time; parts are the sounds' letters (sounds written with no letters of their own are
    merged into a neighbour), syl the syllables'."""
    spans = letters_for_phones(word, phones)
    rel = lambda x: round(max(0.0, x - line_time), 2)
    parts = []
    for (a, b), (s, e) in zip(spans, times):
        if b > a:
            parts.append({'x': word[a:b], 't': rel(s), 'e': rel(e)})
        elif parts:
            parts[-1]['e'] = rel(e)
        else:
            parts.append({'x': '', 't': rel(s), 'e': rel(e)})
    if parts and parts[0]['x'] == '' and len(parts) > 1:      # leading letterless sound
        parts[1]['t'] = parts[0]['t']
        parts.pop(0)
    syl = []
    for group in syllable_groups(phones):
        a = min(spans[g][0] for g in group)
        b = max(spans[g][1] for g in group)
        syl.append({'x': word[a:b], 't': rel(times[group[0]][0]), 'e': rel(times[group[-1]][1])})
    syl = [s for s in syl if s['x']] or [{'x': word, 't': rel(times[0][0]), 'e': rel(times[-1][1])}]
    for s1, s2 in zip(syl, syl[1:]):                 # syllables must tile the word
        if s2['t'] < s1['t']:
            s2['t'] = s1['t']
    return {'w': word, 't': rel(times[0][0]), 'e': rel(times[-1][1]), 'parts': parts, 'syl': syl}


# ── SOFA output ───────────────────────────────────────────────────────────────

def parse_textgrid(text):
    """{tier name: [(start, end, label)]} from a Praat TextGrid (long or short text format)."""
    tiers = {}
    if 'item [' in text:                              # long format
        name, cur = None, None
        for raw in text.splitlines():
            line = raw.strip()
            m = re.match(r'name\s*=\s*"(.*)"', line)
            if m:
                name = m.group(1)
                tiers[name] = []
                continue
            if line.startswith('intervals [') and name is not None:
                cur = {}
                continue
            m = re.match(r'(xmin|xmax|text)\s*=\s*(.*)$', line)
            if m and cur is not None and name is not None:
                key, val = m.group(1), m.group(2).strip()
                cur[key] = val.strip('"') if key == 'text' else float(val)
                if 'text' in cur and 'xmin' in cur and 'xmax' in cur:
                    tiers[name].append((cur['xmin'], cur['xmax'], cur['text']))
                    cur = None
        return tiers
    # short format: a flat stream of values
    toks = re.findall(r'"(?:[^"]|"")*"|[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?', text)
    vals = [t[1:-1].replace('""', '"') if t.startswith('"') else t for t in toks]
    k = 0
    while k < len(vals) and vals[k] != 'IntervalTier':
        k += 1
    while k < len(vals):
        if vals[k] != 'IntervalTier':
            k += 1
            continue
        name, n = vals[k + 1], int(float(vals[k + 4]))
        ivs, p = [], k + 5
        for _ in range(n):
            ivs.append((float(vals[p]), float(vals[p + 1]), vals[p + 2]))
            p += 3
        tiers[name] = ivs
        k = p
    return tiers


def _pick_tiers(tiers):
    names = list(tiers)
    words = next((n for n in names if 'word' in n.lower()), None)
    phones = next((n for n in names if 'phone' in n.lower() or n.lower() in ('ph', 'phonemes')), None)
    if (words is None or phones is None) and len(names) == 2:
        words, phones = names[0], names[1]
    return tiers.get(words, []), tiers.get(phones, [])


def words_from_textgrid(tiers, clip_start):
    """[(label, [(sound, start, end)])] for the sung words in a SOFA TextGrid, in song seconds."""
    word_ivs, phone_ivs = _pick_tiers(tiers)
    phones = [(lab.lower(), s, e) for s, e, lab in phone_ivs if lab.lower() not in SILENCE]
    out = []
    for s, e, lab in word_ivs:
        if lab.lower() in SILENCE:
            continue
        inside = [(p, ps + clip_start, pe + clip_start) for p, ps, pe in phones if s - 1e-6 <= (ps + pe) / 2 <= e + 1e-6]
        out.append((lab, inside))
    return out


def line_words_from_sofa(display_words, token_words, sofa_words, line_time):
    """Builds one line's words from SOFA's result.
    display_words: [(display word, [token positions])] (matcher._display_words).
    token_words: the dictionary spelling sent to SOFA for each token, in order.
    sofa_words: words_from_textgrid(...) output. Returns the word list, or None when SOFA's
    words do not line up with what was sent (the line then keeps its earlier word times)."""
    if len(sofa_words) != len(token_words) or any(not ph for _, ph in sofa_words):
        return None
    out = []
    for word, positions in display_words:
        if not positions:
            continue
        sounds = [p for k in positions for p in sofa_words[k][1]]
        out.append(word_parts(word, [p for p, _, _ in sounds], [(s, e) for _, s, e in sounds], line_time))
    return out
