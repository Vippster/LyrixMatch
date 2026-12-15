"""Pure-Python lyric <-> speech-recognition word alignment (stdlib only).

Takes the lyric lines the user pasted and the timed words a speech model heard,
and works out a start time for each lyric line. Kept free of any heavy
dependency so it can be unit-tested without a model.
"""
import re
import unicodedata
from difflib import SequenceMatcher

_TOKEN_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)?", re.UNICODE)


def normalize_token(tok):
    tok = unicodedata.normalize('NFKD', tok.lower())
    tok = ''.join(c for c in tok if not unicodedata.combining(c))
    return tok.replace('’', "'")


def tokenize(text):
    return [normalize_token(t) for t in _TOKEN_RE.findall(text.replace('’', "'"))]


def _similarity(a, b):
    if a == b:
        return 1.0
    if len(a) < 3 or len(b) < 3:
        return -1.0
    r = SequenceMatcher(None, a, b).ratio()
    return 0.6 if r >= 0.75 else -1.0


GAP_LYRIC = -0.4
GAP_ASR = -0.25


def align_words(lyric_tokens, asr_tokens):
    """Global alignment (Needleman-Wunsch). Returns {lyric_idx: asr_idx}."""
    n, m = len(lyric_tokens), len(asr_tokens)
    if n == 0 or m == 0:
        return {}
    NEG = -1000000000.0
    score = [[0.0] * (m + 1) for _ in range(n + 1)]
    back = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        score[i][0] = i * GAP_LYRIC
        back[i][0] = 2
    for j in range(1, m + 1):
        score[0][j] = j * GAP_ASR
        back[0][j] = 3
    for i in range(1, n + 1):
        li = lyric_tokens[i - 1]
        row, prev = score[i], score[i - 1]
        for j in range(1, m + 1):
            sim = _similarity(li, asr_tokens[j - 1])
            diag = prev[j - 1] + sim if sim > 0 else NEG
            up = prev[j] + GAP_LYRIC
            left = row[j - 1] + GAP_ASR
            if diag >= up and diag >= left:
                row[j], back[i][j] = diag, 1
            elif up >= left:
                row[j], back[i][j] = up, 2
            else:
                row[j], back[i][j] = left, 3
    pairs = {}
    i, j = n, m
    while i > 0 or j > 0:
        b = back[i][j]
        if b == 1:
            pairs[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif b == 2:
            i -= 1
        else:
            j -= 1
    return pairs


def align_lines(lyric_lines, asr_words, duration=None):
    """lyric_lines: list[str] (blank lines allowed, they get no time).
    asr_words: list[{"word": str, "start": float, "end": float}].
    Returns list[{"index", "time", "confidence", "interpolated"}] in line order.
    """
    lyric_tokens, token_line = [], []
    line_token_counts = {}
    line_words = {}
    for idx, line in enumerate(lyric_lines):
        toks = tokenize(line)
        if toks:
            line_token_counts[idx] = len(toks)
        for t in toks:
            lyric_tokens.append(t)
            token_line.append(idx)
        if not toks: continue
        pos = len(lyric_tokens) - len(toks)
        for ww in line.split():
            n = len(tokenize(ww))
            line_words.setdefault(idx, []).append((ww, list(range(pos, pos + n))))
            pos += n

    asr_tokens, asr_times, asr_ends = [], [], []
    for w in asr_words:
        for t in tokenize(w.get('word', '')):
            asr_tokens.append(t)
            asr_times.append(float(w['start']))
            asr_ends.append(float(w.get('end', w['start'])))

    pairs = align_words(lyric_tokens, asr_tokens)

    matched = {}
    for li, aj in pairs.items():
        matched.setdefault(token_line[li], []).append(asr_times[aj])

    results = {}
    for idx, count in line_token_counts.items():
        times = matched.get(idx)
        if not times: continue
        results[idx] = {'index': idx, 'time': min(times), 'confidence': round(len(times) / count, 3), 'interpolated': False}

    # Line times must never go backwards; a line that would is a weak match.
    last = 0.0
    for idx in sorted(results):
        r = results[idx]
        if r['time'] < last:
            r['time'] = last
            r['confidence'] = round(min(r['confidence'], 0.3), 3)
        last = r['time']

    # Lines with no matched words: spread them between the nearest matched
    # neighbours in proportion to their word counts, or extrapolate at a
    # typical singing pace before the first / after the last match.
    SEC_PER_WORD = 0.45
    ordered = sorted(line_token_counts)
    anchors = [i for i in ordered if i in results]
    if anchors:
        first, last = anchors[0], anchors[-1]

        t = results[first]['time']
        for idx in reversed([i for i in ordered if i < first]):
            t = max(0.0, t - line_token_counts[idx] * SEC_PER_WORD)
            results[idx] = {'index': idx, 'time': t, 'confidence': 0.0, 'interpolated': True}

        t = results[last]['time'] + line_token_counts[last] * SEC_PER_WORD
        for idx in [i for i in ordered if i > last]:
            if duration:
                t = min(t, max(results[last]['time'], duration - 1.0))
            results[idx] = {'index': idx, 'time': t, 'confidence': 0.0, 'interpolated': True}
            t += line_token_counts[idx] * SEC_PER_WORD

        for a_idx, b_idx in zip(anchors, anchors[1:]):
            gap = [i for i in ordered if a_idx < i < b_idx]
            if not gap:
                continue
            t0, t1 = results[a_idx]['time'], results[b_idx]['time']
            span = [a_idx] + gap
            total = sum(line_token_counts[i] for i in span)
            elapsed = line_token_counts[a_idx]
            for idx in gap:
                frac = elapsed / total
                results[idx] = {'index': idx, 'time': t0 + (t1 - t0) * frac, 'confidence': 0.0, 'interpolated': True}
                elapsed += line_token_counts[idx]

    out = []
    for idx in sorted(results):
        r = results[idx]
        if not r['interpolated']:
            words = _word_timings(line_words.get(idx, []), pairs, asr_times, asr_ends, r['time'])
            if words:
                r['words'] = words
        r['time'] = round(r['time'], 3)
        out.append(r)
    return out


def _word_timings(display_words, pairs, asr_times, asr_ends, line_time, min_matched=0.5):
    """Per-word [{"w","t","e"}] (seconds relative to the line's start) for one lyric line.
    Words the model heard use its times; the rest are spread between their neighbours.
    Returns [] when too few of the line's words were actually heard to trust the result."""
    if not display_words:
        return []
    heard = []
    for _, positions in display_words:
        hits = [pairs[p] for p in positions if p in pairs]
        heard.append((min(asr_times[a] for a in hits), max(asr_ends[a] for a in hits)) if hits else None)
    tokened = [h for (_, pos), h in zip(display_words, heard) if pos]
    if not tokened or sum(1 for h in tokened if h) / len(tokened) < min_matched:
        return []
    n = len(heard)
    starts, ends = [None] * n, [None] * n
    for i, h in enumerate(heard):
        if not h: continue
        starts[i], ends[i] = max(h[0], line_time), max(h[1], line_time)
    anchors = [i for i in range(n) if heard[i]]
    first, last = anchors[0], anchors[-1]
    for i in range(first):
        starts[i] = line_time + (starts[first] - line_time) * i / first
    for a, b in zip(anchors, anchors[1:]):
        gap = b - a - 1
        if not gap: continue
        lo, hi = ends[a], starts[b]
        hi = max(hi, lo)
        for k in range(1, gap + 1):
            starts[a + k] = lo + (hi - lo) * (k - 1) / gap
    t = ends[last]
    for i in range(last + 1, n):
        starts[i] = t
        t += 0.3
    for i in range(n):
        if ends[i] is not None: continue
        ends[i] = starts[i + 1] if i + 1 < n else starts[i] + 0.3
    out, prev = [], line_time
    for (w, _), s, e in zip(display_words, starts, ends):
        s = max(s, prev)
        e = max(e, s)
        out.append({'w': w, 't': round(s - line_time, 2), 'e': round(e - line_time, 2)})
        prev = s
    return out


# --- Splitting raw transcription into lyric lines (no lyrics pasted) ---------

_TRAIL_PUNCT = re.compile(r'[\s,.;:!?\u2026\"\u201c\u201d]+$')

# Things Whisper writes over silence or music that nobody sang. Credits and
# subscribe prompts come from its subtitle training data.
_CREDIT_RE = re.compile(r'castingwords|amara\.org|transcription by|transcribed by|subtitles? by|captions? by|translated by|subtitled by|www\.|\.com\b|please subscribe|like and subscribe|thanks? for watching|thank you for watching')

_FILLER_RE = re.compile(r'^(?:thank you|thanks|thank you very much|thanks a lot|bye|goodbye|bye bye|you|okay|ok|yeah|uh|um|hmm|oh)$')


def hallucination_kind(text):
    """'credit' for caption/credit boilerplate (always invented), 'filler' for a bare 'thank you' style
    segment (could be sung, so it needs other evidence), or None."""
    t = re.sub(r'[^a-z0-9.\s]', ' ', str(text).lower())
    t = re.sub(r'\s+', ' ', t).strip()
    if not t.replace('.', '').strip():  # nothing but dots ("...") is not a lyric either
        return 'credit'
    if _CREDIT_RE.search(t):
        return 'credit'
    if _FILLER_RE.match(t.replace('.', '').strip()):
        return 'filler'
    return None


_END_MARK = re.compile(r"[.!?\u2026]+[\"'\u201d\u2019)\]]*$")
_I_FORM = re.compile(r"^I(?:$|['\u2019])")


def _sentence_break(cur, w, k, total, capital_breaks=True):
    """Speech recognition writes sentences; lyrics are lines. A full stop (or ! ? \u2026) in the middle of a
    line, or a capital letter starting a word in the middle of one, means a new line starts there.
    When unsure it splits: deleting or merging a line is easier than adding one and stamping it."""
    prev = cur[-1]['word'].strip()
    if _END_MARK.search(prev):
        return True
    word = re.sub(r"^[\"'\u201c\u2018(\[]+", '', w['word'].strip())
    # "I" and "I'm" are always capitalised, so they say nothing about a new line.
    if capital_breaks and word[:1].isupper() and not _I_FORM.match(word) and len(cur) >= 2 and k + 1 < total:
        return True
    return False


def split_into_lines(words, gap=0.7, max_words=9, capital_breaks=True):
    """words: [{"word","start","end","prob"?}] -> [{"time","text","confidence"}].
    A new line starts after a pause of `gap` seconds or more, or once a line reaches
    `max_words`. Confidence is the mean word probability (1.0 when unknown). Any line
    inside a run of 4+ identical lines is capped low, because Whisper loops on music."""
    groups, cur = [], []
    for k, w in enumerate(words):
        if cur and (float(w['start']) - float(cur[-1]['end']) >= gap or len(cur) >= max_words
                    or _sentence_break(cur, w, k, len(words), capital_breaks)):
            groups.append(cur)
            cur = []
        cur.append(w)
    if cur:
        groups.append(cur)
    out = []
    for g in groups:
        text = ''.join(w['word'] if w['word'].startswith(' ') else ' ' + w['word'] for w in g).strip()
        text = _TRAIL_PUNCT.sub('', text)
        if not re.search(r'\w', text):
            continue
        probs = [float(w.get('prob', 1.0)) for w in g]
        t0 = float(g[0]['start'])
        wl = []
        for w in g:
            wt = _TRAIL_PUNCT.sub('', w['word'].strip()) if w is g[-1] else w['word'].strip()
            if not wt: continue
            wl.append({'w': wt, 't': round(float(w['start']) - t0, 2), 'e': round(float(w['end']) - t0, 2)})
        out.append({'time': round(t0, 2), 'end': round(float(g[-1]['end']), 2), 'text': text,
                    'confidence': round(sum(probs) / len(probs), 3), 'words': wl})
    i = 0
    while i < len(out):
        j = i
        while j + 1 < len(out) and out[j + 1]['text'].lower() == out[i]['text'].lower():
            j += 1
        if j - i + 1 >= 4:
            for k in range(i, j + 1):
                out[k]['confidence'] = min(out[k]['confidence'], 0.3)
        i = j + 1
    return out


# --- Word timings for lines that already have times ("fill words") ----------

FILL_LEAD = 0.3        # heard words may start this much before the line's stamp and still count
FILL_LAST_LINE = 8.0   # how long the last line may run when nothing follows it (seconds)
SPREAD_PER_WORD = 0.45 # pace used when words have to be estimated


def _display_words(line):
    """[(display word, [token positions within the line])] - same split as align_lines uses."""
    out, pos = [], 0
    for ww in line.split():
        n = len(tokenize(ww))
        out.append((ww, list(range(pos, pos + n))))
        pos += n
    return out


def _spread_words(display_words, span):
    """Evenly spaced word times across `span` seconds, for lines too little of which was heard."""
    if not display_words:
        return []
    step = min(span / len(display_words), SPREAD_PER_WORD) if span > 0 else SPREAD_PER_WORD
    return [{'w': w, 't': round(i * step, 2), 'e': round((i + 1) * step, 2)} for i, (w, _) in enumerate(display_words)]


def fill_slots(lines, duration=None):
    """[(line, t0, t1)] for the timed lines that have words, in time order. A line's slot runs from
    its own time to the next line's; the last one gets FILL_LAST_LINE seconds (inside the song)."""
    timed = sorted((l for l in lines if l.get('time') is not None and tokenize(l.get('text', ''))),
                   key=lambda l: float(l['time']))
    out = []
    for k, line in enumerate(timed):
        t0 = float(line['time'])
        if k + 1 < len(timed):
            t1 = float(timed[k + 1]['time'])
        else:
            t1 = t0 + FILL_LAST_LINE
            if duration:
                t1 = max(t0 + 0.5, min(t1, float(duration)))
        out.append((line, t0, t1))
    return out


def fill_words(lines, asr_words, duration=None, min_matched=0.5, per_line=None):
    """Word times for lyric lines whose start times are already known (and are kept as they are).
    lines: [{"index", "time", "text"}] in any order. asr_words: [{"word","start","end"}].
    Each line is only matched against the words heard between its own start and the next line's,
    so repeated choruses cannot be confused with each other.
    per_line: optional {line index: [{"word","start","end"}]} - words found for that line alone
    (by a forced aligner); used instead of asr_words for the lines it covers.
    Returns [{"index","time","words":[{"w","t","e"}],"wordConfidence","estimated"}] in time order;
    "estimated" means too little was heard and the words were spread evenly instead."""
    def flatten(words):
        out = []
        for w in words:
            toks = tokenize(w.get('word', ''))
            if toks:
                out.append((toks, float(w['start']), float(w.get('end', w['start']))))
        return out

    heard = flatten(asr_words)
    out = []
    for line, t0, t1 in fill_slots(lines, duration):
        span = max(0.1, t1 - t0)
        display = _display_words(line['text'])
        line_tokens = tokenize(line['text'])
        own = per_line is not None and line['index'] in per_line
        source = flatten(per_line[line['index']]) if own else heard
        # Heard tokens inside this line's slot, flattened with their word's times. Words a forced
        # aligner found for this very line are all kept, wherever it heard them: they are already
        # known to be this line's (the clamps below still keep them inside the line).
        win_tokens, win_times, win_ends = [], [], []
        for toks, s, e in source:
            if own or t0 - FILL_LEAD <= s < t1:
                for tok in toks:
                    win_tokens.append(tok)
                    win_times.append(s)
                    win_ends.append(min(e, t1))
        pairs = align_words(line_tokens, win_tokens)
        words = _word_timings(display, pairs, win_times, win_ends, t0, min_matched) if pairs else []
        heard_frac = round(len(pairs) / len(line_tokens), 3)
        estimated = not words
        if estimated:
            words = _spread_words(display, span)
        for w in words:  # never run into the next line
            w['t'] = round(min(w['t'], span), 2)
            w['e'] = round(min(max(w['e'], w['t']), span), 2)
        out.append({'index': line['index'], 'time': line['time'], 'words': words,
                    'wordConfidence': 0.0 if estimated else heard_frac, 'estimated': estimated})
    return out
