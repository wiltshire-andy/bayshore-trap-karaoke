#!/usr/bin/env python3
# Created by Andy Charlie W. (ambilixer) in collaboration with Claude (Anthropic).
"""
syllables.py

Splits lyric words into syllables. whisperx_to_ass.py (step 3) uses it to
decide where every \\kf tag goes. It can also be run by itself, to see how a
track's lyrics will split before anything slow has run.

Usage:
    python syllables.py <track_id>            show how the track's words split
    python syllables.py <track_id> --save     add the slashes typed in this
                                              track's lyrics to your word list
                                              (the pipeline does this itself)
    python syllables.py --words "some words"  try any words

    Run it with the karaoke virtual environment's Python, which has pyphen.

Where a split comes from. The first of these that knows the word wins:
    1. Slashes typed in the track's _lyr.txt.
    2. Your own word list, syllables.txt, kept beside track_db.json so that it
       carries over from song to song.
    3. The CMU Pronouncing Dictionary (data/cmudict.txt), which says how many
       syllables a word has and what they sound like.
    4. Spelling rules, for slang and names the dictionary lacks. These are
       guesses, so step 3 lists the words that needed them.

Slashes in _lyr.txt:
    Bal/en/ci/a/ga    split here. One is enough: every other "Balenciaga" in
                      the song splits the same way
    fire/             a slash at the end means one piece, never split
    AC//DC            a double slash is a real slash, shown on screen
    24/7              a slash beside a number is a real slash too

syllables.txt holds one word per line, written the same way: Bal/en/ci/a/ga
to split it, or a plain word (fire) to keep it in one piece. Lines starting
with # are comments. Slashes typed in any track's lyrics are added to it
automatically: by step 3, and by run_pipeline.py before step 4, for slashes
typed during the timing pass. To forget a word, delete its line here and take
its slashes out of _lyr.txt.
"""

import functools
import re
import sys
import unicodedata
from pathlib import Path

from paths import DB_PATH, REPO_DIR, get_track_path

DICT_PATH      = REPO_DIR / "data" / "cmudict.txt"
WORD_LIST_PATH = DB_PATH.parent / "syllables.txt"


# ── Built-in exceptions ───────────────────────────────────────────────────────
# Words the dictionary counts correctly but that are usually sung or cut
# another way. Your own list and the slashes both come before these.

BUILT_IN = ("ev/ery ev/ery/thing ev/ery/bo/dy ev/ery/one ev/ery/day ev/ery/where "
            "noth/ing com/forta/ble re/mem/ber/ing god/damn/it be/yond O/G").split()


# ── Slash marks ───────────────────────────────────────────────────────────────

_REAL_SLASH = "\x00"   # stands in for a double slash while marks are read
_JOINERS    = "-\u2013\u2014"   # hyphen, en dash, em dash: each ends a piece
_PART_RE    = re.compile(rf"[^{_JOINERS}]+[{_JOINERS}]*|[{_JOINERS}]+")


def _is_letter(c: str) -> bool:
    return c.isalpha() or c in "'\u2019"


def _read_marks(token: str) -> tuple[str, dict]:
    """
    Take the slash marks out of one lyric word.

    Returns (clean word, marks), marks being {key: cuts} for each hyphenated
    part that carried any. A cut is the number of letters before it, and an
    empty tuple means "keep in one piece".
    """
    token = token.replace("//", _REAL_SLASH)
    marks, clean = {}, []
    for part in _PART_RE.findall(token):
        out, cuts, whole = "", [], False
        for i, c in enumerate(part):
            if c != "/":
                out += c
                continue
            before = part[i - 1] if i else ""
            after  = part[i + 1] if i + 1 < len(part) else ""
            if before and _is_letter(before) and after and _is_letter(after):
                cuts.append(len(out))
            elif (before and _is_letter(before) and not after.isalnum()
                  and sum(x.isalpha() for x in out) >= 3):
                whole = True
            else:
                out += c
        out = out.replace(_REAL_SLASH, "/")
        clean.append(out)
        if cuts or whole:
            key, lead = _key(out)
            marks[key] = tuple(c - lead for c in cuts if 0 < c - lead < len(key))
    return "".join(clean), marks


def strip_marks(text: str) -> str:
    """A lyric line with its slash marks removed, as it is sung and shown."""
    return re.sub(r"\S+", lambda m: _read_marks(m.group())[0], text)


def read_marks(text: str, marks: dict) -> str:
    """
    strip_marks(), but also collects the marks into the dict given. The first
    marking of a word stands; a later, different one is reported and ignored,
    since one marking covers the whole song.
    """
    def one(m):
        clean, found = _read_marks(m.group())
        for key, cuts in found.items():
            if marks.setdefault(key, cuts) != cuts:
                print(f"  NOTE: {show(key, cuts)!r} is also marked as "
                      f"{show(key, marks[key])!r}; using the first for the whole song.")
        return clean
    return re.sub(r"\S+", one, text)


# ── Text helpers ──────────────────────────────────────────────────────────────

# Lookalikes for plain characters: curly and prime apostrophes, and the
# Cyrillic letters lyric sites plant to catch copying. Each maps to exactly one
# character, so positions in the word do not move.
_LOOKALIKE = str.maketrans("\u2019\u2018\u2032\u0430\u0435\u043e\u0440\u0441\u0443\u0445\u0456",
                           "'''aeopcyxi")


def _plain(text: str) -> str:
    """Lowercase, without accents or lookalikes, the same length as the input."""
    out = []
    for c in text:
        low = c.lower()
        base = unicodedata.normalize("NFD", low)[0] if len(low) == 1 else c
        out.append(base)
    return "".join(out).translate(_LOOKALIKE)


def _key(part: str) -> tuple[str, int]:
    """(lookup form of a word part, how many characters were trimmed in front)."""
    p = _plain(part)
    start = next((i for i, c in enumerate(p) if c.isalnum()), len(p))
    end   = len(p)
    while end > start and not p[end - 1].isalnum():
        end -= 1
    return p[start:end], start


def show(word: str, cuts: tuple) -> str:
    """'lucky', (3,) -> 'luc/ky'"""
    edges = [0, *cuts, len(word)]
    return "/".join(word[a:b] for a, b in zip(edges, edges[1:]))


# ── Word list ─────────────────────────────────────────────────────────────────

def load_word_list(path: Path = WORD_LIST_PATH) -> dict:
    """Your syllables.txt as {word: cuts}, or {} if there is none."""
    if not path.exists():
        return {}
    words = {}
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.split("#")[0].strip()
        for token in line.split():
            clean, marks = _read_marks(token)
            words.update(marks if marks else {_key(clean)[0]: ()})
    return words


def save_words(marks: dict, path: Path = WORD_LIST_PATH) -> list[str]:
    """
    Add marks the word list does not have yet, or has split differently, in
    which case the word's old line goes. Returns the lines added.
    """
    have = load_word_list(path)
    new  = {k: c for k, c in marks.items() if have.get(k) != c}
    if new:
        old = path.read_text(encoding="utf-8-sig") if path.exists() else (
            "# Your syllable splits, one word per line: Bal/en/ci/a/ga\n"
            "# A plain word is kept in one piece. A later line wins over an earlier one.\n")

        def replaced(line):
            return _key(strip_marks(line.split("#")[0].strip()))[0] in new

        lines = [l for l in old.splitlines() if not replaced(l)]
        lines += [show(k, c) for k, c in new.items()]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return [show(k, c) for k, c in new.items()]


def remember(marks: dict) -> None:
    """save_words(), reporting what was added. A failed write only warns: the
    song being worked on has its slashes either way."""
    try:
        added = save_words(marks)
    except OSError as e:
        print(f"  WARNING: could not update your word list ({e}).")
        return
    if added:
        print(f"  Added to your word list: {', '.join(added)} ({WORD_LIST_PATH})")
    elif marks:
        print("  This track's slashes are already in your word list.")


# ── Pronouncing dictionary ────────────────────────────────────────────────────

@functools.lru_cache(maxsize=1)
def _dictionary() -> dict:
    """The CMU dictionary as {word: [pronunciation, ...]}, each a list of phones."""
    if not DICT_PATH.exists():
        sys.exit(f"ERROR: pronouncing dictionary not found: {DICT_PATH}\n"
                 f"  It ships with the repository, in data/.")
    words = {}
    with open(DICT_PATH, encoding="utf-8") as f:
        for line in f:
            fields = line.split("#")[0].split()
            if fields:
                words.setdefault(re.sub(r"\(\d+\)$", "", fields[0]), []).append(fields[1:])
    return words


def _count(phones: list) -> int:
    """Syllables in a pronunciation: only vowel phones carry a stress digit."""
    return sum(p[-1].isdigit() for p in phones)


# A weak vowel before r or l that singers mostly swallow: diff'rent, fam'ly,
# us'ally. Not "-ing" words: remembering keeps all four.
_SWALLOWED_RE = re.compile(r"^..+?([^aeiouy][aeiou][rl][aeiouy]|ual)")
# "Fire" and "hour" endings, which the dictionary often counts as two syllables
# and singers mostly sing as one.
_ONE_BEAT_RE  = re.compile(r"(ire|ires|ired|our|ours|ower|oil)$")
_FIRE_RE      = re.compile(r"ire[sd]?$")


def _pronounce(word: str) -> list | None:
    """
    The pronunciation to use, or None if the dictionary lacks the word. Where
    it gives several, the first listed is used, except for the two kinds of
    word above, where the shortest is.
    """
    options = _dictionary().get(word)
    if not options:
        return None
    shortest = min(options, key=_count)
    if _ONE_BEAT_RE.search(word) or (_count(shortest) >= 2 and not word.endswith("ing")
                                     and _SWALLOWED_RE.search(word)):
        return shortest
    return options[0]


# ── Matching letters to sounds ────────────────────────────────────────────────
# The dictionary gives sounds, not positions in the spelling. _vowel_spans()
# finds the letters each vowel sound is spelled with, by the cheapest way to
# walk through the letters and the sounds together. The table lists the ways
# each sound is commonly spelled; anything else costs more, but still works.

_SPELLINGS = {
    "AA": "a o ah au ea e",
    "AE": "a au ai",
    "AH": "a e i o u ou oo ai ia io iou eo oe y ei ea au eau ie ah",
    "AO": "a o au aw ou oa augh ough oo",
    "AW": "ou ow ough au",
    "AY": "i y ie igh ye uy ai ei eye ig is eigh",
    "EH": "e ea a ai ie ay ei u eo",
    "ER": "er ir ur or ar ear r re our yr urr err irr orr arr ere ure eur",
    "EY": "a ai ay ei ey ea eigh e et ae au",
    "IH": "i y e ui ie u o a ee ea ei ai ia",
    "IY": "e ee ea y ie i ey ei eo ae ay",
    "OW": "o ow oa oe ough ou eau ew oo oh au",
    "OY": "oi oy",
    "UH": "oo u ou o",
    "UW": "oo u ue ew ou o ui ough oe ieu eu",
    "B": "b bb", "CH": "ch tch t c", "D": "d dd ed ld", "DH": "th the",
    "F": "f ff ph gh lf", "G": "g gg gh gu gue x", "HH": "h wh j",
    "JH": "j g dg dge d gg dj", "K": "c k ck ch cc q qu x kk cch que lk",
    "L": "l ll le el al il", "M": "m mm mb mn em lm",
    "N": "n nn kn gn ne en on pn mn", "NG": "ng n ngue", "P": "p pp",
    "R": "r rr wr rh re", "S": "s ss c sc st ce se ps z sw",
    "SH": "sh ti ci s ss ch si c sch t sci", "T": "t tt ed th te bt pt d ght",
    "TH": "th", "V": "v f ve vv", "W": "w wh u o", "Y": "y i j",
    "Z": "z s zz ss se x es", "ZH": "s si z g ge ti",
}
_SPELLINGS  = {k: set(v.split()) for k, v in _SPELLINGS.items()}
_VOWEL_SOUNDS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER",
                 "EY", "IH", "IY", "OW", "OY", "UH", "UW"}
_VOWELS     = set("aeiouy")


def _vowel_spans(word: str, phones: list) -> list[tuple]:
    """
    [(start, end, sound, stressed), ...] for each vowel sound, start and end
    being letter positions. start == end marks a vowel that is heard but not
    written, like the one before the n in "didn't".
    """
    sounds = [re.sub(r"\d", "", p) for p in phones]
    n, m   = len(word), len(sounds)

    @functools.lru_cache(maxsize=None)
    def walk(i, j):
        """Cheapest (cost, matches) from letter i and sound j to the end."""
        if i == n and j == m:
            return 0.0, ()
        best = (1e9, ())

        def consider(cost, next_i, next_j, match):
            nonlocal best
            tail_cost, tail = walk(next_i, next_j)
            if cost + tail_cost < best[0]:
                best = (cost + tail_cost, (match,) + tail)

        if j < m:
            s = sounds[j]
            for size in (4, 3, 2, 1):         # longer spellings slightly preferred
                if i + size <= n and word[i:i + size] in _SPELLINGS[s]:
                    # the e of "over" belongs to the vowel, not to a "ve"
                    takes_e = (s not in _VOWEL_SOUNDS and size > 1 and word[i + size - 1] == "e"
                               or s == "ER" and word[i] == "r")
                    consider(0.05 if takes_e else -0.01 * (size - 1),
                             i + size, j + 1, (j, i, i + size))
            if j + 1 < m and i < n:           # one letter, two sounds
                t = sounds[j + 1]
                if word[i] == "x" and s in ("K", "G") and t in ("S", "Z"):
                    consider(0.0, i + 1, j + 2, (j, i, i + 1))
                if word[i] in "uei" and s == "Y" and t in ("UW", "AH", "ER", "UH"):
                    for size in (1, 2, 3):
                        if size == 1 or word[i:i + size] in _SPELLINGS[t]:
                            if i + size <= n:
                                consider(0.05, i + size, j + 2, (j + 1, i, i + size))
                if word[i] == "o" and s == "W" and t == "AH":
                    consider(0.05, i + 1, j + 2, (j + 1, i, i + 1))
            # a sound with no letter, and a letter standing for an unlisted sound
            consider(1.2 if s in ("AH", "ER", "Y") else 2.0, i, j + 1, (j, i, i))
            if i < n:
                same_kind = (word[i] in _VOWELS) == (s in _VOWEL_SOUNDS)
                consider(2.5 if same_kind else 4.0, i + 1, j + 1, (j, i, i + 1))
        if i < n:                             # a silent letter
            cheap = word[i] == "e" or not word[i].isalpha()
            consider(0.6 if cheap else 1.3, i + 1, j, (None, i, i + 1))
        return best

    return [(a, b, sounds[j], phones[j][-1] in "12")
            for j, a, b in walk(0, 0)[1]
            if j is not None and sounds[j] in _VOWEL_SOUNDS]


# ── Spelling rules, for words not in the dictionary ───────────────────────────

def _vowel_spans_by_spelling(word: str) -> list[tuple]:
    """The same shape as _vowel_spans(), guessed from the letters alone."""
    spans = []
    for m in re.finditer(r"[aeiouy]+", word):
        a, b = m.span()
        if word[a] == "y" and a == 0 and b - a > 1:
            a += 1                            # y is a consonant in "you"
        if word[a] == "u" and a > 0 and word[a - 1] in "qg" and b - a > 1:
            a += 1                            # and u in "quit"
        group = word[a:b]
        if (len(group) >= 2 and group not in ("ai", "oi", "ei")
                and re.match(r"in[g']?$", word[b - 1:])):
            spans += [(a, b - 1), (b - 1, b)]        # go-ing, do-in'
        elif (group[:2] in ("ia", "io", "iu", "eo", "ua")
                and not re.search(r"[cstxg]$", word[:a])):
            spans += [(a, a + 1), (a + 1, b)]        # ra-di-o, but na-tion
        else:
            spans.append((a, b))
    if len(spans) > 1:                        # silent endings
        start = spans[-1][0]
        ending, before = word[start:], word[:start]
        if ((ending == "e" and not re.search(r"[^aeiouyrw]le$", word))
                or (ending == "es" and not re.search(r"(s|x|z|ch|sh|c|g)$", before))
                or (ending == "ed" and not re.search(r"[td]$", before))):
            spans.pop()
    return [(a, b, "", False) for a, b in spans]


# ── Placing the cuts ──────────────────────────────────────────────────────────

# Letter groups that spell one sound, and pairs that start a syllable together.
_UNITS  = ("tch", "dge", "sch", "ch", "sh", "th", "ph", "wh", "gh", "ck", "qu")
_ONSETS = ({a + b for a in "bcdfgkpt" for b in "lr"} - {"dl", "tl"}
           | {"thr", "shr", "chr"})


def _units(letters: str) -> list[str]:
    out, i = [], 0
    while i < len(letters):
        unit = next((u for u in _UNITS if letters.startswith(u, i)), letters[i])
        out.append(unit)
        i += len(unit)
    return out


@functools.lru_cache(maxsize=1)
def _hyphenator():
    import pyphen
    return pyphen.Pyphen(lang="en_US", left=1, right=2)


def _cut_between(word: str, left: tuple, right: tuple, hyphens: list) -> int:
    """
    Where to cut between two neighbouring vowels. pyphen's break is used where
    it offers one between them, which gives nev/er and fool/ing; the rules
    after it cover the many places where it offers none.
    """
    end, start = left[1], right[0]
    if left[2] == "ER" and word[end - 2:end] == "rr":
        end -= 1                              # wor/ry, not worr/y
    if (left[2] == "ER" and not left[3] and end == start and end - left[0] == 2
            and not _VOWELS & set(word[:left[0]])):
        return end - 1                        # a/round, di/rect
    letters = word[end:start]
    units   = _units(letters)

    if right[0] == right[1] and word[start:start + 1] == "n":
        return start                          # did/n't
    if (left[0] == 0 and word[0] == "a" and end == 1 and left[2] == "AH"
            and not left[3] and len(units) == 1):
        return 1                              # a/bout, a/round, a/lone
    offered = [p for p in hyphens if end <= p <= start]
    if offered:
        return offered[-1]
    if not letters:
        return start
    doubled = len(letters) == 2 and letters[0] == letters[1]
    if (re.match(r"ing?'?$", word[start:]) and start > 2 and word[:start] in _dictionary()
            and not (doubled and letters[0] not in "lsfz")):
        return start                          # pull/ing, but put/ting
    silent_e = re.search(r"e(?=[^aeiouy]+$)", letters)
    if silent_e and silent_e.start() > 0:
        return end + silent_e.end()           # some/where
    if letters in ("ck", "tch"):
        return end + 1                        # luc/ky, kit/chen
    if letters == "ght" and word[end - 1] == "i":
        return start                          # bright/er
    if len(units) == 1:
        return end                            # o/pen, ci/ty
    if "".join(units[-2:]) in _ONSETS and letters[-1] != letters[-2]:
        return start - len("".join(units[-2:]))
    return start - len(units[-1])


def _cuts_from_spans(word: str, spans: list) -> tuple:
    hyphens = _hyphenator().positions(word)
    cuts = {_cut_between(word, a, b, hyphens) for a, b in zip(spans, spans[1:])}
    return tuple(sorted(c for c in cuts if 0 < c < len(word)))


# ── Compounds, initials, numbers ──────────────────────────────────────────────

# any/thing, some/bo/dy: cut where the two words meet. Kept to short lists so
# that "together" is never read as to/get/her.
_FIRST  = set("any some my him her it our them one with in out up down day night home back "
              "mother god sun moon under over water train border low high".split())
_SECOND = set("thing body one way time times self selves side yard land house light more day "
              "night how what ever town ball room work man men stone port fall line up down out "
              "in back fuck fucker fuckin fuckin' fucking damn board wood head hood boy girl "
              "where".split())
_SUFFIXES = ("ment", "ments", "ful", "fully", "less", "ness", "ly")

_LETTER_NAMES = dict(zip("abcdefghijklmnopqrstuvxyz", (
    "EY|B IY|S IY|D IY|IY|EH F|JH IY|EY CH|AY|JH EY|K EY|EH L|EH M|EH N|OW|P IY|K Y UW|"
    "AA R|EH S|T IY|Y UW|V IY|EH K S|W AY|Z IY").split("|")))


def _is_initials(word: str) -> bool:
    """
    True for a word in capitals that is said letter by letter: TV, FBI, NYC.
    Only the dictionary's first pronunciation counts, since "am" and "us" are
    listed as initials too, further down.
    """
    if not 2 <= len(word) <= 5 or not all(c in _LETTER_NAMES for c in word):
        return False
    options = _dictionary().get(word)
    if not options:
        return len(word) <= 4
    return re.sub(r"\d", "", " ".join(options[0])) == " ".join(_LETTER_NAMES[c] for c in word)


def _compound(word: str) -> int | None:
    """Where two dictionary words meet in one the dictionary lacks."""
    known = _dictionary()
    spots = [i for i in range(4, len(word) - 3) if word[:i] in known and word[i:] in known]
    return max(spots, key=lambda i: min(i, len(word) - i)) if spots else None


# ── The splitter ──────────────────────────────────────────────────────────────

class Splitter:
    """
    Splits words for one song. marks are the song's own slashes (read_marks),
    word_list the personal list. Words that came down to the spelling rules
    are collected in .guessed, as {word: split}.
    """

    def __init__(self, marks: dict | None = None, word_list: dict | None = None):
        built_in = {}
        for entry in BUILT_IN:
            built_in.update(_read_marks(entry)[1])
        self.known   = {**built_in, **(word_list or {}), **(marks or {})}
        self.guessed = {}

    def split(self, word: str) -> list[str]:
        """
        'capturing' -> ['cap', 'tur', 'ing']. The pieces always join back into
        the word exactly as given. Hyphens and dashes end a piece and stay on it.
        """
        pieces = []
        for part in _PART_RE.findall(word):
            key, lead = _key(part)
            if not key:                       # punctuation: keep it on the piece before
                if pieces:
                    pieces[-1] += part
                else:
                    pieces.append(part)
                continue
            stutter = part[-1] in _JOINERS and len(key) <= 2 and key not in self.known
            cuts  = () if stutter else self._cuts(key, part[lead:])
            edges = [0, *(lead + c for c in cuts), len(part)]
            pieces += [part[a:b] for a, b in zip(edges, edges[1:])]
        if len(pieces) > 1 and not _key(pieces[0])[0]:
            pieces[:2] = [pieces[0] + pieces[1]]
        return pieces or [word]

    def _cuts(self, key: str, original: str) -> tuple:
        """key is the lookup form, original the same letters as written."""
        if key in self.known:
            return self.known[key]
        if key.endswith("in") and _plain(original[len(key):]).startswith("'"):
            cuts = self._look_up(key + "g")   # bein' is being, not the name Bein
            if cuts is not None:
                return cuts
        if re.search(r"\d", key):             # i8, 15: a piece per character, but 3rd, 90s
            if key in ("10", "12"):
                return ()
            ending = re.search(r"(?<=\d)(s|st|nd|rd|th)$", key)
            stop   = ending.start() if ending else len(key)
            return tuple(i for i in range(1, stop) if key[i].isalnum())
        if re.fullmatch(r"([a-z]\.)+[a-z]", key):       # l.a, u.s.a
            return tuple(range(2, len(key), 2))
        if not re.fullmatch(r"[a-z']+", key):
            return ()
        if original[:len(key)].isupper() and _is_initials(key):
            return tuple(range(1, len(key)))
        cuts = self._look_up(key)
        if cuts is None:
            cuts = self._stretched(key)
        if cuts is None:
            cuts = self._guess(key)
            self.guessed[key] = show(key, cuts)
        return cuts

    def _look_up(self, key: str) -> tuple | None:
        """Cuts for a word the dictionary knows, in this or a close form."""
        if key in self.known:
            return self.known[key]
        for i in range(2, len(key) - 1):
            if key[:i] in _FIRST and key[i:] in _SECOND:
                return self._join(key, i)
        phones = _pronounce(key)
        if phones:
            if _count(phones) < 2 or not _VOWELS & set(key):
                return ()                     # one beat, or an abbreviation (Mr, St)
            spans = _vowel_spans(key, phones)
            if _FIRE_RE.search(key) and [x[2] for x in spans[-2:]] == ["AY", "ER"]:
                spans.pop()                   # tired is one beat, en/tire two
            return _cuts_from_spans(key, spans)
        if key.endswith(("in", "in'")):       # trappin, trappin' -> trapping
            stem = key.rstrip("'")
            cuts = self._look_up(stem + "g")
            if cuts is not None:
                return tuple(c for c in cuts if c < len(stem))
        if key.endswith("'s"):
            return self._look_up(key[:-2])
        if key.endswith("s") and not re.search(r"(s|x|z|h|c|g)es$|ss$", key):
            return self._look_up(key[:-1])
        for suffix in _SUFFIXES:              # words like "gratefulness"
            stem = key[:-len(suffix)]
            if key.endswith(suffix) and len(stem) > 2 and stem in _dictionary():
                return self._join(key, len(stem))
        return None

    def _stretched(self, key: str) -> tuple | None:
        """Cuts for a drawn-out word (agaaain, noooo), found from the plain one."""
        for keep in (1, 2):
            short, origin = "", []
            for m in re.finditer(r"(.)\1*", key):
                run = len(m.group())
                for k in range(run if run < 3 else keep):
                    short += m.group(1)
                    origin.append(m.start() + k)
            if short == key:
                return None
            cuts = self._look_up(short)
            if cuts is not None:
                return tuple(origin[c] for c in cuts)
        return None

    def _guess(self, key: str) -> tuple:
        if not _VOWELS & set(key):            # hmm, shh
            return ()
        spot = _compound(key)
        if spot:
            return self._join(key, spot)
        return _cuts_from_spans(key, _vowel_spans_by_spelling(key))

    def _join(self, key: str, spot: int) -> tuple:
        """The cuts of a word made of two, split at spot."""
        left, right = key[:spot], key[spot:]
        a = self._look_up(left)
        b = self._look_up(right)
        a = self._guess(left)  if a is None else a
        b = self._guess(right) if b is None else b
        return (*a, spot, *(spot + c for c in b))


# ── Command line ──────────────────────────────────────────────────────────────

def _lyric_lines(path: Path) -> list[str]:
    lines = [raw.strip() for raw in path.read_text(encoding="utf-8-sig").splitlines()]
    return [l for l in lines if l and not l.startswith("#") and not re.fullmatch(r"\[.+\]", l)]


def main() -> None:
    args = sys.argv[1:]
    if args[:1] == ["--words"] and len(args) > 1:
        marks = {}
        text  = read_marks(" ".join(args[1:]), marks)
        s     = Splitter(marks, load_word_list())
        print("  ".join("/".join(s.split(w)) for w in text.split()))
        return
    save = "--save" in args
    args = [a for a in args if a != "--save"]
    if len(args) != 1 or args[0].startswith("-"):
        print(__doc__)
        sys.exit(1)

    lyrics = get_track_path(args[0], "lyr.txt")
    if not lyrics.exists():
        sys.exit(f"ERROR: Lyrics file not found: {lyrics}")
    marks = {}
    lines = [read_marks(l, marks) for l in _lyric_lines(lyrics)]

    if save:
        remember(marks)
        if not marks:
            print("  No slashes in this track's lyrics, so nothing to add.")
        return

    s = Splitter(marks, load_word_list())
    for line in lines:
        print("  " + " ".join("/".join(s.split(w)) for w in line.split()))
    if s.guessed:
        print("\nNot in the dictionary, so split by spelling rules. Worth a look:")
        print("  " + ", ".join(s.guessed.values()))
    print("\nTo change a split, type slashes into the word once in _lyr.txt.")


if __name__ == "__main__":
    main()
