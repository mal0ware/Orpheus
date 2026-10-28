"""Do new lyrics fit a section's melody? (2026-10-28, re-singing one section.)

The owner rewrites lyrics a lot, and a line YuE2 sings well has one note per syllable and keeps
its rhyme where the melody puts it. So before a section is re-sung, each new line is checked
against the notes its old line had:

- syllables: words the sheet already splits (its ``syllables``) are counted as the sheet does;
  other words by spelling rules (vowel groups, a silent final e, -ed and -es, consonant + le,
  contractions). An estimate: it says so where it guessed.
- rhyme: lines whose old last words rhymed should still rhyme. A spelling-based rhyme key (the
  last stressed vowel sound and what follows, through common spellings: "eight" / "rotate",
  "window" / "low") says ``rhyme``, ``near`` (same vowel) or ``no``. A hint for the owner's ear.
- a fitting proposal: one syllable more than notes splits the line's longest note (not its last,
  which carries the rhyme) into two of the same pitch; one fewer merges its two shortest
  neighbours. The proposal is returned, never written: the owner decides.

Pure: no REAPER, no files.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from orpheus_mcp.models import LeadSheet, LeadSheetSection
from orpheus_mcp.theory.melody import DURATIONS

_VOWELS = "aeiouy"
_WORD = re.compile(r"[A-Za-z][A-Za-z']*")
# contraction stems whose n't adds no syllable (don't, won't, can't, ain't, aren't, weren't)
_NT_ONE = {"do", "wo", "ca", "ai", "are", "were", "sha"}
_EXCEPTIONS = {  # words spelling rules get wrong, as sung
    "every": 2, "everyone": 3, "everybody": 4, "evening": 2, "hour": 1, "hours": 1, "our": 1,
    "fire": 1, "tired": 1, "being": 2, "seeing": 2, "going": 2, "doing": 2, "poem": 2,
    "quiet": 2, "lion": 2, "piano": 3, "video": 3, "radio": 3, "idea": 3, "real": 1,
    "people": 2, "maybe": 2, "somewhere": 2, "someone": 2, "something": 2, "sometimes": 2,
    "forever": 3, "beautiful": 3, "family": 3, "different": 3, "business": 2, "orange": 2,
    "sandwich": 2, "coffee": 2, "camel": 2, "cities": 2, "city": 2, "minute": 2, "button": 2,
}


def _clean(word: str) -> str:
    return re.sub(r"[^a-z']", "", word.lower().replace("’", "'"))


def count_syllables(word: str) -> int:
    """Syllables in one word by spelling rules (an estimate)."""
    w = _clean(word)
    if not w.strip("'"):
        return 0
    if w.endswith("n't") or (w.endswith("nt") and w[:-2] in _NT_STEMS):
        stem = w[:-3] if w.endswith("n't") else w[:-2]
        return max(1, count_syllables(stem)) if stem in _NT_ONE else count_syllables(stem) + 1
    w = re.sub(r"'(s|d|ll|re|ve|m)$", "", w).replace("'", "")
    if w in _EXCEPTIONS:
        return _EXCEPTIONS[w]
    if w.endswith("s") and w[:-1] in _EXCEPTIONS:
        return _EXCEPTIONS[w[:-1]]
    n = len(re.findall(r"[aeiouy]+", w[1:] if w.startswith("y") and len(w) > 1 else w))
    if w.startswith("y") and len(w) > 1 and w[1] in "aeiou":
        n += 0  # "you", "yes": the y is a consonant, the vowel group after it counts once
    if n > 1:
        if w.endswith("e") and not w.endswith(("ee", "ye", "oe")):
            if not (w.endswith("le") and len(w) > 2 and w[-3] not in _VOWELS):
                n -= 1  # silent e (make, rotate), but consonant + le is sung (little, table)
        elif (w.endswith("ed") and len(w) > 3 and w[-3] not in "td" and w[-3] not in _VOWELS
              and not (w.endswith("led") and len(w) > 4 and w[-4] not in _VOWELS + "l")):
            n -= 1  # turned, followed (not waited, and not shuffled: consonant + led is sung)
        elif (w.endswith("es") and len(w) > 3 and w[-3] not in _VOWELS
              and not w.endswith(("ses", "xes", "zes", "ches", "shes", "ges", "ces"))):
            n -= 1  # makes, times (not boxes)
    return max(1, n)


def _split_word(word: str, n: int) -> list[str]:
    """A word as ``n`` syllable pieces for the sheet's ``syllables`` (cut before a consonant that
    starts a vowel group; only the count matters to YuE2, the pieces to the guide)."""
    if n <= 1:
        return [word]
    cuts = [m.start() for m in re.finditer(r"[^aeiouyAEIOUY'][aeiouyAEIOUY]", word)
            if m.start() > 0]
    cuts = cuts[:n - 1]
    while len(cuts) < n - 1:  # not enough consonants to cut at: share the rest evenly
        cuts.append(min(len(word) - 1, (cuts[-1] if cuts else 0) + 1))
    pieces, last = [], 0
    for c in sorted(set(cuts)):
        if c > last:
            pieces.append(word[last:c])
            last = c
    pieces.append(word[last:])
    while len(pieces) < n:
        pieces.append("_")
    return pieces[:n]


def words(text: str) -> list[str]:
    """A lyric line's words, lower case, without punctuation or apostrophes."""
    return [_clean(w).replace("'", "") for w in _WORD.findall(text)]


def syllable_words(syllables: str) -> list[str]:
    """The words a ``syllables`` string spells ("side- ways the" -> sideways, the)."""
    out, cur = [], ""
    for token in syllables.split():
        if token == "_":
            continue
        cur += token.rstrip("-")
        if not token.endswith("-"):
            out.append(_clean(cur).replace("'", ""))
            cur = ""
    return out


def known_words(sheet: LeadSheet) -> dict[str, list[str]]:
    """Every word the sheet already splits into syllables (``syllables``: "side-ways"), so a
    rewrite counts them as the melody was written."""
    out: dict[str, list[str]] = {}
    for sec in sheet.sections:
        parts: list[str] = []  # a word runs over tokens ending in "-": "ev- ery- one's"
        for token in (sec.syllables or "").split():
            if token == "_":
                continue
            pieces = [p for p in token.split("-") if p]
            parts += pieces
            if not token.endswith("-") and parts:
                out.setdefault(_clean("".join(parts)).replace("'", ""), parts)
                parts = []
    return out


def line_syllables(line: str, known: dict[str, list[str]] | None = None
                   ) -> tuple[list[str], list[str]]:
    """A lyric line as syllable tokens for ``syllables`` ("side- ways" style, one token per
    note) and the words that were counted by rule rather than from the sheet."""
    tokens, guessed = [], []
    for word in _WORD.findall(line):
        key = _clean(word).replace("'", "")
        parts = (known or {}).get(key)
        if parts is not None and len("".join(parts)) == len(word):
            pieces, at = [], 0  # the sheet's cuts, in this word's own spelling and case
            for p in parts:
                pieces.append(word[at:at + len(p)])
                at += len(p)
            parts = pieces
        if parts is None:
            parts = _split_word(word, count_syllables(word))
            if len(parts) > 1 or key not in ("a", "i"):
                guessed.append(word)
        tokens += [p + "-" for p in parts[:-1]] + [parts[-1]]
    return tokens, guessed


# --------------------------------------------------------------------------- rhyme

_LONG = {"a": "EY", "e": "IY", "i": "AY", "o": "OW", "u": "UW", "y": "AY"}
_SHORT = {"a": "AE", "e": "EH", "i": "IH", "o": "AA", "u": "AH", "y": "IH"}
_DIGRAPH = [  # (spelling, sound), longest first where they overlap
    ("eigh", "EY"), ("ough", "OW"), ("augh", "AO"), ("igh", "AY"), ("ai", "EY"), ("ay", "EY"),
    ("ey", "EY"), ("ee", "IY"), ("ea", "IY"), ("ie", "IY"), ("ei", "IY"), ("oa", "OW"),
    ("oe", "OW"), ("oo", "UW"), ("ou", "AW"), ("ow", "AW"), ("oi", "OY"), ("oy", "OY"),
    ("au", "AO"), ("aw", "AO"), ("ue", "UW"), ("ew", "UW"), ("ui", "UW"),
]
_OW_LONG = ("own", "ow", "owl", "owed", "ows")  # low, own: OW (now, crowd: AW)
_ODD_VOWEL = {  # spellings that say another vowel: (sound, ending)
    "break": ("EY", "K"), "steak": ("EY", "K"), "great": ("EY", "T"), "heart": ("AA", "RT"),
    "hearth": ("AA", "RTH"), "love": ("AH", "V"), "above": ("AH", "V"), "glove": ("AH", "V"),
    "dove": ("AH", "V"), "come": ("AH", "M"), "some": ("AH", "M"), "done": ("AH", "N"),
    "one": ("AH", "N"), "none": ("AH", "N"), "gone": ("AO", "N"), "said": ("EH", "D"),
    "again": ("EH", "N"), "been": ("IH", "N"), "move": ("UW", "V"), "prove": ("UW", "V"),
    "lose": ("UW", "Z"), "who": ("UW", ""), "do": ("UW", ""), "to": ("UW", ""),
    "two": ("UW", ""), "you": ("UW", ""), "through": ("UW", ""), "eye": ("AY", ""),
    "bye": ("AY", ""), "buy": ("AY", ""), "are": ("AA", "R"),
}
# stems that take a contraction n't written without its apostrophe ("dont", "isnt")
_NT_STEMS = {"do", "does", "did", "is", "was", "could", "would", "should", "has", "have",
             "had", "must", "need", "are", "were", "wo", "ca", "ai"}
_AW_WORDS = {"now", "how", "cow", "wow", "allow", "vow", "brow", "plow", "somehow"}
_WEAK = ("ing", "ed", "er", "en", "el", "es", "est", "ers")


def _sound(group: str, after: str, word_end: bool) -> str:
    g = group
    if g.endswith("ea") and after.startswith(("d", "th", "lth", "lt", "nt", "ven", "vy")):
        return "EH"  # breath, head, health, heavy
    for spell, snd in _DIGRAPH:
        if g == spell or (len(g) > len(spell) and g.endswith(spell)):
            return snd
    v = g[-1]
    if after.endswith("e") and len(after) == 2 and after[0] not in _VOWELS:
        return _LONG.get(v, _SHORT.get(v, v.upper()))  # magic e: make, time, rotate
    if word_end:  # an open final vowel: go, me, my, city
        return {"o": "OW", "e": "IY", "y": "IY", "a": "AH", "i": "IY", "u": "UW"}.get(v, v)
    if v == "a" and after.startswith(("ll", "lk", "lt")):
        return "AO"  # all, tall, hall
    if v == "a" and after.startswith("r") and not after.startswith("rr"):
        return "AA"  # car, apart
    if v == "o" and after.startswith(("ld", "lt", "st")):
        return "OW"  # old, most
    if v == "i" and after.startswith(("nd", "ld")):
        return "AY"  # find, wild
    return _SHORT.get(v, v.upper())


def rhyme_key(word: str) -> tuple[str, str]:
    """(vowel sound, what follows) of a word's last stressed syllable, from its spelling."""
    w = re.sub(r"'(s|d|ll|re|ve|m|t)$", "", _clean(word)).replace("'", "")
    if not w:
        return ("", "")
    if w in _AW_WORDS:
        return ("AW", "")
    if w.endswith(("ower", "owers", "our", "ours")) and w not in ("four", "your", "pour"):
        return ("AW", "R")  # flowers, hour, our
    stem = w
    for weak in sorted(_WEAK, key=len, reverse=True):  # ended, intending: rhyme before the ending
        if stem.endswith(weak) and count_syllables(stem) > 1 and len(stem) > len(weak) + 1:
            stem = stem[:-len(weak)]
            break
    if stem in _ODD_VOWEL:
        snd, tail = _ODD_VOWEL[stem]
        return (snd, tail)
    if stem.endswith("ye") or (stem.endswith("y") and len(stem) > 1
                               and stem[-2] not in _VOWELS and count_syllables(stem) == 1):
        return ("AY", "")  # sky, my, goodbye (a final y in a longer word is IY: city)
    groups = list(re.finditer(r"[aeiouy]+(?:gh|w)?", stem))  # eigh, igh, ow, ew read as one
    if not groups:
        return ("", stem)
    last = groups[-1]
    if (last.group() == "e" and last.end() == len(stem) and len(groups) > 1
            and count_syllables(stem) < len(groups)):
        last = groups[-2]  # a silent final e: rhyme on the vowel before
    after = stem[last.end():]
    if last.group().endswith("ow") and (stem.endswith(_OW_LONG) or after == ""):
        snd = "OW"
    else:
        snd = _sound(last.group(), after, last.end() == len(stem))
    tail = re.sub(r"e$", "", after) if len(after) == 2 and after.endswith("e") else after
    tail = {"ght": "T", "ck": "K", "ke": "K", "ce": "S", "ph": "F", "dge": "J"}.get(tail, tail)
    tail = re.sub(r"(.)\1+", r"\1", tail.upper())
    return (snd, tail)


def rhymes(a: str, b: str) -> str:
    """"rhyme" (same vowel sound and ending), "near" (same vowel sound) or "no"."""
    ka, kb = rhyme_key(a), rhyme_key(b)
    if not ka[0] or not kb[0]:
        return "no"
    if ka == kb:
        return "rhyme"
    if ka[0] == kb[0]:
        return "near"
    return "no"


# --------------------------------------------------------------------------- fitting

_BEATS = {v: k for k, v in DURATIONS.items()}  # 1.0 -> "q"
_SPLIT = {4.0: (2.0, 2.0), 2.0: (1.0, 1.0), 1.0: (0.5, 0.5), 0.5: (0.25, 0.25),
          3.0: (2.0, 1.0), 1.5: (1.0, 0.5), 0.75: (0.5, 0.25), 6.0: (4.0, 2.0)}


def _dur_token(beats: float) -> str | None:
    for b, name in _BEATS.items():
        if abs(b - beats) < 1e-9:
            return name
        if abs(b * 1.5 - beats) < 1e-9:
            return name + "."
    return None


def _parse_dur(tok: str) -> float:
    d = tok.split(":")[1]
    return DURATIONS[d[0]] * (1.5 if d.endswith(".") else 1.0)


@dataclass
class LineFit:
    line: int  # 1-based
    text: str
    syllables: int
    notes: int  # notes the old line had
    guessed: list[str]  # words counted by rule
    rhyme_word: str
    partner: int | None = None  # the line it rhymed with before
    rhyme: str | None = None  # rhyme / near / no, with the partner's new last word
    change: str = ""  # what the proposal does to the line's notes

    @property
    def fits(self) -> bool:
        return self.syllables == self.notes


@dataclass
class SectionFit:
    section: str
    lines: list[LineFit]
    melody: str | None  # proposed melody tokens (None when it can't be fitted)
    syllables: str | None
    lyrics: list[str]
    warnings: list[str] = field(default_factory=list)

    @property
    def fits(self) -> bool:
        return all(ln.fits for ln in self.lines)

    @property
    def fitted(self) -> bool:
        return self.melody is not None


def _line_groups(sec: LeadSheetSection) -> list[list[str]]:
    """The section's melody tokens, cut where each old lyric line starts (rests stay with the
    line before them)."""
    tokens = (sec.melody or "").split()
    syl = [s for s in (sec.syllables or "").split()]
    words_per_line = [len(_WORD.findall(ln)) for ln in sec.lyrics]
    # syllable tokens -> word index: a word ends on a token without a trailing "-"
    word_of_note, w = [], 0
    for s in syl:
        word_of_note.append(w)
        if s != "_" and not s.endswith("-"):
            w += 1
    first_word, starts = 0, []
    for n in words_per_line:
        starts.append(first_word)
        first_word += n
    groups: list[list[str]] = [[] for _ in sec.lyrics]
    line, note = 0, 0
    for tok in tokens:
        if tok.startswith(("r:", "R:")):
            groups[line].append(tok)
            continue
        wi = word_of_note[note] if note < len(word_of_note) else first_word
        while line + 1 < len(starts) and wi >= starts[line + 1]:
            line += 1
        groups[line].append(tok)
        note += 1
    return groups


def _refit(group: list[str], want: int) -> tuple[list[str] | None, str]:
    """``group`` (one line's tokens) with ``want`` notes: split the longest or merge the two
    shortest neighbouring notes, never the line's last note."""
    toks = list(group)
    notes = [i for i, t in enumerate(toks) if not t.startswith(("r:", "R:"))]
    if len(notes) == want:
        return toks, ""
    did = []
    while len(notes) < want:
        movable = notes[:-1] if len(notes) > 1 else notes
        cands = [(_parse_dur(toks[i]), -i, i) for i in movable
                 if _parse_dur(toks[i]) in _SPLIT]
        if not cands:
            return None, "no note in the line is long enough to split"
        _d, _neg, i = max(cands)
        pitch = toks[i].split(":")[0]
        a, b = _SPLIT[_parse_dur(toks[i])]
        ta, tb = _dur_token(a), _dur_token(b)
        if ta is None or tb is None:
            return None, "a split note's length can't be written"
        toks[i:i + 1] = [f"{pitch}:{ta}", f"{pitch}:{tb}"]
        did.append(f"split a {_dur_token(a + b)} {pitch} in two")
        notes = [k for k, t in enumerate(toks) if not t.startswith(("r:", "R:"))]
    while len(notes) > want:
        pairs = [(_parse_dur(toks[i]) + _parse_dur(toks[j]), i, j)
                 for i, j in zip(notes[:-2], notes[1:-1], strict=True) if j == i + 1
                 and _dur_token(_parse_dur(toks[i]) + _parse_dur(toks[j])) is not None]
        if not pairs:
            return None, "no two neighbouring notes merge into a length that can be written"
        total, i, j = min(pairs)
        pitch = toks[i].split(":")[0]
        toks[i:j + 1] = [f"{pitch}:{_dur_token(total)}"]
        did.append(f"merged two notes into one {_dur_token(total)} {pitch}")
        notes = [k for k, t in enumerate(toks) if not t.startswith(("r:", "R:"))]
    return toks, "; ".join(did)


def fit_section(sheet: LeadSheet, section: str, lyrics: list[str]) -> SectionFit:
    """New ``lyrics`` for ``section`` against its melody, line by line, with a proposal that
    fits them (see the module docstring)."""
    sec = next((s for s in sheet.sections if s.name.casefold() == section.casefold()), None)
    if sec is None:
        raise ValueError(f"no section named {section!r}")
    if not sec.melody or not sec.syllables or not sec.lyrics:
        raise ValueError(f"{sec.name} needs its melody, syllables and old lyrics to fit new "
                         "words to")
    if len(lyrics) != len(sec.lyrics):
        raise ValueError(f"{sec.name} has {len(sec.lyrics)} lines; give {len(sec.lyrics)} new "
                         "lines (one per old line, so each keeps its notes)")
    known = known_words(sheet)
    groups = _line_groups(sec)
    old_last = [(_WORD.findall(ln) or [""])[-1] for ln in sec.lyrics]
    new_last = [(_WORD.findall(ln) or [""])[-1] for ln in lyrics]
    # the old rhyme pairs (AABB or ABAB): true rhymes claimed first, then near ones
    quality = {"rhyme": 2, "near": 1, "no": 0}
    cands = sorted(((quality[rhymes(old_last[i], old_last[j])], -i, -(j - i), i, j)
                    for i in range(len(old_last))
                    for j in range(i + 1, min(i + 3, len(old_last)))), reverse=True)
    partner: dict[int, int] = {}
    for q, _ni, _nd, i, j in cands:
        if q and i not in partner and j not in partner:
            partner[i], partner[j] = j, i
    lines: list[LineFit] = []
    melody: list[str] | None = []  # None once a line can't be fitted
    syl_out: list[str] = []
    warnings: list[str] = []
    for i, (text, group) in enumerate(zip(lyrics, groups, strict=True)):
        tokens, guessed = line_syllables(text, known)
        notes = sum(1 for t in group if not t.startswith(("r:", "R:")))
        fit = LineFit(i + 1, text, len(tokens), notes, guessed, new_last[i])
        if i in partner:
            fit.partner = partner[i] + 1
            fit.rhyme = rhymes(new_last[i], new_last[partner[i]])
        refit, change = _refit(group, len(tokens))
        fit.change = change
        if refit is None:
            warnings.append(f"line {i + 1} ({len(tokens)} syllables, {notes} notes): {change}; "
                            "change the words or the melody by hand")
            melody = None
        elif melody is not None:
            melody += refit
        syl_out += tokens
        lines.append(fit)
        if fit.rhyme == "no":
            warnings.append(f"line {i + 1} ends on '{new_last[i]}', which may not rhyme with "
                            f"line {fit.partner}'s '{new_last[partner[i]]}' (it did before)")
    return SectionFit(sec.name, lines, " ".join(melody) if melody is not None else None,
                      " ".join(syl_out), list(lyrics), warnings)
