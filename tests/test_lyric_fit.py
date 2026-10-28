"""Do new lyrics fit a section's melody (2026-10-28)? Syllables, rhymes and the fitting proposal,
on the "Attention, Please" sections the owner wrote and sung."""

from __future__ import annotations

import pytest

from orpheus_mcp.models import LeadSheet
from orpheus_mcp.notation import lyric_fit as lf
from orpheus_mcp.notation.leadsheet import resolve_lead_sheet

CHORUS = {  # call and response, every answer's rhyme held on beat 3
    "name": "Chorus 1", "bars": 8, "chart": "Ab | Eb | Bb | Cm | Ab | Eb | Bb | Abm",
    "lyrics": ["Attention, please - I'm the boy by the window",
               "Attention, please - I've been here since the sun was low",
               "Attention, please - you don't have to say hello",
               "Attention, please - I'll be here, I won't go"],
    "melody": ("Eb3:e G3:q. Bb3:e Bb3:q. Bb3:s Bb3:s C4:e Bb3:s G3:s Bb3:e G3:h "
               "Eb3:e G3:q. Bb3:e Bb3:q. Bb3:s Bb3:s C4:e Bb3:s G3:s Bb3:s Bb3:s G3:h "
               "Eb3:e G3:q. Bb3:e Bb3:q. Bb3:s Bb3:s Eb4:e C4:s Bb3:s C4:e Bb3:h "
               "Eb3:e G3:q. Bb3:e Bb3:q. Ab3:s Ab3:s B3:e Ab3:e Ab3:e Eb3:h"),
    "syllables": ("At- ten- tion please I'm the boy by the win- dow "
                  "At- ten- tion please I've been here since the sun was low "
                  "At- ten- tion please you don't have to say hel- lo "
                  "At- ten- tion please I'll be here I won't go"),
}
VERSE = {
    "name": "Verse 1", "bars": 2, "chart": "Eb | Gm",
    "lyrics": ["Sun comes in sideways through the pillars at eight",
               "Dust in the light like it's snowing inside"],
    "melody": ("G3:e G3:s F3:s G3:s Bb3:s G3:s F3:s G3:e F3:s Eb3:s Eb3:q "
               "Bb3:e G3:s G3:s D4:e C4:s Bb3:s Bb3:e G3:s F3:s G3:q"),
    "syllables": ("Sun comes in side- ways through the pil- lars at eight "
                  "Dust in the light like it's snow- ing in- side"),
}


def _sheet(*sections) -> LeadSheet:
    return LeadSheet.model_validate({"key": "Eb", "tempo_bpm": 86,
                                     "sections": [dict(s) for s in sections]})


@pytest.mark.parametrize(("word", "n"), [
    ("eight", 1), ("rotate", 2), ("everyone's", 3), ("leaving", 2), ("followed", 2),
    ("flowers", 2), ("turned", 1), ("waited", 2), ("shuffled", 2), ("called", 1),
    ("doesn't", 2), ("isn't", 2), ("don't", 1), ("won't", 1), ("company", 3),
    ("unattended", 4), ("intended", 3), ("little", 2), ("makes", 1), ("boxes", 2),
    ("hello", 2), ("window", 2), ("attention", 3), ("tomorrow", 3), ("isnt", 2),
    ("hour", 1), ("every", 2), ("the", 1), ("I'm", 1), ("you'd", 1),
])
def test_syllables_by_spelling(word, n):
    assert lf.count_syllables(word) == n


@pytest.mark.parametrize(("a", "b", "verdict"), [
    ("eight", "rotate", "rhyme"), ("inside", "side", "rhyme"), ("crowd", "around", "near"),
    ("flowers", "hour", "rhyme"), ("window", "low", "rhyme"), ("hello", "go", "rhyme"),
    ("left", "left", "rhyme"), ("up", "cup", "rhyme"), ("break", "make", "rhyme"),
    ("tall", "hall", "rhyme"), ("me", "company", "rhyme"), ("fine", "time", "near"),
    ("isn't", "listen", "near"), ("unattended", "intended", "rhyme"), ("breath", "left", "near"),
    ("still", "will", "rhyme"), ("day", "way", "rhyme"), ("now", "how", "rhyme"),
    ("now", "low", "no"), ("night", "light", "rhyme"), ("heart", "apart", "rhyme"),
    ("love", "above", "rhyme"), ("sky", "goodbye", "rhyme"), ("window", "eight", "no"),
])
def test_rhymes_by_spelling(a, b, verdict):
    assert lf.rhymes(a, b) == verdict


def test_the_lyrics_a_melody_was_written_for_fit_it():
    sheet = _sheet(CHORUS, VERSE)
    for sec in (CHORUS, VERSE):
        fit = lf.fit_section(sheet, sec["name"], sec["lyrics"])
        assert fit.fits and fit.warnings == []
        assert fit.melody == sec["melody"] and fit.syllables == sec["syllables"]
    pairs = {(ln.line, ln.partner, ln.rhyme) for ln in lf.fit_section(
        sheet, "Chorus 1", CHORUS["lyrics"]).lines}
    assert pairs == {(1, 2, "rhyme"), (2, 1, "rhyme"), (3, 4, "rhyme"), (4, 3, "rhyme")}


def test_a_line_one_syllable_longer_splits_a_note_and_keeps_the_rhyme_note():
    sheet = _sheet(CHORUS)
    new = list(CHORUS["lyrics"])
    new[2] = "Attention, please - you never have to say hello"  # 12 for 11 notes
    fit = lf.fit_section(sheet, "Chorus 1", new)
    line = fit.lines[2]
    assert (line.syllables, line.notes, line.fits) == (12, 11, False)
    assert "split" in line.change
    assert fit.fitted and fit.warnings == []
    resolved, warnings = resolve_lead_sheet(_sheet(dict(CHORUS, lyrics=new, melody=fit.melody,
                                                        syllables=fit.syllables)))
    assert not any("notes but" in w or "runs past" in w for w in warnings)
    notes = resolved.sections[0].melody_notes
    assert len(notes) == 45 and notes[-1].syllable == "go"
    hello = [n for n in notes if n.syllable == "lo"][0]  # the rhyme still on beat 3 of bar 6
    assert hello.start_beat == pytest.approx(5 * 4 + 2) and hello.duration_beats == 2.0


def test_a_line_one_syllable_shorter_merges_two_notes():
    sheet = _sheet(VERSE)
    new = ["Sun comes in sideways past pillars at eight", VERSE["lyrics"][1]]  # 10 for 11
    fit = lf.fit_section(sheet, "Verse 1", new)
    assert (fit.lines[0].syllables, fit.lines[0].notes) == (10, 11)
    assert "merged" in fit.lines[0].change and fit.fitted
    resolved, _w = resolve_lead_sheet(_sheet(dict(VERSE, lyrics=new, melody=fit.melody,
                                                  syllables=fit.syllables)))
    notes = resolved.sections[0].melody_notes
    assert len(notes) == 20
    assert [n.syllable for n in notes][:10][-1] == "eight"
    assert notes[9].start_beat == pytest.approx(3.0)  # "eight" still on beat 4


def test_a_rhyme_that_breaks_is_warned_about():
    sheet = _sheet(CHORUS)
    new = list(CHORUS["lyrics"])
    new[3] = "Attention, please - I'll be here, I will stay"
    fit = lf.fit_section(sheet, "Chorus 1", new)
    assert fit.lines[3].rhyme == "no"
    assert any("'stay'" in w and "'hello'" in w for w in fit.warnings)


def test_new_words_are_counted_by_rule_and_said_so():
    sheet = _sheet(VERSE)
    fit = lf.fit_section(sheet, "Verse 1", ["Sun comes in slanting through the arches at eight",
                                            VERSE["lyrics"][1]])
    assert {"slanting", "arches"} <= set(fit.lines[0].guessed)
    assert "Sun" not in fit.lines[0].guessed  # the sheet's own words come from its syllables


def test_bad_requests_say_what_is_wrong():
    sheet = _sheet(VERSE)
    with pytest.raises(ValueError, match="no section named"):
        lf.fit_section(sheet, "Bridge", ["a"])
    with pytest.raises(ValueError, match="give 2 new lines"):
        lf.fit_section(sheet, "Verse 1", ["just one line"])
