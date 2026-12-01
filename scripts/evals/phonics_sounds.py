"""Build the `speak-consonants` eval's dataset: the 25 consonant sounds of Letters and Sounds (Phases 2 and 3), as stratamodels.workers.phonics
lists them, and (with --recordings) a person's own recordings of them as the baseline every model is measured against.

    .venv/bin/python scripts/evals/phonics_sounds.py [--set consonants|sounds|syllables] [--name NAME] [--recordings DIR]

Items: input {text (the label, "/ʃ/ (sh)"), sound (the IPA)}; reference {sound}; tags {kind (hiss, buzz, nasal, liquid, stop, affricate,
brief), letters}.

--recordings DIR: one WAV per sound, named by its letters or its IPA (sh.wav or ʃ.wav; letters win: j.wav is the j of jam, never /j/, the y of yes; for the two th sounds th-thin.wav and th-then.wav, or
θ.wav and ð.wav; "c/k/ck" may be c.wav, k.wav or ck.wav). Each is copied, trimmed to its sound with 50 ms of silence either side, to
<data>/evals/recorded/phonics/<n>.wav, and listed in <data>/evals/recorded/phonics-person.jsonl, which model `phonics-person` (runtime
`recorded`, by sound) replays, so the person's clips stand in the eval, the blind judging and the metrics beside the models'. A sound with no
recording is reported and left out: its job then fails, which counts against the baseline rather than vanishing. The vowels are named by
their letters too (ee.wav, igh.wav; oo-look.wav and oo-moon.wav), so one set of recordings serves both datasets below.

--set sounds (dataset phonics-sounds-44): all 44 sounds of Letters and Sounds, the 25 consonants and the 19 vowel sounds, for the evals
that compare ways to say one sound (phonics-engines, phonics-respell). Input {label ("/ʃ/ (sh, as in ship)"), text (the hand-made
spelling a text-only model is given: "shhh"), sound (the IPA), say (the carrier spelled, for `sound` on an engine with no IPA: "shah"),
word, letters}; reference {sound}; tags {kind, group (consonant or vowel), letters}. A candidate that speaks `text` leaves `sound` out.

--set syllables (dataset phonics-syllables-40): syllables, real and made-up words (the kind the phonics screening check uses; these are
made up here), said as one short word, and words stretched as a teacher models blending ("mmmaaannn"), for eval phonics-syllables. Input
{label, text (the spelling, or the hand-stretched spelling), phonemes (the IPA, held sounds marked ː for a stretched word), how (said |
stretched)}; reference {ipa, text (the word as written, which Whisper should hear: tts_wer), min_s, max_s}; tags {how, kind}. A candidate that speaks `text` leaves `phonemes` out."""

import argparse
import json
import os
import re
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from stratamodels import settings
from stratamodels.evals import core as C
from stratamodels.workers import pacing, phonics


def items():
    out = []
    for n, (letters, (ipa, kind)) in enumerate(phonics.CONSONANTS.items(), 1):
        slug = re.sub(r"[^a-z]+", "-", letters).strip("-")
        out.append(
            dict(
                id=f"c{n:02d}-{slug}",
                input=dict(text=f"/{ipa}/ ({letters})", sound=ipa),
                reference=dict(sound=ipa),
                tags=dict(kind=kind, letters=letters),
            )
        )
    return out


def sound_items():
    """The 44 sounds: the consonants, then the vowels (see the module doc)."""
    out = []
    every = [(lt, ipa, k) for lt, (ipa, k) in phonics.CONSONANTS.items()] + [
        (lt, ipa, "vowel") for lt, ipa in phonics.VOWEL_SOUNDS.items()
    ]
    for n, (letters, ipa, kind) in enumerate(every, 1):
        word, spell, say = phonics.SPELLINGS[letters]
        slug = re.sub(r"[^a-z]+", "-", letters).strip("-")
        out.append(
            dict(
                id=f"s{n:02d}-{slug}",
                input=dict(
                    label=f"/{ipa}/ ({letters}, as in {word})",
                    text=spell,
                    sound=ipa,
                    say=say,
                    word=word,
                    letters=letters,
                ),
                reference=dict(sound=ipa),
                tags=dict(kind=kind, group="vowel" if kind == "vowel" else "consonant", letters=letters),
            )
        )
    return out


# Syllables and words (see the module doc): (spelling, IPA, kind). The made-up words follow the phonics screening check's pattern (a
# consonant-vowel-consonant word, some with a blend or a digraph) and are made up here.
SAID = [
    ("sat", "sæt", "real"),
    ("pin", "pɪn", "real"),
    ("mud", "mʌd", "real"),
    ("hot", "hɒt", "real"),
    ("leg", "lɛɡ", "real"),
    ("chip", "tʃɪp", "real"),
    ("then", "ðɛn", "real"),
    ("ring", "ɹɪŋ", "real"),
    ("rain", "ɹeɪn", "real"),
    ("at", "æt", "part"),
    ("ip", "ɪp", "part"),
    ("og", "ɒɡ", "part"),
    ("rab", "ɹæb", "part"),
    ("nic", "nɪk", "part"),
    ("zog", "zɒɡ", "made-up"),
    ("vap", "væp", "made-up"),
    ("tiv", "tɪv", "made-up"),
    ("jem", "dʒɛm", "made-up"),
    ("fush", "fʌʃ", "made-up"),
    ("chom", "tʃɒm", "made-up"),
    ("thig", "θɪɡ", "made-up"),
    ("yed", "jɛd", "made-up"),
    ("brin", "bɹɪn", "made-up"),
    ("glim", "ɡlɪm", "made-up"),
    ("plok", "plɒk", "made-up"),
    ("spet", "spɛt", "made-up"),
    ("veek", "viːk", "made-up"),
    ("narb", "nɑːb", "made-up"),
    ("torp", "tɔːp", "made-up"),
    ("murn", "mɜːn", "made-up"),
    ("foin", "fɔɪn", "made-up"),
    ("jair", "dʒeə", "made-up"),
]
# Stretched: (word, hand-stretched spelling, IPA with the held sounds lengthened)
STRETCHED = [
    ("sun", "sssuuunnn", "sːːʌːːnːː"),
    ("man", "mmmaaannn", "mːːæːːnːː"),
    ("fish", "fffiiishhh", "fːːɪːːʃːː"),
    ("van", "vvvaaannn", "vːːæːːnːː"),
    ("moon", "mmmoooonnn", "mːːuːːːnːː"),
    ("feel", "fffeeelll", "fːːiːːːlːː"),
    ("shell", "shhheeelll", "ʃːːɛːːlːː"),
    ("nest", "nnneeessst", "nːːɛːːsːːt"),
]


def syllable_items():
    out = []
    for n, (spell, ipa, kind) in enumerate(SAID, 1):
        what = {"real": "a word", "part": "a part of a word", "made-up": "a made-up word"}[kind]
        out.append(
            dict(
                id=f"y{n:02d}-{spell}",
                input=dict(label=f"{spell} /{ipa}/: said ({what})", text=spell, phonemes=ipa, how="said"),
                reference=dict(ipa=ipa, text=spell, min_s=0.15, max_s=1.2),
                tags=dict(how="said", kind=kind),
            )
        )
    for n, (word, spell, ipa) in enumerate(STRETCHED, len(SAID) + 1):
        out.append(
            dict(
                id=f"y{n:02d}-{word}-stretched",
                input=dict(
                    label=f"{word} /{ipa.replace('ː', '')}/: stretched", text=spell, phonemes=ipa, how="stretched"
                ),
                reference=dict(ipa=ipa.replace("ː", ""), text=word, min_s=1.2, max_s=4.0),
                tags=dict(how="stretched", kind="real"),
            )
        )
    return out


def names(letters, ipa):
    """The file names a recording of a sound may have (without .wav), its letters first. Its IPA counts only where no sound is spelled that
    way: the IPA of y is /j/, and j.wav is the j of jam."""
    spelled = {n for lt in [*phonics.CONSONANTS, *phonics.VOWEL_SOUNDS] for n in lt.split("/")}
    own = letters.split("/")
    if " (" in letters:  # th (thin) -> th-thin, oo (look) -> oo-look
        head, tail = letters.split(" (")
        own.append(f"{head}-{tail[:-1]}")
    return own + ([ipa] if ipa not in spelled else [])


def recordings(folder, dest, jsonl):
    """Copy a person's recordings (see the module doc); returns (recorded sounds, missing letters)."""
    import soundfile as sf

    have = {os.path.splitext(f)[0]: os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(".wav")}
    os.makedirs(dest, exist_ok=True)
    rows, missing = [], []
    every = [(lt, ipa) for lt, (ipa, _) in phonics.CONSONANTS.items()] + list(phonics.VOWEL_SOUNDS.items())
    for letters, ipa in every:
        src = next((have[n] for n in names(letters, ipa) if n in have), None)
        if src is None:
            missing.append(letters)
            continue
        x, sr = sf.read(src, dtype="float32", always_2d=True)  # any WAV a phone or an app makes, mixed to mono
        x = x.mean(axis=1)
        y = pacing.tighten(x, sr, None, 0.05)
        path = os.path.join(dest, f"{len(rows) + len(missing):02d}.wav")
        sf.write(path, y, sr, subtype="PCM_16")
        rows.append(
            dict(
                key=ipa,
                output=dict(path=path, duration_s=round(len(y) / sr, 3), sample_rate=sr, seconds=0.0, engine="person"),
            )
        )
    with open(jsonl, "w", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows, missing


SETS = {
    "consonants": (
        "phonics-consonants-25",
        items,
        "The 25 consonant sounds of Letters and Sounds, Phases 2 and 3 (stratamodels.workers.phonics.CONSONANTS)",
    ),
    "sounds": (
        "phonics-sounds-44",
        sound_items,
        "The 44 sounds of Letters and Sounds, Phases 2 and 3: 25 consonants and 19 vowel sounds (stratamodels.workers.phonics)",
    ),
    "syllables": (
        "phonics-syllables-40",
        syllable_items,
        "Syllables, real and made-up words said as one word, and words stretched as a teacher models blending (scripts/evals/phonics_sounds.py)",
    ),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=sorted(SETS), default="consonants")
    ap.add_argument("--name", default=None)
    ap.add_argument("--recordings", default=None)
    a = ap.parse_args()
    name, make, description = SETS[a.set]
    ds = C.write_dataset(a.name or name, make(), description=description)
    print(f"{len(ds.items)} items, version {ds.version}")
    if a.recordings:
        rec = os.path.join(settings.data_dir(), "evals", "recorded")
        dest = os.path.join(rec, "phonics")
        shutil.rmtree(dest, ignore_errors=True)
        rows, missing = recordings(a.recordings, dest, os.path.join(rec, "phonics-person.jsonl"))
        print(f"{len(rows)} recordings copied to {dest}" + (f"; none for {', '.join(missing)}" if missing else ""))


if __name__ == "__main__":
    main()
