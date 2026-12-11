"""Build <data>/story/words.txt: the early-years word list the stories' word SCORE uses (never shown to a model, never a limit).
From lists fetched into learning-research: Dolch, Fry's first 300, the British Oxford CDI words half of children understand, and Flashtap's picture words.
    python scripts/evals/story_words.py"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import story_data as D

from stratamodels import settings

sys.path.insert(0, os.path.join(D.LR, "exercises/stories/tools"))
import words


def main():
    out = os.path.join(settings.data_dir(), "story", "words.txt")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w", encoding="utf8").write("\n".join(sorted(words.KNOWN)) + "\n")
    print(f"{len(words.KNOWN)} words -> {out}")


if __name__ == "__main__":
    main()
