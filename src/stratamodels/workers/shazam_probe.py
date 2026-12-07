"""One clip through ShazamIO, for the `music-recognise` runtime's `shazamio` backend (runtimes/musicrecognise.py), run in the `recognise`
venv as `python -I shazam_probe.py CLIP.wav`. It is a one-shot process, not a worker: ShazamIO is an unofficial client of Shazam's own
endpoints, so a crash or a block here must cost one clip, not a long-lived model. Standalone: imports nothing from stratamodels.

Prints one JSON line: {"title", "artist", "url"} for the song it matched, or `null` when it matched nothing. Errors go to stderr and exit 1.
ShazamIO's own answer is kept whole in the match, so the eval can read what the library returned."""

import asyncio
import json
import sys


def song(answer: dict) -> dict | None:
    """The matched track's title, artist and Shazam page, or None when there is no match (ShazamIO answers {} with no track)."""
    track = answer.get("track")
    if not isinstance(track, dict) or not track:
        return None
    return dict(title=str(track.get("title") or ""), artist=str(track.get("subtitle") or ""), url=track.get("url"))


async def main(path: str) -> None:
    from shazamio import Shazam  # imported here so the parsing above is testable without the venv

    answer = await Shazam().recognize(path)
    print(json.dumps(song(answer)))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: shazam_probe.py CLIP.wav", file=sys.stderr)
        sys.exit(2)
    asyncio.run(main(sys.argv[1]))
