"""Which GPU models are worth keeping loaded: a ranking by how often each is wanted, how lately, and how much of the card it takes.

A model is counted once per hour it was asked for, not once per job (a batch of a thousand needs one load), three times as much when someone
was waiting (a high priority job); each hour's count halves every `HALF_LIFE_S`; and the sum is divided by the GPU memory the model takes, so a
small model that is often wanted stays ahead of a big one. The scheduler loads down this list while it fits, when it has nothing to do."""

WINDOW_S = 7 * 86400.0
HALF_LIFE_S = 2 * 86400.0
MIN_HOURS = 3  # asked for in at least this many hours of the window: a one-off is not popular
WAITED = 3.0
SMALLEST_GB = 0.5  # below this, size stops counting: everything that small is as cheap to keep


def rank(used, now, model_of):
    """Keys of the models to keep, best first. `used` is rows of (model key, hour number, whether anyone was waiting) as `Store.used` returns;
    `model_of(key)` is the model that may be kept under that key, or None."""
    score, hours = {}, {}
    for key, hour, waited in used:
        age = max(now - (hour + 0.5) * 3600.0, 0.0)
        score[key] = score.get(key, 0.0) + (WAITED if waited else 1.0) * 0.5 ** (age / HALF_LIFE_S)
        hours[key] = hours.get(key, 0) + 1
    worth = {}
    for key, s in score.items():
        m = model_of(key)
        if m is not None and hours[key] >= MIN_HOURS:
            worth[key] = s / max(m.vram_gb, SMALLEST_GB)
    return sorted(worth, key=lambda k: (-worth[k], k))


def pack(ranked, size_gb, budget_gb):
    """The keys of `ranked` to hold together within `budget_gb`, taken in order; one too big for what is left is passed over."""
    kept, left = [], budget_gb
    for key in ranked:
        if size_gb(key) <= left:
            kept.append(key)
            left -= size_gb(key)
    return kept
