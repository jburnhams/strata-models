"""Build the one-shot code-review datasets from what CodeRabbit flagged as Major on the owner's merged pull requests.

An item is one diff and the bugs a strong reviewer found in it, so a model can be asked once ("here is the diff, what is wrong?") and scored on whether a finding
sits on a known bug (metrics `bug_recall`, `bug_file_recall`, `findings_n`): cheap enough to compare many models and prompts, which the agentic review in
strata-agent is not. The diff is the one the reviewer saw (the comment's `original_commit_id` against the pull request's base), with every new-file line numbered.

  review-oneshot-full   one item per (pull request, reviewed commit): the whole diff, every Major flagged on that commit as a reference bug
  review-oneshot-file   one item per (pull request, commit, file): only that file's diff, that file's Majors (the "partial diff" case: the reviewer is told where to look)
  ...-small             each of those again, with only the items short enough for a local model's 16k-token window (a spec's local candidates name it in `items`)

Needs `gh` signed in with read access to the repositories. Run on the machine whose data folder is to hold the datasets:

    .venv/bin/python scripts/evals/review_oneshot.py [--repos owner/a owner/b ...] [--max-chars 100000] [--small-chars 36000]

Items are ordered by a fixed hash of their id (so a prefix is a fair sample, `items = N` in a spec), and the dataset is rebuilt the same each run for the same comments."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from stratamodels.evals import core as C

REPOS = ["jburnhams/strata-agent", "jburnhams/strata-models", "jburnhams/strata-python", "jburnhams/strata-react"]
BOT = "coderabbitai[bot]"
HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")


def gh(*args, accept=None):
    cmd = ["gh", "api", *args]
    if accept:
        cmd += ["-H", f"Accept: {accept}"]
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def pages(path):
    """Every item of a paginated list endpoint (per_page=100 pages, read one at a time: --paginate can stop silently)."""
    out, n = [], 1
    while True:
        got = json.loads(gh(f"{path}{'&' if '?' in path else '?'}per_page=100&page={n}"))
        out += got
        if len(got) < 100:
            return out
        n += 1


def title_of(body):
    """The one-line title of a CodeRabbit comment: the first bold line after its badge (the badge itself is bold: `**<picture>... Major** · ...`)."""
    for line in body.splitlines():
        m = re.fullmatch(r"\*\*(?!<)(.+?)\*\*", line.strip())
        if m:
            return m.group(1)
    return ""


def severity_of(body):
    m = re.search(r"\b(Critical|Major|Minor|Trivial)\b\*\*", body)
    return m.group(1) if m else ""


def explanation_of(body):
    """The comment's prose: after the title, before its machine blocks (`<!-- ai-agent-prompt`, details)."""
    text = body.split("<!-- ai-agent-prompt:start -->")[0]
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("<!--") and "<picture>" not in ln]
    return "\n".join(lines).strip()


def number_diff(diff):
    """The diff with each line of the new file (context and added) prefixed by its number, the way strata-agent's reviewer sees it."""
    out, n = [], 0
    for line in diff.splitlines():
        m = HUNK.match(line)
        if m:
            n = int(m.group(1))
            out.append(line)
        elif n and line[:1] in "+ ":
            out.append(f"{n:>5} {line}")
            n += 1
        else:
            out.append(line)
    return "\n".join(out)


def git_path(text):
    """A path from a `--- a/x` or `+++ b/x` line: without its a/ or b/, and decoded when git quoted it (non-ASCII bytes as octal escapes)."""
    text = text.rstrip("\t")
    if text.startswith('"') and text.endswith('"'):
        text = (
            re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), text[1:-1])
            .encode("latin-1", "replace")
            .decode("utf-8", "replace")
        )
        text = text.replace('\\"', '"').replace("\\\\", "\\")
    return text[2:] if text[:2] in ("a/", "b/") else text


def split_files(diff):
    """{path: that file's section of the diff} (the new path, read from its `+++` line, or its `---` line for a deletion), in order. The `diff --git` header
    is not split on: a path may contain ' b/'."""
    files, cur, path = {}, [], None
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            if path:
                files[path] = "\n".join(cur)
            cur, path = [line], None
        else:
            cur.append(line)
            if (line.startswith("+++ ") and line != "+++ /dev/null") or (
                line.startswith("--- ") and line != "--- /dev/null" and path is None
            ):
                path = git_path(line[4:])
    if path:
        files[path] = "\n".join(cur)
    return files


def context_of(pr, diff_text):
    body = re.sub(r"<!--.*?-->", "", pr.get("body") or "", flags=re.S)
    body = re.sub(
        r"^(_Requested by .*|🤖 Generated with .*|https://claude\.ai/\S+)$", "", body, flags=re.M
    ).strip()  # tooling lines say nothing about the change
    return f"<pull_request>\n{pr['title']}\n\n{body[:3000]}\n</pull_request>\n<diff>\n{diff_text}\n</diff>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", nargs="*", default=REPOS)
    ap.add_argument(
        "--max-chars",
        type=int,
        default=100000,
        help="skip an item whose prompt context (description and numbered diff) is longer than this (about 28k tokens)",
    )
    ap.add_argument(
        "--small-chars",
        type=int,
        default=36000,
        help="the `-small` datasets keep the items whose context is at most this: about 11k tokens, which with the preset and a 3k answer fits the local candidates' 16k window",
    )
    a = ap.parse_args()
    full, per_file = [], []
    for repo in a.repos:
        for pr in (p for p in pages(f"repos/{repo}/pulls?state=closed") if p.get("merged_at")):
            by_commit = {}
            for c in pages(f"repos/{repo}/pulls/{pr['number']}/comments"):
                if (
                    c["user"]["login"] != BOT
                    or severity_of(c["body"]) not in ("Critical", "Major")
                    or not c.get("path")
                ):
                    continue
                line = c.get("line") or c.get("original_line")
                if not line:
                    continue
                bug = dict(
                    path=c["path"],
                    line=int(line),
                    end_line=int(c.get("original_line") or line),
                    title=title_of(c["body"]),
                    body=explanation_of(c["body"])[:1200],
                    severity=severity_of(c["body"]),
                )
                by_commit.setdefault(c["original_commit_id"], []).append(bug)
            for sha, bugs in by_commit.items():
                try:
                    diff = gh(f"repos/{repo}/compare/{pr['base']['sha']}...{sha}", accept="application/vnd.github.diff")
                except subprocess.CalledProcessError as e:
                    if "HTTP 404" in e.stderr or "HTTP 422" in e.stderr:
                        continue  # a commit that was force-pushed away
                    raise  # a rate limit or a server error must not leave a quietly shorter dataset
                numbered = number_diff(diff)
                if len(context_of(pr, numbered)) > a.max_chars:
                    continue
                key = f"{repo.split('/')[-1]}-{pr['number']}-{sha[:8]}"
                tags = dict(repo=repo, pr=pr["number"], commit=sha, bugs=len(bugs))
                full.append(
                    dict(
                        id=key,
                        input=dict(context=context_of(pr, numbered), temperature=0),
                        reference=dict(bugs=bugs),
                        tags=tags,
                    )
                )
                sections = split_files(diff)
                for path in sorted({b["path"] for b in bugs} & set(sections)):
                    mine = [b for b in bugs if b["path"] == path]
                    per_file.append(
                        dict(
                            id=f"{key}-{hashlib.sha256(path.encode()).hexdigest()[:6]}",
                            input=dict(context=context_of(pr, number_diff(sections[path])), temperature=0),
                            reference=dict(bugs=mine),
                            tags=dict(tags, path=path, bugs=len(mine)),
                        )
                    )
    for name, items, what in (
        (
            "review-oneshot-full",
            full,
            "the whole diff of a PR at the commit CodeRabbit reviewed; reference.bugs are its Major findings there",
        ),
        (
            "review-oneshot-file",
            per_file,
            "one file's diff at the commit CodeRabbit reviewed; reference.bugs are its Major findings in that file",
        ),
    ):
        items.sort(key=lambda it: hashlib.sha256(it["id"].encode()).hexdigest())
        # the `-small` set is the same items that fit a 16k window: a candidate on a small local model names it in its `items`, so it is scored on what it can read
        for suffix, keep in (
            ("", items),
            ("-small", [it for it in items if len(it["input"]["context"]) <= a.small_chars]),
        ):
            ds = C.write_dataset(
                name + suffix,
                keep,
                description=f"One-shot review: {what}{' (only those short enough for a 16k-token window)' if suffix else ''}. Built by scripts/evals/review_oneshot.py from CodeRabbit comments on merged PRs.",
            )
            print(
                f"{name}{suffix}: {len(ds.items)} items, {sum(len(it['reference']['bugs']) for it in ds.items)} bugs, version {ds.version}"
            )


if __name__ == "__main__":
    main()
