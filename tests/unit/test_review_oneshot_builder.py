"""The one-shot review dataset builder's pure parts (scripts/evals/review_oneshot.py): numbering a diff, splitting it by file, reading CodeRabbit's titles."""

import importlib.util
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
spec = importlib.util.spec_from_file_location(
    "review_oneshot", os.path.join(ROOT, "scripts", "evals", "review_oneshot.py")
)
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)

DIFF = """diff --git a/src/app.py b/src/app.py
index 1..2 100644
--- a/src/app.py
+++ b/src/app.py
@@ -10,3 +10,4 @@ def f():
 keep
-gone
+new one
+new two
diff --git a/x b/y.py b/x b/y.py
--- a/x b/y.py
+++ b/x b/y.py
@@ -1 +1,2 @@
 a
+b
diff --git a/old.txt b/old.txt
deleted file mode 100644
--- a/old.txt
+++ /dev/null
@@ -1 +0,0 @@
-bye
diff --git "a/caf\\303\\251.py" "b/caf\\303\\251.py"
--- "a/caf\\303\\251.py"
+++ "b/caf\\303\\251.py"
@@ -1 +1,2 @@
 z
+y
"""


def test_new_file_lines_are_numbered_from_the_hunk_header():
    out = B.number_diff(DIFF).splitlines()
    assert "   10  keep" in out and "   11 +new one" in out and "   12 +new two" in out
    assert "-gone" in out  # a removed line has no new-file number


def test_files_are_split_on_their_own_paths_not_on_the_header():
    files = B.split_files(DIFF)
    assert list(files) == ["src/app.py", "x b/y.py", "old.txt", "café.py"]
    assert "+b" in files["x b/y.py"] and "-bye" in files["old.txt"]


def test_title_and_severity_come_from_the_comment_body():
    body = '**<picture><img alt=""></picture> Major** · **Functional Correctness**\n\n**Close the schema.**\n\nWhy.\n\n<!-- ai-agent-prompt:start -->\nignored'
    assert B.severity_of(body) == "Major" and B.title_of(body) == "Close the schema."
    assert B.explanation_of(body).endswith("Why.")
