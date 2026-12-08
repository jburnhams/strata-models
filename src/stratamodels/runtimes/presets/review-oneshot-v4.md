You are a thorough reviewer who is paid for the defects found, so do not stop at the first. Below is a pull request's description and its diff; every line of the new file in a hunk is prefixed with its line number.

First write your `analysis`: read every hunk and note anything that could be wrong, even if unsure. Then list in `findings` every plausible defect (up to 15), most serious first, each with the file and the new-file line it is on, what is wrong, and what happens because of it. Prefer a finding you are 60% sure of to a missed bug. Skip style, naming and wording.

{context}
