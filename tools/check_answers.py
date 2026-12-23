#!/usr/bin/env python3
"""Execute every ```python block in a section of the answers appendix.

Usage:  python tools/check_answers.py "Chapter 13"
        python tools/check_answers.py --all

Blocks within one chapter section share a namespace and run in order, with the
repository's data/ directory reachable, so an answer may rely on names defined
by an earlier answer in the same chapter.  A block whose first line is
`# noexec` is skipped (used for snippets that are illustrative only).
"""
import io, re, sys, traceback
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ANSWERS = ROOT / "book" / "appendices" / "A1_solutions.md"
SECTION = re.compile(r"^## (Chapter \d+)[^\n]*$", re.M)
BLOCK = re.compile(r"```python\n(.*?)```", re.S)


def sections(text):
    marks = [(m.group(1), m.start(), m.end()) for m in SECTION.finditer(text)]
    for i, (name, _, end) in enumerate(marks):
        stop = marks[i + 1][1] if i + 1 < len(marks) else len(text)
        yield name, text[end:stop]


def run_section(name, body, verbose=False):
    blocks = [b for b in BLOCK.findall(body) if not b.lstrip().startswith("# noexec")]
    namespace = {"__name__": "__main__"}
    for index, block in enumerate(blocks, 1):
        out, err = io.StringIO(), io.StringIO()
        try:
            with redirect_stdout(out), redirect_stderr(err):
                exec(compile(block, f"{name} block {index}", "exec"), namespace)
        except Exception:
            print(f"FAIL  {name}  block {index}")
            print(traceback.format_exc())
            print("--- block ---")
            print(block)
            return False
        if verbose and out.getvalue().strip():
            print(f"--- {name} block {index} ---")
            print(out.getvalue().rstrip())
    print(f"OK    {name}  ({len(blocks)} blocks)")
    return True


def main():
    args = sys.argv[1:]
    verbose = "-v" in args
    args = [a for a in args if a != "-v"]
    text = ANSWERS.read_text()
    wanted = None if (not args or args[0] == "--all") else args[0]
    import os
    os.chdir(ROOT / "book")
    ok = True
    for name, body in sections(text):
        if wanted and name != wanted:
            continue
        ok &= run_section(name, body, verbose)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
