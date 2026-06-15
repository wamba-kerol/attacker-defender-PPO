#!/usr/bin/env python3
"""
Strip `#` comments from a Python file while preserving docstrings and code.

Usage:
  python3 scripts/strip_comments.py path/to/file.py

This script creates a backup with extension `.py.bak` before overwriting.
"""
import sys
import io
from pathlib import Path

def strip_comments_bytes(b: bytes) -> str:
    import tokenize
    from io import BytesIO

    out_tokens = []
    try:
        gen = tokenize.tokenize(BytesIO(b).readline)
        for tok in gen:
            ttype = tok.type
            tstr = tok.string
            # Skip comment tokens
            if ttype == tokenize.COMMENT:
                continue
            out_tokens.append((ttype, tstr))
    except Exception as e:
        raise
    new = tokenize.untokenize(out_tokens)
    if isinstance(new, bytes):
        return new.decode("utf-8")
    return new

def main(argv):
    if len(argv) < 2:
        print("Usage: python3 scripts/strip_comments.py path/to/file.py")
        return 2
    target = Path(argv[1])
    if not target.exists():
        print(f"File not found: {target}")
        return 3
    data = target.read_bytes()
    backup = target.with_suffix(target.suffix + ".bak")
    try:
        backup.write_bytes(data)
    except Exception:
        # fallback: if cannot write backup, continue but warn
        print(f"Warning: could not write backup {backup}")
    try:
        new_src = strip_comments_bytes(data)
        target.write_text(new_src, encoding="utf-8")
    except Exception as e:
        print(f"Error processing {target}: {e}")
        return 4
    print(f"Stripped comments from {target}. Backup: {backup}")
    return 0

if __name__ == '__main__':
    raise SystemExit(main(sys.argv))
