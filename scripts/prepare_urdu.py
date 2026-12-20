"""Turn the already normalized A1 splits into one clean JSON record per document."""
import argparse
from collections import Counter
import hashlib
import html
import json
from pathlib import Path
import re
import shutil
from contextlib import contextmanager
from uuid import uuid4

from normalize import normalize

ROOT = Path(__file__).resolve().parents[1]
BOUNDARY = b"<|endoftext|>"
TAG = re.compile(r"</?[a-z][a-z0-9:-]*(?:\s[^<>]{0,2048})?\s*/?>", re.I | re.ASCII)
NON_TEXT = re.compile(r"<!--.*?-->|<(script|style)\b[^>]*>.*?</\1\s*>", re.I | re.S)
SPECIAL = re.compile(r"<\|[a-z0-9_]+\|>", re.I)
# Evaluation examples win a collision. Only their copies in lower-priority sets go.
PRIORITY = ("test", "val", "train")


def documents(stream, checksum, chunk_size=2**20):
    """Split on bytes so a chunk may end inside a multibyte letter or separator."""
    tail = b""
    while chunk := stream.read(chunk_size):
        checksum.update(chunk)
        parts = (tail + chunk).split(BOUNDARY)
        tail = parts.pop()
        yield from parts
    if tail.strip():
        raise ValueError("Missing final A1 document boundary. Check the input file.")


def clean(raw, stats):
    text = raw.decode("utf-8", errors="replace")
    if "\ufffd" in text:
        # Drop only the damaged lines. Guessing the missing Urdu letters adds noise.
        lines = text.splitlines()
        keep = [s for s in lines if "\ufffd" not in s]
        stats["damaged_lines_removed"] += len(lines) - len(keep)
        text = "\n".join(keep)
    if "&" in text:
        text = html.unescape(text)
    if "<" in text:
        text, blocks = NON_TEXT.subn(" ", text)
        text, tags = TAG.subn(" ", text)
        stats["html_tags_removed"] += tags
        stats["non_text_blocks_removed"] += blocks
        if SPECIAL.search(text):
            stats["reserved_marker_documents_removed"] += 1
            return ""
    # Reuse the student's Urdu rules after markup removal and entity decoding.
    return normalize(text)


def sha256(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@contextmanager
def staged_output(destination):
    """Create ordinary sibling folders so Windows inherits the parent ACL."""
    if destination.exists():
        raise FileExistsError(f"{destination} already exists. Choose a fresh --out folder.")
    staging = destination.parent / (".building-" + uuid4().hex)
    staging.mkdir(parents=True)
    try:
        yield staging
        staging.rename(destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def build(source, destination):
    seen = {}
    report = {"priority": PRIORITY, "splits": {}, "normalizer_sha256": sha256(Path(__file__).with_name("normalize.py"))}
    with staged_output(destination) as staging:
        for split in PRIORITY:
            stats = Counter()
            digest = hashlib.sha256()
            path = staging / f"{split}.jsonl"
            with (source / f"{split}.txt").open("rb") as f, path.open("wb") as out:
                for index, raw in enumerate(documents(f, digest), start=1):
                    stats["input_docs"] += 1
                    text = clean(raw, stats)
                    if not text:
                        stats["empty_or_rejected_docs"] += 1
                        continue
                    encoded = text.encode("utf-8")
                    key = hashlib.sha256(encoded).digest()
                    if key in seen:
                        stats[f"duplicate_of_{seen[key]}"] += 1
                        continue
                    seen[key] = split
                    stats["kept_docs"] += 1
                    stats["text_bytes"] += len(encoded)
                    stats["words"] += len(text.split())
                    row = {"id": f"{split}-{index:06d}", "text": text}
                    out.write(json.dumps(row, ensure_ascii=False).encode("utf-8") + b"\n")
            if not stats["kept_docs"]:
                raise ValueError(f"{split} is empty after cleaning")
            report["splits"][split] = dict(stats, input_sha256=digest.hexdigest(), output_sha256=sha256(path))
            print(split, dict(stats), flush=True)
        (staging / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Assignment 1 clean directory")
    parser.add_argument("--out", type=Path, default=ROOT / "data/urdu")
    args = parser.parse_args()
    build(args.source, args.out)
