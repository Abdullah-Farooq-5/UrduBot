"""Normalize Urdu text before training."""
import re
import unicodedata

KEEP_ZWNJ_BETWEEN_LETTERS = True

# presentation forms
_PRESENTATION = re.compile(r"[\uFB50-\uFDFF\uFE70-\uFEFF]")


def _presentation_to_base(m):
    # keep BOM for the invisible-character pass
    ch = m.group(0)
    if ch == "\uFEFF":
        return ch
    return unicodedata.normalize("NFKC", ch)


# letter variants, tatweel and digits
_MAP = {
    0x064A: "\u06CC",
    0x0649: "\u06CC",
    0x0643: "\u06A9",
    0x0647: "\u06C1",
    0x0640: None,
}
for _i in range(10):
    _MAP[0x0660 + _i] = str(_i)
    _MAP[0x06F0 + _i] = str(_i)

# invisible characters (ZWNJ is handled separately)
for _cp in (0x200B, 0x200D, 0x200E, 0x200F, 0x2060, 0xFEFF, 0x00AD, 0x061C,
            *range(0x202A, 0x202F), *range(0x2066, 0x206A)):
    _MAP[_cp] = None
for _cp in list(range(0x00, 0x20)) + list(range(0x7F, 0xA0)):
    if _cp not in (0x0A, 0x09, 0x0D):
        _MAP[_cp] = None
_TABLE = {k: v for k, v in _MAP.items()}

# whitespace
_SPACES = re.compile(
    r"[\u00A0\u1680\u2000-\u200A\u2028\u2029\u202F\u205F\u3000\u000B\u000C]"
)
_RUN_SPACES = re.compile(r"[ \t]+")
_SPACE_AROUND_NL = re.compile(r" ?\n ?")
_MANY_NL = re.compile(r"\n{2,}")

# ZWNJ
_ZWNJ_BETWEEN_LETTERS = re.compile(r"(?<=[^\W\d_])\u200C+(?=[^\W\d_])")


def _handle_zwnj(text):
    if "\u200C" not in text:
        return text
    if not KEEP_ZWNJ_BETWEEN_LETTERS:
        return text.replace("\u200C", "")
    text = _ZWNJ_BETWEEN_LETTERS.sub("\x00", text)
    text = text.replace("\u200C", "")
    return text.replace("\x00", "\u200C")


def normalize(text):
    if not text:
        return ""
    if _PRESENTATION.search(text):
        text = _PRESENTATION.sub(_presentation_to_base, text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.translate(_TABLE)
    text = _handle_zwnj(text)
    text = unicodedata.normalize("NFC", text)
    text = _SPACES.sub(" ", text)
    text = _RUN_SPACES.sub(" ", text)
    text = _SPACE_AROUND_NL.sub("\n", text)
    text = _MANY_NL.sub("\n", text)
    return text.strip()
