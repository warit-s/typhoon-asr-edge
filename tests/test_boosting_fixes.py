"""Mixed-script aliases keep their Thai part; a keyword span starts at the first frame of its first piece."""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "boosting"))
from asr.fusion import _span_starts, transplant  # noqa: E402
from asr.translit import aliases  # noqa: E402


def test_alias_keeps_thai_part():
    al = aliases("A หนึ่งสอง")
    assert al and all(a.endswith("หนึ่งสอง") and len(a) > len("หนึ่งสอง") for a in al), al
    al = aliases("บัตร Gold")
    assert al and all(a.startswith("บัตร") and len(a) > len("บัตร") for a in al), al
    assert all("-" not in a and " " not in a for a in aliases("ห้อง B-12"))      # punctuation and spaces still dropped
    assert aliases("Gold") and not any("บัตร" in a for a in aliases("Gold"))    # Latin-only entries unchanged


class _Tok:
    """Greedy pieces of a fixed frame sequence (0 = blank), as asr.kws.Tokenizer does."""
    blank = 0
    pieces = {1: "▁เลข", 2: "บัตร", 3: "เค", 4: "รดิต", 5: "ค่ะ"}

    def greedy_frames(self, ids):
        return [(t, self.pieces[i]) for t, i in enumerate(ids) if i and (t == 0 or ids[t - 1] != i)]

    def greedy_ends(self, ids):
        return [max(u for u in range(t, len(ids)) if all(ids[v] == ids[t] for v in range(t, u + 1)))
                for t, i in enumerate(ids) if i and (t == 0 or ids[t - 1] != i)]


def test_span_starting_inside_its_first_piece():
    tok, ids = _Tok(), [0, 1, 0, 2, 2, 0, 3, 4, 0, 5]        # "บัตร" holds frames 3-4
    emit, ends = tok.greedy_frames(ids), tok.greedy_ends(ids)
    assert ends == [1, 4, 6, 7, 9]
    target = "เลขบัตรเครดิตค่ะ"
    late = [{"keyword": "บัตรเครดิต", "t0": 4, "t1": 7}]      # the search entered the keyword at frame 4
    assert transplant(tok, emit, late, target) == "เลขบัตรบัตรเครดิตค่ะ"            # old behaviour: first piece left behind
    assert transplant(tok, emit, late, target, ends=ends) == target
    assert _span_starts(emit, ends, late)[0]["t0"] == 3
    other = [{"keyword": "เครดิต", "t0": 4, "t1": 7}]         # a piece that does not begin the keyword is not absorbed
    assert _span_starts(emit, ends, other)[0]["t0"] == 4
    on_time = [{"keyword": "บัตรเครดิต", "t0": 3, "t1": 7}]
    assert transplant(tok, emit, on_time, target, ends=ends) == target
