"""
Property-based + fuzz tests (Hypothesis).

  * merge_segments — output preserves coverage/order and never grows
  * protocol.decode — arbitrary input never raises anything but ProtocolError
"""

from hypothesis import given
from hypothesis import strategies as st

import protocol as P
import transcribe as T  # merge_segments re-exported here


@given(st.lists(st.integers(0, 10_000_000), max_size=60, unique=True))
def test_merge_segments_invariants(points):
    # merge_segments' contract is NON-overlapping, ordered VAD segments. Build
    # realistic input: sort cut-points and pair consecutive ones.
    points = sorted(points)
    segs = [
        (points[i], points[i + 1])
        for i in range(0, len(points) - 1, 2)
        if points[i + 1] > points[i]
    ]
    merged = T.merge_segments(segs)

    assert len(merged) <= len(segs)  # never grows
    if segs:
        assert merged[0][0] == segs[0][0]  # first start preserved
        assert merged[-1][1] == segs[-1][1]  # last end preserved
        for i, (s, e) in enumerate(merged):
            assert s < e  # well-formed
            if i:
                assert s >= merged[i - 1][1]  # ordered + non-overlapping
    else:
        assert merged == []


@given(st.binary(max_size=300))
def test_decode_bytes_only_raises_protocol_error(data):
    try:
        result = P.decode(data)
    except P.ProtocolError:
        return  # expected for malformed input
    assert isinstance(result, dict)


@given(st.text(max_size=300))
def test_decode_text_only_raises_protocol_error(data):
    try:
        result = P.decode(data)
    except P.ProtocolError:
        return
    assert isinstance(result, dict)
