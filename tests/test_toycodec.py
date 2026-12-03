"""End to end: book.py and ac.py used together inside encode and decode loops."""
import pytest

from conftest import random_stream
from lobzip import book, data, toycodec


@pytest.mark.parametrize("seed", [20, 21])
def test_toy_codec_roundtrip_on_random_streams(seed):
    stream, _ = random_stream(6000, seed)
    blob = toycodec.compress(stream)
    assert book.first_difference(book.relabel_ids(stream), toycodec.decompress(blob)) is None
    assert len(blob) < len(data.packed_bytes(stream)) / 2


def test_toy_codec_roundtrip_on_a_real_day(have_data):
    stream = data.load_stream("SIRI", "2019-12-30")
    blob = toycodec.compress(stream)
    assert book.first_difference(book.relabel_ids(stream), toycodec.decompress(blob)) is None
    assert 8 * len(blob) / len(stream["ts"]) < 40          # measured: 33.8 bits per message


def test_toy_codec_rejects_garbage():
    stream, _ = random_stream(2000, 22)
    blob = bytearray(toycodec.compress(stream))
    blob[40] ^= 0xFF                                         # flip a byte early in the code
    try:
        out = toycodec.decompress(bytes(blob))
    except ValueError:
        return                                               # the decoder noticed
    assert book.first_difference(book.relabel_ids(stream), out) is not None
