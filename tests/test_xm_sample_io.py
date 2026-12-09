from __future__ import annotations

import array
import wave
import tempfile
from pathlib import Path

from nodmod import XMSong
from nodmod.types import XMSample


def write_test_wav(path: str) -> None:
    # 8-bit mono, 8000 Hz, 4 samples
    data = bytes([0, 64, 128, 255])
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(1)
        wf.setframerate(8000)
        wf.writeframes(data)


def test_load_and_save_sample():
    song = XMSong()
    inst_idx = song.new_instrument("SampleIO")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        wav_in = tmpdir_path / "_xm_sample_in.wav"
        wav_out = tmpdir_path / "_xm_sample_out.wav"

        write_test_wav(str(wav_in))

        sample_idx = song.load_sample(inst_idx, str(wav_in))
        smp = song.get_sample(inst_idx, sample_idx)
        assert isinstance(smp, XMSample)
        assert len(smp.waveform) == 4

        song.save_sample(inst_idx, sample_idx, str(wav_out))
        assert wav_out.is_file()


def test_set_sample_loop_default_and_string_types():
    song = XMSong()
    inst_idx = song.new_instrument("Loop")
    smp = XMSample()
    smp.waveform = array.array('b', [1, 2, 3, 4])
    song.add_sample(inst_idx, smp)

    song.set_sample_loop(inst_idx, 1, start=1, length=2)
    got = song.get_sample(inst_idx, 1)
    assert (got.repeat_point, got.repeat_len, got.loop_type) == (1, 2, XMSample.LOOP_FORWARD)

    song.set_sample_loop(inst_idx, 1, start=0, length=4, loop_type='pingpong')
    assert song.get_sample(inst_idx, 1).loop_type == XMSample.LOOP_PINGPONG
    song.set_sample_loop(inst_idx, 1, start=0, length=4, loop_type='bidi')
    assert song.get_sample(inst_idx, 1).loop_type == XMSample.LOOP_PINGPONG
    song.set_sample_loop(inst_idx, 1, start=0, length=4, loop_type='none')
    assert song.get_sample(inst_idx, 1).loop_type == XMSample.LOOP_NONE
    song.set_sample_loop(inst_idx, 1, start=0, length=4, loop_type='forward')
    assert song.get_sample(inst_idx, 1).loop_type == XMSample.LOOP_FORWARD


def main() -> int:
    test_load_and_save_sample()
    test_set_sample_loop_default_and_string_types()
    print("OK: XM sample IO tests passed")
    return 0


if __name__ == "__main__":
    rc = main()
    if rc == 0:
        print("OK: test_xm_sample_io.py")
    raise SystemExit(rc)
