"""Type-checking smoke test: nodmod's public API as an installed package's users see it (#185).

Not a pytest module (the name does not match ``test_*.py``). Check it with mypy, which reads
nodmod's annotations through its ``py.typed`` marker::

    uv run --with mypy==2.4.1 mypy tests/typing_smoke.py

Running it (``python tests/typing_smoke.py``) exercises the same calls on the bundled music.
"""
from __future__ import annotations

import array
import gzip
import io
import os
import tempfile
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator

import nodmod
from nodmod import (AMSSample, AMSSong, CellView, EffectInfo, EffectView, IMFSample, IMFSong, ITSample, ITSong,
                    LoopInfo, MDLSample, MDLSong, MODSong, MPTMSong, NoteEvent, PlaybackRowView, ProbeResult, S3MSong,
                    SampleView, Song, SongView, SubsongInfo, XMSample, XMSong)
from nodmod.types import FileSource, FileTarget

if TYPE_CHECKING:
    from typing_extensions import assert_type
    PCMArray = array.array[Any]
else:
    def assert_type(value, _type):
        return value

MUSIC = Path(__file__).resolve().parents[1] / "music"


def loading(path: Path) -> Song:
    song = assert_type(nodmod.load_song(path), Song)
    assert_type(nodmod.load_song(str(path), verbose=False), Song)
    with open(path, "rb") as stream:
        assert_type(nodmod.load_song(stream, filename=path.name), Song)
    data = path.read_bytes()
    assert_type(nodmod.load_song(io.BytesIO(data)), Song)
    assert_type(nodmod.load_song_from_bytes(data, filename=path.name), Song)
    return song


class OwnReader:
    """A reader of one's own: ``read()`` is all nodmod needs (#227)."""

    def __init__(self, data: bytes) -> None:
        self._data = data

    def read(self) -> bytes:
        data, self._data = self._data, b""
        return data


class OwnWriter:
    def __init__(self) -> None:
        self.parts: list[bytes] = []

    def write(self, data: bytes) -> None:
        self.parts.append(bytes(data))


def streams(path: Path, out: Path) -> None:
    """Any binary reader or writer: ZIP members, gzip files, temporary files, one's own (#227)."""
    archive = out / "music.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.write(path, path.name)
    with zipfile.ZipFile(archive) as zf:
        with zf.open(path.name) as member:
            assert_type(nodmod.load_song(member), Song)
        with zf.open(path.name) as member:
            assert_type(nodmod.probe_file(member, filename=None), ProbeResult)
        with zf.open(path.name) as member:
            assert_type(nodmod.detect_format(member), "str | None")
        with zf.open(path.name) as member:
            MODSong().load(member, filename=path.name)
    packed = out / (path.name + ".gz")
    with gzip.open(packed, "wb") as gz_out:
        nodmod.load_song(path).save(gz_out)
    with gzip.open(packed, "rb") as gz_in:
        song = nodmod.load_song(gz_in, filename=path.name)
    with gzip.GzipFile(packed) as gz_file:
        assert_type(nodmod.probe_file(gz_file), ProbeResult)
    with tempfile.SpooledTemporaryFile() as spooled:
        song.save(spooled)
        spooled.seek(0)
        nodmod.load_song(spooled)
    assert_type(nodmod.load_song(OwnReader(path.read_bytes())), Song)
    assert_type(nodmod.detect_format(OwnReader(path.read_bytes()), filename=None), "str | None")
    writer = OwnWriter()
    song.save(writer)
    assert b"".join(writer.parts) == song.to_bytes()
    source: FileSource = OwnReader(path.read_bytes())
    target: FileTarget = io.BytesIO()
    MODSong().load(source)
    song.save(target)


def samples(out: Path) -> None:
    """Sample WAVs take what modules take: a path (``str``, ``bytes``, ``Path``) or a binary file object (#227)."""
    mod = MODSong()
    mod.load_sample_from_raw([0.0, 0.5, -0.5, 0.25] * 16, 1)
    wav = out / "sample.wav"
    mod.save_sample(1, wav)
    mod.save_sample(1, str(wav))
    mod.save_sample(1, os.fsencode(str(wav)))
    buffer = io.BytesIO()
    mod.save_sample(1, buffer)
    assert_type(mod.load_sample(wav), "tuple[int, nodmod.Sample]")
    mod.load_sample(io.BytesIO(buffer.getvalue()))
    mod.load_sample(OwnReader(buffer.getvalue()))

    xm = XMSong()
    inst = xm.new_instrument()
    assert_type(xm.load_sample(inst, wav), int)
    xm.load_sample(inst, io.BytesIO(buffer.getvalue()))
    xm.save_sample(inst, 1, wav)
    xm.save_sample(inst, 1, io.BytesIO())

    s3m = S3MSong()
    s3m.save_sample(s3m.load_sample(wav), io.BytesIO())
    it = ITSong()
    it.save_sample(it.load_sample(io.BytesIO(buffer.getvalue())), wav)
    assert_type(it.get_sample_pcm(1).tobytes(), bytes)
    assert_type(it.get_sample_pcm(1, normalized=True), list[float])
    it.replace_sample(1, wav)
    it.replace_sample(1, io.BytesIO(buffer.getvalue()))
    it.replace_sample(1, it.get_sample(1))
    with gzip.open(out / "sample.wav.gz", "wb") as gz_out:
        it.save_sample(1, gz_out)
    with gzip.open(out / "sample.wav.gz", "rb") as gz_in:
        nodmod.DBMSong().load_sample(gz_in)
    amsx = nodmod.AMSSong()
    amsx.load_sample(amsx.new_instrument(), wav)
    amsx.save_sample(1, 1, io.BytesIO())
    med = nodmod.MEDSong()
    med_idx, _ = med.load_sample(wav)
    med.save_sample(med_idx, io.BytesIO())
    assert_type(med.tempo_to_bpm(33), float)
    instrument_files(out)


def instrument_files(out: Path) -> None:
    """8SVX and .its samples (``file_format=``), .xi and .iti instruments (#236)."""
    mod = MODSong()
    mod.load_sample_from_raw([0.0, 0.5, -0.5, 0.25] * 16, 1)
    assert_type(mod.save_sample(1, out / "sample.8svx"), None)
    mod.save_sample(1, io.BytesIO(), file_format="8svx")
    mod.load_sample(out / "sample.8svx")

    it = ITSong()
    smp = it.load_sample_from_raw(b"\x01\x02\x03\x04", 1)
    assert_type(it.save_sample(smp, out / "sample.its"), None)
    it.save_sample(smp, io.BytesIO(), file_format="its")
    assert_type(it.load_sample(out / "sample.its"), int)
    inst = it.new_instrument("lead", smp)
    assert_type(it.save_instrument(inst, out / "lead.iti"), None)
    it.save_instrument(inst, io.BytesIO(), file_format="iti")
    assert_type(it.load_instrument(out / "lead.iti"), int)
    it.replace_sample(smp, out / "sample.its")
    mptm = nodmod.MPTMSong()
    assert_type(mptm.load_instrument(out / "lead.iti"), int)

    xm = XMSong()
    xm_inst = xm.new_instrument("pad")
    xm.load_sample(xm_inst, out / "sample.8svx")
    assert_type(xm.save_sample(xm_inst, 1, io.BytesIO(), file_format="wav"), None)
    assert_type(xm.save_instrument(xm_inst, out / "pad.xi"), None)
    with open(out / "pad.xi", "rb") as stream:
        assert_type(xm.load_instrument(stream), int)
    xm.save_instrument(xm_inst, io.BytesIO(), file_format="xi")


def probing(path: Path) -> None:
    result = assert_type(nodmod.probe_file(path), ProbeResult)
    assert_type(result.detected_format, "str | None")
    assert_type(result.supported, bool)
    assert_type(nodmod.probe_bytes(path.read_bytes(), filename=path.name), ProbeResult)
    assert_type(nodmod.detect_format(os.fspath(path)), "str | None")
    assert_type(nodmod.detect_format_from_bytes(path.read_bytes()), "str | None")
    # Compressed containers (#239): decompress= and max_uncompressed_size=, and ProbeResult.container.
    packed = gzip.compress(path.read_bytes())
    in_container = assert_type(nodmod.probe_bytes(packed, max_uncompressed_size=1 << 24), ProbeResult)
    assert_type(in_container.container, "str | None")
    assert in_container.container == "gzip"
    assert_type(nodmod.probe_file(io.BytesIO(packed), decompress=False), ProbeResult)
    assert_type(nodmod.detect_format(io.BytesIO(packed), decompress=True, max_uncompressed_size=1 << 24),
                "str | None")
    assert_type(nodmod.detect_format_from_bytes(packed, decompress=False), "str | None")
    assert_type(nodmod.load_song(io.BytesIO(packed), max_uncompressed_size=1 << 24), Song)
    assert_type(nodmod.load_song_from_bytes(packed, decompress=True), Song)


def formats(mod_path: Path, xm_path: Path, s3m_path: Path, out: Path) -> None:
    mod = MODSong()
    mod.load(mod_path)
    mod.save(out / "copy.mod")
    assert_type(mod.to_bytes(), bytes)
    assert_type(mod.copy(), MODSong)

    xm = XMSong()
    xm.load(xm_path)
    buffer = io.BytesIO()
    xm.save(buffer)
    assert_type(xm.to_bytes(), bytes)

    s3m = S3MSong()
    s3m.load(s3m_path)
    assert_type(s3m.to_bytes(), bytes)

    it = ITSong()
    it.save(out / "new.it")
    assert_type(it.copy(), ITSong)
    assert_type(nodmod.MPTMSong().copy(), nodmod.MPTMSong)


class MyMOD(MODSong):
    pass


class MyS3M(S3MSong):
    pass


class MyXM(XMSong):
    pass


class MyDBM(nodmod.DBMSong):
    pass


class MyAMS(nodmod.AMSSong):
    pass


class MyMED(nodmod.MEDSong):
    pass


def med_sequences() -> None:
    seq = nodmod.MEDSequence(name="main", order_list_raw=[0, 0x8000, 1], pattern_seq=[0, 1])
    assert_type(seq.name, str)
    assert_type(seq.pattern_seq, "list[int]")
    assert_type(seq.commands, "list[tuple[int, int, bytes]]")
    song = MyMED()
    song.version = 2
    song.sequences.append(seq)
    assert_type(song.copy(), MyMED)
    assert_type(song.was_packed, bool)
    synth = nodmod.MEDSynth(volume_table=[64, 0xFF], waveform_table=[0, 0xFF], volume_speed=1,
                            waveforms=[[0, 64, 127, 64, 0, -64, -128, -64]])
    assert_type(synth.volume_table, "list[int]")
    assert_type(synth.waveforms, "list[PCMArray]")
    assert_type(synth.sample, "PCMArray | None")
    assert_type(synth.is_hybrid, bool)
    assert_type(nodmod.MEDSample().synth, "nodmod.MEDSynth | None")
    sample = nodmod.MEDSample()
    sample.synth = synth


def subclass_copies(song: Song) -> None:
    assert_type(MyMOD().copy(), MyMOD)
    assert_type(MyS3M().copy(), MyS3M)
    assert_type(MyXM().copy(), MyXM)
    assert_type(MyDBM().copy(), MyDBM)
    assert_type(MyAMS().copy(), MyAMS)
    assert_type(nodmod.ULTSong().copy(), nodmod.ULTSong)
    assert_type(song.copy(), Song)


def views(song: Song) -> None:
    view = assert_type(song.view(), SongView)
    assert_type(view.n_channels, int)
    cells: Iterator[CellView] = song.iter_cells()
    for cell in cells:
        assert_type(cell.sequence_idx, "int | None")
        assert_type(cell.effect, str)
        break
    for effect in song.iter_effects():
        assert_type(effect, EffectView)
        assert_type(effect.command, "str | None")
        break
    for row in song.iter_playback_rows():
        assert_type(row, PlaybackRowView)
        assert_type(row.tempo, float)
        break
    loop = assert_type(song.get_loop_info(sequence=None, start_order=None), LoopInfo)
    assert_type(loop.loop_start_order, "int | None")
    for subsong in song.discover_subsongs():
        assert_type(subsong, SubsongInfo)
        assert_type(song.extract_subsong(subsong.start_order, sequence=subsong.sequence_idx), Song)
        assert_type(MODSong().extract_subsong(0), MODSong)
    for event in assert_type(song.iter_note_events(start_order=None, sequence=None), Iterator[NoteEvent]):
        assert_type(event.end_sec, float)
        assert_type(event.midi_note, "int | None")
        break
    for sample in song.iter_samples():
        assert_type(sample, SampleView)
        break
    info = assert_type(nodmod.decode_effect("F06", "mod"), EffectInfo)
    assert_type(info.command, str)
    assert_type(song.decode_effect("F06"), EffectInfo)
    assert_type(song.get_song_duration(), float)
    assert_type(song.get_duration(), float)
    assert_type(song.get_loop_info().total_seconds, float)
    assert_type(song.get_effect_descriptions(), "dict[str, str]")
    assert_type(song.to_dict(sequence_only=True), "dict[str, Any]")
    assert_type(song.to_json(indent=2), str)
    assert_type(song.to_midi(ppq=96), bytes)
    song.save_midi(io.BytesIO(), channel_mode="by_instrument")


def pcm() -> None:
    data = assert_type(nodmod.floats_to_pcm([0.0, 0.5, -0.5], 2), "PCMArray")
    assert_type(nodmod.pcm_to_floats(data), "list[float]")
    assert_type(nodmod.as_pcm([0, 1, -1], 1), "PCMArray")


def sample_parity() -> None:
    """The calls added to every format in 1.3.0 (#295 B10), and the renamed keywords (B11)."""
    xm = XMSong()
    inst = xm.new_instrument()
    xm.load_sample_from_raw(instrument_idx=inst, raw_bytes=[0.0, 0.5, -0.5, 0.0], sample_width=1)
    assert_type(xm.list_samples(), list[XMSample])
    assert_type(xm.get_sample_loop_type(inst, 1), str)
    assert_type(xm.sanitize_samples(), None)
    assert_type(xm.clear_envelope(inst, "volume"), None)
    assert_type(xm.get_sample(instrument_idx=inst, sample_idx=1), XMSample)
    assert_type(xm.copy_instruments_from(xm.copy(), instrument_indices=[inst]), "dict[int, int]")
    assert_type(xm.copy_pattern_from(src=XMSong(), src_pattern_idx=0), int)
    assert_type(IMFSong().list_samples(), list[IMFSample])
    assert_type(MDLSong().list_samples(), list[MDLSample])
    assert_type(AMSSong().list_samples(), list[AMSSample])
    for it in (ITSong(), MPTMSong()):
        assert_type(it.sanitize_samples(mode="coerce"), None)
        assert_type(it.list_samples(), list[ITSample])
    assert_type(MODSong().get_sample_loop_type(1), str)
    assert_type(S3MSong().get_sample_loop_type(1), str)


def common_notes(song: Song) -> None:
    song.set_note(0, 1, 0, 1, period="C-4")
    song.set_note_rc(0, 4, 1, 0, period="D-4")
    assert_type(song.get_note_raw(0, 4, 1), nodmod.Note)
    assert_type(song.get_note(0, 4, 1), nodmod.Note)
    assert_type(song.get_note_rc(0, 4, 1), nodmod.Note)
    assert_type(song.iter_cells(resolved=False), Iterator[CellView])
    assert_type(song.iter_rows(resolved=False), Iterator[nodmod.RowView])


def concrete_notes() -> None:
    mod = MODSong()
    mod.set_note_rc(0, 4, 1, sample_idx=1, period="C-4")
    xm = XMSong()
    xm.set_note(0, 1, 4, instrument_idx=1, period="C-4")
    assert_type(xm.get_note(0, 4, 1, resolved=False), nodmod.XMNote)
    assert_type(xm.get_note_rc(0, 4, 1), nodmod.XMNote)
    assert_type(xm.iter_cells(resolved=False), Iterator[CellView])
    assert_type(xm.iter_rows(), Iterator[nodmod.RowView])
    assert_type(ITSong().get_note_rc(0, 4, 1), nodmod.ITNote)
    assert_type(AMSSong().get_note(0, 4, 1), nodmod.AMSNote)
    ult = nodmod.ULTSong()
    for song in (mod, xm, ITSong(), ult, AMSSong()):
        common_notes(song)
    ult.set_effect2_rc(0, 4, 1, "C20")
    raw = assert_type(ult.get_note_raw(0, 4, 1), nodmod.ULTNote)
    assert_type(ult.get_note(0, 4, 1), nodmod.ULTNote)
    resolved = assert_type(ult.get_note_rc(0, 4, 1), nodmod.ULTNote)
    assert raw.instrument_idx == 0 and resolved.instrument_idx == 1
    assert_type(raw.effect2, str)
    assert raw.effect2 == resolved.effect2 == "C20"
    assert_type(nodmod.MEDSong().get_note_raw(0, 0, 0), nodmod.MEDNote)
    assert_type(nodmod.STPSong().get_note_raw(0, 0, 0), nodmod.STPNote)
    assert_type(nodmod.DIGISong().get_note(0, 0, 0), nodmod.Note)
    assert_type(nodmod.OKTSong().get_note(0, 0, 0), nodmod.Note)
    assert_type(nodmod.STMSong().get_note(0, 0, 0), nodmod.S3MNote)
    assert_type(nodmod.PTMSong().get_note(0, 0, 0), nodmod.S3MNote)
    assert_type(nodmod.DSMSong().get_note(0, 0, 0), nodmod.S3MNote)
    assert_type(nodmod.AMFSong().get_note(0, 0, 0), nodmod.S3MNote)
    assert_type(nodmod.PSMSong().get_note(0, 0, 0), nodmod.S3MNote)
    assert_type(nodmod.GDMSong().get_note(0, 0, 0), nodmod.GDMNote)
    assert_type(nodmod.DTMSong().get_note(0, 0, 0), nodmod.S3MNote)
    assert_type(nodmod.DSymSong().get_note(0, 0, 0), nodmod.Note)
    assert_type(nodmod.GTKSong().get_note(0, 0, 0), nodmod.S3MNote)
    assert_type(nodmod.GT2Song().get_note(0, 0, 0), nodmod.S3MNote)
    assert_type(nodmod.FARSong().get_note(0, 0, 0), nodmod.S3MNote)


def main() -> None:
    concrete_notes()
    intro = MODSong()
    intro.set_note(0, 0, 0, 1, 'C-4')
    joined = assert_type(nodmod.concatenate_songs([intro, intro]), MODSong)
    assert_type(joined.split_stems(), dict[int, MODSong])
    assert_type(joined.musical_diff(intro, max_differences=1), list[nodmod.MusicalDifference])
    assert_type(nodmod.musical_diff(intro, joined), list[nodmod.MusicalDifference])
    assert_type(joined.compact(), nodmod.CompactReport)
    assert_type(joined.optimize(), nodmod.CompactReport)
    effects = XMSong()
    assert_type(effects.set_vibrato(0, 0, 0, 1, 2, if_occupied='raise'), int | None)
    assert_type(effects.set_tempo(0, 1, 0, 125), int | None)
    mod_path, xm_path, s3m_path = MUSIC / "spice_it_up.mod", MUSIC / "catch_22.xm", MUSIC / "celestial_lullabye.s3m"
    song = loading(mod_path)
    probing(xm_path)
    with tempfile.TemporaryDirectory() as folder:
        formats(mod_path, xm_path, s3m_path, Path(folder))
        streams(mod_path, Path(folder))
        samples(Path(folder))
    views(song)
    subclass_copies(song)
    med_sequences()
    pcm()
    sample_parity()
    print("typing smoke: ok")


if __name__ == "__main__":
    main()
