"""IT binary field sizes, flags and volume-column mapping shared by the reader and writer."""

MIN_ROWS = 1
MAX_ROWS = 1024
HEADER_SIZE = 0xC0
INSTRUMENT_SIZE = 554
SAMPLE_HEADER_SIZE = 80
MIDI_CONFIG_SIZE = 4896
HISTORY_ENTRY_SIZE = 8
PATTERN_NAME_SIZE = 32
CHANNEL_NAME_SIZE = 20
# Longest sample loaded (in sample frames); longer lengths are cut to it. Protects
# against corrupt headers claiming gigabytes of (silent, missing) data.
MAX_SAMPLE_LENGTH = 0x10000000

# IT sample flags
SMP_DATA = 0x01
SMP_16BIT = 0x02
SMP_STEREO = 0x04
SMP_COMPRESSED = 0x08
SMP_LOOP = 0x10
SMP_SUSTAIN = 0x20
SMP_BIDI_LOOP = 0x40
SMP_BIDI_SUSTAIN = 0x80

# IT sample convert flags
CVT_SIGNED = 0x01
CVT_BIG_ENDIAN = 0x02
CVT_DELTA = 0x04
CVT_PTM8TO16 = 0x08
CVT_ADPCM = 0xFF
CVT_OPL = 0x40          # 12-byte OPL patch in place of PCM
OPL_PATCH_SIZE = 12

# (command letter, first raw value, last raw value, value offset) for the volume column.
VolumeColumn = tuple[tuple[str, int, int, int], ...]
VOLUME_COLUMN: VolumeColumn = (
    ('v', 0, 64, 0),
    ('a', 65, 74, 65),
    ('b', 75, 84, 75),
    ('c', 85, 94, 85),
    ('d', 95, 104, 95),
    ('e', 105, 114, 105),
    ('f', 115, 124, 115),
    ('p', 128, 192, 128),
    ('g', 193, 202, 193),
    ('h', 203, 212, 203),
    ('o', 223, 232, 223),  # extended sample offsets
)


def _decode_volume_column(raw: int, table: VolumeColumn = VOLUME_COLUMN) -> tuple[str, int]:
    """Convert an IT volume-column byte into ``(vol_cmd, vol_val)``."""
    for cmd, lo, hi, base in table:
        if lo <= raw <= hi:
            return cmd, raw - base
    return '', -1


def _encode_volume_column(cmd: str, value: int, table: VolumeColumn = VOLUME_COLUMN) -> int:
    """Convert ``(vol_cmd, vol_val)`` into an IT volume-column byte."""
    for letter, lo, hi, base in table:
        if letter == cmd:
            if not 0 <= value <= hi - base:
                raise ValueError(f"Invalid volume-column value {cmd}{value} (expected 0-{hi - base}).")
            return base + value
    raise ValueError(f"Invalid volume-column command {cmd!r}.")
