"""15-sample Soundtracker modules: recognizing them and telling their versions apart.

The first Amiga trackers (Ultimate Soundtracker and the Soundtrackers that
followed it) wrote MODs with 15 samples and no format tag, so a file can only
be recognized by checking that its header makes sense. Their versions also
gave some effects different meanings. Both are decided here by heuristics on
the header, the samples and the effects, so nodmod reads and times these files
by the rules of the Soundtracker that probably wrote them.

Layout: 20-byte title, 15 sample headers of 30 bytes, song length, a byte that
Ultimate Soundtracker 1.8 and later read as the tempo (120 = the default),
128 orders, then 1024-byte patterns from offset 600 and the sample data.
"""

from __future__ import annotations

from ._song_util import _index

HEADER_SIZE = 600
PATTERN_SIZE = 64 * 4 * 4
DEFAULT_TEMPO_BYTE = 0x78  # 120: no tempo change (VBlank timing at 125 BPM)

# Versions, oldest first; the index is what the heuristics compare.
VERSIONS = (
    "Ultimate Soundtracker 1.0-1.21",
    "Ultimate Soundtracker 1.8-2.0",
    "SoundTracker 2.0 / D.O.C. SoundTracker II",
    "Defjam Soundtracker III / Alpha Flight SoundTracker IV / D.O.C. SoundTracker IV / VI",
    "D.O.C. SoundTracker IX",
    "Master Soundtracker 1.0",
    "SoundTracker 2.0 / 2.1 / 2.2",
)
UST1_00, UST1_80, ST2_00_EXTERMINATOR, ST_III, ST_IX, MST1_00, ST2_00 = range(len(VERSIONS))

# ProTracker's 36 periods (C-1 to B-3 in ProTracker's octaves).
_PERIODS = (856, 808, 762, 720, 678, 640, 604, 570, 538, 508, 480, 453, 428, 404, 381, 360, 339, 320,
            302, 285, 269, 254, 240, 226, 214, 202, 190, 180, 170, 160, 151, 143, 135, 127, 120, 113)
_NEAR_PERIODS = frozenset(p + d for p in _PERIODS for d in (-1, 0, 1))  # some files are off by one
MAX_FIRST_PATTERN_ERRORS = 16


def max_pattern_errors(n_patterns: int) -> int:
    """Maximum total malformed-cell score across the played patterns."""
    return max(512, n_patterns * 128)


def _bogus(byte: int) -> bool:
    """A control or 8-bit character: unlikely in a Soundtracker name, so it counts against the file."""
    return byte != 0 and (byte < 32 or byte >= 128)


def _name_kind(raw: bytes) -> str:
    """``'valid'`` (text then NULs), ``'empty'`` (NULs only) or ``'invalid'``."""
    found_null = found_text = False
    for byte in raw:
        if _bogus(byte):
            return 'invalid'
        if byte == 0:
            found_null = True
        elif found_null:
            return 'invalid'
        else:
            found_text = True
    if not found_null:
        return 'invalid'
    return 'valid' if found_text else 'empty'


def malformed_cells(block: bytes | bytearray, extended: bool) -> int:
    """Count unlikely bytes in 4-byte pattern cells (sample numbers past 15/31, odd periods)."""
    mask = 0xE0 if extended else 0xF0
    count = 0
    for i in range(0, len(block) - 3, 4):
        if block[i] & mask:
            count += 1
        if not extended:
            period = ((block[i] & 0x0F) << 8) | block[i + 1]
            if period and period != 0xFFF and period not in _NEAR_PERIODS:
                count += 2
    return count


def sample_header(data: bytes | bytearray, index: int) -> tuple[bytes, int, int, int, int, int]:
    """``(name, length_words, finetune, volume, loop_start_bytes, loop_length_words)`` of sample ``index`` (0-14)."""
    h = data[20 + 30 * index:50 + 30 * index]
    return (bytes(h[:22]), int.from_bytes(h[22:24], 'big'), h[24], h[25],
            int.from_bytes(h[26:28], 'big'), int.from_bytes(h[28:30], 'big'))


def looks_like_soundtracker(data: bytes | bytearray) -> bool:
    """Return True if ``data`` passes the plausibility checks for a 15-sample Soundtracker module.

    The title and sample names must be mostly text; volumes, sample lengths, the
    song length, the tempo byte and the pattern numbers must be in range; some
    sample must be audible; the first pattern must hold few unlikely cells; and
    the header must not be a SoundFX one (see :func:`soundfx_header`).
    """
    if len(data) < HEADER_SIZE + PATTERN_SIZE:
        return False
    invalid_title = sum(_bogus(b) for b in data[:20])
    invalid = invalid_title
    total_length = all_volumes = valid_names = invalid_names = 0
    for index in range(15):
        name, length, finetune, volume, _, _ = sample_header(data, index)
        invalid += sum(_bogus(b) for b in name)
        if finetune != 0:
            invalid += 16
        kind = _name_kind(name)
        valid_names += kind == 'valid'
        invalid_names += kind == 'invalid'
        if invalid > 48 or volume > 64 or length > 37000:
            return False
        total_length += length
        all_volumes |= volume
    if invalid_title > 5 and (valid_names < 4 or invalid_names > 1):
        return False
    if total_length == 0 or all_volumes == 0:  # no audible sample: probably not a module
        return False
    song_length, tempo_byte = data[470], data[471]
    max_pattern = max(data[472:600])
    if song_length > 128 or tempo_byte > 220 or max_pattern > 63:
        return False
    if tempo_byte == 0 and song_length == 0 and max_pattern == 0:
        return False
    first = data[HEADER_SIZE:HEADER_SIZE + PATTERN_SIZE]
    return malformed_cells(first, False) <= MAX_FIRST_PATTERN_ERRORS and not soundfx_header(data)


def soundfx_header(data: bytes | bytearray) -> bool:
    """Whether ``data`` starts with a valid SoundFX header once its signature is put back (see
    :func:`soundfx_samples`): a SoundFX module, whose signature may be damaged, and no Soundtracker module."""
    return soundfx_samples(data) is not None


def soundfx_samples(data: bytes | bytearray) -> int | None:
    """15 or 31 if ``data`` starts with a valid SoundFX header once its signature is put back (``SONG`` at bytes
    60-63 for 15 samples, ``SO31`` at bytes 124-127 for 31, #344), else None. In a Soundtracker module, bytes
    0-59 and 0-123 are the title and the first sample headers: text, read as SoundFX sample lengths, gives
    lengths SoundFX refuses.
    """
    from .sfxsong import sfx_header_problem
    if len(data) >= 64 and sfx_header_problem(bytes(data[:60]) + b'SONG' + bytes(data[64:])) is None:
        return 15
    if len(data) >= 128 and sfx_header_problem(bytes(data[:124]) + b'SO31' + bytes(data[128:])) is None:
        return 31
    return None


def pattern_count(data: bytes | bytearray, total_sample_bytes: int, size: int | None = None) -> int | None:
    """Number of stored patterns, or None if the file is too short to be a module.

    Patterns named only by orders past the song length ("hidden" ones) count
    unless the first of them looks like sample data.

    :param size: The file's size, when ``data`` holds only its start (at least its header and the pattern
        after the last one the orders name; default: ``len(data)``).
    """
    song_length, orders = data[470], data[472:600]
    n_patterns = max(orders) + 1
    official = max(orders[:song_length], default=-1) + 1
    if n_patterns != official:
        block = data[HEADER_SIZE + official * PATTERN_SIZE:HEADER_SIZE + (official + 1) * PATTERN_SIZE]
        if len(block) < PATTERN_SIZE or malformed_cells(block, True) > 64:
            n_patterns = official
    if data[471] == 0 and song_length == 0 and n_patterns <= 1:
        return None
    required = n_patterns * PATTERN_SIZE + total_sample_bytes
    if (len(data) if size is None else size) - HEADER_SIZE < required - min(required, 65536):  # slack for cut files
        return None
    return n_patterns


def guess_version(data: bytes | bytearray, n_patterns: int) -> tuple[int, bool]:
    """Guess which Soundtracker wrote the file from its samples and effects.

    :return: ``(version index into VERSIONS, uses_auto_slides)``. ``uses_auto_slides``:
        ``Exy`` cells are the auto volume slides of later Soundtrackers.
    :raises ValueError: The played patterns hold too much garbage to be a module.
    """
    version = UST1_00
    disk_names_absent = True  # no sample name starts with a sample-disk prefix ("st-xx:")
    for index in range(15):
        name, length, _, _, loop_start, _ = sample_header(data, index)
        if name[:3] in (b'st-', b'ST-') and name[5:6] == b':':
            disk_names_absent = False
        if length > 4999 or loop_start > 9999:  # UST only handles samples up to 9999 bytes
            version = max(version, MST1_00)
    tempo_byte = data[471] or DEFAULT_TEMPO_BYTE
    if data[:6] == b'jjk55\x00':
        tempo_byte = DEFAULT_TEMPO_BYTE
    if tempo_byte != DEFAULT_TEMPO_BYTE:
        if version > UST1_80:
            version = max(version, ST_IX if disk_names_absent else MST1_00)
        else:
            version = max(version, UST1_80 if disk_names_absent else ST2_00_EXTERMINATOR)

    orders = set(data[472:472 + data[470]])
    illegal = total_dxx = 0
    auto_slides = False
    for pat in range(n_patterns):
        block = data[HEADER_SIZE + pat * PATTERN_SIZE:HEADER_SIZE + (pat + 1) * PATTERN_SIZE].ljust(PATTERN_SIZE, b'\x00')
        if pat in orders:
            illegal += malformed_cells(block, False)
            if illegal > max_pattern_errors(n_patterns):
                raise ValueError("Too much invalid pattern data for a Soundtracker module.")
        n_dxx = pattern_auto_slides = empty_after_dxx = 0
        has_0xy_arpeggio = has_1xy_arpeggio = False
        for row in range(64):
            for channel in range(4):
                cell = block[row * 16 + channel * 4:row * 16 + channel * 4 + 4]
                command, param = cell[2] & 0x0F, cell[3]
                if empty_after_dxx and cell == b'\x00\x00\x00\x00':
                    empty_after_dxx = (empty_after_dxx + 1) & 0xFF
                    if empty_after_dxx > 32:
                        version = ST2_00  # a long gap after Dxx: it was a pattern break
                else:
                    empty_after_dxx = 0
                if command == 0:
                    if version < ST2_00_EXTERMINATOR and not has_1xy_arpeggio and param in (0x37, 0x47, 0x11, 0x30, 0x40):
                        version = ST_IX if tempo_byte != DEFAULT_TEMPO_BYTE else ST2_00_EXTERMINATOR
                        has_0xy_arpeggio = True
                elif command in (1, 2):
                    if param > 0x1F and version == UST1_80:
                        version = UST1_80 if disk_names_absent else UST1_00
                    elif command == 1 and 0 < param < 3:
                        version = max(version, ST2_00_EXTERMINATOR)  # not an arpeggio
                    elif command == 1 and param in (0x37, 0x47) and version <= ST2_00_EXTERMINATOR:
                        version = UST1_80 if disk_names_absent else UST1_00
                        has_1xy_arpeggio = True
                elif command == 0x0B:
                    version = ST2_00
                elif command in (0x0C, 0x0D, 0x0E):
                    version = max(version, ST2_00_EXTERMINATOR)
                    if command == 0x0D:
                        empty_after_dxx = 1
                        if not (param == 0 and row == 0):
                            n_dxx = (n_dxx + 1) & 0xFF
                    elif command == 0x0E:
                        pattern_auto_slides = (pattern_auto_slides + 1) & 0xFF
                        if param > 1 or pattern_auto_slides > 1:
                            auto_slides = True
                elif command == 0x0F:
                    version = max(version, ST_III)
        if 0 < n_dxx < 3:
            version = ST2_00  # a few Dxx in a pattern: pattern breaks
        if has_0xy_arpeggio and has_1xy_arpeggio and version > UST1_80:
            version = UST1_80
        total_dxx += n_dxx
    if total_dxx > n_patterns + 32 and version == ST2_00:
        version = MST1_00
    return version, auto_slides


def cia_tempo(tempo_byte: int, title: bytes = b'') -> float:
    """The tempo (BPM) a Soundtracker tempo byte gives: 125 for the default byte, else CIA timing."""
    tempo_byte = _index('tempo byte', tempo_byte)   # TypeError for a bool or a non-int
    if tempo_byte == 0 or title[:6] == b'jjk55\x00':
        tempo_byte = DEFAULT_TEMPO_BYTE
    if tempo_byte == DEFAULT_TEMPO_BYTE:
        return 125.0
    return (709379.0 * 125.0 / 50.0) / ((240 - tempo_byte) * 122.0)


def played_effect(effect: str, version: int, auto_slides: bool) -> str:
    """The ProTracker effect a stored Soundtracker effect plays as (``''`` for none).

    Ultimate Soundtracker knows only ``1xy`` (arpeggio) and ``2xy`` (pitch bend:
    up by y, else down by x). Later versions read ``Dxy`` as a volume slide
    (SoundTracker 2.0-2.2: a pattern break), only ``Fxx``'s low nibble, and
    ``Exy`` as an auto volume slide in some files (played here as ``Axy``).
    """
    version = _index('version', version)   # TypeError for a bool or a non-int
    if len(effect) != 3:
        return ''
    command, param = int(effect[0], 16), int(effect[1:], 16)
    if command == 0x0D:
        if version != ST2_00:
            command = 0x0A
        else:
            param = 0
    elif command == 0x0C:
        param &= 0x7F
    elif command == 0x0E and (param > 1 or version < ST_IX) and auto_slides:
        return f"A{param:02X}"
    elif command == 0x0F:
        param &= 0x0F
    if version <= UST1_80:
        if command == 1:
            return f"0{param:02X}"
        if command == 2:
            if param & 0x0F:
                return f"1{param & 0x0F:02X}"
            if param >> 4:
                return f"2{param >> 4:02X}"
        return ''
    if command == 0 and param == 0:
        return ''
    return f"{command:X}{param:02X}"
