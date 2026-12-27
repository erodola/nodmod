"""Helpers for encoding and decoding tracker effect-column commands.

Two families of helpers live here:

- ``decode_effect(effect, fmt)``: an effect's command, parameter and nibbles
  in any format; ``is_speed_effect`` / ``is_tempo_effect`` take ``fmt`` too.
- MOD-style codecs (``decode_mod_effect``, ``encode_mod_effect``, ...) for the
  ``0``-``F`` command set shared by MOD and XM.
- ``EFFECT_CODES``: for every format, how each *named* effect (``'vibrato'``,
  ``'volume_slide'``, ``'reverb'``, ...) is written in that format's effect
  column. The ``Song.set_*`` effect helpers use these tables, so one call such
  as ``song.set_vibrato(...)`` writes ``4xy`` in a MOD or XM file and ``Hxy``
  in an S3M or IT file. ``format_named_effect`` is the lookup.
"""

from __future__ import annotations

import functools
import operator
from dataclasses import dataclass
from typing import Any

from .views import EffectView

# Effect commands past a format's last letter (S3M/IT command bytes 27-255, XM
# effect types 36-255) have no letter, but some trackers store them. They load as
# the Private Use Area character U+E000 + command, so they cannot be mistaken for
# a letter command and save unchanged.
_UNNAMED_EFFECT_BASE = 0xE000


def _unnamed_effect_command(char: str) -> int | None:
    """Return the command byte stored in an unnamed-effect character, or None for any other character."""
    command = ord(char) - _UNNAMED_EFFECT_BASE
    return command if 0 < command <= 0xFF else None


def _winning_effect(fmt: str, cell: Any) -> tuple[str, int] | None:
    """Resolve formats where the columns of one cell compete for a single effect."""
    if fmt == 'imf':
        from .imfsong import _loaded_effect
        kind, param = _loaded_effect(cell.effect, cell.effect2)
        return ('global_volume' if kind == 'GLOBALVOL' else kind.lower()), param
    if fmt == 'mdl':
        from .mdlsong import _played
        return _played(bool(cell.volume), cell.effect, cell.effect2)
    if fmt == 'ams':
        from .amssong import AMSSong
        return AMSSong._played_text_effect(cell)
    return None


def _played_effect_letter(effect: str) -> str:
    """Return the command letter S3M/IT players act on for ``effect`` (upper case).

    An S3M/IT command byte ``c`` plays as the character ``c | 0x40``,
    so a command past Z such as 0x42 plays as ``B``; commands that do not land
    on an uppercase letter do nothing.
    """
    command = _unnamed_effect_command(effect[0])
    if command is not None:
        return chr(command | 0x40)
    return effect[0].upper()

__all__ = [
    'EffectInfo',
    'decode_effect',
    'decode_mod_effect',
    'encode_mod_effect',
    'split_xy',
    'merge_xy',
    'is_speed_effect',
    'is_tempo_effect',
    'EFFECT_CODES',
    'format_named_effect',
]


@dataclass(frozen=True)
class EffectInfo:
    """A decoded effect: its command, argument and nibbles, and what it does.

    ``name`` is the effect's name in ``EFFECT_CODES`` (``'vibrato'``, ``'speed'``,
    ...), or ``None`` for commands without one. ``value`` is its parameter as
    ``format_named_effect`` takes it, so ``format_named_effect(fmt, name, value)``
    writes the same text back (for a pattern break, the row number). A pattern
    break whose digits are not decimal (``D0A``, ``DFF``) gives the row players
    compute (10, 165); written back, it is in decimal digits (``D10``), and rows
    above 99 are refused.
    """

    raw: str
    command: str
    arg: int
    x: int
    y: int
    is_extended: bool
    extended_cmd: str | None
    name: str | None = None
    value: int | None = None


def _as_int(value: Any, error: str) -> int:
    """``value`` as a Python ``int`` (numpy integers and 0-d integer arrays too, whose own arithmetic would
    overflow: ``np.int8(15) << 4`` is -16); TypeError ``error`` for a bool or anything else."""
    if value.__class__ is int:
        return value
    if isinstance(value, bool):
        raise TypeError(error)
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(error) from None


def split_xy(arg: int) -> tuple[int, int]:
    """Split an 8-bit argument into high and low nibbles."""
    arg = _as_int(arg, f"Invalid arg type {type(arg).__name__} (expected int).")
    if arg < 0 or arg > 255:
        raise ValueError(f"Invalid arg {arg} (expected 0-255).")
    return (arg >> 4) & 0x0F, arg & 0x0F


def merge_xy(x: int, y: int) -> int:
    """Merge high/low nibbles into one 8-bit argument."""
    x, y = _as_int(x, "x and y must be integers."), _as_int(y, "x and y must be integers.")
    if x < 0 or x > 15:
        raise ValueError(f"Invalid x nibble {x} (expected 0-15).")
    if y < 0 or y > 15:
        raise ValueError(f"Invalid y nibble {y} (expected 0-15).")
    return (x << 4) | y


def encode_mod_effect(command: str, arg: int) -> str:
    """Encode a MOD-style effect command and argument into canonical text."""
    if not isinstance(command, str):
        raise TypeError(f"Invalid command type {type(command).__name__} (expected str).")
    cmd = command.strip().upper()
    if len(cmd) != 1 or cmd[0] not in '0123456789ABCDEF':
        raise ValueError(f"Invalid MOD effect command {command!r} (expected one hex character).")
    arg = _as_int(arg, f"Invalid arg type {type(arg).__name__} (expected int).")
    if arg < 0 or arg > 255:
        raise ValueError(f"Invalid arg {arg} (expected 0-255).")
    return f"{cmd}{arg:02X}"


def decode_mod_effect(effect: str | EffectInfo | EffectView) -> EffectInfo:
    """Decode a MOD-style three-character effect string."""
    if isinstance(effect, (EffectInfo, EffectView)):
        effect = effect.raw
    if not isinstance(effect, str):
        raise TypeError(f"Invalid effect type {type(effect).__name__} (expected str).")
    raw = effect.strip().upper()
    if len(raw) != 3:
        raise ValueError(f"Invalid MOD effect {effect!r} (expected 3 characters).")
    cmd = raw[0]
    if cmd not in '0123456789ABCDEF':
        raise ValueError(f"Invalid MOD effect command {cmd!r} in {effect!r}.")
    try:
        arg = int(raw[1:], 16)
    except ValueError as exc:
        raise ValueError(f"Invalid MOD effect argument {raw[1:]!r} in {effect!r}.") from exc
    x, y = split_xy(arg)
    is_extended = cmd == 'E'
    return EffectInfo(
        raw=raw,
        command=cmd,
        arg=arg,
        x=x,
        y=y,
        is_extended=is_extended,
        extended_cmd=f"E{x:X}" if is_extended else None,
    )


# Effect column of each format: the command characters, and the commands whose
# parameter is a sub-command (high nibble) and its value (low nibble).
_EFFECT_COMMANDS = {
    'mod': '0123456789ABCDEF',
    'xm': '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ',
    's3m': '@ABCDEFGHIJKLMNOPQRSTUVWXYZ',
    'it': 'ABCDEFGHIJKLMNOPQRSTUVWXYZ',
    'mptm': 'ABCDEFGHIJKLMNOPQRSTUVWXYZ#\\:+*',  # IT's, then MPTM's own: #, \\, :, + and *
    'stm': 'ABCDEFGHIJKLMNO',  # K-O can be entered in Scream Tracker 2 but do nothing
    'mtm': '0123456789ABCDEF',
    'dtm': '0123456789ABCDEF',
    'dtm206': '0123456789ABCDEFGHPRTY',
    'dsym': '0123456789ABCDEF',
    'gtk': 'ABCDEFGHJKLORSTVWX',
    'gt2': 'ABCDEFGHJKLORSTVWX',
    'dsm': '0123456789ABCDEF',
    'gdm': '0123456789ABCDEFGHIJKLMNOPQRSTUV',
    'psm': 'ABCDEFGHJKLOQRST',
    'amf': 'ABCDEFGHIJKLOQSTX',
    'asylum': '0123456789ABCDEFR',
    '669': 'ABCDEFGHIJKLMNOP',  # I-P are stored but do nothing; the parameter is one hex digit
    'digi': '0123456789ABCDEF',
    'okt': '0123456789ABCDEFGHIJKLMNOPQRSTUV',  # Oktalyzer's command numbers 0-31 in base 32
    'sfx': '0123456789ABCDEF',  # SoundFX's own commands 1-9; the others are stored but do nothing
    'ptm': '0123456789ABCDEFGHIJKLMN',  # PolyTracker: ProTracker's 0-F, then its own commands 0x10-0x17
    'far': '0123456789ABCDEF',  # Farandole: a command and one hex digit, written X0Y
    'stp': '0123456789ABCDEF',  # Soundtracker Pro II: a command byte and a parameter byte, four hex digits
    'ult': '0123456789ABCDEF',  # UltraTracker: ProTracker's letters, in two effect columns per cell
    'imf': '123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ',  # Imago Orpheus: commands 1-0x23, in two effect columns per cell
    'dbm': '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ',  # DigiBooster Pro: commands 0-35, in two effect columns per cell
    'mdl': '0123456789ABCDEFGHIJKL',  # Digitrakker: 1-F in the first effect column, G-L and 7-F in the second
    'ams': '0123456789ABCDEF',  # Velvet Studio / Extreme's Tracker: a command byte (00-3F) and a parameter byte
    'med': '0123456789ABCDEF',  # OctaMED: a command byte and a parameter byte, four hex digits
}
_EXTENDED_COMMANDS = {'mod': 'E', 'xm': 'EX', 's3m': 'S', 'it': 'S', 'mptm': 'S', 'stm': '', 'mtm': 'E', '669': '', 'digi': 'E',
                      'dsm': 'E', 'gdm': 'EU', 'psm': 'S', 'amf': 'S', 'asylum': 'E',
                      'dtm': 'E', 'dtm206': 'E', 'dsym': 'E', 'gtk': 'S', 'gt2': 'S',
                      'okt': '', 'sfx': '', 'ptm': 'E', 'far': '', 'stp': ('4E',),
                      'ult': 'E', 'imf': 'X', 'dbm': 'E', 'mdl': 'E', 'ams': ('0E', '1E'), 'med': ()}


# Formats whose cells use another format's effect commands (STX stores Scream Tracker 2's; every
# OctaMED version, OctaMED's).
_FORMAT_ALIASES = {'stx': 'stm', 'sfx2': 'sfx', 'mmd0': 'med', 'mmd1': 'med', 'mmd2': 'med', 'mmd3': 'med'}


def _check_format(fmt: str) -> str:
    key = fmt.lower().lstrip('.') if isinstance(fmt, str) else fmt
    key = _FORMAT_ALIASES.get(key, key)
    if key not in _EFFECT_COMMANDS:
        raise ValueError(f"Unknown format {fmt!r} (expected 'mod', 'xm', 's3m', 'it', 'mptm', 'stm', 'stx', 'mtm', "
                         "'669', 'digi', 'okt', 'sfx', 'ptm', 'far', 'stp', 'ult', 'imf', 'dbm', 'mdl', 'ams', "
                         "'dsm', 'gdm', 'psm', 'amf', 'dtm', 'dtm206', 'dsym', 'gtk', 'gt2', 'asylum' or "
                         "'med').")
    return key


def decode_effect(effect: str | EffectInfo | EffectView, fmt: str = 'mod') -> EffectInfo:
    """Decode an effect using a format key from ``EFFECT_CODES``.

    For AMF, use ``'amf'`` for DSMI or ``'asylum'`` for Asylum V1.0.
    DTM 2.06 adds commands under ``'dtm206'``. Their letters also decode under ``'dtm'``.
    STX uses STM commands and accepts either key.

    Effects are a command character and two hex digits, except in Soundtracker
    Pro II (``'stp'``), Velvet Studio / Extreme's Tracker (``'ams'``) and OctaMED
    (``'med'``): four hex digits, a command byte and a parameter byte (``'4F06'``;
    ``command`` is ``'4F'``; AMS commands go from ``00`` to ``3F``). In STP ``Fxyz`` sets a
    12-bit CIA tempo (``command`` ``'F'`` followed by its first digit).
    Digital Symphony also has five-digit native effects. The first two digits
    are the command, the last three the argument. In this form ``x`` and
    ``y`` give the two low nibbles of the argument.

    ``decode_effect('SB2', 's3m')`` gives command ``'S'``, argument ``0xB2``,
    nibbles ``x=0xB``, ``y=2`` and the extended command ``'SB'`` (pattern loop).
    Extended commands are ``Exy`` in MOD (and DBM and MDL), ``Exy`` and ``Xxy`` in XM, ``Sxy`` in S3M and IT, ``Xxy`` in IMF,
    ``0Exy`` and ``1Exy`` in AMS.
    Commands past the format's last letter (see ``_unnamed_effect_command``) decode
    with that character as the command.

    :raises ValueError: The format cannot store ``effect``.
    """
    if isinstance(effect, (EffectInfo, EffectView)):
        effect = effect.raw
    if type(effect) is str and type(fmt) is str:
        return _decode_effect_cached(effect, fmt)
    return _decode_effect(effect, fmt)


# Songs hold few distinct effects, decoded again and again. An EffectInfo cannot change, so the
# decoded ones are shared; errors are not cached (each call raises anew). Only plain strings go
# through the cache: other arguments may not be hashable, or not hash and compare as their text.
@functools.lru_cache(maxsize=4096)
def _decode_effect_cached(effect: str, fmt: str) -> EffectInfo:
    return _decode_effect(effect, fmt)


def _decode_effect(effect: str, fmt: str) -> EffectInfo:
    key = _check_format(fmt)
    if not isinstance(effect, str):
        raise TypeError(f"Invalid effect type {type(effect).__name__} (expected str).")
    raw = effect.strip()
    if key in ('stp', 'ams', 'med'):
        return _decode_byte_pair_effect(effect, raw, key)
    if key == 'dsym' and len(raw) == 5:
        from ._dsym_codec import effect_text, parse_effect, tempo
        name: str | None
        value: int | None
        text = raw.upper()
        command, arg = parse_effect(text)
        x, y = split_xy(arg & 255)
        if command == 0x09:
            name, value = 'sample_offset', arg // 2
        elif command in (0x0B, 0x0F):
            name, value = _template_meaning(effect_text(command, min(255, arg)), key)
        elif command in (0x16, 0x1E):
            name, value = _template_meaning(effect_text(command, min(15, arg)), key)
        elif command == 0x2F:
            name, value = ('tempo', tempo(arg)) if arg else (None, None)
        elif command == 0x30:
            name, value = 'panning', arg & 7
        else:
            name, value = _template_meaning(effect_text(command, arg), key)
        return EffectInfo(text, f'{command:02X}', arg, x, y, False, None, name, value)
    if len(raw) != 3:
        raise ValueError(f"Invalid {key.upper()} effect {effect!r} (expected 3 characters).")
    if key == 'dtm' and raw[0].upper() in 'GHPRTY':
        key = 'dtm206'
    unnamed = _unnamed_effect_command(raw[0]) is not None and key not in (
        'mod', 'mtm', 'digi', 'okt', 'sfx', 'ptm', 'far', 'ult', 'mdl', 'dsm', 'asylum', 'gdm', 'psm', 'amf',
        'dsym')
    cmd = raw[0] if unnamed else raw[0].upper()
    if not unnamed and cmd not in _EFFECT_COMMANDS[key]:
        raise ValueError(f"Invalid {key.upper()} effect command {raw[0]!r} in {effect!r}.")
    if any(c not in '0123456789ABCDEF' for c in raw[1:].upper()):
        raise ValueError(f"Invalid {key.upper()} effect argument {raw[1:]!r} in {effect!r}.")
    arg = int(raw[1:], 16)
    x, y = split_xy(arg)
    is_extended = cmd in _EXTENDED_COMMANDS[key]
    text = cmd + raw[1:].upper()
    name, value = _effect_meaning(text, key) if not unnamed else (None, None)
    return EffectInfo(
        raw=text,
        command=cmd,
        arg=arg,
        x=x,
        y=y,
        is_extended=is_extended,
        extended_cmd=f"{cmd}{x:X}" if is_extended else None,
        name=name,
        value=value,
    )


def _decode_byte_pair_effect(effect: str, raw: str, key: str) -> EffectInfo:
    """``decode_effect`` for Soundtracker Pro II, AMS and OctaMED: a command byte and a parameter byte, as four
    hex digits."""
    text = raw.upper()
    example = {'stp': '4F06', 'ams': '0F06', 'med': '0906'}[key]
    if len(text) != 4 or any(c not in '0123456789ABCDEF' for c in text):
        raise ValueError(f"Invalid {key.upper()} effect {effect!r} (expected four hex digits: a command byte and a "
                         f"parameter byte, e.g. '{example}').")
    if key == 'ams' and int(text[:2], 16) > 0x3F:
        raise ValueError(f"Invalid AMS effect {effect!r} (the command byte goes from 00 to 3F).")
    cmd, arg = text[:2], int(text[2:], 16)
    x, y = split_xy(arg)
    is_extended = cmd in _EXTENDED_COMMANDS[key]
    name, value = _effect_meaning(text, key)
    return EffectInfo(raw=text, command=cmd, arg=arg, x=x, y=y, is_extended=is_extended,
                      extended_cmd=f"{cmd}{x:X}" if is_extended else None, name=name, value=value)


def is_speed_effect(effect: str | EffectInfo | EffectView, fmt: str = 'mod') -> bool:
    """Return True if ``effect`` sets the speed (ticks per row): ``F01``-``F1F`` in MOD/XM/DBM, ``A01``-``AFF`` in
    S3M/IT/STM, ``4F01``-``4F1F`` and ``0Fxy`` (``x`` from 1) in STP, ``F00``-``F2F`` in ULT, ``F01``-``FFF`` in MDL,
    ``0F01``-``0F1F`` in AMS, ``0901``-``0920`` in MED."""
    info = decode_effect(effect, fmt)
    if info.name == 'fractional_speed':                  # STP 0Fxy: speed x (0 keeps it)
        return info.x >= 1
    if info.name == 'speed' and info.value == 0 and _check_format(fmt) == 'ult':
        return True                                      # UltraTracker F00: speed 6 and tempo 125
    return info.name == 'speed' and info.value is not None and info.value >= 1   # (MED: 0901-0920)


def is_tempo_effect(effect: str | EffectInfo | EffectView, fmt: str = 'mod') -> bool:
    """Return True if ``effect`` sets the tempo (BPM): ``F20``-``FFF`` in MOD/XM/DBM, ``T20``-``TFF`` in S3M/IT,
    ``4F20``-``4FFF`` and ``F001``-``FFFF`` (a CIA timer value) in STP, ``F30``-``FFF`` in ULT, ``701``-``7FF``
    in MDL (Digitrakker sets any tempo from 1; ``700`` sets none), ``0F20``-``0FFF`` in AMS, ``0F01``-``0FF0`` in
    MED (a MED tempo value, not BPM: see ``MEDSong.tempo_to_bpm``).

    S3M/IT tempo slides (``T0x``, ``T1x``) are not counted. STM ``Axx`` sets the
    speed and, with it, the tick length (so the tempo): it counts as both, and
    so does ULT ``F00`` (speed 6 and tempo 125).
    """
    info = decode_effect(effect, fmt)
    if _check_format(fmt) == 'stm':
        return info.name == 'speed' and info.value is not None and info.value >= 1
    if info.name == 'speed' and info.value == 0 and _check_format(fmt) == 'ult':
        return True
    if info.name == 'cia_tempo':                         # STP Fxyz: a CIA timer value (F000 does nothing)
        return info.value != 0
    lowest = 1 if _check_format(fmt) in ('mdl', 'med', 'dsym') else 0x20
    return info.name == 'tempo' and info.value is not None and info.value >= lowest  # 669 and Oktalyzer have no tempo command


# ---------------------------------------------------------------------------
# Named effects per format
#
# Each table maps an effect name to a ``str.format`` template that receives the
# effect parameter as a single integer: ``{:02X}`` for a full parameter byte,
# ``{:X}`` for a 4-bit value inside an extended command. Callers validate and
# pack the parameter (for example ``x << 4 | y``) before formatting.

_MOD_CODES: dict[str, str] = {
    'arpeggio': '0{:02X}',
    'portamento_up': '1{:02X}',
    'portamento_down': '2{:02X}',
    'tone_portamento': '3{:02X}',
    'vibrato': '4{:02X}',
    'tone_portamento_volume_slide': '5{:02X}',
    'vibrato_volume_slide': '6{:02X}',
    'tremolo': '7{:02X}',
    'panning': '8{:02X}',                 # 0-255
    'sample_offset': '9{:02X}',
    'volume_slide': 'A{:02X}',            # x = up, y = down
    'position_jump': 'B{:02X}',
    'volume': 'C{:02X}',
    'pattern_break': 'D{:02X}',           # row written as two decimal digits
    'speed': 'F{:02X}',                   # 1-31
    'tempo': 'F{:02X}',                   # 32-255
    'fine_portamento_up': 'E1{:X}',
    'fine_portamento_down': 'E2{:X}',
    'glissando': 'E3{:X}',
    'vibrato_waveform': 'E4{:X}',
    'finetune': 'E5{:X}',
    'pattern_loop': 'E6{:X}',
    'tremolo_waveform': 'E7{:X}',
    'retrigger': 'E9{:X}',
    'fine_volume_slide_up': 'EA{:X}',
    'fine_volume_slide_down': 'EB{:X}',
    'note_cut': 'EC{:X}',
    'note_delay': 'ED{:X}',
    'pattern_delay': 'EE{:X}',
}

_XM_CODES: dict[str, str] = {
    **_MOD_CODES,
    'global_volume': 'G{:02X}',           # 0-64
    'global_volume_slide': 'H{:02X}',     # x = up, y = down
    'key_off': 'K{:02X}',
    'envelope_position': 'L{:02X}',
    'panning_slide': 'P{:02X}',           # x = right, y = left
    'retrigger_volume_slide': 'R{:02X}',
    'tremor': 'T{:02X}',
    'extra_fine_portamento_up': 'X1{:X}',
    'extra_fine_portamento_down': 'X2{:X}',
}

_S3M_CODES: dict[str, str] = {
    'speed': 'A{:02X}',
    'position_jump': 'B{:02X}',
    'pattern_break': 'C{:02X}',           # row written as two decimal digits
    'volume_slide': 'D{:02X}',            # x = up, y = down; xF / Fy are fine slides
    'fine_volume_slide_up': 'D{:X}F',
    'fine_volume_slide_down': 'DF{:X}',
    'portamento_down': 'E{:02X}',         # 00-DF; Ex / EEx are fine / extra fine
    'portamento_up': 'F{:02X}',
    'fine_portamento_down': 'EF{:X}',
    'fine_portamento_up': 'FF{:X}',
    'extra_fine_portamento_down': 'EE{:X}',
    'extra_fine_portamento_up': 'FE{:X}',
    'tone_portamento': 'G{:02X}',
    'vibrato': 'H{:02X}',
    'tremor': 'I{:02X}',
    'arpeggio': 'J{:02X}',
    'vibrato_volume_slide': 'K{:02X}',
    'tone_portamento_volume_slide': 'L{:02X}',
    'sample_offset': 'O{:02X}',
    'retrigger_volume_slide': 'Q{:02X}',  # x = volume change, y = interval
    'retrigger': 'Q0{:X}',
    'tremolo': 'R{:02X}',
    'glissando': 'S1{:X}',
    'finetune': 'S2{:X}',
    'vibrato_waveform': 'S3{:X}',
    'tremolo_waveform': 'S4{:X}',
    'panning': 'S8{:X}',                  # 4-bit position (0-255 input >> 4)
    'surround': 'S9{:X}',                 # S90 off, S91 on
    'reverb': 'S9{:X}',                   # S98 off, S99 on (ModPlug extension)
    'pattern_loop': 'SB{:X}',
    'note_cut': 'SC{:X}',
    'note_delay': 'SD{:X}',
    'pattern_delay': 'SE{:X}',
    'tempo': 'T{:02X}',
    'fine_vibrato': 'U{:02X}',
    'global_volume': 'V{:02X}',           # 0-64
}

_IT_CODES: dict[str, str] = {
    **_S3M_CODES,
    'pattern_break': 'C{:02X}',           # hexadecimal row in IT
    'channel_volume': 'M{:02X}',          # 0-64
    'channel_volume_slide': 'N{:02X}',    # x = up, y = down
    'panning_slide': 'P{:02X}',           # x = left, y = right (opposite of XM)
    'panning': 'X{:02X}',                 # 0-255
    'global_volume': 'V{:02X}',           # 0-128
    'global_volume_slide': 'W{:02X}',     # x = up, y = down
    'panbrello': 'Y{:02X}',
    'panbrello_waveform': 'S5{:X}',
    'fine_pattern_delay': 'S6{:X}',
    'past_note_action': 'S7{:X}',         # S70-S72 past notes; S73-S76 new note action
    'high_sample_offset': 'SA{:X}',
    'midi_macro': 'Z{:02X}',              # Z00-Z7F: filter cutoff with IT's default macros
}

# Scream Tracker 2: S3M's letters A-J, without effect memory or fine slides. ``Axy``
# sets the speed (x) and the tick length (from both digits); see ``STMSong``.
_STM_CODES: dict[str, str] = {
    'speed': 'A{:02X}',
    'position_jump': 'B{:02X}',
    'pattern_break': 'C{:02X}',           # row written as two decimal digits
    'volume_slide': 'D{:02X}',            # x = up, y = down (y wins)
    'portamento_down': 'E{:02X}',
    'portamento_up': 'F{:02X}',
    'tone_portamento': 'G{:02X}',
    'vibrato': 'H{:02X}',
    'tremor': 'I{:02X}',
    'arpeggio': 'J{:02X}',
}

# MultiTracker: ProTracker's commands without 8xx panning (E8x instead), E3x glissando,
# E4x / E7x waveforms and E6x pattern loops, which MultiTracker does not play.
_MTM_CODES: dict[str, str] = {
    **{name: code for name, code in _MOD_CODES.items()
       if name not in ('panning', 'glissando', 'vibrato_waveform', 'pattern_loop', 'tremolo_waveform')},
    'panning': 'E8{:X}',                  # 4-bit position (0-255 input >> 4)
}

# Composer 669: a command letter and one hex digit (written A00-A0F). UNIS 669 adds G and H.
_669_CODES: dict[str, str] = {
    'portamento_up': 'A{:02X}',
    'portamento_down': 'B{:02X}',
    'tone_portamento': 'C{:02X}',
    'vibrato': 'E{:02X}',                 # depth only
    'speed': 'F{:02X}',
    'retrigger': 'H{:02X}',               # UNIS 669, on a note
}

# DigiBooster 1.x: ProTracker's commands; 8xx is DigiBooster's "robot" effect (not played),
# E3x plays backwards, E8x is the high byte of the next 9xx sample offset.
_DIGI_CODES: dict[str, str] = {name: code for name, code in _MOD_CODES.items() if name not in ('panning', 'glissando')}

# Oktalyzer: command numbers 0-31 written in base 32. 1 lowers the period (pitch up).
_OKT_CODES: dict[str, str] = {
    'portamento_up': '1{:02X}',
    'portamento_down': '2{:02X}',
    'arpeggio': 'C{:02X}',                # up x, up y, back (as MOD 0xy)
    'position_jump': 'P{:02X}',
    'speed': 'S{:02X}',                   # 1-31
    'volume': 'V{:02X}',                  # 0-64 (V00-V40)
}

# SoundFX: 2x0 is a portamento down by x, 20y up by y (as Ultimate Soundtracker's).
_SFX_CODES: dict[str, str] = {
    'arpeggio': '1{:02X}',
    'portamento_up': '20{:X}',
    'portamento_down': '2{:X}0',
}

# PolyTracker: ProTracker's letters, but portamento and volume slides work as in S3M (fine
# slides are values of the slide command), 8xx panning plays oddly (E8x is the named one),
# and commands 0x10-0x17 are PolyTracker's own (G-N).
_PTM_CODES: dict[str, str] = {
    **{name: code for name, code in _MOD_CODES.items()
       if name not in ('panning', 'fine_portamento_up', 'fine_portamento_down', 'fine_volume_slide_up',
                       'fine_volume_slide_down')},
    'fine_portamento_up': '1F{:X}',
    'fine_portamento_down': '2F{:X}',
    'extra_fine_portamento_up': '1E{:X}',
    'extra_fine_portamento_down': '2E{:X}',
    'fine_volume_slide_up': 'A{:X}F',
    'fine_volume_slide_down': 'AF{:X}',
    'panning': 'E8{:X}',                  # 4-bit position (0-255 input >> 4)
    'global_volume': 'G{:02X}',           # 0-64
    'retrigger_volume_slide': 'H{:02X}',  # x = volume change, y = interval
    'fine_vibrato': 'I{:02X}',
}

# Farandole Composer: a command and one hex digit (written X0Y). 1x / 2x play as fine
# pitch slides (in Hz), Bx as panning and Fx as the speed; the others are named in _EXTRA_NAMES.
_FAR_CODES: dict[str, str] = {
    'fine_portamento_up': '10{:X}',
    'fine_portamento_down': '20{:X}',
    'panning': 'B0{:X}',                  # 4-bit position (0-255 input >> 4)
    'speed': 'F0{:X}',                    # 1-15 (F00 does nothing)
}

# Soundtracker Pro II: a command byte and a parameter byte. The helpers write the commands that
# play as ProTracker's; STP's own (auto slides, loop sequences, ...) are named in _EXTRA_NAMES.
_STP_CODES: dict[str, str] = {
    'arpeggio': '00{:02X}',
    'portamento_up': '01{:02X}',
    'portamento_down': '02{:02X}',
    'global_volume': '07{:02X}',          # 0-64
    'fine_portamento_up': '09{:02X}',     # 0-15
    'fine_portamento_down': '0A{:02X}',
    'volume': '0C{:02X}',                 # 0-64
    'vibrato': '10{:02X}',                # STP's auto vibrato
    'tremolo': '11{:02X}',                # STP's auto tremolo
    'pattern_break': '12{:02X}',          # row in hex
    'tone_portamento': '13{:02X}',        # STP's auto tone portamento
    'position_jump': '14{:02X}',
    'note_delay': '21{:02X}',             # 0-15
    'retrigger': '22{:02X}',              # 0-15
    'sample_offset': '49{:02X}',          # ProTracker's 9xx
    'pattern_loop': '4E6{:X}',            # ProTracker's E6x
    'pattern_delay': '4EE{:X}',           # ProTracker's EEx
    'speed': '4F{:02X}',                  # 1-31 (ProTracker's Fxx)
    'tempo': '4F{:02X}',                  # 32-255
}

# UltraTracker: ProTracker's letters. ``Fxx`` sets the speed up to ``F2F``
# and the tempo from ``F30``; ``Bxx`` is panning, ``Cxx`` a volume of 0-255; ``9xx`` starts the
# sample at ``xx * 1024``. ``0xy`` plays from version 3 (UltraTracker 1.5), ``7xy`` and ``E8x``
# from version 4 (1.6).
_ULT_CODES: dict[str, str] = {
    'arpeggio': '0{:02X}',
    'portamento_up': '1{:02X}',
    'portamento_down': '2{:02X}',
    'tone_portamento': '3{:02X}',
    'vibrato': '4{:02X}',
    'tremolo': '7{:02X}',
    'sample_offset': '9{:02X}',           # in steps of 1024 samples
    'volume_slide': 'A{:02X}',            # x = up (y is then ignored), else y = down
    'panning': 'B0{:X}',                  # 4-bit position (0-255 input >> 4)
    'volume': 'C{:02X}',                  # 0-255
    'pattern_break': 'D{:02X}',           # row written as two decimal digits
    'speed': 'F{:02X}',                   # 1-47
    'tempo': 'F{:02X}',                   # 48-255
    'fine_portamento_up': 'E1{:X}',
    'fine_portamento_down': 'E2{:X}',
    'fine_pattern_delay': 'E8{:X}',       # x more ticks on this row
    'retrigger': 'E9{:X}',
    'fine_volume_slide_up': 'EA{:X}',
    'fine_volume_slide_down': 'EB{:X}',
    'note_cut': 'EC{:X}',
    'note_delay': 'ED{:X}',
}

# Imago Orpheus: its own command numbers 1-0x23, written 1-9 and A-Z.
_IMF_CODES: dict[str, str] = {
    'speed': '1{:02X}',
    'tempo': '2{:02X}',                   # 32-255; 20x / 21x slide it down / up
    'tone_portamento': '3{:02X}',
    'tone_portamento_volume_slide': '4{:02X}',
    'vibrato': '5{:02X}',
    'vibrato_volume_slide': '6{:02X}',
    'fine_vibrato': '7{:02X}',
    'tremolo': '8{:02X}',
    'arpeggio': '9{:02X}',
    'panning': 'A{:02X}',                 # 0-255
    'panning_slide': 'B{:02X}',           # x = left, y = right
    'volume': 'C{:02X}',                  # 0-64
    'volume_slide': 'D{:02X}',            # x = up, y = down
    'fine_volume_slide_up': 'E{:X}0',
    'fine_volume_slide_down': 'E0{:X}',
    'portamento_up': 'I{:02X}',
    'portamento_down': 'J{:02X}',
    'fine_portamento_up': 'K{:X}0',
    'extra_fine_portamento_up': 'K0{:X}',
    'fine_portamento_down': 'L{:X}0',
    'extra_fine_portamento_down': 'L0{:X}',
    'sample_offset': 'O{:02X}',
    'key_off': 'Q{:02X}',
    'retrigger_volume_slide': 'R{:02X}',  # x = volume change, y = interval
    'retrigger': 'R0{:X}',
    'tremor': 'S{:02X}',
    'position_jump': 'T{:02X}',
    'pattern_break': 'U{:02X}',           # hexadecimal row
    'global_volume': 'V{:02X}',           # 0-64
    'global_volume_slide': 'W{:02X}',
    'glissando': 'X3{:X}',
    'vibrato_waveform': 'X5{:X}',
    'tremolo_waveform': 'X8{:X}',
    'pattern_loop': 'XA{:X}',
    'pattern_delay': 'XB{:X}',
    'note_cut': 'XC{:X}',
    'note_delay': 'XD{:X}',
}

# DigiBooster Pro: ProTracker's commands 0-F (E3x, E4x, E5x and E7x mean other things), then G global
# volume (0-64), H global volume slide, K key off, L envelope position and P panning slide. As in S3M,
# 1Fx / 2Fx (1Ex / 2Ex) also play as fine (extra fine) portamentos, and AxF / AFx as fine volume slides;
# they are named by their command (portamento_up, volume_slide), the fine forms written E1x, E2x, EAx, EBx.
_DBM_CODES: dict[str, str] = {
    **{name: code for name, code in _MOD_CODES.items()
       if name not in ('glissando', 'vibrato_waveform', 'finetune', 'tremolo_waveform')},
    'global_volume': 'G{:02X}',           # 0-64
    'global_volume_slide': 'H{:02X}',     # x = up, y = down
    'key_off': 'K{:02X}',
    'envelope_position': 'L{:02X}',
    'panning_slide': 'P{:02X}',           # x = left, y = right (as in IT)
    'extra_fine_portamento_up': '1E{:X}',  # 1Fx / 2Fx fine, 1Ex / 2Ex extra fine (MOD's E1x / E2x are fine too)
    'extra_fine_portamento_down': '2E{:X}',
}

# Digitrakker: commands 1-F in the first effect column; the second holds G-L (volume slides, retrigger,
# tremolo, tremor) and 7-F. 1Fx / 2Fx are fine and 1Ex / 2Ex extra fine portamentos, GFx / HFx fine
# volume slides. Volume slides are four times finer than elsewhere (G04 slides up by 1 per tick).
_MDL_CODES: dict[str, str] = {
    'portamento_up': '1{:02X}',
    'portamento_down': '2{:02X}',
    'fine_portamento_up': '1F{:X}',
    'fine_portamento_down': '2F{:X}',
    'extra_fine_portamento_up': '1E{:X}',
    'extra_fine_portamento_down': '2E{:X}',
    'tone_portamento': '3{:02X}',
    'vibrato': '4{:02X}',
    'arpeggio': '5{:02X}',
    'tempo': '7{:02X}',                   # 1-255
    'panning': '8{:02X}',                 # 0-127
    'position_jump': 'B{:02X}',
    'global_volume': 'C{:02X}',           # 0-255
    'pattern_break': 'D{:02X}',           # row written as two decimal digits
    'vibrato_waveform': 'E4{:X}',
    'finetune': 'E5{:X}',
    'pattern_loop': 'E6{:X}',
    'tremolo_waveform': 'E7{:X}',
    'retrigger': 'E9{:X}',
    'note_cut': 'EC{:X}',
    'note_delay': 'ED{:X}',
    'pattern_delay': 'EE{:X}',
    'speed': 'F{:02X}',                   # 1-255
    'volume_slide_up': 'G{:02X}',         # GEx / GFx: extra fine / fine
    'volume_slide_down': 'H{:02X}',       # HEx / HFx: extra fine / fine
    'fine_volume_slide_up': 'GF{:X}',
    'fine_volume_slide_down': 'HF{:X}',
    'retrigger_volume_slide': 'I{:02X}',  # x = volume change, y = interval
    'tremolo': 'J{:02X}',
    'tremor': 'K{:02X}',
}

# Velvet Studio and Extreme's Tracker (AMS): a command byte (00-3F) and a parameter byte, four hex digits.
# 00-0F are ProTracker's commands (0Dxx breaks to a row written as two decimal digits, 0Cxx sets a volume
# of 0-127, 080x a panning of 0-15); 10-2C Velvet Studio's own: 11xx / 12xx extra fine portamento,
# 13xy retrigger with volume change, 18xy panning slide, 1Cxx channel volume (0-127), 1Dxx a break to
# a row written in hex, 20xx key off at a tick, 2Axy global volume slide, 2Cxx global volume (0-127).
_AMS_CODES: dict[str, str] = {
    'arpeggio': '00{:02X}',
    'portamento_up': '01{:02X}',
    'portamento_down': '02{:02X}',
    'tone_portamento': '03{:02X}',
    'vibrato': '04{:02X}',
    'tone_portamento_volume_slide': '05{:02X}',
    'vibrato_volume_slide': '06{:02X}',
    'tremolo': '07{:02X}',
    'panning': '080{:X}',                 # 4-bit position (0-255 input >> 4)
    'sample_offset': '09{:02X}',
    'volume_slide': '0A{:02X}',           # x = up, y = down
    'position_jump': '0B{:02X}',
    'volume': '0C{:02X}',                 # 0-127
    'pattern_break': '0D{:02X}',          # row written as two decimal digits (1Dxx: in hex)
    'fine_portamento_up': '0E1{:X}',
    'fine_portamento_down': '0E2{:X}',
    'glissando': '0E3{:X}',
    'vibrato_waveform': '0E4{:X}',
    'finetune': '0E5{:X}',
    'pattern_loop': '0E6{:X}',
    'tremolo_waveform': '0E7{:X}',
    'retrigger': '0E9{:X}',
    'fine_volume_slide_up': '0EA{:X}',
    'fine_volume_slide_down': '0EB{:X}',
    'note_cut': '0EC{:X}',
    'note_delay': '0ED{:X}',
    'pattern_delay': '0EE{:X}',
    'speed': '0F{:02X}',                  # 1-31
    'tempo': '0F{:02X}',                  # 32-255
    'extra_fine_portamento_up': '11{:02X}',
    'extra_fine_portamento_down': '12{:02X}',
    'retrigger_volume_slide': '13{:02X}',  # x = volume change, y = interval
    'panning_slide': '18{:02X}',          # x = left, y = right (as in IT)
    'channel_volume': '1C{:02X}',         # 0-127
    'key_off': '20{:02X}',
    'global_volume_slide': '2A{:02X}',    # x = up, y = down
    'global_volume': '2C{:02X}',          # 0-127
}

# OctaMED (MMD0, MMD1): a command byte (MMD0: 00-0F) and a parameter byte. ``0Fxx`` sets a MED tempo
# value (1-240; how many BPM it plays at depends on the song's tempo mode, see MEDSong.tempo_to_bpm);
# ``0F00`` breaks to the next block and ``0FF1``-``0FFF`` are note commands. ``0Cxx`` is a volume in
# decimal digits (``0C64``: 64; ``0C99`` and above set none) unless the song stores volumes in hex
# (``hex_volume``; ``MEDSong.decode_effect`` decodes those songs' volumes so). ``04xy`` vibrates twice
# as deep as ProTracker's ``4xy`` (``14xy`` as deep). ``1Fx0`` delays the note, ``1F0y`` retriggers it,
# ``1Fxy`` does both.
_MED_CODES: dict[str, str] = {
    'arpeggio': '00{:02X}',
    'portamento_up': '01{:02X}',
    'portamento_down': '02{:02X}',
    'tone_portamento': '03{:02X}',
    'vibrato': '04{:02X}',
    'tone_portamento_volume_slide': '05{:02X}',
    'vibrato_volume_slide': '06{:02X}',
    'tremolo': '07{:02X}',
    'speed': '09{:02X}',                  # 1-32
    'position_jump': '0B{:02X}',
    'volume': '0C{:02X}',                 # 0-99, written as two decimal digits
    'volume_slide': '0D{:02X}',           # x = up, y = down (0Axy too)
    'tempo': '0F{:02X}',                  # a MED tempo value, 1-240
    'fine_portamento_up': '11{:02X}',     # 0-15
    'fine_portamento_down': '12{:02X}',
    'pattern_loop': '16{:02X}',           # 0-15
    'note_cut': '18{:02X}',
    'sample_offset': '19{:02X}',
    'fine_volume_slide_up': '1A{:02X}',   # 0-15
    'fine_volume_slide_down': '1B{:02X}',
    'pattern_break': '1D{:02X}',          # row in hex
    'pattern_delay': '1E{:02X}',          # repeat the row 0-15 times
    'note_delay': '1F{:X}0',
    'retrigger': '1F0{:X}',
}

_GDM_CODES = {
    **_MOD_CODES, 'arpeggio': 'G{:02X}', 'tempo': 'V{:02X}', 'tremor': '8{:02X}',
    'panning': 'U8{:X}', 'retrigger': 'I0{:X}', 'retrigger_volume_slide': 'I{:02X}',
    'global_volume': 'J{:02X}', 'fine_vibrato': 'K{:02X}',
    'extra_fine_portamento_up': 'E8{:X}', 'extra_fine_portamento_down': 'E9{:X}',
}
_AMF_CODES = {name: code for name, code in _S3M_CODES.items()
              if (code[0] in 'ABCDEFGHIJKLOQT' or code[:2] in ('SC', 'SD')) and not name.startswith('extra_fine_')}
_AMF_CODES['panning'] = 'X{:02X}'
_PSM_CODES = {name: code for name, code in _S3M_CODES.items()
              if code[0] in 'ABCDEFGHJKLOQRT' or code[:2] in ('S1', 'S2', 'S3', 'S4', 'S8', 'SB', 'SC', 'SD', 'SE')}
_GRAOUMF_CODES = {name: code for name, code in _S3M_CODES.items()
                  if (code[0] in 'ABCDEFGHJKLORTV' or code[:2] in ('SC', 'SD', 'SE'))
                  and 'fine_portamento' not in name}
_GRAOUMF_CODES['panning'] = 'X{:02X}'
_GRAOUMF_CODES['volume'] = 'W{:02X}'
_DSYM_CODES = {**_MOD_CODES, 'tempo': '2F{:03X}', 'panning': '3000{:X}',
               'fine_volume_slide_up': '11{:X}00', 'fine_volume_slide_down': '1A{:X}00'}

EFFECT_CODES: dict[str, dict[str, str]] = {
    'dtm': dict(_MOD_CODES),
    'dtm206': {**_MOD_CODES, 'global_volume': 'G{:02X}', 'global_volume_slide': 'H{:02X}',
               'panning_slide': 'P{:02X}', 'retrigger_volume_slide': 'R{:02X}',
               'tremor': 'T{:02X}', 'panbrello': 'Y{:02X}'},
    'dsym': _DSYM_CODES,
    'gtk': dict(_GRAOUMF_CODES),
    'gt2': dict(_GRAOUMF_CODES),
    'dsm': {**_MOD_CODES, 'surround': '8{:02X}'},
    'asylum': {**_MOD_CODES, 'retrigger_volume_slide': 'R{:02X}'},
    'gdm': _GDM_CODES,
    'amf': _AMF_CODES,
    'psm': _PSM_CODES,
    'mod': _MOD_CODES,
    'xm': _XM_CODES,
    's3m': _S3M_CODES,
    'it': _IT_CODES,
    'mptm': dict(_IT_CODES),
    'stm': _STM_CODES,
    'mtm': _MTM_CODES,
    '669': _669_CODES,
    'digi': _DIGI_CODES,
    'okt': _OKT_CODES,
    'sfx': _SFX_CODES,
    'ptm': _PTM_CODES,
    'far': _FAR_CODES,
    'stp': _STP_CODES,
    'ult': _ULT_CODES,
    'imf': _IMF_CODES,
    'dbm': _DBM_CODES,
    'mdl': _MDL_CODES,
    'ams': _AMS_CODES,
    'med': _MED_CODES,
}

# Commands that have a name for reading, though no helper writes them. ``amiga_filter``
# (MOD E0x, carried over as XM E0x and S3M/IT S0x) only does something in MOD.
_EXTRA_NAMES: dict[str, dict[str, str]] = {
    'dsm': {}, 'asylum': {}, 'amf': {}, 'psm': {},
    'dtm': {}, 'dtm206': {}, 'dsym': {}, 'gtk': {}, 'gt2': {},
    'gdm': {'tempo_slide_down': 'V0{:X}', 'tempo_slide_up': 'V1{:X}'},
    'mod': {'amiga_filter': 'E0{:X}', 'coarse_panning': 'E8{:X}', 'invert_loop': 'EF{:X}'},
    'xm': {'amiga_filter': 'E0{:X}', 'coarse_panning': 'E8{:X}'},
    's3m': {'amiga_filter': 'S0{:X}', 'stereo_control': 'SA{:X}', 'fine_panning': 'X{:02X}',
            'tempo_slide_down': 'T0{:X}', 'tempo_slide_up': 'T1{:X}'},
    'it': {'amiga_filter': 'S0{:X}', 'coarse_panning': 'S8{:X}', 'tempo_slide_down': 'T0{:X}', 'tempo_slide_up': 'T1{:X}'},
    'mptm': {'amiga_filter': 'S0{:X}', 'coarse_panning': 'S8{:X}', 'tempo_slide_down': 'T0{:X}', 'tempo_slide_up': 'T1{:X}',
             'parameter_extension': '#{:02X}', 'smooth_midi_macro': '\\{:02X}', 'delay_cut': ':{:02X}',
             'channel_finetune': '+{:02X}', 'smooth_channel_finetune': '*{:02X}'},
    'stm': {},
    'mtm': {},
    '669': {'frequency_adjust': 'D{:02X}', 'balance_slide': 'G{:02X}'},
    'digi': {'play_backwards': 'E3{:X}', 'high_sample_offset': 'E8{:X}',
             'stop_sample': 'E4{:X}'},          # E40 only; E41-E4F are vibrato waveforms
    'okt': {'arpeggio_down_up': 'A{:02X}', 'arpeggio_up_down': 'B{:02X}', 'note_slide_down': 'D{:02X}',
            'note_slide_up': 'U{:02X}', 'fine_note_slide_down': 'L{:02X}', 'fine_note_slide_up': 'H{:02X}',
            'amiga_filter': 'F{:02X}', 'release': 'R{:02X}', 'volume_slide_down': 'V4{:X}',
            'volume_slide_up': 'V5{:X}', 'fine_volume_slide_down': 'V6{:X}', 'fine_volume_slide_up': 'V7{:X}'},
    'sfx': {'filter_on': '3{:02X}', 'filter_off': '4{:02X}', 'volume_up': '5{:02X}', 'volume_down': '6{:02X}',
            'note_slide_down': '7{:02X}', 'note_slide_up': '8{:02X}', 'auto_slide': '9{:02X}'},
    'ptm': {'note_slide_up': 'J{:02X}', 'note_slide_down': 'K{:02X}', 'note_slide_up_retrigger': 'L{:02X}',
            'note_slide_down_retrigger': 'M{:02X}', 'reverse_sample_offset': 'N{:02X}'},
    'far': {'tone_portamento_rows': '30{:X}', 'retrigger_count': '40{:X}', 'vibrato_depth': '50{:X}',
            'vibrato_speed': '60{:X}', 'volume_slide_up': '70{:X}', 'volume_slide_down': '80{:X}',
            'sustained_vibrato': '90{:X}', 'volume_portamento': 'A0{:X}', 'note_offset': 'C0{:X}',
            'fine_tempo_down': 'D0{:X}', 'fine_tempo_up': 'E0{:X}'},
    # STP slides store the down step in the high nibble and the up step in the low one (they add up).
    'stp': {'auto_fine_portamento_up': '03{:02X}', 'auto_fine_portamento_down': '04{:02X}',
            'auto_portamento_up': '05{:02X}', 'auto_portamento_down': '06{:02X}',
            'auto_global_fine_volume_slide': '08{:02X}', 'auto_fine_volume_slide': '0B{:02X}',
            'volume_slide_down_up': '0D{:02X}', 'amiga_filter': '0E{:02X}', 'fractional_speed': '0F{:02X}',
            'start_loop_sequence': '16{:02X}', 'play_loop': '17{:02X}', 'play_loop_sequence_once': '18{:02X}',
            'play_loop_once': '19{:02X}', 'fine_volume_slide_down_up': '1D{:02X}', 'delayed_fade': '20{:02X}',
            'cia_tempo': 'F{:03X}'},
    'ult': {},
    'imf': {'tempo_slide_down': '20{:X}', 'tempo_slide_up': '21{:X}', 'pitch_finetune': 'F{:02X}',
            'note_slide_up': 'G{:02X}', 'note_slide_down': 'H{:02X}', 'filter_cutoff': 'M{:02X}',
            'filter_slide_resonance': 'N{:02X}', 'fine_sample_offset': 'P{:02X}', 'set_filter': 'X1{:X}',
            'ignore_envelope': 'XE{:X}', 'invert_loop': 'XF{:X}', 'chorus_send': 'Y{:02X}', 'reverb_send': 'Z{:02X}'},
    'dbm': {'amiga_filter': 'E0{:X}', 'play_backwards': 'E3{:X}', 'sound_off': 'E4{:X}',
            'channel_on_off': 'E5{:X}', 'coarse_sample_offset': 'E7{:X}', 'coarse_panning': 'E8{:X}',
            'echo_on_off': 'V{:02X}', 'echo_delay': 'W{:02X}', 'echo_feedback': 'X{:02X}', 'echo_mix': 'Y{:02X}',
            'echo_cross': 'Z{:02X}'},
    'mdl': {'set_envelope': '9{:02X}', 'panning_slide_left': 'E1{:X}', 'panning_slide_right': 'E2{:X}',
            'global_volume_slide_up': 'EA{:X}', 'global_volume_slide_down': 'EB{:X}',
            'high_sample_offset': 'EF{:X}'},
    'ams': {'break_sample_loop': '0E8{:X}', 'play_direction': '10{:02X}',
            'tone_portamento_fine_volume_slide': '15{:02X}', 'vibrato_fine_volume_slide': '16{:02X}',
            'fine_volume_slide': '1A{:02X}', 'long_pattern_break': '1D{:02X}',
            'all_octaves_fine_portamento_up': '1E1{:X}', 'all_octaves_fine_portamento_down': '1E2{:X}',
            'extra_fine_volume_slide_up': '1EA{:X}', 'extra_fine_volume_slide_down': '1EB{:X}',
            'fine_tempo': '1F0{:X}', 'all_octaves_portamento_up': '21{:02X}',
            'all_octaves_portamento_down': '22{:02X}', 'volume_envelope_position': '23{:02X}',
            'panning_envelope_position': '24{:02X}', 'vibrato_envelope_position': '25{:02X}'},
    'med': {'hold_decay': '08{:02X}', 'protracker_volume_slide': '0A{:02X}', 'synth_jump': '0E{:02X}',
            'next_pattern': '0F0{:X}', 'midi_message': '10{:02X}', 'protracker_vibrato': '14{:02X}',
            'sample_finetune': '15{:02X}', 'midi_program': '1C{:02X}', 'hex_volume': '0C{:02X}',
            'note_delay_and_retrigger': '1F{:02X}'},
}


def _template_digits(template: str) -> int:
    """How many hex digits a template's value takes: ``'{:X}'`` 1, ``'{:02X}'`` 2, ``'{:03X}'`` 3."""
    spec = template[template.index('{'):template.index('}')]
    return int(spec[-2]) if spec[-2].isdigit() else 1


def _name_patterns(key: str) -> list[tuple[str, int, str, str]]:
    """``(prefix, digits, suffix, name)`` for every named effect, most fixed characters first."""
    out = []
    for name, template in list(EFFECT_CODES[key].items()) + list(_EXTRA_NAMES[key].items()):
        start, end = template.index('{'), template.index('}')
        out.append((template[:start], _template_digits(template), template[end + 1:], name))
    return sorted(out, key=lambda p: -(len(p[0]) + len(p[2])))


_NAME_PATTERNS = {key: _name_patterns(key) for key in EFFECT_CODES}

# Formats where one command sets the speed below 0x20 and the tempo from 0x20 (MOD/XM ``Fxx``).
_SHARED_SPEED_TEMPO = frozenset(key for key, codes in EFFECT_CODES.items()
                                if 'tempo' in codes and codes['speed'].split('{')[0] == codes['tempo'].split('{')[0])

# Formats whose fine slides are values of the normal slide command (S3M/IT ``DxF``, ``EFx``),
# not commands of their own (MOD/XM ``EAx``, ``E1x``): the slide's top values are taken.
_FINE_SLIDES_IN_COMMAND = frozenset(key for key, codes in EFFECT_CODES.items()
                                    if codes.get('fine_volume_slide_up', '')[:1] == codes.get('volume_slide', '?')[:1]
                                    and key != 'ams')   # AMS 0EAx / 0EBx are commands of their own

# Named effects that take one value only.
_FIXED_VALUES = {'stop_sample': 0, 'break_sample_loop': 0, 'next_pattern': 0}

# OctaMED's ``0FF1``-``0FFF``: note commands.
_MED_NOTE_COMMANDS = {0xF1: 'play_twice', 0xF2: 'delay_half_row', 0xF3: 'play_three_times', 0xF8: 'filter_off',
                      0xF9: 'filter_on', 0xFA: 'pedal_on', 0xFB: 'pedal_off', 0xFE: 'end_song', 0xFF: 'note_off'}


def _effect_meaning(raw: str, key: str) -> tuple[str | None, int | None]:
    """Return ``(name, value)`` for a canonical effect text, or ``(None, None)``.

    Most commands are found by matching the templates of ``EFFECT_CODES`` (the
    most specific first, so ``Q0x`` is a retrigger and ``Qxy`` a retrigger with
    volume change). Commands whose meaning depends on the value are decided first.
    """
    if key == 'stp':
        if raw[:2] == '4F':
            return ('speed' if int(raw[2:], 16) < 0x20 else 'tempo'), int(raw[2:], 16)
        return _template_meaning(raw, key)
    if key == 'med':
        param = int(raw[2:], 16)
        if raw[:2] == '0F':
            if param == 0:
                return 'next_pattern', 0
            return ('tempo', param) if param <= 0xF0 else (_MED_NOTE_COMMANDS.get(param), None)
        if raw[:2] == '09' and param > 0x20:
            return None, None                     # speeds past 32 do nothing
        if raw[:2] == '0C':                       # two decimal digits (0C4A: 50); 0C99 and above set none
            return ('volume', (param >> 4) * 10 + (param & 0x0F)) if param < 0x99 else (None, None)
        return _template_meaning(raw, key)
    if key == 'ams':
        if raw[:2] == '0F':
            return ('speed' if int(raw[2:], 16) < 0x20 else 'tempo'), int(raw[2:], 16)
        if raw[:3] == '0E8':
            return ('break_sample_loop', 0) if raw == '0E80' else (None, None)   # 0E81-0E8F do nothing
        return _template_meaning(raw, key)
    cmd, arg = raw[0], int(raw[1:], 16)
    x, y = arg >> 4, arg & 0x0F
    if key == 'dsym' and cmd == '9':
        return 'sample_offset', arg // 2
    if key == 'dsm' and raw == '8A4':
        return 'surround', 1
    if key == 'ult' and cmd == 'F':
        return ('speed' if arg < 0x30 else 'tempo'), arg   # UltraTracker: F20-F2F are speeds too
    if key in _SHARED_SPEED_TEMPO and cmd == EFFECT_CODES[key]['speed'][0]:
        return ('speed' if arg < 0x20 else 'tempo'), arg
    if key == 'okt' and cmd == 'V':
        if arg <= 0x40:
            return 'volume', arg                  # V40 sets 64; V41-V4F slide down
        if arg >= 0x80:
            return None, None
    if key == 'digi' and raw == 'E40':
        return 'stop_sample', 0                   # DigiBooster: stop playing the sample (plays as a note cut)
    if key == 'sfx' and cmd == '2' and (arg == 0 or (x and y)):
        return None, None                         # 200 does nothing; 2xy plays as 2x0 (unnamed: x and y would not write back)
    if key == 'mdl' and raw == '700':
        return None, None                         # Digitrakker: slides the tempo by 0 (sets none; no tempo memory)
    if key == 'okt' and cmd == 'S' and arg >= 0x20:
        return None, None                         # Oktalyzer ignores speeds of 32 and up
    if key in _FINE_SLIDES_IN_COMMAND and cmd == EFFECT_CODES[key]['volume_slide'][0]:
        if y == 0xF and x:
            return 'fine_volume_slide_up', x      # DxF (DFF too; PTM AxF)
        if x == 0xF and y:
            return 'fine_volume_slide_down', y    # DFy (PTM AFy)
        return 'volume_slide', arg                # D0F and DF0 are normal slides by 15
    if key in ('s3m', 'it', 'mptm') and cmd == 'S' and x == 9:
        if y in (0, 1):
            return 'surround', y
        if y in (8, 9):
            return 'reverb', y
        return None, None
    return _template_meaning(raw, key)


def _template_meaning(raw: str, key: str) -> tuple[str | None, int | None]:
    """``(name, value)`` of the first template of the format that ``raw`` matches, or ``(None, None)``."""
    for prefix, digits, suffix, name in _NAME_PATTERNS[key]:
        if raw.startswith(prefix) and raw.endswith(suffix) and len(prefix) + digits + len(suffix) == len(raw):
            value = int(raw[len(prefix):len(prefix) + digits], 16)
            if name == 'pattern_break' and key in _DECIMAL_PATTERN_BREAK:
                value = (value >> 4) * 10 + (value & 0x0F)
            return name, value
    return None, None


# Formats whose pattern-break parameter is two decimal digits (row 12 -> D12 / C12).
_DECIMAL_PATTERN_BREAK = frozenset({'mod', 'xm', 's3m', 'stm', 'mtm', 'digi', 'ptm', 'ult', 'dbm', 'mdl', 'ams',
                                    'dsm', 'asylum', 'psm', 'dtm', 'dtm206'})


# How errors name effects whose table name is not the helper's name.
_EFFECT_LABELS = {
    'midi_macro': "The filter cutoff effect (set_filter_cutoff, IT's Zxx MIDI macro)",
}


_DESCRIPTIONS = {
    'arpeggio': 'Cycle through the note and two pitch offsets in semitones.',
    'channel_volume': 'Set the channel volume in tracker volume units.',
    'channel_volume_slide': 'Slide channel volume up (positive) or down (negative).',
    'envelope_position': 'Set the envelope position in ticks.',
    'fine_pattern_delay': 'Extend the row by a number of ticks.',
    'fine_vibrato': 'Modulate pitch with the given speed and fine depth.',
    'finetune': 'Adjust sample tuning in format-specific pitch steps.',
    'glissando': 'Switch semitone steps on or off during tone portamento.',
    'global_volume': 'Set the volume of the whole song in tracker volume units.',
    'global_volume_slide': 'Slide global volume up (positive) or down (negative).',
    'high_sample_offset': 'Set the high part of the sample offset in units of 65536 frames.',
    'key_off': 'Release the note after the specified number of ticks.',
    'midi_macro': 'Send a MIDI macro parameter (0 to 255).',
    'note_cut': 'Silence the note at the specified tick of this row.',
    'note_delay': 'Delay the note by a number of ticks.',
    'panbrello': 'Modulate panning with the given speed and depth.',
    'panbrello_waveform': 'Select the waveform for panning modulation.',
    'panning': 'Pan from 0 (left) to 255 (right), rounded to the available positions.',
    'panning_slide': 'Slide panning right (positive) or left (negative) in panning steps.',
    'past_note_action': 'Cut, release or fade notes still sounding on this channel.',
    'pattern_break': 'Continue at the given zero-based row of the next order.',
    'pattern_delay': 'Hold the current row for additional row durations.',
    'pattern_loop': 'Mark a loop start with zero or repeat the loop the given number of times.',
    'position_jump': 'Jump to a zero-based order position.',
    'retrigger': 'Restart the note at the given interval in ticks.',
    'retrigger_volume_slide': 'Retrigger at an interval in ticks and adjust volume on each repeat.',
    'reverb': 'Switch reverb on or off for this channel.',
    'sample_offset': 'Start playback at an offset in units of 256 sample positions.',
    'speed': 'Set the speed in ticks per row.',
    'surround': 'Switch surround panning on or off.',
    'tempo': 'Set the tempo in beats per minute (BPM).',
    'tone_portamento': 'Slide toward the target note at the given pitch slide rate.',
    'tone_portamento_volume_slide': 'Continue tone portamento and slide volume up (positive) or down (negative).',
    'tremolo': 'Modulate volume with the given speed and depth.',
    'tremolo_waveform': 'Select the waveform for volume modulation.',
    'tremor': 'Alternate audible and silent intervals measured in ticks.',
    'vibrato': 'Modulate pitch with the given speed and depth.',
    'vibrato_volume_slide': 'Continue vibrato and slide volume up (positive) or down (negative).',
    'vibrato_waveform': 'Select the waveform for pitch modulation.',
    'volume': 'Set note volume in tracker volume units.',
    'volume_slide': 'Slide volume up (positive) or down (negative) in volume steps per slide tick.',
}


def _descriptions(key: str) -> dict[str, str]:
    """Describe named effects without depending on the interpreter retaining docstrings."""
    descriptions = {}
    for name in EFFECT_CODES[key]:
        if name.endswith(('_up', '_down')):
            action, direction = name.rsplit('_', 1)
            unit = 'pitch' if 'portamento' in action else 'volume'
            precision = 'extra fine ' if action.startswith('extra') else 'fine ' if action.startswith('fine') else ''
            text = f'Slide {unit} {direction} in {precision}{unit} steps.'
        else:
            text = _DESCRIPTIONS[name]
        if name == 'sample_offset' and key == 'ult':
            text = 'Start playback at an offset in units of 1024 sample positions.'
        if name == 'tempo' and key == 'med':
            text = 'Set the nearest available tempo in BPM using the song’s tempo mode.'
        if name == 'panning' and key == 'dsym':
            text = 'Set stereo position from 1 (left) to 7 (right). Both 0 and 4 select the center.'
        descriptions[name] = text
    return descriptions


def format_named_effect(fmt: str, name: str, value: int) -> str:
    """Return the effect-column text of a named effect in a given format.

    ``value`` is the already validated and packed parameter (for example
    ``speed << 4 | depth`` for vibrato). Pattern breaks take the target row and
    are converted to decimal digits where the format requires it.

    :param fmt: Format name, as ``decode_effect`` takes it (``'mod'``, ``'.XM'``, ``'stx'``, ...).
    :param name: Effect name, a key of ``EFFECT_CODES[fmt]`` or a name ``decode_effect`` gives.
    :param value: Effect parameter: 0-255 for a full parameter byte, 0-15 for a
        4-bit one, 0-99 for a pattern break written in decimal digits.
        Digital Symphony takes tempo in BPM and a native panning position (0-7).
    :raises NotImplementedError: If the format has no such effect.
    :raises ValueError: The format is unknown, or ``value`` does not fit the effect.
    """
    key = _check_format(fmt)
    label = fmt.lower().lstrip('.').upper()
    template = EFFECT_CODES[key].get(name) or _EXTRA_NAMES[key].get(name)
    if template is None:
        what = _EFFECT_LABELS.get(name, f"The {name.replace('_', ' ')} effect")
        raise NotImplementedError(f"{what} is not available in {label} files.")
    if isinstance(value, bool):
        raise TypeError(f"Invalid {name.replace('_', ' ')} value {value!r} (expected an int).")
    value = operator.index(value)
    if key == 'dsym' and name == 'sample_offset':
        if not 0 <= value <= 2047:
            raise ValueError(f"Invalid Digital Symphony sample offset {value} (expected 0-2047).")
        from ._dsym_codec import effect_text
        return effect_text(9, value * 2)
    if key == 'dsym' and name == 'tempo':
        if not 1 <= value <= 255:
            raise ValueError(f"Invalid Digital Symphony tempo {value} (expected 1-255 BPM).")
        return template.format(value * 8)
    if key == 'dsym' and name == 'panning' and not 0 <= value <= 7:
        raise ValueError(f"Invalid Digital Symphony panning position {value} (expected 0-7).")
    if key == 'dsm' and name == 'surround':
        if value not in (0, 1):
            raise ValueError("DSM surround takes 0 (center) or 1 (surround).")
        return '8A4' if value else '840'
    if name == 'pattern_break' and key in _DECIMAL_PATTERN_BREAK:
        if not 0 <= value <= 99:
            raise ValueError(f"Invalid pattern break row {value} (expected 0-99: {label} writes it as two "
                             "decimal digits).")
        tens, ones = divmod(value, 10)
        value = (tens << 4) | ones
    if name == 'volume' and key == 'med':
        if not 0 <= value <= 98:
            raise ValueError(f"Invalid volume {value} (expected 0-98: {label} writes it as two decimal digits, "
                             "and 0C99 sets none; hex_volume writes it in hex).")
        tens, ones = divmod(value, 10)
        value = (tens << 4) | ones
    top = _FIXED_VALUES.get(name, (1 << 4 * _template_digits(template)) - 1)
    bottom = 1 if key == 'sfx' and name in ('portamento_up', 'portamento_down') else 0   # '200' is no slide
    if not bottom <= value <= top:
        raise ValueError(f"Invalid {name.replace('_', ' ')} value {value} (expected {bottom}-{top} in {label}).")
    return template.format(value)
