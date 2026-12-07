from nodmod import (
    decode_mod_effect,
    encode_mod_effect,
    is_speed_effect,
    is_tempo_effect,
    merge_xy,
    split_xy,
)
from .test_helpers import assert_true, assert_raises_msg


def test_effect_codec_roundtrip() -> None:
    pairs = [
        ("0", 0x12),
        ("B", 0x01),
        ("C", 0x40),
        ("D", 0x23),
        ("E", 0x6F),
        ("F", 0x06),
        ("F", 0x7D),
    ]
    for command, arg in pairs:
        encoded = encode_mod_effect(command, arg)
        decoded = decode_mod_effect(encoded)
        assert_true(decoded.command == command, f"command mismatch for {encoded}")
        assert_true(decoded.arg == arg, f"arg mismatch for {encoded}")
        assert_true(decoded.raw == encoded, f"raw canonical mismatch for {encoded}")
        assert_true(decode_mod_effect(encoded).raw == encode_mod_effect(command, arg), "decode/encode should roundtrip")


def test_effect_codec_extended_fields() -> None:
    info = decode_mod_effect("E6F")
    assert_true(info.is_extended, "E effects should be marked as extended")
    assert_true(info.extended_cmd == "E6", "extended command should expose high nibble")
    assert_true((info.x, info.y) == (6, 15), "nibble decomposition should match")


def test_effect_codec_speed_tempo_helpers() -> None:
    assert_true(is_speed_effect("F01"), "F01 should be speed")
    assert_true(is_speed_effect("F1F"), "F1F should be speed")
    assert_true(not is_speed_effect("F20"), "F20 should not be speed")
    assert_true(is_tempo_effect("F20"), "F20 should be tempo")
    assert_true(is_tempo_effect("FFF"), "FFF should be tempo")
    assert_true(not is_tempo_effect("F00"), "F00 should not be tempo")


def test_effect_codec_xy_helpers() -> None:
    assert_true(split_xy(0xAF) == (10, 15), "split_xy should split nibbles")
    assert_true(merge_xy(10, 15) == 0xAF, "merge_xy should merge nibbles")
    assert_raises_msg(ValueError, "expected 0-255", split_xy, 256)
    assert_raises_msg(ValueError, "expected 0-15", merge_xy, 16, 0)
    assert_raises_msg(ValueError, "expected 0-15", merge_xy, 0, 16)


def test_effect_codec_validation() -> None:
    assert_raises_msg(ValueError, "expected 3 characters", decode_mod_effect, "")
    assert_raises_msg(ValueError, "expected 3 characters", decode_mod_effect, "F0")
    assert_raises_msg(ValueError, "command", decode_mod_effect, "G00")
    assert_raises_msg(ValueError, "argument", decode_mod_effect, "FGG")
    assert_raises_msg(ValueError, "one hex character", encode_mod_effect, "FG", 1)
    assert_raises_msg(ValueError, "expected 0-255", encode_mod_effect, "F", 256)


if __name__ == "__main__":
    test_effect_codec_roundtrip()
    test_effect_codec_extended_fields()
    test_effect_codec_speed_tempo_helpers()
    test_effect_codec_xy_helpers()
    test_effect_codec_validation()
    print("OK: test_effect_codec.py")


def test_decode_effect_follows_the_format() -> None:
    from nodmod import decode_effect
    info = decode_effect("sb2", "s3m")
    assert_true((info.command, info.arg, info.x, info.y, info.extended_cmd) == ("S", 0xB2, 0xB, 2, "SB"), "S3M loop")
    assert_true(decode_effect("X15", "xm").extended_cmd == "X1", "XM extra-fine portamento is extended")
    assert_true(decode_effect("H24", "it").command == "H" and decode_effect("E12", "it").extended_cmd is None,
                "IT letters past F; Exx is not extended in IT")
    assert_true(decode_effect("R22", "xm").arg == 0x22, "XM letters past F")
    assert_true(decode_effect(chr(0xE042) + "01", "s3m").command == chr(0xE042), "commands past Z")
    for effect, fmt in (("G01", "mod"), ("101", "s3m"), ("A0G", "it")):
        try:
            decode_effect(effect, fmt)
        except ValueError:
            continue
        raise AssertionError(f"{effect} in {fmt} should not decode")


def test_speed_and_tempo_follow_the_format() -> None:
    from nodmod import ITSong, S3MSong, XMSong
    assert_true(is_speed_effect("A06", "s3m") and not is_speed_effect("A06", "xm"), "Axx: speed in S3M, volume slide in XM")
    assert_true(is_tempo_effect("T80", "it") and not is_tempo_effect("T05", "it"), "T80 tempo, T05 tempo slide")
    assert_true(S3MSong().is_speed_effect("A03") and ITSong().is_tempo_effect("T96"), "song methods")
    assert_true(XMSong().is_tempo_effect("F7D") and XMSong().is_speed_effect("F03"), "XM Fxx")
