import nodmod
from nodmod.song import Song
from .test_helpers import assert_true


def test_copy_preserves_subclass_for_all_song_formats() -> None:
    song_classes = []
    for name in getattr(nodmod, "__all__", []):
        obj = getattr(nodmod, name, None)
        if isinstance(obj, type) and issubclass(obj, Song) and obj is not Song:
            song_classes.append(obj)

    assert_true(len(song_classes) >= 20, f"Expected >=20 Song classes, found {len(song_classes)}")

    for cls in song_classes:
        sub_cls = type(f"Custom{cls.__name__}", (cls,), {})
        original = sub_cls()
        copied = original.copy()
        assert_true(type(copied) is sub_cls, f"{cls.__name__}.copy() returned {type(copied).__name__}, expected {sub_cls.__name__}")
        assert_true(copied is not original, f"{cls.__name__}.copy() should return a new instance")


if __name__ == '__main__':
    test_copy_preserves_subclass_for_all_song_formats()
    print("OK: test_song_copy_subclass.py")
