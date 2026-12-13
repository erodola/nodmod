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


def test_copy_keeps_subclass_state_and_required_init_args() -> None:
    """MOD, S3M and XM copies keep a subclass's own attributes, its load warnings, and need no constructor call."""
    import copy as _copy
    for cls in (nodmod.MODSong, nodmod.S3MSong, nodmod.XMSong):
        class Tagged(cls):  # type: ignore[valid-type, misc]
            def __init__(self, tag: str) -> None:
                super().__init__()
                self.tag = tag
        song = Tagged('x')
        song.load_warnings = ['w']
        song.extra = [1, 2]
        c = song.copy()
        assert_true(type(c) is Tagged and c.tag == 'x', f"{cls.__name__}: subclass state lost")
        assert_true(c.extra == [1, 2] and c.extra is not song.extra, f"{cls.__name__}: extra attribute not deep-copied")
        assert_true(c.load_warnings == ['w'], f"{cls.__name__}: load_warnings lost")
        assert_true(c.to_bytes() == song.to_bytes(), f"{cls.__name__}: bytes differ")
        assert_true(_copy.deepcopy(song).to_bytes() == c.to_bytes(), f"{cls.__name__}: deepcopy differs")


if __name__ == '__main__':
    test_copy_preserves_subclass_for_all_song_formats()
    test_copy_keeps_subclass_state_and_required_init_args()
    print("OK: test_song_copy_subclass.py")
