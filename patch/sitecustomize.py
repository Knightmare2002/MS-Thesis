import pathlib

def _win_compat_init(self, *args):
    clean = tuple(a.replace("\\", "/") if isinstance(a, str) else a for a in args)
    pathlib.PurePath.__init__(self, *clean)

pathlib.PurePosixPath.__init__ = _win_compat_init
