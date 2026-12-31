"""USIE (backwards-compatible shim). Re-exports `tools.cerestrat.game_compiler` verbatim."""
import sys as _sys, pathlib as _pl
_root = _pl.Path(__file__).resolve().parent.parent.parent
if str(_root) not in _sys.path: _sys.path.insert(0, str(_root))
from tools.cerestrat.game_compiler import *  # noqa: F401,F403

if __name__ == "__main__":
    import sys
    from tools.cerestrat.game_compiler import main as _main
    raise SystemExit(_main(sys.argv[1:]))
