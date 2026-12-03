#!/usr/bin/env python3
"""煙霧測試:所有 facade import 不破。"""

import sys
import os

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)


def test_imports():
    import wafer_align  # noqa: F401
    import autofocus_controller as afc  # noqa: F401
    import overlay  # noqa: F401
    import align  # noqa: F401
    import microscope_ui  # noqa: F401
    from align.config import SETTINGS  # noqa: F401
    from align.centering import compute_center_offset  # noqa: F401
    from align.aligner import Aligner  # noqa: F401
    from align.gui import AlignGUI  # noqa: F401
    from ui.app import MicroscopeApp  # noqa: F401
    assert afc.AutofocusController is not None
    assert wafer_align.SETTINGS is SETTINGS
    assert wafer_align.Aligner is Aligner


if __name__ == "__main__":
    test_imports()
    print("test_smoke_imports: OK")
