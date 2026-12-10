import sys
from pathlib import Path
from PyQt6.QtWidgets import QApplication, QMessageBox

from .epics import LiveBackend
from .gui import DRTuningWindow, TuningSession
from .hardware import load_hardware_profile


def main():
    app=QApplication(sys.argv)
    if len(sys.argv)==2 and Path(sys.argv[1]).suffix.lower()=='.json':
        from Knobs.DRCorrection.backends import DemoBackend
        window=TuningSession(DemoBackend())
        window.open_tool('qmod')
        window.show()
        try:
            window.qmod.load_results(Path(sys.argv[1]))
        except (OSError,ValueError,KeyError,TypeError) as exc:
            window.error(f'Cannot open QM results: {exc}')
        return app.exec()
    elif '--select-interface' in sys.argv:
        selector=DRTuningWindow()
        if not selector.exec():return 0
        window=selector.session
    else:
        try:
            backend=LiveBackend(load_hardware_profile())
            try:window=TuningSession(backend)
            except Exception:
                backend.close()
                raise
        except Exception as exc:
            QMessageBox.critical(None,'DRTuning — EPICS',str(exc))
            return 1
        window.show()
    window.load_latest_matrices()
    return app.exec()


if __name__=='__main__':raise SystemExit(main())
