import ctypes
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

HOST, PORT = "0.0.0.0", 5000
LOCK_FILE = Path(__file__).resolve().parent / "data" / "sentinel.lock"

PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
STILL_ACTIVE = 259


def _pid_alive(pid):
    """¿Está vivo el proceso pid? (Windows: os.kill(p,0) da WinError 87)."""
    try:
        import win32api
        try:
            # pywin32: llama a OpenProcess con QUERY_LIMITED_INFORMATION
            return win32api.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid) is not None
        except Exception:
            return False
    except ImportError:
        pass
    kernel32 = ctypes.windll.kernel32
    h = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not h:
        return False
    try:
        code = ctypes.c_ulong()
        kernel32.GetExitCodeProcess(h, ctypes.byref(code))
        return code.value == STILL_ACTIVE
    finally:
        kernel32.CloseHandle(h)


def _acquire_lock():
    """Lock de archivo con PID: impide que dos instancias de Sentinel corran
    a la vez (dos procesos run.py peleaban por el puerto y rompían el video:
    el upload iba a una instancia y el feed salía de la otra)."""
    LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    if LOCK_FILE.exists():
        try:
            owner = int(LOCK_FILE.read_text().strip())
        except (ValueError, OSError):
            owner = None
        if owner is not None and _pid_alive(owner):
            print(f"Sentinel SST ya está corriendo (PID {owner}). "
                  f"Entra en http://localhost:{PORT}")
            return False
        # lock huérfano (proceso anterior murió): se libera
        try:
            LOCK_FILE.unlink()
        except OSError:
            pass
    current = os.getpid()
    try:
        LOCK_FILE.write_text(str(current))
    except OSError:
        pass
    return True


def _release_lock():
    try:
        if LOCK_FILE.exists() and LOCK_FILE.read_text().strip() == str(os.getpid()):
            LOCK_FILE.unlink()
    except Exception:
        pass


if __name__ == "__main__":
    if not _acquire_lock():
        sys.exit(0)

    try:
        from src.backend.app import create_app

        app = create_app()
        app.run(host=HOST, port=PORT, debug=False, threaded=True)
    finally:
        _release_lock()