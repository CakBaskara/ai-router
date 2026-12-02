import codecs
from collections import deque
import getpass
import hashlib
import json
import os
import secrets
import struct
import subprocess
import sys
import threading
import time
import traceback
from multiprocessing import AuthenticationError
from multiprocessing.connection import Client, Listener
from pathlib import Path

from . import paths
from .terminal import TerminalInputBuffer

PIPE_PREFIX = "\\\\.\\pipe\\"
MOVED = "Sesi dipindah ke perangkat lain. Ketik sela untuk masuk lagi."
STOPPED = "Sesi latar berhenti."
STALE = ("Sesi latar masih memakai kode lama. Ketik /exit di sela lalu jalankan sela lagi untuk memakai kode baru.\n"
         "Tekan Enter untuk lanjut ke sesi lama.")
DROP = (b"\x1b[?9001h", b"\x1b[?9001l")
MOUSE_REPORTING = "\x1b[?1000h\x1b[?1003h\x1b[?1006h"
RESET = "\x1b[?1000l\x1b[?1002l\x1b[?1003l\x1b[?1006l\x1b[?1015l\x1b[?2004l\x1b[?1004l\x1b[?25h\x1b[?1049l"
BREAKAWAY_FROM_JOB = 0x01000000
NEW_PROCESS_GROUP = 0x00000200
NO_WINDOW = 0x08000000
KEY_EVENT = 0x0001
OUTPUT_BACKLOG = 64 * 1024


def remote_shell() -> bool:
    return any(os.environ.get(name) for name in ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY"))


def non_interactive() -> bool:
    # Session 0 has no desktop, and Codex's Windows sandbox cannot start USER32 programs there.
    if sys.platform != "win32":
        return False
    import ctypes
    sid = ctypes.c_ulong()
    if not ctypes.windll.kernel32.ProcessIdToSessionId(os.getpid(), ctypes.byref(sid)):
        return False
    return sid.value == 0


def code_version() -> str:
    digest = hashlib.sha256()
    package = Path(__file__).parent
    for path in sorted(package.rglob("*.py")):
        digest.update(path.relative_to(package).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def address() -> str:
    tag = hashlib.sha256(str(paths.data_dir()).lower().encode()).hexdigest()[:8]
    user = "".join(c for c in getpass.getuser() if c.isalnum()) or "user"
    return f"{PIPE_PREFIX}sela-{user}-{tag}"


def key_path() -> Path:
    return paths.data_dir() / "session.key"


def load_key(create: bool = False) -> bytes | None:
    path = key_path()
    try:
        return path.read_bytes()
    except FileNotFoundError:
        if not create:
            return None
    path.parent.mkdir(parents=True, exist_ok=True)
    key = secrets.token_bytes(32)
    try:
        with open(path, "xb") as handle:
            handle.write(key)
    except FileExistsError:
        return path.read_bytes()
    return key


def connect(addr: str | None = None, key: bytes | None = None):
    key = key if key is not None else load_key()
    if not key:
        return None
    try:
        return Client(addr or address(), family="AF_PIPE", authkey=key)
    except (AuthenticationError, EOFError, OSError):
        return None


def _log(text: str):
    try:
        path = paths.log_dir() / "session.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {text}\n")
    except OSError:
        pass


class _OutputClient:
    def __init__(self, host, conn):
        self.host = host
        self.conn = conn
        self.condition = threading.Condition()
        self.chunks = deque()
        self.bytes = 0
        self.redraw = False
        self.bye = None
        self.closed = False
        self.size = None
        self.thread = threading.Thread(target=self._write, daemon=True)
        self.thread.start()

    def enqueue(self, data: bytes):
        with self.condition:
            if self.closed or self.redraw:
                return
            if self.bytes + len(data) > OUTPUT_BACKLOG:
                self.chunks.clear()
                self.bytes = 0
                self.redraw = True
            else:
                self.chunks.append(data)
                self.bytes += len(data)
            self.condition.notify()

    def _next(self):
        with self.condition:
            while not self.closed and self.bye is None and not self.redraw and not self.chunks:
                self.condition.wait()
            if self.closed:
                return None, False, None
            if self.bye is not None:
                reason, self.bye = self.bye, None
                return None, False, reason
            if self.redraw:
                self.redraw = False
                self.chunks.clear()
                self.bytes = 0
                return None, True, None
            data = self.chunks.popleft()
            self.bytes -= len(data)
            return data, False, None

    def _write(self):
        while True:
            data, redraw, bye = self._next()
            if bye is not None:
                self.host._send(self.conn, ("bye", bye))
                self.close()
                return
            if data is None and not redraw:
                return
            if redraw:
                self.host._redraw(self)
                continue
            if not self.host._send(self.conn, ("out", data)):
                self.host._client_failed(self)
                return

    def finish(self, reason: str):
        with self.condition:
            if self.closed:
                return
            self.chunks.clear()
            self.bytes = 0
            self.redraw = False
            self.bye = reason
            self.condition.notify_all()

    def close(self):
        with self.condition:
            if self.closed:
                return
            self.closed = True
            self.chunks.clear()
            self.bytes = 0
            self.condition.notify_all()
        self.conn.close()


class Host:
    def __init__(self, cmdline: str, cols: int = 100, rows: int = 30, cwd: str | None = None,
                 addr: str | None = None, key: bytes | None = None):
        from .conpty import Pty
        self.key = key if key is not None else load_key(create=True)
        self.listener = Listener(addr or address(), family="AF_PIPE", authkey=self.key)
        self.lock = threading.Lock()
        self.client = None
        self.version = code_version()
        self.pty = Pty(cmdline, cols, rows, self._output, cwd)

    def _send(self, conn, message) -> bool:
        try:
            conn.send(message)
            return True
        except (OSError, ValueError):
            return False

    def _output(self, data: bytes):
        with self.lock:
            client = self.client
        if client is not None:
            client.enqueue(data)

    def _client_failed(self, client):
        with self.lock:
            if self.client is client:
                self.client = None
        client.close()

    def _redraw(self, client):
        with self.lock:
            active = self.client is client
            size = client.size
        if active and size:
            cols, rows = size
            self.pty.resize(cols, rows - 1)
            self.pty.resize(cols, rows)

    def _attach(self, conn):
        client = _OutputClient(self, conn)
        with self.lock:
            self._send(conn, ("ver", self.version))
            old, self.client = self.client, client
        if old is not None:
            old.finish(MOVED)
        threading.Thread(target=self._serve, args=(client,), daemon=True).start()

    def _serve(self, client):
        conn = client.conn
        first = True
        input_buffer = TerminalInputBuffer()
        try:
            while True:
                if input_buffer.pending and not conn.poll(0.1):
                    if data := input_buffer.flush_escape():
                        self.pty.write(data)
                    continue
                kind, *rest = conn.recv()
                if kind == "in":
                    # ConPTY can discard a partial mouse report before Textual receives it.
                    if data := input_buffer.feed(rest[0]):
                        self.pty.write(data)
                elif kind == "size":
                    cols, rows = rest
                    client.size = (cols, rows)
                    if first:
                        # A resize makes the app inside redraw everything, which is how a
                        # newly attached screen gets the current picture instead of a blank one.
                        self.pty.resize(cols, rows - 1)
                        first = False
                    self.pty.resize(cols, rows)
        except (EOFError, OSError, ValueError, TypeError):
            pass
        finally:
            with self.lock:
                if self.client is client:
                    self.client = None
            client.close()

    def _accept(self):
        while True:
            try:
                conn = self.listener.accept()
            except (AuthenticationError, EOFError, ConnectionError):
                continue
            except OSError:
                return
            self._attach(conn)

    def run(self) -> int:
        threading.Thread(target=self._accept, daemon=True).start()
        self.pty.wait()
        time.sleep(0.2)
        with self.lock:
            client, self.client = self.client, None
        if client is not None:
            client.finish("")
            client.thread.join(0.5)
        self.pty.close()
        return 0


def host_main(spec_path: str) -> int:
    spec_file = Path(spec_path)
    try:
        spec = json.loads(spec_file.read_text(encoding="utf-8"))
    finally:
        spec_file.unlink(missing_ok=True)
    os.environ.clear()
    os.environ.update(spec["env"])
    _log(f"host {os.getpid()} mulai di {spec['cwd']}")
    try:
        host = Host(subprocess.list2cmdline(spec["cmd"]), spec["cols"], spec["rows"], spec["cwd"])
    except Exception:
        _log("host gagal dibuat:\n" + traceback.format_exc())
        return 1
    code = host.run()
    _log(f"host {os.getpid()} selesai")
    return code


def _start_with_wmi(cmd: list[str]):
    line = subprocess.list2cmdline(cmd).replace("'", "''")
    cwd = os.getcwd().replace("'", "''")
    script = ("$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments "
              f"@{{CommandLine='{line}'; CurrentDirectory='{cwd}'}}; exit $r.ReturnValue")
    result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                            capture_output=True, timeout=60)
    if result.returncode != 0:
        raise OSError(f"Win32_Process.Create gagal ({result.returncode})")


def start_host(argv: list[str], cols: int, rows: int):
    load_key(create=True)
    spec = paths.data_dir() / f"session-start-{secrets.token_hex(4)}.json"
    spec.write_text(json.dumps({"cmd": [sys.executable, "-P", "-m", "airouter", "--no-host", *argv],
                                "cwd": os.getcwd(), "env": dict(os.environ), "cols": cols, "rows": rows}),
                    encoding="utf-8")
    runner = Path(sys.executable).with_name("pythonw.exe")
    cmd = [str(runner if runner.exists() else sys.executable), "-P", "-m", "airouter.session", "host", str(spec)]
    try:
        # The SSH session's processes are killed when it ends, so the host has to leave that job.
        subprocess.Popen(cmd, cwd=os.getcwd(), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, close_fds=True,
                         creationflags=BREAKAWAY_FROM_JOB | NEW_PROCESS_GROUP | NO_WINDOW)
        _log("host dijalankan lewat breakaway")
    except OSError:
        _start_with_wmi(cmd)
        _log("host dijalankan lewat WMI")


class Console:
    def __init__(self):
        import ctypes
        from textual.drivers import win32
        self.ctypes, self.win32 = ctypes, win32
        self.k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self.k32.WriteConsoleW.argtypes = [win32.HANDLE, ctypes.c_wchar_p, win32.DWORD,
                                           ctypes.POINTER(win32.DWORD), ctypes.c_void_p]
        self.hin = win32.HANDLE(win32.GetStdHandle(win32.STD_INPUT_HANDLE))
        self.hout = win32.HANDLE(win32.GetStdHandle(win32.STD_OUTPUT_HANDLE))
        self.decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self.modes = None
        self.pending = []
        self.closed = threading.Event()

    def _mode(self, handle) -> int:
        mode = self.win32.DWORD()
        self.win32.KERNEL32.GetConsoleMode(handle, self.ctypes.byref(mode))
        return mode.value

    def enter(self):
        w = self.win32
        self.modes = (self._mode(self.hin), self._mode(self.hout))
        w.KERNEL32.SetConsoleMode(self.hin, w.ENABLE_VIRTUAL_TERMINAL_INPUT | w.ENABLE_WINDOW_INPUT)
        w.KERNEL32.SetConsoleMode(self.hout, self.modes[1] | w.ENABLE_VIRTUAL_TERMINAL_PROCESSING)
        self.write_text(MOUSE_REPORTING)

    def leave(self):
        self.closed.set()
        self.write_text(RESET)
        if self.modes:
            self.win32.KERNEL32.SetConsoleMode(self.hin, self.modes[0])
            self.win32.KERNEL32.SetConsoleMode(self.hout, self.modes[1])

    @staticmethod
    def size() -> tuple[int, int]:
        try:
            size = os.get_terminal_size(sys.stdout.fileno())
            return size.columns, size.lines
        except (OSError, ValueError):
            return 100, 30

    def write_text(self, text: str):
        written = self.win32.DWORD()
        for start in range(0, len(text), 8192):
            part = text[start:start + 8192]
            self.k32.WriteConsoleW(self.hout, part, len(part), self.ctypes.byref(written), None)

    def write(self, data: bytes):
        for sequence in DROP:
            data = data.replace(sequence, b"")
        self.write_text(self.decoder.decode(data))

    def _text(self) -> bytes:
        units = self.pending
        keep = []
        if units and 0xD800 <= units[-1] <= 0xDBFF:
            keep = [units.pop()]
        text = struct.pack(f"<{len(units)}H", *units).decode("utf-16-le", "replace")
        self.pending = keep
        return text.encode("utf-8")

    def pump(self, send):
        w = self.win32
        records = (w.INPUT_RECORD * 64)()
        count = w.DWORD()
        last = self.size()
        while not self.closed.is_set():
            now = self.size()
            if now != last:
                last = now
                send(("size", *now))
            if w.wait_for_handles([self.hin], 100) is None:
                continue
            w.KERNEL32.ReadConsoleInputW(self.hin, self.ctypes.byref(records), 64, self.ctypes.byref(count))
            for record in records[:count.value]:
                if record.EventType == KEY_EVENT:
                    key = record.Event.KeyEvent
                    unit = ord(key.uChar.UnicodeChar) if key.uChar.UnicodeChar else 0
                    if key.bKeyDown and unit:
                        self.pending.extend([unit] * max(key.wRepeatCount, 1))
            data = self._text()
            if data:
                send(("in", data))


def _check_version(conn) -> list:
    early, version = [], None
    if conn.poll(2):
        message = conn.recv()
        if message[0] == "ver":
            version = message[1]
        else:
            early.append(message)
    if version != code_version():
        print(STALE)
        try:
            input()
        except EOFError:
            pass
    return early


def attach(conn) -> int:
    try:
        early = _check_version(conn)
    except (EOFError, OSError):
        conn.close()
        print(STOPPED)
        return 0
    console = Console()
    lock = threading.Lock()

    def send(message):
        with lock:
            conn.send(message)

    reason = STOPPED
    console.enter()
    try:
        send(("size", *console.size()))
        threading.Thread(target=_pump, args=(console, send), daemon=True).start()
        while True:
            kind, payload = early.pop(0) if early else conn.recv()
            if kind == "out":
                console.write(payload)
            elif kind == "bye":
                reason = payload
                break
    except (EOFError, OSError):
        pass
    finally:
        console.leave()
        conn.close()
    if reason:
        print(reason)
    return 0


def _pump(console, send):
    try:
        console.pump(send)
    except (EOFError, OSError, ValueError):
        pass


def enter(argv: list[str]) -> int | None:
    if sys.platform != "win32" or not sys.stdin.isatty() or not sys.stdout.isatty():
        return None
    conn = connect()
    if conn is None and remote_shell():
        cols, rows = Console.size()
        try:
            start_host(argv, cols, rows)
        except (OSError, subprocess.SubprocessError) as exc:
            _log(f"host gagal dijalankan: {exc}")
            return None
        deadline = time.monotonic() + 20
        while conn is None and time.monotonic() < deadline:
            time.sleep(0.1)
            conn = connect()
        if conn is None:
            _log("host tidak menjawab")
            return None
    if conn is None:
        return None
    return attach(conn)


if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "host":
    sys.exit(host_main(sys.argv[2]))
