import importlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

from rich.text import Text
from textual import events, on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.screen import ModalScreen
from textual.theme import Theme
from textual.widget import Widget
from textual.widgets import Button, DirectoryTree, Markdown, Static, TextArea, Tree

from . import attach, config, dispatch, headroom, learn, upload
from .chat import HELP, Chat

PICKER_ORDER = ("codex", "claude")
SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
EFFORT_NAMES = {"auto": "Otomatis", "minimal": "Minimal", "low": "Low", "medium": "Medium", "high": "High",
                "xhigh": "Extra High", "max": "Max", "ultra": "Ultra"}
PACKAGE = Path(__file__).parent
MODULES = ("paths", "config", "attach", "upload", "security", "approval", "failover", "handoff", "routing_policy", "optimizer",
           "providers.common", "providers.claude", "providers.codex", "dispatch", "learn", "history",
           "codex", "chat", "tui")


def _watched() -> list[Path]:
    return sorted(PACKAGE.rglob("*.py")) + list(dict.fromkeys([
        config.PACKAGE_CONFIG, config.paths.config_dir() / "config.toml", config.config_path()]))


def _stamp() -> tuple:
    return tuple((str(p), p.stat().st_mtime_ns) for p in _watched() if p.exists())


def _broken() -> str | None:
    for path in _watched():
        if path.suffix != ".py":
            continue
        try:
            compile(path.read_text(encoding="utf-8"), str(path), "exec")
        except SyntaxError as exc:
            return f"{path.name}:{exc.lineno}: {exc.msg}"
    try:
        config.load()
    except Exception as exc:
        return f"config: {exc}"
    return None

DARK_MODERN = Theme(
    name="vscode-dark-modern",
    dark=True,
    background="#1F1F1F",
    surface="#181818",
    panel="#202020",
    foreground="#CCCCCC",
    primary="#9CDCFE",
    secondary="#4EC9B0",
    accent="#569CD6",
    warning="#DCDCAA",
    success="#B5CEA8",
    error="#F85149",
    variables={
        **{f"markdown-h{i}-color": "#9CDCFE" for i in range(1, 7)},
        **{f"markdown-h{i}-background": "transparent" for i in range(1, 7)},
        "block-cursor-background": "#0078D4",
        "input-selection-background": "#264F78",
        "scrollbar": "#424242",
        "scrollbar-hover": "#4F4F4F",
        "scrollbar-active": "#5A5A5A",
        "scrollbar-background": "ansi_default",
    },
)

CSS = """
Screen { background: ansi_default; }
Screen .screen--selection { background: #264F78; }
#top { height: 3; background: #18232F; padding: 0 1; }
#brand { width: auto; height: 3; color: #4EC9B0; text-style: bold; content-align: left middle; }
#cwd { width: 1fr; height: 3; color: #9D9D9D; padding: 0 2; content-align: left middle; }
#history, #quota { width: 7; height: 3; color: #D4D4D4; text-style: bold; content-align: center middle; }
#history:hover, #quota:hover { color: #FFFFFF; background: #2B2B2B; }
#model { width: auto; height: 3; color: #9CDCFE; padding: 0 1; content-align: left middle; }
#model:hover { background: #2B2B2B; }
#body { height: 1fr; background: ansi_default; }
#sticky { visibility: hidden; height: 1; padding: 0 0 0 2; background: ansi_default; }
#sticky .who { width: auto; color: #4EC9B0; text-style: bold; }
#sticky .why { width: auto; color: #9DAFC1; }
#log { height: 1fr; padding: 0 0 0 2; background: ansi_default; scrollbar-size-vertical: 1; }
#log > * { margin-right: 2; }
.arrows { height: 1; align: right top; background: ansi_default; }
ScrollButton { width: 1; height: 1; color: #9D9D9D; background: ansi_default; }
ScrollButton:hover { color: #FFFFFF; background: #2B2B2B; }
UserBubble { margin: 1 0 0 0; padding: 0 1; background: #1C2C3C; border-left: thick #569CD6; }
UserBubble.queued { color: #6E7681; }
Reply { height: auto; margin: 1 0 0 0; padding: 0 1; border-left: solid #31584F; }
Reply .head { height: 1; margin-bottom: 1; }
Reply .who { color: #4EC9B0; text-style: bold; }
Reply .why { color: #9DAFC1; }
Reply .tools { color: #9DAFC1; display: none; }
Reply .wait { color: #DCDCAA; display: none; }
Reply Answer { margin: 0; padding: 0; height: auto; background: transparent; color: #D8DEE9; }
Reply Answer MarkdownH1, Reply Answer MarkdownH2 { border: none; padding: 0; margin: 1 0; text-style: bold; }
Reply Answer MarkdownH3, Reply Answer MarkdownH4 { color: #9CDCFE; margin: 1 0; }
Reply Answer MarkdownTable { margin: 1 0; }
Reply Answer MarkdownTableContent { keyline: thin #567389; background: #131D27; }
Reply Answer MarkdownTableContent > .header { background: #243C50; color: #B9E3FF; text-style: bold; padding: 0 1; }
Reply Answer MarkdownTableContent > .cell { padding: 0 1; color: #D8DEE9; }
Reply Answer MarkdownFence { background: #18232F; border-left: thick #569CD6; margin: 1 0; }
Reply Answer MarkdownBlockQuote { border-left: thick #4EC9B0; background: #182A29; }
Reply Answer MarkdownBlock, Reply Answer MarkdownTableCellContents { link-color: #80C7FF; link-background: transparent; link-style: underline; }
Reply .stats { color: #91A4B7; margin-top: 1; }
Reply.failed { border-left: solid #F85149; }
Reply.failed .who { color: #F85149; }
Info { color: #6E7681; text-style: italic; margin: 1 0 0 0; }
#bottom { dock: bottom; height: auto; padding: 0 1 1 1; background: ansi_default; border-top: solid #2B2B2B; }
#prompt { width: 2; color: #4EC9B0; background: ansi_default; }
#inputrow { height: auto; background: ansi_default; }
#clip { width: 6; color: #CCCCCC; text-style: bold; content-align: center middle; background: ansi_default; }
#clip:hover { color: #FFFFFF; background: #2B2B2B; }
#stop { width: 6; color: #9D9D9D; text-style: bold; content-align: center middle; background: ansi_default; }
#stop.busy { color: #FFFFFF; }
#stop:hover { color: #FFFFFF; background: #2B2B2B; }
#files { height: auto; color: #9D9D9D; background: ansi_default; display: none; }
#files.has { display: block; }
Composer { width: 1fr; height: auto; min-height: 1; max-height: 10; background: ansi_default; color: #CCCCCC; border: none; padding: 0; }
Composer:focus { border: none; }
Composer .text-area--selection { background: #264F78; }
Composer .text-area--cursor { color: #1F1F1F; background: #CCCCCC; text-style: none; }
ModelPicker { align: center middle; background: #000000 50%; }
HistoryPicker { align: center middle; background: #000000 50%; }
QuotaPopup { align: right top; background: #000000 35%; }
#effort-box { height: auto; border-top: solid #454545; padding: 1 0 0 0; }
#effort-title { width: 1fr; color: #3794FF; text-style: bold; content-align: center middle; }
#effort-model { width: 1fr; color: #6E7681; content-align: center middle; }
#effort-slider { height: 1; margin: 1 0 0 0; }
#effort-labels { height: 1; color: #9D9D9D; }
CommandApproval { align: center middle; background: #000000 50%; }
#approval { width: 80%; height: 80%; border: round #454545; background: #202020; padding: 1 2; }
#approval-details { height: 1fr; }
#picker { width: 64; height: 90%; border: round #454545; background: #202020; padding: 0 2; }
#picker-title { color: #CCCCCC; text-style: bold; margin: 1 0; }
#picker-hint { color: #6E7681; margin: 1 0; }
#picker-tree { height: 1fr; border: none; background: #202020; color: #CCCCCC; padding: 0; }
#picker-tree > .tree--cursor { background: #04395E; color: #FFFFFF; }
#picker-tree > .tree--highlight { background: #2A2D2E; }
#picker-tree > .tree--guides { color: #3C3C3C; }
#picker-tree > .tree--guides-selected { color: #6E7681; }
#history-picker { width: 76; height: 80%; border: round #454545; background: #202020; padding: 0 2; }
#history-tree { height: 1fr; border: none; background: #202020; color: #CCCCCC; padding: 0; }
#history-tree > .tree--cursor { background: #04395E; color: #FFFFFF; }
FilePicker { align: center middle; background: #000000 50%; }
#file-picker { width: 76; max-width: 96%; height: 80%; border: round #454545; background: #202020; padding: 0 2; }
#file-tree { height: 1fr; border: none; background: #202020; color: #CCCCCC; padding: 0; }
#file-tree > .tree--cursor { background: #04395E; color: #FFFFFF; }
#file-actions { height: 3; }
#file-up, #file-close { width: 1fr; height: 3; color: #D4D4D4; text-style: bold; content-align: center middle; }
#file-up:hover, #file-close:hover { color: #FFFFFF; background: #2B2B2B; }
#upload-popup { width: 64; max-width: 96%; height: auto; border: round #454545; background: #202020; padding: 0 2; }
#upload-url { color: #4DAAFC; text-style: bold; margin: 0 0 1 0; }
#upload-note { color: #9D9D9D; }
#upload-count { color: #7EE787; margin-top: 1; }
#upload-actions { height: 1; margin-top: 1; }
#upload-pc, #upload-close { width: auto; color: #CCCCCC; padding: 0 2 0 0; }
#upload-pc:hover, #upload-close:hover { color: #FFFFFF; background: #2B2B2B; }
#quota-popup { width: 54; height: auto; margin: 3 2 0 0; border: round #454545; background: #202020; padding: 1 2; }
#quota-title { color: #CCCCCC; text-style: bold; }
#quota-details { color: #CCCCCC; margin-top: 1; }
#quota-hint { color: #6E7681; margin-top: 1; }
"""
KEY_EVENT = 0x0001
SHIFT_PRESSED = 0x0010


def _shift_enter_as_newline():
    if sys.platform != "win32":
        return
    from textual.drivers import win32
    real = win32.KERNEL32.ReadConsoleInputW
    if getattr(real, "_shift_enter", False):
        return

    def read(handle, records, size, count):
        ok = real(handle, records, size, count)
        for record in records._obj[: count._obj.value]:
            key = record.Event.KeyEvent
            if (record.EventType == KEY_EVENT and key.bKeyDown and key.uChar.UnicodeChar == "\r"
                    and key.dwControlKeyState & SHIFT_PRESSED):
                key.uChar.UnicodeChar = "\n"
        return ok

    read._shift_enter = True
    win32.KERNEL32.ReadConsoleInputW = read


def _local_link_path(href: str) -> Path | None:
    drive_path = bool(re.match(r"^[A-Za-z]:[/\\]", href))
    parsed = urlsplit(href)
    if not drive_path and parsed.scheme and parsed.scheme != "file":
        return None
    if not parsed.scheme and parsed.netloc:
        return None
    if parsed.scheme == "file":
        host = parsed.netloc
        candidate = parsed.path
        if host and host.lower() != "localhost":
            candidate = (host if host.endswith(":") else "//" + host) + candidate
        candidate += ("?" + parsed.query if parsed.query else "") + ("#" + parsed.fragment if parsed.fragment else "")
    else:
        candidate = href
    if re.match(r"^/[A-Za-z]:[/\\]", candidate):
        candidate = candidate[1:]
    if not candidate or candidate.startswith("#"):
        return None
    path = Path(candidate).expanduser()
    if path.exists():
        return path
    candidate = re.sub(r":\d+(?::\d+)?$", "", candidate)
    path = Path(candidate).expanduser()
    if path.exists():
        return path
    candidate = re.sub(r":\d+(?::\d+)?$", "", candidate.split("#", 1)[0].split("?", 1)[0])
    return Path(candidate).expanduser()


def _open_local_file(path: Path):
    if sys.platform == "win32":
        os.startfile(str(path))
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds}s"
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return (f"{hours}h {minutes}m {secs}s" if hours else f"{minutes}m {secs}s")


class Line(Widget):
    # A Static update re-lays out the whole log, which with a long chat takes a large part of a second; a line
    # whose width stays the same, like a spinner frame, only needs a repaint.
    DEFAULT_CSS = "Line { width: auto; height: 1; }"

    def __init__(self, text: str = "", **kwargs):
        super().__init__(**kwargs)
        self.text = text

    def render(self) -> Text:
        return Text(self.text)

    def set(self, text: str):
        if text == self.text:
            return
        relayout = len(text) != len(self.text)
        self.text = text
        self.refresh(layout=relayout)


class UserBubble(Static):
    pass


class Info(Static):
    pass


class Answer(Markdown, can_focus=True):
    BINDINGS = [
        Binding("ctrl+a,f7", "select_all", "Pilih jawaban", show=False),
        Binding("ctrl+c", "copy", "Salin", show=False),
    ]

    def __init__(self, text: str = ""):
        super().__init__(text, open_links=False)

    def on_mouse_down(self):
        self.focus(scroll_visible=False)

    def load_text(self, text: str):
        return self.update(text)

    def select_all(self):
        self.text_select_all()

    action_select_all = select_all

    @property
    def selected_text(self) -> str:
        parts = []
        for widget, selection in self.screen.selections.items():
            if widget.is_attached and (widget is self or self in widget.ancestors):
                selected = widget.get_selection(selection)
                if selected is not None:
                    parts.extend(selected)
        return "".join(parts).rstrip("\n")

    def action_copy(self):
        if self.selected_text:
            self.app.copy_to_clipboard(self.selected_text)


class Reply(Vertical):
    def __init__(self, model: str, why: str, text: str = "", done: bool = False, live: bool = True):
        super().__init__()
        self.model = model
        self.why = why
        self.text = text
        self.done = done
        self.live = live
        self.final = None
        self.began = time.monotonic()
        self.waited = None
        self.tools = []
        self.frame = 0
        self.timer = None
        self.ready = False
        self.end = None
        self.mark = "●" if self.done else SPINNER[0]
        self.stats = ""
        self.wait_visible = False
        self.shown = self.text if self.live or self.done else ""

    def compose(self) -> ComposeResult:
        with Horizontal(classes="head"):
            yield Line(f"{'●' if self.done else SPINNER[0]} {self.model}", classes="who")
            yield Static(f"  {self.why}", classes="why", markup=False)
        yield Static("", classes="tools", markup=False)
        yield Line("", classes="wait")
        yield Answer(self.shown)
        yield Static("", classes="stats", markup=False)

    def who_text(self) -> Text:
        color = "#F85149" if self.has_class("failed") else "#4EC9B0"
        return Text(f"{self.mark} {self.model}", style=f"bold {color}")

    def why_text(self) -> Text:
        return Text(f"  {self.why}", style="#9DAFC1")

    def on_mount(self):
        self.query_one(".head").styles.height = 1
        self.who_w = self.query_one(".who", Line)
        self.why_w = self.query_one(".why", Static)
        self.wait_w = self.query_one(".wait", Line)
        self.stats_w = self.query_one(".stats", Static)
        self.who_w.styles.width = "auto"
        self.ready = True
        if self.live:
            answer = self.query_one(Answer)
            if answer.source != self.shown:
                answer.load_text(self.shown)
            if self.tools:
                self.show_tools()
        if self.end:
            self.show_end(*self.end)
        elif not self.done:
            if not self.live:
                self.show_wait()
            self.timer = self.set_interval(0.08, self.spin)

    def refresh_sticky(self):
        refresh = getattr(self.app, "refresh_sticky", None)
        if refresh:
            self.app.call_after_refresh(refresh)

    def on_markdown_table_of_contents_updated(self, event: Markdown.TableOfContentsUpdated):
        event.stop()
        self.refresh_sticky()

    def spin(self):
        self.frame += 1
        self.mark = SPINNER[self.frame % len(SPINNER)]
        self.who_w.set(f"{self.mark} {self.model}")
        if not self.live:
            self.show_wait()
        self.refresh_sticky()

    def show_wait(self):
        seconds = int(time.monotonic() - self.began)
        if seconds == self.waited:
            return
        self.waited = seconds
        self.wait_visible = True
        self.wait_w.set(f"memproses… {_duration(seconds)}")
        self.wait_w.display = True

    def write(self, text: str):
        self.text += text
        if not self.live:
            return None
        self.shown = self.text
        body = self.query(Answer)
        if body:
            return body.first().load_text(self.shown)
        return None

    def set_model(self, model: str):
        self.model = model
        if self.ready:
            self.who_w.set(f"{self.mark} {self.model}")

    def add_tool(self, text: str):
        self.tools.append(text)
        if self.ready and self.live:
            self.show_tools()

    def show_tools(self):
        tools = self.query_one(".tools", Static)
        tools.update("\n".join(f"⎿ {tool}" for tool in self.tools))
        tools.display = True

    def finish(self, mark: str, stats: str):
        # The worker thread can stream into and finish a reply before Textual has mounted it.
        self.done = True
        self.end = (mark, stats)
        if self.timer:
            self.timer.stop()
        if self.ready:
            self.show_end(mark, stats)

    def show_end(self, mark: str, stats: str):
        self.mark = mark
        self.stats = stats
        self.who_w.set(f"{self.mark} {self.model}")
        self.stats_w.update(stats)
        if not self.live:
            self.wait_visible = False
            self.wait_w.display = False
            shown = self.final if self.final is not None else self.text.strip()
            self.shown = shown
            self.query_one(Answer).load_text(shown)
        self.refresh_sticky()


class Composer(TextArea):
    BINDINGS = [
        Binding("ctrl+a", "select_everything", "Pilih semua", show=False),
        Binding("ctrl+c", "copy", "Salin", show=False),
        Binding("alt+v", "paste_image", "Tempel gambar", show=False),
        Binding("ctrl+v", "paste_any", "Tempel", show=False),
    ]

    class Submitted(Message):
        def __init__(self, text: str):
            super().__init__()
            self.text = text

    def on_mount(self):
        self.cursor_blink = False

    def action_select_everything(self):
        if self.text:
            self.select_all()
        else:
            self.screen._select_all_in_widget(self.app.query_one("#log"))

    def action_copy(self):
        if self.selected_text:
            self.app.copy_to_clipboard(self.selected_text)
        else:
            self.screen.action_copy_text()

    def action_paste_image(self):
        self.app.attach_from_clipboard()

    def action_paste_any(self):
        if not self.app.attach_from_clipboard(quiet=True):
            self.action_paste()

    async def _on_paste(self, event):
        if not event.text.strip():
            event.prevent_default()
            event.stop()
            self.app.attach_from_clipboard()

    async def _on_key(self, event):
        if event.key == "backspace" and not self.text and self.app.attachments:
            event.prevent_default()
            event.stop()
            self.app.drop_attachment()
        elif event.key == "enter" and self.text.endswith("\\"):
            event.prevent_default()
            event.stop()
            self.text = self.text[:-1] + "\n"
            self.move_cursor(self.document.end)
        elif event.key == "enter":
            event.prevent_default()
            event.stop()
            self.post_message(self.Submitted(self.text))
        elif event.key in ("shift+enter", "ctrl+j"):
            event.prevent_default()
            event.stop()
            self.insert("\n")
        elif self.scrolls_log(event.key):
            # Some phone SSH clients send a swipe as arrow keys, which would otherwise only move the cursor.
            event.prevent_default()
            event.stop()
            log = self.app.query_one("#log", VerticalScroll)
            page = max(1, log.size.height - 2)
            step = {"up": -ScrollButton.STEP, "down": ScrollButton.STEP, "pageup": -page, "pagedown": page}
            log.scroll_relative(y=step[event.key], animate=False)

    def scrolls_log(self, key: str) -> bool:
        row = self.cursor_location[0]
        return (key in ("pageup", "pagedown") or (key == "up" and row == 0)
                or (key == "down" and row == self.document.line_count - 1))


def chip_label(chat) -> str:
    name = chat.pinned_model or " ".join(p for p in (chat.pinned_provider, chat.pinned_tier) if p)
    name = f"{name} (dikunci)" if name else "auto"
    effort = f" · {EFFORT_NAMES.get(chat.pinned_effort, chat.pinned_effort)}" if chat.pinned_effort else ""
    return f"◆ {name}{effort} ▾"


class ModelChip(Static):
    def on_click(self):
        self.app.action_models()


class HistoryButton(Static):
    def on_click(self):
        self.app.action_history()


class QuotaButton(Static):
    def on_click(self):
        self.app.action_quota()


class AttachButton(Static):
    def on_click(self):
        self.app.pick_files()


class StopButton(Static):
    def on_click(self):
        self.app.action_cancel()


class ScrollButton(Static):
    STEP = 3

    def __init__(self, label: str, direction: int, **kwargs):
        super().__init__(label, **kwargs)
        self.direction = direction
        self.timers = []

    def on_mouse_down(self, event):
        event.stop()
        self.capture_mouse()
        self.step()
        self.timers.append(self.set_timer(0.35, self.repeat))

    def repeat(self):
        self.timers.append(self.set_interval(0.05, self.step))

    def on_mouse_up(self, event):
        event.stop()
        self.release_mouse()
        self.halt()

    def halt(self):
        for timer in self.timers:
            timer.stop()
        self.timers = []

    def step(self):
        self.app.query_one("#log", VerticalScroll).scroll_relative(y=self.direction * self.STEP, animate=False)


class ChatLog(VerticalScroll):
    def watch_scroll_y(self, old_value: float, new_value: float):
        super().watch_scroll_y(old_value, new_value)
        if self.is_mounted and round(old_value) != round(new_value):
            self.app.call_after_refresh(self.app.refresh_sticky)


class EffortSlider(Static):
    def on_click(self, event):
        event.stop()
        self.parent.pick_at(event.x)


class EffortPanel(Vertical):
    WIDTH = 54
    SETTLE = 0.6

    def __init__(self, levels, current: str, target: str, **kwargs):
        super().__init__(**kwargs)
        self.timer = None
        self.load(levels, current, target)

    def load(self, levels, current: str, target: str):
        self.levels = ["auto"] + list(levels)
        self.index = self.levels.index(current) if current in self.levels else 0
        self.applied = self.levels[self.index]
        self.target = target
        if self.is_mounted:
            self.draw()

    def compose(self) -> ComposeResult:
        yield Static("", id="effort-title", markup=False)
        yield Static("", id="effort-model", markup=False)
        yield EffortSlider("", id="effort-slider")
        yield Static("", id="effort-labels", markup=False)

    def on_mount(self):
        self.draw()

    def positions(self) -> list[int]:
        last = len(self.levels) - 1
        return [round(i * (self.WIDTH - 1) / last) for i in range(len(self.levels))]

    def draw(self):
        level = self.levels[self.index]
        self.query_one("#effort-title", Static).update(
            "Effort " + EFFORT_NAMES.get(level, level) + ("  (ikut tier)" if level == "auto" else "")
            + ("  ✓ dipakai" if level == self.applied else ""))
        self.query_one("#effort-model", Static).update(self.target)
        marks = self.positions()
        knob = marks[self.index]
        bar = Text()
        for x in range(self.WIDTH):
            if x == knob:
                bar.append("●", "bold #FFFFFF")
            elif x in marks:
                bar.append("•", "#3794FF" if x < knob else "#6E7681")
            else:
                bar.append("━" if x < knob else "─", "#3794FF" if x < knob else "#3C3C3C")
        self.query_one("#effort-slider", Static).update(bar)
        row = [" "] * (self.WIDTH + 6)
        for i, (name, x) in enumerate(zip(self.levels, marks)):
            start = max(0, min(x - len(name) // 2, len(row) - len(name)))
            if i == len(self.levels) - 1:
                start = max(0, min(start, self.WIDTH - len(name)))
            for j, ch in enumerate(name):
                row[start + j] = ch
        self.query_one("#effort-labels", Static).update("".join(row).rstrip())

    def move(self, step: int):
        # Each applied level restarts the warm Claude process, so a run of arrow presses applies once at rest.
        self.index = max(0, min(len(self.levels) - 1, self.index + step))
        self.draw()
        if self.timer:
            self.timer.stop()
        self.timer = self.set_timer(self.SETTLE, self.choose)

    def choose(self):
        if self.timer:
            self.timer.stop()
            self.timer = None
        self.applied = self.levels[self.index]
        self.app.apply_effort(self.applied)
        self.draw()

    def pick_at(self, x: int):
        marks = self.positions()
        self.index = min(range(len(marks)), key=lambda i: abs(marks[i] - x))
        self.choose()


class PopupScreen(ModalScreen):
    def on_click(self, event: events.Click):
        if event.widget is self:
            self.action_close()


class ModelPicker(PopupScreen):
    BINDINGS = [
        Binding("escape", "close", "Tutup"),
        Binding("home", "first", show=False, priority=True),
        Binding("end", "last", show=False, priority=True),
        Binding("left", "effort(-1)", show=False, priority=True),
        Binding("right", "effort(1)", show=False, priority=True),
    ]

    def __init__(self, catalog: list[tuple[str, str]], current: str, auto: bool, provider: str | None = None,
                 effort: tuple | None = None):
        super().__init__()
        self.catalog = catalog
        self.current = current
        self.auto = auto
        self.provider = provider
        self.effort = effort or (dispatch.CLAUDE_EFFORTS, "auto", "")

    def compose(self) -> ComposeResult:
        tree = Tree("model", id="picker-tree")
        tree.show_root = False
        tree.guide_depth = 3
        self.leaves = [tree.root.add_leaf(self.label("auto"), data="auto")]
        present = list(dict.fromkeys(p for p, _ in self.catalog))
        for provider in [p for p in PICKER_ORDER if p in present] + [p for p in present if p not in PICKER_ORDER]:
            models = [(i, m) for i, (p, m) in enumerate(self.catalog) if p == provider]
            mine = not self.auto and provider == self.provider
            folder = tree.root.add(Text.assemble((provider.capitalize(), "bold"),
                                                 (f"  {len(models)} model", "dim")),
                                   expand=mine)
            self.leaves.append(folder.add_leaf(self.label(f"prov:{provider}"), data=f"prov:{provider}"))
            for i, model in models:
                self.leaves.append(folder.add_leaf(self.label(str(i + 1)), data=str(i + 1)))
        with Vertical(id="picker"):
            yield Static("Pilih model dan effort", id="picker-title")
            yield tree
            yield EffortPanel(*self.effort, id="effort-box")
            yield Static("↑↓ pilih model · Enter buka / pakai · ←→ atau klik atur effort · Esc tutup",
                         id="picker-hint")

    def label(self, data: str) -> Text:
        if data == "auto":
            return Text.assemble(("● " if self.auto else "  "), ("Otomatis", "bold"),
                                 ("  router memilih per pesan", "dim"))
        if data.startswith("prov:"):
            provider = data[5:]
            mark = "● " if not self.auto and provider == self.provider and self.current == provider else "  "
            return Text.assemble(mark, ("otomatis", "italic"), ("  model dipilih router", "dim"))
        provider, model = self.catalog[int(data) - 1]
        mine = not self.auto and provider == self.provider
        return Text.assemble("● " if mine and model == self.current else "  ", model)

    def mark(self, current: str, auto: bool, provider: str | None):
        self.current, self.auto, self.provider = current, auto, provider
        for leaf in self.leaves:
            leaf.set_label(self.label(leaf.data))

    def on_mount(self):
        tree = self.query_one(Tree)
        tree.focus()
        tree.cursor_line = 0

    def action_first(self):
        self.query_one(Tree).move_cursor_to_line(0)

    def action_last(self):
        tree = self.query_one(Tree)
        tree.move_cursor_to_line(tree.last_line)

    def action_effort(self, step: int):
        self.query_one(EffortPanel).move(step)

    def action_close(self):
        panel = self.query_one(EffortPanel)
        if panel.timer:
            panel.choose()
        self.dismiss(None)

    def on_tree_node_selected(self, event: Tree.NodeSelected):
        if event.node.data:
            self.app.apply_model(event.node.data)
            self.mark(*self.app.picker_state())
            self.query_one(EffortPanel).load(*self.app.effort_state())


class HistoryPicker(PopupScreen):
    BINDINGS = [Binding("escape", "close", "Tutup")]

    def __init__(self, rows: list[dict]):
        super().__init__()
        self.rows = rows

    def compose(self) -> ComposeResult:
        tree = Tree("riwayat", id="history-tree")
        tree.show_root = False
        for row in self.rows:
            when = str(row.get("updated_at", "-")).replace("T", " ")[:16]
            title = str(row.get("title") or "Percakapan")
            tree.root.add_leaf(Text.assemble((when, "dim"), "  ", title), data=row.get("id"))
        with Vertical(id="history-picker"):
            yield Static("Riwayat percakapan", id="picker-title")
            yield tree
            yield Static("↑↓ pilih · Enter lanjutkan · Esc tutup", id="picker-hint")

    def on_mount(self):
        tree = self.query_one(Tree)
        tree.focus()
        tree.cursor_line = 0

    def action_close(self):
        self.dismiss(None)

    def on_tree_node_selected(self, event: Tree.NodeSelected):
        if event.node.data:
            self.dismiss(event.node.data)


class FileUpButton(Static):
    def on_click(self):
        self.screen.action_up()


class FileCloseButton(Static):
    def on_click(self):
        self.screen.action_close()


class FilePicker(PopupScreen):
    BINDINGS = [Binding("escape", "close", "Tutup"), Binding("backspace", "up", "Folder atas")]

    def __init__(self, start: Path):
        super().__init__()
        self.start = start

    def compose(self) -> ComposeResult:
        with Vertical(id="file-picker"):
            yield Static("Lampirkan file", id="picker-title")
            yield DirectoryTree(self.start, id="file-tree")
            with Horizontal(id="file-actions"):
                yield FileUpButton("▲ Folder atas", id="file-up")
                yield FileCloseButton("✕ Tutup", id="file-close")
            yield Static("Ketuk atau Enter pilih · Esc tutup", id="picker-hint")

    def on_mount(self):
        self.query_one(DirectoryTree).focus()

    def action_up(self):
        tree = self.query_one(DirectoryTree)
        tree.path = Path(tree.path).parent

    def action_close(self):
        self.dismiss(None)

    def on_directory_tree_file_selected(self, event: DirectoryTree.FileSelected):
        event.stop()
        self.dismiss(Path(event.path))


class UploadPcButton(Static):
    def on_click(self):
        self.screen.dismiss("pc")


class UploadPopup(PopupScreen):
    BINDINGS = [Binding("escape", "close", "Tutup")]

    def __init__(self, url: str):
        super().__init__()
        self.url = url
        self.count = 0

    def compose(self) -> ComposeResult:
        with Vertical(id="upload-popup"):
            yield Static("Lampirkan dari HP", id="picker-title")
            yield Static(self.url, id="upload-url", markup=False)
            yield Static("Buka link ini di browser HP lalu pilih file. File yang masuk langsung terlampir.",
                         id="upload-note")
            yield Static("", id="upload-count")
            with Horizontal(id="upload-actions"):
                yield UploadPcButton("▤ Pilih dari PC", id="upload-pc")
                yield FileCloseButton("✕ Tutup", id="upload-close")
            yield Static("Esc tutup", id="picker-hint")

    def received(self, name: str):
        self.count += 1
        if self.is_mounted:
            self.query_one("#upload-count", Static).update(f"✓ {self.count} file masuk · terakhir {name}")

    def action_close(self):
        self.dismiss(None)


class QuotaPopup(PopupScreen):
    BINDINGS = [Binding("escape", "close", "Tutup")]

    def __init__(self, line: str):
        super().__init__()
        self.line = line

    @staticmethod
    def details(line: str) -> str:
        return line.replace("  │  ", "\n") if line else "Belum ada data kuota."

    def compose(self) -> ComposeResult:
        with Vertical(id="quota-popup"):
            yield Static("Sisa token", id="quota-title")
            yield Static(self.details(self.line), id="quota-details", markup=False)
            yield Static("Diperbarui otomatis · Esc tutup", id="quota-hint")

    def update_line(self, line: str):
        self.line = line
        if self.is_mounted:
            self.query_one("#quota-details", Static).update(self.details(line))

    def action_close(self):
        self.dismiss(None)


class CommandApproval(PopupScreen):
    BINDINGS = [Binding("escape", "reject", "Tolak")]

    def __init__(self, params):
        super().__init__()
        self.params = params

    def compose(self) -> ComposeResult:
        method = self.params.get("requestMethod", "")
        title = {
            "item/commandExecution/requestApproval": "Codex meminta izin menjalankan perintah",
            "item/fileChange/requestApproval": "Codex meminta izin mengubah file",
            "item/permissions/requestApproval": "Codex meminta perluasan izin",
            "can_use_tool": "Claude meminta izin menggunakan alat",
            "isolatedPatch/requestApproval": "Terapkan perubahan terisolasi ke workspace",
        }.get(method, "Provider meminta izin")
        with Vertical(id="approval"):
            yield Static(title)
            with VerticalScroll(id="approval-details"):
                yield Static(json.dumps(self.params, ensure_ascii=False, indent=2), markup=False)
            with Horizontal():
                yield Button("Tolak", id="reject")
                yield Button("Izinkan sekali", id="accept")

    def action_reject(self):
        self.dismiss(False)

    def action_close(self):
        self.action_reject()

    def on_button_pressed(self, event: Button.Pressed):
        self.dismiss(event.button.id == "accept")


class TuiUI:
    def __init__(self, app: "ChatApp"):
        self.app = app

    def _call(self, fn, *args):
        if threading.current_thread() is threading.main_thread():
            return fn(*args)
        return self.app.call_from_thread(fn, *args)

    def info(self, text: str):
        self._call(self.app.add_info, text)

    def approve(self, params, cancelled):
        ready = threading.Event()
        decision = []
        screen = CommandApproval(params)
        timeout = float(self.app.chat.cfg.get("security", {}).get("approval_timeout_seconds", 300))
        deadline = time.monotonic() + max(0, timeout)

        def answered(value):
            decision.append(bool(value))
            ready.set()

        self._call(self.app.push_screen, screen, answered)
        while not ready.wait(0.1):
            if cancelled() or time.monotonic() >= deadline:
                self._call(screen.dismiss, False)
                return False
        return decision[0]

    def start(self, tier: str, provider: str, route: dict, reasons: list[str]):
        self._call(self.app.start_reply, route["model"], f"{provider} · {route['effort']}", route["effort"])

    def show(self, kind: str, text: str):
        self._call(self.app.reply_show, kind, text)

    def final(self, text: str):
        self._call(self.app.reply_final, text)

    def done(self, seconds: float, usage: str):
        self._call(self.app.end_reply, "●", f"✓ {_duration(seconds)}" + (f" · {usage}" if usage else ""), False)

    def failed(self, provider: str, code: int, error: str, fallback: str | None):
        if code == 130:
            self._call(self.app.end_reply, "■", "dibatalkan", False)
            return
        note = f"✗ gagal (exit {code}): {error or 'tanpa pesan'}" + (f" · pindah ke {fallback}" if fallback else "")
        self._call(self.app.end_reply, "✗", note, True)


class ChatApp(App):
    CSS = CSS
    TITLE = "sela"
    BINDINGS = [
        Binding("escape", "cancel", "Batal"),
        Binding("ctrl+o", "models", "Model"),
        Binding("ctrl+e", "effort", "Effort", priority=True),
        Binding("ctrl+h", "history", "Riwayat"),
        Binding("ctrl+n", "new", "Baru"),
        Binding("ctrl+q", "quit", "Keluar"),
    ]

    def __init__(self, cfg: dict, provider: str | None, tier: str | None, use_llm: bool, state: dict | None = None):
        super().__init__(ansi_color=True)
        self.chat = Chat(cfg, provider, tier, use_llm, ui=TuiUI(self))
        self.restored = bool(state)
        if state:
            self.chat.restore(state)
        carry = (state or {}).get("carry") or {}
        self.draft = carry.get("draft", "")
        self.pending = list(carry.get("queue", []))
        self.reply = None
        self.reply_effort = None
        self.show_work = bool(cfg.get("chat", {}).get("show_work", False))
        self._quota_shown = None
        self._log = self._sticky = self._sticky_who = self._sticky_why = self._quota_w = self._model_w = None
        self._polled = float("-inf")
        self._busy = False
        self.queue = []
        self.attachments = list(carry.get("attachments", []))
        self.picking = False
        self.uploader = None
        self.stamp = _stamp()

    def compose(self) -> ComposeResult:
        with Horizontal(id="top"):
            yield Static("✻ sela", id="brand")
            yield Static(os.getcwd(), id="cwd", markup=False)
            yield HistoryButton("⟲", id="history", markup=False)
            yield QuotaButton("◎", id="quota", markup=False)
            yield ModelChip(chip_label(self.chat), id="model", markup=False)
        with Vertical(id="body"):
            with Horizontal(classes="arrows"):
                yield ScrollButton("▲", -1, id="up")
            with Horizontal(id="sticky"):
                yield Static("", classes="who", id="sticky-who", markup=False)
                yield Static("", classes="why", id="sticky-why", markup=False)
            yield ChatLog(id="log")
            with Horizontal(classes="arrows"):
                yield ScrollButton("▼", 1, id="down")
        with Vertical(id="bottom"):
            yield Static("", id="files", markup=False)
            with Horizontal(id="inputrow"):
                yield Static("›", id="prompt")
                yield Composer(id="input", placeholder="Tanya apa saja…", highlight_cursor_line=False)
                yield StopButton("■", id="stop")
                yield AttachButton("📎", id="clip")

    def on_mount(self):
        self._log = self.query_one("#log", VerticalScroll)
        self._sticky = self.query_one("#sticky")
        self._sticky_who = self.query_one("#sticky-who", Static)
        self._sticky_why = self.query_one("#sticky-why", Static)
        self._model_w = self.query_one("#model", Static)
        self._stop_w = self.query_one("#stop", Static)
        self.register_theme(DARK_MODERN)
        self.theme = DARK_MODERN.name
        if self.restored:
            for role, text in self.chat.transcript:
                if role == "User":
                    self._bubble(text)
                else:
                    self._mount(Reply("sebelumnya", "", text, done=True))
            self.add_info("Kode diperbarui dan dimuat ulang; percakapan tetap berlanjut.")
        else:
            self.add_info(f"Keamanan {self.chat.policy.mode.value}. "
                          "Ctrl+O pilih model dan effort · Ctrl+H riwayat · Esc hentikan jawaban · /help perintah")
        for note in headroom.take_notices():
            self.add_info(note)
        self.query_one("#log", VerticalScroll).anchor()
        self.refresh_status()
        composer = self.query_one(Composer)
        if self.draft:
            composer.text = self.draft
            composer.move_cursor(composer.document.end)
        if self.attachments:
            self.refresh_files()
        composer.focus()
        if self.pending:
            self.queue = [(text, self._bubble(text, files, queued=True), files) for text, files in self.pending]
            self.call_after_refresh(self.after_send)
        self.warm_catalog()
        self.warm_classifier()
        self.poll_quota_soon()
        self.set_interval(60, self.poll_quota_soon)
        self.set_interval(3, self.refresh_quota)
        self.chat.prewarm()
        self.set_interval(2, self.check_code)
        self.set_interval(0.1, self.inject_queued)

    def on_unmount(self):
        if self.uploader:
            self.uploader.close()
        self.chat.close()

    def on_app_blur(self):
        for reply in self.query(Reply):
            if reply.timer and not reply.done:
                reply.timer.pause()

    def on_app_focus(self):
        for reply in self.query(Reply):
            if reply.timer and not reply.done:
                reply.timer.resume()
        self.refresh()
        self.call_after_refresh(self.refresh_sticky)

    @property
    def busy(self) -> bool:
        return self._busy

    @busy.setter
    def busy(self, value: bool):
        self._busy = value
        stop = getattr(self, "_stop_w", None)
        if stop:
            stop.set_class(value, "busy")

    def code_changed(self) -> bool:
        if isinstance(self.screen, ModalScreen):
            return False
        stamp = _stamp()
        if stamp == self.stamp:
            return False
        self.stamp = stamp
        problem = _broken()
        if problem:
            self.notify(f"Kode berubah tapi belum valid, belum dimuat ulang: {problem}", severity="warning")
            return False
        return True

    def check_code(self):
        if not self.busy and self.code_changed():
            self.reload()

    def reload(self):
        self.busy = True
        self.chat.carry = {"draft": self.query_one(Composer).text, "attachments": list(self.attachments),
                           "queue": [(text, list(files)) for text, _, files in self.queue]}
        self.exit("reload")

    @work(thread=True)
    def warm_catalog(self):
        self.chat.catalog()

    def poll_quota_soon(self):
        if time.monotonic() - self._polled >= 15:
            self._polled = time.monotonic()
            self.poll_quota()

    @work(thread=True, exclusive=True, group="quota")
    def poll_quota(self):
        # Claude also reports usage during its own replies; polling catches use from other apps and Codex.
        providers = self.chat.cfg["providers"]
        if "claude" in providers:
            config.save_quota("claude", config.claude_usage_windows(dispatch.read_claude_usage()))
        if "codex" in providers:
            config.save_quota("codex", config.codex_windows(dispatch.read_limits()))
        self.call_from_thread(self.refresh_quota)

    def refresh_quota(self):
        line = config.quota_line()
        if line == self._quota_shown:
            return
        self._quota_shown = line
        if isinstance(self.screen, QuotaPopup):
            self.screen.update_line(line)

    @work(thread=True)
    def warm_classifier(self):
        if self.chat.cfg["classifier"].get("embed", True):
            learn.warm_encoder(self.chat.ui.info)

    def refresh_status(self):
        self._model_w.update(chip_label(self.chat))
        self._quota_shown = None
        self.refresh_quota()

    def refresh_sticky(self):
        log = self._log
        if log is None or not log.is_attached:
            return
        top = log.content_region.y
        visible = next((child for child in reversed(log.children) if isinstance(child, Reply) and child.ready
                        and child.region.y < top < child.region.bottom), None)
        heads = {self._sticky_who: visible.who_text(), self._sticky_why: visible.why_text()} if visible else {}
        shown = {id(target): str(content) for target, content in heads.items()}
        # Each update reflows the log, so leave unchanged headers untouched.
        if shown == getattr(self, "_sticky_shown", None):
            return
        self._sticky_shown = shown
        self._sticky.visible = visible is not None
        for target, content in heads.items():
            target.update(content)

    def _mount(self, widget):
        self.query_one("#log", VerticalScroll).mount(widget)
        self.call_after_refresh(self.refresh_sticky)

    def add_info(self, text: str):
        self._mount(Info(text, markup=False))

    def start_reply(self, model: str, why: str, effort: str | None = None):
        self.reply = Reply(model, why, live=self.show_work)
        self.reply_effort = effort
        self._mount(self.reply)
        self.refresh_status()
        self.poll_quota_soon()

    def reply_final(self, text: str):
        if self.reply:
            self.reply.final = text

    def on_markdown_link_clicked(self, event: Markdown.LinkClicked):
        event.stop()
        try:
            path = _local_link_path(event.href)
            if path is None:
                self.open_url(event.href)
                return
            path = path.resolve()
            if not path.exists():
                raise FileNotFoundError(f"Berkas tidak ditemukan: {path}")
            _open_local_file(path)
        except (OSError, ValueError) as exc:
            self.notify(f"Tidak bisa membuka berkas: {exc}", severity="error")

    def reply_show(self, kind: str, text: str):
        if not self.reply:
            return None
        if kind == "note":
            self.reply.add_tool(text)
            return None
        if kind == "model":
            self.reply.set_model(text)
            return None
        if kind == "break":
            text = "\n\n"
        return self.reply.write(text)

    def end_reply(self, mark: str, stats: str, failed: bool):
        if self.reply:
            self.reply.finish(mark, stats)
            self.reply.set_class(failed, "failed")
        self.poll_quota_soon()

    @on(Composer.Submitted)
    def submitted(self, event: Composer.Submitted):
        text = event.text.strip()
        text = self.chat.switch_command(text) or text
        files = [] if text.startswith("/") else list(self.attachments)
        if not text and not files:
            return
        text = text or "Lihat lampiran."
        self.query_one(Composer).clear()
        if files:
            self.attachments = []
            self.refresh_files()
        if self.busy:
            if not text.startswith("/") and self.chat.inject(text, files):
                self.continue_reply(text, files)
                return
            bubble = None if text.startswith("/") else self._bubble(text, files, queued=True)
            self.queue.append((text, bubble, files))
            self.refresh_status()
            return
        self.dispatch_input(text, None, files)

    def continue_reply(self, text: str, files=(), bubble: UserBubble | None = None):
        old = self.reply
        if old:
            old.finish("●", "")
            if not old.live:
                old.remove()
        if bubble:
            bubble.remove_class("queued")
        else:
            self._bubble(text, files)
        if old:
            self.start_reply(old.model, old.why, self.reply_effort)

    def inject_queued(self):
        if not self.busy:
            return
        while self.queue:
            text, bubble, files = self.queue[0]
            if text.startswith("/") or not self.chat.inject(text, files):
                return
            self.queue.pop(0)
            self.continue_reply(text, files, bubble)
            self.refresh_status()

    def _bubble(self, text: str, files=(), queued: bool = False) -> UserBubble:
        shown = text + ("\n" + attach.describe(files) if files else "")
        bubble = UserBubble(shown, markup=False, classes="queued" if queued else "")
        self._mount(bubble)
        return bubble

    def dispatch_input(self, text: str, bubble: UserBubble | None = None, files=()) -> bool:
        if text.startswith("/"):
            self.run_command(text)
            return False
        if self.code_changed():
            self.queue.insert(0, (text, bubble, files))
            self.reload()
            return True
        if bubble:
            bubble.remove_class("queued")
        else:
            self._bubble(text, files)
        self.busy = True
        self.send(text, list(files))
        return True

    def attach_files(self, paths):
        for path in paths:
            try:
                self.attachments.append(attach.store(path))
            except (OSError, ValueError) as exc:
                self.notify(f"Tidak bisa melampirkan {path.name}: {exc}", severity="warning")
        self.refresh_files()

    def pick_files(self):
        if attach.has_desktop_dialog():
            self.pick_native()
        else:
            self.open_upload()

    def open_upload(self):
        if isinstance(self.screen, UploadPopup):
            return
        if self.uploader is None:
            port = int(self.chat.cfg.get("chat", {}).get("upload_port", 0))
            for candidate in dict.fromkeys((port, 0)):
                try:
                    self.uploader = upload.Server(lambda path: self.call_from_thread(self.attach_uploaded, path),
                                                  port=candidate,
                                                  on_done=lambda text: self.call_from_thread(self.upload_done, text))
                    break
                except OSError:
                    continue
        if self.uploader is None:
            self.notify("Halaman upload tidak bisa dibuka; pakai pemilih file PC.", severity="warning")
            self.open_file_picker()
            return
        self.push_screen(UploadPopup(self.uploader.url), self.upload_closed)

    def upload_closed(self, choice):
        if choice == "pc":
            self.open_file_picker()

    def upload_done(self, text: str):
        if isinstance(self.screen, UploadPopup):
            self.screen.dismiss(None)
        if text.strip() or self.attachments:
            self.submitted(Composer.Submitted(text))

    def attach_uploaded(self, path: Path):
        self.attachments.append(path)
        self.refresh_files()
        name = attach.describe([path])
        if isinstance(self.screen, UploadPopup):
            self.screen.received(name.removeprefix("📎 "))
        else:
            self.notify(f"Terlampir dari HP: {name}")

    def open_file_picker(self):
        if not isinstance(self.screen, FilePicker):
            self.push_screen(FilePicker(Path.cwd()), self.attach_picked)

    def attach_picked(self, path):
        if path:
            self.attach_files([path])

    @work(thread=True)
    def pick_native(self):
        if self.picking:
            return
        self.picking = True
        try:
            paths = attach.pick_files()
        except Exception as exc:
            self.call_from_thread(self.notify, f"Dialog file gagal dibuka: {exc}", severity="warning")
            self.call_from_thread(self.open_file_picker)
            return
        finally:
            self.picking = False
        if paths:
            self.call_from_thread(self.attach_files, paths)

    def attach_from_clipboard(self, quiet: bool = False) -> bool:
        try:
            files = attach.from_clipboard()
        except Exception as exc:
            files, problem = [], str(exc)
        else:
            problem = "clipboard tidak berisi gambar atau file"
        if not files:
            if not quiet:
                self.notify(f"Tidak ada yang dilampirkan: {problem}", severity="warning")
            return False
        self.attachments += files
        self.refresh_files()
        return True

    def drop_attachment(self):
        self.attachments.pop()
        self.refresh_files()

    def refresh_files(self):
        files = self.query_one("#files", Static)
        files.update("  ".join(attach.describe([f]) for f in self.attachments) + "   (⌫ hapus)")
        files.set_class(bool(self.attachments), "has")

    def run_command(self, text: str):
        name = text.split()[0]
        if name in ("/exit", "/quit"):
            self.exit()
        elif name == "/models":
            self.action_models()
        elif name == "/new":
            self.action_new()
        elif name == "/history" and not text.partition(" ")[2].strip():
            self.action_history()
        elif name == "/history":
            before = self.chat.history_id
            if self.chat.history_command(text.partition(" ")[2].strip()):
                self.show_loaded_history()
            elif self.chat.history_id != before:
                self.queue.clear()
                self.query_one("#log", VerticalScroll).remove_children()
                self.refresh_status()
                self.chat.prewarm()
        elif name == "/help":
            self.add_info(HELP)
        elif name == "/reload":
            self.reload()
        else:
            self.chat.command(text)
            self.refresh_status()
            self.chat.prewarm()

    @work(thread=True, exclusive=True)
    def send(self, text: str, files=()):
        try:
            self.chat.send(text, attachments=files)
        except Exception as exc:
            self.call_from_thread(self.add_info, f"error: {exc}")
        finally:
            self.call_from_thread(self.after_send)

    def after_send(self):
        self.busy = False
        self.reply = None
        while self.queue:
            text, bubble, files = self.queue.pop(0)
            if self.dispatch_input(text, bubble, files):
                break
        self.refresh_status()
        if not self.busy:
            self.chat.prewarm()

    def action_cancel(self):
        if self.busy:
            self.chat.cancel()

    def action_new(self):
        self.queue.clear()
        if self.busy:
            self.chat.cancel()
        self.chat.reset()
        self.query_one("#log", VerticalScroll).remove_children()
        self.add_info("Percakapan baru.")
        self.refresh_status()
        self.chat.prewarm()

    def action_history(self):
        if self.busy:
            self.notify("Hentikan jawaban sebelum berpindah percakapan.", severity="warning")
            return
        rows = self.chat.history_entries()
        if not rows:
            self.notify("Belum ada riwayat percakapan.")
            return
        self.push_screen(HistoryPicker(rows), self.load_history)

    def action_quota(self):
        if isinstance(self.screen, QuotaPopup):
            return
        self.push_screen(QuotaPopup(config.quota_line()))

    def load_history(self, history_id: str | None):
        if not history_id:
            return
        if not self.chat.load_history(history_id):
            self.notify("Riwayat tidak dapat dimuat.", severity="error")
            return
        self.show_loaded_history()

    def show_loaded_history(self):
        self.queue.clear()
        self.attachments.clear()
        self.refresh_files()
        self.query_one(Composer).clear()
        self.query_one("#log", VerticalScroll).remove_children()
        for role, text in self.chat.transcript:
            if role == "User":
                self._bubble(text)
            else:
                self._mount(Reply("sebelumnya", "", text, done=True))
        self.add_info("Percakapan lama dilanjutkan.")
        self.query_one("#log", VerticalScroll).anchor()
        self.refresh_status()
        self.chat.prewarm()

    def action_effort(self):
        self.action_models()

    def effort_state(self) -> tuple:
        provider, model = self.chat.effort_target()
        return dispatch.efforts(provider, model), self.chat.pinned_effort or "auto", f"{provider} · {model}"

    def apply_effort(self, choice: str):
        self.chat.set_effort(None if choice == "auto" else choice)
        self.notify(f"Effort: {EFFORT_NAMES.get(choice, choice)}")
        self.refresh_status()
        if not self.busy:
            self.chat.prewarm()

    def action_models(self):
        if isinstance(self.screen, ModelPicker):
            return
        if self.chat.catalog_ready():
            self.open_picker()
        else:
            self.notify("Memuat daftar model…")
            self.load_then_open()

    @work(thread=True, exclusive=True, group="catalog")
    def load_then_open(self):
        self.chat.catalog()
        self.call_from_thread(self.open_picker)

    def open_picker(self):
        if isinstance(self.screen, ModelPicker):
            return
        current, auto, provider = self.picker_state()
        self.push_screen(ModelPicker(self.chat.catalog(), current, auto, provider, self.effort_state()), self.picked)

    def picker_state(self) -> tuple[str, bool, str | None]:
        c = self.chat
        auto = not (c.pinned_model or c.pinned_provider)
        provider = c.pinned_provider or c.provider
        current = c.pinned_model or (provider if c.pinned_provider and not c.pinned_model else c.label())
        return current, auto, provider

    def picked(self, choice):
        if choice:
            self.apply_model(choice)
        self.query_one(Composer).focus()

    def apply_model(self, choice: str):
        if choice == "auto":
            self.chat.command("/model auto")
            self.notify("Model: otomatis")
        elif choice and choice.startswith("prov:"):
            self.chat.command("/" + choice[5:])
            self.notify(f"Provider: {choice[5:]} (model dipilih router)")
        elif choice:
            self.chat.pick(choice)
            self.notify(f"Model: {self.chat.label()} ({self.chat.pinned_provider})")
        self.refresh_status()
        if not self.busy:
            self.chat.prewarm()


def run(cfg: dict, provider: str | None = None, tier: str | None = None, use_llm: bool = True) -> int:
    state = None
    while True:
        module = sys.modules[__name__]
        module._shift_enter_as_newline()
        app = module.ChatApp(cfg, provider, tier, use_llm, state)
        if app.run() != "reload":
            return 0
        state = app.chat.snapshot()
        for name in MODULES:
            loaded = sys.modules.get(f"{__package__}.{name}")
            if loaded and Path(loaded.__file__).exists():
                importlib.reload(loaded)
        cfg = sys.modules[f"{__package__}.config"].load()
