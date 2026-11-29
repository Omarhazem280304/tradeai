"""Computer use (desktop observation + guarded input). OFF by default (config: computer_use.enabled).

Safety design
  * Not an order path. Orders go only through ExecutionService; nothing here can place, approve or size a trade,
    change limits, authorize a mode, or reset a kill switch.
  * Reading the screen is allowed when enabled. Input (click/type/key) additionally needs allow_input=true AND the
    active window title must match allowed_apps AND must not match blocked_titles (brokers, exchanges, wallets, banks,
    logins, payments - Expert Option included). Unknown window title => refuse (fail closed).
  * Hourly action cap, every action audited in `notes` (tag computer_use), kill switch halts all input.
Token economy: screen_read returns OCR text (a few hundred tokens), not an image; images are downscaled and kept on disk."""
from __future__ import annotations

import time
from pathlib import Path

MAX_TEXT = 1500
KEYS_OK = {"enter", "tab", "esc", "up", "down", "left", "right", "pageup", "pagedown", "home", "end", "backspace"}


class ComputerUse:
    def __init__(self, ctx, backend=None):
        self.c, self.cfg = ctx, ctx.settings.computer_use
        self.b = backend or _Backend()
        self._times: list[float] = []

    # ---- policy (pure, unit-tested) ---------------------------------------
    def check_input(self, title: str | None) -> str | None:
        """Return a refusal reason, or None if input is allowed."""
        if not self.cfg.allow_input:
            return "input disabled (computer_use.allow_input=false)"
        if self.c.risk.is_killed("live") or self.c.risk.is_killed("paper"):
            return "kill switch active"
        t = (title or "").strip().lower()
        if not t:
            return "active window unknown - refusing (fail closed)"
        if any(b.lower() in t for b in self.cfg.blocked_titles):
            return f"window '{title[:40]}' matches a blocked category (broker/exchange/wallet/bank/login)"
        if not any(a.lower() in t for a in self.cfg.allowed_apps):
            return f"window '{title[:40]}' is not in allowed_apps"
        now = time.time()
        self._times = [x for x in self._times if now - x < 3600]
        if len(self._times) >= self.cfg.max_actions_per_hour:
            return "hourly action cap reached"
        return None

    def _audit(self, what: str, outcome: str):
        self.c.db.add_note(f"{what} -> {outcome}"[:300], tags="computer_use")

    # ---- tools ------------------------------------------------------------
    def screen_read(self, region: list | None = None):
        title = self.b.active_title()
        text, path = self.b.capture(self.cfg.max_px, region, Path(self.c.settings.data_dir) / "screens")
        self._audit("screen_read", f"window='{(title or '?')[:40]}'")
        return {"window": title, "text": (text or "")[:MAX_TEXT], "image_path": str(path), "ocr": text is not None}

    def screen_act(self, action: str, x: int = 0, y: int = 0, text: str = "", key: str = ""):
        title = self.b.active_title()
        why = self.check_input(title)
        if why is None and action not in ("click", "type", "key"):
            why = "unknown action"
        if why is None and action == "key" and key.lower() not in KEYS_OK:
            why = f"key '{key}' not allowed (no shortcuts/modifiers)"
        if why is None and action == "type" and len(text) > 200:
            why = "text too long"
        if why:
            self._audit(f"screen_act:{action}", f"REFUSED: {why}")
            return {"ok": False, "refused": why}
        self._times.append(time.time())
        self.b.act(action, x, y, text, key.lower())
        self._audit(f"screen_act:{action}", f"ok window='{title[:40]}'" + (f" text_len={len(text)}" if text else ""))
        return {"ok": True}


def register_computer_tools(tb, ctx):
    cu = ComputerUse(ctx)
    I, S = {"type": "integer"}, {"type": "string"}
    tb.add("screen_read", "Read the visible screen as compact OCR text (cheap). Observation only.",
           {"region": {"type": "array", "items": I}}, [], cu.screen_read)
    tb.add("screen_act", "Click/type/press a plain key in an ALLOWED app window. Refused for brokers, exchanges, wallets, banks, logins. "
           "Cannot place trades; orders only go through the risk-gated execution path.",
           {"action": {"type": "string", "enum": ["click", "type", "key"]}, "x": I, "y": I, "text": S, "key": S}, ["action"], cu.screen_act)
    tb.RESEARCH += ["screen_read", "screen_act"]
    tb.computer = cu


class _Backend:
    """Lazy real backend (mss + Pillow, optional pytesseract/pyautogui/xdotool). Imports only when used."""

    def active_title(self):
        import shutil, subprocess
        try:
            if shutil.which("xdotool"):
                return subprocess.run(["xdotool", "getactivewindow", "getwindowname"], capture_output=True, text=True, timeout=3).stdout.strip() or None
            import pygetwindow as gw  # Windows/macOS
            w = gw.getActiveWindow()
            return w.title if w else None
        except Exception:
            return None

    def capture(self, max_px, region, outdir: Path):
        import mss
        from PIL import Image
        outdir.mkdir(parents=True, exist_ok=True)
        with mss.mss() as m:
            box = {"left": region[0], "top": region[1], "width": region[2], "height": region[3]} if region and len(region) == 4 else m.monitors[1]
            raw = m.grab(box)
            img = Image.frombytes("RGB", raw.size, raw.rgb)
        img.thumbnail((max_px, max_px))
        path = outdir / f"s{int(time.time())}.jpg"
        img.convert("L").save(path, quality=55)
        for old in sorted(outdir.glob("s*.jpg"))[:-20]:   # keep disk tiny
            old.unlink(missing_ok=True)
        try:
            import pytesseract
            return pytesseract.image_to_string(img.convert("L")).strip(), path
        except Exception:
            return None, path

    def act(self, action, x, y, text, key):
        import pyautogui
        pyautogui.FAILSAFE = True
        {"click": lambda: pyautogui.click(x, y), "type": lambda: pyautogui.write(text, interval=0.02), "key": lambda: pyautogui.press(key)}[action]()
