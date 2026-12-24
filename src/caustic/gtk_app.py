"""Caustic native GTK3 window: Blue tomography log | Black live console | Pink stochastic stream and Model Rack.

All model calls run on worker threads. Every widget update goes through GLib.idle_add.
Axiom: measurement != evidence != belief update != action
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
gi.require_version("Pango", "1.0")
gi.require_version("GdkPixbuf", "2.0")
from gi.repository import GLib, Gdk, GdkPixbuf, Gtk, Pango  # noqa: E402

import cairo  # noqa: E402

from zoe_mode.providers import DEMO_PRESETS, parse_model_spec  # noqa: E402
from zoe_mode.steer import BlackBoxSteerer  # noqa: E402

from . import CAUSTIC_VERSION  # noqa: E402
from .events import CausticSession, get_config_dir, list_sessions  # noqa: E402
from .gateway import CausticGatewayServer  # noqa: E402
from .models_hub import (  # noqa: E402
    discover_model_catalog,
    download_huggingface_model,
    download_ollama_model,
    search_huggingface_models,
)
from .optics_canvas import (  # noqa: E402
    CausticOpticsCanvas,
    HalbwachsAutomatonCanvas,
    derive_canvas_state,
)

BLUE_ACCENT = "#38bdf8"
BLUE_SEL = "#2d7a78"
PINK_ACCENT = "#f472b6"
PINK_SEL = "#be185d"

CSS = f"""
window, .caustic-root {{ background-color: #1e1e1e; color: #d8dee9; }}
.panel-blue {{ background-color: #252525; border-top: 2px solid {BLUE_ACCENT}; }}
.panel-pink {{ background-color: #252525; border-top: 2px solid {PINK_ACCENT}; }}
.panel-center {{ background-color: #050508; }}
.console, .console text {{ background-color: #050508; color: #e6e6e6; font-family: monospace; }}
.banner {{ background-color: #050508; color: {BLUE_ACCENT}; font-family: monospace; border: 1px solid #1f6f9f; padding: 6px; }}
.hud {{ background-color: #0b0b10; color: #94a3b8; font-family: monospace; font-size: 9pt; padding: 3px 6px; }}
.prompt-box {{ border: 1px solid #323232; }}
.side-title-blue {{ color: {BLUE_ACCENT}; font-weight: bold; }}
.side-title-pink {{ color: {PINK_ACCENT}; font-weight: bold; }}
.blue-tree:selected, .blue-tree row:selected {{ background-color: {BLUE_SEL}; color: #ffffff; }}
.pink-tree:selected, .pink-tree row:selected {{ background-color: {PINK_SEL}; color: #ffffff; }}
.logo-shuffle-btn {{ padding: 2px 10px; min-height: 0; min-width: 0; background-image: none; background-color: transparent; border: 1px solid transparent; }}
.logo-shuffle-btn:hover {{ background-color: #323232; border-color: #4B5563; }}
button.run-btn {{ background-image: none; background-color: {PINK_SEL}; color: #ffffff; }}
"""

PANEL_ORDERS: tuple[tuple[str, str, str], ...] = (
    ("blue", "black", "pink"),
    ("pink", "black", "blue"),
    ("blue", "pink", "black"),
    ("black", "blue", "pink"),
    ("pink", "blue", "black"),
    ("black", "pink", "blue"),
)
PANEL_BAR_HEX: dict[str, str] = {"blue": "#1D4ED8", "black": "#111827", "pink": "#EC4899"}
PANEL_LABEL = {"blue": "Blue", "black": "Black", "pink": "Pink"}


def _hex_rgb(h: str) -> tuple[float, float, float]:
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (1, 3, 5))  # type: ignore[return-value]


def render_gem_logo_pixbuf(order: tuple[str, str, str], size: int = 24) -> GdkPixbuf.Pixbuf:
    """Draw the three-bar GEM icon (geometry of icons/gem-icon.svg); bar i takes the colour of column order[i]."""
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, size, size)
    cr = cairo.Context(surf)
    k = size / 180.0
    cr.scale(k, k)
    for i, x in enumerate((20, 72, 124)):
        key = order[i]
        r = 8
        cr.new_path()
        cr.arc(x + 36 - r, 20 + r, r, -1.5708, 0)
        cr.arc(x + 36 - r, 160 - r, r, 0, 1.5708)
        cr.arc(x + r, 160 - r, r, 1.5708, 3.1416)
        cr.arc(x + r, 20 + r, r, 3.1416, 4.7124)
        cr.close_path()
        cr.set_source_rgb(*_hex_rgb(PANEL_BAR_HEX[key]))
        if key == "black":
            cr.fill_preserve()
            cr.set_source_rgb(*_hex_rgb("#4B5563"))
            cr.set_line_width(8)
            cr.stroke()
        else:
            cr.fill()
    return Gdk.pixbuf_get_from_surface(surf, 0, 0, size, size)


BLUE_ROW_PHASES = (
    "PROMPT_DISPATCHED", "PROPRIOCEPTION_FRAME", "SCOUT_START", "SCOUT_DISTRIBUTION", "ROUTER_DECISION",
    "HALBWACHS_STEP", "F9_WAKEUP_TRIGGERED", "TURN_SEALED", "RUN_CANCELLED", "RUN_ERROR",
)
PINK_ROW_PHASES = ("SCOUT_TOKEN", "BASELINE_TOKEN", "TARGET_TOKEN", "SCOUT_DISTRIBUTION", "PROPRIOCEPTION_FRAME")


def _prefs_path() -> Path:
    return get_config_dir() / "preferences.json"


def load_prefs() -> dict[str, Any]:
    try:
        return json.loads(_prefs_path().read_text(encoding="utf-8"))
    except Exception:
        return {"layout": "3col", "font_scale": 1.0}


def save_prefs(prefs: dict[str, Any]) -> None:
    p = _prefs_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(prefs, indent=2), encoding="utf-8")


def hscroll(widget: Gtk.Widget) -> Gtk.ScrolledWindow:
    """Wrap a control row so it scrolls sideways instead of forcing the window wider."""
    sw = Gtk.ScrolledWindow()
    sw.set_policy(Gtk.PolicyType.AUTOMATIC, Gtk.PolicyType.NEVER)
    sw.set_min_content_width(0)
    sw.set_propagate_natural_height(True)
    sw.set_shadow_type(Gtk.ShadowType.NONE)
    sw.add(widget)
    return sw


def _short(v: Any, n: int = 80) -> str:
    s = str(v)
    return s if len(s) <= n else s[: n - 3] + "..."


def blue_metrics(ev: dict[str, Any]) -> tuple[str, str, str]:
    """Return (model, metrics, status) columns for a Blue log row."""
    ph = ev.get("phase", "")
    if ph == "PROMPT_DISPATCHED":
        return _short(ev.get("target", ""), 24), f"mode={ev.get('mode')} scouts={len(ev.get('scouts') or [])}", "sent"
    if ph == "PROPRIOCEPTION_FRAME":
        return "kernel", "pre(state) " + ("present" if ev.get("pre_state") else "none"), "pre"
    if ph == "SCOUT_START":
        return _short(ev.get("spec", ""), 24), f"w={ev.get('competence_weight')}", "probing"
    if ph == "SCOUT_DISTRIBUTION":
        return _short(ev.get("spec", ""), 24), f"A_tau={ev.get('a_tau')} pick={ev.get('parsed_choice')}", "measured"
    if ph == "ROUTER_DECISION":
        return "router", f"A_tau={ev.get('a_tau')} VPIN={ev.get('vpin_toxicity_score')}", str(ev.get("trade_action"))
    if ph == "HALBWACHS_STEP":
        return "kernel", f"{ev.get('input_symbol')} -> {ev.get('output')}", str(ev.get("quotient_state"))
    if ph == "F9_WAKEUP_TRIGGERED":
        return "target", f"thoughts={ev.get('initial_thoughts_tokens')}", "wake-up"
    if ph == "TURN_SEALED":
        return "target", f"sha384={_short(ev.get('receipt_sha384'), 14)}", "sealed"
    return "", "", ""


def pink_columns(ev: dict[str, Any]) -> tuple[str, str, str]:
    """Return (source, signal, mass) columns for a Pink stream row."""
    ph = ev.get("phase", "")
    if ph in ("SCOUT_TOKEN", "BASELINE_TOKEN", "TARGET_TOKEN"):
        src = _short(ev.get("spec", ph.split("_")[0].lower()), 22)
        tl = ev.get("top_logprobs")
        mass = f"top_k={len(tl)}" if tl else _short(repr(ev.get("delta", "")), 40)
        return src, ph.replace("_", " ").lower(), mass
    if ph == "SCOUT_DISTRIBUTION":
        sp = ev.get("simplex") or {}
        top = sorted(sp.items(), key=lambda kv: -float(kv[1]))[:3]
        return _short(ev.get("spec", ""), 22), "distribution", " ".join(f"{k}:{float(v):.2f}" for k, v in top) or "n/a"
    if ph == "PROPRIOCEPTION_FRAME":
        return "kernel", "proprioception", _short(ev.get("banner") or "no prior sealed turn", 60)
    return "", ph.lower(), ""


class CausticWindow(Gtk.Window):
    """Three-column Caustic workbench. `self.left_blue`, `self.center_console`, `self.right_pink` are the panes."""

    def __init__(self, session: CausticSession | None = None, *, demo_delay_s: float = 0.015) -> None:
        super().__init__(title="GEM: Graphics Environment Manager")
        self.set_default_size(1440, 860)
        self.set_size_request(720, 460)
        self.session = session or CausticSession()
        self.steerer = BlackBoxSteerer({"demo_chunk_delay_s": demo_delay_s})
        self.prefs = load_prefs()
        self.events: list[dict[str, Any]] = []
        self.cancel_event = threading.Event()
        self.run_thread: threading.Thread | None = None
        self.gateway: CausticGatewayServer | None = None
        self.sealed_count = 0
        self.turn_done = threading.Event()
        self.target_spec = "demo/gemini-3.5-flash-lite"
        self.scouts: list[str] = ["demo/gemma4:e4b", "demo/qwen3-coder:30b", "demo/gpt-oss:20b"]
        self._stream_key: str | None = None
        self._seq_tags: dict[int, Gtk.TextTag] = {}
        self._syncing = False
        self._dl_cancel = threading.Event()
        self._font_scale = float(self.prefs.get("font_scale", 1.0))

        prov = Gtk.CssProvider()
        prov.load_from_data(CSS.encode("utf-8"))
        Gtk.StyleContext.add_provider_for_screen(Gdk.Screen.get_default(), prov, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)
        self._scale_provider = Gtk.CssProvider()
        Gtk.StyleContext.add_provider_for_screen(Gdk.Screen.get_default(), self._scale_provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION + 1)
        self.get_style_context().add_class("caustic-root")

        self._build_header()
        outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        self.add(outer)
        self.pane_a = Gtk.Paned(orientation=Gtk.Orientation.HORIZONTAL, wide_handle=True)
        self.pane_b = Gtk.Paned(orientation=Gtk.Orientation.HORIZONTAL, wide_handle=True)
        outer.pack_start(self.pane_a, True, True, 0)
        self.left_blue = self._build_left()
        self.center_console = self._build_center()
        self.right_pink = self._build_right()
        self.pane_a.pack1(self.left_blue, True, True)
        self.pane_a.pack2(self.pane_b, True, True)
        self.pane_b.pack1(self.center_console, True, True)
        self.pane_b.pack2(self.right_pink, True, True)
        self.pane_a.set_position(450)
        self.pane_b.set_position(520)
        self._apply_layout(self.prefs.get("layout", "3col"))
        self.apply_panel_order(self.prefs.get("panel_order") or PANEL_ORDERS[0])
        self.connect("key-press-event", self._on_key)
        self.connect("destroy", self._on_destroy)
        self._update_banner()
        self._apply_font_scale(self._font_scale)
        GLib.idle_add(self.refresh_model_rack)

    # ------------------------------------------------------------------ header
    def _build_header(self) -> None:
        hb = Gtk.HeaderBar(show_close_button=True)
        hb.set_size_request(-1, 36)
        self.header = hb
        self.panel_order: tuple[str, str, str] = PANEL_ORDERS[0]
        self.logo_image = Gtk.Image.new_from_pixbuf(render_gem_logo_pixbuf(self.panel_order, 24))
        self.logo_shuffle_btn = Gtk.Button()
        self.logo_shuffle_btn.set_relief(Gtk.ReliefStyle.NONE)
        self.logo_shuffle_btn.add(self.logo_image)
        self.logo_shuffle_btn.get_style_context().add_class("logo-shuffle-btn")
        self.logo_shuffle_btn.set_tooltip_text("Shuffle column layout (current: Blue | Black | Pink)")
        self.logo_shuffle_btn.connect("clicked", lambda *_: self.shuffle_panel_order(persist=True))
        hb.set_custom_title(self.logo_shuffle_btn)
        icon_pb = render_gem_logo_pixbuf(PANEL_ORDERS[0], 64)
        Gtk.Window.set_default_icon(icon_pb)
        self.set_icon(icon_pb)
        self.set_titlebar(hb)
        self.set_title("GEM: Graphics Environment Manager")
        new_btn = Gtk.Button(label="+ New Session")
        new_btn.connect("clicked", lambda *_: self.new_session())
        hb.pack_start(new_btn)
        mb = Gtk.MenuButton(label="Layout")
        menu = Gtk.Menu()
        for label, key in (("3-Column Symmetric (default)", "3col"), ("2-Column Blue / Pink", "2col")):
            it = Gtk.MenuItem(label=label)
            it.connect("activate", lambda _i, k=key: self._apply_layout(k, persist=True))
            menu.append(it)
        reset = Gtk.MenuItem(label="Reset Order (Blue | Black | Pink)")
        reset.connect("activate", lambda *_: self.apply_panel_order(PANEL_ORDERS[0], persist=True))
        menu.append(reset)
        menu.show_all()
        mb.set_popup(menu)
        hb.pack_start(mb)
        self.scale_down_btn = Gtk.Button(label="A-")
        self.scale_down_btn.set_tooltip_text("Smaller interface (Ctrl+-)")
        self.scale_down_btn.connect("clicked", lambda *_: self._apply_font_scale(self._font_scale - 0.1, persist=True))
        self.scale_up_btn = Gtk.Button(label="A+")
        self.scale_up_btn.set_tooltip_text("Larger interface (Ctrl++)")
        self.scale_up_btn.connect("clicked", lambda *_: self._apply_font_scale(self._font_scale + 0.1, persist=True))
        hb.pack_start(self.scale_down_btn)
        hb.pack_start(self.scale_up_btn)

    def apply_panel_order(self, order: Any, persist: bool = False) -> tuple[str, str, str]:
        """Repack the three columns in `order` (left, middle, right). Widgets are moved, never rebuilt."""
        want = tuple(order) if order else PANEL_ORDERS[0]
        if want not in PANEL_ORDERS:
            want = PANEL_ORDERS[0]
        panels = {"blue": self.left_blue, "black": self.center_console, "pink": self.right_pink}
        for w in panels.values():
            parent = w.get_parent()
            if parent is not None:
                parent.remove(w)
        if self.pane_b.get_parent() is None:
            self.pane_a.pack2(self.pane_b, True, True)
        self.pane_a.pack1(panels[want[0]], True, True)
        self.pane_b.pack1(panels[want[1]], True, True)
        self.pane_b.pack2(panels[want[2]], True, True)
        if self.prefs.get("layout") == "2col":
            self.prefs["layout"] = "3col"
        for w in panels.values():
            w.set_no_show_all(False)
            w.show_all()
        self.chart_box.set_visible(self.chart_toggle.get_active())
        self.chart_mode.set_visible(self.chart_toggle.get_active())
        self._sync_chart_visibility() if self.chart_toggle.get_active() else None
        alloc = self.get_allocated_width()
        total = alloc if alloc > 1000 else 1440
        self.pane_a.set_position(int(total * 0.31))
        self.pane_b.set_position(int(total * 0.35))
        self.panel_order = want
        self.logo_image.set_from_pixbuf(render_gem_logo_pixbuf(want, 24))
        self.logo_shuffle_btn.set_tooltip_text("Shuffle column layout (current: " + " | ".join(PANEL_LABEL[k] for k in want) + ")")
        if persist:
            self.prefs["panel_order"] = list(want)
            save_prefs(self.prefs)
        return want

    def shuffle_panel_order(self, persist: bool = False) -> tuple[str, str, str]:
        i = PANEL_ORDERS.index(self.panel_order) if self.panel_order in PANEL_ORDERS else 0
        return self.apply_panel_order(PANEL_ORDERS[(i + 1) % len(PANEL_ORDERS)], persist=persist)

    def _apply_layout(self, key: str, persist: bool = False) -> None:
        self.prefs["layout"] = key
        if key == "2col":
            self.center_console.hide()
            self.center_console.set_no_show_all(True)
        else:
            self.center_console.set_no_show_all(False)
            self.center_console.show_all()
        if persist:
            save_prefs(self.prefs)

    # -------------------------------------------------------------------- left
    def _build_left(self) -> Gtk.Box:
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        box.get_style_context().add_class("panel-blue")
        box.set_border_width(6)
        title = Gtk.Label(label="BLUE  |  external tomography (deterministic log)", xalign=0)
        title.set_ellipsize(Pango.EllipsizeMode.END)
        title.get_style_context().add_class("side-title-blue")
        box.pack_start(title, False, False, 0)
        row = Gtk.Box(spacing=6)
        self.blue_search = Gtk.SearchEntry(placeholder_text="Search Blue log")
        self.blue_search.set_width_chars(8)
        self.blue_search.connect("search-changed", lambda *_: self.blue_filter.refilter())
        row.pack_start(self.blue_search, True, True, 0)
        self.blue_phase = Gtk.ComboBoxText()
        for p in ("All Phases", "Scout", "Router", "Halbwachs", "Proprioception", "Target", "Sealed"):
            self.blue_phase.append_text(p)
        self.blue_phase.set_active(0)
        self.blue_phase.connect("changed", lambda *_: self.blue_filter.refilter())
        row.pack_start(self.blue_phase, False, False, 0)
        clear = Gtk.Button(label="Clear")
        clear.connect("clicked", lambda *_: self.clear_views())
        row.pack_start(clear, False, False, 0)
        box.pack_start(hscroll(row), False, False, 0)

        nav = Gtk.Box(spacing=6)
        self.session_label = Gtk.Label(label=f"session/{self.session.session_id}", xalign=0)
        self.session_label.set_ellipsize(Pango.EllipsizeMode.END)
        nav.pack_start(self.session_label, True, True, 0)
        self.chart_toggle = Gtk.ToggleButton(label="Chart")
        self.chart_toggle.connect("toggled", self._on_chart_toggled)
        self.chart_mode = Gtk.ComboBoxText()
        for p in ("Optics", "Halbwachs", "Both"):
            self.chart_mode.append_text(p)
        self.chart_mode.set_active(2)
        self.chart_mode.connect("changed", lambda *_: self._sync_chart_visibility())
        self.chart_mode.set_no_show_all(True)
        nav.pack_end(self.chart_toggle, False, False, 0)
        nav.pack_end(self.chart_mode, False, False, 0)
        box.pack_start(hscroll(nav), False, False, 0)

        self.left_vpaned = Gtk.Paned(orientation=Gtk.Orientation.VERTICAL, wide_handle=True)
        box.pack_start(self.left_vpaned, True, True, 0)
        self.chart_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        self.optics = CausticOpticsCanvas()
        self.automaton = HalbwachsAutomatonCanvas()
        self.chart_box.pack_start(self.optics, True, True, 0)
        self.chart_box.pack_start(self.automaton, True, True, 0)
        self.chart_box.set_no_show_all(True)
        self.left_vpaned.pack1(self.chart_box, True, True)

        # seq, phase, model, metrics, status, star, event_json
        self.blue_store = Gtk.ListStore(int, str, str, str, str, bool, str)
        self.blue_filter = self.blue_store.filter_new()
        self.blue_filter.set_visible_func(self._blue_visible)
        self.blue_tree = Gtk.TreeView(model=self.blue_filter)
        self.blue_tree.get_style_context().add_class("blue-tree")
        for i, name in enumerate(("#", "Phase", "Model", "Metrics", "Status")):
            col = Gtk.TreeViewColumn(name, Gtk.CellRendererText(), text=i)
            col.set_resizable(True)
            self.blue_tree.append_column(col)
        star_r = Gtk.CellRendererToggle()
        self.blue_tree.append_column(Gtk.TreeViewColumn("*", star_r, active=5))
        self.blue_tree.get_selection().connect("changed", self._on_blue_selected)
        sc = Gtk.ScrolledWindow()
        sc.set_min_content_width(0)
        sc.add(self.blue_tree)
        self.blue_scroll = sc
        self.left_vpaned.pack2(sc, True, True)

        exp = Gtk.Expander(label="Event details")
        self.blue_detail = Gtk.TextView(editable=False, wrap_mode=Gtk.WrapMode.WORD_CHAR)
        dsc = Gtk.ScrolledWindow()
        dsc.set_min_content_height(110)
        dsc.add(self.blue_detail)
        exp.add(dsc)
        box.pack_start(exp, False, False, 0)

        acts = Gtk.Box(spacing=6)
        for label, cb in (("Star", self._star_selected), ("Flag", self._noop), ("Mark Verified", self._noop)):
            b = Gtk.Button(label=label)
            b.connect("clicked", lambda *_a, cb=cb: cb())
            acts.pack_start(b, False, False, 0)
        self.follow_live = Gtk.ToggleButton(label="Follow Live")
        self.follow_live.set_active(True)
        acts.pack_start(self.follow_live, False, False, 0)
        box.pack_start(hscroll(acts), False, False, 0)
        self.blue_footer = Gtk.Label(label="0 events", xalign=0)
        self.blue_footer.set_ellipsize(Pango.EllipsizeMode.END)
        box.pack_start(self.blue_footer, False, False, 0)
        return box

    def _noop(self) -> None:
        return

    def _on_chart_toggled(self, btn: Gtk.ToggleButton) -> None:
        on = btn.get_active()
        self.chart_mode.set_visible(on)
        self.chart_box.set_visible(on)
        if on:
            self.chart_box.set_no_show_all(False)
            self.chart_box.show_all()
            self._sync_chart_visibility()
            self.left_vpaned.set_position(430)

    def _sync_chart_visibility(self) -> None:
        mode = self.chart_mode.get_active_text() or "Both"
        self.optics.set_visible(mode in ("Optics", "Both"))
        self.automaton.set_visible(mode in ("Halbwachs", "Both"))

    def _blue_visible(self, model: Gtk.TreeModel, it: Gtk.TreeIter, _data: Any) -> bool:
        phase = model[it][1]
        want = (self.blue_phase.get_active_text() or "All Phases") if hasattr(self, "blue_phase") else "All Phases"
        mp = {"Scout": "SCOUT", "Router": "ROUTER", "Halbwachs": "HALBWACHS", "Proprioception": "PROPRIO", "Target": "F9", "Sealed": "TURN_SEALED"}
        if want != "All Phases" and not phase.startswith(mp.get(want, want.upper())):
            return False
        q = (self.blue_search.get_text() or "").lower() if hasattr(self, "blue_search") else ""
        return not q or q in (phase + " " + model[it][2] + " " + model[it][3] + " " + model[it][4]).lower()

    # ------------------------------------------------------------------ center
    def _build_center(self) -> Gtk.Box:
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        box.get_style_context().add_class("panel-center")
        box.set_border_width(6)
        self.banner = Gtk.Label(xalign=0)
        self.banner.set_line_wrap(True)
        self.banner.set_max_width_chars(20)
        self.banner.get_style_context().add_class("banner")
        box.pack_start(self.banner, False, False, 0)

        self.console = Gtk.TextView(editable=False, wrap_mode=Gtk.WrapMode.WORD_CHAR, cursor_visible=False)
        self.console.get_style_context().add_class("console")
        buf = self.console.get_buffer()
        tags = {
            "scout": dict(foreground=PINK_ACCENT, weight=Pango.Weight.BOLD),
            "scout_text": dict(foreground="#9ca3af"),
            "think": dict(foreground="#6b7280", style=Pango.Style.ITALIC),
            "proprio": dict(foreground=BLUE_ACCENT),
            "route": dict(foreground="#fbbf24", weight=Pango.Weight.BOLD),
            "hal": dict(foreground="#a78bfa"),
            "base": dict(foreground="#fca5a5", weight=Pango.Weight.BOLD),
            "target": dict(foreground="#86efac", weight=Pango.Weight.BOLD),
            "final": dict(foreground="#ffffff"),
            "sealed": dict(foreground=BLUE_ACCENT, weight=Pango.Weight.BOLD),
            "err": dict(foreground="#f87171"),
            "user": dict(foreground="#e5e7eb", weight=Pango.Weight.BOLD),
        }
        for name, props in tags.items():
            buf.create_tag(name, **props)
        sc = Gtk.ScrolledWindow()
        sc.add(self.console)
        self.console_scroll = sc
        box.pack_start(sc, True, True, 0)

        pf = Gtk.Frame()
        pf.get_style_context().add_class("prompt-box")
        self.prompt = Gtk.TextView(wrap_mode=Gtk.WrapMode.WORD_CHAR)
        self.prompt.get_style_context().add_class("console")
        self.prompt.set_size_request(-1, 70)
        self.prompt.connect("key-press-event", self._on_prompt_key)
        pf.add(self.prompt)
        prow = Gtk.Box(spacing=6)
        prow.pack_start(pf, True, True, 0)
        box.pack_start(prow, False, False, 0)

        ctl = Gtk.Box(spacing=6)
        self.preset_combo = Gtk.ComboBoxText()
        self.preset_combo.append_text("Preset...")
        for p in DEMO_PRESETS:
            self.preset_combo.append_text(p["title"][:44])
        self.preset_combo.set_active(0)
        self.preset_combo.connect("changed", self._on_preset)
        ctl.pack_start(self.preset_combo, True, True, 0)
        self.mode_combo = Gtk.ComboBoxText()
        for m in ("auto", "mcq", "code", "freeform"):
            self.mode_combo.append_text(m)
        self.mode_combo.set_active(0)
        ctl.pack_start(self.mode_combo, False, False, 0)
        self.chk_base = Gtk.CheckButton(label="Baseline")
        self.chk_base.set_active(True)
        self.chk_f9 = Gtk.CheckButton(label="F9 Guard")
        self.chk_f9.set_active(True)
        self.chk_pro = Gtk.CheckButton(label="Proprioception (pre)")
        for c in (self.chk_base, self.chk_f9, self.chk_pro):
            ctl.pack_start(c, False, False, 0)
        self.run_btn = Gtk.Button(label="Run")
        self.run_btn.get_style_context().add_class("run-btn")
        self.run_btn.connect("clicked", lambda *_: self.run_turn())
        self.cancel_btn = Gtk.Button(label="Cancel")
        self.cancel_btn.connect("clicked", lambda *_: self.cancel_turn())
        rbox = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        rbox.pack_start(self.run_btn, True, True, 0)
        rbox.pack_start(self.cancel_btn, True, True, 0)
        prow.pack_start(rbox, False, False, 0)
        box.pack_start(hscroll(ctl), False, False, 0)

        self.hud = Gtk.Label(xalign=0)
        self.hud.get_style_context().add_class("hud")
        self.hud.set_ellipsize(Pango.EllipsizeMode.END)
        self.hud.set_max_width_chars(10)
        box.pack_start(self.hud, False, False, 0)
        self._set_hud()
        return box

    def _on_prompt_key(self, _w: Gtk.Widget, ev: Gdk.EventKey) -> bool:
        if ev.keyval in (Gdk.KEY_Return, Gdk.KEY_KP_Enter) and not (ev.state & Gdk.ModifierType.SHIFT_MASK):
            self.run_turn()
            return True
        return False

    def _on_preset(self, combo: Gtk.ComboBoxText) -> None:
        i = combo.get_active() - 1
        if 0 <= i < len(DEMO_PRESETS):
            p = DEMO_PRESETS[i]
            self.prompt.get_buffer().set_text(p["prompt"])
            self.target_spec = p["target"]
            self.mode_combo.set_active_id(None)
            self.mode_combo.set_active(0)
            self._update_banner()

    def _update_banner(self) -> None:
        self.banner.set_text(
            f"GEM (Graphics Environment Manager) v{CAUSTIC_VERSION}\n"
            f"target : {self.target_spec}\n"
            f"scouts : {', '.join(self.scouts) or '(auto)'}\n"
            f"session: {self.session.session_dir}\n"
            f"axiom  : measurement != evidence != belief update != action"
        )

    def _set_hud(self, **kv: Any) -> None:
        d = getattr(self, "_hud", {"A_tau": "n/a", "Phi_4": "n/a", "VPIN": "n/a", "thoughts": "n/a", "ms": "n/a", "pre": "off"})
        d.update(kv)
        self._hud = d
        self.hud.set_text(
            f"{self.target_spec} | A_tau={d['A_tau']} Phi_4={d['Phi_4']} VPIN={d['VPIN']} | thinking={d['thoughts']} | {d['ms']} ms | proprioception={d['pre']}"
        )

    def _con(self, text: str, tag: str | None = None) -> None:
        buf = self.console.get_buffer()
        end = buf.get_end_iter()
        if tag:
            buf.insert_with_tags_by_name(end, text, tag)
        else:
            buf.insert(end, text)
        mark = buf.create_mark(None, buf.get_end_iter(), False)
        self.console.scroll_to_mark(mark, 0.0, True, 0.0, 1.0)

    def _con_seq(self, seq: int) -> None:
        buf = self.console.get_buffer()
        tag = self._seq_tags.get(seq)
        if tag is None:
            tag = buf.create_tag(f"seq{seq}", foreground=BLUE_ACCENT, underline=Pango.Underline.SINGLE)
            tag.connect("event", lambda _t, _w, e, _i, s=seq: self._on_seq_click(s, e))
            self._seq_tags[seq] = tag
        buf.insert_with_tags(buf.get_end_iter(), f" [#{seq}]", tag)

    def _on_seq_click(self, seq: int, event: Gdk.Event) -> bool:
        if event.type == Gdk.EventType.BUTTON_PRESS:
            self.select_seq(seq)
            return True
        return False

    # ------------------------------------------------------------------- right
    def _build_right(self) -> Gtk.Box:
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        box.get_style_context().add_class("panel-pink")
        box.set_border_width(6)
        title = Gtk.Label(label="PINK  |  stochastic stream and Model Rack", xalign=0)
        title.set_ellipsize(Pango.EllipsizeMode.END)
        title.get_style_context().add_class("side-title-pink")
        box.pack_start(title, False, False, 0)
        self.right_stack = Gtk.Stack()
        sw = Gtk.StackSwitcher(stack=self.right_stack)
        box.pack_start(sw, False, False, 0)
        box.pack_start(self.right_stack, True, True, 0)

        # page 1: pink stream
        p1 = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        row = Gtk.Box(spacing=6)
        self.pink_search = Gtk.SearchEntry(placeholder_text="Search Pink stream")
        self.pink_search.set_width_chars(8)
        self.pink_search.connect("search-changed", lambda *_: self.pink_filter.refilter())
        row.pack_start(self.pink_search, True, True, 0)
        self.pink_signal = Gtk.ComboBoxText()
        for s in ("All Pink", "Scout Tokens", "Logprobs", "Proprioception", "Target Tokens"):
            self.pink_signal.append_text(s)
        self.pink_signal.set_active(0)
        self.pink_signal.connect("changed", lambda *_: self.pink_filter.refilter())
        row.pack_start(self.pink_signal, False, False, 0)
        self.pink_follow = Gtk.ToggleButton(label="Auto-follow")
        self.pink_follow.set_active(True)
        row.pack_start(self.pink_follow, False, False, 0)
        p1.pack_start(hscroll(row), False, False, 0)
        # seq, source, signal, mass, event_json
        self.pink_store = Gtk.ListStore(int, str, str, str, str)
        self.pink_filter = self.pink_store.filter_new()
        self.pink_filter.set_visible_func(self._pink_visible)
        self.pink_tree = Gtk.TreeView(model=self.pink_filter)
        self.pink_tree.get_style_context().add_class("pink-tree")
        for i, name in enumerate(("#", "Source", "Signal", "Distribution / Mass")):
            col = Gtk.TreeViewColumn(name, Gtk.CellRendererText(), text=i)
            col.set_resizable(True)
            self.pink_tree.append_column(col)
        self.pink_tree.get_selection().connect("changed", self._on_pink_selected)
        psc = Gtk.ScrolledWindow()
        psc.set_min_content_width(0)
        psc.add(self.pink_tree)
        self.pink_scroll = psc
        p1.pack_start(psc, True, True, 0)
        pexp = Gtk.Expander(label="Pink / proprioception details")
        self.pink_detail = Gtk.TextView(editable=False, wrap_mode=Gtk.WrapMode.WORD_CHAR)
        pdsc = Gtk.ScrolledWindow()
        pdsc.set_min_content_height(110)
        pdsc.add(self.pink_detail)
        pexp.add(pdsc)
        p1.pack_start(pexp, False, False, 0)
        acts = Gtk.Box(spacing=6)
        b_copy = Gtk.Button(label="Copy Proprioception")
        b_copy.connect("clicked", lambda *_: self._copy_proprio())
        b_lock = Gtk.ToggleButton(label="Lock Frame")
        self.pink_lock = b_lock
        b_clear = Gtk.Button(label="Clear")
        b_clear.connect("clicked", lambda *_: self.clear_views())
        for b in (b_copy, b_lock, b_clear):
            acts.pack_start(b, False, False, 0)
        p1.pack_start(hscroll(acts), False, False, 0)
        self.pink_footer = Gtk.Label(label="0 pink rows", xalign=0)
        self.pink_footer.set_ellipsize(Pango.EllipsizeMode.END)
        p1.pack_start(self.pink_footer, False, False, 0)
        self.right_stack.add_titled(p1, "stream", "Pink Stream")

        # page 2: model rack
        p2 = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        row2 = Gtk.Box(spacing=6)
        self.rack_search = Gtk.SearchEntry(placeholder_text="Filter, or query for Hugging Face")
        self.rack_search.set_width_chars(8)
        self.rack_search.connect("search-changed", lambda *_: self.rack_filter.refilter())
        row2.pack_start(self.rack_search, True, True, 0)
        b_hf = Gtk.Button(label="Search HF")
        b_hf.connect("clicked", lambda *_: self.search_hf())
        row2.pack_start(b_hf, False, False, 0)
        self.rack_source = Gtk.ComboBoxText()
        for s in ("All", "Local Ollama", "Cloud API", "Curated", "Hugging Face", "Offline Replay", "Local GGUF"):
            self.rack_source.append_text(s)
        self.rack_source.set_active(0)
        self.rack_source.connect("changed", lambda *_: self.rack_filter.refilter())
        row2.pack_start(self.rack_source, False, False, 0)
        p2.pack_start(hscroll(row2), False, False, 0)
        # spec, name, family, ram_fit, status, source, approx_gb
        self.rack_store = Gtk.ListStore(str, str, str, str, str, str, str)
        self.rack_filter = self.rack_store.filter_new()
        self.rack_filter.set_visible_func(self._rack_visible)
        self.rack_tree = Gtk.TreeView(model=self.rack_filter)
        self.rack_tree.get_style_context().add_class("pink-tree")
        for i, name in ((1, "Model"), (2, "Family"), (3, "RAM Fit"), (4, "Role / Status"), (5, "Source")):
            col = Gtk.TreeViewColumn(name, Gtk.CellRendererText(), text=i)
            col.set_resizable(True)
            self.rack_tree.append_column(col)
        rsc = Gtk.ScrolledWindow()
        rsc.set_min_content_width(0)
        rsc.add(self.rack_tree)
        p2.pack_start(rsc, True, True, 0)
        self.rack_progress = Gtk.ProgressBar(show_text=True)
        p2.pack_start(self.rack_progress, False, False, 0)
        rb = Gtk.Box(spacing=6)
        for label, cb in (("Set Target", self.rack_set_target), ("Toggle Scout", self.rack_toggle_scout), ("Download / Pull", self.rack_download), ("Cancel", self.rack_cancel), ("Quick Probe", self.rack_probe)):
            b = Gtk.Button(label=label)
            b.connect("clicked", lambda *_a, cb=cb: cb())
            rb.pack_start(b, False, False, 0)
        p2.pack_start(hscroll(rb), False, False, 0)
        self.right_stack.add_titled(p2, "rack", "Model Rack")

        # page 3: gateway and replay
        p3 = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        self.gw_btn = Gtk.Button(label="Start gateway (127.0.0.1:8790)")
        self.gw_btn.connect("clicked", lambda *_: self.toggle_gateway())
        p3.pack_start(self.gw_btn, False, False, 0)
        self.gw_snippet = Gtk.TextView(editable=False, wrap_mode=Gtk.WrapMode.WORD_CHAR)
        self.gw_snippet.get_buffer().set_text(
            "from openai import OpenAI\nc = OpenAI(base_url='http://127.0.0.1:8790/v1', api_key='x')\n"
            "c.chat.completions.create(model='gem-steer', messages=[{'role':'user','content':'...'}], stream=True)\n\n"
            "curl -s http://127.0.0.1:8790/health"
        )
        p3.pack_start(self.gw_snippet, False, False, 0)
        self.sess_store = Gtk.ListStore(str, str, int)
        self.sess_tree = Gtk.TreeView(model=self.sess_store)
        for i, name in enumerate(("Session", "Path", "Events")):
            self.sess_tree.append_column(Gtk.TreeViewColumn(name, Gtk.CellRendererText(), text=i))
        ssc = Gtk.ScrolledWindow()
        ssc.add(self.sess_tree)
        p3.pack_start(ssc, True, True, 0)
        rr = Gtk.Box(spacing=6)
        b_ref = Gtk.Button(label="Refresh Sessions")
        b_ref.connect("clicked", lambda *_: self.refresh_sessions())
        b_rep = Gtk.Button(label="Load & Replay")
        b_rep.connect("clicked", lambda *_: self.replay_selected())
        rr.pack_start(b_ref, False, False, 0)
        rr.pack_start(b_rep, False, False, 0)
        p3.pack_start(hscroll(rr), False, False, 0)
        self.right_stack.add_titled(p3, "gateway", "Gateway & Replay")
        self.refresh_sessions()
        return box

    def _pink_visible(self, model: Gtk.TreeModel, it: Gtk.TreeIter, _data: Any) -> bool:
        sig = model[it][2]
        want = self.pink_signal.get_active_text() if hasattr(self, "pink_signal") else "All Pink"
        if want == "Scout Tokens" and sig != "scout token":
            return False
        if want == "Target Tokens" and sig not in ("target token", "baseline token"):
            return False
        if want == "Logprobs" and "top_k" not in model[it][3] and sig != "distribution":
            return False
        if want == "Proprioception" and sig != "proprioception":
            return False
        q = (self.pink_search.get_text() or "").lower() if hasattr(self, "pink_search") else ""
        return not q or q in (model[it][1] + " " + sig + " " + model[it][3]).lower()

    def _rack_visible(self, model: Gtk.TreeModel, it: Gtk.TreeIter, _data: Any) -> bool:
        want = self.rack_source.get_active_text() if hasattr(self, "rack_source") else "All"
        if want not in (None, "All") and model[it][5] != want:
            return False
        q = (self.rack_search.get_text() or "").lower() if hasattr(self, "rack_search") else ""
        return not q or q in (model[it][1] + " " + model[it][2]).lower()

    # ------------------------------------------------------------- event intake
    def ingest(self, ev: dict[str, Any], *, live: bool = True) -> bool:
        """Main-thread sink for one stored event. Returns False so GLib.idle_add does not repeat it."""
        self.events.append(ev)
        ph = ev.get("phase", "")
        seq = int(ev.get("seq", len(self.events)))
        if ph in BLUE_ROW_PHASES:
            model, metrics, status = blue_metrics(ev)
            self.blue_store.append([seq, ph, model, metrics, status, False, json.dumps(ev, indent=2, default=str)])
        if ph in PINK_ROW_PHASES:
            src, sig, mass = pink_columns(ev)
            self.pink_store.append([seq, src, sig, mass, json.dumps(ev, indent=2, default=str)])
        self._console_event(ev, seq)
        ok, n = self.session.verify_chain() if ph == "TURN_SEALED" else (True, len(self.events))
        self.blue_footer.set_text(f"{len(self.events)} events | {len(self.blue_store)} logged | {self.derived_state()['halbwachs']} | SHA-384 chain {'OK' if ok else 'BROKEN'}")
        self.pink_footer.set_text(f"{len(self.pink_store)} pink rows")
        if live and not (self.pink_lock.get_active() if hasattr(self, "pink_lock") else False):
            self._refresh_canvases(self.events)
        if live and self.follow_live.get_active():
            self._scroll_end(self.blue_scroll)
        if live and self.pink_follow.get_active():
            self._scroll_end(self.pink_scroll)
        if ph == "TURN_SEALED":
            self.sealed_count += 1
            self.turn_done.set()
            self.run_btn.set_sensitive(True)
        if ph in ("RUN_CANCELLED", "RUN_ERROR"):
            self.turn_done.set()
            self.run_btn.set_sensitive(True)
        return False

    def derived_state(self) -> dict[str, Any]:
        return derive_canvas_state(self.events)

    def _scroll_end(self, sc: Gtk.ScrolledWindow) -> None:
        adj = sc.get_vadjustment()
        adj.set_value(adj.get_upper() - adj.get_page_size())

    def _refresh_canvases(self, events: list[dict[str, Any]]) -> None:
        st = derive_canvas_state(events)
        self.optics.set_state(st)
        self.automaton.set_state(st)

    def _console_event(self, ev: dict[str, Any], seq: int) -> None:
        ph = ev.get("phase", "")
        if ph == "PROMPT_DISPATCHED":
            self._stream_key = None
            self._con(f"\n> {ev.get('prompt_preview', '')}\n", "user")
        elif ph == "PROPRIOCEPTION_FRAME":
            self._con((ev.get("banner") or "[proprioception: no prior sealed turn]") + "\n", "proprio")
            self._set_hud(pre="on")
        elif ph == "SCOUT_START":
            self._stream_key = "scout:" + str(ev.get("spec"))
            self._con(f"\n[scout] {ev.get('spec')}  w={ev.get('competence_weight')}\n", "scout")
        elif ph == "SCOUT_TOKEN":
            if ev.get("thinking_delta"):
                self._con(ev["thinking_delta"], "think")
            if ev.get("delta"):
                self._con(ev["delta"], "scout_text")
        elif ph == "SCOUT_DISTRIBUTION":
            self._con(f"\n  -> A_tau={ev.get('a_tau')} pick={ev.get('parsed_choice')}", "scout_text")
            self._con_seq(seq)
            self._con("\n")
        elif ph == "ROUTER_DECISION":
            self._con(f"\n[router] {ev.get('trade_action')}  VPIN={ev.get('vpin_toxicity_score')}  A_tau={ev.get('a_tau')}  {ev.get('router_cpu_ms')} ms", "route")
            self._con_seq(seq)
            self._con("\n")
            self._set_hud(A_tau=ev.get("a_tau"), Phi_4=ev.get("phi4"), VPIN=ev.get("vpin_toxicity_score"))
        elif ph == "HALBWACHS_STEP":
            self._con(f"[halbwachs] {ev.get('input_symbol')}? / {ev.get('output')}! -> {ev.get('quotient_state')}  observers {ev.get('observers_passed')}/{ev.get('observers_total')}", "hal")
            self._con_seq(seq)
            self._con("\n")
        elif ph == "BASELINE_TOKEN":
            if self._stream_key != "baseline":
                self._stream_key = "baseline"
                self._con("\nbaseline (unsteered): ", "base")
            self._con(ev.get("delta", ""), "final")
        elif ph == "F9_WAKEUP_TRIGGERED":
            self._stream_key = None
            self._con(f"\n[F9] zero-thinking dropout (thoughts={ev.get('initial_thoughts_tokens')}); waking deliberation", "route")
            self._con_seq(seq)
            self._con("\n")
        elif ph == "TARGET_TOKEN":
            key = "target:wake" if ev.get("wakeup") else "target"
            if self._stream_key != key:
                self._stream_key = key
                self._con("\nsteered target: ", "target")
            if ev.get("thinking_delta"):
                self._con(ev["thinking_delta"], "think")
            self._con(ev.get("delta", ""), "final")
        elif ph == "TURN_SEALED":
            self._stream_key = None
            self._con(f"\n[sealed] {str(ev.get('receipt_sha384'))[:32]}...", "sealed")
            self._con_seq(seq)
            self._con("\n")
            self._set_hud(thoughts=ev.get("thoughts_tokens"), ms=ev.get("latency_ms"))
        elif ph == "RUN_CANCELLED":
            self._con(f"\n[cancelled at {ev.get('stage')}]\n", "err")
        elif ph == "RUN_ERROR":
            self._con(f"\n[error] {ev.get('error')}\n", "err")

    # --------------------------------------------------------------- selections
    def _on_blue_selected(self, sel: Gtk.TreeSelection) -> None:
        model, it = sel.get_selected()
        if it is None or self._syncing:
            return
        seq = model[it][0]
        self.blue_detail.get_buffer().set_text(model[it][6])
        self._lock_to(seq)
        self._select_in(self.pink_tree, self.pink_filter, seq)

    def _on_pink_selected(self, sel: Gtk.TreeSelection) -> None:
        model, it = sel.get_selected()
        if it is None or self._syncing:
            return
        seq = model[it][0]
        self.pink_detail.get_buffer().set_text(model[it][4])
        self._select_in(self.blue_tree, self.blue_filter, seq)
        self._lock_to(seq)

    def _lock_to(self, seq: int) -> None:
        self._refresh_canvases([e for e in self.events if int(e.get("seq", 0)) <= seq])

    def _select_in(self, tree: Gtk.TreeView, model: Gtk.TreeModelFilter, seq: int) -> None:
        best = None
        best_d = None
        for row in model:
            d = abs(row[0] - seq) + (0 if row[0] <= seq else 0.5)
            if best_d is None or d < best_d:
                best, best_d = row.path, d
        if best is None:
            return
        self._syncing = True
        try:
            tree.get_selection().select_path(best)
            tree.scroll_to_cell(best, None, False, 0, 0)
        finally:
            self._syncing = False

    def select_seq(self, seq: int) -> None:
        self._select_in(self.blue_tree, self.blue_filter, seq)
        self._select_in(self.pink_tree, self.pink_filter, seq)
        self._lock_to(seq)

    def _star_selected(self) -> None:
        model, it = self.blue_tree.get_selection().get_selected()
        if it is not None:
            child = model.convert_iter_to_child_iter(it)
            self.blue_store[child][5] = not self.blue_store[child][5]

    def _copy_proprio(self) -> None:
        banner = ""
        for ev in reversed(self.events):
            if ev.get("phase") == "PROPRIOCEPTION_FRAME" and ev.get("banner"):
                banner = ev["banner"]
                break
        Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD).set_text(banner, -1)

    def clear_views(self) -> None:
        self.blue_store.clear()
        self.pink_store.clear()
        self.events.clear()
        self.console.get_buffer().set_text("")
        self._refresh_canvases([])

    def new_session(self) -> None:
        self.session = CausticSession()
        self.steerer.reset_session()
        self.clear_views()
        self.session_label.set_text(f"session/{self.session.session_id}")
        self._update_banner()
        self.refresh_sessions()

    # -------------------------------------------------------------------- runs
    def _record_from_thread(self, ev: dict[str, Any]) -> None:
        stored = self.session.append(ev)
        GLib.idle_add(self.ingest, stored)

    def run_turn(self, prompt: str | None = None) -> None:
        if self.run_thread is not None and self.run_thread.is_alive():
            return
        buf = self.prompt.get_buffer()
        text = prompt if prompt is not None else buf.get_text(buf.get_start_iter(), buf.get_end_iter(), False).strip()
        if not text:
            return
        self.cancel_event = threading.Event()
        self.turn_done.clear()
        self.run_btn.set_sensitive(False)
        mode = self.mode_combo.get_active_text() or "auto"
        kwargs = dict(
            target=self.target_spec, scouts=self.scouts or None, mode=mode,
            compare_baseline=self.chk_base.get_active(), enable_f9_wakeup=self.chk_f9.get_active(),
            enable_proprioception=self.chk_pro.get_active(),
        )

        def work() -> None:
            try:
                self.steerer.steer(text, on_event=self._record_from_thread, cancel_event=self.cancel_event, **kwargs)
            except Exception as exc:
                self._record_from_thread({"phase": "RUN_ERROR", "error": f"{type(exc).__name__}: {exc}"})

        self.run_thread = threading.Thread(target=work, daemon=True)
        self.run_thread.start()

    def cancel_turn(self) -> None:
        self.cancel_event.set()

    # -------------------------------------------------------------- model rack
    def refresh_model_rack(self) -> bool:
        def work() -> None:
            try:
                rows = discover_model_catalog()
            except Exception:
                rows = []
            GLib.idle_add(self._fill_rack, rows)

        threading.Thread(target=work, daemon=True).start()
        return False

    def _fill_rack(self, rows: list[dict[str, Any]]) -> bool:
        self.rack_store.clear()
        for r in rows:
            role = []
            if r["spec"] == self.target_spec:
                role.append("TARGET")
            if r["spec"] in self.scouts:
                role.append("SCOUT")
            if not role:
                role.append("installed" if r.get("installed") else "not installed")
            self.rack_store.append([r["spec"], r["name"], r.get("family", ""), r.get("ram_fit", ""), ", ".join(role), r.get("source", ""), str(r.get("approx_gb", ""))])
        return False

    def _rack_selected(self) -> list[str] | None:
        model, it = self.rack_tree.get_selection().get_selected()
        return list(model[it]) if it is not None else None

    def _refresh_roles(self) -> None:
        for row in self.rack_store:
            role = []
            if row[0] == self.target_spec:
                role.append("TARGET")
            if row[0] in self.scouts:
                role.append("SCOUT")
            row[4] = ", ".join(role) if role else row[4].replace("TARGET", "").replace("SCOUT", "").strip(", ") or "installed"
        self._update_banner()
        self._set_hud()

    def rack_set_target(self) -> None:
        r = self._rack_selected()
        if r:
            self.target_spec = r[0]
            self._refresh_roles()

    def rack_toggle_scout(self) -> None:
        r = self._rack_selected()
        if r:
            if r[0] in self.scouts:
                self.scouts.remove(r[0])
            else:
                self.scouts.append(r[0])
            self._refresh_roles()

    def rack_probe(self) -> None:
        r = self._rack_selected()
        if r:
            self.target_spec = r[0]
            self._refresh_roles()
            self.run_turn("Reply with the single word READY.")

    def search_hf(self) -> None:
        q = self.rack_search.get_text().strip()
        if not q:
            return

        def work() -> None:
            try:
                rows = search_huggingface_models(q, 20)
            except Exception as exc:
                GLib.idle_add(self.rack_progress.set_text, f"HF search failed: {_short(exc, 60)}")
                return
            GLib.idle_add(self._append_rack_rows, rows)

        threading.Thread(target=work, daemon=True).start()

    def _append_rack_rows(self, rows: list[dict[str, Any]]) -> bool:
        for r in rows:
            self.rack_store.append([r["spec"], r["name"], r.get("family", ""), r.get("ram_fit", ""), "not installed", "Hugging Face", str(r.get("approx_gb", ""))])
        return False

    def rack_download(self) -> None:
        r = self._rack_selected()
        if not r:
            return
        spec = r[0]
        self._dl_cancel = threading.Event()

        def prog(d: dict[str, Any]) -> None:
            GLib.idle_add(self._set_progress, float(d.get("fraction", 0.0)), str(d.get("status", "")))

        def work() -> None:
            try:
                if spec.startswith("hf/"):
                    res = download_huggingface_model(spec[3:], on_progress=prog, cancel_event=self._dl_cancel)
                elif spec.startswith("ollama/"):
                    res = download_ollama_model(spec.split("/", 1)[1], on_progress=prog, cancel_event=self._dl_cancel)
                else:
                    GLib.idle_add(self._set_progress, 0.0, "nothing to download for this entry")
                    return
                GLib.idle_add(self._set_progress, 1.0 if res.get("ok") else 0.0, "done" if res.get("ok") else _short(res, 60))
                GLib.idle_add(self.refresh_model_rack)
            except Exception as exc:
                GLib.idle_add(self._set_progress, 0.0, _short(exc, 60))

        threading.Thread(target=work, daemon=True).start()

    def _set_progress(self, frac: float, text: str) -> bool:
        self.rack_progress.set_fraction(max(0.0, min(1.0, frac)))
        self.rack_progress.set_text(text)
        return False

    def rack_cancel(self) -> None:
        self._dl_cancel.set()

    # ------------------------------------------------------- gateway and replay
    def toggle_gateway(self) -> None:
        if self.gateway is None:
            try:
                self.gateway = CausticGatewayServer(port=8790, session=self.session, steerer=self.steerer, extra_listener=lambda ev: GLib.idle_add(self.ingest, ev))
            except OSError:
                self.gateway = CausticGatewayServer(port=0, session=self.session, steerer=self.steerer, extra_listener=lambda ev: GLib.idle_add(self.ingest, ev))
            self.gateway.start()
            self.gw_btn.set_label(f"Stop gateway (127.0.0.1:{self.gateway.port})")
        else:
            self.gateway.stop()
            self.gateway = None
            self.gw_btn.set_label("Start gateway (127.0.0.1:8790)")

    def refresh_sessions(self) -> None:
        self.sess_store.clear()
        for s in list_sessions():
            self.sess_store.append([s["session_id"], s["path"], s["events"]])

    def replay_selected(self) -> None:
        model, it = self.sess_tree.get_selection().get_selected()
        if it is None:
            return
        self.replay(Path(model[it][1]))

    def replay(self, session_dir: Path) -> int:
        src = CausticSession(session_dir=session_dir)
        self.clear_views()
        evs = src.load_events()
        for ev in evs:
            self.ingest(ev, live=False)
        self._refresh_canvases(self.events)
        return len(evs)

    # ------------------------------------------------------------------- misc
    def _on_key(self, _w: Gtk.Widget, ev: Gdk.EventKey) -> bool:
        if ev.state & Gdk.ModifierType.CONTROL_MASK:
            if ev.keyval in (Gdk.KEY_plus, Gdk.KEY_equal, Gdk.KEY_KP_Add):
                self._apply_font_scale(self._font_scale + 0.1, persist=True)
            elif ev.keyval in (Gdk.KEY_minus, Gdk.KEY_KP_Subtract):
                self._apply_font_scale(self._font_scale - 0.1, persist=True)
            elif ev.keyval in (Gdk.KEY_0, Gdk.KEY_KP_0):
                self._apply_font_scale(1.0, persist=True)
            else:
                return False
            return True
        return False

    def _apply_font_scale(self, scale: float, persist: bool = False) -> float:
        """Scale the whole interface (85% to 200%): CSS font sizes plus both Cairo canvases."""
        self._font_scale = round(max(0.85, min(2.0, float(scale))), 2)
        pt = 10.0 * self._font_scale
        css = (
            "window, label, button, entry, treeview, combobox, checkbutton, expander, textview, "
            f".console, .banner, tab, menuitem {{ font-size: {pt:.1f}pt; }}\n"
            f".hud {{ font-size: {pt * 0.9:.1f}pt; }}\n"
        )
        self._scale_provider.load_from_data(css.encode("utf-8"))
        for canvas in (getattr(self, "optics", None), getattr(self, "automaton", None)):
            if canvas is not None:
                canvas.set_font_scale(self._font_scale)
        if persist:
            self.prefs["font_scale"] = self._font_scale
            save_prefs(self.prefs)
        return self._font_scale

    def _on_destroy(self, *_a: Any) -> None:
        self.cancel_event.set()
        if self.gateway is not None:
            self.gateway.stop()


def pump(window_seconds: float = 0.0, until: Any = None, timeout: float = 30.0) -> bool:
    """Run the GTK main loop in slices until `until()` is true or timeout elapses."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        while Gtk.events_pending():
            Gtk.main_iteration_do(False)
        if until is not None and until():
            return True
        time.sleep(0.01)
    return until() if until is not None else True


def run_self_test() -> int:
    import cairo

    from .optics_canvas import render_halbwachs, render_optics

    tmp = Path(tempfile.mkdtemp(prefix="caustic_selftest_"))
    win = CausticWindow(CausticSession(session_dir=tmp / "selftest"), demo_delay_s=0.0)
    win.show_all()
    win._apply_layout("3col")
    win.chart_toggle.set_active(True)
    preset = next(p for p in DEMO_PRESETS if p.get("id") == "f9_gemini_wakeup")
    win.target_spec = preset["target"]
    win.chk_pro.set_active(True)
    win.run_turn(preset["prompt"])
    ok = pump(until=lambda: win.sealed_count >= 1, timeout=40.0)
    checks: dict[str, bool] = {"turn_sealed": ok}
    checks["blue_rows"] = len(win.blue_store) >= 6
    checks["pink_rows"] = len(win.pink_store) >= 4
    chain_ok, n = win.session.verify_chain()
    checks["sha384_chain"] = chain_ok and n == len(win.events)
    if len(win.blue_store):
        win.select_seq(win.blue_store[0][0])
        pump(timeout=0.2, until=lambda: False)
        sel_blue = win.blue_tree.get_selection().get_selected()[1] is not None
        sel_pink = win.pink_tree.get_selection().get_selected()[1] is not None or len(win.pink_store) == 0
        checks["selection_sync"] = sel_blue and sel_pink
    else:
        checks["selection_sync"] = False
    st = derive_canvas_state(win.events)
    for name, fn in (("optics_render", render_optics), ("halbwachs_render", render_halbwachs)):
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, 480, 320)
        fn(cairo.Context(surf), 480, 320, st)
        checks[name] = any(b != 0 for b in bytes(surf.get_data())[:200000])
    geom = all(w.get_allocated_width() > 10 for w in (win.left_blue, win.center_console, win.right_pink))
    checks["three_columns"] = geom
    checks["default_width_le_1550"] = win.get_allocated_width() <= 1550
    checks["no_header_title_or_badge"] = win.header.get_subtitle() is None and win.header.get_custom_title() is win.logo_shuffle_btn and not hasattr(win, "truth_badge")
    win.resize(960, 640)
    pump(timeout=0.5, until=lambda: False)
    checks["shrinks_to_960x640"] = all(w.get_allocated_width() > 10 for w in (win.left_blue, win.center_console, win.right_pink)) and win.get_allocated_width() <= 1020
    seen = []
    ok_pos = True
    n_blue, n_pink = len(win.blue_store), len(win.pink_store)
    for _ in range(6):
        order = win.shuffle_panel_order()
        pump(timeout=0.15, until=lambda: False)
        seen.append(order)
        got = (win.pane_a.get_child1(), win.pane_b.get_child1(), win.pane_b.get_child2())
        panels = {"blue": win.left_blue, "black": win.center_console, "pink": win.right_pink}
        ok_pos = ok_pos and got == tuple(panels[k] for k in order) and all(w.get_allocated_width() > 10 for w in got)
    checks["logo_shuffle_all_6"] = (
        ok_pos and len(set(seen)) == 6 and set(seen) == set(PANEL_ORDERS) and win.panel_order == PANEL_ORDERS[0]
        and len(win.blue_store) == n_blue and len(win.pink_store) == n_pink
    )
    checks["scales"] = win._apply_font_scale(1.3) == 1.3 and win._apply_font_scale(0.85) == 0.85 and win._apply_font_scale(1.0) == 1.0
    win.destroy()
    print(json.dumps({"self_test": "caustic-gui", "checks": checks, "events": n}, indent=2))
    return 0 if all(checks.values()) else 1


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--self-test" in argv:
        return run_self_test()
    session = None
    if "--session" in argv:
        i = argv.index("--session")
        session = CausticSession(session_dir=Path(argv[i + 1]))
    win = CausticWindow(session)
    win.connect("destroy", Gtk.main_quit)
    win.show_all()
    if "--demo" in argv:
        win.preset_combo.set_active(1)
        GLib.timeout_add(400, lambda: (win.run_turn(), False)[1])
    Gtk.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
