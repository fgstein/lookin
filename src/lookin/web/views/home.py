"""Home: every workspace, grouped, with the MLflow runs and the datasets
they are made from beside them.

The workspaces table is the main thing -- grouped by the user's own groups
(core/board.py, one board.json per library), each
group collapsible, filterable, regroupable by dataset or tag. A run (or one
of its CSVs) dragged onto a workspace row adds it there; a workspace dragged
onto a group header moves it. Everything a workspace can be asked is on its
row: open (in a tab of its own), download what it needs, set
its dataset, rename, details/export/snapshots, delete, and remove one of its
experiments.

The MLflow side lists the latest runs across every configured server; the
full table, with its filters, columns and selection, is the All runs window
(see mlflow_dialogs.RunsDialog).
"""
from __future__ import annotations

import re
import threading
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import quote

from lookin.core import board as bd
from lookin.core import file_cache as fc
from lookin.core import home_config as hc
from lookin.core import library as lib
from lookin.core import mlflow_cache
from lookin.core import mlflow_client as mlf
from lookin.core import workspace_sources as wss
from lookin.core.trainhub_links import TrainhubIndex
from lookin.web.home_model import csv_key, parse_key, run_key, selection_keys, workspace_color
from lookin.web import html as h
from lookin.web.home_index import HomeIndex, hash_dataset_later
from lookin.web.mlflow_hub import MlflowHub
from lookin.web.views.base import ConfirmDialog, Dialog, PromptDialog, View
from lookin.web.views.files import FileBrowserDialog, menu
from lookin.web.views.trainhub import badges as trainhub_badges
from lookin.web.views.trainhub import status_chip as trainhub_chip

GROUP_PAGE = 25
# Home is redrawn at most this often by what happens elsewhere (an MLflow
# listing, the library read again) -- a click still redraws it at once.
REDRAW_S = 1.0
RECENT_RUNS = 14
SIDE_DATASETS = 12
STATUS_DOT = {"FINISHED": "var(--ok)", "RUNNING": "var(--acc)", "SCHEDULED": "var(--ghost)",
              "FAILED": "var(--err)", "KILLED": "var(--warn-dot)"}
# Group-by options: keys compared in code, labels shown (see CLAUDE.md).
GROUP_BY = (("group", "Group"), ("dataset", "Dataset"), ("tag", "Tag"), ("none", "Nothing"))
# Order inside each group: keys from core/home_config.py, labels shown.
SORT_BY = ((hc.SORT_OPENED, "Last opened"), (hc.SORT_CREATED, "Newest created"), (hc.SORT_NAME, "Name"))
# Order of the groups themselves: keys from core/home_config.py, labels shown.
GROUP_SORT_BY = ((hc.GROUP_SORT_CREATED, "Creation order"), (hc.GROUP_SORT_ACTIVITY, "Last activity"),
                 (hc.GROUP_SORT_NAME, "Name"))
QUICK = (("pinned", "Pinned"), ("week", "This week"))
DOWNLOAD_STATE = {
    wss.DOWNLOAD_ALL: ("var(--ok)", "On disk"),
    wss.DOWNLOAD_PARTIAL: ("var(--warn-dot)", "Partly downloaded"),
    wss.DOWNLOAD_NONE: ("var(--ghost)", "Not downloaded"),
    wss.DOWNLOAD_LOCAL: ("var(--ghost)", "Local files"),
}


# Notes listed in the side panel; the window lists them all.
SIDE_NOTES = 5


def _when(stamp: str) -> str:
    if not stamp:
        return ""
    try:
        t = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
        if t.tzinfo is not None:
            t = t.astimezone().replace(tzinfo=None)
    except ValueError:
        return str(stamp)[:16]
    delta = datetime.now() - t
    if delta < timedelta(minutes=1):
        return "just now"
    if delta < timedelta(hours=1):
        return f"{int(delta.total_seconds() // 60)} min ago"
    if delta < timedelta(days=1):
        return f"{int(delta.total_seconds() // 3600)} h ago"
    if delta < timedelta(days=2):
        return "yesterday"
    if delta < timedelta(days=7):
        return f"{delta.days} days ago"
    return t.strftime("%b %d, %Y") if t.year != datetime.now().year else t.strftime("%b %d")


def _natural(text: str) -> list:
    """A sort key that puts "run 2" before "run 10", case ignored."""
    return [(0, int(part), "") if part.isdigit() else (1, 0, part)
            for part in re.split(r"(\d+)", text.casefold()) if part]


def _seconds(stamp) -> float:
    """An ISO date as a number to sort on; -inf for none."""
    try:
        t = datetime.fromisoformat(str(stamp or "").replace("Z", "+00:00"))
    except ValueError:
        return float("-inf")
    return (t if t.tzinfo is not None else t.astimezone()).timestamp()


def order_groups(groups: list, sort: str, last_opened) -> list:
    """Home's groups (the tuples of HomeView._groups, in their own order)
    in the order `sort` says. "created" keeps a board's order -- its
    groups are appended as they are made -- and puts groups by dataset or
    tag in the order of their oldest workspace; "activity" puts first the
    group whose workspace was opened or changed last; a group with no
    workspace goes last either way."""
    if sort == hc.GROUP_SORT_NAME:
        return sorted(groups, key=lambda g: _natural(g[1]))
    if sort == hc.GROUP_SORT_ACTIVITY:
        def latest(g) -> float:
            return max((max(_seconds(last_opened(w.id)), _seconds(w.updated_at)) for w in g[3]),
                       default=float("-inf"))
        return sorted(groups, key=latest, reverse=True)
    if groups and groups[0][5]:
        return list(groups)
    return sorted(groups, key=lambda g: min((_seconds(w.created_at or w.updated_at) for w in g[3]),
                                            default=float("inf")))


def _mb(mb) -> str:
    return f"{mb / 1024:.1f} GB" if mb >= 1024 else f"{mb:,.0f} MB"


# A number field takes whole numbers only unless told otherwise.
DECIMAL_FIELD = ' min="0" step="any"'


def _gb(gb) -> str:
    return f"{gb:g} GB"


def _ms_when(ms) -> str:
    if not ms:
        return ""
    try:
        return _when(datetime.fromtimestamp(ms / 1000).isoformat())
    except (OSError, OverflowError, ValueError):
        return ""


def _mlflow_link(uri: str) -> str:
    """A server chip's "Open in MLflow" -- only for an http(s) address (see
    h.safe_href): the address comes from the Home settings file."""
    href = h.safe_href(f"{uri}/")
    if not href:
        return ""
    return (f'<a href="{h.e(href)}" target="_blank" rel="noopener">{h.icon("external", 14)}'
            f'<span>Open in MLflow</span></a>')


class HomeView(View):
    name = "home"
    title = "Home"

    def __init__(self, session):
        super().__init__(session)
        self.hub = MlflowHub.get()
        self.index = HomeIndex.get()
        self.query = ""
        self.ws_filter = ""
        self.quick: set = set()
        self.group_by = "group"
        self.collapsed: set = set()
        self.limits: dict = {}
        self.expanded: set = set()
        self.ds_filter = ""
        self._last_mark = 0.0
        self._mark_timer = None
        self._mark_lock = threading.Lock()
        self.hub.subscribe(session.sid, self._hub_changed)
        self.index.subscribe(session.sid, self._index_changed)
        TrainhubIndex.get().subscribe(session.sid, self._redraw)
        session.on_close(lambda: (self.hub.unsubscribe(session.sid), self.index.unsubscribe(session.sid),
                                  TrainhubIndex.get().unsubscribe(session.sid)))
        self.index.ensure(self.hub)

    @property
    def workspaces(self) -> list:
        """The library as the index last read it (see web/home_index.py)."""
        return self.index.workspaces

    def _hub_changed(self) -> None:
        # The catalogue names the datasets of the runs just listed.
        self.index.refresh_soon(self.hub)
        self._redraw()

    def _index_changed(self) -> None:
        self._redraw()

    def _redraw(self) -> None:
        """Mark Home for redrawing, at most once every REDRAW_S: an MLflow
        listing moves several times a second, and redrawing the page (and
        sending it) each time kept the tab busy for nothing."""
        if self.s.mode != "home":
            return
        with self._mark_lock:
            wait = self._last_mark + REDRAW_S - time.monotonic()
            if wait <= 0:
                self._last_mark = time.monotonic()
                self.s.mark("home", "chrome")
                return
            if self._mark_timer is None:
                def fire():
                    with self._mark_lock:
                        self._mark_timer = None
                        self._last_mark = time.monotonic()
                    if self.s.mode == "home":
                        self.s.mark("home", "chrome")
                self._mark_timer = threading.Timer(wait, fire)
                self._mark_timer.daemon = True
                self._mark_timer.start()

    def reload(self, wait: bool = False) -> None:
        """Read the library again -- in the background unless `wait`."""
        self.index.refresh(wait=wait, hub=self.hub)

    def on_shown(self) -> None:
        self.reload()
        self.hub.activate()

    # ------------------------------------------------------------------
    # rendering
    # ------------------------------------------------------------------

    def search_box(self) -> str:
        return h.text_input(self.query, input_=self.i("search"), type_="search",
                            placeholder="Search workspaces, runs, datasets, lk-… ids", width="100%")

    def render(self) -> str:
        if not self.hub.activated:
            self.hub.activate()
        return (f'<div class="home-grid"><main class="home-main card">{self._workspaces_table()}</main>'
                f'<aside class="home-side">{self._notes_panel()}{self._runs_panel()}{self._datasets_panel()}</aside></div>')

    # ---- notes ----

    def _notes_panel(self) -> str:
        """The library's pages and the workspaces' notes written last, and
        the window that reads and edits them all (views/wiki.py)."""
        from lookin.core import wiki
        try:
            pages = wiki.list_pages()
            written = wiki.list_workspace_notes(self.workspaces, with_empty=False)
        except OSError:
            pages, written = [], []
        recent = sorted(pages + written, key=lambda n: -n.modified)[:SIDE_NOTES]
        rows = []
        for n in recent:
            icon = "file" if n.kind == wiki.KIND_PAGE else "save"
            rows.append(f'<button type="button" class="lst-row" style="width:100%;background:none;border-left:0;border-right:0;border-bottom:0;font:inherit;color:inherit;cursor:pointer;text-align:left"'
                        f'{self.a("open_notes", key=n.key)} title="{h.e(n.title)}">{h.icon(icon, 13)}'
                        f'<span class="ell grow" style="font-size:12px">{h.e(n.title)}</span>'
                        f'<span class="small muted nowrap">{h.e(_when(datetime.fromtimestamp(n.modified).isoformat()) if n.modified else "")}</span></button>')
        if not rows:
            rows.append(h.empty("No notes yet. Write pages common to every workspace, or read every workspace's "
                                "notes, in the Notes window."))
        head = (f'<div class="toolbar"><h2>Notes</h2><span class="muted small">{len(pages)} page(s) · '
                f'{len(written)} workspace note(s)</span><span class="sp"></span>'
                f'{h.button("All notes", act_attr=self.a("open_notes"), small=True, cls="btn-acc")}</div>')
        return f'<section class="card">{head}<div>{"".join(rows)}</div></section>'

    def on_open_notes(self, key: str = "", **_):
        from lookin.web.views.wiki import NotesDialog
        self.s.open_dialog(NotesDialog(self.s, select=str(key or "")))

    # ---- workspaces ----

    def _matches(self, w) -> bool:
        q = (self.query + " " + self.ws_filter).strip().lower()
        hay = " ".join([w.name, w.id, w.description, " ".join(w.tags), w.mount.dataset_path,
                        " ".join(e.name for e in w.mount.experiments)]).lower()
        if q and not all(word in hay for word in q.split()):
            return False
        if "pinned" in self.quick and not self.index.is_favorite(w.id):
            return False
        if "week" in self.quick:
            stamp = self.index.last_opened(w.id) or w.updated_at
            try:
                t = datetime.fromisoformat(str(stamp).replace("Z", "+00:00")).replace(tzinfo=None)
                if datetime.now() - t > timedelta(days=7):
                    return False
            except ValueError:
                return False
        return True

    def _groups(self) -> list:
        """[(group id, name, color, [workspaces], total, is_board_column)]"""
        if self.group_by == "group":
            board = self.index.board
            out = []
            for index, (column, items) in enumerate(bd.layout(board, self.workspaces)):
                out.append((column["id"], column["name"], workspace_color(column["id"]),
                            self._sorted([w for w in items if self._matches(w)]), len(items), True))
            return order_groups(out, self.hub.config.group_sort, self.index.last_opened)
        buckets: dict = {}
        for w in self.workspaces:
            if not self._matches(w):
                continue
            if self.group_by == "dataset":
                keys = [Path(w.mount.dataset_path).name if w.mount.dataset_path else "(no dataset)"]
            elif self.group_by == "tag":
                keys = list(w.tags) or ["(no tag)"]
            else:
                keys = ["All workspaces"]
            for k in keys:
                buckets.setdefault(k, []).append(w)
        out = [(f"{self.group_by}:{k}", k, workspace_color(k), self._sorted(items), len(items), False)
               for k, items in sorted(buckets.items(), key=lambda kv: kv[0].lower())]
        return order_groups(out, self.hub.config.group_sort, self.index.last_opened)

    @property
    def sort_by(self) -> str:
        return self.hub.config.workspace_sort

    def _stamp(self, w) -> str:
        """The date the last column shows: the creation date when sorting by
        it, else when it was last opened here (else last written)."""
        if self.sort_by == hc.SORT_CREATED:
            return str(w.created_at or w.updated_at or "")
        return str(self.index.last_opened(w.id) or w.updated_at or "")

    def _sorted(self, items: list) -> list:
        """The workspaces of one group in the order Home's "Workspaces" order says:
        newest first by the last column's date, or by name. A workspace with
        no date (made by an older Lookin) goes last."""
        if self.sort_by == hc.SORT_NAME:
            return sorted(items, key=lambda w: _natural(w.label()))

        def stamp(w) -> float:
            try:
                t = datetime.fromisoformat(self._stamp(w).replace("Z", "+00:00"))
            except ValueError:
                return float("-inf")
            return (t if t.tzinfo is not None else t.astimezone()).timestamp()
        return sorted(items, key=stamp, reverse=True)

    def _workspaces_table(self) -> str:
        total = len(self.workspaces)
        groups = self._groups()
        chips = "".join(h.chip(label, act_attr=self.a("quick", key=key), selected=key in self.quick)
                        for key, label in QUICK)
        toolbar = (f'<div class="toolbar"><h1>Workspaces</h1>'
                   f'<span class="muted small">{total:,} · {len([g for g in groups if g[5]]) or len(groups)} groups</span>'
                   f'{h.text_input(self.ws_filter, input_=self.i("ws_filter"), type_="search", placeholder="Filter…", width="180px")}'
                   f'{chips}<span class="sp"></span>'
                   f'{h.select(GROUP_BY, self.group_by, change=self.c("group_by"), label="Group by")}'
                   f'{h.select(GROUP_SORT_BY, self.hub.config.group_sort, change=self.c("group_sort"), label="Groups")}'
                   f'{h.select(SORT_BY, self.sort_by, change=self.c("sort_by"), label="Workspaces")}'
                   f'{h.button("Collapse all", act_attr=self.a("collapse_all"), small=True)}'
                   f'{h.button("Expand all", act_attr=self.a("expand_all"), small=True)}'
                   f'{h.button("New group", act_attr=self.a("new_group"), small=True, icon_name="plus") if self.group_by == "group" else ""}'
                   f'</div>')
        when = "Created" if self.sort_by == hc.SORT_CREATED else "Opened"
        head = ('<thead><tr><th style="width:22px"></th><th>Name</th><th>Dataset</th><th>Experiments</th>'
                f'<th class="num">Snap.</th><th>Files</th><th style="text-align:right">{when}</th><th style="width:60px"></th></tr></thead>')
        bodies = []
        for gid, name, color, items, gtotal, is_column in groups:
            bodies.append(self._group_tbody(gid, name, color, items, gtotal, is_column))
        if not self.index.ready:
            bodies = ['<tbody><tr><td colspan="8">' + h.spinner("Reading the library...") + '</td></tr></tbody>']
        elif not self.workspaces:
            bodies.append('<tbody><tr><td colspan="8">' + h.empty(
                "No workspace yet. Create one with New workspace, then drag runs onto it.") + '</td></tr></tbody>')
        note = ('<div class="lst-foot">Drag a run or a dataset from the right onto a workspace row to add it; drag a '
                'workspace (by its handle) onto a group header to move it.</div>')
        return (f'{toolbar}<div class="tbl-wrap"><table class="tbl sticky">{head}{"".join(bodies)}</table></div>'
                f'{note}{self._id_hint()}')

    def _id_hint(self) -> str:
        q = self.query.strip()
        if not (q.startswith("lk-") or q.startswith("lkw-") or q.startswith("lkd-")):
            return ""
        if q.startswith("lk-"):
            found = lib.find_snapshot(q)
            if found:
                ws, snap = found
                return (f'<div class="lst-foot">{h.icon("bookmark", 13)} Snapshot {h.mono(snap.id)} of {h.e(ws.label())} — '
                        f'<a href="./?snapshot={h.e(quote(snap.id, safe=""))}" target="_blank" rel="noopener">open it in a new tab</a></div>')
            return f'<div class="lst-foot">No snapshot {h.mono(q)} in the library.</div>'
        ws = next((w for w in self.workspaces if w.id == q), None)
        if ws:
            return (f'<div class="lst-foot">Workspace {h.e(ws.label())} — '
                    f'<a href="./?workspace={h.e(quote(ws.id, safe=""))}" target="_blank" rel="noopener">open it in a new tab</a></div>')
        return ""

    def _group_tbody(self, gid, name, color, items, gtotal, is_column) -> str:
        collapsed = gid in self.collapsed
        summary = ""
        if collapsed:
            recent = pending = 0
            for w in items:
                stamp = self.index.last_opened(w.id) or w.updated_at
                try:
                    t = datetime.fromisoformat(str(stamp).replace("Z", "+00:00")).replace(tzinfo=None)
                    if datetime.now() - t <= timedelta(days=7):
                        recent += 1
                except ValueError:
                    pass
                if self.index.info_of(w).summary.state in (wss.DOWNLOAD_PARTIAL, wss.DOWNLOAD_NONE):
                    pending += 1
            bits = []
            if recent:
                bits.append(f"{recent} opened this week")
            if pending:
                bits.append(f"{pending} to download")
            summary = " · ".join(bits)
        drop = (f' data-drop="home:move_ws" data-drop-kinds="ws"{h.data_args(group=gid)}'
                if is_column else "")
        gmenu = ""
        if is_column:
            gmenu = menu([("Rename…", self.a("rename_group", group=gid), "edit", False),
                          ("Remove this group…", self.a("remove_group", group=gid), "trash", True)],
                         title="Group actions")
        count_text = f"{len(items)}" if len(items) == gtotal else f"{len(items)} of {gtotal}"
        header = (f'<tr class="grp"><td colspan="8"><div class="row-nw">'
                  f'<button type="button" class="grp-btn"{self.a("toggle_group", group=gid)} aria-expanded="{"false" if collapsed else "true"}">'
                  f'<span class="tri">{"▶" if collapsed else "▼"}</span>{h.dot(color, size=8)}'
                  f'<b>{h.e(name)}</b><span class="mono small muted">{count_text}</span>'
                  f'<span class="small muted">{h.e(summary)}</span></button>'
                  f'{h.button("+ workspace", act_attr=self.a("new_workspace", group=gid if is_column else ""), kind="link", small=True)}'
                  f'{gmenu}</div></td></tr>')
        rows = []
        if not collapsed:
            limit = self.limits.get(gid, GROUP_PAGE)
            for w in items[:limit]:
                rows.append(self._ws_row(w))
            if len(items) > limit:
                rows.append(f'<tr><td colspan="8"><div class="row-nw small muted" style="padding:2px 0 2px 30px">'
                            f'{limit:,} of {len(items):,} shown {h.button(f"Show {min(GROUP_PAGE, len(items) - limit):,} more", act_attr=self.a("more", group=gid), kind="link", small=True)}</div></td></tr>')
            if not items:
                note = ("Drop workspaces here." if gtotal == 0 else "Nothing here matches the filter.")
                rows.append(f'<tr><td colspan="8"><div class="small muted" style="padding:4px 0 4px 30px;font-style:italic">{note}</div></td></tr>')
        return f'<tbody data-key="g-{h.e(gid)}"{drop}>{header}{"".join(rows)}</tbody>'

    def _ws_row(self, w) -> str:
        expanded = w.id in self.expanded
        current = self.s.current_workspace
        progress = self.hub.downloading.get(w.id)
        info = self.index.info_of(w)
        summary = info.summary
        color, label = DOWNLOAD_STATE.get(summary.state, ("var(--ghost)", ""))
        if progress is not None:
            files = f'<span class="row-nw small" style="color:var(--acc-ink)"><span class="spinner"></span>{h.e(progress)}</span>'
        else:
            dl = ""
            if summary.state not in (wss.DOWNLOAD_ALL, wss.DOWNLOAD_LOCAL):
                size = summary.missing_bytes
                what = f"{summary.missing} file(s)" + (f", {h.human_size(size)}" if size else "")
                dl = h.button(icon_name="download", act_attr=self.a("download", id=w.id), small=True, kind="ghost",
                              title=f"Download what this workspace needs ({what})")
            files = f'<span class="row-nw small" style="color:var(--muted)">{h.dot(color, size=6)}{h.e(label)}{dl}</span>'
        dataset = Path(w.mount.dataset_path).name if w.mount.dataset_path else "no dataset yet"
        exps = ", ".join(e.name for e in w.mount.experiments) or "—"
        opened = _when(self._stamp(w))
        missing = info.missing
        if missing:
            name_link = (f'<button type="button" class="ws-name btn-link" style="border:0;background:none;padding:0;font:inherit;font-weight:500;cursor:pointer;color:var(--ink)"'
                         f'{self.a("open_ws", id=w.id)} title="{h.e(w.description or w.label())}">{h.e(w.label())}</button>')
        else:
            name_link = (f'<a class="ws-name" href="./?workspace={h.e(quote(w.id, safe=""))}" target="_blank" rel="noopener" '
                         f'title="{h.e(w.description or "Open in a new tab")}">{h.e(w.label())}</a>')
        if missing:
            open_btn = h.button(icon_name="external", act_attr=self.a("open_ws", id=w.id), small=True, kind="ghost",
                                title="Open in a new tab")
        else:
            open_btn = h.link_button("", f"./?workspace={quote(w.id, safe='')}", icon_name="external", small=True,
                                     kind="ghost", title="Open in a new tab")
        is_open = current is not None and current.id == w.id
        star = h.icon("star", 12, "c-warn") if self.index.is_favorite(w.id) else ""
        open_badge = '<span class="badge" style="background:var(--acc);color:#fff">open</span>' if is_open else ""
        ws_menu = menu([
            ("Open in a new tab", self.a("open_ws", id=w.id), "external", False),
            ("Dataset…", self.a("set_dataset", id=w.id), "table", False),
            ("Rename…", self.a("rename", id=w.id), "edit", False),
            ("Duplicate…", self.a("duplicate", id=w.id), "copy", False),
            ("Unfavourite" if self.index.is_favorite(w.id) else "Favourite", self.a("fav", id=w.id), "star", False),
            *self._selection_items(w),
            ("Details, export, snapshots…", self.a("details", id=w.id), "save", False),
            "hr",
            ("Delete…", self.a("delete", id=w.id), "trash", True),
        ], title="Workspace actions")
        tr = (f'<tr data-drop="home:drop_on_ws" data-drop-kinds="run csv dataset"{h.data_args(id=w.id)}'
              f'{" class=sel" if expanded else ""}>'
              f'<td><span class="row-nw" style="gap:2px"><span class="handle" draggable="true" data-drag="{h.e(w.id)}" data-drag-kind="ws" '
              f'data-drag-label="{h.e(w.label())}" title="Drag to move this workspace to another group">{h.icon("drag", 13)}</span>'
              f'<button type="button" class="chev"{self.a("toggle_ws", id=w.id)} style="font-size:9px" aria-label="Show details" '
              f'aria-expanded="{"true" if expanded else "false"}">{"▼" if expanded else "▶"}</button></span></td>'
              f'<td class="nowrap"><span class="row-nw">{star}{name_link}{open_badge}</span></td>'
              f'<td class="mono small muted nowrap" title="{h.e(w.mount.dataset_path)}">{h.e(dataset)}</td>'
              f'<td class="mono small" style="max-width:280px"><span class="ell" style="display:block" title="{h.e(exps)}">{h.e(exps)}</span></td>'
              f'<td class="num small">{info.snapshots}</td>'
              f'<td class="nowrap">{files}</td>'
              f'<td class="small muted nowrap" style="text-align:right">{h.e(opened)}</td>'
              f'<td><span class="row-nw" style="gap:0">{open_btn}{ws_menu}</span></td></tr>')
        detail = ""
        if expanded:
            detail = f'<tr class="ws-detail"><td colspan="8">{self._ws_detail(w)}</td></tr>'
        return tr + detail

    def _selection_items(self, w) -> list:
        """'Add <selection>' for each saved run selection (the runs dialog's
        Saved selections), under a separator."""
        sels = self.hub.config.selections
        if not sels:
            return []
        return ["hr"] + [(f"Add {s['name']} ({len(s['runs'])})", self.a("add_selection", id=w.id, name=s["name"]),
                          "plus", False) for s in sels] + ["hr"]

    def on_add_selection(self, id: str = "", name: str = "", **_):  # noqa: A002
        ws = self._ws(id)
        sel = self.hub.config.selection(name)
        if ws is None or sel is None:
            return
        self.add_keys(ws, selection_keys(sel), group_name=name)

    def _ws_detail(self, w) -> str:
        present = self.index.info_of(w).present
        rows = []
        if not w.mount.experiments:
            rows.append('<div class="small muted" style="font-style:italic">Empty -- drop runs or CSVs here.</div>')
        for e in w.mount.experiments:
            if e.from_mlflow():
                downloaded = present.get(e.name, False)
                server = self.hub.servers.get(wss.normalize_uri(e.mlflow_uri))
                where = f"{e.mlflow_run_name or e.mlflow_run_id[:8]} / {e.artifact_path}"
                if server is None:
                    where += f"  ({e.mlflow_uri})"
                state = h.dot("var(--ok)" if downloaded else "var(--ghost)", "Downloaded" if downloaded else "Not downloaded yet", 7)
                link = h.link_button("", mlf.run_ui_url(e.mlflow_uri, e.mlflow_experiment_id, e.mlflow_run_id, e.artifact_path),
                                     icon_name="external", title="Open this run in MLflow", small=True)
                link += trainhub_badges(e.mlflow_run_id)
                lead = h.icon("cloud", 13)
            else:
                where = e.path
                here = present.get(e.name, False)
                state = h.dot("var(--ok)" if here else "var(--err)", "On disk" if here else "Missing from disk", 7)
                link = ""
                lead = h.icon("file", 13)
            rows.append(f'<div class="row-nw" style="min-height:24px">{lead}<span class="mono small">{h.e(e.name)}</span>'
                        f'<span class="small muted ell grow" title="{h.e(where)}">{h.e(where)}</span>{state}{link}'
                        f'{h.button(icon_name="x", act_attr=self.a("remove_exp", id=w.id, name=e.name), small=True, kind="ghost", title="Remove from this workspace (the run and its files are not touched)")}</div>')
        snaps = self.index.snapshots(w)
        snap_html = ""
        if snaps:
            items = "".join(
                f'<div class="row-nw" style="min-height:22px">{h.icon("bookmark", 13)}'
                f'<span class="small ell grow" title="{h.e(s.id)}">{h.e(s.label())}</span>'
                f'<a class="btn btn-sm btn-ghost btn-icon" href="./?snapshot={h.e(quote(s.id, safe=""))}" target="_blank" rel="noopener" title="Open this snapshot in a new tab">{h.icon("external", 13)}</a></div>'
                for s in snaps[:6])
            more = (f'<div class="small muted" style="font-style:italic">... and {len(snaps) - 6} more '
                    f'{h.button("(Manage)", act_attr=self.a("details", id=w.id), kind="link", small=True)}</div>') if len(snaps) > 6 else ""
            snap_html = f'<div style="flex:1 1 280px;min-width:240px"><div class="subhead">Snapshots</div>{items}{more}</div>'
        return (f'<div class="ws-detail-inner"><div style="flex:2 1 420px;min-width:340px">'
                f'<div class="subhead">Experiments <span class="muted">{h.e(w.id)} · {h.e(w.mount.dataset_path or "no dataset yet")}</span></div>'
                f'{"".join(rows)}</div>{snap_html}</div>')

    # ---- runs ----

    def _runs_panel(self) -> str:
        hub = self.hub
        chips = []
        for server in hub.servers.values():
            color = {"ok": "var(--ok)", "down": "var(--err)", "loading": "var(--warn-dot)"}.get(server.status, "var(--ghost)")
            tip = server.uri + (f"\n{server.error}" if server.error else "")
            chips.append(
                f'<span class="menu-wrap"><button type="button" class="chip{" off" if server.status == "down" else ""}" data-menu="1" title="{h.e(tip)}">'
                f'{h.dot(color, size=6)}{h.e(server.name)}</button><div class="menu">'
                f'<button type="button"{self.a("refresh_server", uri=server.uri)}>{h.icon("refresh", 14)}<span>Refresh</span></button>'
                f'{_mlflow_link(server.uri)}'
                f'<button type="button" class="danger"{self.a("remove_server", uri=server.uri)}>{h.icon("unlink", 14)}<span>Remove this server</span></button>'
                f'</div></span>')
        chips.append(h.button("+ server", act_attr=self.a("add_server"), small=True, cls="chip"))
        chips.append(trainhub_chip(self.a("trainhub")))
        banners = []
        if not hub.servers:
            banners.append(h.banner("No MLflow server yet. Add one to list its runs here -- workspaces work without one.", "info"))
        if hub.config.error:
            banners.append(h.banner(hub.config.error, "warn"))
        for server in hub.servers.values():
            if server.status == "down":
                when = f" -- showing the listing from {server.listed_at.replace('T', ' ')}" if server.offline else ""
                banners.append(h.banner(f"{server.name} is unreachable{when}. Retrying every minute.", "warn", icon_name="cloud-off"))
            elif server.error:
                banners.append(h.banner(server.error, "warn"))
        runs = []
        total = 0
        q = self.query.strip().lower()
        for server in list(hub.servers.values()):
            names = {e.experiment_id: e.name for e in server.experiments}
            for run in hub.visible_runs(server, query=q):
                total += 1
                runs.append((run.start_time or 0, server, run, names.get(run.experiment_id, run.experiment_id)))
        runs.sort(key=lambda x: -x[0])
        by_run, _ = hub.membership(self.workspaces)
        rows = []
        for _, server, run, exp_name in runs[:RECENT_RUNS]:
            key = run_key(server.uri, run.run_id)
            in_ws = by_run.get((server.uri, run.run_id), [])
            badge = f'<span class="small muted nowrap">in {len(in_ws)} ws</span>' if in_ws else ""
            badge += trainhub_badges(run.run_id)
            rows.append(
                f'<div class="lst-row" draggable="true" data-drag="{h.e(key)}" data-drag-kind="run" data-drag-label="{h.e(run.label())}"'
                f'{" style=opacity:.55" if server.offline else ""} title="{h.e(run.label())} · {h.e(run.status)} · drag onto a workspace">'
                f'{h.dot(STATUS_DOT.get(run.status, "var(--ghost)"), run.status, 6)}'
                f'<span class="mono ell" style="font-size:12px">{h.e(run.label())}</span>'
                f'<span class="xname small muted" style="max-width:14em" title="{h.e(exp_name)}">{h.e(exp_name)}</span><span class="sp"></span>{badge}'
                f'<span class="small muted nowrap" style="width:68px;text-align:right">{h.e(_ms_when(run.start_time))}</span></div>')
        if not rows:
            loading = any(s.status == "loading" for s in hub.servers.values())
            rows.append(h.empty("Loading runs..." if loading else ("No run matches." if any(s.runs for s in hub.servers.values())
                                                                  else "No runs to show. Pick experiments in All runs.")))
        head = (f'<div class="toolbar"><h2>MLflow runs</h2><span class="muted small">latest across servers</span>'
                f'<span class="sp"></span>{h.button(f"All runs ({total:,})", act_attr=self.a("all_runs"), small=True, cls="btn-acc")}</div>')
        server_row = f'<div class="row" style="padding:6px 10px;border-bottom:1px solid var(--line-3)">{"".join(chips)}</div>'
        ban = f'<div style="padding:6px 10px">{"".join(banners)}</div>' if banners else ""
        return (f'<section class="card">{head}{server_row}{ban}<div>{"".join(rows)}</div>'
                f'<div class="lst-foot">Drag a run onto a workspace row to add it.</div></section>')

    # ---- datasets ----

    def _datasets_panel(self) -> str:
        entries = list(self.index.datasets)
        q = (self.ds_filter + " " + self.query).strip().lower()
        if q:
            entries = [d for d in entries if all(w in (d.path + " " + d.name).lower() for w in q.split())]
        rows = []
        for d in entries[:SIDE_DATASETS]:
            facts = getattr(d, "cached", None)
            # Only a file on this machine can be dropped on a workspace: one
            # named by a run's parameters alone would give it a dataset it
            # cannot load.
            drag = (f' draggable="true" data-drag="{h.e(d.path)}" data-drag-kind="dataset" data-drag-label="{h.e(d.name)}"'
                    if d.here else "")
            tip = f"{d.path} · drag onto a workspace to make it its dataset" if d.here else d.path
            rows.append(
                f'<div class="lst-row"{drag} title="{h.e(tip)}">'
                f'<span class="mono ell grow" style="font-size:12px;{"color:var(--ghost)" if not d.here else ""}">{h.e(d.name)}</span>'
                f'<span class="mono small muted" style="width:62px;text-align:right">{h.e(f"{facts.rows:,}" if facts and facts.rows is not None else (h.human_size(d.size) if d.here else "—"))}</span>'
                f'<span class="mono small muted" style="width:36px;text-align:right">{len(d.used_by)}</span>'
                f'<span class="small muted nowrap" style="width:72px;text-align:right">{h.e(_when(datetime.fromtimestamp(d.mtime).isoformat()) if d.mtime else "not here")}</span></div>')
        if not rows:
            rows.append(h.spinner("Reading the datasets...") if not self.index.ready else
                        h.empty("No dataset known yet. Watch a folder, or set a workspace's dataset."))
        head = (f'<div class="toolbar"><h2>Datasets</h2>'
                f'{h.text_input(self.ds_filter, input_=self.i("ds_filter"), type_="search", placeholder="Filter…", cls="grow")}'
                f'{h.button(f"All datasets ({len(entries):,})", act_attr=self.a("all_datasets"), small=True, cls="btn-acc")}</div>'
                f'<div class="colhead"><span class="grow">Name</span><span style="width:62px;text-align:right">Rows</span>'
                f'<span style="width:36px;text-align:right">Used</span><span style="width:72px;text-align:right">Modified</span></div>')
        return (f'<section class="card">{head}<div>{"".join(rows)}</div>'
                f'<div class="lst-foot">Drag a dataset onto a workspace row to make it its dataset. Greyed: only '
                f'named by a run\'s parameters, not on this machine yet.</div></section>')

    # ------------------------------------------------------------------
    # filters and layout
    # ------------------------------------------------------------------

    def on_search(self, value: str = "", **_):
        self.query = value or ""
        self.s.mark("home")

    def on_ws_filter(self, value: str = "", **_):
        self.ws_filter = value or ""
        self.refresh()

    def on_ds_filter(self, value: str = "", **_):
        self.ds_filter = value or ""
        self.refresh()

    def on_quick(self, key: str = "", **_):
        self.quick ^= {key}
        self.refresh()

    def on_group_by(self, value: str = "group", **_):
        self.group_by = value if value in dict(GROUP_BY) else "group"
        self.collapsed = set()
        self.refresh()

    def cache_chip(self) -> str:
        """The top bar's chip: memory and disk the caches hold, of their
        limits. Opens the Caches dialog."""
        st = fc.FileCache.get().stats()
        # Counting walks the whole downloads folder: at most once a minute
        # from the top bar (a download or a trim makes the next one count).
        disk = mlflow_cache.usage(max_age=60)
        limit = disk["limit_gb"]
        ram = f'RAM {_mb(st["used_mb"])} / {_mb(st["budget_mb"])}' if st["budget_mb"] else "RAM off"
        drive = (f'Disk {h.human_size(disk["bytes"])} / {_gb(limit)}' if limit is not None
                 else f'Disk {h.human_size(disk["bytes"])}')
        tip = ((f"Memory: the files read last, kept so that going back to a workspace does not read them again -- "
                f"{st['files']} file(s), {st['used_mb']:,.0f} of {st['budget_mb']:,} MB, "
                f"{st['hits']} read(s) served from memory, {st['saved_s']:,.0f}s of reading saved."
                if st["budget_mb"] else "Memory: off, files are read again every time a workspace is loaded.")
               + f"\nDisk: the files downloaded from MLflow -- {disk['runs']} run(s), {h.human_size(disk['bytes'])}"
               + (f" of {_gb(limit)}." if limit is not None else ", no limit.")
               + "\nClick to change either.")
        over = limit is not None and disk["bytes"] > limit * mlflow_cache.GB
        return (f'<button type="button" class="chip{" off" if not st["budget_mb"] else ""}"{self.a("file_cache")} '
                f'title="{h.e(tip)}">{h.icon("save", 12)}{h.e(ram)} · '
                f'<span{" class=c-warn" if over else ""}>{h.e(drive)}</span></button>')

    def on_file_cache(self, **_):
        self.s.open_dialog(FileCacheDialog(self))

    def on_group_sort(self, value: str = "", **_):
        self.hub.config.set_group_sort(value)
        self.refresh()

    def on_sort_by(self, value: str = "", **_):
        self.hub.config.set_workspace_sort(value)
        self.refresh()

    def on_toggle_group(self, group: str = "", **_):
        self.collapsed ^= {group}
        self.refresh()

    def on_collapse_all(self, **_):
        self.collapsed = {g[0] for g in self._groups()}
        self.refresh()

    def on_expand_all(self, **_):
        self.collapsed = set()
        self.refresh()

    def on_more(self, group: str = "", **_):
        self.limits[group] = self.limits.get(group, GROUP_PAGE) + GROUP_PAGE
        self.refresh()

    def on_toggle_ws(self, id: str = "", **_):  # noqa: A002
        self.expanded ^= {id}
        self.refresh()

    # ------------------------------------------------------------------
    # groups
    # ------------------------------------------------------------------

    def on_move_ws(self, group: str = "", key: str = "", kind: str = "", **_):
        if kind == "ws" and key:
            bd.move(key, group, known_ids=[w.id for w in self.workspaces])
            self.index.reload_board()
        self.refresh()

    def on_new_group(self, **_):
        def add(values):
            bd.add_column(values.get("name", "") or "")
            self.index.reload_board()
            self.refresh()
        self.s.open_dialog(PromptDialog("Add a group", [("name", "Group name", bd.next_default_name(bd.load()))],
                                        add, submit_label="Add"))

    def on_rename_group(self, group: str = "", **_):
        column = next((c for c in bd.load()["columns"] if c["id"] == group), None)
        if column is None:
            return

        def save(values):
            bd.rename_column(group, values.get("name", "") or "")
            self.index.reload_board()
            self.refresh()
        self.s.open_dialog(PromptDialog("Rename group", [("name", "Group name", column["name"])], save))

    def on_remove_group(self, group: str = "", **_):
        board = bd.load()
        column = next((c for c in board["columns"] if c["id"] == group), None)
        if column is None:
            return
        target = bd.neighbour(board, group)
        if target is None:
            self.s.toast("The last group can't be removed -- workspaces need somewhere to be.", "warn")
            return
        count = next((len(items) for c, items in bd.layout(board, self.workspaces) if c["id"] == group), 0)
        body = (f"Its {count} workspace(s) move to \"{target['name']}\". No workspace is deleted." if count else "It is empty.")

        def yes():
            bd.remove_column(group, workspaces=self.workspaces)
            self.index.reload_board()
            self.s.toast(f"Removed \"{column['name']}\"." + (f" {count} workspace(s) moved to \"{target['name']}\"." if count else ""), "neutral")
            self.refresh()
        self.s.open_dialog(ConfirmDialog(f"Remove the group \"{column['name']}\"?", body, yes, yes_label="Remove"))

    # ------------------------------------------------------------------
    # workspaces
    # ------------------------------------------------------------------

    def _ws(self, wid):
        return self.index.workspace(wid)

    def on_fav(self, id: str = "", **_):  # noqa: A002
        self.index.set_favorite(id, not lib.is_favorite(id))
        self.refresh()

    def on_details(self, id: str = "", **_):  # noqa: A002
        from lookin.web.views.workspaces import WorkspacesDialog
        self.s.open_dialog(WorkspacesDialog(self.s, select=self._ws(id)))

    def on_new_workspace(self, group: str = "", keys=None, group_name: str = "", **_):
        self.s.open_dialog(NewWorkspaceDialog(self, group=group, keys=list(keys or []), group_name=group_name))

    def on_set_dataset(self, id: str = "", **_):  # noqa: A002
        ws = self._ws(id)
        if ws is not None:
            self.s.open_dialog(SetDatasetDialog(self, ws))

    def on_rename(self, id: str = "", **_):  # noqa: A002
        ws = self._ws(id)
        if ws is None:
            return

        def save(values):
            new_name = (values.get("name") or "").strip()
            if not new_name:
                return None

            def change(fresh):
                fresh.name = new_name
                return True
            fresh = lib.update_workspace(ws.path, change)
            if fresh is not None:
                self.after_workspace_change(fresh)
            return None
        self.s.open_dialog(PromptDialog("Rename workspace", [("name", "Name", ws.name)], save))

    def on_duplicate(self, id: str = "", **_):  # noqa: A002
        ws = self._ws(id)
        if ws is None:
            return

        def save(values):
            copy = lib.duplicate_workspace(ws, (values.get("name") or "").strip())
            if copy is None:
                return "Could not copy the workspace."
            bd.place_after(copy.id, ws.id, known_ids=[w.id for w in self.workspaces] + [copy.id])
            self.index.reload_board()
            self.after_workspace_change(copy)
            self.s.toast(f"Created {copy.label()} ({copy.id}), a copy of {ws.label()}.", "ok")
            return None
        self.s.open_dialog(PromptDialog(
            f"Duplicate {ws.label()}", [("name", "Name of the copy", lib.copy_name(ws.name))], save,
            submit_label="Duplicate",
            note="The copy has the same dataset, experiments and snapshots. Changing one never changes the other."))

    def on_delete(self, id: str = "", **_):  # noqa: A002
        ws = self._ws(id)
        if ws is None:
            return
        count = len(lib.list_snapshots(ws))

        def yes():
            if lib.delete_workspace(ws):
                self.index.remove(ws.id)
                self.s.toast(f"Deleted {ws.label()}.", "neutral")
            else:
                self.s.toast("Could not delete the workspace.", "error")
            self.refresh()
        self.s.open_dialog(ConfirmDialog(
            f"Delete {ws.label()}" + (f" and its {count} snapshot(s)?" if count else "?"),
            "The workspace directory is removed. The runs on MLflow, the dataset and the downloaded files are not touched.",
            yes))

    def on_remove_exp(self, id: str = "", name: str = "", **_):  # noqa: A002
        ws = self._ws(id)
        if ws is None:
            return
        fresh = lib.update_workspace(ws.path, lambda w: wss.remove_experiment(w, name))
        if fresh is not None:
            self.after_workspace_change(fresh)
            self.s.toast(f"Removed {name} from {ws.label()}.", "neutral")

    def after_workspace_change(self, ws) -> None:
        self.expanded.add(ws.id)
        current = self.s.current_workspace
        if current is not None and current.id == ws.id:
            self.s.current_workspace = ws
            self.s.mark("chrome")
        self.index.put(ws)
        self.s.mark("home", "dialogs")

    # ---- opening and downloading ----

    def on_open_ws(self, id: str = "", snapshot: str = "", **_):  # noqa: A002
        ws = self._ws(id)
        if ws is None:
            return
        snap = lib.load_snapshot(ws, snapshot) if snapshot else None
        missing = wss.missing_files(ws)
        link = f"./?snapshot={quote(snap.id, safe='')}" if snap is not None else f"./?workspace={quote(ws.id, safe='')}"
        if not missing:
            self.s.cmd(open=link)
            return
        self.s.open_dialog(MissingFilesDialog(self, ws, link, missing))

    def on_download(self, id: str = "", **_):  # noqa: A002
        ws = self._ws(id)
        if ws is not None:
            self.download(ws)

    def download(self, ws, then=None) -> None:
        hub = self.hub
        if ws.id in hub.downloading:
            return
        hub.downloading[ws.id] = "Starting the download..."
        hub.changed()
        self.s.busy.begin(f"Downloading {ws.label()}")
        last = {"at": 0.0}
        session = self.s

        def progress(index, count, name, done, total):
            now = time.monotonic()
            if now - last["at"] < 0.3:
                return
            last["at"] = now
            amount = f"{h.human_size(done)} of {h.human_size(total)}" if total else h.human_size(done)
            hub.downloading[ws.id] = f"Downloading {index}/{count}: {name} -- {amount}"
            hub.changed()

        def work():
            try:
                fetched, errors = wss.download(ws, progress)
                lib.update_workspace(ws.path, wss.point_at_cache)
                # What was just fetched stays, the workspace being about to open.
                mlflow_cache.trim(keep={e.mlflow_run_id for e in ws.mount.experiments if e.mlflow_run_id})
            except Exception as ex:  # noqa: BLE001
                traceback.print_exc()
                fetched, errors = 0, [str(ex)]
            finally:
                hub.downloading.pop(ws.id, None)
                session.busy.end()
            self.reload()
            hub.changed()
            if errors:
                session.toast(f"{ws.label()}: downloaded {fetched} file(s), {len(errors)} failed -- "
                              + "; ".join(errors)[:400], "error")
            else:
                session.toast(f"{ws.label()}: downloaded {fetched} file(s).", "ok")
                if then is not None:
                    then()

        threading.Thread(target=work, daemon=True).start()

    # ---- adding runs ----

    def on_drop_on_ws(self, id: str = "", kind: str = "", key: str = "", **_):  # noqa: A002
        ws = self._ws(id)
        if ws is None or not key:
            return
        if kind == "dataset":
            self.drop_dataset(ws, key)
            return
        if kind not in ("run", "csv"):
            return
        keys = [k for k in key.split("\n") if k]
        self.add_keys(ws, keys)

    def drop_dataset(self, ws, path: str) -> None:
        """A dataset dropped on a workspace becomes its dataset -- after a
        question when that replaces another one, since every experiment of
        the workspace is then scored against the new file."""
        if ws.mount.dataset_path == path:
            self.s.toast(f"{ws.label()} already uses {Path(path).name}.", "neutral")
            return
        if not ws.mount.dataset_path:
            self.set_dataset(ws, path)
            return
        self.s.open_dialog(ConfirmDialog(
            f"Replace the dataset of {ws.label()}?",
            f"It uses {Path(ws.mount.dataset_path).name}; its experiments would be scored against "
            f"{Path(path).name} instead.",
            lambda: self.set_dataset(ws, path), yes_label="Replace", danger=False))

    def set_dataset(self, ws, path: str) -> None:
        """The dataset is set now; its fingerprint (a hash of the whole
        file -- seconds for a large CSV on a network share) is computed
        behind, see hash_dataset_later."""
        def change(fresh):
            fresh.mount.dataset_path, fresh.dataset_hash = path, ""
            return True
        fresh = lib.update_workspace(ws.path, change)
        if fresh is None:
            self.s.toast(f"Could not write {ws.label()} -- was it deleted?", "error")
            return
        self.after_workspace_change(fresh)
        hash_dataset_later(fresh, path, self.index.put)
        self.s.toast(f"{fresh.label()} now uses {Path(path).name or 'no dataset'}.", "ok")

    def add_keys(self, ws, keys: list, on_done=None, group_name: str = "") -> None:
        """Add runs and CSVs to `ws`. A run's CSVs have to be known first, so
        any run whose artifacts are not listed yet is listed -- then this
        comes back round. What is added is grouped as the runs dialog's
        "Groups" says (HomeConfig.grouping); `group_name` names the group
        when everything goes in one."""
        hub = self.hub
        pending = []
        for key in keys:
            kind, uri, run_id, _ = parse_key(key)
            server = hub.servers.get(uri)
            if server is None:
                continue
            if server.needs_listing(run_id) or server.needs_run(run_id):
                pending.append((server, run_id))
        if pending:
            self.s.toast(f"Listing the artifacts of {len(pending)} run(s)...", "neutral")
            remaining = {"n": len(pending)}

            def one_done():
                remaining["n"] -= 1
                if remaining["n"] == 0:
                    with self.s.lock:
                        self.add_keys(ws, keys, on_done, group_name)
                    self.s.push({"dirty": ["home", "dialogs"]})

            for server, run_id in pending:
                server.artifacts.pop(run_id, None)
                hub.prepare_run(server, run_id, then=one_done)
            return
        direct, ambiguous, problems = [], [], []
        for key in keys:
            kind, uri, run_id, path = parse_key(key)
            server = hub.servers.get(uri)
            run = server.run_by_id(run_id) if server else None
            if run is None:
                if server is not None:
                    why = server.run_errors.get(run_id) or "not found"
                    problems.append(f"Run {run_id} on {server.name}: {why}")
                continue
            entry = server.artifacts.get(run_id, {})
            if "error" in entry:
                problems.append(f"{run.label()}: {entry['error']}")
                continue
            candidates = wss.candidates_for_run(uri, run, entry.get("csvs", []), entry.get("npzs", []))
            if kind == "csv":
                direct.extend(c for c in candidates if c.csv.path == path)
            elif not candidates:
                problems.append(f"{run.label()}: no CSV in its artifacts")
            elif len(candidates) == 1:
                direct.extend(candidates)
            else:
                ambiguous.extend(candidates)
        if ambiguous:
            self.s.open_dialog(PickCsvsDialog(self, ws, direct, ambiguous, problems, on_done, group_name))
        else:
            self.commit_add(ws, direct, problems, on_done, group_name)

    def commit_add(self, ws, candidates: list, problems: list, on_done=None, group_name: str = "") -> None:
        outcome = {}

        def change(fresh):
            outcome["result"] = wss.add_candidates(fresh, candidates, self.hub.config.dataset_param,
                                                   grouping=self.hub.config.grouping, group_name=group_name)
            return bool(outcome["result"].added)

        fresh = lib.update_workspace(ws.path, change)
        if fresh is None:
            self.s.toast(f"Could not write {ws.label()} -- was it deleted?", "error")
            self.reload()
            self.refresh()
            return
        result = outcome["result"]
        result.skipped.extend((p, "") for p in problems)
        self.after_workspace_change(fresh)
        kind = "ok" if result.added and not result.skipped else ("warn" if result.added else "error")
        self.s.toast(f"{fresh.label()}: {result.message().replace(' ()', '')}", kind)
        if on_done is not None:
            on_done()

    # ---- servers and windows ----

    def on_all_runs(self, **_):
        from lookin.web.views.mlflow_dialogs import RunsDialog
        self.s.open_dialog(RunsDialog(self.s))

    def on_all_datasets(self, **_):
        from lookin.web.render import AppActions
        AppActions(self.s).on_datasets()

    def on_refresh_server(self, uri: str = "", **_):
        self.hub.refresh(uri)

    def on_remove_server(self, uri: str = "", **_):
        from lookin.web.views.mlflow_dialogs import confirm_remove_server
        confirm_remove_server(self.s, uri)

    def on_trainhub(self, **_):
        from lookin.web.views.trainhub import TrainhubDialog
        self.s.open_dialog(TrainhubDialog(self.hub))

    def on_add_server(self, **_):
        from lookin.web.views.mlflow_dialogs import AddServerDialog
        self.s.open_dialog(AddServerDialog(self.hub))


# ---- dialogs -----------------------------------------------------------------

class NewWorkspaceDialog(Dialog):
    width = 580
    title = "New workspace"

    def __init__(self, home: HomeView, group: str = "", keys=None, group_name: str = ""):
        super().__init__()
        self.home = home
        self.group = group
        self.keys = list(keys or [])
        # The experiment group to put the keys in, when the runs dialog
        # puts everything added in one (see HomeView.add_keys).
        self.group_name = group_name
        self.name = ""
        self.dataset = ""
        self.add_keys = bool(self.keys)
        # The group the workspace goes in: the one whose + was clicked, else
        # the first. Keyed by the board column's id, never by its name --
        # two groups may share a name.
        columns = bd.load()["columns"]
        ids = [c["id"] for c in columns]
        self.group = group if group in ids else (ids[0] if ids else "")

    def body(self) -> str:
        param = self.home.hub.config.dataset_param
        add = (h.checkbox(f"Add the {len(self.keys)} selected item(s)", self.add_keys, change=self.c("add_keys"))
               if self.keys else "")
        columns = self.home.index.board["columns"]
        group = (h.select([(c["id"], c["name"]) for c in columns], self.group, change=self.c("group"), label="Group")
                 if len(columns) > 1 else "")
        return (f'<div class="form-col">{h.text_input(self.name, change=self.c("name"), enter=h.on_enter(self.target, "create_enter"), label="Name", autofocus=True)}'
                f'{group}'
                f'<label class="fld"><span class="fld-l">Dataset CSV (optional)</span><div class="row-nw">'
                f'{h.text_input(self.dataset, change=self.c("dataset"), mono=True, cls="grow")}'
                f'{h.button(icon_name="folder", act_attr=self.a("browse"), title="Browse the server")}'
                f'{h.button("Datasets…", act_attr=self.a("pick"), small=False)}</div></label>'
                f'<p class="muted small">Can be left empty: set it later in the Sources tab of the open workspace, or let the '
                f"first run added bring it (its '{h.e(param)}' parameter).</p>{add}</div>")

    def footer(self) -> str:
        return (h.button("Cancel", act_attr=self.a("close"))
                + h.button("Create", act_attr=self.a("create"))
                + h.button("Create and open", act_attr=self.a("create", open_it=True), kind="primary", icon_name="external"))

    def on_group(self, value: str = "", **_):
        self.group = value or self.group

    def on_create_enter(self, value: str = "", **_):
        self.name = value or self.name
        self.on_create()

    def on_name(self, value: str = "", **_):
        self.name = value or ""

    def on_dataset(self, value: str = "", **_):
        self.dataset = (value or "").strip()

    def on_add_keys(self, value=False, **_):
        self.add_keys = bool(value)

    def on_browse(self, **_):
        def picked(p):
            self.dataset = p
            self.refresh()
        self.session.open_dialog(FileBrowserDialog(picked, self.dataset, {".csv"}, title="Which dataset CSV?"))

    def on_pick(self, **_):
        from lookin.web.views.mlflow_dialogs import DatasetsDialog

        def picked(p):
            self.dataset = p
            self.refresh()
        self.session.open_dialog(DatasetsDialog(self.session, on_pick=picked, pick_label="Use this dataset"))

    def on_create(self, open_it=False, **_):
        if not (self.name or "").strip():
            self.error = "Enter a name."
            self.refresh()
            return
        path = self.dataset
        ws = lib.create_workspace(self.name.strip(), lib.Mount(dataset_path=path), hash_dataset=False)
        self.close()
        home = self.home
        if ws is None:
            self.session.toast("Could not create the workspace.", "error")
            return
        if self.group:
            bd.move(ws.id, self.group, known_ids=[w.id for w in home.workspaces] + [ws.id])
            home.index.reload_board()
        home.expanded.add(ws.id)
        home.index.put(ws)
        hash_dataset_later(ws, path, home.index.put)
        home.s.mark("home")
        self.session.toast(f"Created {ws.label()} ({ws.id}).", "ok")
        if self.add_keys and self.keys:
            home.add_keys(ws, self.keys, group_name=self.group_name)
        if open_it:
            # Runs added above that finish downloading later reach the open
            # tab on their own (see workspaces.follow_workspace).
            self.session.cmd(open=f"./?workspace={quote(ws.id, safe='')}")


class SetDatasetDialog(Dialog):
    width = 580

    def __init__(self, home: HomeView, ws):
        super().__init__(f"Dataset of {ws.label()}")
        self.home = home
        self.ws = ws
        self.dataset = ws.mount.dataset_path

    def body(self) -> str:
        return (f'<div class="row-nw">{h.text_input(self.dataset, change=self.c("dataset"), mono=True, cls="grow", label="")}'
                f'{h.button(icon_name="folder", act_attr=self.a("browse"), title="Browse the server")}'
                f'{h.button("Datasets…", act_attr=self.a("pick"))}</div>'
                '<p class="muted small" style="margin-top:6px">Every experiment in a workspace is scored against this one dataset.</p>')

    def footer(self) -> str:
        return h.button("Cancel", act_attr=self.a("close")) + h.button("Save", act_attr=self.a("save"), kind="primary")

    def on_dataset(self, value: str = "", **_):
        self.dataset = (value or "").strip()

    def on_browse(self, **_):
        def picked(p):
            self.dataset = p
            self.refresh()
        self.session.open_dialog(FileBrowserDialog(picked, self.dataset, {".csv"}, title="Which dataset CSV?"))

    def on_pick(self, **_):
        from lookin.web.views.mlflow_dialogs import DatasetsDialog

        def picked(p):
            self.dataset = p
            self.refresh()
        self.session.open_dialog(DatasetsDialog(self.session, on_pick=picked, pick_label="Use this dataset"))

    def on_save(self, **_):
        self.close()
        self.home.set_dataset(self.ws, self.dataset)


class MissingFilesDialog(Dialog):
    width = 540
    title = "Not downloaded yet"

    def __init__(self, home: HomeView, ws, link: str, missing: list):
        super().__init__()
        self.home = home
        self.ws = ws
        self.link = link
        self.missing = missing

    def body(self) -> str:
        size = wss.missing_bytes(self.ws)
        return (f"<p>{len(self.missing)} file(s) of {h.e(self.ws.label())} are still on the MLflow server"
                + (f" ({h.e(h.human_size(size))})." if size else ".")
                + " Download them first, or open the workspace without those experiments.</p>")

    def footer(self) -> str:
        return (h.button("Cancel", act_attr=self.a("close"))
                + f'<a class="btn" href="{h.e(self.link)}" target="_blank" rel="noopener" data-act="{h.e(self.target)}:close">Open without them</a>'
                + h.button("Download and open", act_attr=self.a("download"), kind="primary", icon_name="download"))

    def on_download(self, **_):
        self.close()
        session = self.session

        def then():
            session.open_dialog(OpenNowDialog(self.ws, self.link))

        self.home.download(self.ws, then=then)


class OpenNowDialog(Dialog):
    """After "Download and open": a browser only opens a tab in answer to
    a click it has just received, and that click was a download ago."""
    width = 440
    title = "Downloaded"

    def __init__(self, ws, link: str):
        super().__init__()
        self.ws = ws
        self.link = link

    def body(self) -> str:
        return f"<p>Everything {h.e(self.ws.label())} needs is on this machine.</p>"

    def footer(self) -> str:
        return (h.button("Later", act_attr=self.a("close"))
                + f'<a class="btn btn-primary" href="{h.e(self.link)}" target="_blank" rel="noopener" data-act="{h.e(self.target)}:close">'
                  f'{h.icon("external", 14)}<span>Open</span></a>')


class PickCsvsDialog(Dialog):
    width = 640
    title = "Which results CSVs?"

    def __init__(self, home: HomeView, ws, direct, ambiguous, problems, on_done=None, group_name: str = ""):
        super().__init__()
        self.home = home
        self.ws = ws
        self.direct = direct
        self.ambiguous = ambiguous
        self.problems = problems
        self.on_done = on_done
        self.group_name = group_name
        self.ticked: set = set()

    def body(self) -> str:
        rows = []
        current = None
        for i, c in enumerate(self.ambiguous):
            if c.run.run_id != current:
                current = c.run.run_id
                rows.append(f'<div class="subhead">{h.e(c.run.label())}</div>')
            rows.append(h.checkbox(c.csv.path, i in self.ticked, change=self.c("tick", i=i)) + "<br>")
        return (f"<p>These runs logged several. Each one you tick becomes an experiment in {h.e(self.ws.label())}.</p>"
                f'<div style="max-height:360px;overflow-y:auto">{"".join(rows)}</div>')

    def footer(self) -> str:
        return h.button("Cancel", act_attr=self.a("close")) + h.button("Add", act_attr=self.a("add"), kind="primary")

    def on_tick(self, i=0, value=False, **_):
        if value:
            self.ticked.add(int(i))
        else:
            self.ticked.discard(int(i))

    def on_add(self, **_):
        self.close()
        chosen = [c for i, c in enumerate(self.ambiguous) if i in self.ticked]
        self.home.commit_add(self.ws, self.direct + chosen, self.problems, self.on_done, self.group_name)


class FileCacheDialog(Dialog):
    """How much memory the files read last may keep (core/file_cache.py),
    and how much disk the MLflow downloads may take (core/mlflow_cache.py)."""

    width = 560
    title = "Caches"

    def __init__(self, home: HomeView):
        super().__init__()
        self.home = home
        self.error = ""

    def body(self) -> str:
        cache = fc.FileCache.get()
        st = cache.stats()
        setting = self.home.hub.config.file_cache_mb
        value = st["budget_mb"] if setting is None or st["forced"] else setting
        note = ("Set by `lookin web --cache-mb` when this server was started: a change here is saved but "
                "applies at the next start without that option." if st["forced"] else
                f"Empty for the default ({fc.default_mb():,} MB on this machine), 0 to keep nothing.")
        lines = (f'<div class="subhead">Memory</div>'
                 f'<p class="small">The dataset and results CSVs and the embeddings files read last stay in memory, '
                 f'so going back to a workspace does not read them again. A file changed on disk is always read '
                 f'again. One cache for the whole server: every tab and every person on it.</p>'
                 f'<p class="small mono">{st["files"]} file(s) · {st["used_mb"]:,.0f} of {st["budget_mb"]:,} MB used · '
                 f'{st["hits"]} read(s) from memory, {st["misses"]} from disk · {st["saved_s"]:,.0f}s of reading saved</p>')
        disk = mlflow_cache.usage()
        gb_setting = self.home.hub.config.download_cache_gb
        limit = disk["limit_gb"]
        gb_value = limit if disk["forced"] else gb_setting
        used = f'{disk["runs"]} run(s) · {h.human_size(disk["bytes"])}'
        used += f" of {_gb(limit)} used" if limit is not None else " · no limit"
        over = ""
        if limit is not None and disk["bytes"] > limit * mlflow_cache.GB:
            over = (" · over the limit: what is left is open in a tab or being downloaded, "
                    "and goes once it is not")
        gb_note = ("Set by `lookin web --download-cache-gb` when this server was started: a change here is saved "
                   "but applies at the next start without that option." if disk["forced"] else
                   "Empty for no limit (the default): nothing is ever deleted. 0 keeps only what is open. "
                   "A smaller limit applies at once.")
        downloads = (f'<div class="subhead">Downloads</div>'
                     f'<p class="small">The files downloaded from MLflow stay on this machine\'s disk '
                     f'({h.e(str(mlflow_cache.artifacts_dir()))}). Past the limit, the runs used least recently are '
                     f'deleted -- never those of a workspace open in a tab or loaded by an agent -- and downloaded again when a workspace '
                     f'needs them, which takes the server being reachable.</p>'
                     f'<p class="small mono">{h.e(used)}{h.e(over)}</p>')
        error = f'<div class="small" style="color:var(--err-ink)">{h.e(self.error)}</div>' if self.error else ""
        return (f'{lines}<form class="form-col" id="{self.id}-f"{self.submit("save")}>'
                f'{h.text_input("" if setting is None else value, name="mb", label="Memory for the cache (MB)", type_="number", width="160px", autofocus=True)}'
                f'<p class="muted small">{h.e(note)}</p>'
                f'{downloads}'
                f'{h.text_input("" if gb_value is None else f"{gb_value:g}", name="gb", label="Disk for the downloads (GB)", type_="number", width="160px", extra=DECIMAL_FIELD)}'
                f'<p class="muted small">{h.e(gb_note)}</p>{error}</form>')

    def footer(self) -> str:
        return (h.button("Empty the memory now", act_attr=self.a("clear"), icon_name="trash")
                + '<span class="sp"></span>' + h.button("Close", act_attr=self.a("close"))
                + f'<button type="submit" form="{self.id}-f" class="btn btn-primary"><span>Save</span></button>')

    def on_save(self, mb: str = "", gb: str = "", **_):
        text, gb_text = str(mb or "").strip(), str(gb or "").strip()
        try:
            value = None if not text else int(float(text))
        except ValueError:
            return self._refuse("A number of MB for the memory, or empty for the default.")
        try:
            gb_value = None if not gb_text else float(gb_text)
        except ValueError:
            return self._refuse("A number of GB for the downloads, or empty for the default.")
        if (value is not None and value < 0) or (gb_value is not None and gb_value < 0):
            return self._refuse("0 or more.")
        self.home.hub.config.set_file_cache_mb(value)
        fc.apply_setting(value)
        self.home.hub.config.set_download_cache_gb(gb_value)
        mlflow_cache.apply_limit_setting(gb_value)
        mlflow_cache.trim_in_background()
        self.close()
        self.home.refresh()
        self.home.s.mark("chrome")

    def _refuse(self, message: str) -> None:
        self.error = message
        self.refresh()

    def on_clear(self, **_):
        fc.FileCache.get().clear()
        self.home.s.toast("The file cache is empty.", "neutral")
        self.refresh()
        self.home.refresh()
        self.home.s.mark("chrome")
