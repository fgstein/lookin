"""The notes of the whole library, in one place: pages that belong to no
workspace (a wiki shared by everyone on the library), and every workspace's
own notes (core/notes.py), read and written without opening the workspace.

    <library-root>/wiki/<page-id>.md

A page is Markdown, like a workspace's notes; its title is its first
heading. Any note -- a page or a workspace's -- can point at another one:

    [[ws:lkw-dv6692]]        a link to that workspace's notes
    [[page:conventions]]     a link to a page
    ![[ws:lkw-dv6692]]       on a line of its own: that note, shown in place
    ![[page:conventions]]

A workspace may also be named by its name instead of its id
(``[[ws:baseline sweep]]``) -- convenient to type, and broken by a rename,
which an id is not. A reference is resolved when the note is shown, so an
included note is always the current one; one that cannot be resolved is
shown as such rather than dropped, and an inclusion never goes deeper than
MAX_DEPTH nor into a note already being shown (a note including itself).

The Home page's Notes window shows and edits all of it; an agent reads and
writes it over MCP (core/agent_tools.py, core/agent_actions.py).
"""
from __future__ import annotations

import html
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from lookin.core import fileio
from lookin.core import library as lib
from lookin.core import markdown_lite as md
from lookin.core import notes as nt

WIKI_DIR = "wiki"
PAGE_SUFFIX = ".md"
# Kinds of note -- keys of a reference, compared in code and written in
# the notes themselves: never renamed.
KIND_PAGE = "page"
KIND_WORKSPACE = "ws"
KINDS = (KIND_PAGE, KIND_WORKSPACE)
# How deep an inclusion may nest (a note included in a note included...).
MAX_DEPTH = 3
# A page id: what the file is called. Lowercase words and dashes.
PAGE_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
REFERENCE = re.compile(r"(!?)\\?\[\\?\[\s*(page|ws)\s*:\s*([^\]\\]+?)\s*\\?\]\\?\]")
INCLUDE_LINE = re.compile(r"^\s*!\\?\[\\?\[\s*(page|ws)\s*:\s*([^\]\\]+?)\s*\\?\]\\?\]\s*$")
# The href a reference is rendered as: the page's click handler opens it in
# the Notes window (static/js/notes.js), a plain "#" link elsewhere.
HREF_PREFIX = "#lookin-note:"
TITLE = re.compile(r"^\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$")


def wiki_dir(root=None) -> Path:
    return (Path(root) if root is not None else lib.library_root()) / WIKI_DIR


def _title_of(text: str, fallback: str) -> str:
    for line in (text or "").splitlines():
        m = TITLE.match(line)
        if m and m.group(1).strip():
            return md.to_plain(m.group(1)).strip() or fallback
    return fallback


def slug(title: str) -> str:
    """A page id from a title: 'Labelling conventions' -> 'labelling-conventions'."""
    text = re.sub(r"[^a-z0-9]+", "-", (title or "").lower()).strip("-")
    return (text or "page")[:64].strip("-") or "page"


@dataclass
class Note:
    kind: str           # KIND_PAGE or KIND_WORKSPACE
    id: str             # the page id, or the workspace id
    title: str
    text: Optional[str]  # None: a workspace with no notes yet
    modified: float = 0.0
    workspace: object = None

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.id}"


# ---- pages ---------------------------------------------------------------------

def _page_path(page_id: str, root=None) -> Path:
    if not PAGE_ID.match(page_id or ""):
        raise ValueError(f"{page_id!r} is not a page id: lowercase letters, digits and dashes.")
    return wiki_dir(root) / f"{page_id}{PAGE_SUFFIX}"


def list_pages(root=None) -> list:
    """Every page, most recently changed first."""
    folder = wiki_dir(root)
    if not folder.is_dir():
        return []
    out = []
    for path in folder.glob(f"*{PAGE_SUFFIX}"):
        page_id = path.stem
        if not PAGE_ID.match(page_id):
            continue
        try:
            text = path.read_text(encoding="utf-8")
            modified = path.stat().st_mtime
        except OSError:
            continue
        out.append(Note(KIND_PAGE, page_id, _title_of(text, page_id), text, modified))
    out.sort(key=lambda n: -n.modified)
    return out


def read_page(page_id: str, root=None) -> Optional[Note]:
    path = _page_path(page_id, root)
    try:
        text = path.read_text(encoding="utf-8")
        return Note(KIND_PAGE, page_id, _title_of(text, page_id), text, path.stat().st_mtime)
    except (OSError, FileNotFoundError):
        return None


def write_page(page_id: str, text: str, root=None) -> Note:
    path = _page_path(page_id, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = (text or "").rstrip() + "\n"
    with fileio.locked(path):
        fileio.atomic_write_text(path, text)
    return read_page(page_id, root)


def create_page(title: str, text: str = "", root=None) -> Note:
    """A new page named after `title`, with an id no other page has."""
    base = slug(title)
    page_id, n = base, 2
    while _page_path(page_id, root).exists():
        page_id = f"{base[:60]}-{n}"
        n += 1
    body = text if text.strip() else f"# {title.strip() or page_id}\n\n"
    if not _title_of(body, ""):
        body = f"# {title.strip() or page_id}\n\n{body}"
    return write_page(page_id, body, root)


def delete_page(page_id: str, root=None) -> bool:
    path = _page_path(page_id, root)
    try:
        path.unlink()
        return True
    except FileNotFoundError:
        return False


# ---- workspaces' notes ----------------------------------------------------------

def find_workspace(ref: str, workspaces: Optional[list] = None):
    """A workspace by its id, else by its name (case-insensitive); None."""
    workspaces = lib.list_workspaces() if workspaces is None else workspaces
    ref = (ref or "").strip()
    for w in workspaces:
        if w.id == ref:
            return w
    lowered = ref.lower()
    for w in workspaces:
        if w.label().lower() == lowered or (w.name or "").lower() == lowered:
            return w
    return None


def workspace_note(workspace) -> Note:
    text = nt.read(workspace)
    return Note(KIND_WORKSPACE, workspace.id, workspace.label(), text, nt.stamp(workspace), workspace)


def list_workspace_notes(workspaces: Optional[list] = None, with_empty: bool = True) -> list:
    """Every workspace's note, the ones written most recently first, then
    (with_empty) the workspaces with none yet."""
    workspaces = lib.list_workspaces() if workspaces is None else workspaces
    notes = [workspace_note(w) for w in workspaces]
    written = sorted([n for n in notes if n.text is not None], key=lambda n: -n.modified)
    return written + ([n for n in notes if n.text is None] if with_empty else [])


def write_workspace_note(workspace, text: str) -> Note:
    nt.write(workspace, text)
    return workspace_note(workspace)


# ---- resolving and showing ---------------------------------------------------------

def resolve(kind: str, ref: str, workspaces: Optional[list] = None, root=None) -> Optional[Note]:
    """The note a reference names, or None."""
    if kind == KIND_PAGE:
        try:
            return read_page(ref.strip(), root)
        except ValueError:
            return None
    if kind == KIND_WORKSPACE:
        w = find_workspace(ref, workspaces)
        return workspace_note(w) if w is not None else None
    return None


def references(text: str) -> list:
    """[(kind, ref, included)] of every reference in `text`, in order."""
    return [(m.group(2), m.group(3).strip(), bool(m.group(1))) for m in REFERENCE.finditer(text or "")]


def _links(text: str, workspaces, root) -> str:
    """Inline references as Markdown links (the label is the note's title)."""
    def link(m):
        kind, ref = m.group(2), m.group(3).strip()
        note = resolve(kind, ref, workspaces, root)
        if note is None:
            return f"*{md.escape(f'[{kind}:{ref}] (not found)')}*"
        return f"[{md.escape(note.title)}]({HREF_PREFIX}{kind}:{note.id})"
    return REFERENCE.sub(link, text)


def to_html(text: str, workspaces: Optional[list] = None, root=None, _seen: tuple = (), _depth: int = 0) -> str:
    """A note as HTML, references resolved: a link opens the note it names,
    an inclusion shows that note in place, framed and titled."""
    workspaces = lib.list_workspaces() if workspaces is None else workspaces
    out, chunk = [], []

    def flush():
        if chunk:
            out.append(md.to_html(_links("\n".join(chunk), workspaces, root)))
            chunk.clear()

    for line in (text or "").splitlines():
        m = INCLUDE_LINE.match(line)
        if not m:
            chunk.append(line)
            continue
        flush()
        kind, ref = m.group(1), m.group(2).strip()
        note = resolve(kind, ref, workspaces, root)
        if note is None:
            out.append(f'<div class="wiki-inc wiki-missing">Included note not found: {html.escape(kind)}:'
                       f'{html.escape(ref)}</div>')
            continue
        head = (f'<div class="wiki-inc-h"><a href="{html.escape(HREF_PREFIX + note.key)}">'
                f'{html.escape(note.title)}</a></div>')
        if note.key in _seen or _depth >= MAX_DEPTH:
            body = '<p><i>Not shown again here: this note is already included above.</i></p>' \
                if note.key in _seen else '<p><i>Included too deep to show -- open it.</i></p>'
        elif not (note.text or "").strip():
            body = "<p><i>No notes yet.</i></p>"
        else:
            body = to_html(note.text, workspaces, root, _seen + (note.key,), _depth + 1)
        out.append(f'<div class="wiki-inc">{head}{body}</div>')
    flush()
    return "".join(out)


def expanded_markdown(text: str, workspaces: Optional[list] = None, root=None, _seen: tuple = (),
                      _depth: int = 0) -> str:
    """A note as Markdown with its inclusions written out (for an agent,
    or a download): each included note under a quote of its title."""
    workspaces = lib.list_workspaces() if workspaces is None else workspaces
    lines = []
    for line in (text or "").splitlines():
        m = INCLUDE_LINE.match(line)
        if not m:
            lines.append(line)
            continue
        note = resolve(m.group(1), m.group(2).strip(), workspaces, root)
        if note is None or note.key in _seen or _depth >= MAX_DEPTH:
            lines.append(line)
            continue
        lines.append(f"> Included: {note.title} ({note.key})")
        lines.append("")
        lines.append(expanded_markdown(note.text or "", workspaces, root, _seen + (note.key,), _depth + 1))
        lines.append("")
    return "\n".join(lines)


def backlinks(target_key: str, workspaces: Optional[list] = None, root=None) -> list:
    """The notes that point at `target_key` ("ws:<id>" or "page:<id>"):
    [(Note, included)]."""
    workspaces = lib.list_workspaces() if workspaces is None else workspaces
    kind, _, target_id = target_key.partition(":")
    out = []
    for note in list_pages(root) + list_workspace_notes(workspaces, with_empty=False):
        if note.key == target_key:
            continue
        for k, ref, included in references(note.text or ""):
            if k != kind:
                continue
            hit = (ref == target_id if kind == KIND_PAGE
                   else getattr(find_workspace(ref, workspaces), "id", None) == target_id)
            if hit:
                out.append((note, included))
                break
    return out
