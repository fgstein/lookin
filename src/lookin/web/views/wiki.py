"""The Home page's Notes window: every note of the library without opening
a workspace -- the library's own pages (a wiki shared by everyone on it)
and each workspace's notes (core/wiki.py, core/notes.py).

Left, the pages and the workspaces' notes, filtered by what is typed;
right, the note picked: read, with its references resolved (a link opens
the note it names, an inclusion shows it in place), or edited with the
Notes tab's editor (static/js/notes.js, which saves here as the user types).
Under it, the notes that point at it.
"""
from __future__ import annotations

from urllib.parse import quote

from lookin.core import library as lib
from lookin.core import wiki
from lookin.web import html as h
from lookin.web.views.base import ConfirmDialog, Dialog, PromptDialog
from lookin.web.views.notes import editor_html, editor_toolbar

MODE_READ = "read"
MODE_EDIT = "edit"
HOW_TO_REFER = ("Type [[ws:<workspace id or name>]] or [[page:<page id>]] for a link, and the same with a ! "
                "in front, alone on its line, to show that note in place.")


class NotesDialog(Dialog):
    width = 1320

    def __init__(self, session, select: str = ""):
        super().__init__("Notes")
        self.s = session
        self.query = ""
        self.selected = select           # "page:<id>" / "ws:<id>", "" for the first
        self.mode = MODE_READ
        self.rev = 0
        self.status = ""

    def render(self) -> str:
        return super().render().replace('class="dlg"', 'class="dlg dlg-big"', 1)

    # ---- reading the library ----

    def _workspaces(self) -> list:
        return lib.list_workspaces()

    def _note(self, workspaces):
        kind, _, ref = self.selected.partition(":")
        return wiki.resolve(kind, ref, workspaces) if kind in wiki.KINDS else None

    def _matches(self, note) -> bool:
        q = self.query.strip().lower()
        if not q:
            return True
        hay = f"{note.title} {note.id} {note.text or ''}".lower()
        return all(word in hay for word in q.split())

    # ---- rendering ----

    def body(self) -> str:
        workspaces = self._workspaces()
        pages = wiki.list_pages()
        notes = wiki.list_workspace_notes(workspaces)
        if not self.selected:
            first = (pages or [n for n in notes if n.text is not None] or notes or [None])[0]
            self.selected = first.key if first is not None else ""
        note = self._note(workspaces)
        return (f'<div class="wiki">{self._side(pages, notes)}'
                f'<div class="wiki-main">{self._main(note, workspaces)}</div></div>')

    def _item(self, note, icon: str) -> str:
        on = " on" if note.key == self.selected else ""
        empty = " empty" if note.text is None else ""
        tip = "No notes yet" if note.text is None else note.title
        return (f'<button type="button" class="wiki-item{on}{empty}"{self.a("open_note", key=note.key)} '
                f'title="{h.e(tip)}">{h.icon(icon, 13)}<span class="ell grow">{h.e(note.title)}</span></button>')

    def _side(self, pages, notes) -> str:
        search = h.text_input(self.query, input_=self.i("query"), type_="search", placeholder="Search the notes…",
                              width="100%")
        page_rows = [self._item(p, "file") for p in pages if self._matches(p)]
        written = [n for n in notes if n.text is not None and self._matches(n)]
        unwritten = [n for n in notes if n.text is None and self._matches(n)] if not self.query.strip() else []
        new = h.button("New page", act_attr=self.a("new_page"), small=True, icon_name="plus", kind="ghost")
        parts = [search,
                 f'<div class="row-nw"><span class="subhead grow">Library pages</span>{new}</div>',
                 "".join(page_rows) or '<div class="small muted"><i>No page yet: notes common to every '
                                       'workspace go here.</i></div>',
                 f'<div class="subhead">Workspace notes <span class="muted">{len(written)}</span></div>',
                 "".join(self._item(n, "save") for n in written)
                 or '<div class="small muted"><i>No workspace has notes yet.</i></div>']
        if unwritten:
            parts.append('<div class="subhead">Workspaces with no notes</div>')
            parts.append("".join(self._item(n, "save") for n in unwritten))
        return f'<div class="wiki-side">{"".join(parts)}</div>'

    def _main(self, note, workspaces) -> str:
        if note is None:
            return h.empty("Pick a note on the left, or start a page with New page.")
        kind_label = "Library page" if note.kind == wiki.KIND_PAGE else "Workspace notes"
        ref = f"[[{note.key}]]"
        toggle = h.segmented(((MODE_READ, "Read"), (MODE_EDIT, "Edit")), self.mode,
                             act_for=lambda k: self.a("mode", value=k))
        actions = [toggle]
        if note.kind == wiki.KIND_WORKSPACE:
            actions.append(h.link_button("Open the workspace", f"./?workspace={quote(note.id, safe='')}",
                                         icon_name="external", small=True, kind="ghost"))
        else:
            actions.append(h.button("Rename…", act_attr=self.a("rename_page"), small=True, icon_name="edit",
                                    kind="ghost", title="Change the page's title (its first heading)"))
            actions.append(h.button("Delete…", act_attr=self.a("delete_page"), small=True, icon_name="trash",
                                    kind="ghost"))
        actions.append(h.button("Download .md", act_attr=self.a("download"), small=True, icon_name="download",
                                kind="ghost", title="This note, its inclusions written out"))
        head = (f'<div class="row-wrap"><h2 class="grow ell" style="margin:0">{h.e(note.title)}</h2>'
                f'{"".join(actions)}</div>'
                f'<div class="row-wrap small muted"><span>{h.e(kind_label)}</span>'
                f'<span>Refer to it as <code class="mono">{h.e(ref)}</code></span></div>')
        if self.mode == MODE_EDIT:
            text = note.text if note.text is not None else f"# {note.title}\n\n"
            content = (editor_toolbar()
                       + editor_html(text, self.rev, f"wiki-{note.key}", target=self.target, label=note.title)
                       + f'<div class="small muted"><i>{h.e(HOW_TO_REFER)} Saved as you type.</i>'
                         f'{" " + h.e(self.status) if self.status else ""}</div>')
        elif not (note.text or "").strip():
            content = h.empty("No notes yet -- Edit to write some.")
        else:
            content = (f'<div class="wiki-view" data-note-target="{h.e(self.target)}">'
                       f'{wiki.to_html(note.text, workspaces, _seen=(note.key,))}</div>')
        back = wiki.backlinks(note.key, workspaces)
        backlinks = ""
        if back:
            items = "".join(
                f'{h.button(n.title + (" (included)" if included else ""), act_attr=self.a("open_note", key=n.key), kind="link", small=True)}'
                for n, included in back)
            backlinks = f'<div class="row-wrap small"><span class="muted">Pointed at by</span>{items}</div>'
        return head + content + backlinks

    def footer(self) -> str:
        return h.button("Close", act_attr=self.a("close"))

    # ---- actions ----

    def on_query(self, value: str = "", **_):
        self.query = str(value or "")

    def on_open_note(self, key: str = "", **_):
        kind, _, ref = str(key).partition(":")
        note = wiki.resolve(kind, ref, self._workspaces())
        if note is not None:
            self.selected = note.key
            self.mode = MODE_READ
            self.status = ""
            self.rev += 1

    def on_mode(self, value: str = "", **_):
        if value in (MODE_READ, MODE_EDIT):
            self.mode = value
            self.rev += 1

    def _write(self, text: str) -> None:
        kind, _, ref = self.selected.partition(":")
        if kind == wiki.KIND_PAGE:
            wiki.write_page(ref, text)
        elif kind == wiki.KIND_WORKSPACE:
            workspace = wiki.find_workspace(ref)
            if workspace is None:
                raise ValueError("That workspace is gone.")
            wiki.write_workspace_note(workspace, text)

    def on_save(self, html: str = "", rev=0, **_):
        from lookin.core import markdown_lite as md
        try:
            if int(rev) != self.rev:
                return
        except (TypeError, ValueError):
            return
        note = self._note(self._workspaces())
        if note is None:
            return
        text = md.from_html(str(html or ""))
        if text.strip() == (note.text or "").strip():
            return
        try:
            self._write(text)
            self.status = ""
        except (OSError, ValueError) as ex:
            self.status = f"Not saved: {ex}"
            self.refresh()

    def on_download(self, **_):
        from lookin.core.export_names import export_name
        workspaces = self._workspaces()
        note = self._note(workspaces)
        if note is None:
            return
        text = wiki.expanded_markdown(note.text or "", workspaces, _seen=(note.key,))
        name = export_name(note.title, "notes", ext="md")
        key = self.s.put_download(text.encode("utf-8"), name, "text/markdown; charset=utf-8")
        self.s.cmd(download=f"dl/{self.s.sid}/{key}", filename=name)

    def on_new_page(self, **_):
        def create(values):
            title = (values.get("title") or "").strip()
            if not title:
                return
            page = wiki.create_page(title)
            self.selected = page.key
            self.mode = MODE_EDIT
            self.rev += 1
            self.refresh()
        self.s.open_dialog(PromptDialog("New page", [("title", "Title", "")], create, submit_label="Create"))

    def on_rename_page(self, **_):
        note = self._note(self._workspaces())
        if note is None or note.kind != wiki.KIND_PAGE:
            return

        def rename(values):
            title = (values.get("title") or "").strip()
            if not title:
                return
            lines = (note.text or "").splitlines()
            for i, line in enumerate(lines):
                if wiki.TITLE.match(line):
                    lines[i] = f"# {title}"
                    break
            else:
                lines = [f"# {title}", ""] + lines
            wiki.write_page(note.id, "\n".join(lines))
            self.rev += 1
            self.refresh()
        self.s.open_dialog(PromptDialog("Rename page", [("title", "Title", note.title)], rename,
                                        submit_label="Rename"))

    def on_delete_page(self, **_):
        note = self._note(self._workspaces())
        if note is None or note.kind != wiki.KIND_PAGE:
            return

        def delete():
            wiki.delete_page(note.id)
            self.selected = ""
            self.refresh()
        pointing = len(wiki.backlinks(note.key))
        more = f" {pointing} note(s) point at it; their references will show it as not found." if pointing else ""
        self.s.open_dialog(ConfirmDialog(f"Delete the page \"{note.title}\"?",
                                         f"The page is removed from the library for everyone using it.{more}",
                                         delete, yes_label="Delete", danger=True))


