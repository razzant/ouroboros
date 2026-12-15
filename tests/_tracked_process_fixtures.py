"""Containment observations for process doubles (no signal, census or real child)."""
from ouroboros.tools import shell_process


def fake_tree_read(monkeypatch, proc, *, remains):
    """A unit double's explicit containment measurement, independent of poll()."""
    read = shell_process._tree_remains
    monkeypatch.setattr(shell_process, "_tree_remains", lambda child, **kw: remains if child is proc else read(child, **kw))
