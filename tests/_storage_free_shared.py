"""Synchronization shared by Free preview and cleanup tests."""


def _join(owner):
    thread = owner._thread
    if thread is not None:
        thread.join(timeout=60)
        assert not thread.is_alive()
