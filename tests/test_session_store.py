from app.core.session_store import SessionStore


def test_session_store_persists_and_isolates_users(tmp_path):
    db_path = tmp_path / "sessions.sqlite3"
    first = SessionStore(db_path)
    session = first.create("alice")

    reopened = SessionStore(db_path)
    assert reopened.exists("alice", session["session_id"])
    assert not reopened.exists("bob", session["session_id"])
    assert reopened.is_active("alice", session["session_id"])


def test_session_end_is_idempotent(tmp_path):
    store = SessionStore(tmp_path / "sessions.sqlite3")
    session = store.create("alice")
    session_id = session["session_id"]

    assert store.mark_ended("alice", session_id)
    assert not store.mark_ended("alice", session_id)
    assert store.exists("alice", session_id)
    assert not store.is_active("alice", session_id)
    assert store.list("alice")[0]["status"] == "ended"
