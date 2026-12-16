from app.memory.memory_store import SQLiteMemoryStore


def test_memory_store_persists_and_isolates_users(tmp_path):
    db_path = tmp_path / "memories.sqlite3"
    store = SQLiteMemoryStore(db_path)
    memory_id = store.add(
        "用户偏好使用中文，并希望回答直接、准确。",
        "alice",
        "preference",
        memory_key="response_style",
        confidence=0.95,
    )

    reopened = SQLiteMemoryStore(db_path)
    assert reopened.get_all("alice")[0]["id"] == memory_id
    assert reopened.search("中文回答", "alice", k=5)
    assert reopened.search("中文回答", "bob", k=5) == []


def test_same_memory_key_updates_existing_fact(tmp_path):
    store = SQLiteMemoryStore(tmp_path / "memories.sqlite3")
    first_id = store.add("用户使用中文", "alice", memory_key="language")
    second_id = store.add("用户希望使用简体中文", "alice", memory_key="language")

    items = store.get_all("alice")
    assert first_id == second_id
    assert len(items) == 1
    assert items[0]["value"] == "用户希望使用简体中文"


def test_memory_delete_is_scoped_to_user(tmp_path):
    store = SQLiteMemoryStore(tmp_path / "memories.sqlite3")
    memory_id = store.add("用户是 Java 开发工程师", "alice", memory_key="occupation")
    assert not store.delete(memory_id, "bob")
    assert store.delete(memory_id, "alice")
    assert store.get_all("alice") == []
