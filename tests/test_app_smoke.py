def test_application_imports_and_exposes_core_routes():
    from app.main import app

    paths = {route.path for route in app.routes}
    assert "/" in paths
    assert "/api/chat" in paths
    assert "/api/memory/{memory_id}" in paths
