from app.context.token_budget import TokenBudgetManager


def test_token_budget_reserves_output_and_safety_margin():
    manager = TokenBudgetManager(
        context_window_tokens=2048,
        max_output_tokens=512,
        reserve_tokens=256,
    )
    assert manager.input_budget == 1280


def test_truncate_respects_token_limit():
    manager = TokenBudgetManager(
        context_window_tokens=2048,
        max_output_tokens=512,
        reserve_tokens=256,
    )
    source = "这是一个用于验证上下文截断功能的中文文本。" * 100
    result = manager.truncate(source, 40)
    assert result
    assert manager.count_text(result) <= 40
    assert len(result) < len(source)


def test_allocate_prioritizes_required_context_and_drops_low_priority():
    manager = TokenBudgetManager(
        context_window_tokens=2048,
        max_output_tokens=512,
        reserve_tokens=256,
    )
    segments = [
        {"name": "memory", "content": "长期记忆 " * 100, "priority": 10},
        {"name": "working", "content": "当前目标", "priority": 100, "required": True},
        {"name": "retrieval", "content": "检索关键词 " * 300, "priority": 80},
    ]
    result = manager.allocate(segments, fixed_tokens=manager.input_budget - 40)
    assert "working" in result.included
    assert result.used_tokens <= 40
    assert result.dropped
