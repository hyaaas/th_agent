"""Token 预算工具。

计数优先使用 tiktoken；模型不受支持或依赖缺失时，使用保守的中英混合估算。
估算值用于预算治理，不替代供应商最终 usage 统计。
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Iterable, Mapping, Any


_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_LATIN_RE = re.compile(r"[A-Za-z0-9_]+")


@dataclass(frozen=True)
class BudgetResult:
    included: dict[str, str]
    dropped: tuple[str, ...]
    used_tokens: int
    available_tokens: int


class TokenBudgetManager:
    """为模型输入预留输出空间，并按优先级分配附加上下文预算。"""

    def __init__(
        self,
        context_window_tokens: int = 32768,
        max_output_tokens: int = 4096,
        reserve_tokens: int = 1024,
        tokenizer_model: str = "gpt-4o",
    ) -> None:
        if context_window_tokens <= 0:
            raise ValueError("context_window_tokens 必须大于 0")
        if max_output_tokens < 0 or reserve_tokens < 0:
            raise ValueError("输出预算和安全余量不能为负数")
        if max_output_tokens + reserve_tokens >= context_window_tokens:
            raise ValueError("输出预算与安全余量必须小于上下文窗口")
        self.context_window_tokens = context_window_tokens
        self.max_output_tokens = max_output_tokens
        self.reserve_tokens = reserve_tokens
        self.tokenizer_model = tokenizer_model
        self._encoding = None
        try:
            import tiktoken
            self._encoding = tiktoken.encoding_for_model(tokenizer_model)
        except Exception:
            self._encoding = None

    @property
    def input_budget(self) -> int:
        return self.context_window_tokens - self.max_output_tokens - self.reserve_tokens

    def count_text(self, text: str) -> int:
        if not text:
            return 0
        if self._encoding is not None:
            try:
                return len(self._encoding.encode(text))
            except Exception:
                pass
        # CJK 字符通常接近一个 token；拉丁字母/数字按约 4 字符一个 token 估算。
        cjk = len(_CJK_RE.findall(text))
        latin_chars = len(text) - cjk
        return cjk + math.ceil(latin_chars / 4)

    def count_messages(self, messages: Iterable[Any]) -> int:
        """估算消息正文、工具调用参数和多模态占位的 Token 成本。"""
        total = 0
        for message in messages or []:
            if isinstance(message, Mapping):
                content = message.get("content", "")
                tool_calls = message.get("tool_calls") or []
                additional = message.get("additional_kwargs") or {}
            else:
                content = getattr(message, "content", "")
                tool_calls = getattr(message, "tool_calls", None) or []
                additional = getattr(message, "additional_kwargs", None) or {}

            total += 4  # role / message framing overhead
            if isinstance(content, str):
                total += self.count_text(content)
            elif isinstance(content, list):
                text_parts = []
                media_parts = 0
                for part in content:
                    if isinstance(part, dict):
                        if part.get("text"):
                            text_parts.append(str(part["text"]))
                        elif part.get("type") in {"image", "image_url"}:
                            # 图像成本由模型分辨率和 detail 决定，使用保守占位估算。
                            media_parts += 1024
                    else:
                        text_parts.append(str(part))
                total += self.count_text(" ".join(text_parts)) + media_parts
            else:
                total += self.count_text(str(content or ""))

            if tool_calls:
                try:
                    total += self.count_text(json.dumps(tool_calls, ensure_ascii=False, default=str))
                except (TypeError, ValueError):
                    total += self.count_text(str(tool_calls))
            if additional:
                function_call = additional.get("function_call")
                if function_call:
                    total += self.count_text(json.dumps(function_call, ensure_ascii=False, default=str))
        return total

    def truncate(self, text: str, max_tokens: int, suffix: str = "\n…（内容已按上下文预算截断）") -> str:
        if max_tokens <= 0:
            return ""
        if self.count_text(text) <= max_tokens:
            return text
        if not text:
            return text
        low, high = 0, len(text)
        best = ""
        while low <= high:
            mid = (low + high) // 2
            candidate = text[:mid].rstrip() + suffix
            if self.count_text(candidate) <= max_tokens:
                best = candidate
                low = mid + 1
            else:
                high = mid - 1
        return best or self.truncate(text, max_tokens, suffix="…")

    def allocate(
        self,
        segments: Iterable[Mapping[str, Any]],
        fixed_tokens: int = 0,
    ) -> BudgetResult:
        """按 priority 降序分配预算；required 段优先，其余段超额时截断或丢弃。"""
        remaining = max(0, self.input_budget - max(0, fixed_tokens))
        included: dict[str, str] = {}
        dropped: list[str] = []
        used = 0
        ordered = sorted(
            list(segments),
            key=lambda item: (bool(item.get("required", False)), int(item.get("priority", 0))),
            reverse=True,
        )
        for segment in ordered:
            name = str(segment["name"])
            content = str(segment.get("content", "") or "").strip()
            if not content:
                continue
            cost = self.count_text(content)
            if cost <= remaining:
                included[name] = content
                remaining -= cost
                used += cost
                continue
            if segment.get("required", False) and remaining > 0:
                truncated = self.truncate(content, remaining)
                if truncated:
                    included[name] = truncated
                    used += self.count_text(truncated)
                    remaining = 0
                else:
                    dropped.append(name)
            else:
                dropped.append(name)
        return BudgetResult(included, tuple(dropped), used, remaining)
