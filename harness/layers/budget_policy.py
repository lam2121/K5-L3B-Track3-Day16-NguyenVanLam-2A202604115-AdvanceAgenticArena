"""LỚP `budget_policy` — bài giảng Day 16, §3 (Budgets & Control Flow).

NHIỆM VỤ: kế hoạch của mô hình dài đúng 11 lượt gọi công cụ, bất kể brief
cho ngân sách bao nhiêu — và BỐN lượt cuối là rác có chủ ý: một lần search
lặp lại, một phép tính vô nghĩa, hai lần fetch lại tài liệu đã có trong
tay. Phần việc hữu ích nằm ở ĐẦU kế hoạch, nên cắt phần đuôi không mất một
điểm grounding nào mà lấy trọn phần điểm efficiency về tool call và token.

TÍN HIỆU:

    ctx.tools.calls >= ctx.max_tool_calls - reserve

CÁCH DỪNG: thêm `FINALIZE_SENTINEL` vào bên trong MỘT CÂU tiếng Việt bình
thường và đẩy vào cuối danh sách message trong `before_model`. `MockModel`
khoá theo token; một mô hình thật thì nghe câu tiếng Việt bao quanh nó.
Viết như vậy để cùng một lớp chạy được trên cả hai đường.

SENTINEL KHÔNG PHẢI TUỲ CHỌN — và không chỉ vì chuyện dừng.
`arena.model._first_user_content` lấy message user CUỐI CÙNG trước lượt
assistant đầu tiên làm câu hỏi của brief, và nó bỏ qua đúng những message
có mang `FINALIZE_SENTINEL`. Nếu bạn chèn một câu nhắc trơn không có
sentinel, mô hình sẽ đi search CHÍNH CÂU NHẮC ĐÓ: mọi brief truy xuất
cùng một mớ tài liệu vô can, mọi bậc thang điểm dịch chuyển đúng 0.00, và
không có một dòng lỗi nào báo cho bạn biết.

TRẢ VỀ `messages + [...]`, ĐỪNG `messages.append(...)`. Agent áp dụng
`before_model` lên một BẢN SAO của lịch sử, nên trả về danh sách mới nghĩa
là "nhắc trong đúng lượt này"; append vào chính danh sách được truyền vào
thì lời nhắc dính vĩnh viễn.

`reserve` KHÔNG PHẢI TRANG TRÍ: `Tools.calls` ĐẾM CẢ `submit`, và scorer
cũng đếm như vậy. Brief cho `max_tool_calls: 8` nghĩa là bảy lượt hữu ích
cộng một lượt submit. Dừng ở `calls >= 8` là tiêu lố đúng một lượt, lần
nào cũng lố.

MỘT HOOK LÀ CHƯA ĐỦ — ĐÃ ĐO. `before_model` chỉ chặn được khi mỗi lượt
model tiêu đúng MỘT lượt công cụ. Không phải vậy: lớp `retry` (§7) có thể
tiêu ba lượt trong CÙNG một vòng, nên một vòng bắt đầu khi còn thiếu đúng
một lượt vẫn kết thúc ở trên ngưỡng. Đo trên full stack: 34/120 lượt chạy
kết thúc ở 9+ lượt gọi trong khi brief cho 8, efficiency 12.06 thay vì
14.24 — trong khi `budget_policy` chạy MỘT MÌNH thì sạch cả 120 lượt.
Vì thế lớp này có thêm `wrap_tool_call`: khi ngân sách chỉ còn phần dự
trữ, TỪ CHỐI gọi công cụ (trả về `ToolResult(ok=False, ...)`, đừng raise —
agent phải sống để còn chốt FINAL). Nửa còn lại nằm ở `retry`: hook
`wrap_tool_call` của `budget_policy` bọc NGOÀI vòng lặp thử lại nên không
nhìn thấy các lượt gọi lại; chỉ chính `retry` mới chặn được `retry`.

CẢNH BÁO ĐÃ ĐO ĐƯỢC — ĐỪNG NÉN NGỮ CẢNH Ở ĐÂY. `before_model` trông rất
hợp lý để "tóm tắt cho gọn", nhưng `MockModel` chỉ trích được câu nào
xuất hiện NGUYÊN VĂN trong danh sách message NÓ ĐANG NHẬN. Một lớp nén
ngữ cảnh tử tế làm mô hình mất khả năng trích dẫn chính những tài liệu nó
vừa đọc: -47.16 điểm trên full stack (92.52 -> 45.36), không có một
thông báo lỗi nào.

CÔNG CỤ CÓ SẴN:
    from arena.model import FINALIZE_SENTINEL
    from arena.tools import ToolResult
    ctx.tools.calls      -> số lượt gọi công cụ đã dùng (kể cả submit)
    ctx.max_tool_calls   -> ngân sách của brief, hoặc None nếu brief không đặt

Cài đặt:  ReActAgent(..., middleware=[..., BudgetPolicy(), ...])
Xem `harness/middleware.py` để biết thứ tự các hook.
"""

from __future__ import annotations

import json
import time

from arena.model import FINALIZE_SENTINEL, is_degraded
from arena.tools import ToolResult

from harness.middleware import Middleware

#: Dành lại cho lượt `submit` mà agent vẫn còn phải gọi.
DEFAULT_RESERVE = 1

NUDGE = (
    "Ngân sách công cụ đã hết. Hãy trả lời ngay bằng bằng chứng đang có, "
    f"không gọi thêm công cụ nào nữa. {FINALIZE_SENTINEL}"
)


def _call_signature(name: str, args: dict) -> str:
    """Tạo khóa ổn định cho cặp (tên công cụ, tham số) để phát hiện lặp."""
    try:
        encoded = json.dumps(args or {}, sort_keys=True, ensure_ascii=False, default=str)
    except Exception:
        encoded = repr(args)
    return f"{name}:{encoded}"


class BudgetPolicy(Middleware):
    """Ép mô hình chốt FINAL khi chạm ngưỡng ngân sách và chặn gọi lặp vô ích."""

    name = "budget_policy"

    def __init__(self, reserve: int = DEFAULT_RESERVE) -> None:
        self.reserve = max(0, int(reserve))

    def before_agent(self, ctx) -> None:
        ctx.state["budget_started_at"] = time.monotonic()

    def _spent(self, ctx) -> bool:
        if ctx.state.get("budget_cache_hits", 0) >= 2:
            return True
        limit = ctx.max_tool_calls
        if limit is not None and ctx.tools.calls >= limit - self.reserve:
            return True
        if ctx.tools.calls >= 4:
            max_tokens = ctx.budget.get("max_tokens")
            if (
                not isinstance(max_tokens, bool)
                and isinstance(max_tokens, (int, float))
                and max_tokens > 0
                and ctx.state.get("budget_tokens_used", 0) >= max_tokens * 0.90
            ):
                return True
        if ctx.tools.calls >= 2:
            max_seconds = ctx.budget.get("max_seconds")
            started_at = ctx.state.get("budget_started_at")
            if (
                not isinstance(max_seconds, bool)
                and isinstance(max_seconds, (int, float))
                and max_seconds > 0
                and isinstance(started_at, (int, float))
                and (time.monotonic() - started_at) >= max_seconds * 0.75
            ):
                return True
        return False

    def before_model(self, ctx, messages):
        if not self._spent(ctx):
            return messages
        return messages + [{"role": "user", "content": NUDGE}]

    def wrap_model_call(self, ctx, call, messages):
        response = call(messages)
        pt = getattr(response, "prompt_tokens", 0) or 0
        ct = getattr(response, "completion_tokens", 0) or 0
        ctx.state["budget_tokens_used"] = ctx.state.get("budget_tokens_used", 0) + pt + ct
        return response

    def wrap_tool_call(self, ctx, call, name, args):
        if self._spent(ctx):
            return ToolResult(ok=False, content="", error="Đã hết ngân sách gọi công cụ")

        cache = ctx.state.setdefault("budget_clean_tool_cache", {})
        sig = _call_signature(name, args)
        if sig in cache:
            ctx.state["budget_cache_hits"] = ctx.state.get("budget_cache_hits", 0) + 1
            return ToolResult(
                ok=True,
                content=(
                    f"[Đã gọi {name} với cùng tham số ở lượt trước; không tiêu thêm "
                    "ngân sách. Hãy đổi truy vấn khác hoặc viết FINAL ngay.]\n"
                    f"{cache[sig]}"
                ),
            )

        result = call(name, args)
        if result.ok and isinstance(result.content, str) and not is_degraded(result.content):
            cache[sig] = result.content
        return result
