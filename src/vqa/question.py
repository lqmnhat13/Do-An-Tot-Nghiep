"""Chuẩn hoá câu hỏi nói (PhoWhisper) trước khi đưa vào VLM, và phân loại câu hỏi.

Đo trên ảnh thật (NYU + webcam, 2026-12-07, Qwen2.5-VL-3B): câu PhoWhisper chép ra không viết hoa,
không dấu "?" ("phía trước có gì") làm model trả lời "Không xác định rõ từ ảnh." ở 9/14 ảnh, so với
2/14 khi hỏi "Phía trước có gì?"; thêm từ đệm ("Ờ cho tôi hỏi phía trước có gì?") thì 7/8 ảnh.
Câu bị từ chối/không dấu câu còn sinh câu bịa ("Cô gái mặc áo dài đứng trên cầu thang", "Cô đơn.").
"""
import re
import unicodedata

# Từ đệm/lời mở đầu khi nói, bỏ ở đầu câu (lặp lại được: "ờ dạ cho tôi hỏi là ...").
_LEADING_FILLER = re.compile(
    r"^(?:ờ+|ơ+|à+|ừ+m*|ừm+|ừ thì|ờ thì|ơ kìa|dạ|vâng|này|ê|bạn ơi|trợ lý ơi|"
    r"cho (?:tôi|mình|em|tui|con|cháu) hỏi(?: chút| xíu| một chút)?(?: là)?|"
    r"(?:tôi|mình|em|tui) (?:muốn|cần) hỏi(?: là)?|xin hỏi(?: là)?|hỏi chút(?: là)?|"
    r"làm ơn(?: cho (?:tôi|mình) biết)?|cho (?:tôi|mình|em) biết(?: là)?|"
    r"(?:bạn )?(?:xem|nhìn)(?: giúp| hộ| dùm| giùm)?(?: (?:tôi|mình|em))?(?: là)?)"
    r"(?:[\s,]+|$)", re.IGNORECASE)
# Tiểu từ cuối câu không mang nội dung hỏi.
_TRAILING_PARTICLE = re.compile(r"(?:[\s,]+(?:vậy|nhỉ|nhé|ạ|vậy ạ|thế ạ|ha|hen))+$",
                                re.IGNORECASE)

# Câu hỏi mô tả cảnh: khi model không trả lời được thì đọc danh sách vật detection là hợp lý.
_SCENE = re.compile(
    r"\b(?:có gì|có những gì|có cái gì|có các gì|thấy gì|thấy những gì|mô tả|xung quanh|khung cảnh|"
    r"cảnh vật|ở đây có|đây là (?:đâu|chỗ nào|nơi nào|phòng gì))\b")
# Yêu cầu đọc chữ: VLM 3B bịa chữ (VizWiz, NYU) và không đọc được giấy dán tường; dùng OCR (Space).
_READ_REQUEST = re.compile(
    r"\bđọc (?:giúp|cho|hộ|dùm|giùm|lên|to|tờ|chữ|biển|bảng|nhãn|giấy|cái|dòng|trang|thư)\b"
    r"|\b(?:ghi|viết|in) (?:gì|những gì|là gì|cái gì|chữ gì)\b|\bchữ gì\b|\bcó chữ gì\b"
    r"|\bnội dung (?:là )?gì\b|\bnội dung (?:của )?(?:tờ|biển|bảng|nhãn|giấy)\b")

READ_REDIRECT = "Để đọc chữ, hãy bấm phím cách. Chức năng hỏi đáp không đọc chữ chính xác."
UNANSWERED_TEXT = "Chưa trả lời được câu hỏi này từ hình ảnh. Vui lòng hướng camera rồi hỏi lại."


def _lower(question: str) -> str:
    return " ".join(unicodedata.normalize("NFC", question or "").lower().split())


def normalize_question(question: str) -> str:
    """'ờ cho tôi hỏi phía trước có gì vậy' -> 'Phía trước có gì?'. Giữ dấu kết câu sẵn có; câu chỉ
    toàn từ đệm giữ nguyên. Chỉ bỏ từ đệm ở đầu/cuối và viết hoa, không đổi nội dung câu hỏi."""
    text = " ".join(unicodedata.normalize("NFC", question or "").split()).strip(" ,")
    core = text.rstrip(" .?!…")
    ending = text[len(core):].strip() or "?"  # giữ dấu kết câu sẵn có ("Hãy đoán."), không thì "?"
    previous = None
    while core and core != previous:
        previous = core
        core = _LEADING_FILLER.sub("", core, count=1).strip(" ,")
        core = _TRAILING_PARTICLE.sub("", core).strip(" ,")
    if not core:
        return text
    return core[0].upper() + core[1:] + ending


def is_scene_question(question: str) -> bool:
    return bool(_SCENE.search(_lower(question)))


def is_read_request(question: str) -> bool:
    return bool(_READ_REQUEST.search(_lower(question)))
