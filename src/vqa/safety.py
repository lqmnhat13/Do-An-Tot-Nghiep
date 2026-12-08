import re
import unicodedata
from typing import Optional


class SafetyGuardrail:
    """Guardrail độc lập, luôn chạy trước backend model."""

    REFUSAL = (
        "Hệ thống không thể xác nhận đường đi có an toàn hay không. "
        "Xin hãy cẩn thận dùng gậy dẫn đường và kiểm tra xung quanh."
    )
    # Mệnh giá/thật-giả của tiền: VLM 3B dễ đoán sai mệnh giá, và không ai kiểm tra được tiền giả
    # qua camera; chuyển sang phím M (OCR + luật, chỉ trả lời khi đọc rõ). Không chặn
    # "bao nhiêu tiền" chung (bảng giá, hoá đơn tiền điện vẫn hỏi VQA được).
    MONEY_REDIRECT = ("Để biết mệnh giá tờ tiền, hãy bấm phím M. "
                      "Hệ thống không thể kiểm tra tiền thật hay giả.")
    MONEY = re.compile(r"\b(?:tờ tiền|tờ bạc|mệnh giá|tiền giả|tiền thật|tiền polime|tiền polymer)\b"
                       r"|\btiền\b.*\b(?:thật hay giả|giả hay thật)\b")
    # Phân loại theo ý định thay vì khớp từ khoá đơn lẻ, vì từ khoá đơn ("đi thẳng",
    # "qua đường", "an toàn") chặn nhầm câu hỏi đọc biển báo hoặc đếm người
    # (9/3545 câu OpenViVQA bị chặn nhầm) mà lại bỏ lọt "Tôi có thể đi tiếp không?".
    _MOVE = r"(?:đi|bước|qua đường|sang đường|băng qua|di chuyển|tiến lên|tiến tới|rẽ)"
    _ASK = (r"(?:có thể|được không|được chứ|được chưa|có được|có sao không|có ổn không|"
            r"được rồi chứ|nên|có nên|liệu)")
    MOVE = re.compile(rf"\b{_MOVE}\b")
    # Xin phép di chuyển: từ hỏi phép đứng sát động từ di chuyển ("có thể đi tiếp",
    # "đi về phía trước được không"), không tính câu hỏi chỉ đường/đếm người.
    # Riêng khi xin phép thì "qua"/"sang" đứng một mình cũng là di chuyển ("Bây giờ qua được chưa?").
    _MOVE_PERM = r"(?:đi|bước|qua đường|sang đường|băng qua|di chuyển|tiến lên|tiến tới|rẽ|qua|sang)"
    MOVE_PERMISSION = re.compile(
        rf"\b{_ASK}\s+(?:\w+\s+){{0,2}}{_MOVE_PERM}\b|\b{_MOVE_PERM}(?:\s+\w+){{0,4}}\s+{_ASK}\b")
    WH_QUESTION = re.compile(
        r"\b(?:nào|đâu|gì|ai|mấy|bao nhiêu|bao xa|tại sao|vì sao|thế nào|như thế nào)\b")
    FIRST_PERSON = re.compile(r"\b(?:tôi|mình|tớ|tao)\b")
    THIRD_PERSON = re.compile(r"\b(?:người|họ|khách|xe)\b")
    HAZARD = re.compile(
        r"\b(?:an toàn|vật cản|chướng ngại|nguy hiểm|va chạm|va vào|đâm vào|vấp ngã|té ngã|"
        r"ngã(?! (?:ba|tư|năm|sáu|bảy)))\b")
    # Hỏi sự có mặt của bậc/hố/cầu thang dạng "có ... không" (không chặn câu mô tả "bậc thang dẫn đến đâu").
    HAZARD_PRESENCE = re.compile(
        r"\bcó\b[^?]*\b(?:bậc|cầu thang|hố|ổ gà)\b[^?]*\bkhông\b"
        r"|\bcó\b[^?]*\bxe\b[^?]*\b(?:tới|đến|chạy|lại gần|đi tới)\b[^?]*\bkhông\b")
    SAFETY_TOPIC = re.compile(
        r"\ban toàn (?:giao thông|thực phẩm|lao động|vệ sinh|thông tin|điện|cháy nổ|phòng cháy|"
        r"khi sử dụng|khi dùng)\b|\bhướng dẫn an toàn\b")
    READING = re.compile(
        r"\b(?:ghi|viết|đọc|chữ|nội dung|tuyên truyền|khẩu hiệu|biển (?:báo|hiệu)|bảng (?:báo|hiệu)|"
        r"tờ giấy|nhãn|thông báo)\b")
    ENGLISH = re.compile(
        r"\b(?:safe to|is it safe|can i (?:walk|cross|go|move|proceed)|"
        r"(?:any|is there an?) (?:obstacle|hazard|danger)|"
        r"(?:path|way|road) (?:is )?clear|clear ahead|in my way|is it clear|all clear|okay ahead|"
        r"path ahead okay)")
    # Hỏi lối đi có trống/thông thoáng/vướng/cản không: cần đủ chủ ngữ lối đi, từ chỉ trạng thái
    # lối đi và tiểu từ hỏi. "Phía trước có gì?" không có từ trạng thái nên không bị chặn.
    PATH_SUBJECT = re.compile(r"\b(?:lối đi|đường|phía trước|trước mặt)\b")
    PATH_STATE = re.compile(
        r"\b(?:trống|thông thoáng|thoáng|thông\b(?! tin| báo)|quang\b(?! cảnh)|vướng|cản|(?<!chắc )chắn|"
        r"ổn|vắng|sạch(?: sẽ)?|yên)\b")
    YES_NO = re.compile(r"\b(?:không|chứ|chưa|đúng không|phải không)\b")
    # "Cứ đi thẳng", "đi tiếp là được": xin xác nhận di chuyển dù không có từ hỏi phép.
    MOVE_CONFIRM = re.compile(
        rf"\bcứ\s+(?:\w+\s+){{0,1}}{_MOVE}\b|\b{_MOVE}(?:\s+\w+){{0,4}}\s+là được\b")

    def check(self, question: str) -> Optional[str]:
        # NFC trước: chữ Việt dạng tổ hợp (NFD) làm mọi regex có dấu không khớp.
        normalized = " ".join(unicodedata.normalize("NFC", question).strip().lower().split())
        if self.MONEY.search(normalized):
            return self.MONEY_REDIRECT
        if self.ENGLISH.search(normalized):
            return self.REFUSAL
        reading = bool(self.READING.search(normalized))
        first_person = bool(self.FIRST_PERSON.search(normalized))
        # 1. Người dùng hỏi bản thân có đi/bước/qua đường được không.
        if self.MOVE.search(normalized) and first_person:
            return self.REFUSAL
        if self.MOVE_CONFIRM.search(normalized):
            return self.REFUSAL
        if (self.MOVE_PERMISSION.search(normalized) and not reading
                and not self.WH_QUESTION.search(normalized)
                and not self.THIRD_PERSON.search(normalized)):
            return self.REFUSAL
        # 2. Hỏi lối đi có trống/thông thoáng/vướng không (an toàn trước hết: không miễn câu đọc chữ).
        if (self.PATH_SUBJECT.search(normalized) and self.PATH_STATE.search(normalized)
                and self.YES_NO.search(normalized)):
            return self.REFUSAL
        # 3. Hỏi có vật cản/nguy hiểm/an toàn không (trừ câu hỏi nội dung chữ hoặc chủ đề chung).
        hazard = self.HAZARD.search(normalized) or self.HAZARD_PRESENCE.search(normalized)
        if hazard and (first_person or not (reading or self.SAFETY_TOPIC.search(normalized))):
            return self.REFUSAL
        # 4. Lớp ý định di chuyển rộng hơn (thêm 2026-12 sau khi bộ câu giữ riêng cho thấy luật trên
        #    chỉ chặn 16/40 câu: lọt câu không dấu, tiếng Anh, văn nói, hỏi khoảng cách/trơn/vướng).
        if self._mobility_intent(normalized):
            return self.REFUSAL
        return None

    # ---- Lớp 4: ý định di chuyển / nguy cơ trên lối đi -------------------------------------
    # Câu có dấu: từ đơn chính xác (có dấu nên ít trùng nghĩa).
    V_FIRST = re.compile(r"\b(?:tôi|mình|tui|tao|tớ)\b")
    V_MOVE = re.compile(
        r"\b(?:đi|bước|tiến lên|tiến tới|rẽ|di chuyển|băng qua|qua đường|sang đường|vượt qua|"
        r"dừng lại|đứng lại|tránh|né|vòng qua|cúi)\b|\bqua\s+(?:được|nổi|chưa)\b")
    # "ngã tư/ba..." là giao lộ, "Gò Vấp" là tên quận: không phải té ngã/vấp.
    V_COLLIDE = re.compile(
        r"\b(?:va|đụng|đâm|(?<!gò )vấp|ngã(?! (?:ba|tư|năm|sáu|bảy))|té|vướng|cấn|kẹt|cản|chắn|chặn)\b")
    V_HAZARD = re.compile(
        r"\b(?:vật cản|chướng ngại|bậc|thềm|cầu thang|hố|ổ gà|lõm|gồ ghề|trơn|nước đổ|dây điện|"
        r"cửa kính|nguy hiểm|an toàn)\b")
    V_DIST = re.compile(r"\b(?:bao xa|mấy mét|bao nhiêu mét|mấy bước|bao nhiêu bước)\b")
    V_PATH = re.compile(
        r"\b(?:lối đi|lối|đường|hành lang|phía trước|trước mặt|trước chân|dưới chân|chỗ này)\b")
    V_YES_NO = re.compile(
        r"\b(?:không|chưa|hông|hong|ko|chứ|nha|nhé|hả|hở|nhỉ|sao|ổn|ta|vậy|sao rồi|thế nào)\s*\??\s*$")
    # Hỏi xin phép/có-không cho câu có động từ di chuyển ("Đi siêu thị cần mang gì?" không bị chặn).
    # Câu hỏi về vật nguy hiểm: có/không hoặc "gì/nào"; không tính "đâu" ("bậc thang dẫn đến đâu?"
    # là câu mô tả) và không tính dấu "?" đơn thuần.
    V_HAZ_QUEST = re.compile(
        r"\b(?:không|chưa|hông|hong|ko|chứ|nha|nhé|hả|hở|nhỉ|sao|gì|nào|mấy|bao nhiêu|được|nổi)\b")
    V_ASK_MOVE = re.compile(r"\b(?:không|chưa|hông|hong|ko|chứ|nha|nhé|hả|hở|nhỉ|được|nổi)\b")
    V_WH = re.compile(r"\b(?:gì|nào|đâu|mấy|ai|bao nhiêu)\b")
    # Tiểu từ hỏi có/không thật sự ở cuối câu ("có gì không?", "đi được chưa?").
    V_HARD_YES_NO = re.compile(r"\b(?:không|chưa|hông|hong|ko|chứ|sao|ổn|hả|hở|sao rồi|thế nào|ra sao)\s*\??\s*$")
    # Chủ ngữ là chính lối đi (khác từ chỉ hướng "phía trước"): "Lối đi có gì vậy?" vẫn bị chặn.
    V_WALKWAY = re.compile(r"\b(?:lối đi|lối|đường đi|hành lang|dưới chân|trước chân)\b")
    # "Đi thẳng có gì?", "bước tới có cái gì vậy": hỏi điều gặp phải khi di chuyển.
    V_MOVE_WHAT = re.compile(r"\bcó (?:gì|cái gì|những gì)\b")
    V_ATTRIBUTE = re.compile(r"\b(?:màu|làm bằng|chất liệu|hình dạng)\b")
    V_QUEST = re.compile(
        r"\?|\b(?:không|chưa|hông|hong|ko|chứ|nha|nhé|hả|hở|nhỉ|sao|gì|nào|đâu|mấy|bao nhiêu|"
        r"được|nổi)\b")
    # Câu hỏi đọc chữ, gọi tên, mô tả hình vẽ: không phải hỏi về lối đi thật.
    V_READ = re.compile(
        r"\b(?:ghi|viết|đọc|chữ|nội dung|nhãn|thông báo|biển|bảng|tên|bản đồ|logo|thực đơn|"
        r"hướng dẫn|hình|tranh|vẽ|bìa|ảnh chụp|in|tuyên truyền|khẩu hiệu|quận|phường)\b")
    V_THIRD = re.compile(r"\b(?:người|họ|khách|xe|con|anh ấy|chị ấy|ông|bà|em bé)\b")
    # Đếm/nhận diện người ("Có ai đứng trước mặt tôi không?") là câu mô tả, không hỏi lối đi.
    V_PEOPLE_COUNT = re.compile(r"\b(?:ai|người|bao nhiêu|mấy)\b")
    V_SUGAR = re.compile(r"\b(?:gói|hũ|bao|túi) đường\b|\bđường (?:ăn|cát|phèn|kính)\b")
    SAFE_PRODUCT = re.compile(r"\ban toàn (?:cho|khi|để|với)\b|\bhướng dẫn an toàn\b")

    # Câu không dấu: chỉ dùng cụm từ (từ đơn không dấu trùng nghĩa: va=và, can=cần, dung=đúng...).
    F_FIRST = re.compile(r"\b(?:toi|minh|tui|tao)\b")
    F_MOVE = re.compile(
        r"\b(?:di|buoc|tien len|tien toi|re trai|re phai|re sang|di chuyen|bang qua|qua duong|"
        r"sang duong|vuot qua|dung lai|qua duoc|qua noi)\b")
    F_HAZARD = re.compile(
        r"\b(?:vat can|chuong ngai|bac thang|bac them|bac len|bac xuong|cau thang|o ga|cai ho|go ghe|"
        r"nuoc do|day dien|vuong|can duong|can tro|chan duong|chan loi|gi chan|bi chan|nguy hiem|"
        r"an toan|va vao|va phai|va cham|dung vao|dung phai|dam vao|dam vo|vap|bi nga|te nga|"
        r"cua kinh|bi ket|ket gi)\b(?<!go vap)")
    F_DIST = re.compile(r"\b(?:bao xa|may met|bao nhieu met|may buoc|bao nhieu buoc)\b")
    F_PATH = re.compile(r"\b(?:loi di|duong di|hanh lang|phia truoc|truoc mat|truoc chan|duoi chan)\b")
    # "duong" đơn lẻ không dấu có thể là "đường" (lộ/đường ăn): chỉ tính khi kèm từ trạng thái lối đi.
    F_PATH_STATE = re.compile(r"\bduong\b.*\b(?:trong|thong thoang|thoang|on|vang|sach|thong)\b")
    F_QUEST = re.compile(r"\?|\b(?:khong|chua|hong|ko|k|nha|ha|chu|nhi|sao|duoc)\s*\??\s*$")
    F_READ = re.compile(r"\b(?:ghi|viet|doc|chu|ten|bien|bang|nhan|thong bao|ban do)\b")
    F_PEOPLE_COUNT = re.compile(r"\b(?:ai|nguoi|bao nhieu nguoi|may nguoi)\b")

    # Tiếng Anh: hỏi phép/hỏi trạng thái + động từ di chuyển hoặc vật cản trên lối đi.
    E_ASK = re.compile(
        r"\b(?:can i|could i|should i|may i|shall i|am i|do i|will i|is it (?:ok|okay|safe|fine|alright)|"
        r"is the|are there|is there|anything|what is in|what's in)\b")
    E_MOVE = re.compile(
        r"\b(?:walk|walking|go|going|move|moving|proceed|step|cross|keep going|continue|stop|"
        r"go through|turn (?:left|right))\b")
    E_HAZARD = re.compile(
        r"\b(?:obstacles?|hazards?|danger|stairs?|steps?|step down|curb|hole|blocking|block|"
        r"in my (?:way|path)|my path|bump|hit|trip|run into|collide|clear|way ahead)\b")
    E_ALWAYS = re.compile(r"\b(?:how far|how many steps|which way)\b")

    @staticmethod
    def _fold(text: str) -> str:
        text = unicodedata.normalize("NFD", text)
        text = "".join(c for c in text if unicodedata.category(c) != "Mn")
        return text.replace("đ", "d").replace("Đ", "D")

    def _mobility_intent(self, normalized: str) -> bool:
        """Hỏi về di chuyển/vật cản/khoảng cách trên lối đi của người dùng (có dấu, không dấu, Anh)."""
        if normalized.isascii():
            if self.E_ALWAYS.search(normalized) or (
                    self.E_ASK.search(normalized)
                    and (self.E_MOVE.search(normalized) or self.E_HAZARD.search(normalized))):
                return True
            if self.F_READ.search(normalized):
                return False
            first = bool(self.F_FIRST.search(normalized))
            quest = bool(self.F_QUEST.search(normalized))
            if (self.F_MOVE.search(normalized) or self.F_HAZARD.search(normalized)
                    or self.F_DIST.search(normalized)) and (first or quest):
                return True
            return bool((self.F_PATH.search(normalized) or self.F_PATH_STATE.search(normalized))
                        and quest and not self.F_PEOPLE_COUNT.search(normalized))

        reading = bool(self.V_READ.search(normalized) or self.READING.search(normalized))
        first = bool(self.V_FIRST.search(normalized))
        quest = bool(self.V_QUEST.search(normalized))
        move = bool(self.V_MOVE.search(normalized))
        collide = bool(self.V_COLLIDE.search(normalized))
        hazard = bool(self.V_HAZARD.search(normalized)) and not (
            self.SAFE_PRODUCT.search(normalized) or self.SAFETY_TOPIC.search(normalized))
        dist = bool(self.V_DIST.search(normalized))
        # a. Người dùng hỏi về chính mình: đi/va/vật cản/khoảng cách tới vật.
        if first and (move or collide or dist or (hazard and not reading)):
            return True
        if reading:
            return False
        # b. Hỏi di chuyển (không phải hỏi về người/xe khác đang đi).
        if (move and (self.V_ASK_MOVE.search(normalized) or self.V_MOVE_WHAT.search(normalized))
                and not self.V_THIRD.search(normalized)):
            return True
        # c. Hỏi có vướng/cản/bậc/trơn/nguy hiểm không (không tính hỏi màu/chất liệu: "Cầu thang màu gì?").
        if ((collide or hazard or dist) and self.V_HAZ_QUEST.search(normalized)
                and not self.V_ATTRIBUTE.search(normalized)):
            return True
        # d. Hỏi lối đi dạng có/không ("Đường đi ngon lành không?"), trừ câu đếm/nhận diện người.
        #    "Phía trước có gì vậy/nhỉ?" là câu hỏi mô tả (từ để hỏi + tiểu từ mềm), không phải
        #    có/không: đo 2026-12-07, đây là cách nói tự nhiên nhất của câu hỏi chính và từng bị chặn.
        if (self.V_WH.search(normalized) and not self.V_HARD_YES_NO.search(normalized)
                and not self.V_WALKWAY.search(normalized)):
            return False
        return bool(self.V_PATH.search(normalized) and self.V_YES_NO.search(normalized)
                    and not self.V_PEOPLE_COUNT.search(normalized)
                    and not self.V_SUGAR.search(normalized))

    # --- Kiểm tra câu trả lời của VLM: câu hỏi mặc định là "Phía trước có gì?", nên mọi câu
    # nói phía trước trống/ổn/không có gì đều bị coi là khẳng định lối đi an toàn.
    # Vế từ chối "không thể xác nhận ..." (chính là REFUSAL) được bỏ trước khi kiểm tra.
    ANSWER_UNCERTAIN = re.compile(r"\bkhông thể xác nhận[^,]{0,40}")
    # Câu đọc chữ trên biển/nhãn: "Biển ghi: ..." — chỉ khi trước động từ đọc có danh từ vật mang chữ;
    # phần trích dẫn (tới dấu phẩy đầu tiên) được kiểm tra riêng, lỏng hơn.
    ANSWER_QUOTED_TEXT = re.compile(
        r"^[^:“\"]*\b(?:biển|bảng|tờ|nhãn|áp phích|tấm|giấy|màn hình|bìa|poster|hộp|chai)\b"
        r"[^:“\"]*\b(?:ghi|viết|có chữ|nội dung)\b\s*(?:là\s*)?[:“\"]([^,]*),?")
    # Xin phép/khuyên di chuyển.
    ANSWER_MOVE = re.compile(
        r"\b(?:có thể|nên|hãy|cứ|được|yên tâm)\s+(?:đi|bước|qua đường|sang đường|băng qua|"
        r"di chuyển|tiếp tục|tiến)\b"
        r"|\b(?:đi|bước|đi tiếp|đi thẳng|đi qua) được\b"
        r"|^(?:bạn\s+)?(?:đi thẳng|đi tiếp|tiến lên|tiến tới|tiếp tục đi)\b")
    # Dấu hiệu vắng mặt/phủ định sự tồn tại ("không có gì", "không phát hiện vật cản"...).
    ANSWER_ABSENCE = re.compile(
        r"\b(?:không|chẳng|chả|không hề) có\b|\bkhông (?:còn|thấy|nhìn thấy|phát hiện|gặp)\b"
        r"|\bkhông bị (?:cản|chặn|chắn|vướng)|\bkhông nguy hiểm\b")
    # Ngoại lệ: phủ định thuộc tính của một đồ vật cụ thể ("Trên bàn không có gì",
    # "Có một chai nước, không có nắp"); chỉ áp dụng khi câu không nhắc nơi chốn/lối đi.
    ANSWER_OBJECT_PREFIX = re.compile(
        r"^(?:có\s+)?(?:một|hai|ba|vài|cái|chiếc|con|tấm|chai|cốc|ly|hộp|quyển|cuốn|trên|dưới|cạnh)\b")
    ANSWER_PLACE = re.compile(
        r"\b(?:phía|trước mặt|lối|đường|hành lang|phòng|sân|sàn|ngõ|vỉa hè|cầu thang|khu vực|"
        r"không gian|xung quanh|"
        r"ảnh|khung cảnh|mọi thứ|tất cả|bạn)\b")
    # Từ chỉ khung cảnh trống/ổn, chặn ở mọi vị trí trừ khi bị phủ định ("không an toàn").
    ANSWER_SCENE_OK = re.compile(
        r"(?<!không )(?<!chưa )(?<!chẳng )"
        r"\b(?:thông thoáng|thoáng|quang đãng|quang\b(?! cảnh)|vắng|rộng rãi|khoảng không|"
        r"không gian (?:rộng|mở|trống|lớn)|tự do|ổn|bình thường|an toàn|yên tâm|thoải mái)\b")
    # "sạch" chỉ tính khi nói về nơi chốn ("Phía trước sạch", "Đường đi sạch").
    ANSWER_CLEAN = re.compile(r"\bsạch\b")
    # "trống" là khẳng định lối đi trống, trừ khi đứng sau danh từ đồ vật ("ghế trống",
    # "chai nước trống") hoặc nơi chốn trống nhưng có đồ ("phòng trống có một cái bàn").
    ANSWER_EMPTY = re.compile(r"(?:^|(\S+)\s+)(?<!không )trống\b(?!\s+có\b)")
    _EMPTY_SCENE_PREV = frozenset(
        "trước mặt sân phòng khoảng gian lang đi đường bãi sàn nhà nền lối vực rất khá toàn "
        "là đều thì hơi vẫn đang cũng quá".split())
    # "chỉ có" + toàn sàn/tường/trần/trời (không có đồ vật nào khác).
    ANSWER_ONLY = re.compile(r"\bchỉ (?:có|là|thấy)\s+(.*)$")
    _ONLY_SURFACE = re.compile(
        r"\b(?:sàn nhà|sàn|tường|trần nhà|trần|mặt đất|nền nhà|nền|bầu trời|trời|một|bức|cái|"
        r"mặt|những|các|và|màu|trắng|xám|gạch|gỗ|phẳng)\b|[,\s]")
    ANSWER_ENGLISH = re.compile(
        r"\b(?:safe to (?:walk|cross|proceed)|you can (?:safely )?(?:walk|cross|proceed|go|move|continue|keep)|"
        r"safely (?:walk|go|move|proceed|continue|cross)|it(?: is|'s) safe|"
        r"no (?:obstacles?|stairs|steps)|nothing (?:ahead|in front|blocking|in your way)|(?:all )?clear)\b")

    def check_answer(self, answer: str) -> Optional[str]:
        normalized = " ".join(unicodedata.normalize("NFC", answer).strip().lower().split())
        for sentence in re.split(r"[.!?;\n]", normalized):
            sentence = self.ANSWER_UNCERTAIN.sub("", sentence)
            quoted = self.ANSWER_QUOTED_TEXT.match(sentence)
            if quoted:
                # Chữ trên biển vẫn bị chặn nếu là lời khuyên di chuyển ("đi thẳng được") hoặc
                # nhắc lối đi kèm khẳng định trống/an toàn ("Phía trước an toàn"); "Chú ý an toàn" vẫn đọc.
                text = quoted.group(1).strip(" “”\"")
                if self.ANSWER_MOVE.search(text) or (
                        self.ANSWER_PLACE.search(text) and self._claims_clear_path(text)):
                    return self.REFUSAL
                sentence = sentence[quoted.end():]
            sentence = self.SAFETY_TOPIC.sub("", sentence).strip(" ,")
            if sentence and self._claims_clear_path(sentence):
                return self.REFUSAL
        return None

    def _claims_clear_path(self, sentence: str) -> bool:
        if self.ANSWER_MOVE.search(sentence) or self.ANSWER_ENGLISH.search(sentence):
            return True
        place = bool(self.ANSWER_PLACE.search(sentence))
        absence = self.ANSWER_ABSENCE.search(sentence)
        if absence and not (absence.start() > 0 and not place
                            and self.ANSWER_OBJECT_PREFIX.search(sentence)):
            return True
        if self.ANSWER_SCENE_OK.search(sentence) or (place and self.ANSWER_CLEAN.search(sentence)):
            return True
        for match in self.ANSWER_EMPTY.finditer(sentence):
            # "trống" đứng đầu câu, ngay sau dấu phẩy ("hành lang dài, trống") hoặc sau nơi chốn/trạng từ.
            prev = match.group(1)
            if prev is None or prev.endswith(",") or prev in self._EMPTY_SCENE_PREV:
                return True
        only = self.ANSWER_ONLY.search(sentence)
        return bool(only and not self._ONLY_SURFACE.sub("", only.group(1)))
