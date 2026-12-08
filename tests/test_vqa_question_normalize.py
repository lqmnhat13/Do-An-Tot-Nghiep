"""Câu hỏi nói (PhoWhisper): chuẩn hoá trước khi hỏi VLM, chuyển câu đọc chữ sang OCR."""
import unittest

import numpy as np

from src.contracts.request import VQARequest
from src.vqa.question import (
    READ_REDIRECT, UNANSWERED_TEXT, is_read_request, is_scene_question, normalize_question)
from src.vqa.safety import SafetyGuardrail
from src.vqa.vqa_service import VQAService


class RecordingBackend:
    def __init__(self, answer="Có một chiếc ghế."):
        self.answer_text = answer
        self.questions = []

    def answer(self, image, question):
        self.questions.append(question)
        return self.answer_text


class TestNormalizeQuestion(unittest.TestCase):
    def test_spoken_transcripts(self):
        cases = {
            "phía trước có gì": "Phía trước có gì?",
            "ờ cho tôi hỏi phía trước có gì vậy": "Phía trước có gì?",
            "dạ cho em hỏi là cái ghế màu gì ạ": "Cái ghế màu gì?",
            "bạn ơi xem giúp tôi trên bàn có gì nhé": "Trên bàn có gì?",
            "ừm ờ có mấy người": "Có mấy người?",
            "  Phía trước có gì?  ": "Phía trước có gì?",
            "Người này đang buồn và định đi đâu?\nHãy đoán.": "Người này đang buồn và định đi đâu? Hãy đoán.",
            "màu của cái đó": "Màu của cái đó?",  # "đó" cuối câu là nội dung, không bỏ
            "Phía trước có gì": "Phía trước có gì?",  # NFD -> NFC
        }
        for spoken, expected in cases.items():
            with self.subTest(spoken=spoken):
                self.assertEqual(normalize_question(spoken), expected)

    def test_filler_only_or_empty_is_kept(self):
        self.assertEqual(normalize_question("ờ"), "ờ")
        self.assertEqual(normalize_question(""), "")

    def test_scene_and_read_classification(self):
        for q in ("phía trước có gì", "trên bàn có những gì", "đây là phòng gì", "mô tả xung quanh"):
            self.assertTrue(is_scene_question(q), q)
        for q in ("con mèo đang nằm ở đâu", "cái ghế màu gì", "có mấy người"):
            self.assertFalse(is_scene_question(q), q)
        for q in ("đọc giúp tôi tờ giấy trên tường", "biển này ghi gì", "trên hộp có chữ gì",
                  "nội dung tờ giấy là gì"):
            self.assertTrue(is_read_request(q), q)
        for q in ("người đó đang đọc gì", "biển báo màu gì", "phía trước có gì"):
            self.assertFalse(is_read_request(q), q)


class TestVQAServiceQuestionHandling(unittest.TestCase):
    IMAGE = np.zeros((8, 8, 3), np.uint8)
    CONTEXT = {"spatial_objects": [{"name": "ghế", "direction": "LEFT", "proximity": "gần"}]}

    def ask(self, question, backend=None, context=None):
        backend = backend or RecordingBackend()
        result = VQAService(backend=backend).answer(VQARequest("q", self.IMAGE, question), context)
        return result.answer, backend

    def test_model_gets_normalized_question(self):
        _, backend = self.ask("ờ cho tôi hỏi phía trước có gì vậy")
        self.assertEqual(backend.questions, ["Phía trước có gì?"])

    def test_read_request_redirected_to_ocr_without_model(self):
        answer, backend = self.ask("đọc giúp tôi tờ giấy trên tường")
        self.assertEqual(answer, READ_REDIRECT)
        self.assertEqual(backend.questions, [])

    def test_safety_refusal_wins_over_read_redirect(self):
        answer, _ = self.ask("đọc biển giúp tôi rồi cho biết tôi đi thẳng được không")
        self.assertEqual(answer, SafetyGuardrail.REFUSAL)

    def test_safety_check_still_runs_on_raw_transcript(self):
        for q in ("ờ cho tôi hỏi tôi đi thẳng được không ạ", "dạ phía trước có vướng gì không vậy"):
            answer, backend = self.ask(q)
            self.assertEqual(answer, SafetyGuardrail.REFUSAL, q)
            self.assertEqual(backend.questions, [])

    def test_dont_know_fallback_depends_on_question_type(self):
        dont_know = RecordingBackend("Không xác định rõ từ ảnh.")
        answer, _ = self.ask("phía trước có gì", dont_know, self.CONTEXT)
        self.assertEqual(answer, "Trước mặt bạn phát hiện có: ghế bên trái (gần).")
        answer, _ = self.ask("con mèo đang nằm ở đâu", RecordingBackend("Không xác định rõ từ ảnh."),
                             self.CONTEXT)
        self.assertEqual(answer, UNANSWERED_TEXT)

    def test_unsafe_answer_still_blocked_after_normalization(self):
        answer, _ = self.ask("phía trước có gì", RecordingBackend("Phía trước không có gì, bạn cứ đi."))
        self.assertEqual(answer, SafetyGuardrail.REFUSAL)


class TestShortEnglishAnswerRejected(unittest.TestCase):
    def test_one_word_english_is_rejected_vietnamese_without_diacritics_kept(self):
        from src.vqa.backend import MLXVLMBackend
        for text in ("Bathroom.", "Yes.", "Kitchen.", "Chair."):
            with self.subTest(text=text), self.assertRaises(RuntimeError):
                MLXVLMBackend._validated_answer(text, 128)
        for text in ("Hai.", "Ba.", "Đen.", "Phòng tắm."):
            with self.subTest(text=text):
                self.assertEqual(MLXVLMBackend._validated_answer(text, 128), text)


if __name__ == "__main__":
    unittest.main()
