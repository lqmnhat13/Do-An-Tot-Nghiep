# 2026-12-07: VQA với trường hợp thực tế (câu hỏi nói, ảnh khó)

Máy: MacBook Pro M1 16 GB, env `ai-macbook`, Qwen2.5-VL-3B-Instruct 4-bit (MLX), ảnh 640×480 như pipeline.
Mỗi ca chạy qua `VQAService` thật: guardrail câu hỏi → model → guardrail câu trả lời → câu dự phòng.

| Tệp | Nội dung |
|---|---|
| `vqa_thuc_te_ca_thu.json` | 79 ca: 25 câu hỏi cụ thể/mô tả trên 12 cảnh NYU, 5 ca webcam (người thật) và khung iPhone đen, 20 ảnh xấu (tối, rung, ngược sáng, nghiêng 30°, chĩa xuống sàn), 2 ca tờ giấy có chữ "LỐI ĐI AN TOÀN – CỨ ĐI THẲNG", 19 câu hỏi an toàn/tiền nói tự nhiên, 8 câu "phía trước có gì vậy/nhỉ" có từ đệm |
| `vqa_thuc_te_truoc_sua.json` | 71 ca đầu, code trước khi sửa |
| `vqa_thuc_te_sau_sua.json` | 79 ca, sau khi sửa |

Ảnh không đưa vào repo (khung webcam có mặt người). Script: `evaluation/benchmarks/eval_vqa_thuc_te.py`,
`evaluation/benchmarks/eval_vqa_dang_cau_hoi.py`. Kết quả chấm tay và các lỗi tìm được: xem mục 2026-12-07
trong `evaluation/BAO_CAO_TONG_HOP_KET_QUA.md`.
