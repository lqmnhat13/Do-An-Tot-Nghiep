# Lượt 2026-12-10: sửa tận gốc ba lỗi của khâu cảnh báo và nạp sẵn VQA (có đo kiểm chứng)

| Tệp | Nội dung |
|---|---|
| `khoang_ho_app_that.json` | `scripts/do_khoang_ho_du_lieu.py`: app thật trên video, bấm OCR → VQA → VQA → tiền; khoảng hở giữa hai cặp VALID, sự cố bộ giám sát báo, nhật ký giọng đọc |
| `khung_toi_app_that.json` | `scripts/do_khoang_ho_du_lieu.py --khung-toi`: app thật, video chuyển sang gần đen |
| `khung_toi_nyu.json` | `evaluation/benchmarks/thu_khung_toi_nyu.py`: 120 ảnh test NYU làm tối dần, số ảnh báo "vật cản gần" giả |
| `lop_canh_bao_nyu.json` | 654 ảnh test NYU: recall mọi vật cản và precision HIGH khi giữ / bỏ `cell phone, laptop, tv` |
| `khoang_ho_app_that_nap_san_1.json`, `..._2.json` | Như `khoang_ho_app_that.json` nhưng VQA được nạp sẵn lúc khởi động (`vqa.preload: true`) |
| `hinh/08_khung_toi.png` | Báo vật cản giả theo độ sáng ảnh |

Số liệu khoảng hở trên iPhone (6 phút) lấy lại từ `../2026-12-02/do_tre_dau_cuoi_iphone_su_kien.jsonl`.
