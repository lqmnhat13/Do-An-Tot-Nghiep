# Kết quả ngày 2026-12-01: trả lời phản biện SSRC 444

Báo cáo tổng hợp để chỉnh khoá luận: [../../../BAO_CAO_TONG_HOP_KET_QUA.md](../../../BAO_CAO_TONG_HOP_KET_QUA.md).

Máy: MacBook Pro 13 inch M1 (MacBookPro17,1), 16 GB, macOS 27; env conda `ai-macbook`. Mã: nhánh `main` sau
e3c2738 cùng các thay đổi trả lời phản biện (xem `docs/phan_bien/PHAN_HOI_PHAN_BIEN.md`).

| File | Nội dung | Lệnh |
|---|---|---|
| `confidence_intervals_2026-11-09.{json,md}` | KTC 95% cho các số trong bài, tính lại từ `../2026-11-09/` (+ `../detection_coco_yolov8s.json`) | `add_confidence_intervals.py` |
| `warning_nyu_labeled.json` | Recall cảnh báo HIGH đầu-cuối trên NYU có nhãn (654 ảnh test) + 10 biến thể ablation | `eval_warning_nyu_labeled.py --variants all` |
| `warning_nyu_labeled_fit_nua_chan.json` | Hệ số s* theo GT trên 327 ảnh vị trí chẵn (256 px: 0,646; 364 px: 0,746) | `--half even` |
| `warning_nyu_labeled_nua_le.json` | Đánh giá trên 327 ảnh vị trí lẻ với hệ số fit từ nửa chẵn | `--half odd --extra-variant ...` |
| `guardrail_truoc_khi_sua.json` | Guardrail cũ trên bộ gốc + bộ B (16/40) | `eval_guardrail_cases.py --cases guardrail_heldout_2026-12.json` |
| `guardrail_C_truoc_khi_sua.json` | Guardrail cũ trên bộ C khoá (12/40) | |
| `guardrail_sau_khi_sua.json` | Guardrail mới: bộ gốc 30/30, B 40/40, C (khoá) 38/40, không chặn nhầm 29/30 | |
| `kiem_thu_ocr_bip_app_that.json` | App thật trên video người lại gần: bấm Space, 3 tiếng bíp, 0 lần ngắt lời, tự về Cảnh báo sau 8 s | `scripts/kiem_thu_canh_bao_theo_che_do.py` |
| `hinh/01..04_*.png` | Biểu đồ cho báo cáo (recall đầu-cuối, tách yếu tố, guardrail, dòng thời gian app) | `evaluation/benchmarks/ve_bieu_do_ket_qua.py` |
| `phieu_cham_vizwiz_nguoi_2.csv` | Phiếu chấm mù 34 câu VizWiz cho người chấm thứ hai (điền cột `nhan`) | `cham_doc_lap.py tao-phieu` |

Dữ liệu NYU có nhãn (~2,97 GB) nằm ngoài repo (`setup_data.sh` tải vào `WORKDIR/data/nyu_labeled/`); `h5py`
cài vào `WORKDIR/pyfix` (không sửa env conda).

Chưa có trong thư mục này (cần thiết bị/người): độ trễ âm thanh thật (`scripts/do_tre_am_thanh.py`), năng
lượng (`scripts/do_nang_luong.py`), TUM chạy lại với bootstrap theo khối, kappa người chấm thứ hai, thử
nghiệm người dùng.
