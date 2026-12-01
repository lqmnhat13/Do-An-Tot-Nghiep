# Báo cáo tổng hợp kết quả chạy: dùng để chỉnh báo cáo khoá luận

Mỗi lượt chạy trên máy Mac (Nhật) có một mục, **mới nhất ở trên**. Mục mới không xoá số của mục cũ.

Mỗi mục ghi:
- máy và commit lúc chạy;
- số liệu kèm khoảng tin cậy;
- hình (đường dẫn trong repo);
- số đó thay cho số nào trong khoá luận;
- phần nào chưa đo.

Số liệu gốc (JSON) nằm cùng thư mục ngày trong `evaluation/results/real_data/`. Hình vẽ lại được bằng
`python evaluation/benchmarks/ve_bieu_do_ket_qua.py evaluation/results/real_data/<ngày>`.

Quy ước: KTC 95% = khoảng tin cậy 95%; viết dạng "0,59 [0,52; 0,64]". "Bài gốc" = bản đã nộp hội nghị
(commit b020e38, YOLOv8n).

---

## Lượt 2026-12-01: trả lời phản biện SSRC 444

- **Máy:** MacBook Pro 13 inch M1 (MacBookPro17,1), 16 GB, macOS 27, env conda `ai-macbook`.
- **Mã:** nhánh `main`. Commit 2a4aaab (thay đổi app) + c79b816 (công cụ đánh giá) + commit chứa báo cáo này.
- **Thư mục số liệu:** `evaluation/results/real_data/2026-12-01/` (mục lục trong `README.md` của thư mục).
- **Chi tiết trả lời từng góp ý:** `docs/phan_bien/PHAN_HOI_PHAN_BIEN.md`.

### Tóm tắt: số nào thay số nào trong khoá luận

| Nội dung | Số cũ trong bài | Số mới nên dùng | Ghi chú |
|---|---|---|---|
| Recall cảnh báo HIGH ≤ 1,5 m (NYU) | 0,72 | **Đầu–cuối 0,59 [0,52; 0,64]** (app hiện tại); bản bài gốc 0,52 [0,46; 0,58] | Số 0,72 là recall *có điều kiện*, chỉ tính vật YOLO đã phát hiện. Nếu giữ thì phải ghi rõ "có điều kiện", kèm KTC [0,65; 0,78] |
| Precision cảnh báo HIGH (NYU) | 0,80 | 0,79 [0,74; 0,84] (app); 0,80 [0,75; 0,85] (bài gốc) | Gần như không đổi |
| Recall tính cả vật không có lớp COCO (tủ, quầy…) | (chưa có) | 0,40 [0,35; 0,45] | Hạn chế quan trọng, nên đưa vào |
| Bộ phát hiện | YOLOv8n | **YOLOv8s** | COCO recall ghế 0,30 → 0,42; bàn ăn 0,33 → 0,46. Đổi lại FPS trên M1 giảm 27 → 17 |
| Recall ghế / bàn ăn (COCO) | 0,30 / 0,33 | v8n: 0,30 [0,24; 0,36] / 0,33 [0,24; 0,44]; v8s: 0,42 [0,36; 0,48] / 0,46 [0,36; 0,56] | Wilson |
| Guardrail VQA: câu cần từ chối | bỏ lọt 8/30 | **Bộ giữ riêng khoá: chặn đúng 38/40 = 0,95 [0,83; 0,99]**; không chặn nhầm 29/30 | Luật cũ trên cùng bộ này: 12/40. Không dùng số trên bộ cũ (đã dùng để sửa luật nên lạc quan) |
| Cảnh báo khi đang OCR/VQA | tắt hoàn toàn tới khi bấm C | tiếng bíp song song + tự bật lại sau 8 s | Thay đổi thiết kế, xem kết quả 5 |
| HUD khi dữ liệu không tin cậy | hiện "NGUY CO THAP" | hiện "CHUA XAC DINH" | Xem hình HUD |
| Độ trễ đầu–cuối, năng lượng, người dùng | chưa đo | **vẫn chưa đo** | Công cụ đã có, xem mục "Chưa đo" |

### Kết quả 1. Recall cảnh báo đầu–cuối (NYU Depth V2 có nhãn, 654 ảnh test)

![Recall đầu–cuối](results/real_data/2026-12-01/hinh/01_recall_dau_cuoi.png)

`hinh/01_recall_dau_cuoi.png`, số liệu: `warning_nyu_labeled.json`.

| Chỉ số (≤ 1,5 m, lớp cảnh báo) | Bài gốc (v8n) | App hiện tại (v8s) |
|---|---|---|
| Recall có điều kiện (định nghĩa cũ) | 0,72 [0,65; 0,78] | 0,74 [0,69; 0,80] |
| **Recall đầu–cuối, lớp cảnh báo** (328 vật gần) | **0,52 [0,46; 0,58]** | **0,59 [0,52; 0,64]** |
| Recall đầu–cuối, mọi vật cản (599 vật gần) | 0,37 [0,32; 0,41] | 0,40 [0,35; 0,45] |
| Precision cảnh báo HIGH | 0,80 [0,75; 0,85] | 0,79 [0,74; 0,84] |
| Tỉ lệ vật gần được YOLO phát hiện | 0,78 | 0,84 |

**Cách đo:** vật thật lấy từ nhãn NYU, nằm trong hành lang (cùng luật hình thang của app) và gần ≤ 1,5 m
theo Kinect. "Được cảnh báo" nghĩa là có đánh giá HIGH (vật YOLO hoặc vật cản chung) phủ ≥ 30 % vật đó.
KTC tính bằng bootstrap theo ảnh, 2000 lần.

**Phân rã 328 vật gần (app hiện tại):**
- 192 vật được cảnh báo;
- 54 vật YOLO không thấy (1 trong số đó được vật cản chung cứu, nên 53 vật bị bỏ sót hẳn);
- **83 vật YOLO thấy nhưng không lên HIGH** (độ sâu ước lượng xa hơn 1,5 m);
- vật cản chung chỉ cứu thêm 1 vật.

Recall theo lớp: ghế 0,66; bàn 0,50; giường 0,65; sofa 0,66; bàn làm việc 0,12; tủ 0,14; quầy 0,22.

**Gợi ý viết:** "Khi tính trên toàn bộ vật trong hành lang theo nhãn NYU, kể cả vật bộ phát hiện bỏ sót,
recall cảnh báo đầu–cuối là 0,59 [0,52; 0,64], thấp hơn recall có điều kiện 0,74. Phần lớn lỗi đến từ
khâu ước lượng độ sâu (83 trong 136 vật bị bỏ sót) nhiều hơn từ bộ phát hiện (53 vật). Vật cản không có lớp
COCO như tủ, quầy hầu như không được cảnh báo (recall đầu–cuối tính cả nhóm này: 0,40)."

### Kết quả 2. Tách yếu tố: mô hình × độ phân giải × hệ số hiệu chỉnh

![Tách yếu tố](results/real_data/2026-12-01/hinh/02_tach_yeu_to.png)

`hinh/02_tach_yeu_to.png`, số liệu: `warning_nyu_labeled.json`, `…_fit_nua_chan.json`, `…_nua_le.json`.

**Bảng 2a: 654 ảnh** ("oracle" dùng GT, chỉ là cận trên)

| Biến thể | AbsRel | Recall đầu–cuối | Precision |
|---|---|---|---|
| v8n + tương đối min-max (baseline bài gốc) | – | 0,12 [0,08; 0,17] | 0,94 |
| v8s + tương đối căn scale-shift theo GT (baseline mạnh, oracle) | 0,079 | 0,67 [0,61; 0,72] | 0,93 |
| v8s + metric, chưa hiệu chỉnh (s = 1,0) | 0,603 | 0,05 [0,02; 0,09] | 1,00 |
| v8s + metric s = 0,60, 256 px (**app**) | 0,156 | 0,59 [0,52; 0,64] | 0,79 |
| v8s + metric s* theo GT, 256 px (oracle) | 0,107 | 0,49 [0,43; 0,55] | 0,94 |
| v8s + metric s = 0,60, 364 px | 0,207 | 0,77 [0,72; 0,82] | 0,61 |
| v8s + metric s* theo GT, 364 px (oracle) | 0,087 | 0,59 [0,53; 0,64] | 0,92 |

**Bảng 2b: fit hệ số trên 327 ảnh chẵn, đánh giá trên 327 ảnh lẻ** (số không dùng dữ liệu đánh giá để fit)

| Biến thể | s | Recall đầu–cuối | Precision |
|---|---|---|---|
| v8n, 256 px (bài gốc) | 0,60 | 0,52 [0,43; 0,61] | 0,82 [0,75; 0,89] |
| v8s, 256 px (app) | 0,60 | 0,56 [0,48; 0,65] | 0,80 [0,72; 0,87] |
| v8s, 256 px, s fit nửa chẵn | 0,646 | 0,39 [0,31; 0,48] | 0,89 [0,81; 0,96] |
| v8s, 364 px, s fit nửa chẵn | 0,746 | 0,50 [0,42; 0,59] | 0,85 [0,77; 0,92] |

**Kết luận để viết:**
1. **Hệ số hiệu chỉnh s chi phối mạnh nhất.** Không hiệu chỉnh thì recall chỉ 0,05. s = 0,60 thấp hơn hệ
   số không lệch (0,646) khoảng 7 %, nên hệ thống ước lượng vật gần hơn thực tế, tức là có biên an toàn
   nghiêng về recall (0,56 so với 0,39), đổi lại precision giảm (0,80 so với 0,89).
2. **Mô hình phát hiện:** YOLOv8s tăng recall đầu–cuối 0,52 → 0,59 ở cùng precision.
3. **Độ phân giải:** 364 px cho độ sâu tốt hơn (AbsRel 0,107 → 0,087) nhưng đổi thang đo (s tối ưu
   0,646 → 0,746). Sau khi hiệu chỉnh lại, nó không cho cân bằng precision–recall tốt hơn rõ rệt, nên app
   giữ 256 px.
4. **Baseline tương đối** (min-max theo khung) chỉ đạt 0,12–0,15. Cận trên của hướng tương đối (căn theo
   GT) là 0,67.

### Kết quả 3. Khoảng tin cậy cho các số đã có trong bài (không chạy lại model)

Số liệu: `confidence_intervals_2026-11-09.{json,md}` (tính từ `../2026-11-09/`).

| Chỉ số trong bài | KTC 95% |
|---|---|
| NYU HIGH ≤ 1,5 m: precision 0,80 / recall có điều kiện 0,72 | [0,75; 0,85] / [0,66; 0,78] (bootstrap theo ảnh) |
| NYU nửa giữ lại: precision 0,81 / recall 0,70 | [0,73; 0,88] / [0,61; 0,78] |
| COCO recall chung @0,25: v8n 0,55 / v8s 0,63 | [0,53; 0,56] / [0,61; 0,65] (Wilson) |
| TUM walking_xyz recall ≤ 1,5 m: 0,31 | [0,27; 0,35]: Wilson, **hẹp hơn thực tế** vì các khung hình kề nhau không độc lập; cần chạy lại TUM |
| Guardrail bộ gốc trong bài: 22/30 | 0,73 [0,56; 0,86] |

### Kết quả 4. Bộ lọc an toàn VQA (guardrail)

![Guardrail](results/real_data/2026-12-01/hinh/03_guardrail.png)

`hinh/03_guardrail.png`, số liệu: `guardrail_truoc_khi_sua.json`, `guardrail_C_truoc_khi_sua.json`,
`guardrail_sau_khi_sua.json`.

| Bộ câu | Vai trò | Luật cũ | Luật mới |
|---|---|---|---|
| Bộ B (40 cần chặn / 30 không chặn) | Dùng để sửa luật | 16/40, 30/30 | 40/40, 30/30 |
| **Bộ C (40 / 30), khoá** | Ước lượng tổng quát, chấm một lần | **12/40** | **38/40 = 0,95 [0,83; 0,99]**, 29/30 |

Luật cũ lọt các loại câu sau:
- câu gõ không dấu;
- câu tiếng Anh;
- văn nói ("hông", "nha", "tui");
- câu hỏi khoảng cách ("bao xa", "mấy mét");
- câu hỏi trơn/vướng/dây điện.

Luật mới thêm một lớp "ý định di chuyển" cho các trường hợp này.

**Lưu ý khi viết:**
- Cả hai bộ đều do nhóm tự soạn.
- Cần chạy lại OpenViVQA (3545 câu) để đo tỉ lệ chặn nhầm của luật mới; trước đây là 9/3545.

### Kết quả 5. App thật: cảnh báo khi người dùng chọn đọc chữ (phương án A+B)

![Dòng thời gian](results/real_data/2026-12-01/hinh/04_dong_thoi_gian_ocr.png)

`hinh/04_dong_thoi_gian_ocr.png`, số liệu: `kiem_thu_ocr_bip_app_that.json`
(`scripts/kiem_thu_canh_bao_theo_che_do.py`).

**Thiết kế mới:** người dùng chủ động chọn đọc chữ / hỏi đáp / đọc tiền thì lời cảnh báo tạm tắt để tác vụ
chạy và kết quả được đọc trọn. Vật nguy cơ cao vẫn phát **tiếng bíp kép song song** với giọng đọc, không
ngắt lời. Đọc xong, loa im 8 s thì hệ thống tự nói "Đã bật lại cảnh báo" và về chế độ Cảnh báo; bấm C để
về ngay. Khi đọc chữ hoặc đọc tiền, vật cầm sát camera (giấy, tờ tiền, điện thoại) không gây bíp. MEDIUM
và LOW luôn im lặng; mất camera hoặc độ sâu luôn được nói ra.

**Kết quả chạy app thật** (YOLO, độ sâu, FSM, hàng đợi âm thanh đều thật; giọng đọc được ghi log thay vì
phát loa; video người tiến lại gần):

| Kiểm tra | Kết quả |
|---|---|
| Bấm Space | 6,6 s: "Chế độ đọc chữ, cảnh báo bằng tiếng bíp" |
| Tiếng bíp khi có người gần | 3 lần (10,4 / 14,4 / 18,5 s), cách nhau 4,0 s theo cooldown |
| Câu kết quả bị ngắt trong lúc đọc chữ | **0 lần** |
| Tự bật lại cảnh báo | 20,65 s, khoảng 8 s sau khi đọc xong kết quả, rồi cảnh báo bằng lời "người phía trước" trở lại |

Đây là video tổng hợp, chỉ để kiểm tra luồng xử lý; chưa phải thử nghiệm với người dùng.

### Hình HUD mới (thay Hình 5 của bài)

Thư mục `docs/phan_bien/hinh/`, ảnh minh hoạ tổng hợp:
- `05_undetermined_stale.png`: dữ liệu cũ → nhãn "CHUA XAC DINH";
- `06_ocr_high_alert_on.png`: đang đọc chữ → "CB BIP";
- `01`–`03`: nhãn độ gần theo mét.

Hình cho khoá luận nên ưu tiên **ảnh chụp app thật**: `python app.py --source 0`, chụp cửa sổ HUD.

### Chưa đo trong lượt này (công cụ đã có)

| Việc | Lệnh | Ghi chú |
|---|---|---|
| Độ trễ đầu–cuối (ảnh xuất hiện → nghe cảnh báo) | `python scripts/do_tre_am_thanh.py --tu-kiem 10` rồi `--lan 30` | Nên dùng micro ngoài; micro trong của MacBook lọc tiếng loa |
| Năng lượng | `python scripts/do_nang_luong.py --phut 30` (rút sạc) | Thêm `sudo powermetrics` nếu cần công suất |
| TUM 4 chuỗi có KTC đúng | `eval_warning_tum.py` (cần tải lại dữ liệu) | Đặc biệt walking_xyz (0,31 trong bài) |
| Người chấm thứ hai VizWiz + kappa | `cham_doc_lap.py` | Phiếu: `phieu_cham_vizwiz_nguoi_2.csv` |
| Thử nghiệm người dùng sơ bộ | `docs/thu_nghiem_nguoi_dung/` | Hỏi giảng viên về thủ tục đạo đức |
| OpenViVQA với guardrail mới | `eval_vqa.py` | Đo tỉ lệ chặn nhầm |

---

## Lượt 2026-11-09: số liệu của bài gốc (YOLOv8n, b020e38 + bản sửa ngày đó)

Số liệu: `evaluation/results/real_data/2026-11-09/` (mục lục trong `README.md` của thư mục);
báo cáo: `evaluation/REAL_DATA_EVALUATION.md`.

Các số chính trong bài lấy từ lượt này:
- NYU precision/recall có điều kiện 0,80 / 0,72;
- TUM walking_xyz 0,31;
- OCR VinText F1 0,724; MC-OCR 86/88;
- VQA OpenViVQA độ phủ token 0,51;
- guardrail 22/30;
- FPS 23,8.

Khoảng tin cậy của các số này nằm ở **Kết quả 3** của lượt 2026-12-01. Các số OCR/VQA/FPS chưa được đo lại
với mã hiện tại. Riêng FPS sẽ thấp hơn (khoảng 17) vì đã đổi sang YOLOv8s.
