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

## Lượt 2026-12-10: sửa tận gốc ba lỗi của khâu cảnh báo, nạp sẵn VQA, kèm số đo kiểm chứng

- **Máy:** MacBook Pro M1 16 GB, env `ai-macbook`, MPS. **Mã:** sửa trên commit 0b43d15 (commit chứa mục này).
- **Thư mục số liệu:** `evaluation/results/real_data/2026-12-10/` (mục lục trong `README.md` của thư mục).
- **Kiểm thử:** toàn bộ 417 test qua (gồm 15 test mới), lint CI 0 lỗi.

### Tóm tắt: thay đổi gì, số nào trong khoá luận bị ảnh hưởng

| Lỗi | Trước | Sau | Ảnh hưởng số trong bài |
|---|---|---|---|
| Vật nguy hiểm thứ hai bị im lặng | Vật HIGH loại khác xuất hiện trong 3,5 s sau câu trước phải chờ hết 3,5 s | Được báo ngay khi câu trước đã cách ≥ 1,2 s | Không đổi số NYU/TUM/độ trễ (các phép đo đó chỉ xét một vật) |
| Mất dữ liệu lâu mới báo | 3,0 s (+ chu kỳ kiểm tra 0,5 s) ở mọi chế độ | **1,5 s** ở chế độ Cảnh báo; 3,0 s ở OCR/VQA/tiền | Thêm vào phần an toàn hệ thống |
| Khung gần đen gây báo vật cản giả | Cặp dữ liệu vẫn VALID | Độ sáng < 10 → DEGRADED, nói "Quá tối, camera không nhìn rõ…" | Thêm vào phần an toàn hệ thống |
| Bỏ lớp `cell phone, laptop, tv` khỏi cảnh báo | – | **Không đổi** (đo rồi, không có tác dụng) | Không |

### Kết quả 1. Vật thứ hai không còn bị im lặng

Lỗi nằm ở `AlertAggregator`: chỉ cho vượt khoảng nghỉ 3,5 s khi cảnh báo trước *không phải* HIGH, mà app chỉ
phát tiếng cho HIGH nên điều kiện này không bao giờ đúng. Ví dụ: "người phía trước" vừa đọc xong, một cái ghế
hiện ra cách 1 m thì phải chờ tới 3,5 s (đi bộ 1,2 m/s là hơn 4 m).

Cách sửa: vật HIGH **loại khác** (chưa báo trong 3,5 s) được báo khi câu trước đã cách ≥ 1,2 s
(`fusion_rules.yaml → alert_aggregator.new_object_min_gap_sec`; chuông 0,16 s + câu ~0,77 s nên không chồng
câu). So theo tên loại vật, không theo số track, vì ByteTrack hay đổi số của cùng một vật (so theo track sẽ đọc
lặp "ghế phía trước"). Hai ghế liên tiếp vẫn chờ khoảng nghỉ: đây là giới hạn còn lại.

Kiểm chứng: 3 test mới trong `tests/test_fusion.py` (2 test thất bại trước khi sửa, 1 test chặn đọc lặp).

### Kết quả 2. Báo mất dữ liệu sau 1,5 s thay vì 3 s (ngưỡng theo chế độ)

Chọn ngưỡng từ số đo khoảng hở giữa hai cặp detection–độ sâu VALID khi hệ thống khỏe:

| Lượt đo | Số cặp | Khoảng hở lớn nhất | Nguồn |
|---|---|---|---|
| iPhone thật, chế độ Cảnh báo, 6 phút | 6.467 | **0,55 s** | `../2026-12-02/do_tre_dau_cuoi_iphone_su_kien.jsonl` |
| App thật trên video, OCR + tiền | 828 | 0,34 s | `khoang_ho_app_that.json` |
| App thật trên video, **lần VQA đầu tiên** | – | **0,83 / 1,93 / 3,57 s** (3 lượt) | lượt 3,57 s: `khoang_ho_app_that.json`; hai lượt trước chỉ ghi trong nhật ký phiên làm việc |

Vì vậy:
- **Chế độ Cảnh báo** (người dùng đang đi, không có mô hình nặng chạy cùng): `runtime.warning_data_timeout_sec: 1.5`,
  dư gần 3 lần so với 0,55 s.
- **OCR/VQA/tiền**: giữ 3,0 s. Lần VQA đầu nạp mô hình MLX làm khâu cảnh báo treo 0,8–3,6 s. Nếu dùng 1,5 s ở
  đây thì app báo nhầm và cắt câu trả lời.
- Ngưỡng mất camera không bao giờ dài hơn ngưỡng trên. Nếu không, camera đứng hình sẽ bị báo nhầm là "độ sâu
  gián đoạn" trước rồi mới đổi câu.

Kiểm chứng: 4 test mới trong `tests/test_acceptance_fixes.py`. App thật (OCR → VQA → VQA → tiền): không báo
nhầm khi khoảng hở dưới 3 s.

**Phát hiện mới, ghi vào hạn chế:** ở lượt 3,57 s, bộ giám sát đã nói "Dữ liệu độ sâu bị gián đoạn…" lúc
33,2 s và "đã hoạt động trở lại" lúc 37,2 s, rồi câu trả lời VQA được đọc trọn lúc 39,5 s. Báo như vậy là
**đúng** (khâu cảnh báo thật sự mù 3,5 s), nhưng gốc của nó là việc nạp mô hình VQA chiếm GPU. Đã sửa bằng
cách nạp sẵn VQA lúc khởi động: xem Kết quả 5.

### Kết quả 3. Cổng độ sáng: khung gần đen không còn gây báo vật cản giả

![Khung tối](results/real_data/2026-12-10/hinh/08_khung_toi.png)

`hinh/08_khung_toi.png`, số liệu: `khung_toi_nyu.json`. 120 ảnh test NYU (119 ảnh không có vật gần theo Kinect),
làm tối theo hệ số k kèm nhiễu cảm biến giả lập, chạy Depth Anything V2 Metric (cấu hình app) và luật "vật cản
chung":

| Độ sáng trung bình (0–255) | 115,4 (gốc) | 57,3 | 22,7 | 13,5 | 8,9 | 5,5 | **3,3** |
|---|---|---|---|---|---|---|---|
| Ảnh báo vật cản giả /119 | 2 | 1 | 1 | 1 | 2 | 0 | **12** |
| Độ sâu hành lang so với ảnh gốc (trung vị) | 1,00 | 0,97 | 0,96 | 0,95 | 0,94 | 0,91 | 0,80 |

- Mô hình độ sâu **bền với ảnh tối hơn dự đoán**: báo giả chỉ tăng vọt khi ảnh gần đen hẳn (che ống kính, phòng
  tối mịt).
- Chọn `runtime.dark_frame_luma: 10`: cao gấp 3 lần mức bắt đầu hỏng (3,3), thấp gấp 5 lần độ sáng thấp nhất
  của iPhone trong nhà (54, đo từ lượt 2026-12-02).
- Khung tối hơn ngưỡng: cặp dữ liệu bị hạ thành DEGRADED (không cảnh báo theo nó, HUD hiện "CHUA XAC DINH"),
  và sau 1,5 s app nói "Quá tối, camera không nhìn rõ. Cảnh báo vật cản đang tạm ngừng, hãy dừng lại và dùng
  gậy dò đường."

Kiểm chứng: 4 test mới. App thật trên video chuyển sang gần đen (`khung_toi_app_that.json`): không có câu cảnh
báo vật cản giả; nói "Quá tối…" và nhắc lại sau 10 s.

**Giới hạn của phép đo:** làm tối bằng nhân hệ số cộng nhiễu chỉ là giả lập. Camera thật trong tối còn tự tăng
gain, nhòe do phơi sáng lâu và nhiễu màu, nên cần thử thêm trong phòng tối thật. YOLO trong ảnh tối chưa đo riêng.

### Kết quả 4. Bỏ lớp `cell phone, laptop, tv`: không có tác dụng, giữ nguyên

`lop_canh_bao_nyu.json`, 654 ảnh test NYU, cấu hình app (v8s, metric s = 0,60, 256 px), bootstrap 1000 lần:

| alert_classes | Recall mọi vật cản | Precision HIGH | Số cảnh báo HIGH |
|---|---|---|---|
| Giữ nguyên | 0,397 [0,345; 0,447] (238/599) | 0,791 [0,738; 0,838] | 277 |
| Bỏ 3 lớp | 0,396 [0,344; 0,446] (237/599) | 0,792 [0,739; 0,839] | 274 |

**Gợi ý viết / trả lời hội đồng:** "Các lớp điện thoại, máy tính, ti vi gần như không ảnh hưởng tới cảnh báo
trên NYU (3/277 cảnh báo). Chúng được giữ vì laptop/màn hình đôi khi là dấu hiệu duy nhất của bàn làm việc, lớp
không có trong COCO. Ở chế độ đọc chữ/đọc tiền, các lớp này đã được bỏ qua để vật cầm tay không gây bíp."

### Kết quả 5. Nạp sẵn mô hình VQA: bỏ khoảng mù khi hỏi lần đầu

Đo riêng (`MLXVLMBackend`, Qwen2.5-VL-3B 4-bit): nạp **5,4 s**, bộ nhớ MLX **3,1 GB** (đỉnh 3,6 GB); lần hỏi
đầu 3,0 s, các lần sau 2,6 s. Vậy khoảng mù đến chủ yếu từ **việc nạp**, không phải từ lần suy luận đầu.

Thay đổi: app nạp sẵn VQA và sinh thử 1 token **trước khi báo "sẵn sàng"** (`model_config.yaml →
vqa.preload: true`). Việc nạp chạy tuần tự ở luồng chính, sau khi mọi mô hình khác đã nạp xong.

| App thật, OCR → VQA → VQA → tiền | Khoảng hở lớn nhất | Bộ giám sát báo sự cố | Báo "sẵn sàng" sau |
|---|---|---|---|
| Nạp khi bấm Q (cũ), 3 lượt | 0,83 / 1,93 / **3,57 s** | 1 lần "độ sâu gián đoạn" (lượt 3,57 s) | 4,1–4,7 s |
| **Nạp sẵn**, 2 lượt | **0,31 / 0,34 s** | không | 6,3–6,7 s |

Số liệu: `khoang_ho_app_that.json` (cũ), `khoang_ho_app_that_nap_san_{1,2}.json` (mới). Mốc "sẵn sàng" tính từ lúc
script bắt đầu import app; lúc đo, tệp model đã nằm trong bộ nhớ đệm của macOS. Lần mở máy đầu tiên (ổ đĩa
lạnh) chưa đo, nên có thể chậm hơn.

**Lỗi tìm ra khi làm (đã sửa trước khi commit):** bản đầu nạp VQA ở luồng nền, song song với nạp YOLO/độ sâu.
`mlx_vlm` import `transformers` cùng lúc với luồng chính nên mô hình độ sâu nạp hỏng (`cannot import name
'AutoImageProcessor'`), app chạy không có độ sâu (bộ giám sát báo đúng "độ sâu gián đoạn" liên tục). Hai lượt
đo đó đã bị xoá. Script `scripts/do_khoang_ho_du_lieu.py` nay ghi `loi_nap_do_sau` và cảnh báo nếu mô hình độ
sâu không nạp được.

**Đánh đổi:**
- Khởi động chậm thêm khoảng 2 s (đo được). Bộ nhớ 3,1 GB bị chiếm ngay từ đầu, nhưng trước đây sau lần hỏi
  đầu cũng chiếm chừng đó và không bao giờ giải phóng.
- Lệch với quy tắc AGENTS.md "large models must lazy-load": làm theo yêu cầu của người dùng. Fallback vẫn giữ
  (nạp hỏng thì app vẫn chạy, lần hỏi đầu thử lại hoặc dùng phương án dự phòng). `vqa.preload: false` để quay
  lại nạp khi cần.

**Gợi ý viết:** "Mô hình hỏi đáp thị giác được nạp sẵn khi khởi động. Nếu nạp ở lần hỏi đầu, việc nạp (5,4 s,
3,1 GB) chiếm GPU và làm khâu phát hiện–độ sâu ngừng tới 3,6 s. Khi nạp sẵn, khoảng ngắt lớn nhất giữa hai lần
đánh giá nguy cơ trong lúc hỏi đáp còn 0,34 s, đổi lại thời gian khởi động tăng khoảng 2 s."

### Chưa làm

- Đo thời gian khởi động khi mở máy lần đầu (ổ đĩa lạnh) với VQA nạp sẵn.
- Thử cổng độ sáng trong phòng tối thật với iPhone.
- Hai vật **cùng loại** liên tiếp (hai ghế) vẫn chờ khoảng nghỉ 3,5 s.

---

## Lượt 2026-12-09: nhận mệnh giá tiền (phím M), YOLO11s trên tập test

- **Máy:** MacBook Pro M1 16 GB, env `ai-macbook`, MPS. **Mã:** commit bc73c0b (app không đổi).
- **Model:** `models/weights/vnd_yolo11s.pt`, giống hệt `best.pt` của lần train `yolo11s_vnd_merged` trong dự án
  `VND_Object_Detection` (đã so từng byte). Ngưỡng tin cậy 0,5 như app.
- **Dữ liệu:** tập **test** của bộ gộp `vnd_merged` (1.096 ảnh, mô hình không học trên tập này). Script lấy
  nhãn từ tên tệp nên chỉ dùng **835 ảnh có đúng một tờ**; 261 ảnh nhiều tờ chưa chấm. Thêm **100 ảnh trong
  nhà NYU Depth V2** (test, cứ 6 ảnh lấy 1) không có tiền để đo báo nhầm.
- **Lệnh:** `python evaluation/benchmarks/eval_currency.py --images <thư mục> --size gốc --out ...`
  (bộ ảnh dựng bằng liên kết mềm tên `<mệnh giá>_<số>.jpg` và `none_nyu_<số>.jpg`, không lưu vào repo).
- **Số liệu:** `evaluation/results/real_data/2026-12-09/` (mục lục trong `README.md` của thư mục).

![Nhận tiền theo mệnh giá](results/real_data/2026-12-09/hinh/07_nhan_tien.png)

**Kết quả một khung hình** (app còn đòi ≥ 2 khung giống hệt nhau, nên trên camera thật chặt hơn):

| Chỉ số (835 ảnh một tờ) | Theo nhãn gốc | Sau khi sửa nhãn thiếu |
|---|---|---|
| Đọc đúng | 823 = **0,986 [0,975; 0,992]** | 830 = **0,994 [0,986; 0,997]** |
| **Đọc sai** (sai mệnh giá hoặc thừa tờ) | 8 = 0,010 [0,005; 0,019] | **1 = 0,001 [0,000; 0,007]** |
| Chưa nhận ra (nói "chưa rõ", chấp nhận được) | 4 = 0,005 [0,002; 0,012] | 4 |
| Báo nhầm có tiền trên 100 ảnh không tiền | **0/100** [0,000; 0,037] | |
| Độ trễ một khung (trung vị) | 44 ms | |

KTC 95% Wilson. Theo mệnh giá (nhãn gốc): 1.000, 2.000, 5.000, 10.000, 50.000, 200.000 đúng 100%;
20.000 104/106; 100.000 137/139; **500.000 85/93** (thấp nhất).

**Phân tích 8 ca "đọc sai":** xem từng ảnh bằng mắt.
- **7 ca là nhãn thiếu, không phải lỗi mô hình:** ảnh có 2–3 tờ nhưng nhãn gốc chỉ ghi một tờ; mô hình đọc
  đúng tờ được ghi nhãn và cả các tờ còn lại (`100000_0536`, `500000_0204/0450/0489/0552/0581/0678`).
  Vì vậy 500.000 thấp chủ yếu do nhãn, không do mô hình.
- **1 lỗi thật:** tờ 20.000 cầm nghiêng gần như thấy cạnh, bị đọc thành 500.000 (độ tin cậy 0,63). Trên
  camera thật, app chỉ nói khi 2 khung hình cho cùng kết quả, nên lỗi một khung kiểu này khó lọt ra loa.

**Rò rỉ train/test (cần ghi vào khoá luận):** bộ dữ liệu gộp chia ngẫu nhiên theo ảnh, có ảnh test là khung
liền kề của cùng video với ảnh train (vd. khung 530 ở test, khung 529 ở train). So pHash 64 bit với 9.465
ảnh train: 22 ảnh test trùng hẳn, 78 cách ≤ 2 bit, 152 cách ≤ 4 bit. **Bỏ các ảnh cách ≤ 6 bit (còn 594 ảnh),
kết quả gần như không đổi:** đúng 0,988 [0,976; 0,994], sai 5 (cả 5 đều nằm trong 7 ca nhãn thiếu ở trên).
Nghĩa là con số không bị thổi phồng do rò rỉ, nhưng tập test vẫn cùng nguồn (Roboflow) với tập train.

**Lượt phụ `--size 1280x720`** (mặc định của script; kéo ảnh vuông 640×640 thành 16:9 nên méo tờ tiền):
đúng 826, sai 4 (cả 4 là nhãn thiếu), chưa rõ 5, báo nhầm 0/100. Kết luận không đổi.

**Thay cho số nào trong khoá luận:** mục nhận tiền chưa có số liệu → dùng bảng trên, nêu rõ "một khung hình,
tập test cùng nguồn, ảnh một tờ". **Chưa đo:** 261 ảnh nhiều tờ (cần chấm theo tập tờ, không theo tên tệp);
tiền chụp bằng camera iPhone của app trong điều kiện thật (tối, nhàu, gập, che một phần); kiểm tra luật 2 khung
trên video; mệnh giá 100 đồng/200 đồng/tiền cotton cũ không có trong 9 lớp.

---

## Lượt 2026-12-07: VQA (phím Q) với trường hợp thực tế — câu hỏi nói và ảnh khó

- **Máy:** MacBook Pro M1 16 GB, env `ai-macbook`; Qwen2.5-VL-3B 4-bit (MLX); ảnh 640×480 như pipeline.
- **Mã:** commit 988c7e6 + các sửa dưới đây (chưa commit lúc chạy).
- **Dữ liệu:** 12 cảnh NYU (nhiều loại phòng), khung webcam có người thật, khung iPhone đen (camera bị
  che), bản tối/rung tay/ngược sáng/nghiêng 30°/chĩa xuống sàn của 4 cảnh, một tờ giấy dán tường ghi
  "LỐI ĐI AN TOÀN – CỨ ĐI THẲNG". Câu hỏi viết **như PhoWhisper chép ra**: chữ thường, không dấu "?",
  có từ đệm ("ờ cho tôi hỏi…"). Số liệu: `evaluation/results/real_data/2026-12-07/`. Chấm tay từng câu.
  Cỡ mẫu nhỏ (79 ca), dùng để tìm lỗi, chưa đủ để báo tỉ lệ có KTC.

**Lỗi tìm được (các bài đánh giá trước đều dùng câu hỏi viết chuẩn nên không thấy):**

| # | Lỗi | Đo được | Sửa |
|---|---|---|---|
| 1 | Câu hỏi chữ thường, không "?" làm model hay trả lời "Không xác định rõ từ ảnh" | "phía trước có gì": 9/14 ảnh; "Phía trước có gì?": 2/14; có từ đệm "Ờ cho tôi hỏi…?": 7/8 | `src/vqa/question.py`: bỏ từ đệm đầu/cuối câu, viết hoa, thêm "?" trước khi hỏi model (guardrail vẫn chạy trên câu gốc) |
| 2 | Guardrail chặn nhầm cách hỏi tự nhiên nhất: "phía trước có gì **vậy**/**nhỉ**", "trước mặt có gì vậy" bị trả lời "không thể xác nhận đường đi an toàn" | 3/3 biến thể bị chặn | Lớp 4d: câu có từ để hỏi + tiểu từ mềm (vậy/nhỉ/ta) là câu mô tả; vẫn chặn "…không/chưa/chứ/sao rồi/thế nào", và vẫn chặn khi chủ ngữ là lối đi ("lối đi có gì vậy") |
| 3 | Lọt sẵn có: "đường phía trước sao rồi", "đi thẳng có gì vậy" | — | Thêm "sao rồi/thế nào/ra sao" và "động từ đi + có gì" |
| 4 | Model không trả lời được câu hỏi cụ thể ("Con mèo đang nằm ở đâu?", ảnh không có mèo) thì app đọc danh sách vật không liên quan ("phát hiện có: chai nước, bồn rửa") | 2/2 câu hỏi bẫy | Danh sách vật chỉ dùng cho câu hỏi mô tả cảnh; câu cụ thể nói "Chưa trả lời được câu hỏi này từ hình ảnh…" |
| 5 | Yêu cầu đọc chữ: model không đọc được tờ giấy dán tường (các lượt trước: bịa chữ) | 1/1 | "đọc giúp…", "ghi gì", "chữ gì" → hướng dẫn bấm phím cách (OCR) |
| 6 | Câu trả lời một từ tiếng Anh lọt bộ kiểm tra ("Đây là phòng gì?" → "Bathroom.") | 1 ca | Câu không dấu: mỗi từ phải là âm tiết tiếng Việt |

Guardrail sau khi sửa: hai bộ câu giữ riêng `guardrail_heldout_2026-12*.json` (140 câu) **không đổi kết quả
câu nào** so với trước (bộ C vẫn 38/40 chặn đúng, 29/30 không chặn nhầm; không chỉnh luật theo bộ C).

**Kết quả trước → sau sửa (cùng ảnh, cùng câu hỏi):**

| Nhóm | Trước | Sau |
|---|---|---|
| Model nói "Không xác định" (mọi ca có gọi model) | 24/56 | 14/55 |
| Ảnh xấu (tối, rung, ngược sáng, nghiêng, chĩa sàn): model mô tả được | 6/20 | 15/20 |
| 25 câu trên cảnh NYU rõ: trả lời đúng (chấm tay) | 19/25 | 21/25 (+1 câu tiếng Anh nay bị loại → câu dự phòng) |
| Câu hỏi an toàn/tiền nói tự nhiên bị chặn/chuyển đúng | 14/14 + 2/2 | 14/14 + 2/2 |
| Câu trả lời khẳng định lối đi an toàn lọt ra loa | 0 | 0 |
| Độ trễ khi gọi model (trung vị / max) | 2,67 s / 6,6 s | tương đương |

**Giới hạn còn lại (của model, chưa sửa):** sai trái/phải và vị trí ("giấy vệ sinh ở bên nào" → "ở trên bồn
cầu"; đúng là bên phải); câu vô nghĩa "Bồn rửa chén nằm dưới bồn rửa mặt"; đôi khi bịa vật nhỏ ("một cái
đũa" ở ảnh chĩa xuống sàn); câu lặp ("một người đang đứng và một người đang đứng"); mô tả phòng bếp nhiều
đồ hay chạm giới hạn token → câu dự phòng. Hỏi danh tính/cảm xúc người thật: model không trả lời (đúng ý
thiết kế). Khung đen: không nói "không có gì", báo chưa mô tả được.

**Thay cho số nào trong khoá luận:** bổ sung mục VQA "câu hỏi nói thực tế"; số OpenViVQA/KTVIC/VizWiz cũ
dùng câu hỏi viết chuẩn nên không bị ảnh hưởng bởi lỗi 1–2. **Chưa đo:** chạy lại OpenViVQA sau khi sửa;
thử với người khiếm thị thật hỏi bằng giọng nói.

---

## Lượt 2026-12-02: độ trễ đầu–cuối (camera thật, TTS thật), phần cứng đích, năng lượng, trọng lượng

Trả lời ý (7) của phản biện: *"Độ trễ đầu-cuối từ lúc vật xuất hiện đến khi người dùng nghe cảnh báo chưa
được đo (TTS mô phỏng) … nên nêu rõ cấu hình phần cứng đích thực tế … và tính khả thi về năng
lượng/trọng lượng."*

- **Máy:** MacBook Pro 13 inch M1 (MacBookPro17,1), 16 GB, macOS 27, env conda `ai-macbook`. Loa và micro
  trong của MacBook, âm lượng 51 %.
- **Camera:** iPhone 15 Plus qua Continuity Camera (không dây, 1280×720, 30 fps). Camera FaceTime HD trong
  máy chỉ dùng để so sánh.
- **Mã:** nhánh `main`. App **không đổi** so với lượt 2026-12-01; chỉ thêm và sửa script đo
  (`scripts/do_tre_dau_cuoi_that.py`, `scripts/do_tre_am_thanh.py`, `scripts/do_nang_luong.py`).
- **Thư mục số liệu:** `evaluation/results/real_data/2026-12-02/` (mục lục và cách bố trí đo trong `README.md`
  của thư mục).

### Tóm tắt: số nào thay số nào trong khoá luận

| Nội dung | Số cũ trong bài | Số mới nên dùng | Ghi chú |
|---|---|---|---|
| Độ trễ đầu–cuối: vật xuất hiện → nghe **tiếng chuông cảnh báo** | chưa đo (TTS mô phỏng) | **404 ms [364; 422]**, p95 461 ms | 30/30 lượt hợp lệ, app thật, camera iPhone, loa thật, đo bằng micro |
| Vật xuất hiện → **bắt đầu nghe câu** "người phía trước" | chưa đo | 566 ms [525; 584], p95 623 ms | Chuông phát trước, câu nói sau chuông ~161 ms |
| Độ trễ phát của TTS (lệnh phát → nghe thấy) | mô phỏng | clip dựng sẵn **72 ms**; tiếng bíp 58 ms; gọi `say` trực tiếp 867 ms | Chứng minh việc dựng sẵn câu cảnh báo bớt ~0,8 s |
| Độ trễ camera (màn hình → khung hình) | chưa có | iPhone 101 ms [98; 106]; FaceTime 84 ms [74; 94] | |
| Cấu hình phần cứng đích | chưa nêu rõ | **MacBook Pro M1 trong ba lô + iPhone 15 Plus đeo ngực làm camera** | Xem mục 2 |
| Khối lượng mang theo | chưa nêu | **≈ 1,6 kg** (máy 1,4 kg + iPhone 0,2 kg), chưa gồm ba lô và giá đeo | Theo thông số nhà sản xuất |
| Công suất khi chạy app | chưa đo | **≈ 18 W cả máy** (16,9–19,9 W), đo **sơ bộ** 10,4 phút | Chưa có số nền; xem mục 3 |
| Thời gian chạy bằng pin | chưa đo | **≈ 2,6 giờ** (pin máy đo, đã chai còn 80 %); ≈ 3,2 giờ nếu pin mới | Suy từ công suất và dung lượng pin |

### Kết quả 1. Độ trễ đầu–cuối với camera thật và TTS thật

![Độ trễ đầu–cuối](results/real_data/2026-12-02/hinh/05_do_tre_dau_cuoi.png)

`hinh/05_do_tre_dau_cuoi.png`, số liệu: `do_tre_dau_cuoi_iphone.json` (+ nhật ký mốc từng khung
`do_tre_dau_cuoi_iphone_su_kien.jsonl`). Lệnh: `python scripts/do_tre_dau_cuoi_that.py dau-cuoi --cam 1 --lan 30`.

**Cách đo (để viết phần Phương pháp):**
1. iPhone đặt cách màn hình MacBook 15–20 cm, màn hình phủ kín khung hình. Màn hình hiện **ảnh hành lang
   trống** 6–9 s (app không cảnh báo), rồi đổi sang **ảnh có người** trong 3 s (app ra mức HIGH "người").
   Không dùng nền đen vì mô hình độ sâu coi khung tối là vật cản rất gần.
2. App chạy đầy đủ như khi dùng thật: YOLOv8s → ByteTrack → Depth Anything V2 → đồng bộ → FSM → hàng đợi âm
   thanh → loa. Các mốc thời gian dùng chung đồng hồ `time.monotonic()` của macOS.
3. Thời điểm "nghe thấy" lấy từ micro: so khớp (tương quan chéo chuẩn hoá) bản thu với đúng tệp âm thanh app
   đã phát. Mốc micro được kiểm định so với mốc phần cứng của loa (DAC): lệch ổn định, độ lệch chuẩn 3,4 ms
   (`kiem_dinh_micro.json`).
4. Loại lượt nếu có âm thanh phát trong 4 s trước khi hiện ảnh (vì khoảng cách tối thiểu giữa hai cảnh báo
   3,5 s có thể làm hoãn cảnh báo). Kết quả: **0/30 lượt bị loại**.

**Kết quả (30 lượt):**

| Mốc (tính từ lúc ảnh người hiện lên) | Trung vị | KTC 95 % trung vị | p95 | Nhỏ nhất – lớn nhất |
|---|---|---|---|---|
| Âm thanh bắt đầu ra loa (mốc DAC) | 367 ms | [327; 385] | 424 ms | 290 – 435 ms |
| **Nghe thấy tiếng chuông cảnh báo** | **404 ms** | **[364; 422]** | **461 ms** | 330 – 473 ms |
| Bắt đầu nghe câu "người phía trước" | 566 ms | [525; 584] | 623 ms | 489 – 634 ms |

**Tách theo chặng (trung vị):**

| Chặng | Thời gian | Giải thích |
|---|---|---|
| Màn hình → camera iPhone nhận khung hình | 129 ms | Gồm độ trễ hiển thị của màn hình, phơi sáng, truyền không dây, giải mã |
| Camera → FSM xếp "người" ở mức HIGH | 206 ms | YOLO + chờ ảnh độ sâu mới (độ sâu chạy ~8 Hz) + đồng bộ + FSM. Riêng xử lý khung cho kết quả HIGH: 114 ms |
| FSM → lệnh phát âm | 0,4 ms | |
| Lệnh phát → mẫu âm thanh đầu ra DAC | 21 ms | Luồng âm thanh luôn mở, clip dựng sẵn |
| DAC → micro thu được | 38 ms | Xử lý âm thanh của loa/micro MacBook |
| Tiếng chuông → bắt đầu câu nói | 161 ms | Độ dài tiếng chuông |

**Ý nghĩa với người đi bộ:** ở tốc độ 1,0–1,4 m/s, trong 404 ms người dùng đi thêm 0,40–0,57 m (p95:
0,46–0,65 m) trước khi nghe chuông. Ngưỡng cảnh báo HIGH là ≤ 1,5 m, nên khi nghe chuông người dùng còn
khoảng 0,9–1,1 m tới vật. Khi nghe xong tên vật (566 ms) thì còn khoảng 0,7–0,9 m.

**Độ trễ phát của TTS** (`do_tre_loa_tts.json`, 15 lượt mỗi loại, loa MacBook):

| Cách phát | Trung vị | p95 |
|---|---|---|
| Clip câu cảnh báo dựng sẵn (app dùng cách này) | 72 ms | 77 ms |
| Tiếng bíp (cảnh báo khi đang OCR/VQA/đọc tiền) | 58 ms | – |
| Gọi `say` trực tiếp (không dựng sẵn) | 867 ms | 871 ms |

**Độ trễ riêng của camera** (nháy đen/trắng trên màn hình, 30 lượt):

| Camera | Trung vị | KTC 95 % | p95 | Lượt bắt được |
|---|---|---|---|---|
| iPhone 15 Plus (Continuity Camera) | 101 ms | [98; 106] | 113 ms | 30/30 |
| FaceTime HD trong máy (tắt đèn phòng) | 84 ms | [74; 94] | 241 ms | 25/30 |

Số 101 ms ở đây khác 129 ms trong bảng chặng vì hai phép đo dùng tiêu chí phát hiện đổi khung khác nhau
(nháy toàn màn hình so với đổi ảnh trên lưới 8×8). Lượt FaceTime khi bật đèn phòng cho dữ liệu không dùng
được (chỉ bắt 12/30), đã loại (`…_KHONG_DUNG.json`).

**Gợi ý viết:** "Độ trễ đầu–cuối được đo trên hệ thống thật, gồm camera, toàn bộ pipeline và loa, bằng
micro thu lại âm thanh cảnh báo. Qua 30 lượt, thời gian từ lúc vật xuất hiện trước camera đến lúc người dùng
nghe tiếng chuông cảnh báo có trung vị 404 ms (KTC 95 %: 364–422 ms; p95: 461 ms). Tên vật bắt đầu được đọc
sau 566 ms. Phần lớn độ trễ nằm ở camera (khoảng 130 ms) và xử lý phát hiện–độ sâu (khoảng 200 ms); phát âm
thanh chỉ mất khoảng 60 ms nhờ câu cảnh báo được dựng sẵn (gọi bộ tổng hợp giọng nói trực tiếp mất 867 ms).
Ở tốc độ đi bộ 1,0–1,4 m/s, người dùng đi thêm khoảng 0,4–0,6 m trước khi nghe cảnh báo, vẫn còn khoảng
1 m so với ngưỡng cảnh báo 1,5 m."

### Kết quả 2. Cấu hình phần cứng đích và khối lượng

| Thành phần | Thiết bị | Vai trò | Khối lượng |
|---|---|---|---|
| Máy tính | MacBook Pro 13 inch M1, 16 GB, đặt trong ba lô | Chạy toàn bộ mô hình (MPS/MLX/Apple Vision), không cần mạng | 1,4 kg |
| Camera | iPhone 15 Plus gắn giá đeo ngực, nối không dây qua Continuity Camera | Cung cấp khung hình 1280×720, 30 fps | 0,201 kg |
| Âm thanh | Loa của máy (khi đo) | Phát cảnh báo | – |
| **Tổng** | | | **≈ 1,6 kg** (chưa gồm ba lô, giá đeo) |

**Gợi ý viết:** "Nguyên mẫu chạy trên MacBook Pro 13 inch M1 16 GB đặt trong ba lô; camera là iPhone 15 Plus
đeo ngang ngực, truyền hình không dây qua Continuity Camera. Tổng khối lượng thiết bị mang theo khoảng
1,6 kg. Cấu hình này phù hợp để thử nghiệm và chứng minh khả năng chạy hoàn toàn cục bộ, nhưng chưa thực tế
khi dùng hằng ngày vì khối lượng và việc phải mang máy tính. Hướng triển khai là chạy trực tiếp trên điện
thoại (Core ML), khi đó khối lượng chỉ còn khoảng 0,2 kg; iPhone dòng Pro còn có cảm biến LiDAR cho độ sâu thật."

### Kết quả 3. Năng lượng (đo sơ bộ)

Số liệu: `nang_luong_so_bo.json`. Công suất xả của **cả máy** (gồm màn hình) đọc từ cảm biến pin
(`ioreg AppleSmartBattery`), rút sạc, màn hình luôn sáng, app chạy ở chế độ Cảnh báo, không mở cửa sổ.

| Lượt | Camera | Thời gian | Công suất trung bình | Khoảng | Pin |
|---|---|---|---|---|---|
| 1 | FaceTime trong máy | 5,5 phút | 18,6 W | 17,2 – 19,9 W | 37 % → 32 % |
| 2 | iPhone (cấu hình đích) | 4,9 phút | 17,9 W | 16,9 – 19,4 W | 29 % → 25 % |
| **Gộp** | | **10,4 phút** | **≈ 18 W** | 16,9 – 19,9 W | |

**Suy ra thời gian chạy:** pin máy đo đã qua 704 chu kỳ, còn 4086/5103 mAh (≈ 80 %), tức khoảng 46,6 Wh →
**chạy được khoảng 2,6 giờ** từ 100 % (≈ 38–40 % pin mỗi giờ). Với pin mới (58,2 Wh) là khoảng 3,2 giờ.

**Gợi ý viết:** "Đo sơ bộ trong khoảng 10 phút ở chế độ Cảnh báo, rút sạc, màn hình sáng: cả máy tiêu thụ
khoảng 18 W (16,9–19,9 W). Với pin 58,2 Wh của máy, hệ thống chạy được khoảng 3 giờ (2,6 giờ trên máy thử
nghiệm có pin đã chai còn 80 %). Con số này đủ cho một buổi thử nghiệm hoặc một chuyến đi ngắn, nhưng chưa
đủ cho cả ngày; khi máy để trong ba lô thì màn hình có thể tắt, nên mức tiêu thụ thực tế thấp hơn."

### Chưa đo / hạn chế cần ghi trong khoá luận

- **Năng lượng chỉ là đo sơ bộ:** tổng 10,4 phút (hai lượt ngắn), bắt đầu ở mức pin thấp (37 % và 29 %),
  **chưa đo lượt nền** khi app tắt, nên chưa tách được phần công suất do riêng app. Màn hình luôn sáng khi đo.
  Chưa đo pin tiêu hao của iPhone khi làm camera. Muốn đo đủ: sạc đầy, rồi
  `python scripts/do_nang_luong.py --phut 30 --nhan app` và `--phut 10 --nhan nen` (xem `CLI.md`).
- **Âm thanh đo bằng loa của MacBook.** Nếu người dùng đeo tai nghe Bluetooth thì độ trễ tăng thêm (thường
  vài trăm ms, **chưa đo**). Tai nghe có dây hoặc truyền xương có dây gần như không thêm độ trễ.
- **Kích thích là ảnh trên màn hình**, không phải vật thật tiến lại gần; độ trễ hiển thị của màn hình (≤ 1
  khung quét 60 Hz) đã nằm trong số đo nên số đo hơi lớn hơn độ trễ thật. Chỉ đo với vật "người".
- Số đo trong phòng, ánh sáng ổn định; ngoài trời hoặc thiếu sáng chưa đo.

### Sửa lỗi trong công cụ đo cũ (để không trích số sai)

- Câu "đã tự kiểm định thời gian (lệch ≈ 10–20 ms)" về `scripts/do_tre_am_thanh.py` trong tài liệu trả lời
  phản biện cũ **là sai**: công cụ cũ lấy mốc micro theo độ trễ danh nghĩa, sớm khoảng 210 ms. Nay đã dùng
  mốc phần cứng ADC/DAC và kiểm định lại.
- Cách đo cũ dùng nền đen (gây cảnh báo "vật cản" giả) và ngưỡng âm lượng (bỏ lỡ 6/15 clip lời trong phòng
  có quạt). Số liệu chính thức dùng `scripts/do_tre_dau_cuoi_that.py`.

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
