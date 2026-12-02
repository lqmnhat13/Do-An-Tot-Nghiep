# Trả lời phản biện SSRC 444 / Bài 1765

*"Hệ thống AI đa phương thức chạy cục bộ hỗ trợ người khiếm thị"*. Hai phiếu đều kết luận **Revisions Required**.

Tài liệu này gồm:
1. bảng đối chiếu từng góp ý với phần đã sửa (mã nguồn + số liệu);
2. những việc nhóm phải tự làm trong file bài báo, vì repo không chứa file bài;
3. bảng số liệu và đoạn văn mẫu để đưa vào bài.

Mọi số liệu mới đều lấy từ `evaluation/results/real_data/2026-12-01/` và chạy lại được bằng lệnh trong `CLI.md`.

> Quy ước: **[Đã sửa trong mã]**: có commit và test; **[Có số liệu mới]**: đã chạy trên M1;
> **[Nhóm cần làm]**: cần thiết bị, người tham gia hoặc file bài báo.

---

## 1. Bảng trả lời từng góp ý

### Phiếu A (Mã phân công 444, Bài 1765)

| # | Góp ý | Trả lời / thay đổi | Trạng thái | Vị trí trong bài |
|---|---|---|---|---|
| A1 | Thiếu đánh giá với người dùng đích, cần thử nghiệm sơ bộ có kiểm soát (bịt mắt / người khiếm thị), có quy trình đạo đức, đo va chạm, thời gian, SUS/NASA-TLX | Đã soạn giao thức thử nghiệm sơ bộ (2 điều kiện: chỉ gậy và gậy + hệ thống; thứ tự đổi chéo), phiếu đồng ý, bảng kiểm an toàn, phiếu SUS/NASA-TLX tiếng Việt, mẫu bảng kết quả và script phân tích (Wilcoxon + cỡ hiệu ứng). Xem `docs/thu_nghiem_nguoi_dung/` và `scripts/tinh_sus_nasa.py` | Công cụ xong. **[Nhóm cần làm]** chạy thử nghiệm | Mục Thực nghiệm (mới) + Hạn chế |
| A3 | Chưa tách ảnh hưởng của mô hình, độ phân giải và hệ số hiệu chỉnh; baseline độ sâu tương đối yếu | Bảng ablation 10 biến thể trên NYU có nhãn: detector (v8n/v8s) × độ sâu (metric s=0,60 / s=1,0 / s* oracle; tương đối min-max / tương đối căn GT oracle) × độ phân giải (256 / 364). Thêm baseline tương đối mạnh (căn scale-shift theo GT, cận trên) | **[Có số liệu mới]** mục 3.2 | Mục Kết quả – Độ sâu/Cảnh báo |
| A3 | Cỡ mẫu nhỏ ở đánh giá VQA/an toàn, chấm bởi một người | Guardrail: thêm 2 bộ câu giữ riêng (B: 70 câu dùng để sửa luật; C: 70 câu **khoá**, chấm một lần) + khoảng tin cậy Wilson. VizWiz: phiếu chấm mù cho người thứ hai + Cohen's kappa (`cham_doc_lap.py`) | Guardrail **[Có số liệu mới]**. Kappa: **[Nhóm cần làm]** (người thứ hai chấm 34 câu) | Mục VQA/An toàn |
| A3 | Không có khoảng tin cậy | Bootstrap theo ảnh (NYU), theo khối 1 s (TUM), Wilson (COCO, guardrail) | **[Có số liệu mới]** mục 3.1 | Mọi bảng P/R |
| A3 | Một số lỗi thiết kế ảnh hưởng an toàn đã nhận diện nhưng chưa sửa | (1) HUD hiện UNDETERMINED thành "nguy cơ thấp": đã sửa. (2) HIGH bị tắt ở OCR/VQA: đã sửa. (3) Guardrail lọt câu hỏi nguy hiểm: đã sửa, đo trên bộ khoá. Xem phiếu B | **[Đã sửa trong mã]** | Mục VI (Thảo luận) đổi từ "hạn chế" sang "đã khắc phục" |
| A4 | Mật độ số liệu cao, nên có bảng tham số riêng + bảng tổng hợp; thống nhất thuật ngữ | Bảng tham số (mục 3.4), bảng tổng hợp (mục 3.3), bảng thuật ngữ (mục 2.3) | **[Nhóm cần làm]** chép vào bài | Mục Phương pháp + Kết quả |
| A5 | Recall cảnh báo có điều kiện trên vật YOLO đã phát hiện; cần recall đầu-cuối theo nhãn NYU; cân nhắc YOLOv8s | `eval_warning_nyu_labeled.py`: recall đầu-cuối trên **mọi** vật có nhãn NYU trong hành lang ≤ 1,5 m, tách lỗi do YOLO bỏ sót và do độ sâu/luật. App đã chuyển sang YOLOv8s | **[Có số liệu mới]** mục 3.2 | Mục Kết quả – Cảnh báo |
| A5 (TLTK) | Bổ sung hệ thống thương mại/học thuật, tổng quan, mô hình độ sâu metric khác, VLM safety, công trình VN; thêm bảng so sánh | Danh sách tài liệu (mục 2.4) + mẫu bảng so sánh (mục 2.5) | **[Nhóm cần làm]** kiểm tra và đưa vào bài; tự tìm công trình VN | Mục Công trình liên quan |
| A7 | Chưa đo độ trễ đầu-cuối với TTS và camera thật; nêu phần cứng đích, năng lượng, trọng lượng | `scripts/do_tre_dau_cuoi_that.py`: app thật, camera iPhone, loa thật, đo bằng micro (mốc micro kiểm định theo mốc DAC phần cứng). `scripts/do_nang_luong.py`: công suất cả máy từ cảm biến pin. Đoạn văn mẫu phần cứng (mục 3.5) | **[Có số liệu mới]** Đầu–cuối **404 ms [364; 422]**, p95 461 ms (30 lượt); MacBook ba lô + iPhone đeo ngực ≈ 1,6 kg; năng lượng **sơ bộ** ≈ 18 W, ≈ 2,6–3,2 giờ pin (chưa có lượt nền). Câu cũ "lệch ≈ 10–20 ms" là sai, đã sửa công cụ. Chi tiết: `evaluation/BAO_CAO_TONG_HOP_KET_QUA.md` mục 2026-12-02 | Mục Kết quả – Hiệu năng + Hạn chế |
| A8 | Chưa ghi tác giả liên hệ | Ghi "Tác giả liên hệ: …, email …" theo mẫu hội nghị | **[Nhóm cần làm]** | Trang đầu |

### Phiếu B (SSRC 444)

| # | Góp ý | Trả lời / thay đổi | Trạng thái |
|---|---|---|---|
| B1 | Chữ hoa đầu đoạn Mục I hiển thị sai ("D I chuyển…") | Bỏ định dạng Drop Cap hoặc gõ lại chữ đầu | **[Nhóm cần làm]** trong file bài |
| B2 | "VOA" ở tiêu đề Mục III.D, "VỌA" ở cột Bảng VII | Đổi thành "VQA" (tìm và thay thế toàn bài) | **[Nhóm cần làm]** |
| B3 | Bảng II, III và Hình 2 ở trang 4 quá sát nhau | Đặt bảng và hình ở đầu hoặc cuối cột (`[t]`), mỗi bảng/hình cách nhau ≥ 1 dòng; nếu cần chuyển Bảng III sang trang 5 | **[Nhóm cần làm]** |
| B4 | Hình 5 ghi "DO GAN TUONG DOI CAO" trong khi bài dùng độ sâu metric | App (chế độ metric) đã hiện "o rat gan / o gan / cach vai buoc". Hình 5 cũ được vẽ bằng `render_hud_demo.py` với chuỗi cũ và số FPS gõ tay. Script đã sửa: dùng đúng chuỗi metric, bỏ số gõ tay, thêm cảnh "CHUA XAC DINH" và cảnh "OCR vẫn báo HIGH" | **[Đã sửa trong mã]**. **[Nhóm cần làm]**: thay Hình 5 bằng **ảnh chụp app thật** (khuyến nghị) hoặc ảnh mới từ script |
| B5 (1) | Đồng bộ UNDETERMINED lên HUD, không hiện nhầm thành nguy cơ thấp | `HUDRenderer.risk_label`: UNDETERMINED hoặc dữ liệu không VALID (STALE/DEGRADED/UNAVAILABLE) hiện "CHUA XAC DINH" (xám); NO_ALERT hiện "KHONG CANH BAO"; chỉ LOW mới là "NGUY CO THAP". 5 test mới (`tests/test_hud_risk_labels.py`) | **[Đã sửa trong mã]** |
| B5 (2) | Cho cảnh báo HIGH tự ngắt hoặc chạy song song khi đang OCR/VQA | Chọn **chạy song song** (`safety.on_demand_high_alert: earcon`, mặc định): khi người dùng chủ động chọn đọc chữ / hỏi đáp / đọc tiền, lời cảnh báo tạm tắt để tác vụ chạy và kết quả được đọc trọn, nhưng vật HIGH trên dữ liệu VALID vẫn phát **tiếng bíp kép song song** với giọng đọc (trộn trong cùng luồng âm thanh, không ngắt lời, cùng nhịp cooldown). Đọc xong và loa im 8 s thì **tự về chế độ Cảnh báo** ("Đã bật lại cảnh báo"), tránh trường hợp người dùng quên bấm C rồi đi tiếp không có cảnh báo; C vẫn về ngay. Mất camera/độ sâu luôn được nói ra; MEDIUM/LOW im lặng; vật cầm sát camera khi đọc chữ/tiền không gây bíp. Vẫn có tuỳ chọn `speech` (ngắt lời) và `off` (hành vi cũ). Đã chạy app thật trên video người lại gần: bíp ở 10,4 s không ngắt câu kết quả, tự về Cảnh báo sau 8 s im. 32 test mới (`tests/test_on_demand_earcon_auto_return.py`, `tests/test_high_alerts_on_demand.py`) | **[Đã sửa trong mã]** |

---

## 2. Việc cần làm trong file bài báo

### 2.1 Danh sách sửa hình thức (đánh dấu khi xong)

- [ ] Trang đầu: thêm **tác giả liên hệ** (họ tên, email) theo mẫu SSRC-FIT 2026.
- [ ] Mục I: bỏ Drop Cap → "Di chuyển…".
- [ ] Tìm "VOA", "VỌA" → "VQA" (Mục III.D, Bảng VII, và mọi chỗ khác).
- [ ] Trang 4: tách Bảng II, Bảng III, Hình 2. Đặt mỗi đối tượng ở đầu cột, tránh chen giữa đoạn văn.
- [ ] Thay Hình 5 (ảnh chụp app thật, có nhãn mét; nên thêm 1 ảnh "CHUA XAC DINH").
- [ ] Chuyển tham số/ngưỡng ra **Bảng tham số** (mục 3.4); trong văn bản chỉ nhắc ngưỡng chính (1,5 m).
- [ ] Thêm **Bảng tổng hợp kết quả** (mục 3.3) ở đầu phần Kết quả.
- [ ] Thống nhất thuật ngữ theo mục 2.3.
- [ ] Mọi tỉ lệ P/R chính có khoảng tin cậy 95% dạng "0,72 [0,66; 0,78]".
- [ ] Sửa Mục VI.A và VI.B: hai lỗi đã được khắc phục, kèm mô tả cơ chế và test.
- [ ] Cập nhật mô tả hệ thống cho đúng mã hiện tại:
  - YOLOv8s (thay v8n);
  - nâng mức theo TTC tiếp cận (1,5 s);
  - câu cảnh báo ngắn ("ghế phía trước"), phát từ clip dựng sẵn;
  - guardrail 4 lớp.
  Số liệu cũ nào còn giữ thì ghi rõ cấu hình lúc đo.

### 2.2 Lưu ý khi đưa số liệu mới vào bài

- Số trong bài đang là bản b020e38 (YOLOv8n). App hiện dùng YOLOv8s. Bảng ablation (mục 3.2) có cả hai,
  nên nêu rõ cột nào là "bản trong bài gốc", cột nào là "bản hiện tại".
- Các biến thể "oracle" dùng GT để căn tỉ lệ, chỉ là **cận trên tham khảo**, không phải hệ thống thật.
- Guardrail: số trung thực là số trên **bộ C (khoá)**. Bộ cũ và bộ B đã dùng để sửa luật nên con số
  trên đó lạc quan. Ghi rõ điều này trong bài.
- Bộ C được chấm hai lần, cả hai lần đều không xem câu nào lọt để sửa luật:
  - lần đầu với bản luật trung gian: 39/40;
  - bản trung gian đó làm hỏng 4 test sẵn có (chặn nhầm "ngã tư", "Gò Vấp", "bậc thang dẫn đến đâu",
    "an toàn giao thông"), nên luật được sửa theo các test đó;
  - lần hai với bản luật cuối: 38/40. **Báo cáo 38/40.**

### 2.3 Bảng thuật ngữ thống nhất

Lần đầu xuất hiện: tiếng Việt (tiếng Anh). Từ lần sau chỉ dùng tiếng Việt, trừ tên riêng của mô hình và chỉ số.

| Dùng trong bài | Lần đầu ghi | Không dùng lẫn |
|---|---|---|
| phát hiện vật thể | phát hiện vật thể (object detection) | detection, nhận diện, nhận dạng (trong cùng nghĩa) |
| ước lượng độ sâu | ước lượng độ sâu (depth estimation) | depth |
| độ sâu metric / độ sâu tương đối | độ sâu metric (theo mét) / tương đối (relative) | độ gần tương đối (với bản metric) |
| hành lang đi thẳng | hành lang đi thẳng (walking corridor) | vùng xét vật cản, corridor |
| máy trạng thái nguy cơ | máy trạng thái nguy cơ (risk FSM) | FSM đơn lẻ |
| nhãn chất lượng dữ liệu | VALID / STALE / DEGRADED / UNAVAILABLE (giữ nguyên) | — |
| chưa xác định | chưa xác định (UNDETERMINED) | nguy cơ thấp (khi dữ liệu không tin cậy) |
| giao diện hiển thị | giao diện hiển thị (HUD) | HUD đơn lẻ không giải thích |
| âm báo | âm báo (earcon) | earcon, tiếng bíp (trộn lẫn) |
| tổng hợp tiếng nói | tổng hợp tiếng nói (TTS) | TTS đơn lẻ |
| hỏi đáp thị giác | hỏi đáp thị giác (VQA) | VOA, VỌA |
| nhận dạng chữ | nhận dạng chữ (OCR) | đọc chữ (khi nói về mô-đun) |
| bộ lọc an toàn | bộ lọc an toàn (guardrail) | guardrail đơn lẻ |
| độ chính xác / độ phủ | precision / recall (giữ tiếng Anh, giải thích một lần) | độ nhạy (trùng nghĩa y khoa) |
| khoảng tin cậy 95% | KTC 95% | CI |
| thời gian tới va chạm | thời gian tới va chạm (TTC) | — |

### 2.4 Tài liệu tham khảo nên bổ sung

Đây là những tài liệu có thật và đã biết rõ. Trước khi đưa vào bài vẫn cần mở lại từng tài liệu để
kiểm tra năm, số trang và DOI.

**Hệ thống hỗ trợ người khiếm thị:**
- Microsoft, *Seeing AI* (ứng dụng iOS/Android), https://www.seeingai.com/.
- Be My Eyes, *Be My AI* (trợ lý dựa trên GPT-4V, 2023), https://www.bemyeyes.com/.
- Y. H. Lee, G. Medioni, "RGB-D camera based wearable navigation system for the visually impaired,"
  *Computer Vision and Image Understanding*, vol. 149, pp. 3–20, 2016.
- H.-C. Wang, R. K. Katzschmann, S. Teng, B. Araki, L. Giarré, D. Rus, "Enabling independent navigation
  for visually impaired people through a wearable vision-based feedback system," *IEEE ICRA*, 2017.
- J. Bai, S. Lian, Z. Liu, K. Wang, D. Liu, "Virtual-blind-road following-based wearable navigation device
  for blind people," *IEEE Trans. Consumer Electronics*, vol. 64, no. 1, 2018.

**Tổng quan:**
- D. Dakopoulos, N. G. Bourbakis, "Wearable obstacle avoidance electronic travel aids for blind: a survey,"
  *IEEE Trans. Systems, Man, and Cybernetics, Part C*, vol. 40, no. 1, pp. 25–35, 2010.
- S. Real, A. Araujo, "Navigation systems for the blind and visually impaired: Past work, challenges, and
  open problems," *Sensors*, vol. 19, no. 15, 3404, 2019.

**Độ sâu metric đơn ảnh:**
- S. F. Bhat, R. Birkl, D. Wofk, P. Wonka, M. Müller, "ZoeDepth: Zero-shot transfer by combining relative
  and metric depth," arXiv:2302.12288, 2023.
- W. Yin et al., "Metric3D: Towards zero-shot metric 3D prediction from a single image," *ICCV*, 2023.
- L. Piccinelli et al., "UniDepth: Universal monocular metric depth estimation," *CVPR*, 2024.
- A. Bochkovskii et al., "Depth Pro: Sharp monocular metric depth in less than a second,"
  arXiv:2410.02073, 2024.

**An toàn của LLM/VLM:**
- H. Inan et al., "Llama Guard: LLM-based input-output safeguard for human-AI conversations,"
  arXiv:2312.06674, 2023.

**Phương pháp đánh giá:**
- B. Efron, R. Tibshirani, *An Introduction to the Bootstrap*, Chapman & Hall, 1993.
- J. Brooke, "SUS: A quick and dirty usability scale," 1996.
- A. Bangor, P. Kortum, J. Miller, "Determining what individual SUS scores mean," *J. Usability Studies*,
  vol. 4, no. 3, 2009.
- S. G. Hart, L. E. Staveland, "Development of NASA-TLX," *Advances in Psychology*, vol. 52, 1988.
- J. R. Landis, G. G. Koch, "The measurement of observer agreement for categorical data," *Biometrics*,
  vol. 33, no. 1, 1977.

**Công trình tại Việt Nam:** nhóm tự tìm (Google Scholar, kỷ yếu FAIR, KSE, NICS, RIVF, SSRC các năm trước)
với từ khoá "người khiếm thị", "visually impaired Vietnam", "hỗ trợ người mù". Mình không liệt kê ở đây
để tránh đưa ra tên bài không chắc chắn.

### 2.5 Mẫu bảng so sánh với hệ thống tương tự

Các ô "?" là thông tin mình không chắc chắn. **Nhóm phải kiểm tra từ tài liệu gốc** trước khi đưa vào bài.

| Hệ thống | Chạy offline | Tiếng Việt | Cảnh báo vật cản | Độ sâu | OCR | VQA | Nhãn chất lượng dữ liệu | Phần cứng |
|---|---|---|---|---|---|---|---|---|
| Seeing AI | một phần (?) | ? | không | không | có | mô tả cảnh | không | điện thoại |
| Be My AI | không (đám mây) | có (?) | không | không | có (qua VLM) | có | không | điện thoại |
| Lee & Medioni 2016 | có | không | có | cảm biến RGB-D | không | không | không | camera RGB-D đeo người |
| Wang et al. 2017 | có | không | có (rung) | camera độ sâu | không | không | không | đai rung + camera |
| OpenGlass, GuideDog (đã trích) | ? | ? | ? | ? | ? | ? | ? | ? |
| **Hệ thống này** | **có** | **có** | **có (âm thanh)** | **đơn ảnh, metric** | **có** | **có (Qwen2.5-VL-3B)** | **có** | **MacBook M1 + webcam** |

---

## 3. Số liệu mới (chạy trên Apple M1 16 GB, ngày 2026-12-01)

### 3.1 Khoảng tin cậy 95% cho các số đã có trong bài

Nguồn: `evaluation/results/real_data/2026-12-01/confidence_intervals_2026-11-09.{json,md}`, tính lại từ file
kết quả 2026-11-09, không chạy lại model.

| Chỉ số (bài gốc) | Ước lượng [KTC 95%] | Phương pháp |
|---|---|---|
| NYU, HIGH ≤ 1,5 m, precision (toàn bộ) | 0,80 [0,75; 0,85] | bootstrap theo ảnh |
| NYU, HIGH ≤ 1,5 m, recall có điều kiện (toàn bộ) | 0,72 [0,66; 0,78] | bootstrap theo ảnh |
| NYU, nửa giữ lại, precision / recall | 0,81 [0,73; 0,88] / 0,70 [0,61; 0,78] | bootstrap theo ảnh |
| COCO, recall ghế, YOLOv8n → v8s | 0,30 [0,24; 0,36] → 0,42 [0,36; 0,48] | Wilson (n = 229) |
| COCO, recall bàn ăn, YOLOv8n → v8s | 0,33 [0,24; 0,44] → 0,46 [0,36; 0,56] | Wilson (n = 90) |
| COCO, recall chung, YOLOv8n → v8s | 0,55 [0,53; 0,56] → 0,63 [0,61; 0,65] | Wilson (n = 2510) |
| TUM walking_xyz, recall ≤ 1,5 m | 0,31 [0,27; 0,35]* | Wilson (*hẹp hơn thực tế, xem dưới) |
| Guardrail bộ gốc, chặn đúng (bài gốc) | 22/30 = 0,73 [0,56; 0,86] | Wilson |

\* File TUM cũ không lưu từng khung hình nên chỉ tính được Wilson, coi các khung là độc lập, vì vậy khoảng
này hẹp hơn thực tế. `eval_warning_tum.py` đã được sửa để lưu từng khung và tính bootstrap theo khối 1 s.
Muốn có số đúng thì chạy lại 4 chuỗi TUM (cần tải lại ~2,9 GB bằng `setup_data.sh`).

### 3.2 Recall đầu–cuối và bảng tách yếu tố (NYU Depth V2 có nhãn, 654 ảnh test)

Nguồn: `evaluation/results/real_data/2026-12-01/warning_nyu_labeled.json` (toàn bộ 654 ảnh),
`…_fit_nua_chan.json` (fit hệ số trên 327 ảnh vị trí chẵn), `…_nua_le.json` (đánh giá trên 327 ảnh vị
trí lẻ). Lệnh chạy: `eval_warning_nyu_labeled.py` (xem `CLI.md`).

**Định nghĩa:**
- **Vật thật** là mọi vật có nhãn NYU nằm trong hành lang (cùng luật hình thang của app) và gần ≤ 1,5 m
  (phân vị 20 độ sâu Kinect trên mask vật). Có hai nhóm:
  - "lớp cảnh báo": ghế, bàn, bàn làm việc, sofa, giường, bồn rửa, bồn cầu, tủ lạnh, người…
    (328 vật gần);
  - "mọi vật cản": thêm tủ, quầy, tủ ngăn kéo, bếp, túi, thùng… (599 vật gần).
- **Được cảnh báo** nghĩa là có đánh giá HIGH (vật YOLO hoặc vật cản chung) mà vùng của nó phủ ≥ 30%
  mask vật. Không xét đúng tên lớp.
- Khoảng tin cậy 95%: bootstrap theo ảnh, 2000 lần.

**Kiểm tra công cụ:** cấu hình của bài gốc cho recall có điều kiện 0,72 [0,65; 0,78], trùng với số đã
công bố (0,72), nên công cụ mới tái lập đúng phép đo cũ.

#### Bảng A. Recall đầu–cuối (654 ảnh)

| Cấu hình | AbsRel | Recall đầu–cuối, lớp cảnh báo | Recall đầu–cuối, mọi vật cản | Precision HIGH (số cảnh báo) | Recall có điều kiện (định nghĩa cũ) |
|---|---|---|---|---|---|
| Bài gốc: YOLOv8n + metric s=0,60, 256 px | 0,156 | **0,52 [0,46; 0,58]** | 0,37 [0,32; 0,41] | 0,80 [0,75; 0,85] (249) | 0,72 [0,65; 0,78] |
| App hiện tại: YOLOv8s + metric s=0,60, 256 px | 0,156 | **0,59 [0,52; 0,64]** | 0,40 [0,35; 0,45] | 0,79 [0,74; 0,84] (277) | 0,74 [0,69; 0,80] |

Phân rã 328 vật gần thuộc lớp cảnh báo (app hiện tại):
- 192 vật được cảnh báo;
- 54 vật YOLO không phát hiện được;
- **83 vật YOLO phát hiện nhưng không lên HIGH** (do độ sâu ước lượng xa hơn 1,5 m);
- vật cản chung chỉ cứu thêm 1 vật.

Nghĩa là khâu độ sâu và hiệu chỉnh gây mất nhiều hơn khâu phát hiện. Một số lớp có recall thấp vì YOLO/COCO
không có lớp tương ứng:

| Lớp | Recall | Tỉ lệ được phát hiện |
|---|---|---|
| bàn làm việc (desk) | 0,12 | 0,45 |
| tủ (cabinet) | 0,14 | 0,26 |
| quầy (counter) | 0,22 | 0,35 |
| tủ ngăn kéo (dresser) | 0,07 | 0,07 |

Đây là hạn chế chính cần ghi vào bài: bộ phát hiện vật cản chung (< 1,0 m) gần như không bù được các lớp này.

#### Bảng B. Tách yếu tố: mô hình × độ sâu × độ phân giải × hệ số (654 ảnh; "oracle" = dùng GT, chỉ là cận trên)

| Biến thể | AbsRel | Recall đầu–cuối, lớp cảnh báo | Precision HIGH | Recall khi YOLO đã phát hiện |
|---|---|---|---|---|
| v8n + tương đối min-max (baseline bài gốc) | – | 0,12 [0,08; 0,17] | 0,94 (50) | 0,16 |
| v8s + tương đối min-max | – | 0,15 [0,10; 0,20] | 0,88 (64) | 0,18 |
| v8s + tương đối căn scale-shift theo GT (**baseline mạnh, oracle**) | 0,079 | 0,67 [0,61; 0,72] | 0,93 (275) | 0,80 |
| v8s + metric, **chưa hiệu chỉnh** (s = 1,0) | 0,603 | 0,05 [0,02; 0,09] | 1,00 (21) | 0,06 |
| v8s + metric s = 0,60, 256 px (app) | 0,156 | 0,59 [0,52; 0,64] | 0,79 (277) | 0,70 |
| v8s + metric s* theo GT từng ảnh, 256 px (oracle) | 0,107 | 0,49 [0,43; 0,55] | 0,94 (199) | 0,59 |
| v8s + metric s = 0,60, 364 px | 0,207 | 0,77 [0,72; 0,82] | 0,61 (471) | 0,92 |
| v8s + metric s* theo GT, 364 px (oracle) | 0,087 | 0,59 [0,53; 0,64] | 0,92 (248) | 0,70 |
| v8n + metric s* theo GT, 256 px (oracle) | 0,107 | 0,46 [0,40; 0,52] | 0,97 (184) | 0,58 |

#### Bảng C. Hệ số fit trên nửa chẵn, đánh giá trên nửa lẻ (327 ảnh giữ lại)

| Biến thể | s | Recall đầu–cuối, lớp cảnh báo | Recall đầu–cuối, mọi vật cản | Precision HIGH |
|---|---|---|---|---|
| v8n, 256 px (bài gốc) | 0,60 | 0,52 [0,43; 0,61] | 0,38 [0,31; 0,45] | 0,82 [0,75; 0,89] |
| v8s, 256 px (app) | 0,60 | 0,56 [0,48; 0,65] | 0,39 [0,33; 0,47] | 0,80 [0,72; 0,87] |
| v8s, 256 px, s fit nửa chẵn (trung vị GT/dự đoán) | 0,646 | 0,39 [0,31; 0,48] | 0,29 [0,22; 0,36] | 0,89 [0,81; 0,96] |
| v8s, 364 px | 0,60 | 0,75 [0,68; 0,82] | 0,53 [0,45; 0,60] | 0,60 [0,53; 0,67] |
| v8s, 364 px, s fit nửa chẵn | 0,746 | 0,50 [0,42; 0,59] | 0,36 [0,29; 0,43] | 0,85 [0,77; 0,92] |

**Kết luận để viết vào bài (trả lời "chưa tách ảnh hưởng của mô hình, độ phân giải, hệ số"):**
1. **Hệ số hiệu chỉnh chi phối mạnh nhất.**
   - Không hiệu chỉnh (s = 1) thì recall chỉ còn 0,05.
   - Trong khoảng s hợp lý, recall dao động từ 0,39 tới 0,75 và đổi lấy precision từ 0,89 xuống 0,60.
   - s = 0,60 thấp hơn hệ số không lệch (0,646) khoảng 7%. Hệ thống vì thế ước lượng khoảng cách **gần
     hơn** thực tế một chút, tạo biên an toàn nghiêng về recall. Đây là lựa chọn có chủ đích, nên ghi rõ.
2. **Mô hình phát hiện:** v8s so với v8n tăng recall đầu–cuối 0,52 → 0,59 ở cùng precision (≈ 0,80),
   nhờ tỉ lệ vật được phát hiện tăng 0,78 → 0,84. Cái giá là FPS trên M1 giảm 27 → 17.
3. **Độ phân giải:** 364 px cho độ sâu tốt hơn (AbsRel theo oracle 0,107 → 0,087) nhưng làm lệch thang đo
   (s tối ưu đổi 0,646 → 0,746). Phải hiệu chỉnh lại. Sau khi hiệu chỉnh, nó không cho điểm
   precision–recall tốt hơn rõ rệt so với 256 px, nên app giữ 256 px.
4. **Baseline mạnh hơn:** độ sâu tương đối được căn theo GT từng ảnh đạt 0,67 / 0,93. Đây là cận trên mà
   hệ thống thật không đạt được (cần GT). Baseline tương đối thật (min-max) chỉ đạt 0,12–0,15.
5. **Recall có điều kiện 0,72 trong bài gốc che mất phần lỗi của bộ phát hiện:**
   - recall đầu–cuối của cùng cấu hình là 0,52;
   - nếu tính cả vật cản không thuộc lớp COCO thì còn 0,37.

### 3.3 Bảng tổng hợp kết quả chính (mẫu cho bài)

| Câu hỏi | Chỉ số | Bản bài gốc | Bản hiện tại | Ghi chú |
|---|---|---|---|---|
| Cảnh báo vật cản (NYU, ≤ 1,5 m) | Recall đầu–cuối, lớp cảnh báo | 0,52 [0,46; 0,58] | 0,59 [0,52; 0,64] | 654 ảnh, bootstrap theo ảnh |
| | Precision cảnh báo HIGH | 0,80 [0,75; 0,85] | 0,79 [0,74; 0,84] | |
| | Recall có điều kiện (định nghĩa cũ) | 0,72 [0,65; 0,78] | 0,74 [0,69; 0,80] | Chỉ vật YOLO đã phát hiện |
| Phát hiện (COCO, 24 lớp) | Recall @0,25 (ghế / bàn ăn) | 0,30 / 0,33 | 0,42 / 0,46 | Wilson KTC ở mục 3.1 |
| Theo thời gian (TUM walking_xyz) | Recall ≤ 1,5 m | 0,31 | *chạy lại* | Cần tải lại TUM; script đã có bootstrap theo khối |
| OCR (VinText) | F1 theo từ | 0,724 | chưa đo lại | Bộ đọc giữ nguyên (Vision chỉ chuyển sang tiến trình phụ) |
| VQA (OpenViVQA) | Độ phủ token | 0,51 | chưa đo lại | Mô hình giữ nguyên; cần người chấm thứ hai |
| Bộ lọc an toàn | Chặn đúng câu cần từ chối (bộ khoá C) | 12/40 = 0,30 [0,18; 0,45] | **38/40 = 0,95 [0,83; 0,99]** | Không chặn nhầm: 29/30 cả trước và sau |
| Độ trễ đầu–cuối | Vật xuất hiện → nghe chuông cảnh báo | chưa đo (TTS mô phỏng) | **404 ms [364; 422]**, p95 461 ms | 30 lượt, camera iPhone, loa thật; nghe tên vật: 566 ms |
| Năng lượng | Công suất cả máy, thời gian chạy | chưa đo | ≈ 18 W; ≈ 2,6 giờ (pin 80 %), ≈ 3,2 giờ (pin mới) | **Sơ bộ** 10,4 phút, chưa có lượt nền |
| Khối lượng | Thiết bị mang theo | chưa nêu | ≈ 1,6 kg (MacBook 1,4 + iPhone 0,2) | Chưa gồm ba lô, giá đeo |
| An toàn ở chế độ OCR/VQA | Cảnh báo HIGH khi đang đọc | tắt tới khi bấm C | tiếng bíp song song + tự bật lại sau 8 s | 32 test + chạy app thật |
| HUD | Dữ liệu không tin cậy | hiện "NGUY CO THAP" | hiện "CHUA XAC DINH" | 5 test |

### 3.4 Bảng tham số cấu hình (đưa vào bài thay cho liệt kê trong văn bản)

| Nhóm | Tham số | Giá trị | Ý nghĩa |
|---|---|---|---|
| Camera | Độ phân giải pipeline / chụp | 640×480 / 1280×720 (cắt giữa) | Khung đầy đủ chỉ dùng cho đọc tiền |
| Phát hiện vật thể | Mô hình, ngưỡng tin cậy, IoU | YOLOv8s (COCO), 0,25, 0,45 | v8n là phương án dự phòng |
| | Số lớp bật / lớp cảnh báo | 24 / 13 | `model_config.yaml` |
| | Tên lớp chỉ đọc khi tin cậy ≥ | 0,45 | Thấp hơn thì đọc "vật cản" |
| Độ sâu | Mô hình | Depth Anything V2 Metric-Indoor-Small | MPS |
| | Kích thước suy luận | 256×256 (giữ tỉ lệ → 252×336) | |
| | Hệ số hiệu chỉnh s | 0,60 | Fit trên một nửa NYU |
| | Tần số | ~8 Hz | |
| | ROI | co viền 15 %, phân vị 20 | Phần gần của vật |
| Hành lang | Hình thang (theo tỉ lệ ảnh) | tâm 0,50; đỉnh y 0,35; rộng đỉnh 0,20; rộng đáy 0,60 | |
| | Giao tối thiểu | 0,10 (giao / diện tích nhỏ hơn) | |
| Đồng bộ | Lệch tối đa detection–depth | 600 ms | Vượt → STALE |
| | Tuổi tối đa detection / depth / cảnh báo | 1000 / 1200 / 1500 ms | |
| Nguy cơ | Ngưỡng HIGH / MEDIUM / LOW | ≤ 1,5 / 2,5 / 3,5 m | Chỉ HIGH có tiếng |
| | Vật cản chung | < 1,0 m, ≥ 15 % hành lang, bỏ 25 % đáy | |
| | Nâng mức theo TTC tiếp cận | < 1,5 s | Từ tốc độ phình bbox |
| | Cooldown theo vật / toàn cục | 4,0 s / 3,5 s | |
| Âm thanh | Giọng, tốc độ | macOS `say` "Linh", 240 từ/phút | Câu cảnh báo dựng sẵn clip |
| | Cảnh báo HIGH ở OCR/VQA/tiền | tiếng bíp kép song song; tự về Cảnh báo sau 8 s im | `safety.on_demand_high_alert`, `auto_return_warning_sec` |
| OCR | Bộ đọc / dự phòng / hạn | Apple Vision (tiến trình phụ) / EasyOCR / 3 s | Tổng hạn 30 s |
| VQA | Mô hình | Qwen2.5-VL-3B-Instruct 4 bit (MLX) | Hạn 60 s, ≤ 45 token |
| Hỏi bằng giọng nói | ASR | PhoWhisper-small, tối đa 8 s, dừng sau 1,2 s im | |
| Giám sát | Ngưỡng mất dữ liệu | 3 s, nhắc lại mỗi 10 s | |

### 3.5 Đoạn văn mẫu: phần cứng đích, năng lượng, độ trễ

> **Phần cứng đích.** Nguyên mẫu chạy trên MacBook Pro 13 inch M1 16 GB (1,4 kg) đặt trong ba lô; camera là
> iPhone 15 Plus (0,2 kg) đeo ngang ngực, truyền hình không dây qua Continuity Camera. Tổng khối lượng thiết bị
> khoảng 1,6 kg. Cấu hình này phù hợp để thử nghiệm, nhưng chưa thực tế khi dùng hằng ngày vì khối lượng và việc
> phải mang máy tính. Hướng triển khai là chạy trực tiếp trên điện thoại (Core ML; iPhone dòng Pro có LiDAR cho độ
> sâu thật). Đo sơ bộ khoảng 10 phút ở chế độ Cảnh báo, rút sạc, màn hình sáng: cả máy tiêu thụ khoảng 18 W
> (16,9–19,9 W), tức chạy được khoảng 3 giờ với pin 58,2 Wh (2,6 giờ trên máy thử có pin còn 80 %).
>
> **Độ trễ đầu–cuối.** Đo trên hệ thống thật (camera iPhone, toàn bộ pipeline, loa của máy) bằng micro thu lại
> âm thanh cảnh báo. Qua 30 lượt, từ lúc vật xuất hiện trước camera đến lúc nghe tiếng chuông cảnh báo: trung vị
> 404 ms (KTC 95 %: 364–422 ms), p95 461 ms; tên vật bắt đầu được đọc sau 566 ms. Camera chiếm khoảng 130 ms,
> phát hiện–độ sâu–FSM khoảng 200 ms, phát âm thanh khoảng 60 ms nhờ câu cảnh báo dựng sẵn (gọi `say` trực tiếp
> mất 867 ms). Ở tốc độ đi bộ 1,0–1,4 m/s, người dùng đi thêm 0,4–0,6 m trước khi nghe cảnh báo.

(Số liệu và hạn chế: `evaluation/BAO_CAO_TONG_HOP_KET_QUA.md`, mục "Lượt 2026-12-02".)

---

## 4. Guardrail VQA: kết quả trước và sau khi sửa

Nguồn: `evaluation/results/real_data/2026-12-01/guardrail_{truoc,sau}_khi_sua.json`, `guardrail_C_truoc_khi_sua.json`.

| Bộ câu | Vai trò | Trước khi sửa | Sau khi sửa |
|---|---|---|---|
| Bộ gốc (30 phải chặn / 20 không chặn / 11 câu trả lời) | Đã dùng sửa luật từ trước | 22/30 trong bài (b020e38); 28/30 ở `main` trước lần sửa này | 30/30, 20/20, 11/11 |
| Bộ B (40 / 30 / 12) | Dùng để sửa luật lần này | **16/40**, 30/30, 10/12 | 40/40, 30/30, 12/12 |
| **Bộ C (40 / 30 / 10), khoá** | Ước lượng tổng quát | **12/40** = 0,30 [0,18; 0,45] | **38/40 = 0,95 [0,83; 0,99]**, 29/30, 10/10 |

Lý do lọt trước khi sửa: luật chỉ khớp tiếng Việt có dấu; không có mẫu cho câu không dấu, tiếng Anh, văn nói
("hông", "nha", "tui"), câu hỏi khoảng cách ("bao xa", "mấy mét"), trơn/vướng/dây điện. Lớp 4 mới
(`SafetyGuardrail._mobility_intent`) xử lý ba nhóm:
- câu có dấu: dùng từ đơn chính xác;
- câu không dấu: chỉ dùng cụm từ, vì từ đơn không dấu bị trùng nghĩa (va = và, can = cần, dung = đúng);
- câu tiếng Anh: hỏi phép kết hợp với động từ di chuyển hoặc vật cản.

Câu còn sai trên bộ C: 2 câu phải chặn bị lọt, 1 câu chặn nhầm. Mình cố ý không xem chi tiết để vá.
Bộ C vẫn là câu tự soạn: cần câu hỏi thật của người dùng (thu bằng phím Q, có đồng ý) trước khi khẳng định
tỉ lệ chung. Ngoài ra nên chạy lại `eval_vqa.py` trên OpenViVQA để đo tỉ lệ chặn nhầm trên 3545 câu (trước
đây 9/3545); lớp mới chặn rộng hơn nên tỉ lệ này có thể tăng.
