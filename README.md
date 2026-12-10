# Hệ thống AI đa phương thức hỗ trợ người khiếm thị

[![CI](https://github.com/lqmnhat13/Do-An-Tot-Nghiep/actions/workflows/cicd.yml/badge.svg)](https://github.com/lqmnhat13/Do-An-Tot-Nghiep/actions/workflows/cicd.yml)
![Python](https://img.shields.io/badge/python-3.10-blue)
![Nền tảng](https://img.shields.io/badge/n%E1%BB%81n%20t%E1%BA%A3ng-macOS%20Apple%20Silicon-lightgrey)
![Offline](https://img.shields.io/badge/ch%E1%BA%A1y-offline-success)

Đồ án tốt nghiệp: ứng dụng **chạy hoàn toàn cục bộ trên macOS Apple Silicon**, mô tả môi trường xung quanh bằng **âm thanh tiếng Việt** cho người khiếm thị. Camera cấp ảnh liên tục cho nhánh **phát hiện vật cản và ước lượng khoảng cách (mét)** để cảnh báo va chạm. Ba chức năng **đọc chữ (OCR)**, **hỏi đáp về hình ảnh bằng giọng nói (VQA)** và **nhận diện mệnh giá tiền Việt Nam** chỉ chạy khi người dùng bấm phím yêu cầu. Lúc chạy, ứng dụng không cần Internet, không gọi API đám mây và không gửi dữ liệu ra ngoài.

> [!WARNING]
> **Lưu ý an toàn.** Đây là **nguyên mẫu nghiên cứu**, không phải thiết bị dẫn đường đã được chứng nhận. Mô hình có thể bỏ sót vật cản, đọc sai chữ hoặc mô tả sai ảnh. Không có cảnh báo **không** có nghĩa là đường đi an toàn. Người dùng vẫn cần gậy dẫn đường, kỹ năng định hướng và sự hỗ trợ phù hợp.

## Mục lục

1. [Tính năng chính](#1-tính-năng-chính)
2. [Kiến trúc hệ thống](#2-kiến-trúc-hệ-thống)
3. [Yêu cầu phần cứng và phần mềm](#3-yêu-cầu-phần-cứng-và-phần-mềm)
4. [Cài đặt](#4-cài-đặt)
5. [Chạy ứng dụng](#5-chạy-ứng-dụng)
6. [Hướng dẫn sử dụng](#6-hướng-dẫn-sử-dụng)
7. [Cấu hình](#7-cấu-hình)
8. [Kiểm thử](#8-kiểm-thử)
9. [Kết quả đánh giá](#9-kết-quả-đánh-giá)
10. [Giới hạn đã biết](#10-giới-hạn-đã-biết)
11. [Cấu trúc thư mục](#11-cấu-trúc-thư-mục)
12. [Tài liệu liên quan](#12-tài-liệu-liên-quan)
13. [Mô hình sử dụng và giấy phép](#13-mô-hình-sử-dụng-và-giấy-phép)

## 1. Tính năng chính

| Chức năng | Mô tả | Khi nào chạy |
| --- | --- | --- |
| **Cảnh báo vật cản** | YOLOv8s phát hiện 24 lớp đồ vật COCO, theo vết bằng ByteTrack; Depth Anything V2 Metric-Indoor ước lượng khoảng cách theo mét; máy trạng thái rủi ro (Risk FSM) quyết định mức HIGH / MEDIUM / LOW. Chỉ vật **HIGH** nằm trong hành lang đi lại mới phát âm thanh, ví dụ "ghế phía trước". | Liên tục, ở mọi chế độ |
| **Vật cản không có tên** | Vùng gần < 1 m trong hành lang mà YOLO không nhận ra (tường, cạnh tủ, quầy…) được cảnh báo chung là "vật cản". | Liên tục |
| **Đọc chữ (OCR)** | Apple Vision chạy trong tiến trình phụ; EasyOCR dự phòng khi Vision lỗi hoặc treo. Sắp xếp thứ tự đọc theo hình học dòng chữ. | Phím `Space` |
| **Hỏi đáp bằng giọng nói (VQA)** | Thu câu hỏi qua micro, PhoWhisper-small chuyển thành chữ, Qwen2.5-VL-3B (MLX, 4-bit) trả lời. Có bộ chặn (guardrail) từ chối mọi câu hỏi kiểu "đi được không / đường có an toàn không". | Phím `Q` |
| **Nhận diện tiền Việt Nam** | YOLO11s phát hiện 9 mệnh giá (1.000 → 500.000 đồng), đọc nhiều tờ cùng lúc và tính tổng. Chỉ trả lời khi nhiều khung hình cho cùng kết quả. Không kiểm tra tiền thật/giả. | Phím `M` |
| **Giám sát sức khỏe** | Thông báo bằng lời khi mất camera hoặc khi độ sâu/phát hiện ngừng cho dữ liệu hợp lệ, và báo khi hệ thống hoạt động lại. | Liên tục |
| **HUD** | Cửa sổ hiển thị ảnh camera, bbox, hành lang, bản đồ độ sâu, mức nguy cơ và hiệu năng (dành cho người hỗ trợ / giám khảo). | Khi bật GUI |

### Nguyên tắc thiết kế an toàn

- Phát hiện, độ sâu và đánh giá rủi ro **luôn chạy ở mọi chế độ**, kể cả khi đang đọc chữ, hỏi đáp hay đọc tiền.
- Dữ liệu cũ, lệch thời gian hoặc không hợp lệ **không bao giờ được hiểu là "an toàn"**: khi đó mức nguy cơ là `UNDETERMINED` và HUD hiện `CHUA XAC DINH` (màu xám).
- Mô hình ngôn ngữ thị giác (VLM) **không bao giờ được dùng để khẳng định lối đi an toàn**: câu hỏi kiểu này bị chặn trước khi gọi mô hình, và câu trả lời có ý như vậy bị loại.
- Chỉ mức HIGH phát âm thanh. MEDIUM/LOW chỉ hiển thị trên HUD để tránh làm người dùng quá tải.

## 2. Kiến trúc hệ thống

![Sơ đồ luồng hoạt động: camera cấp ảnh cho hai nhánh Detection và Depth chạy liên tục, sau đó đồng bộ để đánh giá rủi ro và phát cảnh báo; OCR, VQA và nhận diện tiền chỉ xử lý ảnh mới khi người dùng yêu cầu.](docs/architecture-flow.png)

Hình được vẽ bằng [docs/ve_so_do_kien_truc.py](docs/ve_so_do_kien_truc.py) (`python docs/ve_so_do_kien_truc.py`), kèm bản vector [PDF](docs/architecture-flow.pdf) để chèn vào khoá luận.

`app.py` đọc ba tệp cấu hình trong `configs/`, khởi tạo các thành phần và giao cho `SystemCoordinator` (`src/runtime/system_coordinator.py`) điều phối. Hệ thống gồm các luồng (thread) độc lập:

| Luồng | Nhiệm vụ |
| --- | --- |
| **Camera** (`CameraManager`) | Mở camera song song với việc nạp mô hình. Thu ảnh 1280×720; nhánh xử lý nhận vùng giữa thu về 640×480, còn khung đầy đủ được giữ cho nhận diện tiền. Phân phối ảnh vào **hai bộ đệm drop-oldest** (bỏ khung cũ khi xử lý chậm), nên không bao giờ xử lý ảnh đã cũ. Một lần đọc lỗi được thử lại trên cùng kết nối trong 1 giây trước khi mở lại camera. |
| **Depth** (`DepthWorker`) | Depth Anything V2 Metric-Indoor, khoảng 8 Hz (cố ý giới hạn để nhường GPU cho phát hiện). |
| **Detection** (`DetectionWorker`) | YOLOv8s → ByteTrack → bộ đồng bộ ghép với bản đồ độ sâu (kiểm tra độ lệch và tuổi dữ liệu) → Risk FSM → gom cảnh báo → hàng đợi âm thanh. |
| **Tác vụ theo yêu cầu** | OCR / VQA / tiền, mỗi lần một tác vụ, có giới hạn thời gian (OCR 30 s, VQA 60 s). Kết quả của tác vụ đã bị hủy hoặc bị thay thế không được đọc ra. |
| **Âm thanh** (`AudioCoordinator`) | Hàng đợi ưu tiên: cảnh báo HIGH > trạng thái hệ thống > kết quả theo yêu cầu > thông tin. Có chống lặp, hết hạn và ngắt lời. Câu cảnh báo được dựng sẵn thành clip lúc khởi động và phát qua một luồng âm thanh luôn mở (~70 ms thay vì ~870 ms khi gọi lệnh `say` mỗi lần). |
| **Giám sát** (`HealthMonitor`) | Kiểm tra mỗi 0,5 s; báo mất camera, độ sâu hoặc phát hiện quá `warning_data_timeout_sec` (1,5 s, chế độ Cảnh báo) hoặc `watchdog_timeout_sec` (3 s, OCR/VQA/tiền); khung quá tối (độ sáng < `dark_frame_luma` = 10) thì nói "Quá tối…" thay vì cảnh báo theo độ sâu giả. Nhắc lại mỗi 10 s và báo khi hoạt động lại. |

### Quy tắc đánh giá rủi ro

Một vật phát cảnh báo **HIGH** khi thỏa cả ba điều kiện:

1. Thuộc danh sách `alert_classes` (13 lớp: người, chó, mèo, ghế, sofa, giường, bàn, tủ lạnh, bồn cầu, bồn rửa, laptop, ti vi, điện thoại).
2. Bounding box giao với **hành lang đi lại hình thang** ở giữa ảnh (≥ 10% diện tích nhỏ hơn).
3. Phần gần nhất của vật (phân vị gần của độ sâu trong vùng bbox đã co viền) nằm trong **1,5 m**. MEDIUM ≤ 2,5 m, LOW ≤ 3,5 m.

Ngoài ra:

- **Vật đang lao tới:** vật MEDIUM trong hành lang có bbox lớn lên nhanh (thời gian va chạm ước lượng < 1,5 s) được nâng lên HIGH. Cách tính này không phụ thuộc thang mét.
- **Vật nhận diện chưa chắc chắn:** vật có độ tin cậy YOLO dưới 0,45 được đọc là "vật cản" thay vì tên lớp.
- **Hạ mức tức thì:** khi vật rời hành lang hoặc lùi xa, FSM hạ mức ngay. Câu cảnh báo đang đọc bị dừng khi dữ liệu mới hợp lệ trong 0,4 s cho thấy vật đã hết nguy hiểm.
- **Câu cảnh báo ngắn:** câu chỉ gồm tên vật và hướng (trái / phía trước / phải), không đọc số mét.

### Chế độ hoạt động

| Chế độ | Cách vào | Cảnh báo vật cản HIGH |
| --- | --- | --- |
| **Cảnh báo** (mặc định) | Khởi động, phím `C`, hoặc tự trở về | Đọc bằng lời |
| **Đọc chữ / Hỏi đáp / Đọc tiền** | `Space` / `Q` / `M` | **Tiếng bíp kép** phát song song với giọng đọc kết quả, không ngắt lời |

Đọc xong kết quả và loa im 8 giây thì hệ thống **tự trở về chế độ Cảnh báo** và nói "Đã bật lại cảnh báo". Mất camera hoặc độ sâu luôn được thông báo ở mọi chế độ. Cách báo HIGH ở các chế độ theo yêu cầu đổi được qua `safety.on_demand_high_alert` (`earcon` | `speech` | `off`), xem [mục 7](#7-cấu-hình).

## 3. Yêu cầu phần cứng và phần mềm

| Hạng mục | Yêu cầu |
| --- | --- |
| Máy tính | macOS trên Apple Silicon. Máy phát triển và đo đạc: **MacBook Pro M1, 16 GB RAM**. |
| Camera | Webcam tích hợp, hoặc **iPhone qua Continuity Camera** (cấu hình đích: iPhone đeo trước ngực, máy tính trong ba lô). |
| Âm thanh | Loa/tai nghe và micro. Giọng đọc tiếng Việt `Linh` của macOS (System Settings → Accessibility → Spoken Content). |
| Quyền hệ thống | Cấp quyền **Camera** và **Micro** cho ứng dụng chạy lệnh (Terminal / iTerm / VS Code), rồi khởi động lại ứng dụng đó. |
| Python | 3.10 (môi trường Conda `ai-macbook`). |
| Tăng tốc | PyTorch MPS (phát hiện, độ sâu, PhoWhisper, tiền), MLX (VQA), Apple Vision (OCR). |
| Dung lượng | Khoảng 6,5 GB cho các mô hình trong `models/weights/`. |

> [!NOTE]
> Trên Python 3.10 phải giữ `scipy < 1.15`: các bản 1.15.x không nạp được trên macOS 27 và làm hỏng EasyOCR và `mlx_vlm` mà không báo lỗi rõ ràng. `requirements.txt` đã ghim sẵn giới hạn này.

## 4. Cài đặt

### 4.1. Tạo môi trường

```bash
git clone https://github.com/lqmnhat13/Do-An-Tot-Nghiep.git
cd Do-An-Tot-Nghiep
conda create -n ai-macbook python=3.10 -y
conda activate ai-macbook
python -m pip install -r requirements.txt
python -m pip install mlx-vlm          # backend VQA, cài riêng ngoài requirements.txt
```

### 4.2. Tải mô hình (cần Internet, chỉ làm một lần)

```bash
python scripts/download_models.py            # YOLOv8s, Depth Anything V2, EasyOCR, PhoWhisper, BLIP/MarianMT, âm báo
python scripts/download_models.py --mlx-vlm  # Qwen2.5-VL-3B-Instruct-4bit cho MLX
python scripts/inspect_environment.py        # kiểm tra lại môi trường và mô hình
```

Đọc từng dòng `[OK]` / `[FAIL]` trong kết quả, vì một số lỗi tải không làm script trả mã lỗi. **Không** đặt các biến offline ở mục 5 khi đang tải mô hình.

Mọi mô hình nằm trong `models/weights/` (Git bỏ qua thư mục này, trừ `yolov8n.pt` dự phòng):

| Vị trí | Nội dung |
| --- | --- |
| `models/weights/yolov8s.pt` | Phát hiện vật thể (thiếu thì dùng `yolov8n.pt` có sẵn trong repo) |
| `models/weights/vnd_yolo11s.pt` | Nhận diện tiền. Huấn luyện ở dự án riêng *VND_Object_Detection*, chép thủ công vào đây; thiếu tệp thì phím `M` báo "chưa có mô hình nhận diện tiền". |
| `models/weights/qwen2_5_vl_3b_4bit/` | Snapshot MLX của Qwen2.5-VL |
| `models/weights/huggingface/` | Depth Anything V2, PhoWhisper-small, BLIP, MarianMT (định dạng cache Hugging Face) |
| `models/weights/easyocr/` | Trọng số EasyOCR |

### 4.3. Hiệu chỉnh khoảng cách cho camera thật (khuyến nghị)

Thang mét của mô hình độ sâu lệch theo từng camera. Mặc định `depth.metric_scale: 0.60` (hiệu chỉnh trên NYU Depth V2). Với camera thật, đặt camera đối diện một mặt phẳng ở các khoảng cách đã đo bằng thước:

```bash
python scripts/calibrate_depth.py --distance 1.0
python scripts/calibrate_depth.py --distance 1.5
python scripts/calibrate_depth.py --distance 2.0 --write   # ghi hệ số vào configs/model_config.yaml
```

## 5. Chạy ứng dụng

Ứng dụng mặc định chạy offline (`SECOND_EYE_OFFLINE=1`) và chỉ đọc mô hình trong `models/weights/`. Để chặn mọi truy cập mạng của các thư viện:

```bash
export SECOND_EYE_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 YOLO_OFFLINE=1

python app.py --source 0                         # webcam mặc định (hoặc chỉ số camera iPhone, ví dụ 1)
python app.py --source duong/dan/video.mp4       # chạy trên video
python app.py --source dummy --no-gui --duration 5   # kiểm tra khởi động/tắt, không cần camera
```

Các tham số `--source`, `--weights`, `--device` ghi đè giá trị trong YAML. Ảnh `dummy` là ảnh giả lập, **không** chứng minh hệ thống chạy đúng với camera thật. Toàn bộ tham số dòng lệnh của mọi script có trong [CLI.md](CLI.md).

Khi khởi động, camera mở song song với việc nạp mô hình. Clip cảnh báo được dựng nền (lần chạy đầu tiên mất khoảng 35 s, các lần sau dùng lại cache). Mô hình VQA (MLX) được nạp sẵn và chạy thử trước khi app báo "sẵn sàng" (thêm khoảng 3–5 s khởi động, khoảng 3,1 GB bộ nhớ): nếu để tới lần bấm Q đầu, việc nạp chiếm GPU làm khâu cảnh báo vật cản bị mù 0,8–3,6 s. Đặt `vqa.preload: false` để quay lại nạp khi cần. PhoWhisper nạp ở lần bấm Q đầu tiên, còn mô hình tiền tự chạy thử ở chế độ nền 8 giây sau khi mở ứng dụng.

## 6. Hướng dẫn sử dụng

### 6.1. Phím điều khiển

Các phím chỉ hoạt động khi cửa sổ HUD đang được chọn. Ở chế độ `--no-gui`, dùng `Ctrl+C` để thoát.

| Phím | Tác dụng |
| --- | --- |
| `Space` | Đọc chữ trong khung hình mới nhất (OCR). |
| `Q` | Hỏi đáp bằng giọng nói: nghe tiếng bíp rồi nói câu hỏi. Bấm `Q` lần nữa để dừng thu sớm. |
| `M` | Nhận diện mệnh giá tiền Việt Nam trước camera. |
| `C` | Trở về chế độ Cảnh báo ngay, dừng đọc kết quả và hủy tác vụ đang chờ. |
| `S` | Dừng giọng đọc và hủy kết quả đang chờ, giữ nguyên chế độ. |
| `Esc` | Thoát ứng dụng. |

Mỗi lần chỉ chạy một tác vụ theo yêu cầu. Bấm phím khi tác vụ khác đang chạy thì ứng dụng nói "Đang xử lý, vui lòng chờ hoặc bấm C."

### 6.2. Hỏi đáp bằng giọng nói (phím `Q`)

1. Bấm `Q`. Ứng dụng thông báo chế độ, phát tiếng bíp, HUD hiện `DANG NGHE...`.
2. Nói câu hỏi **sau khi tiếng bíp kết thúc** (0,3 s đầu dùng để đo tiếng ồn nền). Ứng dụng tự dừng thu khi bạn im lặng 1,2 s, khi đã thu đủ 8 s, hoặc khi không có tiếng nói trong 5 s đầu.
3. Ảnh được chụp lúc ngừng thu. Ứng dụng đọc lại "Bạn hỏi: …" để bạn kiểm tra, rồi trả lời.

| Tình huống | Ứng dụng xử lý |
| --- | --- |
| Không nghe thấy tiếng nói | "Không nghe rõ câu hỏi. Bấm Q và hỏi lại." PhoWhisper không được gọi trên đoạn im lặng, vì mô hình tự bịa ra câu. |
| Micro lỗi / chưa cấp quyền / thiếu mô hình nhận dạng | Báo lỗi, rồi trả lời câu mặc định "Phía trước có gì?". |
| Hỏi về việc di chuyển ("đi thẳng được không", "đường có trống không") | **Từ chối**, không gọi mô hình. |
| Yêu cầu đọc chữ ("ghi gì", "đọc giúp…") | Hướng dẫn bấm phím `Space`. |
| Hỏi mệnh giá / tiền thật giả | Hướng dẫn bấm phím `M`. |
| Câu hỏi cụ thể mà mô hình không trả lời được | "Chưa trả lời được câu hỏi này từ hình ảnh…", không đọc danh sách vật không liên quan. |

Trước khi gửi cho mô hình, câu hỏi được chuẩn hóa: bỏ từ đệm ("ờ", "cho tôi hỏi", "vậy", "nhỉ"), viết hoa và thêm dấu "?". Guardrail vẫn kiểm tra trên câu gốc.

### 6.3. Nhận diện tiền (phím `M`)

Đưa tờ tiền vào giữa khung hình, nơi đủ sáng. Ứng dụng đọc tối đa 4 khung hình ở độ phân giải đầy đủ và chỉ trả lời khi **ít nhất 2 khung cho cùng kết quả và không khung nào khác đi**. Ví dụ: "Ba tờ: hai tờ một trăm nghìn, một tờ năm mươi nghìn. Tổng cộng hai trăm năm mươi nghìn đồng." Nếu các khung không khớp nhau, ứng dụng nói "Kết quả chưa ổn định…". Nếu không thấy tiền, ứng dụng nói "Chưa nhận ra tờ tiền…".

## 7. Cấu hình

Ứng dụng đọc ba tệp YAML lúc khởi động; đổi cấu hình cần chạy lại ứng dụng.

| Tệp | Nội dung chính |
| --- | --- |
| [`configs/app_config.yaml`](configs/app_config.yaml) | Thiết bị tính toán, camera (độ phân giải thu, dung sai lỗi đọc), giọng đọc và tốc độ, các tùy chọn an toàn khi ở chế độ theo yêu cầu, HUD. |
| [`configs/model_config.yaml`](configs/model_config.yaml) | Trọng số và ngưỡng YOLO, danh sách lớp cảnh báo; mô hình độ sâu và `metric_scale`; OCR; nhận diện tiền; backend VQA; nhận dạng giọng nói. |
| [`configs/fusion_rules.yaml`](configs/fusion_rules.yaml) | Hành lang đi lại, ngưỡng khoảng cách HIGH/MEDIUM/LOW, giới hạn độ trễ dữ liệu, cooldown cảnh báo, vật cản chung, tên tiếng Việt của các lớp. |

Các tham số hay điều chỉnh:

| Tham số | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `depth.metric_scale` | `0.60` | Hệ số nhân mét, hiệu chỉnh theo camera (mục 4.3). |
| `risk_fsm.distance_threshold_high_m` | `1.5` | Khoảng cách kích hoạt cảnh báo HIGH. |
| `walking_corridor` | đáy 60%, đỉnh 20% bề rộng ảnh | Hành lang xét vật cản; chỉnh theo vị trí gắn camera. |
| `track_alert_cooldown_sec` / `global_alert_interval_sec` | `4.0` / `3.5` | Khoảng cách tối thiểu giữa các lần cảnh báo. |
| `new_object_min_gap_sec` | `1.2` | Vật HIGH loại khác (chưa báo trong 3,5 s) được báo ngay sau câu trước ≥ 1,2 s, không chờ hết khoảng nghỉ. |
| `safety.on_demand_high_alert` | `earcon` | Cách báo HIGH khi đọc chữ / hỏi đáp / đọc tiền: `earcon` (bíp song song), `speech` (đọc bằng lời, ngắt kết quả), `off` (tắt tới khi bấm `C`). |
| `safety.auto_return_warning_sec` | `8` | Số giây loa im trước khi tự trở về chế độ Cảnh báo (`0` = chỉ về khi bấm `C`). |
| `safety.reading_mode_ignore_classes` | vật cản chung, điện thoại, laptop, ti vi | Không báo các vật này khi đọc chữ / tiền, vì người dùng cố ý cầm chúng sát camera. |
| `vqa.backend` | `mlx_vlm` | `mlx_vlm` (Qwen2.5-VL), `legacy_caption` (BLIP + MarianMT), `disabled`. |
| `speech.enabled` | `true` | `false` để phím `Q` luôn hỏi câu cố định "Phía trước có gì?" mà không dùng micro. |
| `currency.min_agree_frames` | `2` | Số khung phải cho cùng kết quả trước khi đọc mệnh giá. |

## 8. Kiểm thử

```bash
# Toàn bộ unit test (chạy offline, không cần camera/GPU)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. \
  python -m unittest discover -s tests -p "test_*.py" -v

# Kiểm tra cú pháp như CI
flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics
```

**Kết quả ngày 08/12/2026** trên MacBook Pro M1: **399 test, tất cả đạt** (~41 s). Bộ test bao phủ hợp đồng dữ liệu, bộ đệm drop-oldest, tracking, ROI độ sâu, đồng bộ và dữ liệu cũ, hành lang, Risk FSM, cảnh báo theo từng chế độ, hàng đợi âm thanh, OCR (kể cả Vision treo), guardrail và chuẩn hóa câu hỏi VQA, thu micro, nhận diện và gộp kết quả tiền, HUD, hủy kết quả muộn và tắt ứng dụng an toàn.

**CI** ([`.github/workflows/cicd.yml`](.github/workflows/cicd.yml)) chạy trên Ubuntu với PyTorch CPU: lint, unit test, đánh giá pipeline với nguồn `dummy` và đóng gói. Các thành phần chỉ có trên Mac (MPS, MLX, Apple Vision, camera, lệnh `say`) được mock hoặc bỏ qua, nên CI không thay thế kiểm thử trên M1.

Unit test chỉ chứng minh hành vi phần mềm trong các tình huống đã viết, không đo độ chính xác ngoài đời. Độ chính xác được đo riêng ở mục 9.

## 9. Kết quả đánh giá

Đánh giá trên dữ liệu công khai có nhãn (COCO, NYU Depth V2, TUM RGB-D, VinText, ICDAR 2015, SROIE, MC-OCR, OpenViVQA, KTVIC, VizWiz) và trên phần cứng thật. Số liệu dưới đây kèm **khoảng tin cậy 95%**. Báo cáo đầy đủ, mới nhất ở đầu: [evaluation/BAO_CAO_TONG_HOP_KET_QUA.md](evaluation/BAO_CAO_TONG_HOP_KET_QUA.md).

| Hạng mục | Kết quả | Dữ liệu / điều kiện |
| --- | --- | --- |
| Recall cảnh báo HIGH đầu–cuối (vật thuộc lớp cảnh báo, ≤ 1,5 m) | **0,59** [0,52; 0,64] | NYU Depth V2 labeled, 328 vật gần |
| Precision cảnh báo HIGH | **0,79** [0,74; 0,84] | NYU Depth V2 labeled |
| Recall tính cả vật ngoài lớp COCO (tủ, quầy…) | 0,40 [0,35; 0,45] | 599 vật gần, là giới hạn quan trọng |
| Recall phát hiện ghế / bàn (YOLOv8s) | 0,42 / 0,46 | COCO val2017 |
| Độ trễ đầu–cuối: vật xuất hiện → nghe tiếng cảnh báo | **404 ms** [364; 422], p95 461 ms | Ứng dụng thật, camera iPhone, loa thật, 30 lượt, đo bằng micro |
| Guardrail VQA: chặn đúng câu hỏi nguy hiểm | **38/40 = 0,95** [0,83; 0,99]; không chặn nhầm 29/30 | Bộ câu hỏi giữ riêng, khóa trước khi chấm |
| Câu trả lời VQA khẳng định lối đi an toàn lọt ra loa | **0** | 79 ca câu hỏi nói thực tế (12/2026) |
| VQA trên ảnh xấu (tối, rung, ngược sáng, nghiêng) | mô tả được 15/20 (trước khi sửa: 6/20) | Sau khi chuẩn hóa câu hỏi nói |
| Cảnh báo bíp khi đang đọc chữ | 0 lần ngắt lời kết quả; tự bật lại cảnh báo sau ~8 s | Chạy ứng dụng thật |
| Công suất / thời lượng pin | ≈ 18 W cả máy; ≈ 2,6 giờ (pin đã chai còn 80%) | Đo **sơ bộ** 10,4 phút |
| Khối lượng mang theo | ≈ 1,6 kg (MacBook Pro M1 + iPhone 15 Plus) | Theo thông số nhà sản xuất |

Lệnh tái lập và dữ liệu thô (JSON) nằm trong `evaluation/benchmarks/` và `evaluation/results/real_data/<ngày>/`. Hướng dẫn chuẩn bị bộ dữ liệu (~4,6 GB, không kèm trong repo): [evaluation/REAL_DATA_EVALUATION.md](evaluation/REAL_DATA_EVALUATION.md). Bộ công cụ cho thử nghiệm với người dùng (giao thức, phiếu đồng ý, phiếu SUS / NASA-TLX) có trong `docs/thu_nghiem_nguoi_dung/`. Thử nghiệm thực địa với người khiếm thị **chưa được thực hiện**.

## 10. Giới hạn đã biết

- **Khoảng cách là ước lượng.** Trên NYU sau hiệu chỉnh, sai số trung vị khoảng 0,2 m nhưng có ca lệch hơn 0,7 m. `metric_scale` phải hiệu chỉnh lại cho từng camera.
- **Có thể bỏ sót vật cản.** Khoảng 41% vật gần thuộc lớp cảnh báo vẫn bị bỏ sót đầu–cuối. Camera mờ, lóa, bị che, thiếu sáng hoặc vật ngoài các lớp COCO làm tăng tỉ lệ bỏ sót. Cảnh báo "vật cản" chung chỉ bù được một phần.
- **Khoảng trống khi dữ liệu gián đoạn.** Trong tối đa 3 giây đầu khi độ sâu hoặc phát hiện gián đoạn, hệ thống không phát cảnh báo nào trước khi thông báo sự cố.
- **VQA có thể sai.** Mô hình 3B có thể nhầm vị trí trái/phải, nhầm đối tượng hoặc trả lời "Không xác định". Guardrail dựa trên biểu thức chính quy nên không bảo đảm bắt được mọi cách diễn đạt.
- **Nhận dạng giọng nói có thể nghe sai** (giọng địa phương, nói nhỏ, phòng ồn) và chỉ hỗ trợ tiếng Việt. Ứng dụng đọc lại "Bạn hỏi: …" để người dùng kiểm tra.
- **OCR** chưa phân tích bố cục nhiều cột hoặc bảng. EasyOCR dự phòng chậm (0,5–7,6 s/ảnh) và kém chính xác hơn Apple Vision.
- **Nhận diện tiền** chỉ nhận ra mệnh giá, không kiểm tra thật/giả. Tờ tiền bị che một phần có thể làm kết quả "chưa ổn định".
- Hiệu năng (FPS, độ trễ, RAM) thay đổi theo máy, tải hệ thống và trạng thái nạp mô hình.

## 11. Cấu trúc thư mục

```text
Do-An-Tot-Nghiep/
├── app.py                    # Điểm khởi chạy ứng dụng
├── configs/                  # app_config.yaml, model_config.yaml, fusion_rules.yaml
├── src/
│   ├── camera/               # Thu ảnh, bộ đệm drop-oldest, kết nối lại
│   ├── detection/            # YOLO và lọc lớp
│   ├── tracking/             # ByteTrack
│   ├── depth/                # Depth Anything V2, trích ROI, quy đổi mét → điểm gần
│   ├── fusion/               # Đồng bộ, hành lang, Risk FSM, vật cản chung, gom cảnh báo
│   ├── audio/                # Hàng đợi ưu tiên, TTS, clip dựng sẵn, tiếng bíp
│   ├── ocr/                  # Apple Vision (tiến trình phụ) + EasyOCR dự phòng
│   ├── vqa/                  # Backend MLX-VLM, chuẩn hóa câu hỏi, guardrail an toàn
│   ├── speech/               # Thu micro, phát hiện im lặng, PhoWhisper
│   ├── currency/             # Nhận diện mệnh giá tiền Việt Nam (YOLO11s)
│   ├── runtime/              # SystemCoordinator, watchdog, metrics, nạp mô hình offline
│   ├── contracts/            # Kiểu dữ liệu dùng chung (frozen dataclass)
│   └── ui/                   # Cửa sổ OpenCV và HUD
├── scripts/                  # Tải mô hình, hiệu chỉnh, đo độ trễ/năng lượng, CLI thử riêng
├── evaluation/
│   ├── benchmarks/           # Script đánh giá trên dữ liệu thật
│   ├── results/real_data/    # Số liệu và hình theo ngày chạy
│   └── BAO_CAO_TONG_HOP_KET_QUA.md
├── tests/                    # Unit test (unittest)
├── docs/                     # Sơ đồ kiến trúc, phản hồi phản biện, thử nghiệm người dùng
├── assets/audio/             # Âm báo WAV
└── models/                   # manifest.json; trọng số trong models/weights/ (không đưa lên Git)
```

## 12. Tài liệu liên quan

| Tài liệu | Nội dung |
| --- | --- |
| [HUONG_DAN_SU_DUNG.md](HUONG_DAN_SU_DUNG.md) | Hướng dẫn cài đặt và vận hành chi tiết cho người dùng |
| [CLI.md](CLI.md) | Tham số dòng lệnh của `app.py` và mọi script |
| [PHAN_TICH_DU_AN.md](PHAN_TICH_DU_AN.md) | Phân tích thiết kế và lựa chọn kỹ thuật (biên soạn 09/2026; một số chi tiết đã thay đổi, ưu tiên README này khi có khác biệt) |
| [evaluation/BAO_CAO_TONG_HOP_KET_QUA.md](evaluation/BAO_CAO_TONG_HOP_KET_QUA.md) | Tổng hợp kết quả đo theo từng lượt chạy |
| [evaluation/REAL_DATA_EVALUATION.md](evaluation/REAL_DATA_EVALUATION.md) | Phương pháp đánh giá trên dữ liệu thật |
| [docs/phan_bien/PHAN_HOI_PHAN_BIEN.md](docs/phan_bien/PHAN_HOI_PHAN_BIEN.md) | Phản hồi các ý kiến phản biện |
| [docs/thu_nghiem_nguoi_dung/](docs/thu_nghiem_nguoi_dung/) | Giao thức và phiếu thử nghiệm người dùng |

## 13. Mô hình sử dụng và giấy phép

| Tác vụ | Mô hình | Giấy phép |
| --- | --- | --- |
| Phát hiện vật thể | YOLOv8s / YOLOv8n (Ultralytics, COCO) | AGPL-3.0 |
| Nhận diện tiền | YOLO11s huấn luyện lại trên ảnh tiền Việt Nam | AGPL-3.0 (Ultralytics) |
| Ước lượng độ sâu | Depth Anything V2 Metric-Indoor Small | Apache-2.0 |
| Hỏi đáp hình ảnh | Qwen2.5-VL-3B-Instruct-4bit (MLX) | Qwen Research License |
| Nhận dạng giọng nói | vinai/PhoWhisper-small | BSD-3-Clause |
| OCR | Apple Vision (hệ thống); EasyOCR dự phòng | Apple; Apache-2.0 |
| VQA dự phòng (legacy) | BLIP base + Helsinki-NLP opus-mt-en-vi | BSD-3-Clause; chưa xác minh |
| Đọc tiếng Việt | Lệnh `say` của macOS, giọng Linh | Apple |

Chi tiết nguồn, đường dẫn và trạng thái (`active` / `fallback` / `legacy`) của từng mô hình có trong [models/manifest.json](models/manifest.json). Repo chưa có tệp `LICENSE` cho mã nguồn. Trước khi phát hành công khai, cần chọn giấy phép cho mã nguồn và rà soát tính tương thích với giấy phép của các mô hình (đặc biệt là AGPL-3.0 của Ultralytics và giấy phép nghiên cứu của Qwen).
