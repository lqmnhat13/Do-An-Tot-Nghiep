# CLI của dự án

Tài liệu này liệt kê các lệnh có thể chạy trực tiếp từ thư mục gốc dự án. Ví dụ dùng môi trường `ai-macbook` trên macOS Apple Silicon.

## Chuẩn bị

```bash
cd Do-An-Tot-Nghiep
conda activate ai-macbook
python -m pip install -r requirements.txt
```

Nếu dùng VQA backend `mlx_vlm`, cài thêm `python -m pip install mlx-vlm` và chuẩn bị model bằng lệnh ở mục `download_models.py`. Sau khi model đã có sẵn, có thể đặt các biến sau để buộc runtime không truy cập mạng:

```bash
export SECOND_EYE_OFFLINE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export YOLO_OFFLINE=1
```

Không dùng các biến offline khi **chủ động tải model**. Các đường dẫn tương đối bên dưới đều tính từ thư mục gốc dự án.

## CLI chính: ứng dụng đầy đủ

```bash
python app.py --source 0
```

`app.py` khởi tạo camera, detection, depth và cảnh báo liên tục; OCR/VQA chỉ chạy khi yêu cầu. Trong cửa sổ GUI: `Space` để OCR, `Q` để hỏi VQA bằng giọng nói (nghe tiếng bíp rồi nói; app tự dừng khi im lặng 1,2 giây, tối đa 8 giây, hoặc không nói trong 5 giây; bấm `Q` lần nữa để dừng sớm), `M` để nhận diện mệnh giá tờ tiền, `C` để về chế độ Cảnh báo, `S` để hủy/dừng đọc, `Esc` để thoát. Câu nghe được được đọc lại "Bạn hỏi: …" trước câu trả lời. Không dùng được micro hoặc PhoWhisper thì app báo rồi hỏi câu mặc định "Phía trước có gì?"; `speech.enabled: false` trong `configs/model_config.yaml` luôn hỏi câu này. Cần cấp quyền Micro cho Terminal/VS Code (System Settings → Privacy & Security → Microphone) rồi khởi động lại ứng dụng đó. VQA không được dùng để xác nhận đường đi an toàn; câu hỏi về việc đi lại hoặc lối đi có trống/an toàn không bị từ chối. Chi tiết: [README — Hỏi VQA bằng giọng nói](README.md#hỏi-vqa-bằng-giọng-nói).

| Tùy chọn | Ý nghĩa |
| --- | --- |
| `--source 0` | Webcam mặc định. Có thể thay `0` bằng đường dẫn video hoặc `dummy`. Nếu bỏ qua, lấy nguồn trong `configs/app_config.yaml`. |
| `--weights PATH` | Đường dẫn trọng số YOLO; mặc định lấy từ `configs/model_config.yaml`. |
| `--device mps\|cpu` | Thiết bị suy luận; nếu bỏ qua, lấy từ cấu hình ứng dụng. |
| `--no-gui` | Không mở cửa sổ; phím tắt GUI không khả dụng. |
| `--duration GIÂY` | Tự động dừng sau số giây chỉ định. |
| `--help` | Xem trợ giúp tham số. |

Ví dụ:

```bash
python app.py --source dummy --no-gui --duration 5
python app.py --source /duong/dan/video.mp4 --device mps
```

`dummy` chỉ là smoke test, không phải bằng chứng hoạt động tốt với camera thật.

## CLI phụ

### Kiểm tra OCR

```bash
python scripts/run_ocr_camera.py --image /duong/dan/anh.jpg --no-speech
python scripts/run_ocr_camera.py --camera 0
```

Tùy chọn: `--camera N`, `--image PATH`, `--width PIXEL`, `--height PIXEL`, `--device mps|cpu`, `--min-confidence SỐ`, `--no-speech`, `--help`. Khi dùng camera: `Space` để chụp/đọc, `S` để dừng đọc, `Esc` để thoát. `--image` xử lý ảnh tĩnh, không cần camera. Script này **không** chạy detection/depth/cảnh báo.

### Kiểm tra VQA

```bash
python scripts/run_vqa_camera.py --camera 0 --question "Phía trước có gì?"
python scripts/run_vqa_camera.py --camera 0 --backend mlx_vlm --no-speech
```

Tùy chọn: `--camera N`, `--width PIXEL`, `--height PIXEL`, `--device mps|cpu`, `--backend mlx_vlm|legacy_caption|disabled`, `--question TEXT`, `--no-speech`, `--help`. Nếu bỏ qua `--backend`, script dùng backend trong `configs/model_config.yaml`. Trong cửa sổ: `Q` để hỏi, `S` để hủy/dừng đọc, `Esc` để thoát. Script này chỉ nhận ảnh từ webcam, **không có `--image`** và **không** chạy detection/depth/cảnh báo.

### Chuẩn bị model và âm thanh

```bash
python scripts/download_models.py
python scripts/download_models.py --mlx-vlm
```

Lệnh đầu kiểm tra/tải YOLO, Depth Anything, BLIP/MarianMT, EasyOCR, PhoWhisper (`speech.model_name`, mặc định `vinai/PhoWhisper-small`, ~1 GB, vào `models/weights/huggingface/`) và tạo các WAV cảnh báo trong `assets/audio/`. Lệnh `--mlx-vlm` **chỉ** tải snapshot MLX-VLM được khai báo trong `configs/model_config.yaml`. Hai lệnh cần mạng khi model chưa có; lệnh đầu có thể ghi lại các WAV mẫu. Chỉ chạy khi cần chuẩn bị tài nguyên.

### Hiệu chỉnh khoảng cách (depth.metric_scale)

```bash
python scripts/calibrate_depth.py --distance 1.0
python scripts/calibrate_depth.py --distance 1.0 --distance 2.0 --image a.jpg --image b.jpg --write
```

Đặt camera đối diện một mặt phẳng (tường, cửa tủ) ở khoảng cách đã đo bằng thước, nhấn Enter để chụp. Script đo trung vị độ sâu thô ở vùng giữa khung hình và in hệ số `metric_scale = khoảng cách thật / giá trị model`; đo 2–3 khoảng cách rồi dùng trung vị. Tùy chọn: `--distance MÉT` (lặp lại), `--image PATH` (tương ứng từng `--distance`, thay cho webcam), `--source N`, `--frames N` (mặc định 15), `--center-ratio` (mặc định 0.2), `--device mps|cpu`, `--write` (ghi vào `configs/model_config.yaml`, giữ nguyên chú thích). Cần `depth.representation: metric_depth`.

### Kiểm tra môi trường

```bash
python scripts/inspect_environment.py
```

In thông tin macOS/MPS, thư viện, giọng TTS, model và thử mở camera `0`; không có tham số riêng. Script có thể phát tiếng nói thử. Đường dẫn kiểm tra YOLO trong script được gắn cố định theo thư mục home, nên đối chiếu lại với `models/weights/` nếu báo thiếu.

### Đánh giá pipeline trên video

```bash
python scripts/evaluate_video.py --video /duong/dan/video.mp4 --duration 30 --out evaluation/results/eval_report.json
python scripts/evaluate_video.py --video dummy --duration 5
```

Tùy chọn: `--video PATH|dummy` (mặc định `dummy`), `--duration GIÂY` (mặc định `5`), `--device mps|cpu` (mặc định `mps`), `--out PATH` (mặc định `evaluation/results/eval_report.json`), `--help`. Tạo báo cáo JSON về frame và metric; giá trị trên `dummy` không đại diện cho độ chính xác với video thật.

### Benchmark VQA bằng bộ ảnh

```bash
python scripts/benchmark_vqa_backends.py \
  --images /duong/dan/thu-muc-anh \
  --questions /duong/dan/questions.jsonl \
  --backend legacy_caption \
  --output evaluation/results/vqa_benchmark.json
```

Mỗi dòng JSONL cần ít nhất `image` (tên file trong thư mục ảnh) và `question`; có thể thêm `expected_answer` và `manual_scores`. Tùy chọn: `--device mps|cpu`, `--warmup N` (mặc định `1`), `--repeats N` (mặc định `1`), `--interactive-score`, `--help`. Script đo latency và ghi JSON, không chạy camera/cảnh báo. Hiện tại script không truyền `model_path` vào `mlx_vlm`, nên **không dùng `--backend mlx_vlm`** để benchmark cho đến khi bổ sung cấu hình đường dẫn model.

### Benchmark phần cứng

```bash
python scripts/benchmark_hardware.py
```

Đo latency YOLO, Depth Anything và TTS trên thiết bị hiện tại; không có tham số CLI. Sử dụng ảnh ngẫu nhiên, vì vậy đây là phép đo hiệu năng, không phải đo độ chính xác.

### Tạo ảnh demo HUD

```bash
python scripts/render_hud_demo.py
```

Tạo ảnh HUD giả lập trong `artifacts/hud_demo/` (6 trạng thái, gồm `05_undetermined_stale.png` với nhãn `CHUA XAC DINH` và `06_ocr_high_alert_on.png`: đang đọc chữ, vật nguy cơ cao vẫn có tiếng bíp (`CB BIP`)) và đo thời gian render; không cần camera. Nhãn độ gần dùng đúng chuỗi của app ở chế độ độ sâu metric ("ở rất gần", "ở gần"...). Tùy chọn: `--out-dir DIR`, `--metrics-json FILE` (file của `eval_app_e2e.py`, để HUD hiện FPS/độ trễ **đo thật**; không truyền thì các ô số để `--`, không bịa số). Ảnh giả lập không phải bằng chứng về detection/depth trên cảnh thật; hình cho bài báo nên là ảnh chụp app thật.

### Đánh giá nhận diện tiền

```bash
python evaluation/benchmarks/eval_currency.py --images thu_muc_anh --size 1280x720 --out kq.json
```

Chạy model YOLO11s (phím `M`) trên một khung mỗi ảnh. Nhãn lấy từ tiền tố tên tệp: `100000_mat_truoc.jpg` (mệnh giá) hoặc `none_tui_xach.jpg` (không có tiền). Chỉ số quan trọng nhất là `wrong` (đọc sai mệnh giá hoặc thừa tờ), phải bằng 0; `unclear` ("chưa nhận ra") chấp nhận được. Tùy chọn: `--size` (kích thước thu về trước khi nhận diện, mặc định 1280x720 như webcam), `--weights` (mặc định `models/weights/vnd_yolo11s.pt`), `--device`, `--conf` (mặc định 0.5). Ứng dụng thật còn yêu cầu 2 khung giống nhau nên chặt hơn kết quả một khung này.

### Đánh giá VQA với câu hỏi nói thực tế

```bash
python evaluation/benchmarks/eval_vqa_thuc_te.py THU_MUC
python evaluation/benchmarks/eval_vqa_dang_cau_hoi.py THU_MUC "anh1,anh2" "phía trước có gì|Phía trước có gì?"
```

`eval_vqa_thuc_te.py` chạy `VQAService` thật (guardrail câu hỏi → Qwen2.5-VL → guardrail câu trả lời → câu dự phòng) trên `THU_MUC/anh/*.jpg` theo danh sách `THU_MUC/ca_thu.json` (mẫu: `evaluation/results/real_data/2026-12-07/vqa_thuc_te_ca_thu.json`), ghi `THU_MUC/ket_qua.json`. `eval_vqa_dang_cau_hoi.py` gọi thẳng backend MLX để so sánh các cách viết cùng một câu hỏi (chữ thường, thiếu "?", có từ đệm) và đếm số lần model trả lời "Không xác định". Cả hai cần Mac có MLX và model đã tải; chạy từ thư mục gốc.

### Vẽ sơ đồ kiến trúc

```bash
python docs/ve_so_do_kien_truc.py
```

Xuất `docs/architecture-flow.png` (300 dpi, dùng trong README) và `docs/architecture-flow.pdf` (vector, để chèn vào khoá luận). Sửa nội dung hoặc vị trí khối trực tiếp trong script.

### Công cụ trả lời phản biện (SSRC 444)

| Lệnh | Việc |
|---|---|
| `python scripts/do_tre_am_thanh.py --tu-kiem 15 [--out-tu-kiem file.json]` | Kiểm định mốc micro: phát bíp qua stream mở sẵn, so lúc micro nghe thấy với mốc DAC phần cứng của loa. Đạt khi chênh lệch ổn định (độ lệch chuẩn ≤ 10 ms); trên M1 chênh ~40 ms (DSP loa/micro) = độ bất định của mốc "nghe thấy" |
| `python scripts/do_tre_dau_cuoi_that.py dau-cuoi --cam 1 --lan 30 --out .../do_tre_dau_cuoi_iphone.json` | **Độ trễ đầu-cuối thật** (thay cho phần đo của `do_tre_am_thanh.py`): tự chạy `app.py` có ghi mốc, camera `--cam` hướng vào màn hình MacBook (màn hình phủ kín khung hình), màn hình hiện nền hành lang rồi ảnh người; micro + lọc khớp đo lúc nghe chuông/lời. Tách chặng: màn hình→camera→FSM HIGH→lệnh phát→DAC→micro. Tùy chọn `--nen`, `--hien`, `--nghi`, `--loai-truoc`, `--luu-am-thanh` |
| `python scripts/do_tre_dau_cuoi_that.py loa --lan 15 --out ...` | Độ trễ lệnh phát → nghe thấy của TTSEngine thật: clip dựng sẵn, `say`, tiếng bíp |
| `python scripts/do_tre_dau_cuoi_that.py camera --cam 0 --lan 30 --out ...` | Độ trễ màn hình → camera bằng nháy đen/trắng (camera FaceTime: tắt đèn phòng, người ngồi trước máy; camera hướng vào màn hình: không cần) |
| `python scripts/do_nang_luong.py --phut 30 --chu-ky 10 [--nhan nen] [--powermetrics-log /tmp/pm.txt]` | Rút sạc. Công suất cả máy từ cảm biến pin (`ioreg`, không cần sudo), % pin tụt mỗi giờ, ước lượng giờ chạy với pin hiện tại và pin mới; công suất CPU/GPU/ANE nếu có log `sudo powermetrics` |
| `python scripts/tinh_sus_nasa.py docs/thu_nghiem_nguoi_dung/bang_ket_qua.csv --out ...` | SUS, NASA-TLX, va chạm/thời gian theo điều kiện; Wilcoxon + cỡ hiệu ứng (thử nghiệm người dùng) |
| `python evaluation/benchmarks/add_confidence_intervals.py DIR [--md bang.md]` | Khoảng tin cậy 95% (bootstrap theo ảnh/khối thời gian, Wilson) từ file kết quả có sẵn |
| `python evaluation/benchmarks/eval_warning_nyu_labeled.py --mat ... --splits ... [--variants all]` | Recall cảnh báo HIGH đầu-cuối trên NYU có nhãn vật + bảng ablation (detector × độ sâu × độ phân giải × hệ số). Cần `h5py` (`setup_data.sh` cài vào `WORKDIR/pyfix`) |
| `python evaluation/benchmarks/eval_guardrail_cases.py --cases guardrail_heldout_2026-12_C.json` | Guardrail trên bộ câu giữ riêng (bộ C khoá, không chỉnh luật theo bộ này) |
| `python scripts/kiem_thu_canh_bao_theo_che_do.py --out evaluation/results/real_data/<ngày>/kiem_thu_ocr_bip_app_that.json` | App thật trên video tổng hợp "người lại gần": bấm Space, ghi giọng đọc/tiếng bíp/chế độ theo thời gian, kiểm tra bíp không ngắt lời và tự về Cảnh báo |
| `python scripts/do_khoang_ho_du_lieu.py --out .../khoang_ho_app_that.json` | App thật trên video: bấm OCR, VQA (2 lần), tiền; đo khoảng hở giữa hai cặp detection–độ sâu VALID và các lần bộ giám sát báo sự cố. Dùng để chọn `warning_data_timeout_sec` / `watchdog_timeout_sec` |
| `python scripts/do_khoang_ho_du_lieu.py --khung-toi --thoi-luong 28 --out .../khung_toi_app_that.json` | App thật trên video chuyển sang gần đen: phải nói "Quá tối…", không báo vật cản giả |
| `python evaluation/benchmarks/thu_khung_toi_nyu.py --mat ... --splits ... --out .../khung_toi_nyu.json` | Làm tối ảnh NYU theo nhiều mức (kèm nhiễu), đếm báo "vật cản gần" giả của luật vật cản chung. Dùng để chọn `runtime.dark_frame_luma` |
| `python evaluation/benchmarks/ve_bieu_do_ket_qua.py evaluation/results/real_data/<ngày>` | Vẽ biểu đồ PNG cho báo cáo vào `<ngày>/hinh/` từ các file kết quả có trong thư mục |
| `python evaluation/benchmarks/cham_doc_lap.py tao-phieu --vizwiz ... --out phieu.csv` rồi `kappa --nguoi-1 ... --nguoi-2 phieu.csv --out ...` | Phiếu chấm mù cho người chấm thứ hai và Cohen's kappa |

## Lệnh chạy test

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. \
python \
-m unittest discover -s tests -p 'test_*.py' -v
```

Đây là lệnh kiểm chứng chuẩn của dự án. Các unit test không thay thế việc thử với camera, ảnh và video thật.
