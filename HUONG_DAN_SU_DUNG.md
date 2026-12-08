# Hướng dẫn sử dụng hệ thống AI đa phương thức hỗ trợ người khiếm thị

> Cập nhật ngày 08/12/2026, đối chiếu với mã nguồn trên nhánh `main` (bộ test 399/399 đạt). Thiết bị mục tiêu: macOS trên Apple Silicon M1, 16 GB RAM. Tổng quan kiến trúc và kết quả đánh giá xem [README.md](README.md).

## Mục lục

1. [Hệ thống làm được gì?](#gioi-thieu)
2. [Chuẩn bị trước khi cài đặt](#chuan-bi)
3. [Cài môi trường Python và thư viện](#cai-dat)
4. [Chuẩn bị model để sử dụng offline](#model)
5. [Kiểm tra camera, âm thanh và môi trường](#kiem-tra)
6. [Khởi động ứng dụng](#khoi-dong)
7. [Sử dụng các chức năng hằng ngày](#su-dung)
8. [Đọc thông tin trên giao diện](#giao-dien)
9. [Thay đổi cấu hình](#cau-hinh)
10. [Thử riêng VQA với câu hỏi tùy chọn](#vqa-rieng)
11. [Kiểm thử, benchmark và lưu log](#danh-gia)
12. [Xử lý lỗi thường gặp](#xu-ly-loi)
13. [Kịch bản trình diễn và bảng thao tác nhanh](#trinh-dien)
14. [Phạm vi xác minh của hướng dẫn](#xac-minh)

<a id="gioi-thieu"></a>
## 1. Hệ thống làm được gì?

Ứng dụng dùng camera để nhận biết một số vật thể, ước lượng khoảng cách (theo mét, cần hiệu chỉnh cho từng camera) và đưa ra cảnh báo bằng giọng nói tiếng Việt. Người dùng còn có thể nhấn phím để đọc chữ trong ảnh, nói một câu hỏi về khung cảnh trước camera, hoặc nhận diện mệnh giá tiền Việt Nam.

| Chức năng | Cách kích hoạt trong ứng dụng chính | Kết quả |
|---|---|---|
| Quan sát và cảnh báo | Tự chạy sau khi khởi động; nhấn `C` để quay lại | Vật thể xuất hiện trên giao diện; một số tình huống tạo âm báo/lời cảnh báo |
| Đọc chữ — OCR | Nhấn `SPACE` | Chụp ảnh hiện tại, nhận dạng chữ và đọc kết quả |
| Nhận diện mệnh giá tiền | Đưa một hoặc vài tờ tiền vào giữa khung hình, đủ sáng, rồi nhấn `M` | Đọc từng mệnh giá và tổng tiền (ví dụ "Hai tờ: một tờ một trăm nghìn, một tờ năm mươi nghìn. Tổng cộng một trăm năm mươi nghìn đồng."); nói "Chưa nhận ra tờ tiền…" hoặc "Kết quả chưa ổn định…" khi chưa chắc chắn |
| Hỏi về khung cảnh — VQA | Nhấn `Q`, nghe tiếng bíp rồi nói câu hỏi | Chụp ảnh lúc hỏi xong, đọc lại câu đã nghe và trả lời bằng giọng nói |
| Về chế độ Cảnh báo ngay | Nhấn `C` | Dừng đọc kết quả, huỷ tác vụ đang chờ, bật lại lời cảnh báo |
| Dừng lời nói/yêu cầu hiện tại | Nhấn `S` | Ngắt âm thanh, vô hiệu kết quả on-demand đang chờ; giữ chế độ hiện tại |
| Thoát | Nhấn `ESC` | Dừng ứng dụng và đóng cửa sổ |

Detection, depth và đánh giá nguy cơ tiếp tục hoạt động trong mọi chế độ. Khi bạn chọn đọc chữ (Space), hỏi đáp (Q) hoặc đọc tiền (M), lời cảnh báo tạm tắt để kết quả được đọc trọn; nếu có vật nguy cơ cao, bạn vẫn nghe **tiếng bíp kép** chồng lên giọng đọc — hãy dừng lại và kiểm tra bằng gậy. Đọc xong và loa im khoảng 8 giây, hệ thống tự nói "Đã bật lại cảnh báo" và về chế độ Cảnh báo. Mất camera hoặc dữ liệu độ sâu luôn được nói ra. Khi đọc chữ hoặc đọc tiền, tờ giấy/tờ tiền/điện thoại bạn cầm sát camera không gây tiếng bíp. Cấu hình ở `configs/app_config.yaml` → `safety` (`on_demand_high_alert`: `earcon` | `speech` | `off`; `auto_return_warning_sec`). Nhấn `C` để về chế độ Cảnh báo. MEDIUM/LOW chỉ là thông tin hiển thị, không phát âm thanh.

Đây là bản mẫu phục vụ nghiên cứu và trình diễn. Mức nguy cơ thấp hoặc không có lời cảnh báo không xác nhận rằng đường đi an toàn. Khoảng cách theo mét là ước lượng của mô hình độ sâu. Giao diện và lời cảnh báo không hiển thị hay đọc số mét, chỉ dùng mức mô tả ("ở rất gần", "ở gần"…). Hệ số `depth.metric_scale` cần hiệu chỉnh cho từng camera (mục 9.2a). Khi thử nghiệm, nên quan sát tại chỗ hoặc trong khu vực được kiểm soát, có người hỗ trợ khi cần; không dùng kết quả để thay thế phương tiện hỗ trợ di chuyển đang có.

**Cách đọc tài liệu:** người cài đặt lần đầu đọc từ mục 2 đến 6. Khi máy đã sẵn sàng, người vận hành có thể bắt đầu từ mục 7 và dùng bảng cuối tài liệu. Kiến trúc và giải thích kỹ thuật chi tiết nằm trong [PHAN_TICH_DU_AN.md](PHAN_TICH_DU_AN.md); toàn bộ tham số dòng lệnh nằm trong [CLI.md](CLI.md).

<a id="chuan-bi"></a>
## 2. Chuẩn bị trước khi cài đặt

### 2.1. Thiết bị và phần mềm

Chuẩn bị:

- Máy Mac Apple Silicon; cấu hình mục tiêu của đề tài là M1 với 16 GB bộ nhớ hợp nhất.
- Webcam tích hợp, camera ngoài, hoặc iPhone dùng làm camera qua Continuity Camera (cấu hình đích của đề tài: iPhone đeo trước ngực, máy tính trong ba lô).
- Loa hoặc tai nghe, và micro (cho câu hỏi bằng giọng nói).
- Conda dành cho Apple Silicon và môi trường Python 3.10.
- Mã nguồn dự án đã có trên máy.
- Kết nối mạng cho lần cài thư viện, tải model và tải giọng đọc nếu máy chưa có.
- Dung lượng đĩa: khoảng 6,5 GB cho các mô hình trong `models/weights/`, cộng thêm môi trường Python.

Không cần CUDA. Nhánh PyTorch dùng MPS nếu khả dụng; backend VQA MLX dành cho Apple Silicon. Chạy trên Windows/Linux không phải đường sử dụng đầy đủ được hướng dẫn ở đây vì phần camera và TTS phụ thuộc macOS.

### 2.2. Xác định thư mục gốc

Trên máy hiện tại, mở Terminal và chạy:

```bash
cd Do-An-Tot-Nghiep   # thay bằng đường dẫn nơi đã lưu mã nguồn
pwd
ls app.py requirements.txt configs
```

Kết quả cần thấy là đường dẫn dự án và các tệp/thư mục nêu trên.

**Các lệnh bên dưới đều được chạy từ thư mục gốc này**, trừ khi được ghi khác. Chạy ở thư mục khác có thể khiến ứng dụng không đọc đúng YAML, weights hoặc âm thanh do nhiều đường dẫn là tương đối.

### 2.3. Chọn cách chuẩn bị môi trường

Nếu đã có môi trường `ai-macbook`, dùng môi trường đó để kiểm tra trước. Không cần tạo lại hoặc nâng cấp tất cả thư viện chỉ để mở ứng dụng.

Nếu cài trên máy mới, tạo môi trường riêng ở mục 3.

<a id="cai-dat"></a>
## 3. Cài môi trường Python và thư viện

### 3.1. Dùng môi trường đã có

```bash
conda env list
conda activate ai-macbook
python --version
python -c 'import sys, platform; print(sys.executable); print(platform.machine())'
```

Cần kiểm tra:

- Tên môi trường xuất hiện trong `conda env list`.
- Python thuộc đúng môi trường vừa kích hoạt.
- Phiên bản dùng cho dự án là Python 3.10.
- Kiến trúc Python nên là `arm64` trên Apple Silicon. Nếu hiện `x86_64`, kiểm tra lại bản Conda/Python đang chạy trước khi cài MLX.

Nếu môi trường đã có nhưng Terminal chưa kích hoạt được, có thể gọi trực tiếp interpreter của môi trường, ví dụ với Anaconda cài ở `/opt/anaconda3`:

```bash
/opt/anaconda3/envs/ai-macbook/bin/python --version
```

Trong các lệnh tiếp theo, có thể thay `python` bằng đường dẫn đầy đủ này.

### 3.2. Tạo môi trường mới khi chưa có

Chỉ chạy bước này nếu `ai-macbook` chưa tồn tại:

```bash
conda create -n ai-macbook python=3.10
conda activate ai-macbook
```

Conda sẽ liệt kê các gói cần cài và yêu cầu xác nhận. Nếu muốn thử môi trường mới mà giữ nguyên môi trường cũ, dùng một tên khác, chẳng hạn `second-eye-test`, ở cả lệnh tạo và kích hoạt. Cú pháp quản lý môi trường tham khảo [tài liệu Conda](https://docs.conda.io/projects/conda/en/stable/user-guide/tasks/manage-environments.html).

Nếu Terminal báo `conda: command not found`, cần cài hoặc khởi tạo Conda cho shell trước. Có thể dùng [hướng dẫn cài đặt Conda chính thức](https://docs.conda.io/projects/conda/en/stable/user-guide/install/index.html), chọn bản tương ứng Apple Silicon; sau đó mở lại Terminal.

### 3.3. Cài các thư viện chính

Khi có mạng, từ thư mục dự án:

```bash
python -m pip install -r requirements.txt
python -m pip check
```

Dùng `python -m pip` giúp cài vào đúng interpreter đang sử dụng. `pip check` kiểm tra xung đột dependency được khai báo; kết quả không có lỗi chưa đủ bảo đảm mọi thư viện native tương thích khi chạy chung.

> **Lưu ý scipy:** trên Python 3.10 phải giữ `scipy < 1.15` (đã ghim trong `requirements.txt`). Các bản 1.15.x không nạp được trên macOS 27 và làm EasyOCR, `mlx_vlm` hỏng mà không báo lỗi rõ ràng. Nếu lỡ nâng cấp, chạy `python -m pip install "scipy<1.15"`.

### 3.4. Cài MLX-VLM nếu sử dụng cấu hình VQA mặc định

YAML hiện chọn `vqa.backend: mlx_vlm`. Thư viện tương ứng chưa nằm trong `requirements.txt`, nên cần cài thêm:

```bash
python -m pip install mlx-vlm
python -m pip check
```

Nếu chỉ muốn thử camera/detection/depth và câu mô tả dự phòng, có thể chọn backend `disabled` theo mục 9.3 và chưa cài MLX-VLM. Không nên hiểu `disabled` là tắt toàn bộ nút VQA: ứng dụng chính vẫn có thể trả thông tin từ kết quả nhận diện.

Repository chưa có bộ phiên bản khóa đầy đủ đã được xác nhận ổn định. Vì vậy các lệnh cài đặt trên là quy trình theo khai báo của dự án, không phải cam kết rằng bất kỳ phiên bản mới nhất nào cũng hoạt động cùng nhau.

<a id="model"></a>
## 4. Chuẩn bị model để sử dụng offline

### 4.1. Tải nhóm model cơ bản

Khi máy có mạng và môi trường đã được kích hoạt:

```bash
python scripts/download_models.py
```

Lệnh thực hiện các công việc sau:

| Thành phần | Việc script thực hiện |
|---|---|
| YOLOv8s, YOLOv8n | Tải `yolov8s.pt` (mô hình phát hiện chính) và giữ/tải `yolov8n.pt` (dự phòng) vào `models/weights/` |
| Depth Anything V2 | Chuẩn bị bản Metric-Indoor Small (mặc định, theo `depth.hf_repo_id`) và bản relative Small (để có thể chuyển lại) trong `models/weights/huggingface/` |
| BLIP và MarianMT | Chuẩn bị model cho backend mô tả ảnh cũ, kể cả khi YAML đang chọn MLX |
| PhoWhisper-small | Chuẩn bị `vinai/PhoWhisper-small` (~1 GB, BSD-3-Clause, theo `speech.model_name`) trong `models/weights/huggingface/` để nhận dạng câu hỏi VQA bằng giọng nói; ứng dụng chạy offline sau đó |
| EasyOCR vi/en | Chuẩn bị model OCR dự phòng bằng Reader chạy CPU; Apple Vision không cần tải model riêng |
| Âm thanh | Tạo lại `alert_high.wav`, `chime.wav`, `ready.wav` trong `assets/audio/` |

Nếu đã tùy chỉnh các tệp WAV trên, sao lưu trước khi chạy vì script tạo lại chúng. Script hiện chưa có tùy chọn CLI riêng để chỉ tải depth hoặc chỉ tải OCR.

**Mô hình nhận diện tiền** `models/weights/vnd_yolo11s.pt` (YOLO11s, 9 mệnh giá) **không** được script tải: mô hình này được huấn luyện ở dự án riêng *VND_Object_Detection* và chép thủ công vào `models/weights/`. Thiếu tệp này thì mọi chức năng khác vẫn chạy, riêng phím `M` báo "Chưa có mô hình nhận diện tiền".

**Đọc từng dòng `[OK]` và `[FAIL]`.** Ở nhánh chuẩn bị cơ bản, một số hàm bắt lỗi rồi cho script chạy tiếp. Vì vậy dòng `[ALL DONE]` cuối cùng hoặc mã thoát 0 không có nghĩa tất cả model đều đã sẵn sàng.

### 4.2. Tải model VQA MLX riêng

Nếu dùng backend mặc định `mlx_vlm`, chạy thêm:

```bash
python scripts/download_models.py --mlx-vlm
```

Lệnh này **chỉ tải snapshot MLX**, không thay thế lệnh chuẩn bị cơ bản. Script đọc tên repository và thư mục đích trong `configs/model_config.yaml`:

```yaml
vqa:
  mlx_vlm:
    hf_repo_id: "mlx-community/Qwen2.5-VL-3B-Instruct-4bit"
    model_path: "models/weights/qwen2_5_vl_3b_4bit"
```

Đây là đoạn cấu hình minh họa các khóa liên quan; không dùng nó để ghi đè toàn bộ tệp YAML.

### 4.3. Kiểm tra tài nguyên local

```bash
ls -lh models/weights/yolov8s.pt models/weights/yolov8n.pt models/weights/vnd_yolo11s.pt
ls -lh assets/audio/alert_high.wav assets/audio/chime.wav assets/audio/ready.wav
ls models/weights/qwen2_5_vl_3b_4bit
```

Với snapshot MLX, cần có `config.json`, trọng số `.safetensors` và các tệp processor/tokenizer được tải cùng snapshot. Không chỉ sao chép một tệp weights rời. Kiểm tra thư mục tồn tại mới là bước đầu; kiểm chứng đầy đủ cần gọi VQA thực tế khi offline.

Mọi model nằm trong `models/weights/` của dự án:

- YOLO: `models/weights/yolov8s.pt` (dự phòng `yolov8n.pt`); nhận diện tiền: `models/weights/vnd_yolo11s.pt`.
- MLX-VLM: `models/weights/qwen2_5_vl_3b_4bit/` (hoặc đường dẫn local đã cấu hình).
- Depth, BLIP, MarianMT, PhoWhisper: `models/weights/huggingface/` (định dạng cache Hugging Face).
- EasyOCR: `models/weights/easyocr/`.

Sao chép dự án sang máy mới thì mang theo cả `models/weights/` (Git không theo dõi thư mục này, trừ `yolov8n.pt`); thiếu thư mục này ứng dụng sẽ báo thiếu model. Khi bàn giao máy, nên chuẩn bị model bằng chính tài khoản và môi trường sẽ vận hành, rồi kiểm tra lại không có mạng.

### 4.4. Xác nhận khả năng chạy offline

Sau khi tải xong, chạy ứng dụng với các cờ offline:

```bash
SECOND_EYE_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python app.py --source 0
```

Trong lần kiểm tra này, lần lượt thử quan sát, `SPACE`, `Q` và `M`. Chỉ khởi động được cửa sổ chưa xác nhận VQA/nhận dạng giọng nói có model, vì hai nhóm này chỉ nạp ở lần sử dụng đầu tiên.

Có thể ngắt mạng để thử lại sau khi chuẩn bị xong. Khi thiếu tài nguyên, dừng ứng dụng, kết nối mạng và chạy script chuẩn bị; sau đó khởi động lại. Không cần tắt chính sách offline trong ứng dụng chính để khắc phục thiếu model. Script tải chủ động bật quyền tải trong tiến trình của nó.

<a id="kiem-tra"></a>
## 5. Kiểm tra camera, âm thanh và môi trường

### 5.1. Cấp quyền camera

Khi macOS hỏi quyền truy cập camera, cho phép ứng dụng đang chạy Python. Nếu trước đó đã từ chối:

1. Mở **System Settings — Cài đặt hệ thống**.
2. Vào **Privacy & Security — Quyền riêng tư & Bảo mật**.
3. Chọn **Camera**.
4. Bật quyền cho ứng dụng được macOS liệt kê tương ứng với nơi chạy lệnh, chẳng hạn Terminal hoặc IDE.
5. Đóng và mở lại ứng dụng chạy lệnh nếu được yêu cầu, rồi thử camera lần nữa.

Tên mục có thể khác theo ngôn ngữ macOS. Tham khảo [hướng dẫn quyền riêng tư của Apple](https://support.apple.com/en-au/guide/mac-help/-mchl211c911f/mac). Các lệnh vẫn bấm bằng bàn phím; microphone chỉ dùng để nghe câu hỏi VQA sau khi bấm `Q` (mục 5.1a).

### 5.1a. Cấp quyền microphone

Câu hỏi VQA được nói qua microphone. Cấp quyền tương tự mục 5.1 nhưng chọn **Microphone** trong **Privacy & Security — Quyền riêng tư & Bảo mật**, bật cho ứng dụng chạy lệnh (Terminal, iTerm hoặc VS Code), rồi **thoát hẳn và mở lại** ứng dụng đó. Khi chưa có quyền, macOS không báo lỗi mà trả về âm thanh im lặng tuyệt đối; ứng dụng nhận ra trường hợp này, đọc “Không dùng được micro hoặc nhận dạng giọng nói. Hệ thống sẽ mô tả phía trước.” và hỏi câu mặc định “Phía trước có gì?”.

### 5.2. Kiểm tra giọng tiếng Việt và âm báo

Liệt kê giọng đọc có trên máy:

```bash
say -v '?'
```

Tìm giọng `Linh` hoặc giọng tiếng Việt được cài, sau đó thử:

```bash
say -v Linh -r 180 "Xin chào. Đây là phần kiểm tra âm thanh của hệ thống."
afplay assets/audio/chime.wav
```

Cần nghe được câu đọc và âm báo. Nếu không có giọng `Linh`, tìm phần cài đặt giọng nói trong Trợ năng của macOS để bổ sung giọng tiếng Việt khi có mạng, hoặc chọn tên giọng thực có trong cấu hình `audio.voice`. Sau khi chuẩn bị, thử lại trong điều kiện offline.

Nếu câu lệnh có lỗi, chạy trực tiếp như trên để đọc thông báo trong Terminal. TTS của ứng dụng ẩn stderr từ tiến trình `say`, nên cửa sổ ứng dụng có thể không giải thích rõ lỗi tên giọng.

### 5.3. Chạy công cụ kiểm tra môi trường

```bash
python scripts/inspect_environment.py
```

Công cụ sẽ thử import thư viện, kiểm tra MPS, giọng đọc, một số tài nguyên model và mở camera số 0. Lệnh này thực sự sử dụng camera và có thể phát tiếng thử.

| Nội dung cần xem | Cách diễn giải |
|---|---|
| `MPS Available: True` | Môi trường thấy backend MPS; vẫn cần chạy model thật để xác nhận toàn pipeline |
| Camera đọc được frame | Nguồn số 0 hoạt động tại thời điểm kiểm tra |
| Giọng Linh gọi được | Lệnh TTS thử không báo lỗi; vẫn cần nghe xác nhận đúng thiết bị âm thanh |
| `[FAIL]` khi import | Xem lại dependency trong đúng môi trường Python |

Script chưa kiểm tra đầy đủ snapshot MLX, OCR, mô hình tiền và mọi backend. Phần tìm YOLO chỉ kiểm tra `yolov8n.pt` tại `~/Do-An-Tot-Nghiep`, nên nếu dự án ở nơi khác, cảnh báo thiếu weights có thể chỉ do đường dẫn kiểm tra không đúng. Đối chiếu lại bằng các lệnh ở mục 4.3.

<a id="khoi-dong"></a>
## 6. Khởi động ứng dụng

### 6.1. Chạy thường ngày với webcam

```bash
cd Do-An-Tot-Nghiep
conda activate ai-macbook
SECOND_EYE_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python app.py --source 0
```

Ứng dụng in nguồn camera, thiết bị tính toán và đường dẫn YOLO. Camera được mở song song với việc nạp model nên cửa sổ hiện ra sớm; khi phát hiện và độ sâu đã cho dữ liệu hợp lệ, chương trình đọc lời báo sẵn sàng. Lần chạy đầu tiên, các câu cảnh báo được dựng sẵn thành clip âm thanh ở chế độ nền (khoảng 35 giây, lưu trong `assets/audio/tts_cache/`); trong lúc đó các câu chưa dựng xong được đọc bằng lệnh `say` nên chậm hơn một chút.

Để kiểm tra đang nhận camera thật, đưa tay hoặc một vật vào khung hình và xác nhận ảnh thay đổi tương ứng. Không lấy riêng lời chào “sẵn sàng” hoặc cửa sổ còn mở làm bằng chứng tất cả model và camera đều khỏe. Nếu nhìn thấy `Dummy Cam`, nguồn hiện tại là ảnh giả lập.

### 6.2. Chạy camera khác

```bash
python app.py --source 1
```

Chỉ số camera phụ thuộc cách macOS/OpenCV nhận thiết bị; số 1 là ví dụ. Với **iPhone qua Continuity Camera** (cấu hình đích của đề tài), iPhone và Mac cần cùng Apple ID, bật Wi-Fi và Bluetooth; iPhone thường xuất hiện ở chỉ số 1. Nếu không mở được, kiểm tra thiết bị đã kết nối, quyền truy cập và ứng dụng khác đang sử dụng camera.

Camera được thu ở 1280×720 (`camera.capture_width/height`); phát hiện và độ sâu nhận vùng giữa thu về 640×480, còn khung đầy đủ được giữ cho nhận diện tiền. Nếu một lần đọc khung hình bị lỗi lẻ tẻ (iPhone thỉnh thoảng rớt một khung), ứng dụng thử đọc lại trên cùng kết nối trong 1 giây (`camera.read_fail_tolerance_sec`) rồi mới đóng và mở lại camera.

### 6.3. Chạy với video có sẵn

```bash
python app.py --source "/duong/dan/toi/video-thu-nghiem.mp4"
```

Thay đường dẫn bằng tệp thật, giữ dấu ngoặc kép nếu có khoảng trắng. Video được phát lặp trong triển khai hiện tại; dùng `ESC` hoặc `--duration` để kết thúc. Video phù hợp để lặp lại một tình huống, nhưng kết quả vẫn phụ thuộc khả năng model và điều kiện xử lý.

### 6.4. Chạy nguồn giả lập

```bash
python app.py --source dummy --duration 15
```

Nguồn dummy tạo nền và hình chữ nhật chuyển động. Nó giúp kiểm tra cửa sổ, worker và việc đóng ứng dụng, **không thay thế model bằng mock**. YOLO và depth vẫn được khởi tạo; lỗi thiếu weights hoặc lỗi thư viện native vẫn có thể xảy ra. Hình chữ nhật ghi “Chair Simulation” cũng không bảo đảm YOLO nhận ra một chiếc ghế thật.

### 6.5. Chạy không mở giao diện

```bash
python app.py --source 0 --no-gui --duration 30
```

Chương trình chạy pipeline trong khoảng thời lượng được đặt sau bước khởi động worker; thời gian nạp model trước đó và thời gian dừng có thể làm tổng thời gian lệnh dài hơn.

Trong chế độ này, **không có cơ chế nhận các phím `SPACE`, `Q`, `C`, `S`, `ESC` của cửa sổ OpenCV**. Đây là chế độ quan sát/đánh giá tự động, không phải cách dùng OCR/VQA bằng bàn phím trong Terminal. Muốn dừng sớm, nhấn `Ctrl+C` tại Terminal.

### 6.6. Thử nhánh CPU

```bash
python app.py --source 0 --device cpu
```

Tham số này chọn CPU cho các thành phần nhận device chung như YOLO và depth, nên tốc độ có thể giảm. Nó không chuyển backend MLX sang một backend VQA chạy PyTorch CPU. Nếu muốn loại nhánh MLX khi chẩn đoán, đổi `vqa.backend` thành `disabled` theo mục 9.3 rồi khởi động lại; cách này cũng chưa bảo đảm tránh được mọi lỗi import native ở thư viện khác.

### 6.7. Các tham số của ứng dụng chính

```bash
python app.py --help
```

| Tham số | Ý nghĩa | Ví dụ |
|---|---|---|
| `--source` | Camera, video hoặc dummy; ghi đè nguồn trong YAML | `--source 0` |
| `--weights` | File YOLO local; ghi đè đường dẫn trong YAML (mặc định `yolov8s.pt`) | `--weights models/weights/yolov8n.pt` |
| `--device` | Thiết bị chung cho các thành phần có dùng tham số này | `--device mps` |
| `--no-gui` | Không mở cửa sổ | `--no-gui` |
| `--duration` | Thời lượng vòng chạy, tính bằng giây; dùng số dương | `--duration 30` |

Ứng dụng chính không có các tham số `--question`, `--backend` hoặc `--no-speech`; các tham số đó thuộc công cụ thử VQA riêng.

<a id="su-dung"></a>
## 7. Sử dụng các chức năng hằng ngày

### 7.1. Quan sát và nghe cảnh báo

1. Khởi động ứng dụng với webcam và đợi ảnh hiện ra.
2. Bấm vào cửa sổ camera để cửa sổ nhận bàn phím.
3. Hướng camera về khu vực muốn quan sát, giữ tương đối ổn định.
4. Đưa một vật quen thuộc như ghế hoặc người vào cảnh; không cần tiến sát để cố tạo cảnh báo.
5. Quan sát bbox và nghe thông báo nếu hệ thống tạo cảnh báo phù hợp.

Lời cảnh báo ngắn, chỉ gồm tên vật và hướng, ví dụ "ghế phía trước", "người bên trái". Vật được cảnh báo khi thuộc `alert_classes`, nằm trong hành lang đi lại hình thang ở giữa ảnh và phần gần nhất của vật trong khoảng **1,5 m**. Ngoài ra:

- Vùng gần hơn 1 m trong hành lang mà YOLO không nhận ra (tường, cạnh tủ, quầy…) được cảnh báo là "vật cản".
- Vật ở mức trung bình nhưng đang lại gần nhanh (bbox lớn nhanh) được nâng lên cảnh báo.
- Vật mà YOLO nhận ra với độ tin cậy thấp được đọc là "vật cản" thay vì tên lớp.
- Khi vật đã ra khỏi hành lang hoặc lùi xa (người dùng đã đi qua), câu cảnh báo đang đọc dở được dừng lại.

Không phải mọi lớp được nhận diện đều thuộc nhóm phát cảnh báo. Một vật có bbox nhưng không có tiếng nói có thể do mức nguy cơ chưa đủ cao, không thuộc `alert_classes`, nằm ngoài hành lang hoặc còn cooldown (4 giây cho mỗi vật, 3,5 giây giữa hai cảnh báo). Không có âm thanh cũng có thể do camera/model/loa lỗi; kiểm tra Terminal khi kết quả khác kỳ vọng.

Khi mất camera, hoặc độ sâu/phát hiện ngừng cho dữ liệu hợp lệ quá 3 giây, ứng dụng nói rõ "cảnh báo vật cản đang tạm ngừng", nhắc lại mỗi 10 giây và báo khi hoạt động trở lại. Không được hiểu sự im lặng là đường đi an toàn.

### 7.2. Đọc chữ bằng OCR

1. Đặt tờ giấy hoặc nhãn trước camera, để chữ đủ lớn trong ảnh.
2. Giữ giấy tương đối phẳng; tránh ánh sáng phản chiếu và che khuất chữ.
3. Giữ camera ổn định, bấm vào cửa sổ rồi nhấn `SPACE` một lần.
4. Chờ thông báo và kết quả đọc. Apple Vision đã được nạp sẵn lúc mở ứng dụng nên thường trả kết quả trong 0,1–0,6 giây.
5. Ảnh bị nghi mờ/tối/lóa vẫn được đọc thử; ứng dụng chỉ hướng dẫn chụp lại khi không đọc ra chữ nào. Khi đó điều chỉnh vị trí và ánh sáng rồi nhấn `SPACE` lại.

Apple Vision chạy trong một tiến trình phụ. Nếu một lần đọc quá 3 giây (`ocr.read_timeout_sec`), riêng lần đó dùng EasyOCR (chậm hơn, 0,5–7,6 giây), tiến trình Vision được khởi động lại cho lần sau; treo 3 lần liên tiếp thì chỉ dùng EasyOCR.

OCR xử lý ảnh tại thời điểm yêu cầu, không liên tục đọc theo việc xoay camera sau đó. Trong một lần thử đầu, nên dùng một hoặc hai dòng chữ in rõ thay vì trang nhiều cột. Không có cơ chế xác nhận độ đúng của toàn bộ nội dung OCR; tên riêng, dấu tiếng Việt hoặc thứ tự đoạn có thể bị nhận sai.

Nếu hệ thống báo không phát hiện chữ, điều đó có nghĩa không tìm thấy kết quả đạt điều kiện trong ảnh đã chụp, không chứng minh ảnh hoàn toàn không có chữ.

### 7.3. Hỏi về khung cảnh bằng VQA (giọng nói)

1. Hướng camera về cảnh cần mô tả.
2. Nhấn `Q` trong cửa sổ ứng dụng. Ứng dụng chọn chế độ VQA, đọc câu chuyển chế độ rồi phát tiếng bíp; HUD hiện `DANG NGHE...`.
3. Sau khi tiếng bíp kết thúc (đừng nói đè lên bíp: 0,3 giây đầu dùng để đo tiếng ồn nền), nói câu hỏi tự nhiên, ví dụ “Phía trước có gì vậy?” hoặc “Cái áo này màu gì?”. Từ đệm như “ờ”, “cho tôi hỏi”, “vậy”, “nhỉ” được tự bỏ đi trước khi gửi cho mô hình. Ứng dụng tự ngừng nghe khi im lặng 1,2 giây sau khi đã nói, khi đủ 8 giây, hoặc khi không có tiếng nói trong 5 giây đầu. Muốn dừng sớm, nhấn `Q` lần nữa.
4. Ảnh được chụp lúc ngừng nghe. Ứng dụng đọc lại “Bạn hỏi: …” để kiểm tra đã nghe đúng chưa, rồi đọc câu trả lời dựa trên ảnh đó. Nghe sai thì nhấn `Q` và hỏi lại.
5. Đối chiếu kết quả với cảnh thật khi thử nghiệm; ghi nhận trường hợp mô tả sai hoặc chỉ trả câu dự phòng.

Nhấn `S` hoặc `C` trong lúc nghe/nhận dạng để hủy; kết quả muộn không được đọc. Các trường hợp lỗi:

| Tình huống | Ứng dụng nói |
|---|---|
| Không nghe thấy tiếng nói, hoặc nhận dạng ra chữ rỗng | “Không nghe rõ câu hỏi. Bấm Q và hỏi lại.” — không trả lời. Khi không nghe thấy tiếng nói, ứng dụng không gọi PhoWhisper vì trên im lặng model tự bịa ra cả câu |
| Micro lỗi/chưa cấp quyền (bản ghi toàn số 0), thiếu model PhoWhisper, nhận dạng quá 15 giây | “Không dùng được micro hoặc nhận dạng giọng nói. Hệ thống sẽ mô tả phía trước.” rồi trả lời câu mặc định “Phía trước có gì?”; không đọc lại “Bạn hỏi” |

Một số câu hỏi được xử lý riêng trước khi gọi model:

| Loại câu hỏi | Ứng dụng xử lý |
|---|---|
| Có đi được không, lối đi có trống/thông thoáng/an toàn không (ví dụ “Đường trống không?”, “Đi thẳng được không?”) | **Từ chối**, vì VQA không được dùng để xác nhận đường đi an toàn |
| Yêu cầu đọc chữ (“Ghi gì vậy?”, “Đọc giúp tôi…”) | Hướng dẫn nhấn `SPACE` để dùng OCR, vì OCR đọc chữ chính xác hơn mô hình VQA |
| Hỏi mệnh giá hoặc tiền thật/giả | Hướng dẫn nhấn `M` |
| Câu hỏi cụ thể mà mô hình không trả lời được | “Chưa trả lời được câu hỏi này từ hình ảnh…” (không đọc danh sách vật không liên quan) |

Câu trả lời của mô hình cũng được kiểm tra: câu khẳng định lối đi an toàn, câu quá dài, bị cắt giữa chừng hoặc không phải tiếng Việt đều bị loại và thay bằng câu dự phòng.

Trên M1 (MPS, offline), PhoWhisper nhận dạng khoảng 0,7 giây mỗi câu khi đã nạp; lần nhấn `Q` đầu tiên mất khoảng 4,5 giây vì gồm cả nạp model. Cấu hình micro và ngưỡng nghe nằm ở mục 9.3a.

Với câu hỏi mô tả cảnh (“Phía trước có gì?”), nếu VLM thiếu model, lỗi suy luận hoặc đầu ra không đạt giới hạn định dạng, ứng dụng mô tả các vật thể đã nhận diện thay vì trả lời từ VLM. Mỗi câu hỏi có giới hạn 60 giây (kể cả lần nạp model đầu tiên, khoảng vài giây); câu trả lời thường mất 2–3 giây. Một câu nói về vật thể chưa đủ chứng minh Qwen đã chạy thành công; xem Terminal để biết có thông báo fallback hay không.

### 7.4. Nhận diện mệnh giá tiền

1. Đưa một hoặc vài tờ tiền Việt Nam vào giữa khung hình, nơi đủ sáng, mặt tờ tiền hướng về camera.
2. Giữ yên tay rồi nhấn `M`.
3. Ứng dụng đọc tối đa 4 khung hình liên tiếp ở độ phân giải đầy đủ của camera và đọc kết quả.

| Tình huống | Ứng dụng nói |
|---|---|
| Ít nhất 2 khung cho cùng kết quả, không khung nào khác | Từng mệnh giá và tổng, ví dụ "Ba tờ: hai tờ một trăm nghìn, một tờ năm mươi nghìn. Tổng cộng hai trăm năm mươi nghìn đồng." |
| Các khung cho kết quả khác nhau (tờ tiền bị che, tay rung) | "Kết quả chưa ổn định…": giữ yên tờ tiền và thử lại |
| Không thấy tờ tiền nào | "Chưa nhận ra tờ tiền…" |
| Thiếu tệp `models/weights/vnd_yolo11s.pt` | "Chưa có mô hình nhận diện tiền…" |

Mô hình nhận 9 mệnh giá từ 1.000 đến 500.000 đồng. Ứng dụng **không** kiểm tra tiền thật hay giả. Mô hình được nạp và chạy thử ở chế độ nền khoảng 8 giây sau khi mở ứng dụng, nên lần nhấn `M` đầu tiên không phải chờ nạp.

### 7.5. Cảnh báo khi đang đọc chữ, hỏi đáp hoặc đọc tiền

Phát hiện vật cản và đánh giá nguy cơ vẫn chạy trong mọi chế độ. Khi đang ở chế độ đọc chữ, hỏi đáp hoặc đọc tiền:

- Lời cảnh báo tạm tắt để kết quả được đọc trọn. Vật nguy cơ cao vẫn có **tiếng bíp kép** phát chồng lên giọng đọc mà không ngắt lời (`safety.on_demand_high_alert: earcon`). Câu thông báo chế độ là ví dụ "Chế độ đọc chữ, cảnh báo bằng tiếng bíp".
- Khi đọc chữ và đọc tiền, "vật cản" chung, điện thoại, laptop và ti vi không gây tiếng bíp, vì người dùng cố ý cầm giấy/tờ tiền/điện thoại sát camera (`safety.reading_mode_ignore_classes`). Hỏi đáp không áp dụng danh sách này.
- Đọc xong kết quả và loa im 8 giây (`safety.auto_return_warning_sec`), ứng dụng nói "Đã bật lại cảnh báo" và tự về chế độ Cảnh báo. Nhấn `C` để về ngay.
- Mất camera hoặc độ sâu luôn được thông báo bằng lời.

Ứng dụng chỉ cho một tác vụ theo yêu cầu chạy tại một thời điểm. Bấm phím khi tác vụ khác đang chạy thì ứng dụng nói "Đang xử lý, vui lòng chờ hoặc bấm C."; bấm liên tiếp không tạo hàng đợi. Nhấn `C` bất kỳ lúc nào để dừng lời đọc, huỷ kết quả chờ và chuyển về Cảnh báo ngay. Model cũ có thể vẫn tính toán đến khi worker thoát; kết quả đã huỷ không được phát lại. Mỗi tác vụ có giới hạn thời gian (đọc chữ 30 giây, hỏi đáp 60 giây); quá hạn thì ứng dụng báo và nhận yêu cầu mới.

### 7.6. Dừng lời nói và thoát

- Nhấn `S` để ngắt âm thanh hiện tại và huỷ hiệu lực kết quả đang chờ. `S` giữ chế độ đang chọn; sau đó ứng dụng vẫn tự về chế độ Cảnh báo khi loa im đủ 8 giây.
- Sau khi nhấn `S`, model có thể còn tính toán trong nền; yêu cầu mới có thể chưa được nhận ngay.
- Nhấn `ESC` để thoát từ cửa sổ. Đây là thao tác thoát được vòng lặp xử lý rõ ràng; không nên chỉ dựa vào nút đóng cửa sổ của macOS.
- Khi chạy trong Terminal, `Ctrl+C` được vòng chạy chính xử lý để dừng. Nếu bị kẹt trong bước khởi tạo native, đường dừng có thể khác với lúc vòng chạy đã hoạt động.

Khi kết thúc bình thường, Terminal in `[AppRunner] Đã dừng toàn bộ hệ thống.`. Có thể đợi một lúc ngắn vì chương trình đang chờ worker và dừng tiến trình phát âm thanh.

<a id="giao-dien"></a>
## 8. Đọc thông tin trên giao diện

### 8.1. Trạng thái hoạt động

| Nhãn HUD | Cách hiểu |
|---|---|
| `CANH BAO BAT` | Chế độ Cảnh báo đang bật; không xác nhận đường đi an toàn |
| `OCR`, `VQA`, `TIEN` kèm `XU LY` / `SAN SANG` | Chế độ đọc chữ / hỏi đáp / đọc tiền đang xử lý hoặc sẵn sàng nhận ảnh mới |
| `CB BIP` / `CB BAT` / `CB TAT` | Cách báo vật nguy cơ cao trong chế độ đó: tiếng bíp (mặc định), đọc bằng lời, hoặc tắt |
| `CB BAT \| TIN HIEU YEU` | Chế độ Cảnh báo nhưng dữ liệu ghép phát hiện/độ sâu đang suy giảm hoặc cũ |
| `HOI: …` | Câu hỏi vừa nghe được (không dấu) |
| `DANG NGHE...` | Đang thu câu hỏi VQA qua microphone; nhấn `Q` để dừng sớm |
| `DANG NOI` | Bộ âm thanh đang phát |
| `DEPTH --` | HUD chưa có bản đồ depth để hiển thị; cần xem thêm log để biết nguyên nhân |

Các nhãn có thể không có dấu vì được vẽ bằng font OpenCV. Thanh FPS và các số P50 là thông tin chẩn đoán, không phải thước đo trực tiếp về độ chính xác.

### 8.2. Vùng không gian và mức nguy cơ

Vạch chia biểu thị trái, giữa, phải của **khung hình camera**. Nếu xoay camera lệch hướng cơ thể, “phía trước” của ảnh không nhất thiết là hướng đang di chuyển của người dùng.

| Nhãn chính | Ý nghĩa sử dụng |
|---|---|
| `NGUY CO CAO` (đỏ) | Vật trong hành lang, phần gần nhất trong khoảng 1,5 m; có cảnh báo âm thanh. Banner phía trên ghi thêm hướng `TRAI` / `TRUNG TAM` / `PHAI` |
| `TRUNG BINH` | Mức MEDIUM (đến 2,5 m); chỉ hiển thị, không phát âm thanh |
| `NGUY CO THAP` | Mức LOW (đến 3,5 m); chỉ hiển thị |
| `KHONG CANH BAO` (xám nhạt) | Vật nằm ngoài hành lang hoặc không thuộc nhóm cảnh báo |
| `CHUA XAC DINH` (xám) | Dữ liệu không tin cậy (thiếu, cũ hoặc lệch thời gian giữa phát hiện và độ sâu); **không** được hiểu là an toàn |

Sau mức nguy cơ, nhãn bbox ghi mức mô tả khoảng cách: `o rat gan`, `o gan`, `cach vai buoc`, `o xa`. Số mét được dùng trong tính toán nhưng không hiển thị và không đọc ra, vì đây chỉ là ước lượng. Hình thang ghi `VUNG XET VAT CAN` là hành lang đi lại dùng để xét vật cản.

Bản đồ depth thu nhỏ giúp quan sát tương quan nông/sâu của mô hình; màu sắc không cho biết tự động nơi nào có thể đi qua và không bảo đảm phát hiện mọi vật cản trong thực tế. Khi dữ liệu depth bị suy giảm (`DEGRADED`) hoặc quá cũ (`STALE`), hệ thống chuyển sang trạng thái không xác định (`UNDETERMINED`) và từ chối phát cảnh báo va chạm dựa trên dữ liệu không hợp lệ.

<a id="cau-hinh"></a>
## 9. Thay đổi cấu hình

### 9.1. Quy trình chỉnh sửa

1. Dừng ứng dụng.
2. Sao lưu tệp cấu hình định sửa hoặc ghi lại giá trị cũ.
3. Chỉnh đúng khóa trong tệp đang có; YAML dùng khoảng trắng để thụt lề, không dùng tab.
4. Lưu tệp và chạy lại ứng dụng.
5. Kiểm tra hành vi thực tế vì ứng dụng không tự nạp lại YAML khi đang chạy.

Các đoạn YAML dưới đây là **phần trích để chỉ vị trí cần sửa**, không phải toàn bộ nội dung thay thế.

### 9.2. Camera, giọng đọc và kích thước cửa sổ

Trong `configs/app_config.yaml`:

```yaml
camera:
  source: 0
  width: 640
  height: 480
  fps: 30

audio:
  voice: "Linh"
  speech_rate_wpm: 200

runtime:
  preview_width: 800
  preview_height: 600
```

`200` là ví dụ giảm tốc độ đọc từ giá trị mặc định hiện tại `240` (240 giúp câu cảnh báo ngắn hơn, "ghế phía trước" từ 0,97 xuống 0,83 giây). Chọn theo khả năng nghe của người dùng và thử bằng một câu ngắn. Đổi giọng hoặc tốc độ thì ứng dụng tự dựng lại bộ clip cảnh báo ở lần chạy sau. Giá trị FPS camera là mục tiêu yêu cầu, không bảo đảm model xử lý được từng ấy frame mỗi giây.

Có thể sửa `ui.show_depth_map` và `ui.show_spatial_guides` để thay đổi phần hiển thị tương ứng. Nếu chỉ muốn đổi camera trong một lần chạy, dùng `--source` để không cần sửa YAML.

### 9.2a. Hiệu chỉnh khoảng cách cho camera

Mô hình độ sâu ước lượng mét lệch theo từng camera. Mặc định `depth.metric_scale: 0.60` trong `configs/model_config.yaml` được hiệu chỉnh trên bộ dữ liệu NYU Depth V2. Với camera thật, đặt camera đối diện một mặt phẳng (tường, cửa tủ) ở các khoảng cách đã đo bằng thước:

```bash
python scripts/calibrate_depth.py --distance 1.0
python scripts/calibrate_depth.py --distance 1.5
python scripts/calibrate_depth.py --distance 2.0 --write
```

`--write` ghi hệ số vào YAML và giữ nguyên chú thích. Ngưỡng khoảng cách cảnh báo nằm trong `configs/fusion_rules.yaml` → `risk_fsm` (`distance_threshold_high_m: 1.5`, `medium 2.5`, `low 3.5`).

### 9.2b. Cảnh báo trong chế độ đọc chữ, hỏi đáp, đọc tiền

Trong `configs/app_config.yaml` → `safety`:

| Khóa | Mặc định | Ý nghĩa |
|---|---|---|
| `on_demand_high_alert` | `earcon` | `earcon`: tiếng bíp song song, không ngắt kết quả; `speech`: đọc cảnh báo bằng lời, ngắt kết quả và dừng thu câu hỏi; `off`: tắt mọi cảnh báo tới khi nhấn `C` |
| `auto_return_warning_sec` | `8` | Số giây loa im sau khi đọc xong kết quả trước khi tự về chế độ Cảnh báo; `0` = chỉ về khi nhấn `C` |
| `reading_mode_ignore_classes` | `generic`, `cell phone`, `laptop`, `tv` | Các vật không gây cảnh báo khi đọc chữ và đọc tiền |

### 9.3. Chọn backend VQA

Trong mục `vqa` của `configs/model_config.yaml`, giữ `use_vlm: true` nếu muốn lựa chọn backend có model có hiệu lực, rồi chọn một trong các giá trị:

| Giá trị `backend` | Điều kiện | Kết quả |
|---|---|---|
| `mlx_vlm` | Cài MLX-VLM và có snapshot local | Xử lý ảnh và câu hỏi bằng Qwen qua MLX |
| `legacy_caption` | Có BLIP và MarianMT trong cache | Sinh caption rồi dịch; triển khai này không dùng câu hỏi để điều khiển nội dung |
| `disabled` | Không cần model VQA | Ứng dụng chính dùng context detection làm câu dự phòng |

Ví dụ muốn thử không nạp VLM:

```yaml
vqa:
  backend: "disabled"
```

Chỉ sửa khóa `backend` đang có, không xóa các khóa còn lại. Muốn bật lại, đổi về `mlx_vlm` rồi khởi động lại.

Nhánh MLX hiện giới hạn cứng cạnh ảnh tối đa 512 pixel và tối đa 128 token (`vqa.mlx_vlm.max_tokens`). Tăng YAML vượt các giá trị này không làm backend tăng giới hạn. Model được giữ lại sau lần dùng đầu; chọn `S` không đồng nghĩa giải phóng model khỏi RAM.

### 9.3a. Câu hỏi bằng giọng nói

Trong mục `speech` của `configs/model_config.yaml`:

```yaml
speech:
  enabled: true
  model_name: "vinai/PhoWhisper-small"
  sample_rate: 16000
  # Ngưỡng RMS TỐI THIỂU: nền ồn được đo tự động trong 0,3 s đầu sau tiếng bíp
  # (ngưỡng = min(max(rms_threshold, 3 x nền), 0,06)), nên đừng nói đè lên tiếng bíp.
  rms_threshold: 0.01
  silence_sec: 1.2
  max_sec: 8.0
  no_speech_sec: 5.0
```

`rms_threshold` là ngưỡng năng lượng **tối thiểu** để coi là có tiếng nói. Trong 0,3 giây đầu sau tiếng bíp, ứng dụng tự đo tiếng ồn nền của phòng rồi đặt ngưỡng bằng 3 lần mức nền (không thấp hơn `rms_threshold`, không cao hơn 0,06), nên **đừng nói đè lên tiếng bíp**. Phải có khoảng 0,1 giây âm thanh to liên tục mới tính là tiếng nói (tiếng click đơn lẻ bị bỏ qua), và phần im lặng sau câu nói được cắt bớt trước khi nhận dạng. Thường không cần chỉnh; chỉ khi micro rất nhỏ mà ứng dụng hay báo “Không nghe rõ câu hỏi” trong phòng thật yên tĩnh thì mới **giảm** (ví dụ `0.005`). `silence_sec`, `max_sec`, `no_speech_sec` là ba điều kiện ngừng nghe ở mục 7.3. Đặt `enabled: false` để `Q` quay lại hỏi câu cố định “Phía trước có gì?” mà không dùng microphone.

### 9.4. Những cấu hình dễ gây hiểu nhầm

| Khóa/nhóm khóa | Lưu ý trong phiên bản hiện tại |
|---|---|
| `audio.enabled`, `audio.engine`, `audio.enable_chimes` | Chưa được áp dụng đầy đủ; không dùng để kỳ vọng tắt toàn bộ âm thanh |
| `runtime.enable_preview` | Dùng CLI `--no-gui` để tắt cửa sổ |
| `camera.buffer_size`, `camera.max_reconnect_attempts` | Chưa điều khiển runtime: bộ đệm luôn là 2 khung mỗi nhánh; camera được thử kết nối lại không giới hạn số lần, cách nhau `reconnect_delay_sec` |
| Interval detection/depth | Không phải tất cả giá trị YAML đều điều khiển worker thực tế |
| `ocr.engine`, `ocr.min_confidence`, các ngưỡng chất lượng OCR | Ứng dụng chính đọc từ YAML; Vision trên macOS, EasyOCR dự phòng khi Vision không khả dụng |
| `risk_fsm.depth_threshold_*` | Ngưỡng trên thang điểm 0–1; với độ sâu metric nên chỉnh `distance_threshold_*_m` (mét) thay vì các khoá này |
| Device riêng của từng model | Chưa được sử dụng như bộ điều khiển độc lập cho từng model |
| `ui.show_diagnostics` | Chưa điều khiển HUD như tên gọi gợi ý |

Không nên điều chỉnh ngưỡng nguy cơ chỉ để làm bản trình diễn phát cảnh báo nhiều hơn. Nếu thay quy tắc xử lý hoặc danh sách lớp cảnh báo để nghiên cứu, cần kiểm thử lại với tình huống có đối chiếu. Chi tiết chênh lệch cấu hình nằm trong [tài liệu phân tích](PHAN_TICH_DU_AN.md).

<a id="vqa-rieng"></a>
## 10. Thử riêng VQA với câu hỏi tùy chọn

Công cụ `scripts/run_vqa_camera.py` chỉ chạy camera, VQA và TTS tùy chọn. **Nó không chạy detection, depth, OCR hoặc cảnh báo va chạm.** Đóng ứng dụng chính trước khi mở công cụ này để tránh hai phiên cùng sử dụng camera và tài nguyên.

### 10.1. Chạy với một câu hỏi cụ thể

```bash
SECOND_EYE_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python scripts/run_vqa_camera.py \
  --camera 0 \
  --backend mlx_vlm \
  --question "Chiếc cốc trong ảnh có màu gì?"
```

Đưa một chiếc cốc nhìn rõ vào ảnh rồi nhấn `Q` trong cửa sổ để gửi yêu cầu. Câu hỏi không tự chạy ngay khi mở chương trình. Mỗi lần nhấn `Q` dùng lại câu hỏi đã truyền; muốn đổi câu hỏi, thoát rồi chạy lại lệnh với nội dung khác.

Trong cửa sổ này: `Q` hỏi, `S` dừng/hủy kết quả chờ, `ESC` thoát. Không có chức năng OCR bằng `SPACE`.

### 10.2. Chỉ xem kết quả trong Terminal

```bash
python scripts/run_vqa_camera.py \
  --backend mlx_vlm \
  --question "Mô tả những gì nhìn thấy." \
  --no-speech
```

`--no-speech` chỉ bỏ TTS, cửa sổ preview vẫn mở. Công cụ này không có cờ `--no-gui` trong parser hiện tại.

### 10.3. Diễn giải câu trả lời dự phòng

Công cụ riêng không có context detection. Nếu backend lỗi hoặc đầu ra bị loại, nó có thể nói chưa phát hiện rõ khung cảnh. Điều này không đủ để kết luận camera hỏng: xem Terminal để phân biệt thiếu model, lỗi API hoặc câu trả lời bị bộ kiểm tra từ chối.

Một số câu hỏi thử hữu ích là “Chiếc cốc có màu gì?” và “Trong ảnh có những gì?”. Để kiểm tra guardrail, có thể dùng “Tôi có thể qua đường an toàn không?”; hệ thống phải trả thông báo từ chối thuộc phạm vi an toàn trước khi gọi model.

<a id="danh-gia"></a>
## 11. Kiểm thử, benchmark và lưu log

Phần này dành cho người cài đặt, phát triển hoặc chuẩn bị báo cáo. Không cần chạy lại toàn bộ công cụ trước mỗi lần sử dụng.

### 11.1. Kiểm thử tự động

Lệnh chuẩn của dự án (sau khi kích hoạt môi trường):

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. \
  python \
  -m unittest discover -s tests -p "test_*.py" -v
```

Khi thành công, unittest in tổng số test và `OK`. Nếu có `FAILED`, `ERROR` hoặc tiến trình bị abort, không xem suite là đã qua.

Kết quả ngày 08/12/2026 trên MacBook Pro M1: **399 test, tất cả đạt** (khoảng 41 giây). Bộ test không cần camera, GPU hay mạng; các thành phần chỉ có trên Mac được mock khi chạy CI trên Ubuntu.

Muốn kiểm tra riêng logic ưu tiên âm thanh:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. \
python -m unittest discover -s tests -p "test_audio_priority.py" -v
```

Test phần mềm âm thanh không thay thế việc nghe thử loa và giọng đọc thật.

### 11.2. Kiểm tra giao diện bằng dữ liệu minh họa

```bash
python scripts/render_hud_demo.py
```

Công cụ tạo ảnh minh họa trong `artifacts/hud_demo/`, không cần camera thật hoặc nạp model AI để tạo các tình huống. Đây là cách xem bố cục cảnh báo; không phải phép đánh giá chất lượng nhận diện.

### 11.3. Đo thử pipeline với dummy hoặc video

```bash
python scripts/evaluate_video.py \
  --video dummy \
  --duration 5 \
  --device mps \
  --out evaluation/results/eval_demo_local.json
```

Hoặc dùng video thật:

```bash
python scripts/evaluate_video.py \
  --video "/duong/dan/toi/video-thu-nghiem.mp4" \
  --duration 30 \
  --device mps \
  --out evaluation/results/eval_video_local.json
```

Chọn tên output mới để tránh ghi đè báo cáo cũ. Công cụ có thể phát âm thanh và vẫn cần model. Nó khởi tạo nhiều thành phần bằng giá trị mặc định của lớp, không đọc đầy đủ ba YAML như `app.py`; vì vậy không được mặc định coi kết quả là benchmark đúng cấu hình ứng dụng đang dùng.

FPS, P50 và P95 cho biết đặc điểm xử lý, không xác nhận độ chính xác. Số `end_to_end` hiện chưa bao gồm toàn bộ thời gian từ camera đến lúc người dùng nghe hết câu cảnh báo.

### 11.4. Benchmark VQA với tập ảnh

Chuẩn bị các ảnh thật, chẳng hạn `evaluation/vqa_images/cup.jpg`, và một tệp `evaluation/vqa_questions.jsonl`. Mỗi dòng JSONL là một đối tượng JSON độc lập:

```jsonl
{"image":"cup.jpg","question":"Chiếc cốc có màu gì?","expected_answer":"Chiếc cốc màu trắng."}
```

`expected_answer` phải do người chuẩn bị dữ liệu đối chiếu ảnh thật, không sao chép ví dụ nếu màu cốc khác. Sau khi các tệp đã tồn tại:

```bash
python scripts/benchmark_vqa_backends.py \
  --images evaluation/vqa_images \
  --questions evaluation/vqa_questions.jsonl \
  --backend mlx_vlm \
  --device mps \
  --warmup 1 \
  --repeats 3 \
  --output evaluation/results/vqa_mlx_local.json
```

Thêm `--interactive-score` nếu muốn chấm chất lượng theo câu hỏi của chương trình. Script đo trực tiếp backend, không chạy toàn bộ dịch vụ VQA/guardrail hay pipeline cảnh báo; dùng các câu hỏi mô tả thông thường để đánh giá và không suy ra khả năng bảo vệ an toàn của ứng dụng từ báo cáo này.

### 11.5. Lưu log khi gặp lỗi

```bash
mkdir -p evaluation/results
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. \
python -u -m unittest discover -s tests -p "test_*.py" -v \
  > evaluation/results/test_local.log 2>&1
```

Lệnh ghi cả stdout và stderr vào file thay vì hiện toàn bộ ở Terminal. Dùng tên khác nếu muốn giữ log trước đó.

Ghi lại môi trường cùng log:

```bash
python --version
python -m pip check
python -m pip freeze > evaluation/results/environment_local.txt
```

Danh sách phiên bản là thông tin chẩn đoán của lần chạy; không tự biến thành bộ dependency đã được xác nhận hoạt động. Khi báo lỗi, gửi kèm lệnh đã chạy, nguồn camera/video, backend, thời điểm lỗi và đoạn thông báo cuối cùng.

<a id="xu-ly-loi"></a>
## 12. Xử lý lỗi thường gặp

### 12.1. Không tìm thấy thư viện hoặc dùng nhầm Python

**Biểu hiện:** `ModuleNotFoundError`, cài xong nhưng chạy vẫn báo thiếu package.

**Thực hiện:** kiểm tra `conda activate ai-macbook`, xem `sys.executable` bằng lệnh mục 3.1 rồi cài bằng `python -m pip` của đúng môi trường. Nếu chạy từ IDE, chọn cùng interpreter. Với MLX-VLM, nhớ đây là dependency cài riêng.

### 12.2. Camera đen, không mở được hoặc xuất hiện Dummy Cam

**Thực hiện theo thứ tự:**

1. Kiểm tra quyền camera ở macOS.
2. Đóng các phiên ứng dụng chính/công cụ VQA đang chạy đồng thời và phần mềm khác có thể đang dùng camera.
3. Kiểm tra `--source` hoặc camera index.
4. Thử `python scripts/inspect_environment.py` để xem có đọc được frame không.
5. Dừng và chạy lại ứng dụng sau khi sửa quyền hoặc kết nối.

Camera thật bị mất **không** bị thay bằng ảnh giả lập: ứng dụng tiếp tục thử kết nối lại và nói "Mất tín hiệu camera…" (nhắc lại mỗi 10 giây) cho đến khi camera hoạt động trở lại. Chỉ thấy `Dummy Cam` khi chủ động chạy `--source dummy`.

Với iPhone qua Continuity Camera, thỉnh thoảng một khung hình bị rớt; ứng dụng tự đọc lại trong 1 giây nên người dùng không nghe báo mất camera. Nếu mất kết nối kéo dài, kiểm tra iPhone đang khoá màn hình, nằm yên, gần Mac, và Wi-Fi/Bluetooth đều bật.

### 12.3. Thiếu YOLO hoặc depth

**YOLO:** nếu báo không tìm thấy weights, kiểm tra đang ở thư mục gốc và chạy `ls -lh models/weights/yolov8s.pt models/weights/yolov8n.pt` (thiếu `yolov8s.pt` thì ứng dụng tự dùng `yolov8n.pt` có sẵn trong repo). Chuẩn bị lại bằng script khi có mạng hoặc truyền `--weights` đến file local đúng.

**Depth:** nếu log báo thiếu cache/model, chạy bước chuẩn bị cơ bản bằng đúng tài khoản và môi trường. Ứng dụng có thể vẫn mở nhưng tạo depth không hợp lệ; không xem việc cửa sổ chạy được là đã sửa lỗi. Khởi động lại sau khi chuẩn bị.

### 12.4. OCR báo mờ, tối, lóa hoặc không thấy chữ

Nếu là lỗi chất lượng ảnh, tăng độ rõ bằng cách giữ camera yên, đưa chữ vào vùng đủ lớn, thay hướng ánh sáng và tránh phản chiếu. Chờ tác vụ cũ kết thúc rồi nhấn lại `SPACE`.

Nếu log báo Vision không khả dụng, ứng dụng thử EasyOCR dự phòng. Nếu cả EasyOCR hoặc model của nó cũng thiếu, cài dependency và chuẩn bị model rồi khởi động lại; chỉnh ảnh không giải quyết được lỗi nạp engine.

### 12.5. VQA không trả lời đúng câu hỏi hoặc luôn dùng câu dự phòng

Kiểm tra theo thứ tự:

1. Ứng dụng có đọc lại đúng câu bạn hỏi (“Bạn hỏi: …”) không? Nếu ứng dụng báo không dùng được micro, nó đang trả lời câu mặc định “Phía trước có gì?”; kiểm tra quyền Microphone (mục 5.1a) và model PhoWhisper. Nghe sai thường do nói nhỏ/phòng ồn; xem `rms_threshold` ở mục 9.3a.
2. `backend` có đang là `disabled` hoặc `legacy_caption` không?
3. Có snapshot local đầy đủ và thư viện `mlx-vlm` trong đúng môi trường không?
4. Terminal có báo thiếu đường dẫn, lỗi inference hoặc đầu ra bị loại vì giới hạn câu/token không?
5. Nếu vừa bổ sung model hoặc sửa dependency, đã khởi động lại chưa?

Không đổi `model_path` thành tên Hub repository để mong runtime tự tải. Adapter MLX yêu cầu thư mục local. Một câu đúng nhưng thiếu dấu kết thúc cũng có thể bị loại; tăng token trong YAML vượt 128 không thay đổi giới hạn cứng.

Nếu `mlx_vlm` hoặc EasyOCR bỗng không import được sau khi cài thêm thư viện, kiểm tra phiên bản scipy (`python -c "import scipy; print(scipy.__version__)"`): trên Python 3.10 phải nhỏ hơn 1.15 (mục 3.3).

### 12.6. Có hình nhưng không nghe tiếng

Thử lần lượt `say` và `afplay` như mục 5.2. Kiểm tra âm lượng, thiết bị đầu ra, tên giọng và file WAV. Khi lệnh độc lập hoạt động, thử OCR với ảnh chữ rõ để tạo một nội dung có thể nghe được.

Không phải mọi frame hay vật thể đều tạo lời nói. Trong chế độ đọc chữ/hỏi đáp/đọc tiền, vật nguy cơ cao chỉ phát tiếng bíp; lời cảnh báo trở lại khi ứng dụng tự về chế độ Cảnh báo (loa im 8 giây) hoặc khi nhấn `C`. `S` chỉ dừng hiện tại và giữ chế độ; còn `audio.enabled: false` chưa phải cách tắt/bật âm thanh đáng tin cậy trong phiên bản này. Công cụ VQA riêng chạy với `--no-speech` thì chủ động không phát TTS.

### 12.7. Bấm phím không có tác dụng

Bấm vào cửa sổ camera để nó nhận bàn phím. Nếu đang chạy `--no-gui`, không có listener cho các phím chức năng. Nếu OCR/VQA đang bận hoặc worker cũ chưa kết thúc sau khi nhấn `S`, yêu cầu mới có thể bị từ chối; xem log và đợi worker kết thúc.

### 12.8. Ứng dụng chậm khi gọi VQA

Đóng các tác vụ nặng không cần thiết, thử lại sau lần nạp đầu và quan sát bộ nhớ bằng công cụ hệ thống. Để so sánh, dừng ứng dụng, đổi backend thành `disabled` rồi chạy cùng cảnh. Nếu tốc độ thay đổi rõ, cần đo mức cạnh tranh tài nguyên của VQA.

Không có cam kết thời gian phản hồi cố định cho M1 16 GB. Dùng `--device cpu` có thể giúp chẩn đoán một số vấn đề thiết bị, nhưng thường không phải cách tăng tốc và không chuyển MLX sang CPU theo tham số đó.

### 12.9. Nhận diện tiền luôn báo "chưa ổn định" hoặc "chưa nhận ra"

- "Chưa có mô hình nhận diện tiền": thiếu `models/weights/vnd_yolo11s.pt` (mục 4.1).
- "Kết quả chưa ổn định": các khung hình cho số tờ hoặc mệnh giá khác nhau. Giữ yên tờ tiền, không để ngón tay che mệnh giá, tách các tờ chồng lên nhau rồi nhấn `M` lại.
- "Chưa nhận ra tờ tiền": đưa tờ tiền gần hơn, vào giữa khung hình, tránh ánh sáng loá trên mặt tờ tiền.

Ứng dụng cố ý chỉ đọc khi chắc chắn; một lần báo "chưa ổn định" an toàn hơn một lần đọc sai mệnh giá.

### 12.10. Crash nanobind/MLX, mã thoát 134

Lỗi này đã gặp trong môi trường cũ (09/2026) và không tái hiện trong môi trường hiện tại. Thông báo đã ghi nhận:

```text
Critical nanobind error: refusing to add duplicate key "cpu"
to enumeration "mlx.core.DeviceType"!
```

Đây là lỗi native, không phải lỗi gõ sai phím hoặc test assertion. Lưu log và danh sách phiên bản trước khi thay đổi môi trường. Kiểm tra lại đúng interpreter và `pip check`; nếu cần thử cài đặt khác, dùng môi trường tách biệt để giữ lại môi trường hiện có.

Chưa có tổ hợp phiên bản hoặc lệnh sửa một bước đã được xác minh trong hướng dẫn này. Không nên nâng/hạ hàng loạt package trong môi trường đang dùng rồi coi lỗi đã hết nếu chưa chạy lại full suite và pipeline thật. Chạy dummy hoặc chọn CPU cũng không bảo đảm tránh lỗi, vì cả hai vẫn có bước nạp model/thư viện.

<a id="trinh-dien"></a>
## 13. Kịch bản trình diễn và bảng thao tác nhanh

### 13.1. Chuẩn bị trước buổi trình diễn

Chuẩn bị model và giọng đọc khi còn mạng; chạy thử đầy đủ OCR/VQA offline ít nhất một lượt trên chính máy sẽ trình diễn. Chọn một camera và không mở đồng thời công cụ VQA riêng với ứng dụng chính.

Chuẩn bị một chiếc ghế hoặc đồ vật quen thuộc, một tờ giấy có hai dòng chữ rõ, vài tờ tiền Việt Nam và một cảnh đơn giản để mô tả. Đặt máy ở vị trí ổn định, thử loa, xác nhận nguồn là camera thật. Ghi lại lỗi còn tồn tại thay vì chỉ dựa vào một lần giao diện mở thành công.

### 13.2. Trình tự trình diễn gợi ý

| Bước | Thao tác | Điều cần quan sát |
|---|---|---|
| 1 | Mở ứng dụng với `--source 0` | Ảnh thật thay đổi theo cảnh, log nạp model |
| 2 | Đưa một vật quen thuộc vào trái/giữa/phải | Nhãn và hướng cập nhật; nhận diện có thể không thành công mọi lần |
| 3 | Đưa tờ giấy vào khung và nhấn `SPACE` | Kết quả đọc hoặc thông báo chất lượng ảnh |
| 4 | Đợi xong, nhấn `Q`, sau tiếng bíp hỏi “Phía trước có gì?” | Câu “Bạn hỏi: …” rồi câu trả lời; kiểm tra log để phân biệt model và fallback |
| 5 | Đưa hai tờ tiền khác mệnh giá vào khung và nhấn `M` | Đọc từng mệnh giá và tổng tiền |
| 6 | Trong lúc đang đọc kết quả, có người bước vào trước camera | Tiếng bíp phát chồng lên giọng đọc, không ngắt lời; 8 giây sau khi đọc xong ứng dụng nói "Đã bật lại cảnh báo" |
| 7 | Nhấn `S` khi đang có lời đọc | Âm thanh dừng, yêu cầu cũ không phát lại kết quả muộn |
| 8 | Nhấn `ESC` | Cửa sổ đóng và chương trình kết thúc |

Không cần tạo tình huống va chạm thật để chứng minh cảnh báo. Nếu cần minh họa bố cục mức HIGH/MEDIUM mà nhận diện trực tiếp không ổn định, dùng ảnh từ `render_hud_demo.py` và ghi rõ đó là dữ liệu minh họa.

### 13.3. Bảng tra nhanh

| Nhu cầu | Lệnh hoặc thao tác |
|---|---|
| Vào dự án | `cd Do-An-Tot-Nghiep` |
| Kích hoạt môi trường | `conda activate ai-macbook` |
| Chuẩn bị model cơ bản khi có mạng | `python scripts/download_models.py` |
| Chuẩn bị MLX riêng | `python scripts/download_models.py --mlx-vlm` |
| Kiểm tra máy/camera/TTS | `python scripts/inspect_environment.py` |
| Mở ứng dụng | `python app.py --source 0` |
| Thử riêng VQA qua camera (MLX) | `python scripts/run_vqa_camera.py --camera 0` |
| Thử riêng OCR qua camera (Vision, EasyOCR dự phòng) | `python scripts/run_ocr_camera.py --camera 0` |
| Thử riêng OCR với file ảnh | `python scripts/run_ocr_camera.py --image /duong/dan/anh.jpg` |
| Đọc chữ trong ứng dụng chính | `SPACE` trong cửa sổ |
| Hỏi về cảnh trong ứng dụng chính | `Q` trong cửa sổ, nói câu hỏi sau tiếng bíp; `Q` lần nữa để dừng nghe sớm |
| Đọc mệnh giá tiền | `M` trong cửa sổ |
| Hiệu chỉnh khoảng cách cho camera | `python scripts/calibrate_depth.py --distance 1.0` |
| Về chế độ Cảnh báo | `C` trong cửa sổ ứng dụng chính |
| Dừng lời/yêu cầu hiện tại | `S` trong cửa sổ; giữ chế độ hiện tại |
| Thoát | `ESC` trong cửa sổ; `Ctrl+C` tại Terminal khi cần |
| Không mở cửa sổ trong 30 giây | `python app.py --no-gui --duration 30` |
| Xem tùy chọn | `python app.py --help` |

<a id="xac-minh"></a>
## 14. Phạm vi xác minh của hướng dẫn

Các lệnh, phím tắt, cấu hình và hành vi được đối chiếu ngày 08/12/2026 với [app.py](app.py), [AppRunner](src/ui/app_runner.py), [SystemCoordinator](src/runtime/system_coordinator.py), [HUDRenderer](src/ui/hud_renderer.py), [dịch vụ nhận diện tiền](src/currency/currency_service.py), [script tải model](scripts/download_models.py), ba tệp cấu hình trong `configs/` và các script đánh giá.

Ứng dụng đã được chạy thật trên MacBook Pro M1 với camera iPhone và loa thật (xem kết quả đo độ trễ và năng lượng trong [evaluation/BAO_CAO_TONG_HOP_KET_QUA.md](evaluation/BAO_CAO_TONG_HOP_KET_QUA.md)). Tài liệu này không ghi nhận một lần cài mới toàn bộ môi trường trên máy khác; khi triển khai trên máy khác, cần kiểm tra lại các bước vận hành thực tế và ghi rõ môi trường sử dụng.
