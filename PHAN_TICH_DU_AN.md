# Phân tích và giải thích thiết kế hệ thống AI đa phương thức hỗ trợ người khiếm thị

> Cập nhật ngày 08/12/2026, đối chiếu với mã nguồn trên nhánh `main` (bộ test 399/399 đạt). Tài liệu trình bày ý tưởng thiết kế, lý do chọn công nghệ, cách chương trình hoạt động và những giới hạn còn lại. Hướng dẫn cài đặt và vận hành nằm trong [HUONG_DAN_SU_DUNG.md](HUONG_DAN_SU_DUNG.md); số liệu đánh giá đầy đủ nằm trong [evaluation/BAO_CAO_TONG_HOP_KET_QUA.md](evaluation/BAO_CAO_TONG_HOP_KET_QUA.md).

## 1. Bài toán và hướng tiếp cận của đề tài

### 1.1. Hệ thống cần hỗ trợ người dùng như thế nào?

Trong đề tài này, em xây dựng một ứng dụng sử dụng camera để hỗ trợ người khiếm thị nhận biết môi trường xung quanh. Thay vì hiển thị kết quả trên màn hình, ứng dụng chuyển những thông tin cần thiết thành lời nói và âm báo tiếng Việt. Người dùng biết có vật cản nào phía trước và ở hướng nào; khi cần, họ có thể yêu cầu đọc chữ, hỏi về khung cảnh bằng giọng nói hoặc nhận diện mệnh giá tiền.

Ví dụ, khi camera nhìn thấy một chiếc ghế ở giữa khung hình, chỉ nhận ra "đây là ghế" là chưa đủ. Hệ thống còn cần ước lượng chiếc ghế cách bao xa, ghế có nằm trên đường đi không, thông tin đó còn mới không, rồi mới quyết định có cảnh báo. Khi người dùng muốn đọc chữ trên một tờ giấy, ứng dụng lại cần một quy trình khác: chụp ảnh, nhận dạng chữ và đọc kết quả.

Từ đó em chia chức năng thành hai nhóm. Nhóm thứ nhất là **quan sát và cảnh báo liên tục**: phát hiện vật thể, ước lượng độ sâu và đánh giá nguy cơ. Nhóm thứ hai là **xử lý theo yêu cầu**: đọc chữ (OCR), hỏi đáp về ảnh (VQA) và nhận diện tiền. Cách chia này dành tài nguyên thường xuyên cho việc quan sát, còn những tác vụ nặng chỉ chạy khi người dùng bấm phím.

### 1.2. Vì sao chọn chạy cục bộ trên máy Mac?

Thiết bị mục tiêu là MacBook Pro M1 với 16 GB bộ nhớ hợp nhất, đặt trong ba lô; camera là iPhone đeo trước ngực, kết nối không dây qua Continuity Camera. Mọi mô hình chạy ngay trên máy sau khi đã được tải về. Cách triển khai này không phụ thuộc đường truyền và không gửi hình ảnh sinh hoạt của người dùng đến dịch vụ bên ngoài.

Đổi lại, tất cả thành phần phải chia sẻ tài nguyên của một máy. Mô hình phát hiện, mô hình độ sâu, mô hình ngôn ngữ thị giác và mô hình nhận dạng giọng nói không thể được chọn riêng rẽ chỉ theo độ chính xác: một mô hình lớn có thể trả lời tốt hơn, nhưng nếu làm chậm cảnh báo thì không phù hợp. Tiêu chí của đề tài là cân bằng khả năng nhận biết, thời gian phản hồi, bộ nhớ và mức độ thuận tiện khi triển khai trên M1.

"Chạy offline" nói đến giai đoạn sử dụng. Giai đoạn chuẩn bị vẫn cần mạng để tải thư viện và trọng số; việc này được tách vào script riêng (`scripts/download_models.py`). Chương trình chính mặc định ở chế độ offline (`SECOND_EYE_OFFLINE=1`) và chỉ đọc mô hình trong `models/weights/`.

### 1.3. Phạm vi và nguyên tắc thiết kế

Đây là một bản mẫu nghiên cứu, chưa phải thiết bị dẫn đường đã được kiểm chứng ngoài thực tế. Hệ thống tập trung vào một số vật thể quen thuộc, phần lớn thuộc môi trường trong nhà. Không phát hiện vật thể không đồng nghĩa phía trước không có chướng ngại.

Bốn nguyên tắc xuyên suốt:

1. Phát hiện, độ sâu và đánh giá nguy cơ **luôn chạy ở mọi chế độ**, kể cả khi người dùng đang đọc chữ, hỏi đáp hay đọc tiền.
2. Mô hình sinh câu trả lời **không được dùng để khẳng định đường đi an toàn**.
3. Khi dữ liệu thiếu, cũ hoặc lệch thời gian, hệ thống thể hiện sự không chắc chắn (`UNDETERMINED`) và nói rõ khi cảnh báo tạm ngừng, thay vì im lặng như thể không có nguy cơ.
4. Chỉ cảnh báo mức cao mới phát âm thanh, để người dùng không bị quá tải thông tin.

Phần "lý do lựa chọn" trong tài liệu là diễn giải về sự phù hợp của thiết kế với bài toán, không phải tuyên bố đã so sánh mọi phương án thay thế. Các con số hiệu năng và độ chính xác chỉ được nêu khi có dữ liệu đo đi kèm.

## 2. Những khái niệm cần hiểu trước khi đọc kiến trúc

| Khái niệm | Cách hiểu trong đề tài | Ví dụ |
|---|---|---|
| Detection — phát hiện đối tượng | Xác định trong ảnh có vật gì và vùng ảnh chứa vật đó | Tìm thấy một chiếc ghế, khoanh bằng hình chữ nhật |
| Bounding box (bbox) | Hình chữ nhật bao quanh đối tượng | Bốn tọa độ giới hạn vùng chiếc ghế |
| Tracking — theo vết | Ghép cùng một vật qua nhiều khung hình | Ghế ở hai ảnh liên tiếp vẫn mang mã `track_id=7` |
| Depth — độ sâu | Khoảng cách từ camera đến từng điểm trong ảnh | Mặt ghế cách camera khoảng 1,2 m |
| Độ sâu metric / tương đối | Metric: ước lượng theo mét; tương đối: chỉ cho biết điểm nào gần hơn trong cùng một ảnh | Dự án dùng bản metric |
| ROI — vùng quan tâm | Phần ảnh cần phân tích riêng | Vùng bên trong bbox chiếc ghế |
| Hành lang đi lại | Vùng hình thang ở giữa ảnh, ước lượng phần đường người dùng sắp đi qua | Ghế nằm trong hình thang thì mới xét cảnh báo |
| Fusion — hợp nhất | Ghép kết quả phát hiện, độ sâu và thời gian để đánh giá nguy cơ | Ghế ở giữa, cách 1,2 m, dữ liệu còn mới |
| FSM — máy trạng thái | Quyết định dựa trên cả quan sát hiện tại lẫn trạng thái trước đó | Nhớ ghế đã được cảnh báo để không lặp lại liên tục |
| OCR | Chuyển chữ trong ảnh thành văn bản | Đọc dòng chữ trên nhãn thuốc |
| VQA / VLM | Hỏi đáp về ảnh / mô hình xử lý cả ảnh lẫn văn bản | "Cái áo này màu gì?" |
| STT / TTS | Chuyển giọng nói thành chữ / chữ thành giọng nói | PhoWhisper nghe câu hỏi; `say` đọc câu trả lời |
| Guardrail | Lớp kiểm tra chặn câu hỏi hoặc câu trả lời không được phép | Từ chối câu "Đi thẳng được không?" |
| Lượng tử hóa 4-bit | Lưu trọng số mô hình với độ chính xác thấp hơn để giảm bộ nhớ | Qwen2.5-VL-3B bản 4-bit |

Cần phân biệt **công nghệ thực thi** với **mô hình**. PyTorch là thư viện thực hiện phép tính học sâu, YOLOv8s là mô hình phát hiện vật thể. Tương tự, MLX-VLM là thư viện chạy mô hình thị giác–ngôn ngữ, còn Qwen2.5-VL-3B là mô hình được chọn cho nhánh hỏi đáp.

## 3. Công nghệ nền tảng và lý do sử dụng

### 3.1. Python: kết nối các thành phần

Python (3.10) là ngôn ngữ chính: đọc cấu hình, quản lý camera, gọi mô hình, xử lý kết quả và điều phối âm thanh. Các thư viện cần thiết đều có giao diện Python, nên em tập trung vào cách phối hợp chúng thay vì viết lại thuật toán. Phép tính nặng được chuyển cho thư viện nền và GPU, không chạy bằng vòng lặp Python thuần.

Python không tự bảo đảm xử lý thời gian thực, và nhiều luồng không có nghĩa mọi đoạn mã chạy song song. Dự án dùng luồng chủ yếu để tách các công việc có nhịp khác nhau (camera, phát hiện, độ sâu, âm thanh, tác vụ theo yêu cầu); phần tính toán nặng nằm trong thư viện native nên vẫn tận dụng được GPU.

### 3.2. NumPy, OpenCV và Pillow

**NumPy** biểu diễn ảnh và bản đồ độ sâu bằng mảng số, giúp cắt vùng ảnh, lọc pixel hợp lệ hay tính phân vị trên cả vùng mà không cần vòng lặp từng pixel. **OpenCV** mở camera qua AVFoundation, đọc video, đổi kích thước ảnh, kiểm tra độ mờ và vẽ giao diện HUD. HUD phục vụ người hỗ trợ và giám khảo theo dõi; người khiếm thị dùng ứng dụng qua âm thanh và bàn phím. **Pillow** làm cầu nối khi API mô hình yêu cầu `PIL.Image`. OpenCV dùng thứ tự kênh BGR, còn mô hình nhận RGB, nên mọi adapter đều chuyển kênh màu trước khi suy luận.

### 3.3. PyTorch và MPS: dùng GPU của máy Mac

PyTorch chạy YOLO, Depth Anything, PhoWhisper và mô hình nhận diện tiền. Với thiết bị `mps`, phép tính được đưa sang GPU Apple qua Metal Performance Shaders. Thiết bị đích là Apple Silicon chứ không phải GPU NVIDIA, nên dự án không dùng thư viện chỉ chạy trên CUDA. Các adapter kiểm tra MPS và chuyển sang CPU khi MPS không sẵn sàng.

Core ML là hướng tối ưu đáng cân nhắc, nhưng mã hiện tại chưa chuyển mô hình sang Core ML. Giữ đường PyTorch giúp tái sử dụng trực tiếp cách nạp mô hình; chuyển sang Core ML sẽ cần thêm bước chuyển đổi và kiểm tra tính tương đương đầu ra.

### 3.4. Ultralytics và Transformers

**Ultralytics** cung cấp API nạp và chạy YOLO (cả YOLOv8 cho vật cản và YOLO11 cho tiền). Adapter của dự án lấy bbox, nhãn và độ tin cậy rồi chuyển sang kiểu dữ liệu nội bộ. [Tài liệu Ultralytics](https://docs.ultralytics.com/).

**Hugging Face Transformers** nạp Depth Anything V2, PhoWhisper và nhánh VQA cũ (BLIP, MarianMT). Mọi lời gọi `from_pretrained` đi qua `src/runtime/model_loading.py`, nơi đặt `local_files_only` và thư mục cache `models/weights/huggingface/`, nên ứng dụng không bao giờ tự tải mô hình lúc chạy.

### 3.5. MLX và MLX-VLM: nhánh hỏi đáp trên Apple Silicon

MLX là framework tính toán của Apple dành cho Apple Silicon; MLX-VLM xây trên MLX để chạy mô hình thị giác–ngôn ngữ. Dự án dùng nhánh này cho backend VQA mặc định. [Tài liệu MLX](https://ml-explore.github.io/mlx/build/html/index.html), [MLX-VLM](https://github.com/Blaizzy/mlx-vlm).

Trên M1 16 GB, MLX cho phép chạy bản mô hình 4-bit với bộ nhớ hợp nhất mà không phải sao chép dữ liệu giữa CPU và GPU. MLX và PyTorch cùng tồn tại trong một tiến trình nhưng không có bộ lập lịch GPU chung: khi VQA chạy, phát hiện và độ sâu vẫn tiếp tục nhưng có thể chậm đi.

### 3.6. Âm thanh trên macOS

Giọng đọc tiếng Việt dùng lệnh `say` của macOS với giọng `Linh`, không cần thêm mô hình tổng hợp tiếng nói. Mỗi lần gọi `say` mất khoảng 0,8 giây khởi động, quá chậm cho cảnh báo. Vì vậy các câu cảnh báo ngắn ("ghế phía trước", "người bên trái") được dựng sẵn thành tệp WAV ở chế độ nền lúc khởi động, rồi phát qua **một luồng âm thanh luôn mở** của thư viện `sounddevice`. Đo trên máy thật, độ trễ từ lệnh phát đến khi nghe thấy giảm từ 867 ms (gọi `say`) xuống 72 ms (clip dựng sẵn). Câu dài như kết quả OCR/VQA vẫn đọc bằng `say`.

Micro cũng dùng `sounddevice` để thu câu hỏi ở 16 kHz.

### 3.7. Cấu hình, dữ liệu dùng chung và kiểm thử

**YAML** lưu tham số trong ba tệp `configs/app_config.yaml`, `model_config.yaml`, `fusion_rules.yaml`. **Dataclass đóng băng** (`frozen=True`) và enum mô tả dữ liệu dùng chung giữa các mô-đun (mục 5.4). `time.monotonic()` đo thời gian mà không bị ảnh hưởng khi người dùng chỉnh giờ hệ thống.

Dự án dùng `unittest` (399 test) và GitHub Actions để tự động lint, chạy test, chạy thử pipeline với nguồn giả lập và đóng gói. CI chạy trên Ubuntu với PyTorch CPU, nên các thành phần chỉ có trên Mac (MPS, MLX, Apple Vision, camera, `say`) được mô phỏng; CI không thay thế kiểm thử trên M1.

## 4. Các mô hình được sử dụng và sự đánh đổi khi lựa chọn

### 4.1. YOLOv8s: phát hiện vật cản

YOLOv8s là bản "small" của dòng YOLOv8, khoảng 11 triệu tham số, huấn luyện trên COCO (80 lớp). Ban đầu dự án dùng bản nano YOLOv8n (3,2 triệu tham số). Khi đánh giá trên COCO, em thấy bản nano bỏ sót nhiều đồ nội thất, đúng loại vật cản quan trọng nhất trong nhà: recall ghế tăng từ 0,30 lên 0,42 và bàn ăn từ 0,33 lên 0,46 khi đổi sang bản small. Đổi lại, tốc độ trên M1 giảm từ khoảng 27 xuống 17 khung hình/giây, vẫn đủ cho cảnh báo người đi bộ. `yolov8n.pt` được giữ trong repo làm dự phòng khi thiếu `yolov8s.pt`.

Cấu hình giữ 24 lớp liên quan (`enabled_classes`), trong đó 13 lớp được xét cảnh báo (`alert_classes`): người, chó, mèo, ghế, sofa, giường, bàn ăn, tủ lạnh, bồn cầu, bồn rửa, laptop, ti vi, điện thoại. Nhận ra một cuốn sách để mô tả cảnh và cảnh báo va chạm là hai nhu cầu khác nhau, nên cần hai danh sách.

Ngưỡng độ tin cậy của YOLO là 0,25 để giữ nhiều vật. Tuy nhiên vật có độ tin cậy dưới 0,45 được đọc là "vật cản" thay vì tên lớp, vì ở ngưỡng thấp mô hình hay gọi nhầm (ví dụ bàn thành "giường"); trên COCO, độ chính xác của tên lớp tăng từ 0,743 lên 0,865 khi chỉ đọc tên ở ngưỡng 0,45.

### 4.2. Depth Anything V2 Metric-Indoor Small: ước lượng khoảng cách theo mét

Phát hiện cho biết "vật gì, ở đâu trong ảnh"; độ sâu cho biết "cách bao xa". Depth Anything V2 là mô hình ước lượng độ sâu từ **một** ảnh, nên không cần camera kép hay cảm biến khoảng cách. Dự án dùng bản **Metric-Indoor Small** (`depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf`), được tinh chỉnh để trả khoảng cách theo mét cho cảnh trong nhà. [Model card](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf).

Phiên bản đầu dùng bản **tương đối** (relative): mỗi khung hình được chuẩn hóa về 0–1, nên một vật gần có thể bị đánh giá là "xa" khi sàn sát chân còn gần hơn. Đánh giá trên NYU Depth V2 cho thấy cách này chỉ đưa 16% vật trong 1,5 m lên mức cảnh báo cao. Chuyển sang bản metric giải quyết vấn đề: khoảng cách của một vật không còn phụ thuộc phần còn lại của khung hình.

Mô hình đơn ảnh vẫn ước lượng thang mét lệch theo camera và độ phân giải. Trên NYU ở 256 px, mô hình ước lượng xa hơn thực tế khoảng 1,66 lần, nên kết quả được nhân với hệ số `depth.metric_scale` (mặc định 0,60). Với camera thật, hệ số này cần hiệu chỉnh bằng `scripts/calibrate_depth.py`: đặt camera trước một mặt phẳng ở các khoảng cách đã đo bằng thước. Sau hiệu chỉnh, sai số trung vị trên NYU khoảng 0,2 m nhưng có ca lệch hơn 0,7 m. Vì vậy câu cảnh báo **không bao giờ đọc số mét**.

Ảnh được thu về 256 × 256 trước khi suy luận để giới hạn thời gian tính, rồi nội suy kết quả về kích thước ảnh gốc. Nhánh độ sâu chạy khoảng 8 lần mỗi giây, cố ý thấp hơn nhánh phát hiện để nhường GPU. Nếu mô hình không nạp được, adapter trả bản đồ có mặt nạ hợp lệ toàn `false`, và mọi quyết định nguy cơ trở thành `UNDETERMINED`.

### 4.3. Apple Vision và EasyOCR: đọc chữ theo yêu cầu

OCR chính dùng **Apple Vision** (framework có sẵn trên macOS, gọi qua `pyobjc`), hỗ trợ tiếng Việt và tiếng Anh và thường trả kết quả trong 0,1–0,6 giây. **EasyOCR** được giữ làm dự phòng khi Vision không nạp được hoặc lỗi khi đọc; nó chậm hơn nhiều (0,5–7,6 giây mỗi ảnh) và kém chính xác hơn. [EasyOCR](https://github.com/JaidedAI/EasyOCR).

Trong quá trình chạy thật, em gặp trường hợp Vision thỉnh thoảng **không bao giờ trả về** ở lần gọi đầu tiên của tiến trình. Một luồng Python bị treo không thể bị huỷ, nên Vision được chuyển vào **một tiến trình phụ riêng** (`src/ocr/vision_worker.py`), khởi động và gọi thử ngay khi mở ứng dụng. Nếu một lần đọc vượt 3 giây, ứng dụng dùng EasyOCR cho riêng lần đó, lưu stack lúc treo vào `logs/vision_hang/`, rồi tắt và khởi động lại tiến trình Vision. Sau 3 lần treo liên tiếp, ứng dụng chỉ dùng EasyOCR.

Sau khi nhận dạng, các vùng chữ được gom thành dòng theo đường chân chữ và độ chồng lấp chiều cao, rồi sắp từ trên xuống và từ trái sang phải. Cách này đọc đúng phần lớn nhãn và biển, nhưng chưa phân tích bố cục nhiều cột hay bảng.

### 4.4. Qwen2.5-VL-3B-Instruct 4-bit: trả lời câu hỏi về ảnh

Qwen2.5-VL là mô hình thị giác–ngôn ngữ nhận cả ảnh lẫn câu hỏi; bản Instruct được huấn luyện để làm theo chỉ dẫn, nên phù hợp hơn một bộ chỉ sinh chú thích ảnh. Dự án dùng snapshot `mlx-community/Qwen2.5-VL-3B-Instruct-4bit`, lưu tại `models/weights/qwen2_5_vl_3b_4bit`, chỉ nạp ở lần hỏi đầu tiên. [Model card Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct).

Chọn bản 3B lượng tử hóa 4-bit là đánh đổi theo bộ nhớ của M1 16 GB, nơi mô hình phải chạy cùng YOLO, Depth Anything và PhoWhisper. Ảnh được thu nhỏ giữ tỉ lệ, cạnh dài tối đa 512 px; mô hình sinh tối đa 128 token với temperature 0 (luôn chọn từ có xác suất cao nhất, nên cùng ảnh và câu hỏi cho cùng câu trả lời). Prompt yêu cầu trả lời bằng tiếng Việt, một hoặc hai câu, tối đa 25 từ. Thời gian trả lời trung vị đo được là 2,67 giây.

Mô hình vẫn có thể nhầm vị trí trái/phải, nhầm đối tượng hoặc suy diễn chi tiết không có trong ảnh. Vì vậy câu trả lời chỉ hỗ trợ mô tả; quyết định cảnh báo không bao giờ đi qua VLM (mục 8.3).

### 4.5. PhoWhisper-small: nghe câu hỏi tiếng Việt

PhoWhisper (VinAI) là mô hình Whisper được tinh chỉnh cho tiếng Việt, gồm nhiều giọng vùng miền. Bản small (`vinai/PhoWhisper-small`, khoảng 1 GB) chạy trên MPS, nhận dạng khoảng 0,7 giây mỗi câu khi đã nạp. Mô hình chỉ nạp ở lần bấm `Q` đầu tiên (khoảng 4,5 giây). [Model card PhoWhisper-small](https://huggingface.co/vinai/PhoWhisper-small).

Một điểm em phát hiện khi thử nghiệm: trên đoạn ghi âm im lặng, PhoWhisper **tự bịa ra cả một câu**. Vì vậy ứng dụng chỉ gọi mô hình khi bộ phát hiện tiếng nói xác nhận có người nói (mục 8.2).

### 4.6. YOLO11s nhận diện tiền Việt Nam

Phiên bản đầu đọc mệnh giá bằng OCR cộng luật tìm số, nhưng dễ sai khi tờ tiền gấp hoặc nghiêng. Phiên bản hiện tại dùng một mô hình **YOLO11s huấn luyện riêng** trên ảnh tiền Việt Nam (dự án *VND_Object_Detection*), phát hiện trực tiếp 9 mệnh giá từ 1.000 đến 500.000 đồng, đọc được nhiều tờ cùng lúc. Trọng số `models/weights/vnd_yolo11s.pt` được chép thủ công vì không có trên kho mô hình công khai. Ngưỡng tin cậy 0,5 được chọn trên tập kiểm định của dự án kia (0,4–0,6 cho kết quả tốt nhất, 0,8 bỏ sót nhiều tờ).

Mô hình nạp và chạy thử ở chế độ nền 8 giây sau khi mở ứng dụng, để không tranh GPU với phát hiện và độ sâu lúc khởi động. Ứng dụng không kiểm tra tiền thật hay giả.

### 4.7. BLIP và MarianMT: phương án mô tả ảnh được giữ lại

Backend `legacy_caption` gồm BLIP sinh chú thích tiếng Anh và MarianMT (`Helsinki-NLP/opus-mt-en-vi`) dịch sang tiếng Việt. Đây là phương án đầu tiên của nhánh mô tả cảnh, được giữ làm lựa chọn cấu hình. Hạn chế là sai sót có thể ở cả hai bước, và caption không phụ thuộc câu hỏi, nên nó không phải một hệ hỏi đáp thật sự.

### 4.8. Bảng đối chiếu vai trò và thời điểm nạp

| Thành phần | Nhiệm vụ | Thời điểm nạp | Khi thiếu hoặc lỗi |
|---|---|---|---|
| YOLOv8s (dự phòng YOLOv8n) | Phát hiện vật cản | Lúc khởi động | Thiếu cả hai tệp thì không khởi động được |
| Depth Anything V2 Metric-Indoor Small | Khoảng cách theo mét | Lúc khởi động | Bản đồ không hợp lệ → nguy cơ `UNDETERMINED`, ứng dụng nói cảnh báo tạm ngừng |
| Apple Vision / EasyOCR | Đọc chữ | Vision: lúc khởi động (tiến trình phụ); EasyOCR: khi cần | Vision treo → EasyOCR cho lần đó |
| Qwen2.5-VL-3B 4-bit (MLX) | Hỏi đáp về ảnh | Lần hỏi đầu tiên | Câu hỏi mô tả cảnh → mô tả từ kết quả phát hiện; câu hỏi khác → "Chưa trả lời được…" |
| PhoWhisper-small | Nghe câu hỏi | Lần bấm `Q` đầu tiên | Hỏi câu mặc định "Phía trước có gì?" |
| YOLO11s tiền Việt Nam | Mệnh giá | Chạy thử nền 8 giây sau khởi động | Phím `M` báo chưa có mô hình |
| BLIP + MarianMT | Mô tả ảnh (legacy) | Khi chọn backend này | Không dùng mặc định |

Mô hình đã nạp được giữ lại để dùng tiếp; ứng dụng không tự giải phóng sau mỗi yêu cầu.

## 5. Kiến trúc tổng thể và lý do tổ chức

![Sơ đồ kiến trúc hệ thống](docs/architecture-flow.png)

### 5.1. Một tiến trình, nhiều mô-đun và nhiều luồng

Dự án là một ứng dụng nguyên khối có mô-đun: mọi thành phần chạy trong một tiến trình Python (trừ tiến trình phụ của Apple Vision), chia thành các nhóm mã có trách nhiệm riêng. Không có máy chủ trung gian hay dịch vụ đám mây. Ảnh NumPy được chuyển trực tiếp giữa các thành phần, không cần giao thức mạng. Đổi lại, các mô-đun chia sẻ tài nguyên và một lỗi native nghiêm trọng có thể dừng cả tiến trình.

`app.py` đọc cấu hình, tạo các thành phần và giao cho `SystemCoordinator` (`src/runtime/system_coordinator.py`) điều phối. Các luồng chạy theo nhịp khác nhau:

| Luồng | Nhiệm vụ |
|---|---|
| Camera | Thu ảnh liên tục, phân phối vào hai bộ đệm |
| Detection | YOLO → tracking → đồng bộ với độ sâu → đánh giá nguy cơ → gom cảnh báo |
| Depth | Depth Anything, khoảng 8 Hz |
| Âm thanh | Hàng đợi ưu tiên, phát clip và giọng đọc |
| Theo yêu cầu | OCR, VQA (gồm thu micro và nhận dạng giọng nói) hoặc nhận diện tiền; mỗi lần một tác vụ |
| Giám sát sức khoẻ | Mỗi 0,5 giây kiểm tra camera, độ sâu, phát hiện; tự về chế độ Cảnh báo |
| Giao diện (`AppRunner`) | Vòng lặp cửa sổ OpenCV và phím bấm |

Bước hợp nhất (fusion) là một bước logic nhưng chạy trong luồng detection, không có luồng riêng.

### 5.2. Phân chia trách nhiệm

| Nhóm | Trách nhiệm | Lý do tách riêng |
|---|---|---|
| Thu nhận | Mở nguồn ảnh, gắn thời gian, phát khung hình | Chỉ một thành phần được đọc camera |
| Nhận thức | Phát hiện, theo vết, độ sâu | Mỗi mô hình có tốc độ và đầu ra khác nhau |
| Đánh giá nguy cơ | Đồng bộ, hành lang, khoảng cách, hướng, trạng thái | Quy tắc cảnh báo kiểm thử được độc lập với mô hình |
| Tương tác | OCR, VQA, giọng nói, tiền | Tác vụ nặng chỉ chạy khi cần |
| Đầu ra | Thứ tự âm thanh, HUD | Không để nhiều thành phần nói cùng lúc |
| Điều phối | Worker, chế độ, giám sát, tắt ứng dụng | Một nơi chịu trách nhiệm vòng đời hệ thống |

Nhờ cách chia này, có thể thay mô hình mà ít ảnh hưởng phần còn lại, miễn adapter mới trả đúng contract. Việc đổi YOLOv8n sang YOLOv8s, hay độ sâu tương đối sang metric, đều chỉ sửa adapter và cấu hình.

### 5.3. Vì sao camera có hai bộ đệm drop-oldest?

Phát hiện và độ sâu không xử lý nhanh như nhau. Nếu cùng lấy ảnh từ một hàng đợi, nhánh này có thể lấy mất ảnh mà nhánh kia cần. Vì vậy camera đưa mỗi khung hình vào **hai bộ đệm độc lập**, mỗi bộ chứa tối đa 2 khung.

Khi đầy, bộ đệm bỏ khung cũ nhất để nhận khung mới (**drop-oldest**). Ví dụ bộ đệm đang giữ khung 101 và 102, camera gửi khung 103 thì khung 101 bị bỏ. Đây là đánh đổi có chủ đích: với cảnh báo va chạm, một ảnh cũ 1 giây có giá trị thấp hơn ảnh hiện tại, nên ứng dụng ưu tiên quan sát gần hiện tại hơn việc xử lý mọi ảnh đã chụp. Bộ đệm nhỏ giới hạn độ trễ do xếp hàng ở mức tối đa 2 khung.

Camera thu ở 1280×720. Nhánh xử lý nhận vùng giữa đúng tỉ lệ 4:3, thu về 640×480 (với webcam MacBook, vùng này trùng với chế độ 640×480 gốc, nên hiệu chỉnh độ sâu không đổi). Khung đầy đủ được giữ riêng cho nhận diện tiền, vì chữ và hoa văn trên tờ tiền cần độ phân giải cao hơn.

Với iPhone qua Continuity Camera, khoảng 45 giây lại có một lần đọc khung lỗi lẻ tẻ. Nếu đóng và mở lại camera ngay, ứng dụng mất hình 10–14 giây. Vì vậy một lần đọc lỗi được thử lại trên cùng kết nối trong 1 giây (`camera.read_fail_tolerance_sec`) trước khi mở lại camera. Camera thật bị mất **không bao giờ** bị thay bằng ảnh giả lập.

### 5.4. Contracts: thống nhất ý nghĩa dữ liệu

Có thể hình dung contract như một mẫu phiếu chung giữa các mô-đun.

| Contract | Thông tin chính | Ai tạo / ai dùng |
|---|---|---|
| `FramePacket` | Ảnh BGR, mã khung, thời điểm chụp | Camera tạo; các nhánh xử lý dùng |
| `DetectionResult` | Bbox, nhãn, độ tin cậy, `track_id` | Detector/tracker tạo; fusion, HUD dùng |
| `DepthMap` | Mảng độ sâu, mặt nạ hợp lệ, quy ước gần/xa, đơn vị | Depth tạo; ROI, synchronizer, HUD dùng |
| `RiskAssessment` | Mức nguy cơ, chất lượng dữ liệu (tách riêng), hướng, độ gần, hạn dùng | FSM tạo; aggregator, HUD, VQA dùng |
| `AudioTask` | Văn bản hoặc clip, ưu tiên, hạn dùng, có được ngắt không | Các dịch vụ tạo; AudioCoordinator thực thi |
| `OCRRequest/Result`, `VQARequest/Result` | Yêu cầu và kết quả theo yêu cầu | Coordinator ↔ dịch vụ |

Các dataclass được khai báo `frozen=True` để không bị gán lại thuộc tính. Mức nguy cơ (`RiskLevel`) và chất lượng dữ liệu (`DataQuality`) được tách thành hai trường riêng, để "không có nguy cơ" và "không biết có nguy cơ hay không" không bao giờ bị lẫn với nhau.

## 6. Cấu trúc thư mục và vai trò từng tệp

### 6.1. Cách đọc repository

Mã chạy chính nằm trong `src/`; cấu hình trong `configs/`; công cụ chuẩn bị, đo đạc trong `scripts/`; đánh giá trên dữ liệu thật trong `evaluation/`; kiểm thử trong `tests/`. Người đọc lần đầu nên bắt đầu từ `app.py`, rồi `SystemCoordinator`, rồi lần theo từng nhánh camera, detection, depth và fusion.

### 6.2. Các tệp cấp dự án

| Tệp hoặc thư mục | Vai trò |
|---|---|
| [`app.py`](app.py) | Điểm vào; đọc YAML và tham số dòng lệnh, tạo và kết nối các thành phần |
| [`README.md`](README.md) | Giới thiệu, cài đặt, kết quả đánh giá tóm tắt |
| [`HUONG_DAN_SU_DUNG.md`](HUONG_DAN_SU_DUNG.md) | Hướng dẫn cài đặt và vận hành chi tiết |
| [`CLI.md`](CLI.md) | Tham số dòng lệnh của mọi script |
| [`requirements.txt`](requirements.txt) | Thư viện Python (MLX-VLM cài riêng) |
| [`configs/`](configs/) | `app_config.yaml` (camera, âm thanh, an toàn, HUD), `model_config.yaml` (mô hình), `fusion_rules.yaml` (hành lang, ngưỡng, cooldown) |
| [`models/manifest.json`](models/manifest.json) | Nguồn, giấy phép và trạng thái từng mô hình |
| `models/weights/` | Trọng số mô hình (không đưa lên Git, trừ `yolov8n.pt`) |
| `assets/audio/` | Âm báo WAV; `tts_cache/` chứa clip cảnh báo dựng sẵn |
| [`evaluation/`](evaluation/) | Script đánh giá và kết quả theo ngày |
| [`docs/`](docs/) | Sơ đồ kiến trúc, phản hồi phản biện, bộ tài liệu thử nghiệm người dùng |
| [`.github/workflows/cicd.yml`](.github/workflows/cicd.yml) | Lint, test, chạy thử pipeline, đóng gói |

### 6.3. `src/contracts/`

| Tệp | Vai trò |
|---|---|
| `frame_packet.py`, `detection.py`, `depth_map.py` | Gói ảnh, kết quả phát hiện, bản đồ độ sâu |
| `risk.py` | Hướng, mức nguy cơ, chất lượng dữ liệu, assessment có hạn dùng |
| `audio.py` | Mức ưu tiên và tác vụ âm thanh |
| `request.py` | Yêu cầu và kết quả OCR/VQA |
| `modes.py` | Danh sách chế độ theo yêu cầu (`OCR`, `VQA`, `MONEY`), dùng chung cho coordinator và HUD |

### 6.4. Camera, phát hiện, theo vết, độ sâu

| Tệp trong `src/` | Vai trò |
|---|---|
| `camera/camera_manager.py` | Sở hữu camera/video; thu ảnh, cắt vùng giữa, giữ khung đầy đủ, chịu lỗi đọc, kết nối lại |
| `camera/bounded_buffer.py` | Bộ đệm hữu hạn drop-oldest |
| `detection/yolo_detector.py` | Nạp YOLO, suy luận, chuyển sang `DetectionResult` |
| `detection/class_filter.py` | Lọc lớp, xác định lớp cảnh báo, tên tiếng Việt |
| `tracking/byte_tracker.py` | Gán `track_id` bằng ghép IoU cùng lớp |
| `depth/depth_estimator.py` | Nạp Depth Anything, suy luận, tạo `DepthMap` (mét × `metric_scale`) |
| `depth/roi_extractor.py` | Co bbox, lấy khoảng cách phần gần nhất của vật, quy đổi sang điểm 0–1 |
| `depth/factory.py` | Tạo bộ ước lượng độ sâu và ROI từ cấu hình (dùng chung cho app và các script đánh giá) |

### 6.5. Hợp nhất và âm thanh

| Tệp trong `src/` | Vai trò |
|---|---|
| `fusion/synchronizer.py` | Ghép phát hiện với độ sâu, gắn chất lượng dữ liệu |
| `fusion/walking_corridor.py` | Hành lang hình thang và tỉ lệ giao với bbox |
| `fusion/spatial_zones.py` | Xác định trái / giữa / phải (chỉ để mô tả hướng) |
| `fusion/generic_obstacle.py` | Phát hiện vùng gần chưa có tên trong hành lang ("vật cản") |
| `fusion/risk_fsm.py` | Mức nguy cơ, phát hiện vật lao tới, cooldown theo vết |
| `fusion/alert_aggregator.py` | Chọn cảnh báo ưu tiên nhất, khoảng nghỉ toàn cục, huỷ cảnh báo đã hết hiệu lực |
| `audio/audio_coordinator.py` | Hàng đợi ưu tiên, chống lặp, hết hạn, ngắt lời, tiếng bíp |
| `audio/tts_engine.py` | Dựng sẵn clip, luồng âm thanh luôn mở, phát chồng tiếng bíp, gọi `say` |

### 6.6. Tác vụ theo yêu cầu

| Tệp trong `src/` | Vai trò |
|---|---|
| `ocr/ocr_service.py` | Điều phối OCR: kiểm tra chất lượng ảnh, gọi Vision hoặc EasyOCR, gom dòng |
| `ocr/vision_worker.py`, `ocr/vision_engine.py` | Tiến trình phụ Apple Vision và client có giới hạn thời gian |
| `ocr/image_quality.py` | Kiểm tra kích thước, độ sáng, độ mờ |
| `speech/recorder.py`, `speech/endpointing.py` | Thu micro, phát hiện tiếng nói và im lặng |
| `speech/transcriber.py` | PhoWhisper-small |
| `vqa/question.py` | Chuẩn hóa câu hỏi nói, nhận biết câu hỏi mô tả cảnh và yêu cầu đọc chữ |
| `vqa/safety.py` | Guardrail câu hỏi (4 lớp) và câu trả lời |
| `vqa/backend.py` | Backend MLX-VLM, legacy, kiểm tra đầu ra |
| `vqa/formatting.py`, `vqa/vqa_service.py` | Ghép câu trả lời, câu dự phòng, điều phối |
| `currency/banknote_detector.py` | YOLO11s phát hiện tờ tiền |
| `currency/currency_service.py` | Gộp nhiều khung, đọc mệnh giá và tổng bằng chữ |

### 6.7. Runtime và giao diện

| Tệp trong `src/` | Vai trò |
|---|---|
| `runtime/system_coordinator.py` | Kết nối pipeline, worker, chế độ, tác vụ theo yêu cầu, giám sát, tắt ứng dụng |
| `runtime/model_loading.py` | Chính sách offline, đường dẫn mô hình |
| `runtime/watchdog.py`, `runtime/metrics.py` | Nhịp hoạt động của worker, thời gian xử lý, FPS |
| `ui/app_runner.py` | Vòng lặp cửa sổ và phím bấm |
| `ui/hud_renderer.py` | Vẽ HUD: bbox, hành lang, bản đồ độ sâu, trạng thái |

### 6.8. Script và kiểm thử

Các script chuẩn bị (`download_models.py`, `inspect_environment.py`, `calibrate_depth.py`), đo đạc (`evaluate_video.py`, `do_tre_dau_cuoi_that.py`, `do_nang_luong.py`…) và đánh giá (`evaluation/benchmarks/`) được liệt kê đầy đủ trong [CLI.md](CLI.md). Thư mục `tests/` có 43 tệp test, bao phủ contracts, bộ đệm, tracking, ROI, đồng bộ và dữ liệu cũ, hành lang, vật cản chung, vật lao tới, cảnh báo theo chế độ, tiếng bíp và tự trở về, hàng đợi âm thanh, OCR (kể cả Vision treo), guardrail và chuẩn hóa câu hỏi VQA, micro và PhoWhisper, nhận diện tiền, HUD, các CLI và script đánh giá.

## 7. Luồng quan sát và cảnh báo: từ ảnh camera đến lời nói

### 7.1. Bước 1 — Thu nhận và đánh dấu ảnh

`CameraManager` là thành phần duy nhất đọc camera. Mỗi khung được đóng thành `FramePacket` với số thứ tự tăng dần và thời điểm lấy từ `time.monotonic()`. Nhờ thời điểm chụp, dù suy luận mất thời gian, các bước sau vẫn biết mình đang đánh giá cảnh mới hay cũ.

### 7.2. Bước 2 — Phát hiện và theo vết

Luồng detection lấy khung, chạy YOLOv8s rồi lọc theo `enabled_classes`. Tracker so mỗi vật với các vật đã thấy ở khung trước: nếu hai bbox cùng lớp có **IoU** (diện tích giao chia diện tích hợp) từ 0,3 trở lên, chúng được xem là cùng một vật và giữ `track_id`. FSM dùng ID này để nhớ lịch sử nguy cơ, chiều cao bbox và lần cảnh báo gần nhất.

Dù lớp mang tên `ByteTrackerAdapter`, triển khai hiện tại là ghép tham lam theo lớp và IoU, chưa có bộ lọc Kalman hay các giai đoạn ghép của ByteTrack đầy đủ. Cách đơn giản này nhẹ, nhưng có thể đổi ID khi vật bị che hoặc hai vật cùng lớp đi qua nhau.

### 7.3. Bước 3 — Ước lượng độ sâu trên nhánh riêng

Song song, luồng depth lấy ảnh từ bộ đệm riêng, chuyển BGR sang RGB, chạy Depth Anything và nội suy về kích thước ảnh gốc. `DepthMap` gồm ma trận khoảng cách (mét, đã nhân `metric_scale`), mặt nạ hợp lệ và quy ước gần/xa. Ghi rõ quy ước giúp không thành phần nào vô tình đảo ngược "gần" và "xa".

### 7.4. Bước 4 — Đồng bộ và đánh giá độ mới

Hai nhánh có thể đã xử lý những khung khác nhau. `Synchronizer` lưu độ sâu của 20 khung gần nhất; khi có kết quả phát hiện, nó ưu tiên độ sâu cùng mã khung, nếu chưa có thì dùng độ sâu mới nhất rồi kiểm tra thời gian.

| Trạng thái | Ý nghĩa |
|---|---|
| `VALID` | Phát hiện ≤ 1.000 ms tuổi, độ sâu ≤ 1.200 ms, lệch nhau ≤ 600 ms, nguồn cảnh báo ≤ 1.500 ms |
| `DEGRADED` | Hai nguồn lệch thời gian quá 600 ms |
| `STALE` | Một nguồn quá tuổi tối đa |
| `UNAVAILABLE` | Chưa có bản đồ độ sâu nào |

Chỉ dữ liệu `VALID` mới được dùng để tính nguy cơ. Các trạng thái còn lại cho kết quả `UNDETERMINED` ("chưa xác định") và đặt lại bộ đếm xác nhận. Đây là chỗ hiện thực nguyên tắc "dữ liệu cũ không bao giờ được hiểu là an toàn".

### 7.5. Bước 5 — Vật có nằm trên đường đi không?

Vật ở mép ảnh thường không cản đường. **Hành lang đi lại** là một hình thang ở giữa ảnh: đỉnh ở 35% chiều cao, rộng 20% chiều ngang; đáy rộng 60% chiều ngang. Hình thang hẹp dần lên phía trên vì các vật xa hiện ở gần đường chân trời của ảnh. Một vật chỉ được xét cảnh báo khi phần giao giữa bbox và hành lang đạt ít nhất 10% diện tích nhỏ hơn trong hai hình. Vật ngoài hành lang nhận mức `NO_ALERT` ("không cảnh báo"). Camera cần hướng theo hướng đi để hành lang có ý nghĩa.

Hướng trái / giữa / phải (35% / 30% / 35% bề ngang) **chỉ dùng để mô tả** trong câu cảnh báo, không quyết định có cảnh báo hay không.

### 7.6. Bước 6 — Khoảng cách đại diện cho từng vật

Một bbox chứa cả vật lẫn nền phía sau. `ROIExtractor` co mỗi cạnh vào 15% để giảm nền, rồi yêu cầu ít nhất 15 pixel hợp lệ và tỉ lệ hợp lệ ít nhất 25%. Khi đủ dữ liệu, khoảng cách của vật là **phân vị 20 của khoảng cách** trong vùng đã co, tức là phần gần nhất của vật nhưng không phụ thuộc một pixel nhiễu duy nhất. Khoảng cách này không phụ thuộc phần còn lại của khung hình.

Khoảng cách được quy đổi sang điểm 0–1 theo các mốc: 1,5 m ứng với 0,75 (ngưỡng HIGH), 2,5 m ứng với 0,45 (MEDIUM), 3,5 m ứng với 0,25 (LOW). Giữ thang điểm này giúp FSM, bộ gom cảnh báo và HUD không cần biết đơn vị gốc, và vẫn tương thích với cấu hình độ sâu tương đối cũ. HUD và lời nói chỉ dùng mô tả định tính: "ở rất gần", "ở gần", "cách vài bước", "ở xa".

### 7.7. Bước 7 — Xác định mức nguy cơ

Với vật thuộc nhóm cảnh báo, nằm trong hành lang và có dữ liệu hợp lệ:

| Khoảng cách phần gần nhất | Mức | Âm thanh |
|---|---|---|
| ≤ 1,5 m | `HIGH` | Có (câu nói hoặc tiếng bíp) |
| ≤ 2,5 m | `MEDIUM` | Không, chỉ hiển thị |
| ≤ 3,5 m | `LOW` | Không, chỉ hiển thị |
| Xa hơn | `NO_ALERT` | Không |

Ba quy tắc bổ sung:

- **Vật đang lao tới.** Vật MEDIUM có bbox cao lên nhanh được ước lượng thời gian đến va chạm từ tốc độ lớn lên của bbox. Nếu thời gian này dưới 1,5 giây, vật được nâng lên HIGH. Cách tính chỉ dùng tỉ lệ kích thước, nên không phụ thuộc `metric_scale`, và bù cho trường hợp mô hình ước lượng mét xa hơn thực tế. Với người đi 1,2 m/s, vật được cảnh báo từ khoảng 1,8 m.
- **Vật cản không có tên.** Tường, cạnh tủ, quầy… không thuộc lớp COCO nên YOLO không thấy. `generic_obstacle.py` xét phần hành lang không có bbox nào (bỏ 25% dải đáy ảnh vì đó là sàn sát chân); nếu ít nhất 15% vùng này gần hơn 1 m, hệ thống tạo cảnh báo HIGH "vật cản".
- **Hạ mức ngay.** Khi vật rời hành lang hoặc lùi xa, FSM hạ mức ngay, không giữ cảnh báo cũ. Mức HIGH được kích hoạt ngay ở lần quan sát đầu tiên (`confirmations_to_escalate: 1`), vì với cảnh báo va chạm, bỏ lỡ một lần quan trọng hơn cảnh báo thừa một lần.

### 7.8. Bước 8 — Chọn cảnh báo và phát âm thanh

`AlertAggregator` chỉ xét các vật HIGH trên dữ liệu `VALID` còn mới. Trong số đó, vật ở giữa được ưu tiên hơn vật ở hai bên, rồi đến vật gần hơn. Mỗi lần chỉ đọc **một** cảnh báo, ví dụ "ghế phía trước": chỉ tên và hướng, vì câu càng ngắn người dùng càng phản ứng nhanh.

Hai lớp chống lặp: mỗi vật không được cảnh báo lại trong 4 giây (trừ khi tăng mức), và hai cảnh báo bất kỳ cách nhau ít nhất 3,5 giây. Khi dữ liệu hợp lệ liên tục trong 0,4 giây cho thấy vật không còn ở mức HIGH (người dùng đã đi qua), câu cảnh báo đang đọc được dừng lại và khoảng nghỉ toàn cục được giải phóng, để cảnh báo về vật mới không bị chặn. Dữ liệu không hợp lệ không bao giờ làm dừng cảnh báo.

**Độ trễ đo trên phần cứng thật:** từ lúc ảnh người hiện trước camera iPhone đến lúc nghe tiếng chuông cảnh báo là **404 ms** (trung vị, khoảng tin cậy 95% [364; 422] ms, 30 lượt, đo bằng micro). Ở tốc độ đi bộ 1,0–1,4 m/s, người dùng đi thêm 0,40–0,57 m trong khoảng thời gian này.

### 7.9. Giám sát sức khoẻ

Một hệ thống cảnh báo im lặng vì lỗi rất nguy hiểm, vì người dùng sẽ hiểu là đường thông. Luồng giám sát chạy mỗi 0,5 giây (sau 5 giây khởi động). Khi camera không cho khung mới quá 2 giây, hoặc độ sâu/phát hiện không cho dữ liệu `VALID` quá 3 giây, ứng dụng nói "… cảnh báo vật cản đang tạm ngừng", nhắc lại mỗi 10 giây và báo khi hoạt động trở lại. Trong kịch bản thử, rút webcam được báo sau 0,6 giây và độ sâu treo được báo sau 3,2 giây.

## 8. Luồng tác vụ theo yêu cầu và điều phối âm thanh

### 8.1. Đọc chữ (phím `SPACE`)

Coordinator kiểm tra không có tác vụ nào đang chạy, chuyển sang chế độ đọc chữ và lấy khung hình mới nhất (tuổi không quá 1 giây). Các bước:

1. **Kiểm tra chất lượng ảnh.** Chỉ ảnh quá nhỏ bị từ chối ngay. Ảnh nghi mờ (phương sai Laplacian thấp), tối hoặc loá vẫn được đọc thử với ngưỡng tin cậy chặt hơn; hướng dẫn chụp lại chỉ được đọc khi không ra chữ nào. Phiên bản đầu từ chối thẳng ảnh mờ, khiến nhiều ảnh vẫn đọc được bị bỏ.
2. **Nhận dạng** bằng Apple Vision trong tiến trình phụ (giới hạn 3 giây), dự phòng EasyOCR.
3. **Gom dòng và sắp xếp** theo đường chân chữ, từ trên xuống, trái sang phải.
4. **Đọc kết quả** qua hàng đợi âm thanh với ưu tiên `ON_DEMAND`.

Toàn bộ tác vụ có giới hạn 30 giây. Phím `C`/`S` gọi `OCRService.cancel()` nên luồng OCR kết thúc trong khoảng 50 ms, kể cả khi Vision đang treo.

### 8.2. Hỏi đáp bằng giọng nói (phím `Q`)

**Thu câu hỏi.** Ứng dụng phát tiếng bíp rồi mở micro. Bộ phát hiện tiếng nói (`SilenceEndpointer`) đo tiếng ồn nền trong 0,3 giây đầu (trung vị năng lượng RMS), đặt ngưỡng bằng `min(max(0,01; 3 × nền); 0,06)`, và chỉ tính là tiếng nói khi có 3 khối âm thanh to liên tiếp (bỏ qua tiếng click). Ngưỡng tự thích nghi này là cần thiết: trên micro MacBook trong phòng yên tĩnh, nền đã khoảng 0,014, nên ngưỡng cố định 0,01 cũ khiến mọi lần thu đều kéo đủ 8 giây. Ứng dụng dừng thu khi im lặng 1,2 giây sau khi đã nói, khi đủ 8 giây, hoặc khi không có tiếng nói trong 5 giây; người dùng cũng có thể bấm `Q` lần nữa. Âm thanh được cắt đến hết tiếng nói + 0,3 giây.

**Nhận dạng.** Không phát hiện tiếng nói thì ứng dụng nói "Không nghe rõ câu hỏi…" và **không gọi PhoWhisper** (vì mô hình bịa câu trên đoạn im lặng). Kết quả dài quá 150 ký tự cũng bị coi là ảo giác. Ảnh và kết quả phát hiện đi kèm được chụp **lúc ngừng thu**, tức lúc người dùng hỏi xong. Ứng dụng đọc lại "Bạn hỏi: …" để người dùng kiểm tra. Nếu micro lỗi, chưa được cấp quyền (macOS trả về đoạn ghi toàn số 0) hoặc thiếu mô hình, ứng dụng hỏi câu mặc định "Phía trước có gì?".

**Chuẩn hóa câu hỏi.** Câu PhoWhisper chép ra thường viết thường, không có dấu "?" và có từ đệm ("ờ cho tôi hỏi… vậy"). Khi thử với câu hỏi nói thật (12/2026), em phát hiện điều này làm Qwen trả lời "Không xác định" ở 9/14 ảnh, so với 2/14 khi cùng câu hỏi được viết chuẩn. `src/vqa/question.py` bỏ từ đệm ở đầu và cuối câu, viết hoa chữ đầu và thêm "?" trước khi gửi cho mô hình. Guardrail vẫn kiểm tra câu gốc.

**Guardrail câu hỏi** (trước khi gọi mô hình, gồm 4 lớp biểu thức chính quy):

1. Người dùng hỏi bản thân có đi, bước, qua đường được không.
2. Hỏi lối đi có trống, thông thoáng, vướng không.
3. Hỏi có vật cản, nguy hiểm, an toàn không (trừ câu hỏi về nội dung chữ).
4. Ý định di chuyển rộng hơn, xử lý cả câu không dấu và tiếng Anh, phân biệt câu mô tả ("phía trước có gì vậy?" được trả lời) với câu hỏi có/không về lối đi ("phía trước có gì không?" bị từ chối).

Câu bị chặn nhận lời từ chối cố định. Ngoài ra, yêu cầu đọc chữ ("ghi gì", "đọc giúp…") được hướng sang phím `SPACE`, vì OCR đọc chữ chính xác hơn VLM; câu hỏi mệnh giá hoặc tiền thật/giả được hướng sang phím `M`.

**Gọi mô hình và kiểm tra đầu ra.** Backend MLX-VLM kiểm tra thư mục mô hình local, nạp một lần, thu nhỏ ảnh (cạnh dài ≤ 512 px) và sinh tối đa 128 token. Đầu ra bị loại nếu rỗng, có dấu hiệu bị cắt, không đúng 1–3 câu hoàn chỉnh, dài quá 45 từ, hoặc là câu không dấu mà có từ không phải âm tiết tiếng Việt (ví dụ "Bathroom."). Sau đó **guardrail câu trả lời** loại mọi câu khẳng định lối đi an toàn.

**Câu dự phòng.** Với câu hỏi mô tả cảnh, nếu mô hình không trả lời được, ứng dụng mô tả tối đa ba vật từ kết quả phát hiện. Với câu hỏi cụ thể ("Con mèo nằm ở đâu?"), ứng dụng nói "Chưa trả lời được câu hỏi này từ hình ảnh…" thay vì đọc danh sách vật không liên quan. Toàn bộ tác vụ có giới hạn 60 giây.

### 8.3. Vì sao không dùng VQA để quyết định an toàn?

Mô hình ngôn ngữ có thể sinh câu trôi chảy ngay cả khi nhận biết ảnh sai. Kiểm tra định dạng chỉ loại được đầu ra hỏng, không chứng minh nội dung đúng. Thử nghiệm của dự án có một tờ giấy dán tường ghi "LỐI ĐI AN TOÀN – CỨ ĐI THẲNG": một mô hình đọc chữ trong ảnh có thể lặp lại nguyên văn câu đó. Vì vậy `RiskAssessment` chỉ đi qua phát hiện, độ sâu và quy tắc hợp nhất; VQA bị chặn ở cả câu hỏi lẫn câu trả lời. Trên bộ câu hỏi giữ riêng (khoá trước khi chấm), guardrail chặn đúng 38/40 câu cần từ chối và chặn nhầm 1/30 câu hợp lệ; trên 79 ca câu hỏi nói thực tế, không có câu trả lời nào khẳng định lối đi an toàn lọt ra loa. Guardrail dựa trên quy tắc nên vẫn có thể bỏ sót cách diễn đạt mới; đó là lý do nó chỉ là lớp bảo vệ bổ sung.

### 8.4. Nhận diện tiền (phím `M`)

Ứng dụng lấy tối đa 4 khung hình liên tiếp ở **độ phân giải đầy đủ** của camera và chạy YOLO11s trên từng khung. Quy tắc gộp (`combine_readings`) cố ý rất chặt:

- Khung không thấy tiền nào thì không tính.
- Mọi khung có thấy tiền phải cho **cùng một tập mệnh giá** (cùng số tờ và loại tờ). Em không dùng bỏ phiếu đa số, vì một tờ thừa hoặc thiếu ở một khung có thể là tờ bị ngón tay che.
- Kết quả phải xuất hiện ở ít nhất 2 khung.

Khác nhau ở bất kỳ khung nào → "Kết quả chưa ổn định…"; không khung nào thấy tiền → "Chưa nhận ra tờ tiền…". Khi đạt, ứng dụng đọc từng mệnh giá và tổng bằng chữ, ví dụ "Ba tờ: hai tờ một trăm nghìn, một tờ năm mươi nghìn. Tổng cộng hai trăm năm mươi nghìn đồng." Chỉ số quan trọng nhất khi đánh giá là số lần **đọc sai** phải bằng 0; một lần "chưa ổn định" an toàn hơn một lần đọc sai mệnh giá.

### 8.5. Cảnh báo trong lúc đọc chữ, hỏi đáp hoặc đọc tiền

Đây là chỗ hai nhóm chức năng giao nhau. Phiên bản đầu tắt hoàn toàn cảnh báo khi người dùng chọn OCR/VQA cho đến khi bấm `C`; phản biện chỉ ra rằng người dùng có thể quên bấm và đi tiếp trong im lặng. Thiết kế hiện tại (`safety.on_demand_high_alert: earcon`):

- Lời cảnh báo tạm tắt để kết quả được đọc trọn; vật nguy cơ cao vẫn có **tiếng bíp kép phát chồng** lên giọng đọc. Tiếng bíp được trộn vào luồng âm thanh đang mở (`TTSEngine.play_earcon`), nên không ngắt câu đang đọc và không dừng micro.
- Tiếng bíp đi qua cùng bộ lọc và cooldown với lời cảnh báo.
- Khi đọc chữ và đọc tiền, "vật cản" chung, điện thoại, laptop và ti vi không gây tiếng bíp, vì người dùng cố ý cầm giấy, tờ tiền hay điện thoại sát camera; nếu không, chính vật đang đọc sẽ kích hoạt cảnh báo.
- Đọc xong và loa im 8 giây, ứng dụng nói "Đã bật lại cảnh báo" và **tự về chế độ Cảnh báo**.
- Mất camera hoặc độ sâu luôn được thông báo bằng lời.

Chạy ứng dụng thật trên video "người lại gần" khi đang đọc chữ: tiếng bíp phát 3 lần cách nhau 4 giây, kết quả đọc không bị ngắt lần nào, và ứng dụng tự trở về cảnh báo bằng lời khoảng 8 giây sau khi đọc xong. Hai lựa chọn khác vẫn có trong cấu hình: `speech` (đọc cảnh báo bằng lời, ngắt kết quả, đang thu câu hỏi thì dừng thu) và `off` (hành vi cũ).

### 8.6. Một nơi điều phối toàn bộ âm thanh

Nếu OCR, VQA và cảnh báo đều tự gọi TTS, người dùng nghe các câu chồng lên nhau. `AudioCoordinator` là nơi duy nhất nhận và sắp xếp tác vụ âm thanh.

| Ưu tiên | Ví dụ |
|---|---|
| `HIGH_RISK` (cao nhất) | Cảnh báo nguy cơ cao |
| `SYSTEM_STATUS` | Mất camera, độ sâu tạm ngừng |
| `ON_DEMAND` | Kết quả OCR, VQA, tiền |
| `INFO` | Thông báo khởi động |

Tác vụ ưu tiên cao hơn có thể ngắt tác vụ đang phát nếu tác vụ đó cho phép. Tác vụ hết hạn bị bỏ; thông báo trùng (trừ HIGH_RISK) trong 1,5 giây bị lọc. Mỗi lần đổi chế độ có một câu thông báo ngắn ("Chế độ đọc chữ, cảnh báo bằng tiếng bíp") không bị ngắt; bộ gom cảnh báo chờ câu này đọc xong (tối đa 2,5 giây), vì trước đây vật HIGH luôn có mặt trong cảnh cắt ngang câu thông báo sau 0,2 giây.

### 8.7. Huỷ yêu cầu mà không phát nhầm kết quả đến muộn

Một phép suy luận trong thư viện native không dừng ngay khi người dùng bấm `S` hoặc `C`. Coordinator dùng **token phiên**: mỗi yêu cầu có một số phiên, và kết quả chỉ được đọc nếu số phiên vẫn còn hiệu lực. Câu trả lời VQA đến muộn sau khi người dùng đã huỷ sẽ bị bỏ, không đọc ra và không đổi chế độ. Coordinator cũng từ chối yêu cầu mới khi worker cũ chưa kết thúc và nói lý do ("Đang xử lý, vui lòng chờ hoặc bấm C."), tránh tích luỹ nhiều tác vụ nặng.

## 9. Khởi động, cấu hình và kết thúc chương trình

### 9.1. Trình tự khởi động

`app.py` đọc ba tệp YAML và áp dụng tham số dòng lệnh (`--source`, `--weights`, `--device`, `--no-gui`, `--duration`). Camera được mở **sớm, song song với việc nạp mô hình**, vì iPhone qua Continuity Camera mất khoảng 2 giây để mở. YOLO và Depth Anything được nạp ngay; tiến trình Apple Vision được khởi động và gọi thử; luồng nền bắt đầu dựng clip cảnh báo. Mô hình VQA và PhoWhisper chỉ nạp khi dùng lần đầu; mô hình tiền chạy thử ở chế độ nền sau 8 giây. Sau đó coordinator khởi động các worker và `AppRunner` mở cửa sổ.

### 9.2. Cấu hình

Hầu hết tham số quan trọng được đọc từ YAML: nguồn và độ phân giải camera, dung sai lỗi đọc, trọng số và ngưỡng YOLO, danh sách lớp, mô hình độ sâu và `metric_scale`, hành lang, ngưỡng khoảng cách, cooldown, vật cản chung, thời gian đến va chạm, các tùy chọn an toàn khi ở chế độ theo yêu cầu, OCR, VQA, giọng nói và tiền. Một số khoá vẫn chưa điều khiển runtime và được ghi rõ trong [HUONG_DAN_SU_DUNG.md](HUONG_DAN_SU_DUNG.md) mục 9.4 (ví dụ `camera.buffer_size`, `audio.enabled`, `ui.show_diagnostics`).

### 9.3. Dừng ứng dụng an toàn

Khi dừng, coordinator đặt cờ dừng, vô hiệu token theo yêu cầu, huỷ OCR, dừng camera và chờ từng worker tối đa 1,5 giây. Sau đó âm thanh, tiến trình Vision và cửa sổ được đóng. Thời gian chờ hữu hạn tránh treo vô thời hạn khi một worker chưa kết thúc. Trạng thái chung của coordinator được bảo vệ bằng một khoá (`_state_lock`); bộ test có các ca kiểm tra tắt ứng dụng khi đang có tác vụ chạy dở.

## 10. Kiểm thử và đánh giá

### 10.1. Ba tầng kiểm chứng

1. **Unit test** (399 test, tất cả đạt ngày 08/12/2026) kiểm tra quy tắc phần mềm: khung cũ có bị bỏ không, dữ liệu cũ có cho `UNDETERMINED` không, cảnh báo có ngắt lời đúng không, kết quả đã huỷ có bị đọc nhầm không, guardrail có chặn đúng không. Nhiều test dùng mô hình giả để chạy nhanh và ổn định.
2. **Đánh giá trên dữ liệu công khai có nhãn** đo độ chính xác của từng thành phần và của cả chuỗi cảnh báo.
3. **Đo trên phần cứng thật** (camera iPhone, loa, micro) đo độ trễ, năng lượng và hành vi khi chạy.

Unit test không chứng minh mô hình nhìn đúng cảnh; tầng 2 và 3 mới trả lời câu hỏi đó.

### 10.2. Kết quả chính

| Hạng mục | Kết quả | Dữ liệu |
|---|---|---|
| Recall cảnh báo HIGH đầu–cuối (vật thuộc lớp cảnh báo, ≤ 1,5 m) | 0,59 [0,52; 0,64] | NYU Depth V2 labeled, 328 vật gần |
| Precision cảnh báo HIGH | 0,79 [0,74; 0,84] | NYU Depth V2 labeled |
| Recall tính cả vật ngoài lớp COCO | 0,40 [0,35; 0,45] | 599 vật gần |
| Độ trễ: vật xuất hiện → nghe tiếng cảnh báo | 404 ms [364; 422], p95 461 ms | Ứng dụng thật, 30 lượt |
| Guardrail: chặn đúng câu cần từ chối | 38/40 = 0,95 [0,83; 0,99] | Bộ câu hỏi giữ riêng |
| VQA ảnh xấu (tối, rung, ngược sáng, nghiêng) mô tả được | 15/20 (trước khi chuẩn hóa câu hỏi: 6/20) | 12/2026 |
| Công suất / thời lượng pin | ≈ 18 W; ≈ 2,6 giờ | Đo sơ bộ 10,4 phút |

Khoảng trong ngoặc vuông là khoảng tin cậy 95% (bootstrap theo ảnh hoặc Wilson). "Recall đầu–cuối" tính trên mọi vật gần thật sự có trong ảnh, kể cả vật YOLO không phát hiện được; con số cao hơn 0,74 chỉ đúng khi tính trên những vật YOLO đã thấy (recall có điều kiện). Chi tiết phương pháp và mọi số liệu: [evaluation/BAO_CAO_TONG_HOP_KET_QUA.md](evaluation/BAO_CAO_TONG_HOP_KET_QUA.md) và [evaluation/REAL_DATA_EVALUATION.md](evaluation/REAL_DATA_EVALUATION.md).

### 10.3. Những đánh giá còn thiếu

Thử nghiệm với người khiếm thị thật chưa được thực hiện; giao thức, phiếu đồng ý và phiếu SUS/NASA-TLX đã chuẩn bị trong `docs/thu_nghiem_nguoi_dung/`. Phép đo năng lượng mới là sơ bộ (chưa có lượt nền khi không chạy ứng dụng). Việc chấm câu trả lời VQA mới có một người chấm; công cụ cho người chấm thứ hai và hệ số kappa đã có (`evaluation/benchmarks/cham_doc_lap.py`).

## 11. Giới hạn hiện tại và hướng phát triển

### 11.1. Giới hạn

- **Bỏ sót vật cản.** Khoảng 41% vật gần thuộc lớp cảnh báo vẫn bị bỏ sót đầu–cuối, phần lớn do YOLO không phát hiện được hoặc ước lượng mét lệch. Vật ngoài lớp COCO chỉ được bù một phần bằng cảnh báo "vật cản" chung.
- **Khoảng cách là ước lượng.** Sai số trung vị khoảng 0,2 m sau hiệu chỉnh, có ca lệch hơn 0,7 m; `metric_scale` phải hiệu chỉnh cho từng camera.
- **Khoảng trống khi dữ liệu gián đoạn.** Trong tối đa 3 giây đầu khi độ sâu hoặc phát hiện gián đoạn, hệ thống không phát cảnh báo nào trước khi thông báo sự cố.
- **Tracker đơn giản.** Ghép IoU có thể đổi ID khi vật bị che hoặc chuyển động nhanh, ảnh hưởng chống lặp và phát hiện vật lao tới.
- **VQA có thể sai** về vị trí trái/phải và chi tiết; guardrail dựa trên quy tắc nên không bảo đảm bắt mọi cách diễn đạt.
- **Nhận dạng giọng nói** có thể nghe sai giọng địa phương hoặc trong phòng ồn; chỉ hỗ trợ tiếng Việt.
- **OCR** chưa phân tích bố cục nhiều cột hay bảng.
- **Phần cứng mang theo** nặng khoảng 1,6 kg (MacBook + iPhone) và chạy khoảng 2,6 giờ mỗi lần sạc.

### 11.2. Hướng phát triển

1. Thực hiện thử nghiệm với người dùng khiếm thị theo giao thức đã chuẩn bị, trong khu vực được kiểm soát.
2. Huấn luyện thêm bộ phát hiện cho các vật cản trong nhà ngoài COCO (cửa, tủ, quầy, cột, bậc thang) để giảm bỏ sót.
3. Thay tracker bằng ByteTrack đầy đủ có bộ lọc Kalman.
4. Chuyển các mô hình sang Core ML để dùng Neural Engine, giảm công suất và tăng thời lượng pin.
5. Chuyển toàn bộ ứng dụng sang iPhone, bỏ máy tính trong ba lô.

## 12. Nhìn lại ý tưởng thiết kế của đề tài

Điểm em muốn thể hiện là cách phối hợp nhiều mô hình để giải quyết các nhu cầu khác nhau của người dùng. Phát hiện trả lời "có vật gì"; độ sâu trả lời "cách bao xa"; hành lang và FSM biến chúng thành "có cần cảnh báo không"; OCR, VQA và nhận diện tiền hỗ trợ khi người dùng chủ động tìm hiểu; âm thanh đưa kết quả đến người dùng theo thứ tự ưu tiên.

Giá trị của thiết kế nằm cả ở phần mô hình lẫn cách quản lý dữ liệu và thời gian. Một nhận diện đúng nhưng đến muộn, một độ sâu hiểu sai đơn vị, một cảnh báo bị chìm trong lời đọc, hay một sự im lặng do lỗi bị hiểu là an toàn, đều làm hệ thống mất giá trị. Vì vậy bộ đệm drop-oldest, thời điểm chụp, kiểm tra độ mới, giám sát sức khoẻ, clip cảnh báo dựng sẵn và tiếng bíp song song là các phần thiết yếu của giải pháp, không phải chi tiết phụ.

Nhiều quyết định trong phiên bản hiện tại đến từ việc đo trên dữ liệu thật rồi sửa: chuyển độ sâu tương đối sang metric khi thấy chỉ 16% vật gần được cảnh báo, đổi YOLOv8n sang YOLOv8s khi thấy bỏ sót ghế và bàn, chuẩn hóa câu hỏi nói khi thấy mô hình trả lời "Không xác định" ở 9/14 ảnh. Hệ thống vẫn là bản mẫu nghiên cứu; trình bày rõ phần đã làm, phần đã đo và phần chưa xác minh giúp đề tài có cơ sở để tiếp tục mà không phóng đại khả năng hiện có.

## 13. Nguồn đối chiếu và gợi ý đọc tiếp

Để kiểm tra hành vi chương trình, nên đọc [`app.py`](app.py), [`SystemCoordinator`](src/runtime/system_coordinator.py), các adapter trong [`src/`](src/), ba tệp [`configs/`](configs/) và [`tests/`](tests/). Các nguồn chính thức về mô hình và thư viện được dẫn ở mục 3 và 4; chúng giải thích khả năng chung của mô hình, không chứng minh độ chính xác hay độ trễ của chính ứng dụng này. Các kết luận về dự án dựa trên mã nguồn, kết quả kiểm thử và báo cáo đánh giá có ghi rõ điều kiện đo.
