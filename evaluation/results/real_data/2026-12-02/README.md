# Kết quả ngày 2026-12-02: độ trễ đầu–cuối với camera thật, TTS thật; năng lượng

Trả lời phản biện ý A7 ("độ trễ đầu–cuối chưa được đo (TTS mô phỏng) … nêu cấu hình phần cứng đích và tính
khả thi về năng lượng/trọng lượng"). Báo cáo tổng hợp để chỉnh khoá luận:
[../../../BAO_CAO_TONG_HOP_KET_QUA.md](../../../BAO_CAO_TONG_HOP_KET_QUA.md) (mục "Lượt 2026-12-02").

Máy: MacBook Pro 13 inch M1 (MacBookPro17,1), 16 GB, macOS 27, env conda `ai-macbook`; loa và micro trong của
MacBook, âm lượng 51 %. Camera: iPhone 15 Plus qua Continuity Camera (camera index 1, 1280×720, 30 fps) và
camera FaceTime HD 720p trong máy (index 0). Mã: nhánh `main` sau fdd0ee4 + commit chứa thư mục này (app không
đổi; chỉ thêm/sửa script đo).

| File | Nội dung | Lệnh |
|---|---|---|
| `do_tre_dau_cuoi_iphone.json` | **Độ trễ đầu–cuối, 30 lượt, app thật**: ảnh người hiện trên màn hình MacBook → iPhone → app (YOLOv8s, Depth Anything, FSM, hàng đợi âm thanh) → loa → micro. Tách chặng | `scripts/do_tre_dau_cuoi_that.py dau-cuoi --cam 1 --lan 30` |
| `do_tre_dau_cuoi_iphone_su_kien.jsonl` | Nhật ký mốc trong app (mỗi khung camera: lưới sáng 8×8; mỗi lần FSM chạy; mỗi lệnh phát; mốc DAC) | (tự ghi) |
| `do_tre_dau_cuoi_iphone_su_kien.jsonl.stdout.txt` | Log của app trong lượt đo | |
| `do_tre_loa_tts.json` | Lệnh phát → nghe thấy với TTSEngine thật: clip dựng sẵn / `say` / tiếng bíp, mỗi loại 15 lượt | `... loa --lan 15` |
| `kiem_dinh_micro.json` | Kiểm định mốc micro so với mốc DAC phần cứng (15 tiếng bíp) | `scripts/do_tre_am_thanh.py --tu-kiem 15` |
| `do_tre_camera_iphone.json` | Màn hình → camera iPhone (nháy đen/trắng), 30 lượt | `... camera --cam 1` |
| `do_tre_camera_facetime_tat_den.json` | Màn hình → camera FaceTime, tắt đèn phòng, ánh màn hình hắt lên mặt người ngồi trước máy, 30 lượt (bắt được 25) | `... camera --cam 0 --buoc-sang-toi-thieu 4` |
| `do_tre_camera_facetime_den_bat_KHONG_DUNG.json` | Lần thử camera FaceTime khi **đèn bật**: bước sáng chỉ 0–8 mức, bắt được 12/30, có lượt 5 ms vô lý. **Không dùng số này** | |
| `nang_luong_so_bo.json` | **Năng lượng sơ bộ**: hai lượt ngắn khi app chạy ở chế độ Cảnh báo, rút sạc, màn hình sáng (FaceTime 5,5 phút, 18,6 W; iPhone 4,9 phút, 17,9 W). Công suất cả máy từ cảm biến pin mỗi 10 s, dung lượng pin, khối lượng. Dựng lại từ log chữ của `do_nang_luong.py` vì hai lượt đều bị dừng sớm (script chỉ ghi JSON ở cuối). **Chưa có lượt nền** (app tắt) | `scripts/do_nang_luong.py --chu-ky 10 --nhan app` |
| `hinh/05_do_tre_dau_cuoi.png` | Biểu đồ độ trễ cho báo cáo (chưa có hình năng lượng vì chưa có lượt nền) | `evaluation/benchmarks/ve_bieu_do_ket_qua.py` |

## Cách bố trí đo đầu–cuối

1. iPhone đặt cách màn hình MacBook ~15–20 cm, nằm ngang, màn hình phủ kín khung hình (lần đầu đặt xa ~40 cm thì
   iPhone thấy cả bàn phím và màn hình rời; app cảnh báo đúng "máy tính xách tay", "ti vi", "vật cản" ngay cả khi
   đang hiện nền, làm hỏng lượt đo; đã dời lại gần).
2. Màn hình hiện **ảnh hành lang trống** 6–9 s (app không cảnh báo: độ gần 0,2), rồi **ảnh người** 3 s (app ra
   HIGH "người", độ gần 0,79–0,84). Không dùng màn hình đen làm nền: mô hình độ sâu coi khung tối là vật cản rất
   gần (đã thử: "vật cản phía trước" liên tục).
3. Mốc thời gian dùng chung đồng hồ `time.monotonic()` của macOS (mach_absolute_time; PortAudio dùng cùng đồng
   hồ, đo lệch < 0,01 ms):
   - **hiện ảnh**: lệnh vẽ của OpenCV trả về (màn hình còn cần ≤ 1 khung quét 60 Hz);
   - **camera nhận khung**: khung đầu tiên lưới sáng 8×8 đổi quá nửa bước;
   - **FSM ra HIGH**: lần đầu FSM có "người" ở mức HIGH trên khung chụp sau khi ảnh hiện;
   - **lệnh phát**: app gọi `play_sound("alert_high.wav")` (tiếng chuông), ~150 ms sau gọi `speak("người phía trước")`;
   - **DAC**: mốc phần cứng của mẫu đầu tiên ra bộ chuyển đổi số–tương tự của loa (PortAudio);
   - **nghe thấy**: lọc khớp (tương quan chéo chuẩn hoá) bản thu micro với đúng tệp âm thanh app đã phát, cộng
     khoảng lặng đầu tệp. NCC chuông 0,81–0,93, lời ≥ 0,57.
4. Loại lượt có lệnh phát trong 4 s trước khi hiện ảnh (khoảng cách tối thiểu giữa hai cảnh báo 3,5 s có thể
   hoãn cảnh báo của lượt đó), và lượt mà lệnh đầu tiên không do ảnh người gây ra. Lượt chính thức: 0 lượt bị loại.

## Hai lỗi của công cụ cũ đã sửa trong lượt này

- `scripts/do_tre_am_thanh.py`: mốc micro lấy giờ lúc callback chạy trừ `stream.latency` (độ trễ **danh nghĩa**
  ~228 ms) trong khi callback chạy sau ADC thật ~14 ms, nên mốc sớm ~210 ms. Bản tự kiểm cũ vẫn "đạt" vì lỗi này
  tình cờ bù với thời gian mở stream mới của `sd.play` (~200 ms). Câu "đã tự kiểm định thời gian (lệch ≈ 10–20 ms)"
  trong `docs/phan_bien/PHAN_HOI_PHAN_BIEN.md` là sai, đã sửa. Nay dùng mốc ADC/DAC phần cứng.
- Phần đo chính của `do_tre_am_thanh.py` dùng nền đen (gây cảnh báo "vật cản" giả) và ngưỡng RMS (ở phòng có
  quạt/điều hoà bỏ lỡ 6/15 clip lời, có lượt bắt nhầm âm tiết sau, lệch ~500 ms). Thay bằng `do_tre_dau_cuoi_that.py`.
