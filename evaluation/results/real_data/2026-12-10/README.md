# Lượt 2026-12-10: nạp sẵn mô hình theo yêu cầu (VQA, PhoWhisper, tiền) lúc khởi động

| Tệp | Nội dung |
|---|---|
| `nap_san_mo_hinh.json` | Độ trễ lần dùng đầu (đo riêng từng mô hình và trên app thật), thời gian khởi động, khoảng hở dữ liệu cảnh báo, khi nạp ở lần bấm đầu và khi nạp sẵn |

Đo bằng script tạm (không lưu trong repo): app thật chạy `--source <video tổng hợp> --no-gui`, giọng đọc
được ghi log thay vì phát loa, phím được bấm bằng `SystemCoordinator.trigger_*`. Phím Q bằng giọng nói cần micro
nên PhoWhisper chỉ được đo riêng.
