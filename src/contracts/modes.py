"""Tên chế độ dùng chung giữa runtime và HUD."""

# Chế độ theo yêu cầu (detection/depth/risk vẫn chạy). Cảnh báo HIGH ở các chế độ này theo
# safety.on_demand_high_alert: earcon (mặc định, tiếng bíp song song) | speech | off.
ON_DEMAND_MODES = ("OCR", "VQA", "MONEY")
