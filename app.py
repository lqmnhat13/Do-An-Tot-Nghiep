#!/usr/bin/env python3
"""
Entry point chính của Hệ Thống AI Đa Phương Thức Hỗ Trợ Người Khiếm Thị.
Khởi tạo các thành phần theo đúng kế hoạch kiến trúc và chạy ứng dụng.
"""

import argparse
import os
import shutil
import sys
import threading
import time
import yaml

from src.camera.camera_manager import CameraManager
from src.detection.class_filter import ClassFilter
from src.detection.yolo_detector import YoloDetector
from src.tracking.byte_tracker import ByteTrackerAdapter
from src.depth.factory import build_depth_estimator, build_roi_extractor
from src.fusion.walking_corridor import WalkingCorridor
from src.fusion.generic_obstacle import build_generic_obstacle_detector
from src.fusion.spatial_zones import SpatialZones
from src.fusion.synchronizer import Synchronizer
from src.fusion.risk_fsm import RiskFSM, GENERIC_OBSTACLE_NAME
from src.fusion.alert_aggregator import AlertAggregator
from src.audio.tts_engine import TTSEngine
from src.audio.audio_coordinator import AudioCoordinator
from src.ocr.ocr_service import OCRService
from src.currency.banknote_detector import BanknoteDetector
from src.currency.currency_service import CurrencyService
from src.ocr.image_quality import ImageQualityChecker
from src.vqa.vqa_service import VQAService
from src.runtime.system_coordinator import (
    AUTO_RETURN_TEXT, BUSY_TEXT, LISTEN_INTERRUPTED_TEXT, MODE_ANNOUNCEMENTS, MODE_ANNOUNCEMENTS_EARCON,
    MODE_ANNOUNCEMENTS_HIGH_ON, STOPPING_TEXT, SystemCoordinator)
from src.speech.factory import build_speech_components
from src.ui.hud_renderer import HUDRenderer
from src.ui.app_runner import AppRunner

def load_yaml(path: str) -> dict:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def build_ocr_service(model_cfg: dict, device: str) -> OCRService:
    ocr_cfg = model_cfg.get("ocr", {})
    return OCRService(
        languages=ocr_cfg.get("languages", ["vi", "en"]),
        engine=ocr_cfg.get("engine", "easyocr"),
        use_gpu=(device == "mps"),
        min_confidence=float(ocr_cfg.get("min_confidence", 0.35)),
        read_timeout_sec=float(ocr_cfg.get("read_timeout_sec", 3.0)),
        quality_checker=ImageQualityChecker(
            blur_threshold=float(ocr_cfg.get("blur_laplacian_threshold", 50.0)),
            min_brightness=float(ocr_cfg.get("min_brightness", 40.0)),
            max_brightness=float(ocr_cfg.get("max_brightness", 235.0)),
        ),
    )

def main():
    parser = argparse.ArgumentParser(description="Hệ thống AI đa phương thức hỗ trợ người khiếm thị")
    parser.add_argument("--source", type=str, default=None, help="Nguồn camera: 0 (webcam), đường dẫn tệp video, hoặc 'dummy'")
    parser.add_argument("--weights", type=str, default=None, help="Đường dẫn trọng số YOLO (mặc định: detection.weights_path trong model_config.yaml)")
    parser.add_argument("--device", type=str, default=None, help="Thiết bị tính toán: 'mps' hoặc 'cpu'")
    parser.add_argument("--no-gui", action="store_true", help="Chạy ở chế độ không mở cửa sổ giao diện")
    parser.add_argument("--duration", type=float, default=None, help="Thời lượng chạy tối đa (giây)")
    args = parser.parse_args()

    # Nạp cấu hình từ configs/
    app_cfg = load_yaml("configs/app_config.yaml")
    model_cfg = load_yaml("configs/model_config.yaml")
    fusion_cfg = load_yaml("configs/fusion_rules.yaml")

    cam_source = args.source if args.source is not None else app_cfg.get("camera", {}).get("source", 0)
    device = args.device if args.device is not None else app_cfg.get("app", {}).get("device", "mps")
    weights_path = args.weights if args.weights is not None else model_cfg.get("detection", {}).get("weights_path", "models/weights/yolov8n.pt")

    print("=" * 60)
    print("KHỞI ĐỘNG HỆ THỐNG AI ĐA PHƯƠNG THỨC HỖ TRỢ NGƯỜI KHIẾM THỊ")
    print(f"- Nguồn camera: {cam_source}")
    print(f"- Thiết bị tính toán: {device}")
    print(f"- YOLO weights: {weights_path}")
    print(f"- Giao diện GUI: {'Tắt (--no-gui)' if args.no_gui else 'Bật'}")
    print("=" * 60)

    # 1. Camera Manager
    camera = CameraManager(
        source=cam_source,
        width=app_cfg.get("camera", {}).get("width", 640),
        height=app_cfg.get("camera", {}).get("height", 480),
        target_fps=app_cfg.get("camera", {}).get("fps", 30.0),
        reconnect_delay_sec=float(app_cfg.get("camera", {}).get("reconnect_delay_sec", 2.0)),
        max_reconnect_attempts=int(app_cfg.get("camera", {}).get("max_reconnect_attempts", 5)),
        capture_width=app_cfg.get("camera", {}).get("capture_width"),
        capture_height=app_cfg.get("camera", {}).get("capture_height"),
        read_fail_tolerance_sec=float(app_cfg.get("camera", {}).get("read_fail_tolerance_sec", 1.0))
    )
    # Mở camera ngay, song song với nạp model (iPhone Continuity Camera mất ~2 s để mở).
    # SystemCoordinator.start() gọi lại start() thì không làm gì.
    camera.start()

    # 2. Detection & Tracking
    class_filter = ClassFilter(
        enabled_classes=model_cfg.get("detection", {}).get("enabled_classes"),
        alert_classes=model_cfg.get("detection", {}).get("alert_classes"),
        custom_vi_names=fusion_cfg.get("labels_vi")
    )
    detector = YoloDetector(
        weights_path=weights_path,
        class_filter=class_filter,
        confidence_threshold=model_cfg.get("detection", {}).get("confidence_threshold", 0.45),
        device=device
    )
    tracker = ByteTrackerAdapter(iou_threshold=0.3)

    # 3. Depth Estimation & ROI
    depth_estimator = build_depth_estimator(model_cfg, device)
    roi_extractor = build_roi_extractor(model_cfg, fusion_cfg)

    # 4. Synchronizer & Fusion
    walking_corridor = WalkingCorridor(**fusion_cfg.get("walking_corridor", {}))
    spatial_cfg = fusion_cfg.get("spatial", {})
    spatial_zones = SpatialZones(
        left_ratio=spatial_cfg.get("left_ratio", 0.35),
        center_ratio=spatial_cfg.get("center_ratio", 0.30),
        right_ratio=spatial_cfg.get("right_ratio", 0.35)
    )
    sync_cfg = fusion_cfg.get("synchronizer", {})
    max_pair_skew_ms = float(sync_cfg.get("max_pair_skew_ms", 600.0))
    max_detection_age_ms = float(sync_cfg.get("max_detection_age_ms", 1000.0))
    max_depth_age_ms = float(sync_cfg.get("max_depth_age_ms", 1200.0))
    max_alert_age_ms = float(sync_cfg.get("max_alert_age_ms", 1500.0))

    synchronizer = Synchronizer(
        max_pair_skew_ms=max_pair_skew_ms,
        max_detection_age_ms=max_detection_age_ms,
        max_depth_age_ms=max_depth_age_ms,
        max_alert_age_ms=max_alert_age_ms
    )
    fsm_cfg = fusion_cfg.get("risk_fsm", {})
    risk_fsm = RiskFSM(
        class_filter=class_filter,
        spatial_zones=spatial_zones,
        walking_corridor=walking_corridor,
        roi_extractor=roi_extractor,
        depth_threshold_high=float(fsm_cfg.get("depth_threshold_high", 0.75)),
        depth_threshold_medium=float(fsm_cfg.get("depth_threshold_medium", 0.45)),
        depth_threshold_low=float(fsm_cfg.get("depth_threshold_low", 0.25)),
        confirmations_to_escalate=int(fsm_cfg.get("confirmations_to_escalate", 1)),
        confirmations_to_deescalate=int(fsm_cfg.get("confirmations_to_deescalate", 3)),
        instant_high_risk_in_center=bool(fsm_cfg.get("instant_high_risk_in_center", True)),
        cooldown_sec=float(fsm_cfg.get("track_alert_cooldown_sec", 4.0)),
        allow_escalation_override=bool(fsm_cfg.get("allow_escalation_override", True)),
        generic_obstacle_detector=build_generic_obstacle_detector(fusion_cfg, walking_corridor),
        approach_ttc_sec=float(fsm_cfg.get("approach_ttc_sec", 0.0)),
        named_min_confidence=float(fsm_cfg.get("named_min_confidence", 0.0))
    )
    agg_cfg = fusion_cfg.get("alert_aggregator", {})
    alert_aggregator = AlertAggregator(
        risk_fsm=risk_fsm,
        alert_lifetime_sec=float(agg_cfg.get("alert_lifetime_sec", fsm_cfg.get("alert_lifetime_sec", 3.0))),
        global_alert_interval_sec=float(agg_cfg.get("global_alert_interval_sec", 3.5)),
        max_detection_age_ms=max_detection_age_ms,
        max_depth_age_ms=max_depth_age_ms,
        max_alert_age_ms=max_alert_age_ms,
        revoke_grace_sec=float(agg_cfg.get("revoke_grace_sec", 0.4)),
        new_object_min_gap_sec=float(agg_cfg.get("new_object_min_gap_sec", 0.0))
    )

    # 5. Audio Coordinator
    audio_cfg = app_cfg.get("audio", {})
    tts_engine = TTSEngine(
        voice=audio_cfg.get("voice", "Linh"),
        speech_rate_wpm=audio_cfg.get("speech_rate_wpm", 240),
        clip_dir=audio_cfg.get("alert_clip_dir", "assets/audio/tts_cache")
    )
    audio_coordinator = AudioCoordinator(tts_engine=tts_engine)
    # Dựng sẵn clip cho mọi câu cảnh báo (chạy nền; lần sau dùng lại từ đĩa). Câu chưa có clip
    # vẫn được đọc bằng `say`, chỉ chậm hơn ~0,8 s.
    if shutil.which("say"):
        tts_engine.warm_up()
        alert_names = [class_filter.get_vietnamese_name(c) for c in sorted(class_filter.alert_classes)]
        alert_names.append(GENERIC_OBSTACLE_NAME)
        clip_texts = (list(MODE_ANNOUNCEMENTS.values()) + list(MODE_ANNOUNCEMENTS_HIGH_ON.values())
                      + list(MODE_ANNOUNCEMENTS_EARCON.values())
                      + [BUSY_TEXT, STOPPING_TEXT, LISTEN_INTERRUPTED_TEXT, AUTO_RETURN_TEXT]
                      + CurrencyService.spoken_texts()
                      + AlertAggregator.alert_texts(alert_names))
        threading.Thread(target=tts_engine.prerender, args=(clip_texts,),
                         name="AlertClipPrerender", daemon=True).start()

    # 6. On-Demand OCR & VQA
    ocr_service = build_ocr_service(model_cfg, device)
    ocr_service.warm_up()  # Vision: khởi động tiến trình phụ và gọi thử ở nền
    vqa_cfg = model_cfg.get("vqa", {})
    vqa_service = VQAService(
        device=device,
        use_vlm=vqa_cfg.get("use_vlm", True),
        backend_name=vqa_cfg.get("backend", "legacy_caption"),
        caption_model_name=vqa_cfg.get("caption_model_name", "Salesforce/blip-image-captioning-base"),
        translation_model_name=vqa_cfg.get("translation_model_name", "Helsinki-NLP/opus-mt-en-vi"),
        lazy_load=True,
        mlx_vlm_config=vqa_cfg.get("mlx_vlm", {})
    )

    # Phím M: YOLO nhận diện tờ tiền, nạp và chạy thử ở nền (lần đầu trên MPS ~2,5 s).
    currency_cfg = model_cfg.get("currency", {}) or {}
    currency_service = CurrencyService(BanknoteDetector(
        weights_path=currency_cfg.get("weights_path", "models/weights/vnd_yolo11s.pt"),
        device=currency_cfg.get("device", device),
        confidence_threshold=float(currency_cfg.get("confidence_threshold", 0.5)),
        iou_threshold=float(currency_cfg.get("iou_threshold", 0.45)),
        input_size=int(currency_cfg.get("input_size", 640))),
        min_agree=int(currency_cfg.get("min_agree_frames", 2)))
    # Chạy thử muộn để không tranh GPU với detection/depth lúc vừa khởi động.
    currency_service.warm_up(delay_sec=float(currency_cfg.get("warm_up_delay_sec", 8.0)))

    # Hỏi VQA bằng giọng nói: PhoWhisper chỉ nạp ở lần bấm Q đầu tiên (lazy).
    voice_recorder, transcriber = build_speech_components(model_cfg, device)

    # 7. System Coordinator
    safety_cfg = app_cfg.get("safety", {}) or {}
    coordinator = SystemCoordinator(
        camera_manager=camera,
        detector=detector,
        tracker=tracker,
        depth_estimator=depth_estimator,
        synchronizer=synchronizer,
        risk_fsm=risk_fsm,
        alert_aggregator=alert_aggregator,
        audio_coordinator=audio_coordinator,
        ocr_service=ocr_service,
        vqa_service=vqa_service,
        watchdog_timeout_sec=float(app_cfg.get("runtime", {}).get("watchdog_timeout_sec", 3.0)),
        warning_data_timeout_sec=float(app_cfg.get("runtime", {}).get("warning_data_timeout_sec", 0.0)) or None,
        dark_frame_luma=float(app_cfg.get("runtime", {}).get("dark_frame_luma", 0.0)),
        voice_recorder=voice_recorder,
        transcriber=transcriber,
        currency_service=currency_service,
        # Cảnh báo HIGH ở OCR/VQA/tiền: earcon (mặc định) | speech | off. Khoá cũ
        # high_alerts_in_on_demand (true -> speech, false -> off) vẫn được đọc nếu còn.
        on_demand_high_alert=safety_cfg.get("on_demand_high_alert") or (
            "speech" if safety_cfg.get("high_alerts_in_on_demand") else
            "off" if safety_cfg.get("high_alerts_in_on_demand") is False else "earcon"),
        auto_return_warning_sec=float(safety_cfg.get("auto_return_warning_sec", 8.0) or 0.0),
        reading_mode_ignored_alerts=[
            GENERIC_OBSTACLE_NAME if c == "generic" else class_filter.get_vietnamese_name(c)
            for c in safety_cfg.get("reading_mode_ignore_classes", [])]
    )

    # 8. App Runner
    preview_w = app_cfg.get("runtime", {}).get("preview_width", 800)
    preview_h = app_cfg.get("runtime", {}).get("preview_height", 600)
    hud_renderer = HUDRenderer(
        target_width=preview_w,
        target_height=preview_h,
        config=app_cfg.get("ui", {}),
        walking_corridor=walking_corridor
    )

    runner = AppRunner(
        coordinator=coordinator,
        hud_renderer=hud_renderer,
        enable_gui=(not args.no_gui),
        duration_sec=args.duration
    )

    # Nạp sẵn VQA (MLX ~5,4 s, ~3,1 GB) trước khi báo "sẵn sàng": để tới lần bấm Q đầu thì việc nạp
    # chiếm GPU và khâu cảnh báo vật cản mù 0,8-3,6 s (đo app thật). Gọi tuần tự ở đây, sau khi
    # mọi model khác đã nạp: import mlx_vlm song song với nạp Depth Anything làm nạp độ sâu hỏng.
    if vqa_cfg.get("preload", True):
        t_load = time.monotonic()
        ok = vqa_service.warm_up()
        print(f"[App] Nạp sẵn VQA {'xong' if ok else 'không thành công'} sau {time.monotonic() - t_load:.1f} s.")

    runner.run()

if __name__ == "__main__":
    main()
