"""Unit tests for src.ai_vision."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src import ai_vision as av


class TestClassicalDetectors:
    def test_haar_face_and_eye_detectors_return_box_lists(self) -> None:
        blank = np.full((120, 120, 3), 128, dtype=np.uint8)
        faces = av.detect_faces_haar(blank)
        eyes = av.detect_eyes_haar(blank)
        assert isinstance(faces, list)
        assert isinstance(eyes, list)
        for box in faces + eyes:
            assert len(box) == 4
            assert all(isinstance(v, int) for v in box)

    def test_detect_people_hog_small_and_normal_frames(self) -> None:
        too_small = np.zeros((100, 50, 3), dtype=np.uint8)
        boxes_s, weights_s = av.detect_people_hog(too_small)
        assert boxes_s == [] and weights_s == []

        frame = np.full((160, 128, 3), 100, dtype=np.uint8)
        boxes, weights = av.detect_people_hog(frame)
        assert isinstance(boxes, list)
        assert isinstance(weights, list)


class TestNMSLetterboxAndDNN:
    def test_apply_nms(self) -> None:
        boxes = [
            [10, 10, 50, 50],
            [12, 12, 50, 50],   # high overlap with box 0, lower score
            [200, 200, 40, 40], # disjoint box
            [300, 300, 30, 30], # below score_threshold
        ]
        scores = [0.92, 0.75, 0.85, 0.20]

        kept = av.apply_nms(boxes, scores, score_threshold=0.5, nms_threshold=0.4)
        assert set(kept) == {0, 2}
        assert av.apply_nms([], []) == []

    def test_letterbox_image(self) -> None:
        wide = np.full((200, 400, 3), 255, dtype=np.uint8)
        padded, ratio, (pad_w, pad_h) = av.letterbox_image(wide, target_size=(640, 640))

        assert padded.shape == (640, 640, 3)
        assert ratio == pytest.approx(640.0 / 400.0)
        assert pad_w == 0
        assert pad_h == 160
        # Top padding border should match default gray (114, 114, 114)
        assert np.array_equal(padded[0, 0], np.array([114, 114, 114], dtype=np.uint8))
        # Center region should hold the white image content
        assert np.array_equal(padded[320, 320], np.array([255, 255, 255], dtype=np.uint8))

    def test_dnn_detector_missing_weight_and_offline_runtime(self, tmp_path: Path) -> None:
        missing = tmp_path / "nonexistent_yolo.onnx"
        with pytest.raises(FileNotFoundError):
            av.DNNDetector(model_path=str(missing))

        detector = av.DNNDetector(model_path=None)
        assert detector.net is None
        sample = np.zeros((120, 160, 3), dtype=np.uint8)
        with pytest.raises(RuntimeError):
            detector.predict(sample)

    def test_dnn_preprocess_and_postprocess_yolo(self) -> None:
        detector = av.DNNDetector(model_path=None)
        img = np.zeros((320, 640, 3), dtype=np.uint8)
        blob, ratio, pad = detector.preprocess(img, input_size=(640, 640))

        assert blob.shape == (1, 3, 640, 640)
        assert blob.dtype == np.float32
        assert ratio == pytest.approx(1.0)
        assert pad == (0, 160)

        # Synthetic YOLOv8 tensor (1, 4 + 2, 10): 2 overlapping detections for class 1 + 1 low conf
        # Coordinates in 640x640 letterbox space: center (320, 320) -> (320, 160) in original 640x320
        yolov8_out = np.zeros((1, 6, 10), dtype=np.float32)
        yolov8_out[0, :, 0] = [320.0, 320.0, 100.0, 80.0, 0.10, 0.90]
        yolov8_out[0, :, 1] = [324.0, 322.0, 100.0, 80.0, 0.10, 0.70]
        yolov8_out[0, :, 2] = [100.0, 200.0, 40.0, 40.0, 0.05, 0.08]

        dets_v8 = detector.postprocess_yolo(
            yolov8_out,
            orig_shape=img.shape[:2],
            ratio=ratio,
            pad=pad,
            conf_thresh=0.5,
            nms_thresh=0.45,
        )
        assert len(dets_v8) == 1
        assert dets_v8[0]["class_id"] == 1
        assert dets_v8[0]["confidence"] == pytest.approx(0.90, abs=1e-4)
        bx, by, bw, bh = dets_v8[0]["box"]
        assert (bx, by, bw, bh) == (270, 120, 100, 80)

        # Synthetic YOLOv5 tensor (1, 10, 5 + 2)
        yolov5_out = np.zeros((1, 10, 7), dtype=np.float32)
        yolov5_out[0, 0] = [100.0, 260.0, 60.0, 60.0, 0.95, 0.90, 0.05]
        yolov5_out[0, 1] = [500.0, 300.0, 50.0, 50.0, 0.10, 0.80, 0.10]
        yolov5_out[0, 2] = [320.0, 320.0, 40.0, 40.0, 0.80, 0.10, 0.85]
        dets_v5 = detector.postprocess_yolo(
            yolov5_out,
            orig_shape=img.shape[:2],
            ratio=ratio,
            pad=pad,
            conf_thresh=0.5,
            nms_thresh=0.45,
        )
        assert len(dets_v5) == 2
        assert {d["class_id"] for d in dets_v5} == {0, 1}
