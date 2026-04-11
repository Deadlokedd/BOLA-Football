"""Pose-estimation wrapper around MMPose."""

from __future__ import annotations

import contextlib
import io
import logging
import types
import warnings
from functools import partial
from pathlib import Path

import numpy as np
import torch
from mmengine.config.utils import MODULE2PACKAGE
from mmengine.utils import get_installed_path
from mmpose.apis import MMPoseInferencer
from mmpose.apis.inferencers.pose3d_inferencer import (
    convert_keypoint_definition,
    extract_pose_sequence,
)
from mmpose.apis.inferencers.utils.default_det_models import default_det_models

from ..domain import settings
from .pose_backend import PoseResult

log = logging.getLogger(__name__)
_USE_DEFAULT_DETECTOR_SETTING = object()


class MMPoseBackend:
    """Pose backend implemented on top of the patched MMPose inferencer."""

    CAUSAL = True

    def __init__(self) -> None:
        self._inferencer = self._build_inferencer()
        self._apply_detector_runtime_settings()
        self._patch_inferencer()
        self._enable_half_precision_if_available()

    def process_frame(
        self,
        frame: np.ndarray,
    ) -> PoseResult | None:
        """Run MMPose on a single frame and return aligned 2D and 3D results."""
        inferencer = self._inferencer.inferencer
        inferencer._buffer["keypoints_2d_133_list"] = []

        result_generator = self._inferencer(
            frame,
            **self._build_inference_call_kwargs(),
        )
        try:
            results = next(result_generator)
        except StopIteration:
            return None

        predictions = results.get("predictions")
        if not predictions:
            return None

        sample = predictions[0]
        keypoints_2d_list = inferencer._buffer.get("keypoints_2d_133_list", [])
        keypoints_2d = (
            np.concatenate(keypoints_2d_list, axis=0) if keypoints_2d_list else None
        )

        pose2d_last = inferencer._buffer.get("pose_est_results_list", [[]])[-1]
        if not pose2d_last or keypoints_2d is None:
            log.warning("Pose estimator did not return aligned 2D metadata for this frame.")
            return None

        keypoint_scores_2d = np.concatenate(
            [sample_2d.pred_instances.keypoint_scores for sample_2d in pose2d_last],
            axis=0,
        )
        bboxes = np.concatenate(
            [sample_2d.pred_instances.bboxes for sample_2d in pose2d_last],
            axis=0,
        )
        bbox_scores = np.concatenate(
            [sample_2d.pred_instances.bbox_scores for sample_2d in pose2d_last],
            axis=0,
        )

        keypoints_3d = sample.pred_instances.keypoints
        keypoint_scores_3d = sample.pred_instances.keypoint_scores
        instance_counts = {
            "keypoints_3d": int(keypoints_3d.shape[0]),
            "keypoint_scores_3d": int(keypoint_scores_3d.shape[0]),
            "keypoints_2d": int(keypoints_2d.shape[0]),
            "keypoint_scores_2d": int(keypoint_scores_2d.shape[0]),
            "bboxes": int(bboxes.shape[0]),
            "bbox_scores": int(bbox_scores.shape[0]),
        }
        if not instance_counts or min(instance_counts.values()) == 0:
            return None

        if len(set(instance_counts.values())) != 1:
            raise RuntimeError(
                "Pose output alignment mismatch detected between 2D and 3D instances: "
                + ", ".join(
                    f"{name}={count}"
                    for name, count in instance_counts.items()
                )
            )

        keypoints_2d_h36m = self._wholebody133_to_h36m17(keypoints_2d)
        keypoint_scores_2d_h36m = self._wholebody133_scores_to_h36m17(
            keypoint_scores_2d,
        )

        return {
            "keypoints_3d": keypoints_3d,
            "keypoint_scores_3d": keypoint_scores_3d,
            "keypoints_2d": keypoints_2d,
            "keypoint_scores_2d": keypoint_scores_2d,
            "keypoints_2d_h36m": keypoints_2d_h36m,
            "keypoint_scores_2d_h36m": keypoint_scores_2d_h36m,
            "bboxes": bboxes,
            "bbox_scores": bbox_scores,
        }

    @staticmethod
    def _build_inferencer() -> MMPoseInferencer:
        """Instantiate MMPose while silencing third-party startup chatter."""
        with contextlib.redirect_stdout(io.StringIO()):
            with contextlib.redirect_stderr(io.StringIO()):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    return MMPoseInferencer(**MMPoseBackend._build_inferencer_kwargs())

    @staticmethod
    def _build_inference_call_kwargs() -> dict:
        return {
            "return_vis": False,
            "return_datasamples": True,
            # Disable the extra MMPose-side bbox filtering so every detection
            # that survives the detector thresholds reaches the pose estimator.
            "bbox_thr": -1.0,
            "nms_thr": 1.0,
        }

    @classmethod
    def _build_inferencer_kwargs(cls) -> dict:
        det_model, det_weights = cls._resolve_detector_configuration()
        kwargs = {
            "pose3d": settings.POSE3D_MODEL,
            "pose2d": settings.POSE2D_MODEL,
            "det_cat_ids": list(settings.DETECTOR_CATEGORY_IDS),
        }
        if det_model is not None:
            kwargs["det_model"] = det_model
        if det_weights is not None:
            kwargs["det_weights"] = det_weights
        return kwargs

    @classmethod
    def _resolve_detector_configuration(cls) -> tuple[str | None, str | None]:
        det_model, det_weights = cls._resolve_detector_preset(settings.DETECTOR_PRESET)
        if settings.DETECTOR_MODEL is not None:
            det_model = settings.DETECTOR_MODEL
        if settings.DETECTOR_WEIGHTS is not None:
            det_weights = settings.DETECTOR_WEIGHTS
        return det_model, det_weights

    @staticmethod
    def _resolve_detector_preset(preset: str) -> tuple[str | None, str | None]:
        preset_key = preset.strip().lower()
        if preset_key in {"default", "rtmdet_m"}:
            wholebody_default = default_det_models["wholebody"]
            return wholebody_default["model"], wholebody_default["weights"]
        if preset_key == "rtmdet_l":
            config_path = (
                Path(get_installed_path(MODULE2PACKAGE["mmdet"]))
                / ".mim"
                / "configs"
                / "rtmdet"
                / "rtmdet_l_8xb32-300e_coco.py"
            )
            if not config_path.exists():
                raise FileNotFoundError(
                    f"Configured RTMDet-L preset not found at {config_path}."
                )
            return (
                str(config_path),
                "https://download.openmmlab.com/mmdetection/v3.0/rtmdet/"
                "rtmdet_l_8xb32-300e_coco/"
                "rtmdet_l_8xb32-300e_coco_20220719_112030-5a0be7c4.pth",
            )
        raise ValueError(
            "Unsupported detector preset "
            f"{preset!r}. Use 'rtmdet_m', 'rtmdet_l', or provide "
            "DETECTOR_MODEL/DETECTOR_WEIGHTS explicitly."
        )

    def _apply_detector_runtime_settings(self) -> None:
        pose2d_model = getattr(self._inferencer.inferencer, "pose2d_model", None)
        detector = getattr(pose2d_model, "detector", None)
        if detector is None:
            return

        for test_cfg in self._iter_detector_test_cfgs(detector):
            self._update_detector_test_cfg(
                test_cfg,
                score_threshold=settings.DETECTOR_SCORE_THRESHOLD,
                nms_iou_threshold=settings.DETECTOR_NMS_IOU_THRESHOLD,
            )

    def reset_sequence(self) -> None:
        """Clear MMPose temporal buffers before starting a new clip."""
        inferencer = self._inferencer.inferencer
        buffer = getattr(inferencer, "_buffer", None)
        if buffer is None:
            inferencer._buffer = {}
            return
        buffer.clear()

    @staticmethod
    def _update_detector_test_cfg(
        test_cfg,
        score_threshold: float | object | None = _USE_DEFAULT_DETECTOR_SETTING,
        nms_iou_threshold: float | object | None = _USE_DEFAULT_DETECTOR_SETTING,
    ) -> None:
        if test_cfg is None:
            return
        if score_threshold is _USE_DEFAULT_DETECTOR_SETTING:
            score_threshold = settings.DETECTOR_SCORE_THRESHOLD
        if nms_iou_threshold is _USE_DEFAULT_DETECTOR_SETTING:
            nms_iou_threshold = settings.DETECTOR_NMS_IOU_THRESHOLD
        if "score_thr" in test_cfg:
            test_cfg["score_thr"] = float(score_threshold)
        nms_cfg = test_cfg.get("nms")
        if nms_cfg is not None and "iou_threshold" in nms_cfg:
            nms_cfg["iou_threshold"] = float(nms_iou_threshold)

    @staticmethod
    def _iter_detector_test_cfgs(detector) -> list:
        configs: list = []
        seen: set[int] = set()
        candidates = [
            getattr(getattr(detector, "cfg", None), "model", None),
            getattr(detector, "model", None),
            getattr(getattr(detector, "model", None), "bbox_head", None),
        ]
        for candidate in candidates:
            test_cfg = getattr(candidate, "test_cfg", None)
            if test_cfg is None:
                continue
            test_cfg_id = id(test_cfg)
            if test_cfg_id in seen:
                continue
            seen.add(test_cfg_id)
            configs.append(test_cfg)
        return configs

    def _patch_inferencer(self) -> None:
        inferencer = self._inferencer.inferencer
        causal = self.CAUSAL

        inferencer._pose_seq_extractor = partial(
            extract_pose_sequence,
            causal=causal,
            seq_len=settings.POSE_LIFT_WINDOW_SIZE,
            step=1,
        )
        inferencer._keypoint_converter = partial(
            self._wholebody133_to_h36m17,
            pose_lift_dataset="h36m",
        )

        dataset_cfg = inferencer.cfg.test_dataloader.dataset
        dataset_cfg["seq_len"] = settings.POSE_LIFT_WINDOW_SIZE
        dataset_cfg["causal"] = causal
        if "multiple_target" in dataset_cfg:
            dataset_cfg["multiple_target"] = settings.POSE_LIFT_WINDOW_SIZE

        original_pipeline = inferencer.pipeline

        def patched_pipeline(data_info: dict) -> dict:
            time_steps = data_info["keypoints"].shape[0]
            keypoints = data_info["keypoints"].shape[1]
            if data_info["lifting_target"].shape[0] == 1 and time_steps > 1:
                data_info["lifting_target"] = np.zeros(
                    (time_steps, keypoints, 3),
                    dtype=np.float32,
                )
            if data_info["lifting_target_visible"].shape[0] == 1 and time_steps > 1:
                data_info["lifting_target_visible"] = np.ones(
                    (time_steps, keypoints, 1),
                    dtype=np.float32,
                )
            return original_pipeline(data_info)

        inferencer.pipeline = patched_pipeline

        original_keypoint_converter = inferencer._keypoint_converter

        def saving_keypoint_converter(keypoints: np.ndarray, **kwargs) -> np.ndarray:
            inferencer._buffer.setdefault("keypoints_2d_133_list", []).append(keypoints)
            return original_keypoint_converter(keypoints, **kwargs)

        inferencer._keypoint_converter = saving_keypoint_converter

        def patched_forward(
            inner_inferencer,
            inputs,
            disable_rebase_keypoint: bool = False,
        ):
            pose_lift_results = inner_inferencer.model.test_step(inputs)

            for pose_lift_result in pose_lift_results:
                keypoints = pose_lift_result.pred_instances.keypoints
                keypoint_scores = pose_lift_result.pred_instances.keypoint_scores

                target = -1 if causal else keypoints.shape[1] // 2
                keypoints = np.squeeze(keypoints[:, target, :, :], axis=0)
                keypoint_scores = np.squeeze(keypoint_scores[:, target, :], axis=0)

                keypoints = keypoints[..., [0, 2, 1]]
                keypoints[..., 0] = -keypoints[..., 0]
                keypoints[..., 2] = -keypoints[..., 2]

                if not disable_rebase_keypoint:
                    keypoints[..., 2] -= np.min(
                        keypoints[..., 2],
                        axis=-1,
                        keepdims=True,
                    )

                pose_lift_result.pred_instances.keypoints = keypoints[np.newaxis]
                pose_lift_result.pred_instances.keypoint_scores = keypoint_scores[np.newaxis]

            from mmpose.structures import merge_data_samples

            return [merge_data_samples(pose_lift_results)]

        inferencer.forward = types.MethodType(patched_forward, inferencer)

    def _enable_half_precision_if_available(self) -> None:
        inferencer = self._inferencer.inferencer
        if not torch.cuda.is_available():
            log.info("CUDA not available. Pose estimation will run without fp16 acceleration.")
            return

        log.info("CUDA detected. Enabling fp16 autocast for pose inference.")
        inferencer.model = inferencer.model.cuda()
        inferencer.pose2d_model.model = inferencer.pose2d_model.model.cuda()

        original_test_step_2d = inferencer.pose2d_model.model.test_step

        def autocasted_test_step_2d(batch):
            with torch.cuda.amp.autocast(dtype=torch.float16):
                return original_test_step_2d(batch)

        inferencer.pose2d_model.model.test_step = autocasted_test_step_2d

        original_test_step_3d = inferencer.model.test_step

        def autocasted_test_step_3d(batch):
            with torch.cuda.amp.autocast(dtype=torch.float16):
                return original_test_step_3d(batch)

        inferencer.model.test_step = autocasted_test_step_3d

    @staticmethod
    def _wholebody133_to_h36m17(
        keypoints: np.ndarray,
        pose_lift_dataset: str = "h36m",
    ) -> np.ndarray:
        keypoints_body17 = keypoints[:, :17, :]
        return convert_keypoint_definition(
            keypoints_body17,
            pose_det_dataset="coco",
            pose_lift_dataset=pose_lift_dataset,
        )

    @staticmethod
    def _wholebody133_scores_to_h36m17(scores: np.ndarray) -> np.ndarray:
        """Match wholebody-133 confidence scores to the H36M-17 layout."""
        scores = np.asarray(scores, dtype=np.float32)
        squeeze_batch = False
        if scores.ndim == 1:
            scores = scores[np.newaxis, :]
            squeeze_batch = True
        if scores.ndim == 3 and scores.shape[-1] == 1:
            scores = scores[..., 0]
        if scores.ndim != 2:
            raise ValueError(f"Unexpected score shape for 2D keypoints: {scores.shape}")

        scores_body17 = scores[:, :17]
        scores_h36m17 = np.zeros((scores_body17.shape[0], 17), dtype=np.float32)
        scores_h36m17[:, 0] = (scores_body17[:, 11] + scores_body17[:, 12]) / 2.0
        scores_h36m17[:, 8] = (scores_body17[:, 5] + scores_body17[:, 6]) / 2.0
        scores_h36m17[:, 7] = (scores_h36m17[:, 0] + scores_h36m17[:, 8]) / 2.0
        scores_h36m17[:, 10] = (scores_body17[:, 1] + scores_body17[:, 2]) / 2.0
        scores_h36m17[:, [1, 2, 3, 4, 5, 6, 9, 11, 12, 13, 14, 15, 16]] = (
            scores_body17[:, [12, 14, 16, 11, 13, 15, 0, 5, 7, 9, 6, 8, 10]]
        )
        if squeeze_batch:
            return scores_h36m17[0]
        return scores_h36m17


# Backwards-compatible alias for older imports.
PoseEstimator = MMPoseBackend
