from functools import partial
import numpy as np
import types
import torch
from mmpose.apis import MMPoseInferencer
from mmpose.apis.inferencers.pose3d_inferencer import (
    extract_pose_sequence,
    convert_keypoint_definition,
)


class PoseEstimator:

    WINDOW_SIZE = 9
    CAUSAL = True

    def __init__(self):
        self._inferencer = MMPoseInferencer(
            pose3d="human3d",
            pose2d="wholebody",
            det_cat_ids=[0],
        )
        self._patch_inferencer()
        self._patch_fp16()

    def _patch_inferencer(self):
        inner = self._inferencer.inferencer
        causal = self.CAUSAL

        # 1. Ventana temporal
        inner._pose_seq_extractor = partial(
            extract_pose_sequence,
            causal=causal,
            seq_len=self.WINDOW_SIZE,
            step=1,
        )

        # 2. Converter wholebody-133 → h36m-17
        inner._keypoint_converter = partial(
            self._wholebody133_to_h36m17,
            pose_lift_dataset='h36m',
        )

        # 3. Config del dataset
        dataset_cfg = inner.cfg.test_dataloader.dataset
        dataset_cfg['seq_len'] = self.WINDOW_SIZE
        dataset_cfg['causal'] = causal
        if 'multiple_target' in dataset_cfg:
            dataset_cfg['multiple_target'] = self.WINDOW_SIZE

        # 4. Pipeline — corregir shapes lifting_target
        original_pipeline = inner.pipeline

        def patched_pipeline(data_info):
            T = data_info['keypoints'].shape[0]
            K = data_info['keypoints'].shape[1]
            if data_info['lifting_target'].shape[0] == 1 and T > 1:
                data_info['lifting_target'] = np.zeros((T, K, 3), dtype=np.float32)
            if data_info['lifting_target_visible'].shape[0] == 1 and T > 1:
                data_info['lifting_target_visible'] = np.ones((T, K, 1), dtype=np.float32)
            return original_pipeline(data_info)

        inner.pipeline = patched_pipeline

        # 5. Interceptar keypoints 2D de 133 antes de la conversión
        original_keypoint_converter = inner._keypoint_converter

        def saving_keypoint_converter(keypoints, **kwargs):
            if 'keypoints_2d_133_list' not in inner._buffer:
                inner._buffer['keypoints_2d_133_list'] = []
            inner._buffer['keypoints_2d_133_list'].append(keypoints)
            return original_keypoint_converter(keypoints, **kwargs)

        inner._keypoint_converter = saving_keypoint_converter

        # 6. Forward — seleccionar frame de interés de la ventana
        def patched_forward(self_inner, inputs, disable_rebase_keypoint=False):
            pose_lift_results = self_inner.model.test_step(inputs)
            pose_est_results_converted = self_inner._buffer['pose_est_results_list'][-1]

            for idx, pose_lift_res in enumerate(pose_lift_results):
                pose_lift_res.track_id = pose_est_results_converted[idx].get('track_id', 1e4)

                keypoints = pose_lift_res.pred_instances.keypoints
                keypoint_scores = pose_lift_res.pred_instances.keypoint_scores

                target = -1 if causal else keypoints.shape[1] // 2

                keypoints = np.squeeze(keypoints[:, target, :, :], axis=0)
                keypoint_scores = np.squeeze(keypoint_scores[:, target, :], axis=0)

                keypoints = keypoints[..., [0, 2, 1]]
                keypoints[..., 0] = -keypoints[..., 0]
                keypoints[..., 2] = -keypoints[..., 2]

                if not disable_rebase_keypoint:
                    keypoints[..., 2] -= np.min(
                        keypoints[..., 2], axis=-1, keepdims=True
                    )

                pose_lift_results[idx].pred_instances.keypoints = keypoints[np.newaxis]
                pose_lift_results[idx].pred_instances.keypoint_scores = keypoint_scores[np.newaxis]

            pose_lift_results = sorted(
                pose_lift_results, key=lambda x: x.get('track_id', 1e4)
            )

            self_inner._buffer['track_id_order'] = [
                r.get('track_id', 1e4) for r in pose_lift_results
            ]

            from mmpose.structures import merge_data_samples
            return [merge_data_samples(pose_lift_results)]

        inner.forward = types.MethodType(patched_forward, inner)

    def _patch_fp16(self):
        inner = self._inferencer.inferencer

        inner.model = inner.model.cuda()
        inner.pose2d_model.model = inner.pose2d_model.model.cuda()

        original_test_step_2d = inner.pose2d_model.model.test_step

        def autocasted_test_step_2d(batch):
            with torch.cuda.amp.autocast(dtype=torch.float16):
                return original_test_step_2d(batch)

        inner.pose2d_model.model.test_step = autocasted_test_step_2d

        original_test_step_3d = inner.model.test_step

        def autocasted_test_step_3d(batch):
            with torch.cuda.amp.autocast(dtype=torch.float16):
                return original_test_step_3d(batch)

        inner.model.test_step = autocasted_test_step_3d

    @staticmethod
    def _wholebody133_to_h36m17(keypoints, pose_lift_dataset='h36m'):
        keypoints_body17 = keypoints[:, :17, :]
        return convert_keypoint_definition(
            keypoints_body17,
            pose_det_dataset='coco',
            pose_lift_dataset=pose_lift_dataset,
        )

    def process_frame(self, frame: np.ndarray) -> dict | None:
        """
        frame: np.ndarray (H, W, 3) BGR
        returns: dict con campos alineados por persona en eje 0:
            keypoints_3d:       (N, 17, 3)  — X,Y,Z orden H3.6M
            keypoint_scores_3d: (N, 17)
            keypoints_2d:       (N, 133, 2) — x,y wholebody
            keypoint_scores_2d: (N, 133)
            bboxes:             (N, 4)      — x1,y1,x2,y2
            bbox_scores:        (N,)
        """
        inner = self._inferencer.inferencer
        inner._buffer['keypoints_2d_133_list'] = []

        result_generator = self._inferencer(
            frame,
            return_vis=False,
            return_datasamples=True,
        )
        results = next(result_generator)

        predictions = results.get('predictions')
        if not predictions:
            return None

        sample = predictions[0]

        kpts_2d_list = inner._buffer.get('keypoints_2d_133_list', [])
        keypoints_2d = np.concatenate(kpts_2d_list, axis=0) if kpts_2d_list else None

        pose2d_last = inner._buffer.get('pose_est_results_list', [[]])[-1]
        if pose2d_last:
            scores_2d = np.concatenate([
                ds.pred_instances.keypoint_scores for ds in pose2d_last
            ], axis=0)
            bboxes = np.concatenate([
                ds.pred_instances.bboxes for ds in pose2d_last
            ], axis=0)
            bbox_scores = np.concatenate([
                ds.pred_instances.bbox_scores for ds in pose2d_last
            ], axis=0)

            track_ids_2d = np.array([
                ds.get('track_id', 1e4) for ds in pose2d_last
            ])
            track_id_order = inner._buffer.get('track_id_order', None)

            if track_id_order is not None:
                id_to_idx = {tid: i for i, tid in enumerate(track_ids_2d)}
                reorder = [
                    id_to_idx[tid]
                    for tid in track_id_order
                    if tid in id_to_idx
                ]
                if reorder:
                    keypoints_2d = keypoints_2d[reorder]
                    scores_2d    = scores_2d[reorder]
                    bboxes       = bboxes[reorder]
                    bbox_scores  = bbox_scores[reorder]
        else:
            scores_2d = bboxes = bbox_scores = None

        return {
            'keypoints_3d':       sample.pred_instances.keypoints,
            'keypoint_scores_3d': sample.pred_instances.keypoint_scores,
            'keypoints_2d':       keypoints_2d,
            'keypoint_scores_2d': scores_2d,
            'bboxes':             bboxes,
            'bbox_scores':        bbox_scores,
        }