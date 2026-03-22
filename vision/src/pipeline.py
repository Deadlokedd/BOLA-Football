# pipeline.py
"""Offside detection pipeline."""
import time
import cv2
import numpy as np
from . import config
from .pose import PoseEstimator
from .homography import transform_point
from .projection import calculate_projection
from .visualization import draw_frame, draw_birds_eye


class Pipeline:
    """Orchestrates the offside detection pipeline."""

    def __init__(self):
        self._estimator = PoseEstimator()
        self.H: np.ndarray | None = None
        self.C: np.ndarray | None = None
        self._timings: dict = {}

    # ------------------------------------------------------------------
    # Fase 1 — Estimación de pose
    # ------------------------------------------------------------------

    def process_clip(
        self, clip_path: str, frame_idx: int
    ) -> tuple[np.ndarray | None, list[dict] | None]:
        """Procesa el clip frame a frame y devuelve los resultados del
        frame de interés.

        Args:
            clip_path:  Ruta al clip de vídeo.
            frame_idx:  Índice del frame objetivo dentro del clip.

        Returns:
            (frame_img, results) o (None, None) si falla.
        """
        if self.H is None or self.C is None:
            raise RuntimeError("Homography o Camera Center no configurados.")

        cap = cv2.VideoCapture(clip_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        print(f"[process_clip] total_frames={total_frames}  fps={fps:.1f}  frame_idx={frame_idx}")

        frame_img = None
        target_pose_result = None
        pose_times: list[float] = []

        for i in range(total_frames):
            ret, frame = cap.read()
            if not ret:
                print(f"[process_clip] read falló en i={i}")
                break

            t0 = time.perf_counter()
            pose_result = self._estimator.process_frame(frame)
            dt = time.perf_counter() - t0
            pose_times.append(dt)

            n_persons = pose_result['keypoints_3d'].shape[0] if pose_result else 0
            print(f"[process_clip] frame {i:2d} — personas={n_persons}  "
                  f"es_target={i == frame_idx}  pose={dt:.3f}s")

            if i == frame_idx:
                frame_img = frame.copy()
                target_pose_result = pose_result

        cap.release()

        if frame_img is None or target_pose_result is None:
            print(f"[process_clip] ERROR: frame_idx={frame_idx} no alcanzado.")
            return None, None

        print(f"[process_clip] frame objetivo capturado correctamente (idx={frame_idx})")

        t_proj = time.perf_counter()
        results = self._process_pose_result(frame_img, target_pose_result)
        dt_proj = time.perf_counter() - t_proj

        n = len(pose_times)
        avg = sum(pose_times) / n if n else 0.0
        total_pose = sum(pose_times)
        self._timings = {
            'n_frames':     n,
            'pose_total_s': total_pose,
            'pose_avg_s':   avg,
            'projection_s': dt_proj,
        }

        print(f"\n{'═' * 50}")
        print(f"  TIEMPOS DEL PIPELINE  ({n} frames)")
        print(f"{'─' * 50}")
        print(f"  Pose total          : {total_pose:8.3f} s")
        print(f"  Pose promedio       : {avg:8.3f} s/frame  ({1/avg if avg else 0:.2f} fps)")
        print(f"  Proyección          : {dt_proj:8.3f} s")

        return frame_img, results

    # ------------------------------------------------------------------
    # Fases 2 y 3 — Distancia planar y proyección
    # ------------------------------------------------------------------

    def _process_pose_result(
        self, target_img: np.ndarray, pose_result: dict
    ) -> list[dict]:
        """Aplica homografía y proyección sobre el resultado de pose."""
        kpts_2d_all = pose_result['keypoints_2d']        # (N, 133, 2)
        kpts_3d_all = pose_result['keypoints_3d']        # (N, 17, 3)
        scores_2d   = pose_result['keypoint_scores_2d']  # (N, 133)
        n_persons   = kpts_3d_all.shape[0]

        results = []
        for i in range(n_persons):
            kps_2d = kpts_2d_all[i]   # (133, 2)
            kps_3d = kpts_3d_all[i]   # (17, 3)
            kps_17 = kps_2d[:17]      # (17, 2) — body subset

            left_heel_px  = kps_2d[19]   # left_heel  en wholebody-133
            right_heel_px = kps_2d[22]   # right_heel en wholebody-133

            foot_pixels = {
                'left_heel':  left_heel_px,
                'right_heel': right_heel_px,
            }

            heel_pixel = (
                left_heel_px
                if scores_2d[i][19] > config.KPT_SCORE_THR
                else kps_17[config.ANKLE_LEFT_IDX]
            )

            heel_pitch_xy = transform_point(self.H, heel_pixel)

            projected = {}
            base_x, _, base_z = kps_3d[config.ANKLE_LEFT_IDX]

            for name, idx in config.OFFSIDE_KP_INDICES.items():
                kp_3d = kps_3d[idx]
                apparent_ground_point = transform_point(self.H, kps_17[idx])
                planar_distance = np.hypot(kp_3d[0] - base_x, kp_3d[2] - base_z)
                projected[name] = calculate_projection(
                    self.C, heel_pitch_xy, apparent_ground_point, planar_distance
                )

            results.append({
                'kpts_2d':        kps_2d,
                'kpts_17':        kps_17,
                'kpts_3d':        kps_3d,
                'foot_pixels':    foot_pixels,
                'heel_pitch_xy':  heel_pitch_xy,
                'projected_kpts': projected,
                'bbox':           pose_result['bboxes'][i],
                'bbox_score':     pose_result['bbox_scores'][i],
            })

        return results

    # ------------------------------------------------------------------
    # Fase 4 — Visualización
    # ------------------------------------------------------------------

    def visualize(
        self,
        img: np.ndarray,
        results: list[dict],
        offside_data: dict | None = None,
        labels: list[str] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Genera imagen anotada + vista de pájaro, con offside opcional.

        Args:
            img:          BGR image del frame objetivo.
            results:      Lista de dicts de resultado por persona.
            offside_data: Dict devuelto por compute_offside_line(), o None.
            labels:       Lista de etiquetas por jugador, o None.

        Returns:
            (annotated_img, birds_eye_img)
        """
        if self.H is None:
            raise RuntimeError("Homography no configurada.")

        t0 = time.perf_counter()

        all_projected = [r['projected_kpts'] for r in results]

        annotated_img = draw_frame(img, results, self.H, labels, offside_data)
        birds_eye_img = draw_birds_eye(results, labels, offside_data)

        dt_vis = time.perf_counter() - t0
        self._timings['visualization_s'] = dt_vis

        total = (
            self._timings.get('pose_total_s', 0)
            + self._timings.get('projection_s', 0)
            + dt_vis
        )
        self._timings['total_pipeline_s'] = total

        print(f"  Visualización       : {dt_vis:8.3f} s")
        print(f"{'─' * 50}")
        print(f"  TOTAL pipeline      : {total:8.3f} s")
        print(f"{'═' * 50}\n")

        return annotated_img, birds_eye_img