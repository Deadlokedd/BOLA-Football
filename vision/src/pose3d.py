"""Phase 3: 3D pose lifting via MMPose on a video clip.

MotionBERT (alias ``human3d``) requires temporal context to produce
3D pose estimation.  This module accepts a video file path 
and returns per-frame, per-person 3D keypoints.
"""

import numpy as np
from mmpose.apis import MMPoseInferencer

from . import config


class PoseLifter3D:
    """Lift 2D poses to 3D by running MotionBERT on a video clip."""

    def __init__(self):
        self._inferencer = MMPoseInferencer(pose3d=config.MMPOSE_POSE3D_MODEL)

    def lift_video(self, video_path):
        """Run 3D lifting on an entire video clip.

        Args:
            video_path: Path to the video file.

        Returns:
            A list of frames, where each frame is a list of (17, 3) arrays.
        """
        all_frames = []

        generator = self._inferencer(video_path, return_vis=False)

        for frame_idx, result in enumerate(generator):
            preds = result.get("predictions", [[]])[0]
            frame_kps = []
            for p in preds:
                kps = np.array(p["keypoints"], dtype=np.float32)  # (17, 3)
                frame_kps.append(kps)
            all_frames.append(frame_kps)

            if (frame_idx + 1) % 50 == 0 or frame_idx == 0:
                print(f"  [3D Lifting] Frame {frame_idx + 1} processed ({len(frame_kps)} persons)")

        return all_frames
