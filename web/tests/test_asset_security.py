"""Security-focused tests for asset resolution and uploads."""

from __future__ import annotations

import asyncio
import io
import unittest

from fastapi import HTTPException, UploadFile

from web.assets import InvalidVideoAsset, resolve_video_request, sanitize_camera_id
from web.microservicio_upload.upload import upload_video


class AssetSecurityTest(unittest.TestCase):
    def test_sanitize_camera_id_converts_to_slug(self) -> None:
        self.assertEqual(sanitize_camera_id(" Camara Principal 01 "), "camara-principal-01")

    def test_resolve_video_request_rejects_path_traversal(self) -> None:
        with self.assertRaises(InvalidVideoAsset):
            resolve_video_request(asset_path="../secret.mp4")

    def test_upload_rejects_non_mp4_signature(self) -> None:
        upload = UploadFile(
            filename="clip.mp4",
            file=io.BytesIO(b"not-a-real-mp4"),
            headers={"content-type": "video/mp4"},
        )

        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(upload_video("camara", upload))

        self.assertEqual(ctx.exception.status_code, 400)
