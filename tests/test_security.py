"""Security regression tests for local intake and configured path boundaries."""

from __future__ import annotations

import copy
import io
import sys
import unittest
import zipfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import app  # noqa: E402
from pipeline import load_config, resolve_paths  # noqa: E402


class DummyUpload:
    """Minimal Streamlit UploadedFile-compatible object for intake tests."""

    def __init__(self, name: str, payload: bytes, *, declared_size: int | None = None):
        self.name = name
        self._payload = payload
        self.size = len(payload) if declared_size is None else declared_size

    def getvalue(self) -> bytes:
        return self._payload


def zip_payload(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)
    return buffer.getvalue()


class UploadIntakeSecurityTests(unittest.TestCase):
    def test_safe_zip_is_inspected_without_execution(self) -> None:
        payload = zip_payload({"demo/__init__.py": b"value = 1\n"})
        report = app._analyze_staged_upload(DummyUpload("demo.zip", payload))
        self.assertEqual(report["intake_status"], "accepted")
        self.assertEqual(report["archive_member_count"], 1)
        self.assertFalse(report["supported_recorded_trace"])
        self.assertEqual(report["policy_violations"], [])

    def test_empty_upload_is_rejected(self) -> None:
        report = app._analyze_staged_upload(DummyUpload("empty.zip", b""))
        self.assertEqual(report["intake_status"], "rejected")

    def test_declared_size_mismatch_is_rejected(self) -> None:
        report = app._analyze_staged_upload(
            DummyUpload("demo.zip", b"not-a-zip", declared_size=999)
        )
        self.assertEqual(report["intake_status"], "rejected")
        self.assertIn("declared upload size", report["policy_violations"][0])

    def test_unsupported_extension_is_rejected(self) -> None:
        report = app._analyze_staged_upload(DummyUpload("demo.exe", b"content"))
        self.assertEqual(report["intake_status"], "rejected")
        self.assertIn("Unsupported", report["policy_violations"][0])

    def test_parent_path_member_is_rejected(self) -> None:
        payload = zip_payload({"../escape.py": b"raise SystemExit\n"})
        report = app._analyze_staged_upload(DummyUpload("unsafe.zip", payload))
        self.assertEqual(report["intake_status"], "rejected")
        self.assertTrue(
            any("Unsafe archive path" in row for row in report["policy_violations"])
        )

    def test_excessive_member_count_is_rejected(self) -> None:
        payload = zip_payload(
            {
                f"package/member_{index:04d}.txt": b"x"
                for index in range(app.MAX_ARCHIVE_MEMBERS + 1)
            }
        )
        report = app._analyze_staged_upload(DummyUpload("many.zip", payload))
        self.assertEqual(report["intake_status"], "rejected")
        self.assertTrue(
            any("more than" in row for row in report["policy_violations"])
        )

    def test_suspicious_compression_ratio_is_rejected(self) -> None:
        payload = zip_payload({"package/payload.bin": b"0" * (1024 * 1024)})
        report = app._analyze_staged_upload(DummyUpload("compressed.zip", payload))
        self.assertEqual(report["intake_status"], "rejected")
        self.assertTrue(
            any("compression ratio" in row for row in report["policy_violations"])
        )


class ConfigPathSecurityTests(unittest.TestCase):
    def test_output_directory_cannot_escape_project(self) -> None:
        config = copy.deepcopy(load_config())
        config["output"]["directory"] = "../outside"
        with self.assertRaisesRegex(ValueError, "escapes the project root"):
            resolve_paths(config)

    def test_output_file_cannot_escape_artifact_directory(self) -> None:
        config = copy.deepcopy(load_config())
        config["output"]["audit_file"] = "../audit.json"
        with self.assertRaisesRegex(ValueError, "escapes"):
            resolve_paths(config)


if __name__ == "__main__":
    unittest.main()
