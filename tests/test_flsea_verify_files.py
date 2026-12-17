"""Exercise the checksum CLI against actual files, including failed handoffs."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "tools/flsea/verify_files.py"
ABC_SHA256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


class VerifyFilesTests(unittest.TestCase):
    def invoke(self, root, manifest, *extra):
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--data-root", str(root),
             "--checksums", str(manifest), *extra],
            capture_output=True, text=True, encoding="utf-8",
        )

    def test_matching_files_pass_and_unlisted_source_files_are_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data with spaces"
            root.mkdir()
            (root / "sample.tiff").write_bytes(b"abc")
            (root / "unused.tiff").write_bytes(b"not selected")
            manifest = Path(tmp) / "SHA256SUMS"
            manifest.write_text(f"{ABC_SHA256}  sample.tiff\n", encoding="utf-8")
            result = self.invoke(root, manifest)
            self.assertEqual(result.returncode, 0, result.stderr)
            summary = json.loads(result.stdout)
            self.assertEqual(summary["status"], "pass")
            self.assertEqual(summary["matched"], 1)
            self.assertEqual(summary["expected"], 1)

    def test_missing_and_modified_files_fail_and_report_only_relative_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            root.mkdir()
            (root / "changed.tiff").write_bytes(b"abd")
            manifest = Path(tmp) / "SHA256SUMS"
            manifest.write_text(
                f"{ABC_SHA256}  changed.tiff\n{ABC_SHA256}  absent.tiff\n",
                encoding="utf-8",
            )
            report = Path(tmp) / "results" / "verification.json"
            result = self.invoke(root, manifest, "--report", str(report))
            self.assertEqual(result.returncode, 1, result.stderr)
            summary = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(summary["matched"], 0)
            self.assertEqual(summary["missing"], 1)
            self.assertEqual(summary["mismatched"], 1)
            self.assertEqual(
                {item["path"] for item in summary["failures"]},
                {"changed.tiff", "absent.tiff"},
            )
            self.assertNotIn(str(root), report.read_text(encoding="utf-8"))

    def test_empty_duplicate_malformed_and_escaping_manifests_are_rejected(self):
        invalid = [
            "", "not a checksum\n", f"{ABC_SHA256}  ../outside.tiff\n",
            f"{ABC_SHA256}  /outside.tiff\n", f"{ABC_SHA256}  C:/outside.tiff\n",
            f"{ABC_SHA256}  a/../../outside.tiff\n",
            f"{ABC_SHA256}  a\\outside.tiff\n",
            f"{ABC_SHA256}  sample.tiff\n{ABC_SHA256}  sample.tiff\n",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for content in invalid:
                with self.subTest(content=content):
                    manifest = root / "SHA256SUMS"
                    manifest.write_text(content, encoding="utf-8")
                    result = self.invoke(root, manifest)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertTrue(result.stdout.startswith("{"), result.stderr)
                    self.assertEqual(json.loads(result.stdout)["status"], "invalid_manifest")


if __name__ == "__main__":
    unittest.main()
