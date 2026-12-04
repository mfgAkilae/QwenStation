import hashlib
import io
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import Mock, patch

from qwen_station import basalt, qwen4
from qwen_station.config import Config
from qwen_station.setup import Q27Setup
from qwen_station.supervisor import LogBuffer


class BasaltDownloadTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.prefix = Path(temp.name)
        self.platform = "windows" if os.name == "nt" else "linux"
        self.progress = Mock()
        self.log = Mock()

    def archive(self, complete=True):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as archive:
            archive.writestr(basalt.binary(Path()).as_posix(), b"engine")
            if complete:
                for name in ("serve/server.py", "vendor/numpy/__init__.py", "python/python.exe"):
                    archive.writestr(name, b"")
        return buf.getvalue()

    def install(self, body, expected=None, cancelled=lambda: False):
        response = io.BytesIO(body)
        response.headers = {"Content-Length": str(len(body))}
        digest = expected or hashlib.sha256(body).hexdigest()
        with patch("urllib.request.urlopen", return_value=response) as fetch, \
                patch.dict(basalt.ARCHIVE_HASHES, {self.platform: digest}):
            basalt.install(self.prefix, self.progress, cancelled, self.log)
        return fetch

    def test_select_downloads_verified_runtime_once(self):
        body = self.archive()
        fetch = self.install(body)
        fetch.assert_called_once_with(f"{basalt.RELEASE}/{basalt.BUILD}-{self.platform}-x64.zip", timeout=120)
        self.progress.assert_called_with(len(body), len(body))
        self.assertTrue(basalt.ready(self.prefix))
        if os.name != "nt":
            self.assertTrue(os.access(basalt.binary(basalt.runtime(self.prefix)), os.X_OK))
        self.install(body).assert_not_called()

    def test_retry_after_network_hash_or_archive_failure(self):
        with patch("urllib.request.urlopen", side_effect=OSError("offline")), self.assertRaises(OSError):
            basalt.install(self.prefix, self.progress, lambda: False, self.log)
        with self.assertRaisesRegex(ValueError, "SHA256"):
            self.install(self.archive(), expected="0" * 64)
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            self.install(self.archive(complete=False))
        self.assertEqual(list((self.prefix / "engine").iterdir()), [])
        self.install(self.archive())
        self.assertTrue(basalt.ready(self.prefix))

    def test_cancel_mid_download_leaves_no_runtime(self):
        with self.assertRaises(InterruptedError):
            self.install(self.archive(), cancelled=Mock(side_effect=[False, True]))
        self.assertEqual(list((self.prefix / "engine").iterdir()), [])

    def test_other_profiles_skip_basalt(self):
        with patch.object(qwen4, "install_runtime"), patch.object(basalt, "install") as install:
            for key in qwen4.PROFILES.keys() - {basalt.KEY}:
                Q27Setup(Config(weights=key, prefix=str(self.prefix)), LogBuffer())._prepare_engine(self.prefix)
            install.assert_not_called()
