"""Native setup tests (Windows & Linux paths, archive extraction, checkpoint reuse, prerequisites)."""

import tests.isolation  # noqa: F401  first of all: no test may reach the real agent configs
import json
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qwen_station import config as config_module  # noqa: E402
from qwen_station import installer, q27_engine, setup  # noqa: E402
from qwen_station.config import Config, load_config  # noqa: E402
from qwen_station.supervisor import LogBuffer  # noqa: E402

PROJECT = Path(__file__).resolve().parent.parent
ENGINE = PROJECT / "qwen_station" / "engine"


def make_fake_checkpoint(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text('{"hidden_size": 5120}\n', encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"weights")


def make_fake_windows_zip(archive: Path) -> None:
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("qwen3-27b-5090-windows-x64/app/engine/build/q27.dll", b"dll")
        zf.writestr("qwen3-27b-5090-windows-x64/app/frontend/server.py", b"# server\n")
        zf.writestr("qwen3-27b-5090-windows-x64/python/python.exe", b"exe")


class Q27SetupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.home = Path(self.temp.name)
        patcher = mock.patch.dict(os.environ, {
            "LOCALAPPDATA": str(self.home / "local"),
            "XDG_CONFIG_HOME": str(self.home / "config"),
            "XDG_DATA_HOME": str(self.home / "data"),
        })
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_extract_windows_q27_strips_top_folder_and_blocks_zip_slip(self):
        archive = self.home / "q27.zip"
        make_fake_windows_zip(archive)
        dest = self.home / "out" / "q27"
        setup._extract_windows_q27(archive, dest)
        self.assertTrue((dest / "app" / "engine" / "build" / "q27.dll").is_file())
        self.assertTrue((dest / "app" / "frontend" / "server.py").is_file())
        self.assertEqual((dest / ".engine_version").read_text(encoding="utf-8").strip(), setup.bundled_engine_version())

        bad = self.home / "evil.zip"
        with zipfile.ZipFile(bad, "w") as zf:
            zf.writestr("../escape.txt", b"bad")
        with self.assertRaises(ValueError):
            setup._extract_windows_q27(bad, self.home / "safe")

    def test_full_setup_reuses_local_checkpoint_and_writes_installed_json(self):
        prefix = self.home / "install"
        existing = self.home / "existing-gittensor"
        make_fake_checkpoint(existing)

        bundled = self.home / "bundled_engine"
        bundled.mkdir()
        (bundled / "q27_runner.py").write_text("# runner\n", encoding="utf-8")
        (bundled / "engine.env").write_text(f"ENGINE_VERSION={q27_engine.ENGINE_VERSION}\n", encoding="utf-8")

        cfg = Config(prefix=str(prefix), weights="gittensor", spec="dspine")
        runner = setup.Q27Setup(cfg, LogBuffer())
        done = []
        runner.on_done = lambda: done.append(True)
        runner.state = "running"

        def fake_download(repo, rev, target, progress=None, log=None, cancelled=None):
            make_fake_checkpoint(target)
            if progress:
                progress(100, 100)

        if os.name == "nt":
            make_fake_windows_zip(bundled / q27_engine.Q27_WIN_ARCHIVE)
            linux_rt = None
        else:
            linux_rt = self.home / "appimg" / "q27"
            (linux_rt / "lib").mkdir(parents=True)
            (linux_rt / "lib" / "libq27.so").write_bytes(b"so")
            (linux_rt / "app" / "frontend").mkdir(parents=True)
            (linux_rt / "app" / "frontend" / "server.py").write_text("# server\n", encoding="utf-8")

        with mock.patch.object(setup, "resource_path", return_value=bundled), \
                mock.patch.object(q27_engine, "find_existing_checkpoint", return_value=existing), \
                mock.patch.object(q27_engine, "download_repo", side_effect=fake_download) as dl, \
                mock.patch.object(installer, "installed_app_root", return_value=linux_rt.parent if linux_rt else None):
            runner._run(str(prefix))

        self.assertEqual((runner.state, runner.error), ("done", ""))
        self.assertTrue(done and runner.fresh)
        # Only drafter should have been downloaded; target was reused locally!
        self.assertEqual(dl.call_count, 1)
        self.assertEqual(dl.call_args.args[0], q27_engine.SPEC_PROFILES["dspine"]["repo"])
        info = json.loads((prefix / "installed.json").read_text(encoding="utf-8"))
        self.assertEqual(info["engine"], setup.bundled_engine_version())
        self.assertTrue(q27_engine.is_checkpoint_complete(prefix / "models" / q27_engine.WEIGHT_PROFILES["gittensor"]["dir"]))
        self.assertTrue(q27_engine.is_checkpoint_complete(prefix / "models" / q27_engine.SPEC_PROFILES["dspine"]["dir"]))

        # Subsequent check reports "done", and switching to undownloaded gdnfp4 reports "models".
        with mock.patch.object(installer, "installed_app_root", return_value=linux_rt.parent if linux_rt else None):
            self.assertEqual(runner.check(), "done")
            cfg.weights = "gdnfp4"
            self.assertEqual((runner.check(), runner.reason), ("needed", "models"))

    def test_prerequisites_check_gpu_and_platform(self):
        runner = setup.Q27Setup(Config(), LogBuffer())
        card = {"name": "NVIDIA GeForce RTX 5090", "mem_total": 32607.0}
        with mock.patch.object(setup.gpu, "query_once", return_value=[card]):
            checks = {check["id"]: check for check in runner.prerequisites()}
        self.assertEqual((checks["gpu"]["ok"], checks["gpu"]["detail"]), (True, "RTX 5090, 32 GiB"))
        self.assertTrue(checks["system"]["ok"])

        small = {"name": "NVIDIA GeForce RTX 5080", "mem_total": 16303.0}
        with mock.patch.object(setup.gpu, "query_once", return_value=[small]):
            self.assertFalse({check["id"]: check for check in runner.prerequisites()}["gpu"]["ok"])

    def test_engine_pins_and_runner_are_complete(self):
        pins = dict(line.split("=", 1) for line in (ENGINE / "engine.env").read_text(encoding="utf-8").splitlines()
                    if "=" in line and not line.startswith("#"))
        for key in ("ENGINE_VERSION", "Q27_VERSION", "TARGET_REPO", "TARGET_REV", "DSPINE_REPO", "DSPINE_REV"):
            self.assertTrue(pins.get(key), key)
        self.assertEqual(pins["ENGINE_VERSION"], q27_engine.ENGINE_VERSION)
        runner_src = (ENGINE / "q27_runner.py").read_text(encoding="utf-8")
        compile(runner_src, "q27_runner.py", "exec")


class InstallerTests(unittest.TestCase):
    def test_a_source_checkout_is_never_installed(self):
        self.assertFalse(installer.install_needed())

    @unittest.skipUnless(os.name == "nt", "Windows paths")
    def test_install_location_is_separate_from_v2(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"LOCALAPPDATA": tmp}):
            self.assertEqual(installer.installed_exe(),
                             Path(tmp) / "Programs" / "Qwen Station q27" / "Qwen-Station-q27.exe")
            self.assertEqual(config_module.data_dir(), Path(tmp) / "QwenStation-q27")


if __name__ == "__main__":
    unittest.main()
