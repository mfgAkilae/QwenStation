"""Launch a Qwen4 NVFP4 Basalt pack on a single RTX 5090 for Qwen Station."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path, help="Qwen4 NVFP4 .basalt model pack")
    parser.add_argument("--runtime", type=Path, default=Path(__file__).resolve().parent,
                        help="extracted Basalt runtime containing bin/ and serve/")
    parser.add_argument("--slots", type=int, choices=range(1, 5), default=4,
                        help="concurrent agent requests (default: 4)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--cuda-dir", type=Path, help="directory containing the CUDA runtime libraries")
    args = parser.parse_args()
    root = args.runtime.resolve()
    engine = root / "bin" / ("basalt.exe" if os.name == "nt" else "basalt")
    if not engine.is_file() or not (root / "serve" / "server.py").is_file():
        parser.error("Pass --runtime with the extracted Basalt runtime directory.")
    if not args.pack.is_file():
        parser.error("The specified model pack does not exist.")
    if not 1 <= args.port <= 65535:
        parser.error("Choose a port between 1 and 65535.")
    env = {**os.environ, "PYTHONUTF8": "1"}
    # Respect an existing CUDA device mapping and expose just its first GPU.
    env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    if args.cuda_dir:
        if not args.cuda_dir.is_dir():
            parser.error("The specified CUDA library directory does not exist.")
        key = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        env[key] = os.pathsep.join(filter(None, (str(args.cuda_dir.resolve()), env.get(key))))
    command = [sys.executable, "-u", "-m", "serve.server", "--engine-bin", str(engine),
               "--model", str(args.pack.resolve()), "--alias", "qwen4-35b-a3b-nvfp4",
               "--host", "127.0.0.1", "--port", str(args.port), "--gpu", "0",
               "--max-running", str(args.slots), "--max-context", "1048576", "--kv", "nvfp4",
               "--vision", "dynamic", "--spec", "8", "--ple-io", "ram", "--resident-experts",
               "--vram-reserve-mib", "1024"]
    try:
        return subprocess.run(command, cwd=root, env=env).returncode
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
