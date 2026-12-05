"""Start the installed Basalt server with its own dependencies."""
import os
from pathlib import Path
import runpy
import sys


def main():
    root = Path(sys.argv.pop(1))
    memory = sys.argv.pop(1)
    sys.path[:0] = [str(root), str(root / "vendor")]
    os.chdir(root)
    import psutil

    # Full residency measured about 39 GiB before OS and working buffers.
    use_ram = memory == "ram" or (memory == "auto" and psutil.virtual_memory().available >= 48 * 2**30)
    sys.argv.extend(["--ple-io", "ram" if use_ram else "direct"])
    if use_ram:
        sys.argv.append("--resident-experts")
    print("[station] Basalt embedding placement:", "system RAM" if use_ram else "SSD", flush=True)
    key = os.environ.pop("QWEN_STATION_BASALT_API_KEY", "")
    if key:
        sys.argv.extend(["--api-key", key])
    runpy.run_module("serve.server", run_name="__main__")


if __name__ == "__main__":
    main()
