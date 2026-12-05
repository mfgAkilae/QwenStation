"""Pack a built upstream Basalt tree and include the Qwen Station agent launcher.

Pass the same --root, --platform, --tag and --out arguments as upstream package_release.py.
"""
import argparse
import importlib.util
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--root", type=Path, required=True)
    args, _ = parser.parse_known_args()
    source = args.root / "tools" / "package_release.py"
    spec = importlib.util.spec_from_file_location("basalt_package_release", source)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    upstream_members = upstream.members
    launcher = Path(__file__).resolve().parents[1] / "tools" / "start-basalt-agents.py"

    def station_members(root, windows):
        return [*upstream_members(root, windows), (launcher, launcher.name, False)]

    upstream.members = station_members
    return upstream.main()


if __name__ == "__main__":
    raise SystemExit(main())
