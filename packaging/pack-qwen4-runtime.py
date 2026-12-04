"""Pack the native Qwen4 server from the build described in docs/engine-notes.md."""

import argparse
import hashlib
import tarfile
import zipfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("binaries", type=Path)
    parser.add_argument("output", type=Path, help="Path to a .zip (Windows) or .tar.gz (Linux)")
    parser.add_argument("--msvc-redist", type=Path, help="VC/Redist/MSVC/<version>/x64 from Visual Studio 2022")
    args = parser.parse_args()
    windows = args.output.suffix == ".zip"
    if not windows and not args.output.name.endswith(".tar.gz"):
        parser.error("Use .zip or .tar.gz")
    server = args.binaries / ("llama-server.exe" if windows else "llama-server")
    libraries = sorted(args.binaries.glob("*.dll" if windows else "*.so*"))
    if not server.is_file() or not any("ggml-cuda" in lib.name for lib in libraries):
        parser.error("The binary folder must contain llama-server and its CUDA backend")
    files = [server, *libraries, args.source / "LICENSE", *sorted((args.source / "licenses").glob("LICENSE*"))]
    if windows:
        if not args.msvc_redist:
            parser.error("Pass --msvc-redist when packaging the Windows runtime")
        for family, names in (("CRT", ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll")),
                              ("OpenMP", ("vcomp140.dll",))):
            for name in names:
                path = args.msvc_redist / f"Microsoft.VC143.{family}" / name
                if not path.is_file():
                    parser.error(f"Missing Visual C++ redistributable: {path}")
                files.append(path)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if windows:
        with zipfile.ZipFile(args.output, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in files:
                archive.write(path, path.name)
    else:
        with tarfile.open(args.output, "w:gz") as archive:
            for path in files:
                archive.add(path, path.name, recursive=False)
    print(hashlib.sha256(args.output.read_bytes()).hexdigest(), args.output.name)


if __name__ == "__main__":
    main()
