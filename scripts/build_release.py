from __future__ import annotations

import io
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
PLUGIN_NAME = "layout-squirrel-krita.zip"
RELEASE_NAME = "layout-squirrel-review.zip"
TOOLING = "custom_nodes/comfyui-tooling-nodes/"
WEBSOCKETS = "ai_diffusion/websockets/"


def plugin_file(path: str) -> bool:
    if path.startswith(WEBSOCKETS):
        return path.startswith(f"{WEBSOCKETS}src/") or path == f"{WEBSOCKETS}LICENSE"
    if path.startswith("ai_diffusion/tags/"):
        return path == "ai_diffusion/tags/README.md"
    return path.startswith("ai_diffusion/") or path in {
        "ai_diffusion.desktop",
        "LICENSE",
        "THIRD_PARTY_NOTICES.md",
    }


def node_file(path: str) -> bool:
    if not path.startswith(TOOLING):
        return False
    relative = path.removeprefix(TOOLING)
    return not relative.startswith((".", "workflows/"))


def write(archive: ZipFile, path: str, content: bytes) -> None:
    entry = ZipInfo(path)
    entry.external_attr = 0o100644 << 16
    archive.writestr(entry, content, compress_type=ZIP_DEFLATED, compresslevel=9)


def build(destination: Path) -> Path:
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode()
    paths = sorted(set(tracked.rstrip("\0").split("\0")))
    plugin = io.BytesIO()
    with ZipFile(plugin, "w") as archive:
        for path in paths:
            if plugin_file(path):
                write(archive, path, (ROOT / path).read_bytes())

    destination.mkdir(parents=True, exist_ok=True)
    release_path = destination / RELEASE_NAME
    with ZipFile(release_path, "w") as archive:
        write(archive, PLUGIN_NAME, plugin.getvalue())
        for path in paths:
            if node_file(path) or path in (
                "LICENSE",
                "README.md",
                "THIRD_PARTY_NOTICES.md",
                "docs/architecture.png",
                "docs/layout_squirrel_mask_pipeline.md",
            ):
                write(archive, path, (ROOT / path).read_bytes())
    return release_path


if __name__ == "__main__":
    print(build(ROOT / "dist"))
