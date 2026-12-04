"""Configuration bundle import/export utilities.

The bundle contains the complete runtime configuration directory used by the
GUI, including JSON settings and binary/color sample images.  The ZIP is kept
portable by validating every member and verifying SHA-256 hashes before the
current configuration is replaced.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import zipfile
import uuid
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Dict, Iterable


APP_ID = "conveyor-upper"
FORMAT_VERSION = 1
MANIFEST_NAME = "manifest.json"


class ConfigBundleError(ValueError):
    """Raised when a configuration bundle cannot be exported or imported."""


def default_config_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "config"


def _iter_config_files(config_dir: Path) -> Iterable[Path]:
    for path in sorted(config_dir.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            yield path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_relative_name(name: str) -> str:
    posix = PurePosixPath(name)
    if not name or posix.is_absolute() or ".." in posix.parts or posix.name in ("", ".", ".."):
        raise ConfigBundleError(f"非法配置文件路径: {name}")
    normalized = str(posix)
    if normalized != name:
        raise ConfigBundleError(f"配置文件路径必须使用规范相对路径: {name}")
    return normalized


def export_config_bundle(destination: str | os.PathLike[str], config_dir: str | os.PathLike[str] | None = None) -> Path:
    """Write a validated ZIP bundle containing ``config_dir``."""
    source = Path(config_dir) if config_dir is not None else default_config_dir()
    if not source.is_dir():
        raise ConfigBundleError(f"配置目录不存在: {source}")

    output = Path(destination).expanduser()
    if output.exists() and output.is_dir():
        raise ConfigBundleError(f"导出目标是目录: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    files = list(_iter_config_files(source))
    if not files:
        raise ConfigBundleError("配置目录为空，无法导出")

    manifest = {
        "app": APP_ID,
        "format_version": FORMAT_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "files": {},
    }
    for path in files:
        relative = _safe_relative_name(path.relative_to(source).as_posix())
        manifest["files"][relative] = _sha256(path)

    tmp_fd, tmp_name = tempfile.mkstemp(prefix=".config-bundle-", suffix=".zip", dir=str(output.parent))
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)
    try:
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(MANIFEST_NAME, json.dumps(manifest, ensure_ascii=False, indent=2))
            for path in files:
                relative = path.relative_to(source).as_posix()
                archive.write(path, relative)
        tmp_path.replace(output)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return output


def _read_manifest(archive: zipfile.ZipFile) -> dict:
    try:
        raw = archive.read(MANIFEST_NAME)
        manifest = json.loads(raw.decode("utf-8"))
    except (KeyError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConfigBundleError("配置包缺少有效的 manifest.json") from exc
    if manifest.get("app") != APP_ID:
        raise ConfigBundleError("配置包应用标识不匹配")
    if manifest.get("format_version") != FORMAT_VERSION:
        raise ConfigBundleError("配置包格式版本不兼容")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ConfigBundleError("配置包文件清单无效")
    for name, digest in files.items():
        _safe_relative_name(name)
        if not isinstance(digest, str) or len(digest) != 64:
            raise ConfigBundleError(f"配置文件哈希无效: {name}")
    return manifest


def _replace_config_dir(staging: Path, config_dir: Path) -> None:
    config_dir.parent.mkdir(parents=True, exist_ok=True)
    backup = config_dir.with_name(f".config-backup-{os.getpid()}-{uuid.uuid4().hex}")
    moved_old = False
    try:
        if config_dir.exists():
            config_dir.replace(backup)
            moved_old = True
        staging.replace(config_dir)
    except Exception:
        if moved_old and backup.exists() and not config_dir.exists():
            backup.replace(config_dir)
        raise
    else:
        shutil.rmtree(backup, ignore_errors=True)


def _normalize_imported_paths(config_dir: Path) -> None:
    """Clear unavailable absolute model paths so imported configs remain usable."""
    path = config_dir / "production_config.json"
    if not path.is_file():
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    model_path = data.get("model_path")
    if isinstance(model_path, str) and os.path.isabs(model_path) and not Path(model_path).exists():
        data["model_path"] = ""
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def import_config_bundle(source: str | os.PathLike[str], config_dir: str | os.PathLike[str] | None = None) -> Path:
    """Validate and atomically replace ``config_dir`` from a bundle."""
    bundle = Path(source).expanduser()
    if not bundle.is_file():
        raise ConfigBundleError(f"配置包不存在: {bundle}")
    config_dir_path = Path(config_dir) if config_dir is not None else default_config_dir()

    with zipfile.ZipFile(bundle, "r") as archive:
        manifest = _read_manifest(archive)
        names = set(archive.namelist())
        expected = set(manifest["files"]) | {MANIFEST_NAME}
        if names != expected:
            raise ConfigBundleError("配置包文件清单与 ZIP 内容不一致")
        for info in archive.infolist():
            _safe_relative_name(info.filename)
            if info.is_dir() or (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ConfigBundleError(f"配置包包含目录或符号链接: {info.filename}")

        config_dir_path.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".config-import-", dir=str(config_dir_path.parent)))
        try:
            archive.extractall(staging)
            for name, expected_digest in manifest["files"].items():
                actual = _sha256(staging / name)
                if actual != expected_digest:
                    raise ConfigBundleError(f"配置文件校验失败: {name}")
            _normalize_imported_paths(staging)
            _replace_config_dir(staging, config_dir_path)
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
    return config_dir_path


__all__ = [
    "APP_ID",
    "FORMAT_VERSION",
    "ConfigBundleError",
    "default_config_dir",
    "export_config_bundle",
    "import_config_bundle",
]
