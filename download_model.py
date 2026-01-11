import os
import shutil
from pathlib import Path

from modelscope import snapshot_download
from modelscope.hub.api import HubApi


def _is_truthy(value: str | None) -> bool:
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _login_if_token_provided() -> None:
    token = os.getenv("MODELSCOPE_API_TOKEN")
    if not token:
        return
    HubApi().login(token)


def _materialize_snapshot(snapshot_path: str, model_id: str, model_root_dir: str) -> str:
    snapshot_dir = Path(snapshot_path)
    if not snapshot_dir.exists():
        raise FileNotFoundError(f"snapshot_download 返回路径不存在: {snapshot_path}")

    dst_dir = Path(model_root_dir) / model_id
    if dst_dir.exists() and any(dst_dir.iterdir()):
        return str(dst_dir)

    tmp_dir = Path(str(dst_dir) + ".tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(snapshot_dir, tmp_dir, dirs_exist_ok=True)
    if dst_dir.exists():
        shutil.rmtree(dst_dir, ignore_errors=True)
    tmp_dir.replace(dst_dir)
    return str(dst_dir)


def _download_one(model_id: str, revision: str, model_root_dir: str) -> str:
    cache_dir = os.getenv("MODELSCOPE_CACHE_DIR", str(Path.home() / ".cache" / "modelscope"))
    snapshot_path = snapshot_download(model_id=model_id, revision=revision, cache_dir=cache_dir)
    Path(model_root_dir).mkdir(parents=True, exist_ok=True)
    return _materialize_snapshot(snapshot_path=snapshot_path, model_id=model_id, model_root_dir=model_root_dir)


def main() -> None:
    _login_if_token_provided()

    model_id = os.getenv("MODEL_ID", "Hjw112358/823198992_v12")

    model_revision = os.getenv("MODEL_REVISION", "master")
    model_dir = os.getenv("MODEL_DIR", "./local-model")
    _download_one(model_id=model_id, revision=model_revision, model_root_dir=model_dir)

    if _is_truthy(os.getenv("ENABLE_DRAFT_MODEL")):
        draft_model_id = os.getenv("DRAFT_MODEL_ID")
        if not draft_model_id:
            raise RuntimeError("ENABLE_DRAFT_MODEL=1 但未设置 DRAFT_MODEL_ID")
        draft_revision = os.getenv("DRAFT_MODEL_REVISION", "master")
        draft_dir = os.getenv("DRAFT_MODEL_DIR", "./local-draft-model")
        _download_one(model_id=draft_model_id, revision=draft_revision, model_root_dir=draft_dir)


if __name__ == "__main__":
    main()
