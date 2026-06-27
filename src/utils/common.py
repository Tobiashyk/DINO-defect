import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DINOV3_REPO = PROJECT_ROOT / 'dinov3'
DEFAULT_DINOV3_WEIGHTS = PROJECT_ROOT / 'weights'


def _resolve_path(cli_value, env_key, default_path=None):
    path_str = cli_value or os.getenv(env_key)
    if path_str:
        path = Path(path_str).expanduser().resolve()
    elif default_path is not None:
        path = Path(default_path).expanduser().resolve()
    else:
        raise ValueError(
            f"{env_key} not provided. Pass it via CLI, set {env_key} in .env, or create {default_path}"
        )

    if not path.exists():
        raise FileNotFoundError(f"{env_key} path does not exist: {path}")
    return str(path)


def get_dinov3_paths(repo_dir=None, weights_dir=None):
    repo_path = _resolve_path(repo_dir, 'DINOv3_REPO', DEFAULT_DINOV3_REPO)
    weights_path = _resolve_path(weights_dir, 'DINOv3_WEIGHTS', DEFAULT_DINOV3_WEIGHTS)
    return repo_path, weights_path


if __name__ == '__main__':
    try:
        repo, weights = get_dinov3_paths()
        print(f'DINOv3 Repository: {repo}')
        print(f'DINOv3 Weights: {weights}')
    except (ValueError, FileNotFoundError) as e:
        print(f'Error: {e}')
