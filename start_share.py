import settings  # noqa: F401 - initialize runtime settings before numerical imports
from windows_share import prepare_share_binary

if __name__ == "__main__":
    prepare_share_binary()
    from app import launch_app

    launch_app()
