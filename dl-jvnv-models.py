from pathlib import Path


from model_manager import ModelManager


BASE_DIR = Path(__file__).resolve().parent


def main() -> None:
    print("JVNVボイスモデルをダウンロードしています...")
    ModelManager.download_jvnv_models(BASE_DIR / "model_assets")

    print("JVNVボイスモデルのダウンロードが完了しました")


if __name__ == "__main__":
    main()
