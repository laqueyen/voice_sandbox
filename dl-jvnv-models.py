from pathlib import Path


from model_manager import ModelManager


BASE_DIR = Path(__file__).resolve().parent


def main() -> None:
    model_manager = ModelManager(BASE_DIR / "model_assets")
    print("JVNVボイスモデルをダウンロードしています...")
    model_manager.download_jvnv_models()

    print("日本語BERTモデルをダウンロードしています...")
    model_manager.download_japanese_bert()
    print("モデルのダウンロードが完了しました")


if __name__ == "__main__":
    main()
