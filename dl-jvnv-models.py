from huggingface_hub import snapshot_download


VOICE_MODEL_REPO = "litagin/style_bert_vits2_jvnv"
BERT_MODEL_REPO = "ku-nlp/deberta-v2-large-japanese-char-wwm"
MODEL_DIR = "model_assets"


def main() -> None:
    print("JVNVボイスモデルをダウンロードしています...")
    snapshot_download(
        repo_id=VOICE_MODEL_REPO,
        allow_patterns=[
            "jvnv-F1-jp/config.json",
            "jvnv-F1-jp/jvnv-F1-jp_e160_s14000.safetensors",
            "jvnv-F1-jp/style_vectors.npy",
        ],
        local_dir=MODEL_DIR,
    )

    print("日本語BERTモデルをダウンロードしています...")
    snapshot_download(repo_id=BERT_MODEL_REPO)
    print("モデルのダウンロードが完了しました")


if __name__ == "__main__":
    main()
