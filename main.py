import argparse
import json
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any

from numpy.typing import NDArray
from style_bert_vits2.constants import Languages
from style_bert_vits2.nlp import bert_models
from style_bert_vits2.tts_model import TTSModel

from dictionary_manager import DictionaryManager
from model_manager import ModelManager
from tone_generator import ToneGenerator


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = Path(__file__).resolve().parent / "model_assets"
MODEL_NAME = "jvnv-F1-jp"
DICT_DATA_DIR = BASE_DIR / "dict_data"
REQUEST_PATH = BASE_DIR / "request.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="辞書を指定して日本語音声を生成します")
    parser.add_argument(
        "request_path",
        nargs="?",
        type=Path,
        default=REQUEST_PATH,
        help="request JSONのパス（省略時はrequest.json）",
    )
    args = parser.parse_args()

    try:
        project_id, text, raw_request_entries = load_request(args.request_path)
        with DictionaryManager(DICT_DATA_DIR) as dictionary_manager:
            tone_generator = dictionary_manager.get_tonegenerator(
                project_id,
                Languages.JP,
                raw_request_entries,
            )
            model_manager = ModelManager(MODEL_DIR, device="cpu")
            model = model_manager.load_model(MODEL_NAME)
            load_japanese_bert()
            sample = synthesize(
                model,
                text,
                tone_generator,
            )
    except Exception as error:
        print(f"音声生成に失敗しました: {error}", file=sys.stderr)
        raise SystemExit(1) from error

    print(f"{project_id}の辞書で生成した音声を再生します")
    play_wav(*sample)


def load_request(
    request_path: Path = REQUEST_PATH,
) -> tuple[str, str, object]:
    data = json.loads(request_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{request_path}のルートはJSONオブジェクトにしてください")

    project_id = data.get("project_id")
    text = data.get("text")
    if not isinstance(project_id, str) or not project_id.strip():
        raise ValueError(f"{request_path}にproject_idを指定してください")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{request_path}にtextを指定してください")

    return project_id.strip(), text.strip(), data.get("dictionary", [])


def load_japanese_bert() -> None:
    model_id = "ku-nlp/deberta-v2-large-japanese-char-wwm"
    print("日本語BERTモデルを読み込んでいます...")
    bert_models.load_model(Languages.JP, model_id).float()
    bert_models.load_tokenizer(Languages.JP, model_id)


def synthesize(
    model: TTSModel,
    text: str,
    tone_generator: ToneGenerator,
) -> tuple[int, NDArray[Any]]:
    if not tone_generator.entries:
        return model.infer(text=text, language=Languages.JP)

    with tone_generator.use_dictionary():
        instance = tone_generator.openjtalk_dictionary
        if instance is not None and instance.instance is not None:
            for surface, entry in tone_generator.request_entries.items():
                if "reading" not in entry:
                    continue
                actual = "".join(
                    token["read"]
                    for token in instance.instance.run_frontend(surface)
                )
                if actual != entry["reading"]:
                    raise RuntimeError(
                        f"リクエスト辞書が反映されていません: "
                        f"{surface} → {actual} (期待値: {entry['reading']})"
                    )
                print(f"リクエスト辞書を優先: {surface} → {actual}")

        if not any(
            entry["tone"] is not None
            for entry in tone_generator.entries.values()
        ):
            return model.infer(text=text, language=Languages.JP)

        result = tone_generator.generate(text)
        if not result.applied:
            return model.infer(text=text, language=Languages.JP)
        return model.infer(
            text=text,
            language=Languages.JP,
            line_split=False,
            given_tone=result.tones,
        )


def play_wav(sample_rate: int, audio) -> None:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = Path(tmp.name)

    try:
        with wave.open(str(wav_path), "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(audio.tobytes())

        subprocess.run(["afplay", str(wav_path)], check=True)
    except FileNotFoundError:
        print("このCLIはmacOSのafplayコマンドを必要とします", file=sys.stderr)
        raise SystemExit(1)
    except subprocess.CalledProcessError as error:
        print(f"音声再生に失敗しました: {error}", file=sys.stderr)
        raise SystemExit(1)
    finally:
        wav_path.unlink(missing_ok=True)

if __name__ == "__main__":
    main()