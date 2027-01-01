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
from style_bert_vits2.tts_model import TTSModel

from dictionary_manager import DictionaryManager
from model_manager import ModelManager
from tone_generator import ToneGenerator, normalize_language


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model_assets"
MODEL_NAME = "jvnv-F1-jp"
DICT_DATA_DIR = BASE_DIR / "dict_data"
REQUEST_PATH = BASE_DIR / "request.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="辞書を指定して音声を生成します")
    parser.add_argument(
        "request_path",
        nargs="?",
        type=Path,
        default=REQUEST_PATH,
        help="request JSONのパス（省略時はrequest.json）",
    )
    args = parser.parse_args()

    try:
        project_id, language, text, request_entries = load_request(args.request_path)
        dictionary_manager = DictionaryManager(DICT_DATA_DIR)
        tone_generator = dictionary_manager.get_tonegenerator(
            project_id,
            language,
            request_entries,
        )
        model_manager = ModelManager(MODEL_DIR, device="cpu")
        model = model_manager.load_model(MODEL_NAME)
        if language == Languages.JP:
            ModelManager.load_japanese_bert()
        else:
            ModelManager.load_english_bert()
        sample = synthesize(model, text, tone_generator, language)
    except Exception as error:
        print(f"音声生成に失敗しました: {error}", file=sys.stderr)
        raise SystemExit(1) from error

    print(f"{project_id}の辞書で生成した音声を再生します")
    play_wav(*sample)


def load_request(
    request_path: Path = REQUEST_PATH,
) -> tuple[str, Languages, str, list[dict[str, object]]]:
    data = json.loads(request_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{request_path}のルートはJSONオブジェクトにしてください")

    project_id = data.get("project_id")
    text = data.get("text")
    language = normalize_language(data.get("language", Languages.JP))
    if not isinstance(project_id, str) or not project_id.strip():
        raise ValueError(f"{request_path}にproject_idを指定してください")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{request_path}にtextを指定してください")

    raw_entries = data.get("dictionary", [])
    if not isinstance(raw_entries, list) or any(
        not isinstance(entry, dict) for entry in raw_entries
    ):
        raise ValueError(f"{request_path}のdictionaryはオブジェクトの配列にしてください")
    return project_id.strip(), language, text.strip(), raw_entries


def synthesize(
    model: TTSModel,
    text: str,
    tone_generator: ToneGenerator,
    language: Languages,
) -> tuple[int, NDArray[Any]]:
    with tone_generator.activate():
        tones = tone_generator.generate(text)
        return model.infer(
            text=text,
            language=language,
            line_split=False,
            given_tone=tones,
        )


def play_wav(sample_rate: int, audio: NDArray[Any]) -> None:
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
        raise SystemExit(1) from error
    finally:
        wav_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
