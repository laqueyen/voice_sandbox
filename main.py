import argparse
import csv
import json
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any, cast

import pyopenjtalk
from numpy.typing import NDArray
from style_bert_vits2.constants import Languages
from style_bert_vits2.nlp import bert_models
from style_bert_vits2.nlp.japanese.g2p_utils import kata_tone2phone_tone
from style_bert_vits2.nlp.japanese.mora_list import MORA_KATA_TO_MORA_PHONEMES
from style_bert_vits2.nlp.japanese.normalizer import normalize_text
from style_bert_vits2.nlp.symbols import PUNCTUATIONS
import style_bert_vits2.nlp.japanese.g2p as japanese_g2p
from style_bert_vits2.tts_model import TTSModel

from dictionary_manager import (
    DictionaryManager,
    JapaneseDictionaryEntry,
    count_mora,
    split_mora,
)
from model_manager import ModelManager


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = Path(__file__).resolve().parent / "model_assets"
MODEL_NAME = "jvnv-F1-jp"
DICT_DATA_DIR = BASE_DIR / "dict_data"
REQUEST_PATH = BASE_DIR / "request.json"
DEFAULT_CONTEXT_ID = 1348
DEFAULT_WORD_COST = -10000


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
        dictionary_manager = DictionaryManager(DICT_DATA_DIR)
        request_entries = cast(
            dict[str, JapaneseDictionaryEntry],
            DictionaryManager.normalize_entries(
                "JP",
                raw_request_entries,
                str(args.request_path),
            ),
        )
        effective_entries = cast(
            dict[str, JapaneseDictionaryEntry],
            dictionary_manager.create_request_dictionary(
                project_id,
                "JP",
                request_entries,
            ).entries,
        )

        model_manager = ModelManager(MODEL_DIR, device="cpu")
        model = model_manager.load_model(MODEL_NAME)
        load_japanese_bert()

        with tempfile.TemporaryDirectory(prefix="project-dictionaries-") as temp_dir:
            sample = synthesize(
                model,
                text,
                effective_entries,
                request_entries,
                Path(temp_dir),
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


def mora_tones_to_phone_tones(
    pronunciation: str, mora_tones: list[int]
) -> list[int]:
    morae = split_mora(pronunciation)
    if len(morae) != len(mora_tones):
        raise ValueError("toneの要素数が発音のモーラ数と一致しません")

    vowel_to_mora = {"a": "ア", "i": "イ", "u": "ウ", "e": "エ", "o": "オ"}
    expanded: list[tuple[str, int]] = []
    previous_vowel: str | None = None
    for mora, tone in zip(morae, mora_tones):
        if mora == "ー":
            if previous_vowel not in vowel_to_mora:
                raise ValueError(
                    f"長音符の前に長音化できる母音がありません: {pronunciation}"
                )
            mora = vowel_to_mora[previous_vowel]

        expanded.append((mora, tone))
        _, vowel = MORA_KATA_TO_MORA_PHONEMES[mora]
        previous_vowel = vowel if vowel in vowel_to_mora else None

    return [tone for _, tone in kata_tone2phone_tone(expanded)[1:-1]]


def build_phone_tones(
    text: str, entries: dict[str, JapaneseDictionaryEntry]
) -> tuple[list[str], list[int], bool]:
    normalized_text = normalize_text(text)
    phones, tones, word2ph = japanese_g2p.g2p(
        normalized_text,
        use_jp_extra=True,
        raise_yomi_error=False,
    )
    words, _ = japanese_g2p.text_to_sep_kata(
        normalized_text,
        raise_yomi_error=False,
    )

    tokenizer = bert_models.load_tokenizer(Languages.JP)
    tone_entries: dict[str, JapaneseDictionaryEntry] = {}
    for entry in entries.values():
        if entry["tone"] is None:
            continue
        surface_words, _ = japanese_g2p.text_to_sep_kata(
            normalize_text(entry["surface"]),
            raise_yomi_error=False,
        )
        if len(surface_words) != 1:
            raise ValueError(
                f"toneを指定するsurfaceは1単語である必要があります: {entry['surface']}"
            )
        tone_entries[surface_words[0]] = entry

    word2ph_position = 1
    phone_position = 1
    applied = False
    for word in words:
        token_count = 1 if word in PUNCTUATIONS else len(tokenizer.tokenize(word))
        token_phone_counts = word2ph[
            word2ph_position : word2ph_position + token_count
        ]
        if len(token_phone_counts) != token_count:
            raise RuntimeError("単語と音素の対応付けに失敗しました")
        phone_count = sum(token_phone_counts)
        entry = tone_entries.get(word)
        if entry is not None:
            custom_tones = mora_tones_to_phone_tones(
                entry["pronunciation"],
                entry["tone"] or [],
            )
            if len(custom_tones) != phone_count:
                raise ValueError(
                    f"{entry['surface']}のtoneを音素列に対応付けできません"
                )
            tones[phone_position : phone_position + phone_count] = custom_tones
            applied = True
        word2ph_position += token_count
        phone_position += phone_count

    if (
        word2ph_position != len(word2ph) - 1
        or phone_position != len(phones) - 1
    ):
        raise RuntimeError("文全体の単語・音素の対応付けに失敗しました")
    return phones, tones, applied


def load_japanese_bert() -> None:
    model_id = "ku-nlp/deberta-v2-large-japanese-char-wwm"
    print("日本語BERTモデルを読み込んでいます...")
    bert_models.load_model(Languages.JP, model_id).float()
    bert_models.load_tokenizer(Languages.JP, model_id)


def synthesize(
    model: TTSModel,
    text: str,
    entries: dict[str, JapaneseDictionaryEntry],
    request_entries: dict[str, JapaneseDictionaryEntry],
    temp_dir: Path,
) -> tuple[int, NDArray[Any]]:
    if not entries:
        return model.infer(text=text, language=Languages.JP)

    csv_path = temp_dir / "effective_dictionary.csv"
    dic_path = temp_dir / "effective_dictionary.dic"
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        for entry in entries.values():
            reading = entry["reading"]
            pronunciation = entry["pronunciation"]
            writer.writerow(
                [
                    entry["surface"],
                    DEFAULT_CONTEXT_ID,
                    DEFAULT_CONTEXT_ID,
                    DEFAULT_WORD_COST,
                    "名詞",
                    "固有名詞",
                    "一般",
                    "*",
                    "*",
                    "*",
                    "*",
                    reading,
                    pronunciation,
                    f"0/{count_mora(pronunciation)}",
                    "*",
                ]
            )

    pyopenjtalk.mecab_dict_index(str(csv_path), str(dic_path))
    if not dic_path.is_file():
        raise RuntimeError("辞書のコンパイルに失敗しました")

    instance = pyopenjtalk.OpenJTalk(
        dn_mecab=pyopenjtalk.OPEN_JTALK_DICT_DIR,
        userdic=str(dic_path).encode("utf-8"),
    )
    for surface, entry in request_entries.items():
        actual = "".join(
            token["read"] for token in instance.run_frontend(surface)
        )
        if actual != entry["reading"]:
            raise RuntimeError(
                f"リクエスト辞書が反映されていません: "
                f"{surface} → {actual} (期待値: {entry['reading']})"
            )
        print(f"リクエスト辞書を優先: {surface} → {actual}")

    previous_backend = japanese_g2p.pyopenjtalk
    japanese_g2p.pyopenjtalk = OpenJTalkFrontend(instance)
    try:
        if not any(entry["tone"] is not None for entry in entries.values()):
            return model.infer(text=text, language=Languages.JP)

        _, tones, applied = build_phone_tones(text, entries)
        if not applied:
            return model.infer(text=text, language=Languages.JP)
        return model.infer(
            text=text,
            language=Languages.JP,
            line_split=False,
            given_tone=tones,
        )
    finally:
        japanese_g2p.pyopenjtalk = previous_backend


class OpenJTalkFrontend:
    def __init__(self, instance: Any) -> None:
        self.instance = instance

    def run_frontend(self, text: str) -> list[dict[str, Any]]:
        return self.instance.run_frontend(text)

    def make_label(self, njd_features: Any) -> list[str]:
        return self.instance.make_label(njd_features)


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