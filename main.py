import argparse
import csv
import json
import re
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any, TypedDict

import pyopenjtalk
from numpy.typing import NDArray
from style_bert_vits2.constants import Languages
from style_bert_vits2.nlp import bert_models
from style_bert_vits2.nlp.japanese.g2p_utils import kata_tone2phone_tone
from style_bert_vits2.nlp.japanese.mora_list import MORA_KATA_TO_MORA_PHONEMES
from style_bert_vits2.nlp.japanese.normalizer import normalize_text
from style_bert_vits2.nlp.symbols import PUNCTUATIONS
import style_bert_vits2.nlp.japanese.g2p as japanese_g2p
from style_bert_vits2.tts_model import TTSModel, TTSModelHolder


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = Path(__file__).resolve().parent / "model_assets"
MODEL_NAME = "jvnv-F1-jp"
DICT_DATA_DIR = BASE_DIR / "dict_data"
REQUEST_PATH = BASE_DIR / "request.json"
DEFAULT_DICTIONARY_PATH = DICT_DATA_DIR / "default.csv"
DEFAULT_CONTEXT_ID = 1348
DEFAULT_WORD_COST = -10000
MORA_KEYS = tuple(sorted(MORA_KATA_TO_MORA_PHONEMES, key=len, reverse=True))


class DictionaryEntry(TypedDict):
    surface: str
    reading: str
    pronunciation: str
    accent_type: int
    tone: list[int] | None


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
        project_id, text, request_entries = load_request(args.request_path)
        project_path = project_dictionary_path(project_id)
        default_entries = read_dictionary_file(DEFAULT_DICTIONARY_PATH)
        project_entries = read_dictionary_file(project_path)
        effective_entries = {
            **default_entries,
            **project_entries,
            **request_entries,
        }

        if not effective_entries:
            raise ValueError("default.csvとプロジェクト辞書に辞書項目がありません")

        model = find_model()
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
) -> tuple[str, str, dict[str, DictionaryEntry]]:
    data = json.loads(request_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{request_path}のルートはJSONオブジェクトにしてください")

    project_id = data.get("project_id")
    text = data.get("text")
    if not isinstance(project_id, str) or not project_id.strip():
        raise ValueError(f"{request_path}にproject_idを指定してください")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{request_path}にtextを指定してください")

    raw_entries = data.get("dictionary", [])
    request_entries = parse_dictionary_entries(raw_entries, str(request_path))
    return project_id.strip(), text.strip(), request_entries


def project_dictionary_path(project_id: str) -> Path:
    if re.fullmatch(r"[A-Za-z0-9_-]+", project_id) is None:
        raise ValueError(f"不正なproject_idです: {project_id}")

    path = DICT_DATA_DIR / f"{project_id}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"プロジェクト辞書がありません: {path}")
    return path


def read_dictionary_file(path: Path) -> dict[str, DictionaryEntry]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        fieldnames = reader.fieldnames
        allowed_fields = {"surface", "reading", "pronunciation", "accent_type", "tone"}
        has_reading = fieldnames is not None and "reading" in fieldnames
        field_order = (
            ["surface", "reading", "pronunciation", "accent_type", "tone"]
            if has_reading
            else ["surface", "pronunciation", "accent_type", "tone"]
        )
        expected_fields = (
            [field for field in field_order if field in fieldnames]
            if fieldnames is not None
            else []
        )
        if (
            not fieldnames
            or fieldnames[0] != "surface"
            or fieldnames != expected_fields
            or set(fieldnames or ()) - allowed_fields
            or not ({"reading", "pronunciation"} & set(fieldnames or ()))
        ):
            raise ValueError(
                f"{path}のCSVヘッダーはsurface,reading[,pronunciation]"
                "[,accent_type][,tone]にしてください"
            )
        return parse_dictionary_entries(
            [dict(row) for row in reader],
            str(path),
        )


def parse_dictionary_entries(
    raw_entries: Any, source: str
) -> dict[str, DictionaryEntry]:
    if not isinstance(raw_entries, list):
        raise ValueError(f"{source}のdictionaryは配列にしてください")

    entries: dict[str, DictionaryEntry] = {}
    for index, raw_entry in enumerate(raw_entries, start=1):
        if not isinstance(raw_entry, dict):
            raise ValueError(f"{source}の辞書項目{index}はオブジェクトにしてください")

        surface = raw_entry.get("surface")
        if not isinstance(surface, str) or not surface.strip():
            raise ValueError(f"{source}の辞書項目{index}にsurfaceが必要です")

        if "reading" in raw_entry:
            reading = raw_entry["reading"]
            if not isinstance(reading, str) or not reading.strip():
                raise ValueError(f"{source}の辞書項目{index}にreadingが必要です")
            reading = to_katakana(reading.strip())
            raw_pronunciation = raw_entry.get("pronunciation")
            if raw_pronunciation is None:
                pronunciation = reading
            elif isinstance(raw_pronunciation, str):
                pronunciation = (
                    to_katakana(raw_pronunciation.strip()) or reading
                )
            else:
                raise ValueError(
                    f"{source}の辞書項目{index}のpronunciationが不正です"
                )
        else:
            legacy_pronunciation = raw_entry.get("pronunciation")
            if (
                not isinstance(legacy_pronunciation, str)
                or not legacy_pronunciation.strip()
            ):
                raise ValueError(f"{source}の辞書項目{index}にreadingが必要です")
            reading = to_katakana(legacy_pronunciation.strip())
            pronunciation = reading

        surface = surface.strip()
        if surface in entries:
            raise ValueError(f"{source}にsurfaceの重複があります: {surface}")
        count_mora(reading)
        mora_count = count_mora(pronunciation)
        raw_accent_type = raw_entry.get("accent_type", 0)
        if raw_accent_type is None or raw_accent_type == "":
            accent_type = 0
        elif isinstance(raw_accent_type, bool):
            raise ValueError(f"{source}の辞書項目{index}のaccent_typeが不正です")
        elif isinstance(raw_accent_type, int):
            accent_type = raw_accent_type
        elif isinstance(raw_accent_type, str):
            try:
                accent_type = int(raw_accent_type)
            except ValueError as error:
                raise ValueError(
                    f"{source}の辞書項目{index}のaccent_typeが不正です"
                ) from error
        else:
            raise ValueError(f"{source}の辞書項目{index}のaccent_typeが不正です")
        if not 0 <= accent_type <= mora_count:
            raise ValueError(
                f"{source}の辞書項目{index}のaccent_typeは"
                f"0から{mora_count}の範囲で指定してください"
            )
        tone = parse_mora_tones(raw_entry.get("tone"), mora_count, source, index)
        entries[surface] = {
            "surface": surface,
            "reading": reading,
            "pronunciation": pronunciation,
            "accent_type": accent_type,
            "tone": tone,
        }

    return entries


def to_katakana(text: str) -> str:
    return "".join(
        chr(ord(character) + 0x60)
        if "\u3041" <= character <= "\u3096"
        else character
        for character in text
    )


def count_mora(pronunciation: str) -> int:
    return len(split_mora(pronunciation))


def split_mora(pronunciation: str) -> list[str]:
    position = 0
    moras = []
    while position < len(pronunciation):
        if pronunciation[position] == "ー":
            moras.append("ー")
            position += 1
            continue
        mora = next(
            (
                candidate
                for candidate in MORA_KEYS
                if pronunciation.startswith(candidate, position)
            ),
            None,
        )
        if mora is None:
            raise ValueError(
                f"読みはカタカナで指定してください: {pronunciation}"
            )
        position += len(mora)
        moras.append(mora)
    return moras


def parse_mora_tones(
    raw_tone: Any, mora_count: int, source: str, index: int
) -> list[int] | None:
    if raw_tone is None or (isinstance(raw_tone, str) and not raw_tone.strip()):
        return None
    if isinstance(raw_tone, str):
        try:
            raw_tone = json.loads(raw_tone)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"{source}の辞書項目{index}のtoneはJSON配列で指定してください"
            ) from error
    if not isinstance(raw_tone, list) or any(
        isinstance(value, bool) or not isinstance(value, int) or value not in (0, 1)
        for value in raw_tone
    ):
        raise ValueError(
            f"{source}の辞書項目{index}のtoneは0/1の整数配列で指定してください"
        )
    if len(raw_tone) != mora_count:
        raise ValueError(
            f"{source}の辞書項目{index}のtoneは"
            f"{mora_count}モーラ分指定してください"
        )
    return raw_tone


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
    text: str, entries: dict[str, DictionaryEntry]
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
    tone_entries: dict[str, DictionaryEntry] = {}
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


def find_model() -> TTSModel:
    if not MODEL_DIR.exists():
        raise RuntimeError(
            "モデルが見つかりません。先に uv run dl-jvnv-models.py を実行してください"
        )

    model_holder = TTSModelHolder(MODEL_DIR, "cpu")

    if MODEL_NAME not in model_holder.model_names:
        raise RuntimeError(
            f"モデルが見つかりません。先に uv run dl-jvnv-models.py を実行してください"
        )

    model_path = model_holder.model_files_dict[MODEL_NAME][0]
    model = TTSModel(
        model_path=model_path,
        config_path=MODEL_DIR / MODEL_NAME / "config.json",
        style_vec_path=MODEL_DIR / MODEL_NAME / "style_vectors.npy",
        device="cpu",
    )
    model.load()
    return model


def load_japanese_bert() -> None:
    model_id = "ku-nlp/deberta-v2-large-japanese-char-wwm"
    print("日本語BERTモデルを読み込んでいます...")
    bert_models.load_model(Languages.JP, model_id).float()
    bert_models.load_tokenizer(Languages.JP, model_id)


def synthesize(
    model: TTSModel,
    text: str,
    entries: dict[str, DictionaryEntry],
    request_entries: dict[str, DictionaryEntry],
    temp_dir: Path,
) -> tuple[int, NDArray[Any]]:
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
                    f"{entry['accent_type']}/{count_mora(pronunciation)}",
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