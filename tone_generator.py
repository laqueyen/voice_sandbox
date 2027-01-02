from __future__ import annotations

import csv
import tempfile
from contextlib import contextmanager
from pathlib import Path
from threading import RLock
from typing import Any, Iterator, Mapping
from weakref import finalize

import pyopenjtalk
from style_bert_vits2.constants import Languages
from style_bert_vits2.nlp import bert_models
from style_bert_vits2.nlp.english.normalizer import normalize_text as normalize_text_en
from style_bert_vits2.nlp.japanese.g2p_utils import kata_tone2phone_tone
from style_bert_vits2.nlp.japanese.mora_list import MORA_KATA_TO_MORA_PHONEMES
from style_bert_vits2.nlp.japanese.normalizer import normalize_text
from style_bert_vits2.nlp.symbols import PUNCTUATIONS
import style_bert_vits2.nlp.english.g2p as english_g2p
import style_bert_vits2.nlp.japanese.g2p as japanese_g2p


OPENJTALK_CONTEXT_ID = 1348
OPENJTALK_WORD_COST = -10000
MORA_KEYS = tuple(sorted(MORA_KATA_TO_MORA_PHONEMES, key=len, reverse=True))
_G2P_LOCK = RLock()
_MISSING = object()


def normalize_language(language: Languages | str) -> Languages:
    if isinstance(language, Languages):
        normalized = language
    else:
        try:
            normalized = Languages[language.strip().upper()]
        except (KeyError, AttributeError) as error:
            raise ValueError(f"未対応の言語です: {language}") from error
    if normalized not in (Languages.JP, Languages.EN):
        raise ValueError(f"未対応の言語です: {language}")
    return normalized


def language_suffix(language: Languages) -> str:
    return "jp" if language == Languages.JP else "en"


class ToneGenerator:
    def __init__(
        self,
        language: Languages | str,
        entries: Mapping[str, Mapping[str, object]],
    ) -> None:
        self.language = normalize_language(language)
        self.entries = {surface: dict(entry) for surface, entry in entries.items()}
        self._temporary_directory: tempfile.TemporaryDirectory[str] | None = None
        self._cleanup: finalize | None = None
        self._openjtalk: pyopenjtalk.OpenJTalk | None = None
        self._english_pronunciations: dict[str, list[list[str]]] = {}
        self._english_tones: dict[str, list[int]] = {}

        if self.language == Languages.JP:
            self._build_japanese_dictionary()
        else:
            self._prepare_english_dictionary()

    @contextmanager
    def activate(self) -> Iterator[None]:
        with _G2P_LOCK:
            previous_backend = japanese_g2p.pyopenjtalk
            previous_english: dict[str, object] = {}
            if self._openjtalk is not None:
                japanese_g2p.pyopenjtalk = OpenJTalkFrontend(self._openjtalk)
            for surface, pronunciation in self._english_pronunciations.items():
                previous_english[surface] = english_g2p.eng_dict.get(
                    surface, _MISSING
                )
                english_g2p.eng_dict[surface] = pronunciation
            try:
                yield
            finally:
                japanese_g2p.pyopenjtalk = previous_backend
                for surface, pronunciation in previous_english.items():
                    if pronunciation is _MISSING:
                        del english_g2p.eng_dict[surface]
                    else:
                        english_g2p.eng_dict[surface] = pronunciation

    def generate(self, text: str) -> list[int]:
        with self.activate():
            if self.language == Languages.JP:
                return self._generate_japanese(text)
            return self._generate_english(text)

    def close(self) -> None:
        if self._cleanup is not None:
            self._cleanup()

    def _build_japanese_dictionary(self) -> None:
        entries_with_reading = {
            surface: entry
            for surface, entry in self.entries.items()
            if entry.get("reading")
        }
        if not entries_with_reading:
            return

        self._temporary_directory = tempfile.TemporaryDirectory(
            prefix="tone-generator-openjtalk-"
        )
        self._cleanup = finalize(self, self._temporary_directory.cleanup)
        directory = Path(self._temporary_directory.name)
        csv_path = directory / "user_dictionary.csv"
        dic_path = directory / "user_dictionary.dic"
        with csv_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            for surface, entry in entries_with_reading.items():
                reading = _to_katakana(_required_text(entry, "reading", surface))
                pronunciation = _to_katakana(
                    str(entry.get("pronunciation") or reading)
                )
                mora_count = count_mora(pronunciation)
                priority = int(entry.get("priority", 5))
                writer.writerow(
                    [
                        surface,
                        OPENJTALK_CONTEXT_ID,
                        OPENJTALK_CONTEXT_ID,
                        OPENJTALK_WORD_COST - priority,
                        "名詞",
                        "固有名詞",
                        "一般",
                        "*",
                        "*",
                        "*",
                        "*",
                        reading,
                        pronunciation,
                        f"0/{mora_count}",
                        "*",
                    ]
                )

        pyopenjtalk.mecab_dict_index(str(csv_path), str(dic_path))
        self._openjtalk = pyopenjtalk.OpenJTalk(
            dn_mecab=pyopenjtalk.OPEN_JTALK_DICT_DIR,
            userdic=str(dic_path).encode("utf-8"),
        )

    def _prepare_english_dictionary(self) -> None:
        for surface, entry in self.entries.items():
            pronunciation = entry.get("pronunciation")
            if pronunciation is not None:
                if not isinstance(pronunciation, Mapping):
                    raise ValueError(f"{surface}のpronunciationはオブジェクトが必要です")
                phonemes = pronunciation.get("phonemes")
                stress = pronunciation.get("stress")
                if (
                    not isinstance(phonemes, list)
                    or not isinstance(stress, list)
                    or len(phonemes) != len(stress)
                ):
                    raise ValueError(
                        f"{surface}のpronunciationには同じ長さのphonemesとstressが必要です"
                    )
                encoded_phonemes = []
                for phoneme, value in zip(phonemes, stress):
                    if (
                        not isinstance(phoneme, str)
                        or isinstance(value, bool)
                        or not isinstance(value, int)
                        or value not in (0, 1, 2)
                    ):
                        raise ValueError(
                            f"{surface}のpronunciationが不正です"
                        )
                    encoded_phonemes.append(
                        f"{phoneme.rstrip('012')}{value}"
                    )
                self._english_pronunciations[surface.upper()] = [
                    encoded_phonemes
                ]

            tone = entry.get("tone")
            if tone is not None:
                self._english_tones[surface.upper()] = _validated_tones(
                    tone, range(4), surface
                )

    def _generate_japanese(self, text: str) -> list[int]:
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
        tone_entries: list[tuple[str, list[str], list[int]]] = []
        for surface, entry in self.entries.items():
            tone = entry.get("tone")
            if tone is None:
                continue
            surface_words, surface_readings = japanese_g2p.text_to_sep_kata(
                normalize_text(surface),
                raise_yomi_error=False,
            )
            if not surface_words or len(surface_words) != len(surface_readings):
                raise ValueError(f"{surface}の単語と読みを対応付けできません")
            pronunciation = _to_katakana(
                str(
                    entry.get("pronunciation")
                    or entry.get("reading")
                    or "".join(surface_readings)
                )
            )
            tone_entries.append(
                (
                    surface,
                    surface_words,
                    _mora_tones_to_phone_tones(
                        pronunciation,
                        _validated_tones(tone, (0, 1), surface),
                    ),
                )
            )

        token_position = 1
        phone_position = 1
        word_positions: list[tuple[int, int]] = []
        for word in words:
            token_count = 1 if word in PUNCTUATIONS else len(tokenizer.tokenize(word))
            token_phone_counts = word2ph[
                token_position : token_position + token_count
            ]
            if len(token_phone_counts) != token_count:
                raise RuntimeError("単語と音素の対応付けに失敗しました")
            phone_count = sum(token_phone_counts)
            word_positions.append(
                (phone_position, phone_position + phone_count)
            )
            token_position += token_count
            phone_position += phone_count

        if (
            token_position != len(word2ph) - 1
            or phone_position != len(phones) - 1
        ):
            raise RuntimeError("文全体の単語・音素の対応付けに失敗しました")

        for surface, surface_words, custom_tones in tone_entries:
            word_count = len(surface_words)
            for start in range(len(words) - word_count + 1):
                if words[start : start + word_count] != surface_words:
                    continue
                phone_start = word_positions[start][0]
                phone_end = word_positions[start + word_count - 1][1]
                if len(custom_tones) != phone_end - phone_start:
                    raise ValueError(
                        f"{surface}のtoneを生成音素に対応付けできません"
                    )
                tones[phone_start:phone_end] = custom_tones
        return tones

    def _generate_english(self, text: str) -> list[int]:
        normalized_text = normalize_text_en(text)
        phones, tones, word2ph = english_g2p.g2p(normalized_text)
        words = getattr(english_g2p, "__text_to_words")(normalized_text)
        token_position = 1
        phone_position = 1

        for word in words:
            token_count = len(word)
            token_phone_counts = word2ph[
                token_position : token_position + token_count
            ]
            if len(token_phone_counts) != token_count:
                raise RuntimeError("単語と音素の対応付けに失敗しました")
            phone_count = sum(token_phone_counts)
            custom_tones = self._english_tones.get("".join(word).upper())
            if custom_tones is not None:
                if len(custom_tones) != phone_count:
                    raise ValueError(
                        f"{''.join(word)}のtoneを生成音素に対応付けできません"
                    )
                tones[phone_position : phone_position + phone_count] = custom_tones
            token_position += token_count
            phone_position += phone_count

        if (
            token_position != len(word2ph) - 1
            or phone_position != len(phones) - 1
        ):
            raise RuntimeError("文全体の単語・音素の対応付けに失敗しました")
        return tones


class OpenJTalkFrontend:
    def __init__(self, instance: pyopenjtalk.OpenJTalk) -> None:
        self._instance = instance

    def run_frontend(self, text: str) -> list[dict[str, Any]]:
        return self._instance.run_frontend(text)

    def make_label(self, njd_features: Any) -> list[str]:
        return self._instance.make_label(njd_features)


def count_mora(pronunciation: str) -> int:
    return len(_split_mora(pronunciation))


def _required_text(entry: Mapping[str, object], key: str, surface: str) -> str:
    value = entry.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{surface}に{key}が必要です")
    return value.strip()


def _validated_tones(
    value: object, allowed: range | tuple[int, ...], surface: str
) -> list[int]:
    if not isinstance(value, list) or any(
        isinstance(tone, bool)
        or not isinstance(tone, int)
        or tone not in allowed
        for tone in value
    ):
        raise ValueError(f"{surface}のtoneが不正です")
    return value


def _to_katakana(text: str) -> str:
    return "".join(
        chr(ord(character) + 0x60)
        if "\u3041" <= character <= "\u3096"
        else character
        for character in text
    )


def _split_mora(pronunciation: str) -> list[str]:
    moras = []
    position = 0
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
            raise ValueError(f"読みはカタカナで指定してください: {pronunciation}")
        moras.append(mora)
        position += len(mora)
    return moras


def _mora_tones_to_phone_tones(
    pronunciation: str, mora_tones: list[int]
) -> list[int]:
    moras = _split_mora(pronunciation)
    if len(moras) != len(mora_tones):
        raise ValueError(f"{pronunciation}のtoneは{len(moras)}モーラ分必要です")

    vowel_to_mora = {"a": "ア", "i": "イ", "u": "ウ", "e": "エ", "o": "オ"}
    expanded = []
    previous_vowel: str | None = None
    for mora, tone in zip(moras, mora_tones):
        if mora == "ー":
            if previous_vowel not in vowel_to_mora:
                raise ValueError(f"長音符の直前の母音を判定できません: {pronunciation}")
            mora = vowel_to_mora[previous_vowel]
        expanded.append((mora, tone))
        _, vowel = MORA_KATA_TO_MORA_PHONEMES[mora]
        previous_vowel = vowel if vowel in vowel_to_mora else None
    return [tone for _, tone in kata_tone2phone_tone(expanded)[1:-1]]
