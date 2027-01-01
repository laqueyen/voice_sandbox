from contextlib import contextmanager
from threading import RLock
from typing import Any, Callable, Iterator

from style_bert_vits2.constants import Languages
from style_bert_vits2.nlp import bert_models
from style_bert_vits2.nlp.english.g2p import g2p as english_g2p
from style_bert_vits2.nlp.english.normalizer import (
    normalize_text as normalize_english_text,
)
from style_bert_vits2.nlp.japanese.g2p_utils import (
    g2kata_tone,
    kata_tone2phone_tone,
)
import style_bert_vits2.nlp.japanese.g2p as japanese_g2p
from style_bert_vits2.nlp.japanese.normalizer import normalize_text
from style_bert_vits2.nlp.symbols import PUNCTUATIONS

from dictionary_normalizer import split_mora
from dictionary_types import (
    Dictionary,
    DictionaryEntry,
    DictionaryLanguage,
    EnglishDictionaryEntry,
    JapaneseDictionaryEntry,
    OpenJTalkDictionary,
)


_G2P_LOCK = RLock()


class OpenJTalkFrontend:
    def __init__(self, instance: Any) -> None:
        self.instance = instance

    def run_frontend(self, text: str) -> list[dict[str, Any]]:
        return self.instance.run_frontend(text)

    def make_label(self, njd_features: Any) -> list[str]:
        return self.instance.make_label(njd_features)


class ToneGenerator:
    def __init__(
        self,
        dictionary: Dictionary,
        openjtalk_dictionary: OpenJTalkDictionary | None = None,
        openjtalk_factory: Callable[[], OpenJTalkDictionary] | None = None,
    ) -> None:
        self.dictionary = dictionary
        self._openjtalk_dictionary = openjtalk_dictionary
        self._openjtalk_factory = openjtalk_factory
        self._openjtalk_lock = RLock()

    @property
    def openjtalk_dictionary(self) -> OpenJTalkDictionary | None:
        if self._openjtalk_dictionary is None and self._openjtalk_factory is not None:
            with self._openjtalk_lock:
                if self._openjtalk_dictionary is None:
                    self._openjtalk_dictionary = self._openjtalk_factory()
        return self._openjtalk_dictionary

    @property
    def language(self) -> DictionaryLanguage:
        return self.dictionary.language

    @property
    def entries(self) -> dict[str, DictionaryEntry]:
        return self.dictionary.entries

    @contextmanager
    def use_dictionary(self) -> Iterator[None]:
        openjtalk_dictionary = self.openjtalk_dictionary
        if self.language != "JP" or openjtalk_dictionary is None:
            yield
            return

        instance = openjtalk_dictionary.instance
        if instance is None:
            yield
            return

        with _G2P_LOCK:
            previous_backend = japanese_g2p.pyopenjtalk
            japanese_g2p.pyopenjtalk = OpenJTalkFrontend(instance)
            try:
                yield
            finally:
                japanese_g2p.pyopenjtalk = previous_backend

    def generate(self, text: str) -> list[int]:
        entries = self.dictionary.entries
        if self.language == "JP":
            japanese_entries = {
                surface: entry
                for surface, entry in entries.items()
                if "reading" in entry
            }
            with self.use_dictionary():
                return self._generate_japanese(
                    text,
                    japanese_entries,
                )

        english_entries = {
            surface: entry
            for surface, entry in entries.items()
            if "reading" not in entry
        }
        return self._generate_english(text, english_entries)

    @staticmethod
    def _generate_japanese(
        text: str,
        entries: dict[str, JapaneseDictionaryEntry],
    ) -> list[int]:
        normalized_text = normalize_text(text)
        kata_tones = g2kata_tone(normalized_text)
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
                    f"toneを指定するsurfaceは1単語である必要があります: "
                    f"{entry['surface']}"
                )
            tone_entries[surface_words[0]] = entry

        if not tone_entries:
            phone_tones = kata_tone2phone_tone(kata_tones)
            return [tone for _, tone in phone_tones]

        words, readings = japanese_g2p.text_to_sep_kata(
            normalized_text,
            raise_yomi_error=False,
        )
        if len(words) != len(readings):
            raise RuntimeError("単語と読みの対応付けに失敗しました")

        mora_position = 0
        for word, reading in zip(words, readings):
            mora_count = (
                len(reading)
                if reading and all(character in PUNCTUATIONS for character in reading)
                else len(split_mora(reading))
            )
            end_position = mora_position + mora_count
            if end_position > len(kata_tones):
                raise RuntimeError("単語とtoneの対応付けに失敗しました")

            entry = tone_entries.get(word)
            if entry is not None:
                custom_tones = entry["tone"] or []
                if len(custom_tones) != mora_count:
                    raise ValueError(
                        f"{entry['surface']}のtoneをモーラ列に対応付けできません"
                    )
                kata_tones[mora_position:end_position] = [
                    (mora, tone)
                    for (mora, _), tone in zip(
                        kata_tones[mora_position:end_position],
                        custom_tones,
                    )
                ]
            mora_position = end_position

        if mora_position != len(kata_tones):
            raise RuntimeError("文全体の単語・toneの対応付けに失敗しました")

        phone_tones = kata_tone2phone_tone(kata_tones)
        return [tone for _, tone in phone_tones]

    @staticmethod
    def _generate_english(
        text: str,
        entries: dict[str, EnglishDictionaryEntry],
    ) -> list[int]:
        normalized_text = normalize_english_text(text)
        phones, tones, word2ph = english_g2p(normalized_text)
        tokenizer = bert_models.load_tokenizer(Languages.EN)
        words = _group_english_tokens(tokenizer.tokenize(normalized_text))
        entries_by_surface = {
            surface.casefold(): entry
            for surface, entry in entries.items()
        }

        output_tones = [tones[0]]
        token_position = 1
        phone_position = 1

        for word_tokens in words:
            token_count = len(word_tokens)
            token_phone_counts = word2ph[
                token_position : token_position + token_count
            ]
            if len(token_phone_counts) != token_count:
                raise RuntimeError("単語と音素の対応付けに失敗しました")
            phone_count = sum(token_phone_counts)
            surface = "".join(word_tokens)
            entry = entries_by_surface.get(surface.casefold())

            if entry is None:
                output_tones.extend(
                    tones[phone_position : phone_position + phone_count]
                )
            else:
                pronunciation = entry["pronunciation"]
                custom_tone = entry["tone"]
                if pronunciation is not None:
                    custom_tones = [
                        value + 1 for value in pronunciation["stress"]
                    ]
                else:
                    custom_tones = tones[
                        phone_position : phone_position + phone_count
                    ]

                if custom_tone is not None:
                    if len(custom_tone) != len(custom_tones):
                        raise ValueError(
                            f"{entry['surface']}のtoneはtone列の要素数と"
                            "一致させてください"
                        )
                    custom_tones = custom_tone

                output_tones.extend(custom_tones)

            token_position += token_count
            phone_position += phone_count

        if token_position != len(word2ph) - 1 or phone_position != len(phones) - 1:
            raise RuntimeError("文全体の単語・音素の対応付けに失敗しました")
        output_tones.append(tones[-1])
        return output_tones


def _group_english_tokens(tokens: list[str]) -> list[list[str]]:
    words: list[list[str]] = []
    for index, token in enumerate(tokens):
        if token.startswith("▁"):
            words.append([token[1:]])
        elif token in PUNCTUATIONS:
            if index == len(tokens) - 1:
                words.append([token])
            elif (
                not tokens[index + 1].startswith("▁")
                and tokens[index + 1] not in PUNCTUATIONS
            ):
                if index == 0:
                    words.append([])
                words[-1].append(token)
            else:
                words.append([token])
        else:
            if index == 0:
                words.append([])
            words[-1].append(token)
    return words
