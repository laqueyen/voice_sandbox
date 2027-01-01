from contextlib import contextmanager
from dataclasses import dataclass
from threading import RLock
from typing import Any, Callable, Iterator

from style_bert_vits2.constants import Languages
from style_bert_vits2.nlp import bert_models
from style_bert_vits2.nlp.english.g2p import g2p as english_g2p
from style_bert_vits2.nlp.english.normalizer import (
    normalize_text as normalize_english_text,
)
from style_bert_vits2.nlp.japanese.g2p_utils import kata_tone2phone_tone
import style_bert_vits2.nlp.japanese.g2p as japanese_g2p
from style_bert_vits2.nlp.japanese.mora_list import MORA_KATA_TO_MORA_PHONEMES
from style_bert_vits2.nlp.japanese.normalizer import normalize_text
from style_bert_vits2.nlp.symbols import PUNCTUATIONS, SYMBOLS

from dictionary_manager import (
    Dictionary,
    DictionaryEntry,
    DictionaryLanguage,
    EnglishDictionaryEntry,
    JapaneseDictionaryEntry,
    OpenJTalkDictionary,
    split_mora,
)


_G2P_LOCK = RLock()


@dataclass(frozen=True)
class ToneResult:
    phones: list[str]
    tones: list[int]
    applied: bool
    pronunciation_applied: bool = False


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
        request_entries: dict[str, DictionaryEntry] | None = None,
        openjtalk_factory: Callable[[], OpenJTalkDictionary] | None = None,
    ) -> None:
        self.dictionary = dictionary
        self._openjtalk_dictionary = openjtalk_dictionary
        self._openjtalk_factory = openjtalk_factory
        self._openjtalk_lock = RLock()
        self.request_entries = request_entries or {}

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

    def generate(self, text: str) -> ToneResult:
        entries = self.dictionary.entries
        if self.language == "JP":
            japanese_entries = {
                surface: entry
                for surface, entry in entries.items()
                if "reading" in entry
            }
            with self.use_dictionary():
                phones, tones, applied = self._generate_japanese(
                    text,
                    japanese_entries,
                )
            return ToneResult(phones, tones, applied)

        english_entries = {
            surface: entry
            for surface, entry in entries.items()
            if "reading" not in entry
        }
        phones, tones, applied, pronunciation_applied = (
            self._generate_english(text, english_entries)
        )
        return ToneResult(
            phones,
            tones,
            applied,
            pronunciation_applied,
        )

    @staticmethod
    def _generate_japanese(
        text: str,
        entries: dict[str, JapaneseDictionaryEntry],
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
                    f"toneを指定するsurfaceは1単語である必要があります: "
                    f"{entry['surface']}"
                )
            tone_entries[surface_words[0]] = entry

        word2ph_position = 1
        phone_position = 1
        applied = False
        for word in words:
            token_count = (
                1 if word in PUNCTUATIONS else len(tokenizer.tokenize(word))
            )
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
                tones[phone_position : phone_position + phone_count] = (
                    custom_tones
                )
                applied = True
            word2ph_position += token_count
            phone_position += phone_count

        if (
            word2ph_position != len(word2ph) - 1
            or phone_position != len(phones) - 1
        ):
            raise RuntimeError("文全体の単語・音素の対応付けに失敗しました")
        return phones, tones, applied

    @staticmethod
    def _generate_english(
        text: str,
        entries: dict[str, EnglishDictionaryEntry],
    ) -> tuple[list[str], list[int], bool, bool]:
        normalized_text = normalize_english_text(text)
        phones, tones, word2ph = english_g2p(normalized_text)
        tokenizer = bert_models.load_tokenizer(Languages.EN)
        tokens = tokenizer.tokenize(normalized_text)
        words = _group_english_tokens(tokens)
        entries_by_surface = {
            surface.casefold(): entry
            for surface, entry in entries.items()
        }

        output_phones = [phones[0]]
        output_tones = [tones[0]]
        token_position = 1
        phone_position = 1
        tone_applied = False
        pronunciation_applied = False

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
                output_phones.extend(
                    phones[phone_position : phone_position + phone_count]
                )
                output_tones.extend(
                    tones[phone_position : phone_position + phone_count]
                )
            else:
                pronunciation = entry["pronunciation"]
                custom_tone = entry["tone"]
                if pronunciation is not None:
                    custom_phones = [
                        phoneme.lower()
                        for phoneme in pronunciation["phonemes"]
                    ]
                    if any(phone not in SYMBOLS for phone in custom_phones):
                        raise ValueError(
                            f"{entry['surface']}のphonemesに未対応の音素があります"
                        )
                    stress = pronunciation["stress"]
                    if any(value > 2 for value in stress):
                        raise ValueError(
                            f"{entry['surface']}のstressは0から2で指定してください"
                        )
                    custom_tones = [value + 1 for value in stress]
                    pronunciation_applied = True
                else:
                    custom_phones = phones[
                        phone_position : phone_position + phone_count
                    ]
                    custom_tones = tones[
                        phone_position : phone_position + phone_count
                    ]

                if custom_tone is not None:
                    if len(custom_tone) != len(custom_phones):
                        raise ValueError(
                            f"{entry['surface']}のtoneは発音音素数と"
                            "一致させてください"
                        )
                    custom_tones = custom_tone
                    tone_applied = True
                elif pronunciation is None:
                    custom_tones = tones[
                        phone_position : phone_position + phone_count
                    ]

                output_phones.extend(custom_phones)
                output_tones.extend(custom_tones)

            token_position += token_count
            phone_position += phone_count

        if token_position != len(word2ph) - 1 or phone_position != len(phones) - 1:
            raise RuntimeError("文全体の単語・音素の対応付けに失敗しました")
        output_phones.append(phones[-1])
        output_tones.append(tones[-1])
        return output_phones, output_tones, tone_applied, pronunciation_applied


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


def mora_tones_to_phone_tones(
    pronunciation: str,
    mora_tones: list[int],
) -> list[int]:
    morae = split_mora(pronunciation)
    if len(morae) != len(mora_tones):
        raise ValueError("toneの要素数が発音のモーラ数と一致しません")

    vowel_to_mora = {
        "a": "ア",
        "i": "イ",
        "u": "ウ",
        "e": "エ",
        "o": "オ",
    }
    expanded: list[tuple[str, int]] = []
    previous_vowel: str | None = None
    for mora, tone in zip(morae, mora_tones):
        if mora == "ー":
            if previous_vowel not in vowel_to_mora:
                raise ValueError(
                    f"長音符の前に長音化できる母音がありません: "
                    f"{pronunciation}"
                )
            mora = vowel_to_mora[previous_vowel]

        expanded.append((mora, tone))
        _, vowel = MORA_KATA_TO_MORA_PHONEMES[mora]
        previous_vowel = vowel if vowel in vowel_to_mora else None

    return [tone for _, tone in kata_tone2phone_tone(expanded)[1:-1]]
