from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypedDict

from style_bert_vits2.constants import Languages


DictionaryLanguage = Literal["JP", "EN"]
DictionaryLanguageInput = DictionaryLanguage | Languages


class JapaneseDictionaryEntry(TypedDict):
    surface: str
    reading: str
    pronunciation: str
    tone: list[int] | None
    priority: int


class EnglishPronunciation(TypedDict):
    phonemes: list[str]
    stress: list[int]


class EnglishDictionaryEntry(TypedDict):
    surface: str
    pronunciation: EnglishPronunciation | None
    tone: list[int] | None


DictionaryEntry = JapaneseDictionaryEntry | EnglishDictionaryEntry
JapaneseDictionaryEntries = (
    list[JapaneseDictionaryEntry] | Mapping[str, JapaneseDictionaryEntry]
)
EnglishDictionaryEntries = (
    list[EnglishDictionaryEntry] | Mapping[str, EnglishDictionaryEntry]
)
LANGUAGES: tuple[DictionaryLanguage, ...] = ("JP", "EN")
DICTIONARY_SUFFIX: dict[DictionaryLanguage, str] = {
    "JP": "jp",
    "EN": "en",
}


@dataclass(frozen=True)
class Dictionary:
    language: DictionaryLanguage
    _entries: dict[str, DictionaryEntry]

    def __post_init__(self) -> None:
        object.__setattr__(self, "_entries", deepcopy(self._entries))

    @property
    def entries(self) -> dict[str, DictionaryEntry]:
        return deepcopy(self._entries)


@dataclass(frozen=True)
class OpenJTalkDictionary:
    dictionary: Dictionary
    instance: Any | None
    dic_path: Path | None

    @property
    def language(self) -> DictionaryLanguage:
        return self.dictionary.language

    @property
    def entries(self) -> dict[str, DictionaryEntry]:
        return self.dictionary.entries


def validate_language(language: DictionaryLanguageInput) -> DictionaryLanguage:
    if isinstance(language, Languages):
        language = language.value
    if language not in LANGUAGES:
        raise ValueError(f"未対応の辞書言語です: {language}")
    return language
