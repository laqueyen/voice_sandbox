from __future__ import annotations

import csv
from collections import OrderedDict
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import tempfile
from threading import RLock
from typing import (
    Any,
    Callable,
    Literal,
    TYPE_CHECKING,
    TypedDict,
    cast,
    overload,
)
from weakref import ref

import pyopenjtalk

from style_bert_vits2.constants import Languages
from style_bert_vits2.nlp.japanese.mora_list import MORA_KATA_TO_MORA_PHONEMES

if TYPE_CHECKING:
    from tone_generator import ToneGenerator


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
MORA_KEYS = tuple(sorted(MORA_KATA_TO_MORA_PHONEMES, key=len, reverse=True))
LANGUAGES: tuple[DictionaryLanguage, ...] = ("JP", "EN")
PROJECT_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]+")
DICTIONARY_SUFFIX: dict[DictionaryLanguage, str] = {
    "JP": "jp",
    "EN": "en",
}
OPENJTALK_CONTEXT_ID = 1348
OPENJTALK_WORD_COST = -10000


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


class DictionaryManager:
    def __init__(
        self,
        dictionary_dir: Path,
        cache_count: int = 10,
    ) -> None:
        if (
            isinstance(cache_count, bool)
            or not isinstance(cache_count, int)
            or cache_count < 0
        ):
            raise ValueError("cache_countは0以上の整数で指定してください")
        self.dictionary_dir = Path(dictionary_dir).expanduser().resolve()
        self.cache_count = cache_count
        self._lock = RLock()
        self._openjtalk_dir = tempfile.TemporaryDirectory(
            prefix="dictionary-manager-openjtalk-"
        )
        self._default_layers: dict[
            DictionaryLanguage, dict[str, DictionaryEntry]
        ] = {}
        self._default_cache: dict[DictionaryLanguage, Dictionary] = {}
        self._default_openjtalk_cache: dict[
            DictionaryLanguage, OpenJTalkDictionary
        ] = {}
        self._project_layers: dict[
            tuple[str, DictionaryLanguage], dict[str, DictionaryEntry]
        ] = {}
        self._tone_generator_cache: OrderedDict[
            tuple[str, DictionaryLanguage],
            ToneGenerator,
        ] = OrderedDict()
        self.reload()

    def close(self) -> None:
        with self._lock:
            self._default_openjtalk_cache.clear()
            self._tone_generator_cache.clear()
            self._openjtalk_dir.cleanup()

    def __enter__(self) -> "DictionaryManager":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def reload(self) -> None:
        with self._lock:
            if self.dictionary_dir.exists() and not self.dictionary_dir.is_dir():
                raise NotADirectoryError(self.dictionary_dir)

            default_layers = {
                language: self._read_layer(
                    self._dictionary_path(language), language
                )
                for language in LANGUAGES
            }
            project_ids = self._discover_project_ids()
            project_layers = {
                (project_id, language): self._read_layer(
                    self._dictionary_path(language, project_id), language
                )
                for project_id in project_ids
                for language in LANGUAGES
            }

            self._default_layers = default_layers
            self._default_cache = {
                language: Dictionary(language, entries)
                for language, entries in default_layers.items()
            }
            self._project_layers = project_layers
            self._default_openjtalk_cache.clear()
            self._tone_generator_cache.clear()

    def list_projects(self) -> list[str]:
        with self._lock:
            return sorted({project_id for project_id, _ in self._project_layers})

    def get_default_dictionary(
        self, language: DictionaryLanguageInput
    ) -> Dictionary:
        language = self._validate_language(language)
        with self._lock:
            return self._default_cache[language]

    def get_project_dictionary(
        self,
        project_id: str,
        language: DictionaryLanguageInput,
    ) -> Dictionary:
        return self.get_tonegenerator(project_id, language).dictionary

    def get_project_layer(
        self,
        project_id: str,
        language: DictionaryLanguageInput,
    ) -> Dictionary:
        project_id = self._validate_project_id(project_id)
        language = self._validate_language(language)
        with self._lock:
            return Dictionary(
                language,
                self._get_project_layer_entries(project_id, language),
            )

    def create_request_dictionary(
        self,
        project_id: str,
        language: DictionaryLanguageInput,
        entries: object,
        source: str = "request",
    ) -> Dictionary:
        language = self._validate_language(language)
        project_dictionary = self.get_project_dictionary(project_id, language)
        request_entries = self.normalize_entries(language, entries, source)
        combined = project_dictionary.entries
        combined.update(request_entries)
        return Dictionary(language, combined)

    @overload
    def get_tonegenerator(
        self,
        project_id: str,
        language: Literal["JP"],
        request_entries: JapaneseDictionaryEntries | None = None,
    ) -> "ToneGenerator":
        ...

    @overload
    def get_tonegenerator(
        self,
        project_id: str,
        language: Literal["EN"],
        request_entries: EnglishDictionaryEntries | None = None,
    ) -> "ToneGenerator":
        ...

    @overload
    def get_tonegenerator(
        self,
        project_id: str,
        language: DictionaryLanguageInput,
        request_entries: object | None = None,
    ) -> "ToneGenerator":
        ...

    def get_tonegenerator(
        self,
        project_id: str,
        language: DictionaryLanguageInput,
        request_entries: object | None = None,
    ) -> "ToneGenerator":
        from tone_generator import ToneGenerator

        project_id = self._validate_project_id(project_id)
        language = self._validate_language(language)
        key = (project_id, language)
        normalized_request = (
            None
            if request_entries is None
            else self.normalize_entries(
                language,
                request_entries,
                "request",
            )
        )

        with self._lock:
            if not normalized_request:
                cached = self._tone_generator_cache.get(key)
                if cached is not None:
                    self._tone_generator_cache.move_to_end(key)
                    return cached

                dictionary = self._compose_dictionary(
                    language,
                    self._default_layers[language],
                    self._get_project_layer_entries(project_id, language),
                )
                openjtalk_factory = (
                    self._make_openjtalk_factory(dictionary)
                    if language == "JP"
                    else None
                )
                generator = ToneGenerator(
                    dictionary,
                    openjtalk_factory=openjtalk_factory,
                )
                self._store_tone_generator(key, generator)
                return generator

            dictionary = self.create_request_dictionary(
                project_id,
                language,
                normalized_request,
            )
            openjtalk_factory = (
                self._make_openjtalk_factory(dictionary)
                if language == "JP"
                else None
            )
            return ToneGenerator(
                dictionary,
                openjtalk_factory=openjtalk_factory,
                request_entries=normalized_request,
            )

    def _store_tone_generator(
        self,
        key: tuple[str, DictionaryLanguage],
        generator: ToneGenerator,
    ) -> None:
        if self.cache_count == 0:
            self._tone_generator_cache.pop(key, None)
            return
        self._tone_generator_cache[key] = generator
        self._tone_generator_cache.move_to_end(key)
        while len(self._tone_generator_cache) > self.cache_count:
            self._tone_generator_cache.popitem(last=False)

    def _make_openjtalk_factory(
        self,
        dictionary: Dictionary,
    ) -> Callable[[], OpenJTalkDictionary]:
        manager_ref = ref(self)

        def compile_dictionary() -> OpenJTalkDictionary:
            manager = manager_ref()
            if manager is None:
                raise RuntimeError(
                    "DictionaryManagerの有効期間中に生成器を使用してください"
                )
            return manager._compile_openjtalk_dictionary(dictionary)

        return compile_dictionary

    def get_default_openjtalk_dictionary(
        self,
        language: DictionaryLanguageInput,
    ) -> OpenJTalkDictionary:
        language = self._validate_language(language)
        if language != "JP":
            raise ValueError("OpenJTalk辞書は日本語のみ生成できます")
        with self._lock:
            cached = self._default_openjtalk_cache.get(language)
            if cached is not None:
                return cached

            dictionary = self._default_cache[language]
            compiled = self._compile_openjtalk_dictionary(dictionary)
            self._default_openjtalk_cache[language] = compiled
            return compiled

    def get_project_openjtalk_dictionary(
        self,
        project_id: str,
        language: DictionaryLanguageInput,
    ) -> OpenJTalkDictionary:
        project_id = self._validate_project_id(project_id)
        language = self._validate_language(language)
        if language != "JP":
            raise ValueError("OpenJTalk辞書は日本語のみ生成できます")
        generator = self.get_tonegenerator(project_id, language)
        compiled = generator.openjtalk_dictionary
        if compiled is None:
            raise RuntimeError("OpenJTalk辞書が生成されていません")
        return compiled

    def create_request_openjtalk_dictionary(
        self,
        project_id: str,
        language: DictionaryLanguageInput,
        entries: object,
        source: str = "request",
    ) -> OpenJTalkDictionary:
        language = self._validate_language(language)
        if language != "JP":
            raise ValueError("OpenJTalk辞書は日本語のみ生成できます")
        normalized_entries = self.normalize_entries(language, entries, source)
        generator = self.get_tonegenerator(
            project_id,
            language,
            normalized_entries,
        )
        compiled = generator.openjtalk_dictionary
        if compiled is None:
            raise RuntimeError("OpenJTalk辞書が生成されていません")
        return compiled

    @overload
    def update_default_dictionary(
        self,
        language: Literal["JP"],
        entries: object,
        source: str = "default dictionary",
    ) -> Dictionary:
        ...

    @overload
    def update_default_dictionary(
        self,
        language: Literal["EN"],
        entries: object,
        source: str = "default dictionary",
    ) -> Dictionary:
        ...

    @overload
    def update_default_dictionary(
        self,
        language: DictionaryLanguageInput,
        entries: object,
        source: str = "default dictionary",
    ) -> Dictionary:
        ...

    def update_default_dictionary(
        self,
        language: DictionaryLanguageInput,
        entries: object,
        source: str = "default dictionary",
    ) -> Dictionary:
        language = self._validate_language(language)
        normalized = self.normalize_entries(language, entries, source)
        with self._lock:
            persisted = self._persist_layer(
                self._dictionary_path(language),
                language,
                normalized,
            )
            self._default_layers[language] = persisted
            dictionary = Dictionary(language, persisted)
            self._default_cache[language] = dictionary
            self._default_openjtalk_cache.pop(language, None)
            for key in tuple(self._tone_generator_cache):
                if key[1] == language:
                    self._tone_generator_cache.pop(key, None)
            return dictionary

    @overload
    def update_project_dictionary(
        self,
        project_id: str,
        language: Literal["JP"],
        entries: object,
        source: str = "project dictionary",
    ) -> Dictionary:
        ...

    @overload
    def update_project_dictionary(
        self,
        project_id: str,
        language: Literal["EN"],
        entries: object,
        source: str = "project dictionary",
    ) -> Dictionary:
        ...

    @overload
    def update_project_dictionary(
        self,
        project_id: str,
        language: DictionaryLanguageInput,
        entries: object,
        source: str = "project dictionary",
    ) -> Dictionary:
        ...

    def update_project_dictionary(
        self,
        project_id: str,
        language: DictionaryLanguageInput,
        entries: object,
        source: str = "project dictionary",
    ) -> Dictionary:
        project_id = self._validate_project_id(project_id)
        language = self._validate_language(language)
        normalized = self.normalize_entries(language, entries, source)
        key = (project_id, language)
        with self._lock:
            persisted = self._persist_layer(
                self._dictionary_path(language, project_id),
                language,
                normalized,
            )
            self._project_layers[key] = persisted
            dictionary = self._compose_dictionary(
                language,
                self._default_layers[language],
                persisted,
            )
            self._tone_generator_cache.pop(key, None)
            return dictionary

    def get_default(
        self,
        language: DictionaryLanguageInput,
    ) -> Dictionary:
        return self.get_default_dictionary(language)

    @overload
    def get_project(
        self,
        project_id: str,
        language: Literal["JP"],
    ) -> Dictionary:
        ...

    @overload
    def get_project(
        self,
        project_id: str,
        language: Literal["EN"],
    ) -> Dictionary:
        ...

    @overload
    def get_project(
        self,
        project_id: str,
        language: DictionaryLanguageInput,
    ) -> Dictionary:
        ...

    def get_project(
        self,
        project_id: str,
        language: DictionaryLanguageInput,
    ) -> Dictionary:
        return self.get_project_dictionary(project_id, language)

    @overload
    def update_default(
        self,
        language: Literal["JP"],
        entries: JapaneseDictionaryEntries,
        source: str = "default dictionary",
    ) -> Dictionary:
        ...

    @overload
    def update_default(
        self,
        language: Literal["EN"],
        entries: EnglishDictionaryEntries,
        source: str = "default dictionary",
    ) -> Dictionary:
        ...

    @overload
    def update_default(
        self,
        language: DictionaryLanguageInput,
        entries: object,
        source: str = "default dictionary",
    ) -> Dictionary:
        ...

    def update_default(
        self,
        language: DictionaryLanguageInput,
        entries: object,
        source: str = "default dictionary",
    ) -> Dictionary:
        return self.update_default_dictionary(language, entries, source)

    @overload
    def update_project(
        self,
        project_id: str,
        language: Literal["JP"],
        entries: JapaneseDictionaryEntries,
        source: str = "project dictionary",
    ) -> Dictionary:
        ...

    @overload
    def update_project(
        self,
        project_id: str,
        language: Literal["EN"],
        entries: EnglishDictionaryEntries,
        source: str = "project dictionary",
    ) -> Dictionary:
        ...

    @overload
    def update_project(
        self,
        project_id: str,
        language: DictionaryLanguageInput,
        entries: object,
        source: str = "project dictionary",
    ) -> Dictionary:
        ...

    def update_project(
        self,
        project_id: str,
        language: DictionaryLanguageInput,
        entries: object,
        source: str = "project dictionary",
    ) -> Dictionary:
        return self.update_project_dictionary(
            project_id,
            language,
            entries,
            source,
        )

    @staticmethod
    def normalize_entries(
        language: DictionaryLanguageInput,
        raw_entries: object,
        source: str = "dictionary",
    ) -> dict[str, DictionaryEntry]:
        language = DictionaryManager._validate_language(language)
        if isinstance(raw_entries, Mapping):
            entries_to_normalize: list[object] = []
            for surface, raw_entry in raw_entries.items():
                if not isinstance(surface, str) or not isinstance(raw_entry, Mapping):
                    raise ValueError(
                        f"{source}の辞書項目はsurfaceをキーとするオブジェクトにしてください"
                    )
                item = dict(raw_entry)
                if "surface" in item and item["surface"] != surface:
                    raise ValueError(
                        f"{source}のsurfaceキーと辞書項目が一致しません: {surface}"
                    )
                item["surface"] = surface
                entries_to_normalize.append(item)
        elif isinstance(raw_entries, list):
            entries_to_normalize = raw_entries
        else:
            raise ValueError(f"{source}の辞書項目は配列にしてください")

        entries: dict[str, DictionaryEntry] = {}
        for index, raw_entry in enumerate(entries_to_normalize, start=1):
            if not isinstance(raw_entry, dict):
                raise ValueError(
                    f"{source}の辞書項目{index}はオブジェクトにしてください"
                )

            surface = raw_entry.get("surface")
            if not isinstance(surface, str) or not surface.strip():
                raise ValueError(
                    f"{source}の辞書項目{index}にsurfaceが必要です"
                )
            surface = surface.strip()
            if surface in entries:
                raise ValueError(f"{source}にsurfaceの重複があります: {surface}")

            if language == "JP":
                entry = DictionaryManager._normalize_japanese_entry(
                    raw_entry,
                    surface,
                    source,
                    index,
                )
            else:
                entry = DictionaryManager._normalize_english_entry(
                    raw_entry,
                    surface,
                    source,
                    index,
                )
            entries[surface] = entry
        return entries

    @staticmethod
    def _normalize_japanese_entry(
        raw_entry: dict[str, object],
        surface: str,
        source: str,
        index: int,
    ) -> JapaneseDictionaryEntry:
        allowed_fields = {"surface", "reading", "pronunciation", "tone", "priority"}
        if set(raw_entry) - allowed_fields:
            raise ValueError(f"{source}の辞書項目{index}に不明な項目があります")

        raw_reading = raw_entry.get("reading")
        if not isinstance(raw_reading, str) or not raw_reading.strip():
            raise ValueError(f"{source}の辞書項目{index}にreadingが必要です")
        reading = to_katakana(raw_reading.strip())
        count_mora(reading)

        raw_pronunciation = raw_entry.get("pronunciation")
        if raw_pronunciation is None or (
            isinstance(raw_pronunciation, str) and not raw_pronunciation.strip()
        ):
            pronunciation = reading
        elif isinstance(raw_pronunciation, str) and raw_pronunciation.strip():
            pronunciation = to_katakana(raw_pronunciation.strip())
        else:
            raise ValueError(
                f"{source}の辞書項目{index}のpronunciationが不正です"
            )
        mora_count = count_mora(pronunciation)

        tone = DictionaryManager._normalize_tone(
            raw_entry.get("tone"),
            maximum=1,
            expected_length=mora_count,
            source=source,
            index=index,
        )
        raw_priority = raw_entry.get("priority", 5)
        if raw_priority is None or (
            isinstance(raw_priority, str) and not raw_priority.strip()
        ):
            raw_priority = 5
        if isinstance(raw_priority, bool):
            raise ValueError(f"{source}の辞書項目{index}のpriorityが不正です")
        try:
            priority = int(raw_priority)
        except (OverflowError, TypeError, ValueError) as error:
            raise ValueError(
                f"{source}の辞書項目{index}のpriorityが不正です"
            ) from error
        if isinstance(raw_priority, float) and not raw_priority.is_integer():
            raise ValueError(f"{source}の辞書項目{index}のpriorityが不正です")

        return {
            "surface": surface,
            "reading": reading,
            "pronunciation": pronunciation,
            "tone": tone,
            "priority": priority,
        }

    @staticmethod
    def _normalize_english_entry(
        raw_entry: dict[str, object],
        surface: str,
        source: str,
        index: int,
    ) -> EnglishDictionaryEntry:
        allowed_fields = {"surface", "pronunciation", "tone"}
        if set(raw_entry) - allowed_fields:
            raise ValueError(f"{source}の辞書項目{index}に不明な項目があります")

        pronunciation: EnglishPronunciation | None = None
        raw_pronunciation = raw_entry.get("pronunciation")
        phoneme_count: int | None = None
        if raw_pronunciation is not None and not (
            isinstance(raw_pronunciation, str) and not raw_pronunciation.strip()
        ):
            if not isinstance(raw_pronunciation, dict):
                raise ValueError(
                    f"{source}の辞書項目{index}のpronunciationが不正です"
                )
            if set(raw_pronunciation) != {"phonemes", "stress"}:
                raise ValueError(
                    f"{source}の辞書項目{index}のpronunciationには"
                    "phonemesとstressが必要です"
                )
            phonemes = raw_pronunciation["phonemes"]
            stress = raw_pronunciation["stress"]
            if (
                not isinstance(phonemes, list)
                or not phonemes
                or any(not isinstance(phone, str) or not phone for phone in phonemes)
                or not isinstance(stress, list)
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or not 0 <= value <= 2
                    for value in stress
                )
                or len(phonemes) != len(stress)
            ):
                raise ValueError(
                    f"{source}の辞書項目{index}のpronunciationが不正です"
                )
            pronunciation = {
                "phonemes": list(phonemes),
                "stress": list(stress),
            }
            phoneme_count = len(phonemes)

        tone = DictionaryManager._normalize_tone(
            raw_entry.get("tone"),
            maximum=3,
            expected_length=phoneme_count,
            source=source,
            index=index,
        )
        return {
            "surface": surface,
            "pronunciation": pronunciation,
            "tone": tone,
        }

    @staticmethod
    def _normalize_tone(
        raw_tone: object,
        maximum: int,
        expected_length: int | None,
        source: str,
        index: int,
    ) -> list[int] | None:
        if raw_tone is None or (
            isinstance(raw_tone, str) and not raw_tone.strip()
        ):
            return None
        if (
            not isinstance(raw_tone, list)
            or any(
                isinstance(value, bool)
                or not isinstance(value, int)
                or not 0 <= value <= maximum
                for value in raw_tone
            )
        ):
            raise ValueError(
                f"{source}の辞書項目{index}のtoneが不正です"
            )
        if expected_length is not None and len(raw_tone) != expected_length:
            raise ValueError(
                f"{source}の辞書項目{index}のtoneは"
                f"{expected_length}要素で指定してください"
            )
        return list(raw_tone)

    def _read_layer(
        self,
        path: Path,
        language: DictionaryLanguage,
    ) -> dict[str, DictionaryEntry]:
        if not path.exists():
            return {}
        if not path.is_file():
            raise IsADirectoryError(path)

        with path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            fieldnames = reader.fieldnames
            if not fieldnames or len(fieldnames) != len(set(fieldnames)):
                raise ValueError(f"{path}のCSVヘッダーが不正です")
            if language == "JP":
                allowed = {
                    "surface",
                    "reading",
                    "pronunciation",
                    "tone",
                    "priority",
                    "accent_type",
                }
                if not {"surface", "reading"} <= set(fieldnames):
                    raise ValueError(
                        f"{path}のCSVにはsurfaceとreadingが必要です"
                    )
            else:
                allowed = {"surface", "pronunciation", "tone"}
                if "surface" not in fieldnames:
                    raise ValueError(f"{path}のCSVにはsurfaceが必要です")
            if set(fieldnames) - allowed:
                raise ValueError(f"{path}のCSVに不明な列があります")

            raw_entries: list[dict[str, object]] = []
            for row in reader:
                if None in row:
                    raise ValueError(f"{path}のCSV行に余分な列があります")
                raw_entry: dict[str, object] = {
                    key: value for key, value in row.items() if key is not None
                }
                raw_entry.pop("accent_type", None)
                for key in ("tone", "pronunciation"):
                    value = raw_entry.get(key)
                    if isinstance(value, str) and value.strip():
                        try:
                            raw_entry[key] = json.loads(value)
                        except json.JSONDecodeError as error:
                            if key == "pronunciation" and language == "JP":
                                continue
                            raise ValueError(
                                f"{path}の{key}はJSON形式で指定してください"
                            ) from error
                    elif isinstance(value, str):
                        raw_entry[key] = None
                raw_entries.append(raw_entry)

        return self.normalize_entries(language, raw_entries, str(path))

    def _persist_layer(
        self,
        path: Path,
        language: DictionaryLanguage,
        entries: dict[str, DictionaryEntry],
    ) -> dict[str, DictionaryEntry]:
        path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = (
            ["surface", "reading", "pronunciation", "tone", "priority"]
            if language == "JP"
            else ["surface", "pronunciation", "tone"]
        )
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as file:
                temporary_path = Path(file.name)
                writer = csv.DictWriter(file, fieldnames=fieldnames)
                writer.writeheader()
                for entry in entries.values():
                    writer.writerow(self._entry_to_row(language, entry))

            persisted_entries = self._read_layer(temporary_path, language)
            os.replace(temporary_path, path)
            return persisted_entries
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    @staticmethod
    def _entry_to_row(
        language: DictionaryLanguage,
        raw_entry: DictionaryEntry,
    ) -> dict[str, str | int]:
        if language == "JP":
            entry = cast(JapaneseDictionaryEntry, raw_entry)
            return {
                "surface": entry["surface"],
                "reading": entry["reading"],
                "pronunciation": entry["pronunciation"],
                "tone": (
                    json.dumps(entry["tone"], ensure_ascii=False)
                    if entry["tone"] is not None
                    else ""
                ),
                "priority": entry["priority"],
            }

        entry = cast(EnglishDictionaryEntry, raw_entry)
        return {
            "surface": entry["surface"],
            "pronunciation": (
                json.dumps(entry["pronunciation"], ensure_ascii=False)
                if entry["pronunciation"] is not None
                else ""
            ),
            "tone": (
                json.dumps(entry["tone"], ensure_ascii=False)
                if entry["tone"] is not None
                else ""
            ),
        }

    def _discover_project_ids(self) -> set[str]:
        project_ids: set[str] = set()
        if not self.dictionary_dir.exists():
            return project_ids
        for path in self.dictionary_dir.glob("*.csv"):
            if path.name in {"default.jp.csv", "default.en.csv"}:
                continue
            if path.name.endswith(".jp.csv"):
                project_id = path.name.removesuffix(".jp.csv")
            elif path.name.endswith(".en.csv"):
                project_id = path.name.removesuffix(".en.csv")
            else:
                continue
            if PROJECT_ID_PATTERN.fullmatch(project_id):
                project_ids.add(project_id)
        return project_ids

    def _get_project_layer_entries(
        self,
        project_id: str,
        language: DictionaryLanguage,
    ) -> dict[str, DictionaryEntry]:
        key = (project_id, language)
        project_layer = self._project_layers.get(key)
        if project_layer is None:
            project_layer = self._read_layer(
                self._dictionary_path(language, project_id),
                language,
            )
            self._project_layers[key] = project_layer
        return project_layer

    def _dictionary_path(
        self,
        language: DictionaryLanguage,
        project_id: str | None = None,
    ) -> Path:
        if project_id is None:
            basename = "default"
        else:
            basename = self._validate_project_id(project_id)
        return self.dictionary_dir / f"{basename}.{DICTIONARY_SUFFIX[language]}.csv"

    def _compile_openjtalk_dictionary(
        self,
        dictionary: Dictionary,
    ) -> OpenJTalkDictionary:
        if dictionary.language != "JP":
            raise ValueError("OpenJTalk辞書は日本語のみ生成できます")

        entries = cast(dict[str, JapaneseDictionaryEntry], dictionary.entries)
        if not entries:
            return OpenJTalkDictionary(dictionary, None, None)

        compile_dir = Path(
            tempfile.mkdtemp(
                prefix="dict-",
                dir=self._openjtalk_dir.name,
            )
        )
        csv_path = compile_dir / "effective_dictionary.csv"
        dic_path = compile_dir / "effective_dictionary.dic"

        with csv_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            for entry in entries.values():
                pronunciation = entry["pronunciation"]
                writer.writerow(
                    [
                        entry["surface"],
                        OPENJTALK_CONTEXT_ID,
                        OPENJTALK_CONTEXT_ID,
                        OPENJTALK_WORD_COST,
                        "名詞",
                        "固有名詞",
                        "一般",
                        "*",
                        "*",
                        "*",
                        "*",
                        entry["reading"],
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
        return OpenJTalkDictionary(dictionary, instance, dic_path)

    @staticmethod
    def _compose_dictionary(
        language: DictionaryLanguage,
        default_entries: dict[str, DictionaryEntry],
        project_entries: dict[str, DictionaryEntry],
    ) -> Dictionary:
        return Dictionary(
            language,
            {**default_entries, **project_entries},
        )

    @staticmethod
    def _validate_language(
        language: DictionaryLanguageInput,
    ) -> DictionaryLanguage:
        if isinstance(language, Languages):
            language = language.value
        if language not in LANGUAGES:
            raise ValueError(f"未対応の辞書言語です: {language}")
        return cast(DictionaryLanguage, language)

    @staticmethod
    def _validate_project_id(project_id: str) -> str:
        if (
            not isinstance(project_id, str)
            or PROJECT_ID_PATTERN.fullmatch(project_id) is None
            or project_id == "default"
        ):
            raise ValueError(f"不正なproject_idです: {project_id}")
        return project_id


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
    moras: list[str] = []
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
        position += len(mora)
        moras.append(mora)
    return moras
