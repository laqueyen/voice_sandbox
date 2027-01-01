from __future__ import annotations

import csv
from collections import OrderedDict
from pathlib import Path
import tempfile
from threading import RLock
from typing import (
    Callable,
    Literal,
    TYPE_CHECKING,
    cast,
    overload,
)
from weakref import ref

import pyopenjtalk

from dictionary_normalizer import (
    DictionaryNormalizer,
    count_mora,
)
from dictionary_repository import DictionaryRepository
from dictionary_types import (
    LANGUAGES,
    Dictionary,
    DictionaryEntry,
    DictionaryLanguage,
    DictionaryLanguageInput,
    EnglishDictionaryEntries,
    JapaneseDictionaryEntries,
    JapaneseDictionaryEntry,
    OpenJTalkDictionary,
    validate_language,
)

if TYPE_CHECKING:
    from tone_generator import ToneGenerator


OPENJTALK_CONTEXT_ID = 1348
OPENJTALK_WORD_COST = -10000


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
        self._normalizer = DictionaryNormalizer()
        self._repository = DictionaryRepository(
            self.dictionary_dir,
            self._normalizer,
        )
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
                language: self._repository.read_layer(
                    self._repository.dictionary_path(language),
                    language,
                )
                for language in LANGUAGES
            }
            project_ids = self._repository.discover_project_ids()
            project_layers = {
                (project_id, language): self._repository.read_layer(
                    self._repository.dictionary_path(language, project_id),
                    language,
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
        request_entries = self._normalizer.normalize_entries(
            language,
            entries,
            source,
        )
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
            else self._normalizer.normalize_entries(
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

            dictionary = self._compose_dictionary(
                language,
                self._default_layers[language],
                self._get_project_layer_entries(project_id, language),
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
        normalized_entries = self._normalizer.normalize_entries(
            language,
            entries,
            source,
        )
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
        normalized = self._normalizer.normalize_entries(language, entries, source)
        with self._lock:
            persisted = self._repository.persist_layer(
                self._repository.dictionary_path(language),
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
        normalized = self._normalizer.normalize_entries(language, entries, source)
        key = (project_id, language)
        with self._lock:
            persisted = self._repository.persist_layer(
                self._repository.dictionary_path(language, project_id),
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
        return DictionaryNormalizer().normalize_entries(
            language,
            raw_entries,
            source,
        )

    def _get_project_layer_entries(
        self,
        project_id: str,
        language: DictionaryLanguage,
    ) -> dict[str, DictionaryEntry]:
        key = (project_id, language)
        project_layer = self._project_layers.get(key)
        if project_layer is None:
            project_layer = self._repository.read_layer(
                self._repository.dictionary_path(language, project_id),
                language,
            )
            self._project_layers[key] = project_layer
        return project_layer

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
        request_entries: dict[str, DictionaryEntry] | None = None,
    ) -> Dictionary:
        return Dictionary(
            language,
            {
                **default_entries,
                **project_entries,
                **(request_entries or {}),
            },
        )

    @staticmethod
    def _validate_language(
        language: DictionaryLanguageInput,
    ) -> DictionaryLanguage:
        return validate_language(language)

    @staticmethod
    def _validate_project_id(project_id: str) -> str:
        return DictionaryRepository.validate_project_id(project_id)
