from __future__ import annotations

import csv
import json
import os
import re
import tempfile
from collections import OrderedDict
from pathlib import Path
from threading import RLock
from typing import Mapping, NotRequired, Sequence, TypedDict

from style_bert_vits2.constants import Languages

from tone_generator import ToneGenerator, language_suffix, normalize_language


class DictionaryEntry(TypedDict):
    surface: str
    reading: NotRequired[str]
    pronunciation: NotRequired[str | dict[str, object] | None]
    tone: NotRequired[list[int] | None]
    priority: NotRequired[int]


DictionaryEntries = dict[str, DictionaryEntry]
_PROJECT_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]+")


class DictionaryManager:
    def __init__(self, dictionary_dir: Path, cache_count: int = 10) -> None:
        if (
            isinstance(cache_count, bool)
            or not isinstance(cache_count, int)
            or cache_count < 0
        ):
            raise ValueError("cache_countは0以上の整数で指定してください")
        self.dictionary_dir = Path(dictionary_dir).expanduser().resolve()
        self.cache_count = cache_count
        self._lock = RLock()
        self._common = {
            language: self._read_layer(self._path(language), language)
            for language in (Languages.JP, Languages.EN)
        }
        self._projects: dict[tuple[str, Languages], DictionaryEntries] = {}
        self._tone_generators: OrderedDict[
            tuple[str, Languages], ToneGenerator
        ] = OrderedDict()

    @property
    def cached_tonegenerator_count(self) -> int:
        with self._lock:
            return len(self._tone_generators)

    def get_tonegenerator(
        self,
        project_id: str,
        language: Languages | str,
        request_entries: Sequence[Mapping[str, object]]
        | Mapping[str, object]
        | None = None,
    ) -> ToneGenerator:
        project_id = self._validate_project_id(project_id)
        language = normalize_language(language)
        key = (project_id, language)
        has_request_entries = request_entries is not None and bool(request_entries)
        with self._lock:
            project = self._load_project(project_id, language)
            if not has_request_entries:
                cached = self._tone_generators.get(key)
                if cached is not None:
                    self._tone_generators.move_to_end(key)
                    return cached
            entries = {
                **self._common[language],
                **project,
            }
            if has_request_entries and request_entries is not None:
                entries.update(self._normalize_entries(language, request_entries))

            generator = ToneGenerator(language, entries)
            if not has_request_entries and self.cache_count:
                self._tone_generators[key] = generator
                self._tone_generators.move_to_end(key)
                while len(self._tone_generators) > self.cache_count:
                    self._tone_generators.popitem(last=False)
            return generator

    def update_common(
        self,
        language: Languages | str,
        entries: Sequence[Mapping[str, object]] | Mapping[str, object],
    ) -> None:
        language = normalize_language(language)
        normalized = self._normalize_entries(language, entries)
        with self._lock:
            replacements = {
                key: ToneGenerator(
                    language,
                    {
                        **normalized,
                        **self._load_project(key[0], language),
                    },
                )
                for key in self._tone_generators
                if key[1] == language
            }
            self._write_layer(self._path(language), language, normalized)
            self._common[language] = normalized
            for key, generator in replacements.items():
                self._tone_generators[key] = generator

    def update_project(
        self,
        project_id: str,
        language: Languages | str,
        entries: Sequence[Mapping[str, object]] | Mapping[str, object],
    ) -> None:
        project_id = self._validate_project_id(project_id)
        language = normalize_language(language)
        normalized = self._normalize_entries(language, entries)
        key = (project_id, language)
        with self._lock:
            generator = (
                ToneGenerator(language, {**self._common[language], **normalized})
                if self.cache_count
                else None
            )
            self._write_layer(self._path(language, project_id), language, normalized)
            self._projects[key] = normalized
            if generator is not None:
                self._tone_generators[key] = generator
                self._tone_generators.move_to_end(key)
                while len(self._tone_generators) > self.cache_count:
                    self._tone_generators.popitem(last=False)

    def _load_project(
        self, project_id: str, language: Languages
    ) -> DictionaryEntries:
        key = (project_id, language)
        if key not in self._projects:
            self._projects[key] = self._read_layer(
                self._path(language, project_id),
                language,
            )
        return self._projects[key]

    def _path(self, language: Languages, project_id: str | None = None) -> Path:
        suffix = language_suffix(language)
        filename = (
            f"{project_id}.{suffix}.csv"
            if project_id
            else f"common.{suffix}.csv"
        )
        return self.dictionary_dir / filename

    def _read_layer(self, path: Path, language: Languages) -> DictionaryEntries:
        if not path.is_file():
            return {}
        with path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if not reader.fieldnames or "surface" not in reader.fieldnames:
                raise ValueError(f"{path}にsurface列が必要です")
            rows = list(reader)
        return self._normalize_entries(language, rows)

    def _write_layer(
        self,
        path: Path,
        language: Languages,
        entries: DictionaryEntries,
    ) -> None:
        fields = (
            ["surface", "reading", "pronunciation", "tone", "priority"]
            if language == Languages.JP
            else ["surface", "pronunciation", "tone"]
        )
        self.dictionary_dir.mkdir(parents=True, exist_ok=True)
        fd, temporary_path = tempfile.mkstemp(
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=self.dictionary_dir,
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=fields)
                writer.writeheader()
                for entry in entries.values():
                    row: dict[str, object] = {}
                    for field in fields:
                        value = entry.get(field)
                        row[field] = (
                            json.dumps(value, ensure_ascii=False)
                            if isinstance(value, (dict, list))
                            else "" if value is None else value
                        )
                    writer.writerow(row)
            Path(temporary_path).replace(path)
        except Exception:
            Path(temporary_path).unlink(missing_ok=True)
            raise

    def _normalize_entries(
        self,
        language: Languages,
        entries: Sequence[Mapping[str, object]] | Mapping[str, object],
    ) -> DictionaryEntries:
        if isinstance(entries, Mapping):
            if "surface" in entries:
                rows: Sequence[object] = [entries]
            else:
                rows = list(entries.values())
        else:
            rows = entries

        normalized: DictionaryEntries = {}
        for row in rows:
            if not isinstance(row, Mapping):
                raise ValueError("辞書項目はオブジェクトで指定してください")
            surface = row.get("surface")
            if not isinstance(surface, str) or not surface.strip():
                raise ValueError("辞書項目にはsurfaceが必要です")
            surface = surface.strip()
            entry: DictionaryEntry = {"surface": surface}
            if language == Languages.JP:
                reading = row.get("reading")
                if isinstance(reading, str) and reading.strip():
                    entry["reading"] = reading.strip()
                pronunciation = row.get("pronunciation")
                if isinstance(pronunciation, str) and pronunciation.strip():
                    entry["pronunciation"] = pronunciation.strip()
                elif isinstance(pronunciation, Mapping):
                    entry["pronunciation"] = dict(pronunciation)
                if "pronunciation" in entry and "reading" not in entry:
                    raise ValueError(
                        f"{surface}にpronunciationを指定する場合はreadingが必要です"
                    )
                tone = _parse_json_value(row.get("tone"))
                if tone is not None:
                    if not isinstance(tone, list):
                        raise ValueError(f"{surface}のtoneは配列が必要です")
                    entry["tone"] = tone
                if "reading" not in entry and "tone" not in entry:
                    raise ValueError(f"{surface}にはreadingまたはtoneが必要です")
                priority = row.get("priority", 5)
                entry["priority"] = int(priority) if priority not in (None, "") else 5
            else:
                pronunciation = _parse_json_value(row.get("pronunciation"))
                if pronunciation is not None:
                    if not isinstance(pronunciation, Mapping):
                        raise ValueError(
                            f"{surface}のpronunciationはオブジェクトが必要です"
                        )
                    entry["pronunciation"] = dict(pronunciation)
                tone = _parse_json_value(row.get("tone"))
                if tone is not None:
                    if not isinstance(tone, list):
                        raise ValueError(f"{surface}のtoneは配列が必要です")
                    entry["tone"] = tone
            normalized[surface] = entry
        return normalized

    @staticmethod
    def _validate_project_id(project_id: str) -> str:
        if (
            not isinstance(project_id, str)
            or _PROJECT_ID_PATTERN.fullmatch(project_id) is None
        ):
            raise ValueError(f"不正なproject_idです: {project_id}")
        return project_id


def _parse_json_value(value: object) -> object:
    if value is None or value == "":
        return None
    if isinstance(value, str):
        return json.loads(value)
    return value
