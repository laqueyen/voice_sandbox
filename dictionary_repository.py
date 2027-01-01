import csv
import json
import os
from pathlib import Path
import re
import tempfile
from typing import cast

from dictionary_normalizer import DictionaryNormalizer
from dictionary_types import (
    DICTIONARY_SUFFIX,
    DictionaryEntry,
    DictionaryLanguage,
    EnglishDictionaryEntry,
    JapaneseDictionaryEntry,
)


PROJECT_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]+")


class DictionaryRepository:
    def __init__(
        self,
        dictionary_dir: Path,
        normalizer: DictionaryNormalizer,
    ) -> None:
        self.directory = Path(dictionary_dir).expanduser().resolve()
        self._normalizer = normalizer

    def discover_project_ids(self) -> set[str]:
        project_ids: set[str] = set()
        if not self.directory.exists():
            return project_ids
        for path in self.directory.glob("*.csv"):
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

    def dictionary_path(
        self,
        language: DictionaryLanguage,
        project_id: str | None = None,
    ) -> Path:
        basename = (
            "default"
            if project_id is None
            else self.validate_project_id(project_id)
        )
        return self.directory / f"{basename}.{DICTIONARY_SUFFIX[language]}.csv"

    def read_layer(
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

        return self._normalizer.normalize_entries(
            language,
            raw_entries,
            str(path),
        )

    def persist_layer(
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

            persisted_entries = self.read_layer(temporary_path, language)
            os.replace(temporary_path, path)
            return persisted_entries
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    @staticmethod
    def validate_project_id(project_id: str) -> str:
        if (
            not isinstance(project_id, str)
            or PROJECT_ID_PATTERN.fullmatch(project_id) is None
            or project_id == "default"
        ):
            raise ValueError(f"不正なproject_idです: {project_id}")
        return project_id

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
