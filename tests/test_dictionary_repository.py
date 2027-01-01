from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from dictionary_normalizer import DictionaryNormalizer
from dictionary_repository import DictionaryRepository


class DictionaryRepositoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.normalizer = DictionaryNormalizer()
        self.repository = DictionaryRepository(
            Path(self.temp_dir.name),
            self.normalizer,
        )

    def test_persists_and_reads_japanese_and_english_layers(self) -> None:
        japanese = self.normalizer.normalize_entries(
            "JP",
            [{"surface": "語", "reading": "ご", "tone": [1]}],
        )
        english = self.normalizer.normalize_entries(
            "EN",
            [
                {
                    "surface": "hello",
                    "pronunciation": {
                        "phonemes": ["HH", "AH"],
                        "stress": [0, 1],
                    },
                    "tone": [0, 2],
                }
            ],
        )
        japanese_path = self.repository.dictionary_path("JP", "alpha")
        english_path = self.repository.dictionary_path("EN", "alpha")

        self.repository.persist_layer(japanese_path, "JP", japanese)
        self.repository.persist_layer(english_path, "EN", english)

        self.assertEqual(
            self.repository.read_layer(japanese_path, "JP"),
            japanese,
        )
        self.assertEqual(
            self.repository.read_layer(english_path, "EN"),
            english,
        )
        self.assertEqual(
            self.repository.discover_project_ids(),
            {"alpha"},
        )

    def test_failed_atomic_replace_keeps_existing_file_and_cleans_temp_file(self) -> None:
        path = self.repository.dictionary_path("JP", "alpha")
        original = self.normalizer.normalize_entries(
            "JP",
            [{"surface": "旧語", "reading": "きゅうご"}],
        )
        replacement = self.normalizer.normalize_entries(
            "JP",
            [{"surface": "新語", "reading": "しんご"}],
        )
        self.repository.persist_layer(path, "JP", original)
        original_content = path.read_text(encoding="utf-8")

        with patch(
            "dictionary_repository.os.replace",
            side_effect=OSError("replace failed"),
        ):
            with self.assertRaisesRegex(OSError, "replace failed"):
                self.repository.persist_layer(path, "JP", replacement)

        self.assertEqual(path.read_text(encoding="utf-8"), original_content)
        self.assertEqual(
            list(path.parent.glob(f".{path.name}.*.tmp")),
            [],
        )

    def test_rejects_invalid_csv_without_silent_fallback(self) -> None:
        path = self.repository.dictionary_path("EN", "alpha")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "surface,pronunciation,tone\nhello,not-json,\n",
            encoding="utf-8",
        )

        with self.assertRaisesRegex(ValueError, "JSON形式"):
            self.repository.read_layer(path, "EN")


if __name__ == "__main__":
    unittest.main()
