import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from style_bert_vits2.constants import Languages

from dictionary_manager import DictionaryManager


class FakeToneGenerator:
    def __init__(
        self,
        language: Languages,
        entries: dict[str, dict[str, object]],
    ) -> None:
        self.language = language
        self.entries = entries


class DictionaryManagerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.dictionary_dir = Path(self.temp_dir.name)
        (self.dictionary_dir / "common.jp.csv").write_text(
            "surface,reading,pronunciation,tone,priority\n"
            "共通,きょうつう,,,5\n"
            "重複,きょうつう,,,5\n",
            encoding="utf-8",
        )
        (self.dictionary_dir / "project-a.jp.csv").write_text(
            "surface,reading,pronunciation,tone,priority\n"
            "重複,ぷろじぇくと,,,5\n",
            encoding="utf-8",
        )

    def test_common_project_request_merge_and_cache(self) -> None:
        with patch("dictionary_manager.ToneGenerator", FakeToneGenerator):
            manager = DictionaryManager(self.dictionary_dir)
            cached = manager.get_tonegenerator("project-a", Languages.JP)
            cached_again = manager.get_tonegenerator("project-a", Languages.JP, [])
            request = manager.get_tonegenerator(
                "project-a",
                Languages.JP,
                [{"surface": "重複", "reading": "りくえすと"}],
            )

        self.assertIs(cached, cached_again)
        self.assertEqual(cached.entries["重複"]["reading"], "ぷろじぇくと")
        self.assertIn("共通", cached.entries)
        self.assertIsNot(request, cached)
        self.assertEqual(request.entries["重複"]["reading"], "りくえすと")
        self.assertEqual(manager.cached_tonegenerator_count, 1)

    def test_updates_rebuild_affected_cache_and_persist(self) -> None:
        with patch("dictionary_manager.ToneGenerator", FakeToneGenerator):
            manager = DictionaryManager(self.dictionary_dir)
            original_a = manager.get_tonegenerator("project-a", Languages.JP)
            original_b = manager.get_tonegenerator("project-b", Languages.JP)

            manager.update_common(
                Languages.JP,
                [{"surface": "共通", "reading": "こうつう"}],
            )
            updated_a = manager.get_tonegenerator("project-a", Languages.JP)
            updated_b = manager.get_tonegenerator("project-b", Languages.JP)

            manager.update_project(
                "project-a",
                Languages.JP,
                [{"surface": "新規", "reading": "しんき"}],
            )
            updated_project_a = manager.get_tonegenerator(
                "project-a", Languages.JP
            )

        self.assertIsNot(original_a, updated_a)
        self.assertIsNot(original_b, updated_b)
        self.assertEqual(updated_a.entries["共通"]["reading"], "こうつう")
        self.assertEqual(updated_a.entries["重複"]["reading"], "ぷろじぇくと")
        self.assertEqual(updated_b.entries["共通"]["reading"], "こうつう")
        self.assertNotIn("重複", updated_project_a.entries)
        self.assertIn("新規", updated_project_a.entries)
        with (self.dictionary_dir / "common.jp.csv").open(
            encoding="utf-8", newline=""
        ) as file:
            self.assertEqual(next(csv.DictReader(file))["reading"], "こうつう")
        self.assertTrue((self.dictionary_dir / "project-a.jp.csv").is_file())

    def test_failed_rebuild_keeps_file_and_cached_generator(self) -> None:
        with patch("dictionary_manager.ToneGenerator", FakeToneGenerator):
            manager = DictionaryManager(self.dictionary_dir)
            cached = manager.get_tonegenerator("project-a", Languages.JP)
            original_csv = (self.dictionary_dir / "common.jp.csv").read_text(
                encoding="utf-8"
            )
            with patch(
                "dictionary_manager.ToneGenerator",
                side_effect=RuntimeError("build failed"),
            ):
                with self.assertRaisesRegex(RuntimeError, "build failed"):
                    manager.update_common(
                        Languages.JP,
                        [{"surface": "共通", "reading": "こうつう"}],
                    )

        self.assertIs(manager.get_tonegenerator("project-a", Languages.JP), cached)
        self.assertEqual(
            (self.dictionary_dir / "common.jp.csv").read_text(encoding="utf-8"),
            original_csv,
        )

    def test_reads_english_file_separately(self) -> None:
        (self.dictionary_dir / "common.en.csv").write_text(
            "surface,pronunciation,tone\n"
            'hello,"{""phonemes"":[""HH"",""AH""],""stress"":[0,1]}","[0, 2]"\n',
            encoding="utf-8",
        )
        with patch("dictionary_manager.ToneGenerator", FakeToneGenerator):
            manager = DictionaryManager(self.dictionary_dir)
            english = manager.get_tonegenerator("project-a", Languages.EN)

        self.assertEqual(
            english.entries["hello"]["pronunciation"],
            {"phonemes": ["HH", "AH"], "stress": [0, 1]},
        )
        self.assertEqual(english.entries["hello"]["tone"], [0, 2])

    def test_accepts_japanese_tone_without_reading(self) -> None:
        (self.dictionary_dir / "common.jp.csv").write_text(
            "surface,tone\nこんにちは,\"[0, 1, 0, 1, 0]\"\n",
            encoding="utf-8",
        )
        with patch("dictionary_manager.ToneGenerator", FakeToneGenerator):
            manager = DictionaryManager(self.dictionary_dir)
            generator = manager.get_tonegenerator("project-a", Languages.JP)

        entry = generator.entries["こんにちは"]
        self.assertNotIn("reading", entry)
        self.assertEqual(entry["tone"], [0, 1, 0, 1, 0])

    def test_pronunciation_without_reading_is_rejected(self) -> None:
        with patch("dictionary_manager.ToneGenerator", FakeToneGenerator):
            manager = DictionaryManager(self.dictionary_dir)
            with self.assertRaisesRegex(ValueError, "pronunciationを指定する場合"):
                manager.update_project(
                    "project-a",
                    Languages.JP,
                    [{"surface": "今日は", "pronunciation": "コンニチワ"}],
                )


if __name__ == "__main__":
    unittest.main()
