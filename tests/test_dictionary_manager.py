import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from dictionary_manager import DictionaryManager
from main import synthesize


class DictionaryManagerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.dictionary_dir = Path(self.temp_dir.name)
        self._write_japanese_csv(
            self.dictionary_dir / "default.csv",
            [
                {
                    "surface": "共有語",
                    "reading": "きょうゆうご",
                    "pronunciation": "",
                    "tone": "",
                    "priority": "5",
                },
                {
                    "surface": "共通語",
                    "reading": "きょうつうご",
                    "pronunciation": "",
                    "tone": "",
                    "priority": "5",
                },
            ],
        )
        self._write_japanese_csv(
            self.dictionary_dir / "alpha.csv",
            [
                {
                    "surface": "共有語",
                    "reading": "プロジェクト",
                    "pronunciation": "",
                    "tone": "",
                    "priority": "7",
                },
            ],
        )

    @staticmethod
    def _write_japanese_csv(path: Path, rows: list[dict[str, str]]) -> None:
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=["surface", "reading", "pronunciation", "tone", "priority"],
            )
            writer.writeheader()
            writer.writerows(rows)

    def test_project_dictionary_is_cached_and_request_merge_is_isolated(self) -> None:
        manager = DictionaryManager(self.dictionary_dir)

        project = manager.get_project_dictionary("alpha", "JP")
        self.assertIs(project, manager.get_project_dictionary("alpha", "JP"))
        self.assertEqual(project.entries["共有語"]["reading"], "プロジェクト")
        self.assertIn("共通語", project.entries)
        self.assertEqual(
            set(manager.get_project_layer("alpha", "JP").entries),
            {"共有語"},
        )

        request = manager.create_request_dictionary(
            "alpha",
            "JP",
            [
                {
                    "surface": "共有語",
                    "reading": "リクエスト",
                    "tone": [1, 0, 1, 0, 1],
                },
                {
                    "surface": "追加語",
                    "reading": "ついかご",
                },
            ],
        )

        self.assertEqual(request.entries["共有語"]["reading"], "リクエスト")
        self.assertEqual(request.entries["共有語"]["priority"], 5)
        self.assertNotIn("追加語", project.entries)
        self.assertEqual(project.entries["共有語"]["reading"], "プロジェクト")

    def test_missing_default_and_project_layers_are_empty(self) -> None:
        manager = DictionaryManager(self.dictionary_dir / "missing")

        self.assertEqual(manager.get_default_dictionary("JP").entries, {})
        self.assertEqual(manager.get_project_dictionary("alpha", "JP").entries, {})
        self.assertEqual(manager.get_project_dictionary("alpha", "EN").entries, {})

    def test_updates_persist_and_refresh_composed_project_cache(self) -> None:
        manager = DictionaryManager(self.dictionary_dir)
        manager.get_project_dictionary("alpha", "JP")

        updated_default = manager.update_default_dictionary(
            "JP",
            [
                {"surface": "新共通語", "reading": "しんきょうつうご"},
                {"surface": "共有語", "reading": "デフォルト"},
            ],
        )
        updated_project = manager.get_project_dictionary("alpha", "JP")

        self.assertEqual(updated_default.entries["共有語"]["priority"], 5)
        self.assertIn("新共通語", updated_project.entries)
        self.assertEqual(updated_project.entries["共有語"]["reading"], "プロジェクト")
        self.assertEqual(
            (self.dictionary_dir / "default.csv").read_text(encoding="utf-8").splitlines()[0],
            "surface,reading,pronunciation,tone,priority",
        )

        manager.update_project_dictionary(
            "alpha",
            "JP",
            [{"surface": "置換語", "reading": "おきかえご", "priority": 3}],
        )
        replaced = manager.get_project_dictionary("alpha", "JP")
        self.assertEqual(replaced.entries["共有語"]["reading"], "デフォルト")
        self.assertNotIn("共通語", replaced.entries)
        self.assertIn("置換語", replaced.entries)
        reloaded = DictionaryManager(self.dictionary_dir)
        self.assertEqual(
            reloaded.get_project_dictionary("alpha", "JP").entries,
            replaced.entries,
        )

    def test_failed_file_replace_keeps_cached_dictionary_and_file(self) -> None:
        manager = DictionaryManager(self.dictionary_dir)
        before = manager.get_project_dictionary("alpha", "JP")
        path = self.dictionary_dir / "alpha.csv"
        old_content = path.read_text(encoding="utf-8")

        with patch("dictionary_manager.os.replace", side_effect=OSError("write failed")):
            with self.assertRaisesRegex(OSError, "write failed"):
                manager.update_project_dictionary(
                    "alpha",
                    "JP",
                    [{"surface": "新語", "reading": "しんご"}],
                )

        self.assertIs(manager.get_project_dictionary("alpha", "JP"), before)
        self.assertEqual(path.read_text(encoding="utf-8"), old_content)

    def test_reload_picks_up_external_file_changes(self) -> None:
        manager = DictionaryManager(self.dictionary_dir)
        self._write_japanese_csv(
            self.dictionary_dir / "beta.csv",
            [
                {
                    "surface": "新規",
                    "reading": "しんき",
                    "pronunciation": "",
                    "tone": "",
                    "priority": "5",
                }
            ],
        )

        manager.reload()

        self.assertEqual(manager.list_projects(), ["alpha", "beta"])
        self.assertIn("新規", manager.get_project_dictionary("beta", "JP").entries)

    def test_english_dictionary_uses_separate_file_and_round_trips(self) -> None:
        manager = DictionaryManager(self.dictionary_dir)
        updated = manager.update_project_dictionary(
            "alpha",
            "EN",
            [
                {
                    "surface": "hello",
                    "pronunciation": {
                        "phonemes": ["HH", "AH", "L", "OW"],
                        "stress": [0, 1, 0, 0],
                    },
                    "tone": [0, 2, 1, 3],
                }
            ],
        )
        english_path = self.dictionary_dir / "alpha.en.csv"

        self.assertEqual(
            english_path.read_text(encoding="utf-8").splitlines()[0],
            "surface,pronunciation,tone",
        )
        self.assertEqual(
            manager.get_project_dictionary("alpha", "EN").entries,
            updated.entries,
        )
        self.assertEqual(
            manager.get_project_dictionary("alpha", "JP").entries["共有語"]["reading"],
            "プロジェクト",
        )

    def test_accent_type_is_not_accepted_as_dictionary_data(self) -> None:
        with self.assertRaisesRegex(ValueError, "不明な項目"):
            DictionaryManager.normalize_entries(
                "JP",
                [{"surface": "語", "reading": "ご", "accent_type": 1}],
            )

    def test_empty_effective_dictionary_skips_openjtalk_dictionary_build(self) -> None:
        model = Mock()
        model.infer.return_value = (24000, [])

        result = synthesize(
            model,
            "辞書なし",
            {},
            {},
            self.dictionary_dir,
        )

        self.assertEqual(result, (24000, []))
        model.infer.assert_called_once()


if __name__ == "__main__":
    unittest.main()
