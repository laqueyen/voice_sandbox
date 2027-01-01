import csv
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from style_bert_vits2.constants import Languages

from dictionary_manager import DictionaryManager
from main import synthesize
from tone_generator import ToneGenerator


class DictionaryManagerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.dictionary_dir = Path(self.temp_dir.name)
        self._write_japanese_csv(
            self.dictionary_dir / "default.jp.csv",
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
            self.dictionary_dir / "alpha.jp.csv",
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

    def test_cache_count_zero_disables_project_cache(self) -> None:
        manager = DictionaryManager(self.dictionary_dir, cache_count=0)

        first = manager.get_project_dictionary("alpha", "JP")
        second = manager.get_project_dictionary("alpha", "JP")

        self.assertIsNot(first, second)

    def test_language_specific_file_names_are_used(self) -> None:
        manager = DictionaryManager(self.dictionary_dir)

        manager.update_project(
            "beta",
            "JP",
            [{"surface": "日本語", "reading": "にほんご"}],
        )
        manager.update_project(
            "beta",
            "EN",
            [
                {
                    "surface": "hello",
                    "pronunciation": {
                        "phonemes": ["HH", "AH", "L", "OW"],
                        "stress": [0, 1, 0, 0],
                    },
                }
            ],
        )

        self.assertTrue((self.dictionary_dir / "beta.jp.csv").is_file())
        self.assertTrue((self.dictionary_dir / "beta.en.csv").is_file())

    def test_get_tonegenerator_caches_base_and_isolates_request_entries(self) -> None:
        manager = DictionaryManager(self.dictionary_dir)

        def compile_dictionary(csv_path: str, dic_path: str) -> None:
            Path(dic_path).touch()

        with patch(
            "dictionary_manager.pyopenjtalk.mecab_dict_index",
            side_effect=compile_dictionary,
        ), patch(
            "dictionary_manager.pyopenjtalk.OpenJTalk",
            return_value=Mock(),
        ):
            base = manager.get_tonegenerator("alpha", "JP")
            self.assertIs(base, manager.get_tonegenerator("alpha", "JP"))

            request = manager.get_tonegenerator(
                "alpha",
                "JP",
                [{"surface": "共有語", "reading": "リクエスト"}],
            )

        self.assertIsInstance(base, ToneGenerator)
        self.assertIsNot(base, request)
        self.assertEqual(base.entries["共有語"]["reading"], "プロジェクト")
        self.assertEqual(request.entries["共有語"]["reading"], "リクエスト")

    def test_tonegenerator_cache_obeys_cache_count_and_update_invalidation(self) -> None:
        manager = DictionaryManager(self.dictionary_dir, cache_count=1)

        def compile_dictionary(csv_path: str, dic_path: str) -> None:
            Path(dic_path).touch()

        with patch(
            "dictionary_manager.pyopenjtalk.mecab_dict_index",
            side_effect=compile_dictionary,
        ), patch(
            "dictionary_manager.pyopenjtalk.OpenJTalk",
            return_value=Mock(),
        ):
            alpha = manager.get_tonegenerator("alpha", "JP")
            manager.get_tonegenerator("beta", "JP")
            self.assertIsNot(alpha, manager.get_tonegenerator("alpha", "JP"))

            before_update = manager.get_tonegenerator("alpha", "JP")
            manager.update_project(
                "alpha",
                "JP",
                [{"surface": "更新語", "reading": "こうしんご"}],
            )
            after_update = manager.get_tonegenerator("alpha", "JP")

        self.assertIsNot(before_update, after_update)
        self.assertIn("更新語", after_update.entries)

    def test_english_tonegenerator_uses_english_dictionary_layer(self) -> None:
        manager = DictionaryManager(self.dictionary_dir)
        generator = manager.get_tonegenerator(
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

        self.assertEqual(generator.language, "EN")
        self.assertIn("hello", generator.entries)
        tokenizer = Mock()
        tokenizer.tokenize.return_value = ["▁hello"]
        with patch(
            "tone_generator.bert_models.load_tokenizer",
            return_value=tokenizer,
        ), patch(
            "tone_generator.english_g2p",
            return_value=(
                ["_", "hh", "ah", "l", "ow", "_"],
                [0, 3, 1, 3, 2, 0],
                [1, 4, 1],
            ),
        ):
            result = generator.generate("hello")

        self.assertEqual(result, [0, 0, 2, 1, 3, 0])

    def test_japanese_tonegenerator_generates_tones_from_text_dictionary(self) -> None:
        manager = DictionaryManager(self.dictionary_dir)

        def compile_dictionary(csv_path: str, dic_path: str) -> None:
            Path(dic_path).touch()

        with patch(
            "dictionary_manager.pyopenjtalk.mecab_dict_index",
            side_effect=compile_dictionary,
        ), patch(
            "dictionary_manager.pyopenjtalk.OpenJTalk",
            return_value=Mock(),
        ), patch(
            "tone_generator.g2kata_tone",
            return_value=[("ゴ", 0)],
        ) as generate_tone, patch(
            "tone_generator.japanese_g2p.text_to_sep_kata",
            return_value=(["語"], ["ゴ"]),
        ):
            generator = manager.get_tonegenerator(
                "alpha",
                "JP",
                [{"surface": "語", "reading": "ご", "tone": [1]}],
            )
            result = generator.generate("語")

        self.assertEqual(result, [0, 1, 1, 0])
        generate_tone.assert_called_once_with("語")

    def test_japanese_tone_generation_delegates_to_style_bert_vits2(self) -> None:
        manager = DictionaryManager(self.dictionary_dir)

        def compile_dictionary(csv_path: str, dic_path: str) -> None:
            Path(dic_path).touch()

        with patch(
            "dictionary_manager.pyopenjtalk.mecab_dict_index",
            side_effect=compile_dictionary,
        ), patch(
            "dictionary_manager.pyopenjtalk.OpenJTalk",
            return_value=Mock(),
        ), patch(
            "tone_generator.g2kata_tone",
            return_value=[("ゴ", 1)],
        ) as generate_tone, patch(
            "tone_generator.japanese_g2p.text_to_sep_kata",
            side_effect=AssertionError("no dictionary tone override is needed"),
        ):
            generator = manager.get_tonegenerator("alpha", "JP")
            result = generator.generate("語")

        self.assertEqual(result, [0, 1, 1, 0])
        generate_tone.assert_called_once_with("語")

    def test_japanese_dictionary_tone_override_uses_library_mora_conversion(self) -> None:
        manager = DictionaryManager(self.dictionary_dir)

        def compile_dictionary(csv_path: str, dic_path: str) -> None:
            Path(dic_path).touch()

        with patch(
            "dictionary_manager.pyopenjtalk.mecab_dict_index",
            side_effect=compile_dictionary,
        ), patch(
            "dictionary_manager.pyopenjtalk.OpenJTalk",
            return_value=Mock(),
        ), patch(
            "tone_generator.g2kata_tone",
            return_value=[
                ("ス", 0),
                ("ウ", 0),
                ("パ", 0),
                ("ア", 0),
            ],
        ), patch(
            "tone_generator.japanese_g2p.text_to_sep_kata",
            return_value=(["スーパー"], ["スーパー"]),
        ):
            generator = manager.get_tonegenerator(
                "alpha",
                "JP",
                [
                    {
                        "surface": "スーパー",
                        "reading": "すーぱー",
                        "tone": [1, 0, 1, 0],
                    }
                ],
            )
            result = generator.generate("スーパー")

        self.assertEqual(result, [0, 1, 1, 0, 1, 1, 0, 0])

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
            (self.dictionary_dir / "default.jp.csv").read_text(encoding="utf-8").splitlines()[0],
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
        path = self.dictionary_dir / "alpha.jp.csv"
        old_content = path.read_text(encoding="utf-8")

        with patch("dictionary_repository.os.replace", side_effect=OSError("write failed")):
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
            self.dictionary_dir / "beta.jp.csv",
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

    def test_project_openjtalk_dictionary_is_cached_and_request_is_isolated(self) -> None:
        manager = DictionaryManager(self.dictionary_dir)

        def compile_dictionary(csv_path: str, dic_path: str) -> None:
            Path(dic_path).touch()

        with patch(
            "dictionary_manager.pyopenjtalk.mecab_dict_index",
            side_effect=compile_dictionary,
        ), patch(
            "dictionary_manager.pyopenjtalk.OpenJTalk",
            return_value=Mock(),
        ) as openjtalk:
            project = manager.get_project_openjtalk_dictionary("alpha", "JP")
            self.assertIs(
                project,
                manager.get_project_openjtalk_dictionary("alpha", "JP"),
            )

            request = manager.create_request_openjtalk_dictionary(
                "alpha",
                "JP",
                [{"surface": "共有語", "reading": "リクエスト"}],
            )

            self.assertEqual(
                request.entries["共有語"]["reading"],
                "リクエスト",
            )
            self.assertEqual(
                project.entries["共有語"]["reading"],
                "プロジェクト",
            )
            self.assertEqual(openjtalk.call_count, 2)

    def test_default_update_invalidates_all_project_openjtalk_caches(self) -> None:
        manager = DictionaryManager(self.dictionary_dir)

        def compile_dictionary(csv_path: str, dic_path: str) -> None:
            Path(dic_path).touch()

        with patch(
            "dictionary_manager.pyopenjtalk.mecab_dict_index",
            side_effect=compile_dictionary,
        ), patch(
            "dictionary_manager.pyopenjtalk.OpenJTalk",
            return_value=Mock(),
        ):
            before = manager.get_project_openjtalk_dictionary("alpha", "JP")
            manager.update_default_dictionary(
                "JP",
                [{"surface": "共有語", "reading": "デフォルトコウシン"}],
            )
            after = manager.get_project_openjtalk_dictionary("alpha", "JP")

        self.assertIsNot(before, after)
        self.assertEqual(after.entries["共有語"]["reading"], "プロジェクト")

    def test_project_update_invalidates_only_project_openjtalk_cache(self) -> None:
        manager = DictionaryManager(self.dictionary_dir)

        def compile_dictionary(csv_path: str, dic_path: str) -> None:
            Path(dic_path).touch()

        with patch(
            "dictionary_manager.pyopenjtalk.mecab_dict_index",
            side_effect=compile_dictionary,
        ), patch(
            "dictionary_manager.pyopenjtalk.OpenJTalk",
            return_value=Mock(),
        ):
            before = manager.get_project_openjtalk_dictionary("alpha", "JP")
            manager.update_project_dictionary(
                "alpha",
                "JP",
                [{"surface": "置換語", "reading": "おきかえご"}],
            )
            after = manager.get_project_openjtalk_dictionary("alpha", "JP")

        self.assertIsNot(before, after)
        self.assertIn("共有語", after.entries)
        self.assertIn("置換語", after.entries)

    def test_accent_type_is_not_accepted_as_dictionary_data(self) -> None:
        with self.assertRaisesRegex(ValueError, "不明な項目"):
            DictionaryManager.normalize_entries(
                "JP",
                [{"surface": "語", "reading": "ご", "accent_type": 1}],
            )

    def test_english_stress_values_are_limited_to_supported_range(self) -> None:
        with self.assertRaisesRegex(ValueError, "pronunciationが不正"):
            DictionaryManager.normalize_entries(
                "EN",
                [
                    {
                        "surface": "hello",
                        "pronunciation": {
                            "phonemes": ["HH"],
                            "stress": [3],
                        },
                    }
                ],
            )

    def test_empty_effective_dictionary_skips_openjtalk_dictionary_build(self) -> None:
        model = Mock()
        model.infer.return_value = (24000, [])

        with patch(
            "tone_generator.g2kata_tone",
            return_value=[("ジ", 0)],
        ), DictionaryManager(self.dictionary_dir / "missing") as manager:
            result = synthesize(model, "辞書なし", manager.get_tonegenerator("alpha", "JP"))

        self.assertEqual(result, (24000, []))
        model.infer.assert_called_once()

    def test_synthesis_uses_dictionary_for_pronunciation_without_custom_tones(self) -> None:
        model = Mock()
        model.infer.return_value = (24000, [])
        manager = DictionaryManager(self.dictionary_dir)
        generator = manager.get_tonegenerator("alpha", "JP")

        with patch.object(
            generator,
            "generate",
            return_value=[0, 0, 0, 0],
        ) as generate, patch.object(
            generator,
            "use_dictionary",
            return_value=nullcontext(),
        ) as use_dictionary:
            result = synthesize(model, "共有語", generator)

        self.assertEqual(result, (24000, []))
        generate.assert_called_once_with("共有語")
        use_dictionary.assert_called_once()
        model.infer.assert_called_once_with(
            text="共有語",
            language=Languages.JP,
            line_split=False,
            given_tone=[0, 0, 0, 0],
        )


if __name__ == "__main__":
    unittest.main()
