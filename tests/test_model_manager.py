from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import call, patch

from style_bert_vits2.constants import Languages

from model_manager import ModelManager


class FakeModel:
    instances: list["FakeModel"] = []

    def __init__(self, **kwargs: object) -> None:
        self.model_path = kwargs["model_path"]
        self.loaded = False
        self.__class__.instances.append(self)

    def load(self) -> None:
        self.loaded = True


class FakeModelHolder:
    def __init__(self, model_root_dir: Path, device: str) -> None:
        del device
        self.models_info = []
        if not model_root_dir.exists():
            raise FileNotFoundError(model_root_dir)
        for model_dir in sorted(
            path for path in model_root_dir.iterdir() if path.is_dir()
        ):
            files = sorted(
                path
                for path in model_dir.iterdir()
                if path.suffix in {".pth", ".pt", ".safetensors"}
            )
            if files:
                self.models_info.append(
                    SimpleNamespace(
                        name=model_dir.name,
                        files=[str(path) for path in files],
                        speakers=["speaker"],
                        styles=["Neutral"],
                    )
                )


class ModelManagerTests(unittest.TestCase):
    def setUp(self) -> None:
        FakeModel.instances = []
        self.temp_dir = TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.model_dir = Path(self.temp_dir.name)
        self._add_model("alpha", "alpha-1.safetensors")
        self._add_model("beta", "beta-1.safetensors")
        self._add_model("gamma", "gamma-1.safetensors")
        self.holder_patch = patch("model_manager.TTSModelHolder", FakeModelHolder)
        self.model_patch = patch("model_manager.TTSModel", FakeModel)
        self.holder_patch.start()
        self.model_patch.start()
        self.addCleanup(self.holder_patch.stop)
        self.addCleanup(self.model_patch.stop)

    def _add_model(self, name: str, filename: str) -> Path:
        model_dir = self.model_dir / name
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / filename
        model_path.touch()
        return model_path

    def test_lists_models_and_loads_by_name_or_file(self) -> None:
        manager = ModelManager(self.model_dir)

        models = manager.list_models()
        self.assertEqual([model.name for model in models], ["alpha", "beta", "gamma"])
        self.assertEqual(models[0].speakers, ("speaker",))

        by_name = manager.load_model("alpha")
        by_file = manager.load_model(models[0].files[0])

        self.assertIs(by_name, by_file)
        self.assertTrue(by_name.loaded)
        self.assertEqual(manager.cached_model_count, 1)

    def test_cache_evicts_least_frequently_used_model(self) -> None:
        manager = ModelManager(self.model_dir, max_cache_size=2)

        alpha = manager.load_model("alpha")
        self.assertIs(manager.load_model("alpha"), alpha)
        manager.load_model("beta")
        manager.load_model("gamma")
        alpha_again = manager.load_model("alpha")

        self.assertIs(alpha_again, alpha)
        self.assertEqual(manager.cached_model_count, 2)
        self.assertEqual(len(FakeModel.instances), 3)
        self.assertIsNot(manager.load_model("beta"), FakeModel.instances[1])

    def test_reload_refreshes_models_and_clears_cache(self) -> None:
        manager = ModelManager(self.model_dir)
        manager.load_model("alpha")
        self._add_model("delta", "delta-1.safetensors")

        models = manager.reload()

        self.assertEqual(
            [model.name for model in models],
            ["alpha", "beta", "delta", "gamma"],
        )
        self.assertEqual(manager.cached_model_count, 0)
        self.assertIsNot(manager.load_model("alpha"), FakeModel.instances[0])

    def test_load_failure_does_not_enter_cache(self) -> None:
        manager = ModelManager(self.model_dir)
        with patch.object(FakeModel, "load", side_effect=RuntimeError("load failed")):
            with self.assertRaisesRegex(RuntimeError, "load failed"):
                manager.load_model("alpha")

        self.assertEqual(manager.cached_model_count, 0)

    def test_zero_cache_size_loads_without_caching(self) -> None:
        manager = ModelManager(self.model_dir, max_cache_size=0)

        first = manager.load_model("alpha")
        second = manager.load_model("alpha")

        self.assertIsNot(first, second)
        self.assertEqual(manager.cached_model_count, 0)

    def test_jvnv_download_delegates_existing_files_to_huggingface(self) -> None:
        model_dir = self.model_dir / "not-created-yet"
        downloaded_model_dir = model_dir / "jvnv-F1-jp"
        downloaded_model_dir.mkdir(parents=True)
        (downloaded_model_dir / "config.json").touch()
        (downloaded_model_dir / "style_vectors.npy").touch()
        (downloaded_model_dir / "jvnv-F1-jp_e160_s14000.safetensors").touch()

        def download(
            *,
            repo_id: str,
            local_dir: Path | None = None,
            allow_patterns: list[str] | None = None,
        ) -> str:
            assert repo_id == "litagin/style_bert_vits2_jvnv"
            assert local_dir is not None
            assert allow_patterns is not None
            downloaded_model_dir = local_dir / "jvnv-F1-jp"
            downloaded_model_dir.mkdir(parents=True, exist_ok=True)
            (downloaded_model_dir / "config.json").touch()
            (downloaded_model_dir / "style_vectors.npy").touch()
            (downloaded_model_dir / "jvnv-F1-jp_e160_s14000.safetensors").touch()
            return str(local_dir)

        with patch(
            "model_manager.snapshot_download",
            side_effect=download,
        ) as download_mock:
            ModelManager.download_jvnv_models(model_dir)
        download_mock.assert_called_once()
        self.assertEqual(
            download_mock.call_args.kwargs["repo_id"],
            "litagin/style_bert_vits2_jvnv",
        )
        self.assertEqual(
            download_mock.call_args.kwargs["local_dir"],
            model_dir.resolve(),
        )

        manager = ModelManager(model_dir)
        self.assertEqual([model.name for model in manager.list_models()], ["jvnv-F1-jp"])

    def test_bert_loading_uses_each_languages_model_and_tokenizer(self) -> None:
        with patch("model_manager.bert_models.load_model") as model_mock, patch(
            "model_manager.bert_models.load_tokenizer"
        ) as tokenizer_mock:
            ModelManager.load_japanese_bert()
            ModelManager.load_english_bert()
            ModelManager.load_japanese_bert_tokenizer()
            ModelManager.load_english_bert_tokenizer()

        self.assertEqual(
            model_mock.call_args_list,
            [
                call(Languages.JP, "ku-nlp/deberta-v2-large-japanese-char-wwm"),
                call(Languages.EN, "microsoft/deberta-v3-large"),
            ],
        )
        self.assertEqual(
            tokenizer_mock.call_args_list,
            [
                call(Languages.JP, "ku-nlp/deberta-v2-large-japanese-char-wwm"),
                call(Languages.EN, "microsoft/deberta-v3-large"),
                call(Languages.JP, "ku-nlp/deberta-v2-large-japanese-char-wwm"),
                call(Languages.EN, "microsoft/deberta-v3-large"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
