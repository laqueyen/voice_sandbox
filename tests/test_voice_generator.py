from contextlib import nullcontext
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from style_bert_vits2.constants import Languages

from voice_generator import VoiceGenerator


class VoiceGeneratorTests(unittest.TestCase):
    def test_generate_loads_managers_and_uses_same_tone_for_inference(self) -> None:
        model = Mock()
        model.infer.return_value = (22050, [1, 2, 3])
        tone_generator = Mock()
        tone_generator.activate.return_value = nullcontext()
        tone_generator.generate.return_value = [0, 1, 0]
        model_manager = Mock()
        model_manager.load_model.return_value = model
        dictionary_manager = Mock()
        dictionary_manager.get_tonegenerator.return_value = tone_generator

        with (
            patch("voice_generator.ModelManager", return_value=model_manager) as mm,
            patch(
                "voice_generator.DictionaryManager",
                return_value=dictionary_manager,
            ) as dm,
            patch("voice_generator.ModelManager.load_japanese_bert") as load_bert,
        ):
            generator = VoiceGenerator(
                Path("models"),
                Path("dictionaries"),
                device="cuda",
                max_model_cache_size=2,
                tone_generator_cache_count=4,
            )
            result = generator.generate(
                "model-a",
                "project-a",
                "jp",
                "text",
                [{"surface": "text", "reading": "テキスト"}],
            )

        mm.assert_called_once_with(
            Path("models"),
            device="cuda",
            max_cache_size=2,
        )
        dm.assert_called_once_with(Path("dictionaries"), cache_count=4)
        model_manager.load_model.assert_called_once_with("model-a")
        dictionary_manager.get_tonegenerator.assert_called_once_with(
            "project-a",
            Languages.JP,
            [{"surface": "text", "reading": "テキスト"}],
        )
        load_bert.assert_called_once_with()
        tone_generator.generate.assert_called_once_with("text")
        model.infer.assert_called_once_with(
            text="text",
            language=Languages.JP,
            line_split=False,
            given_tone=[0, 1, 0],
        )
        self.assertEqual(result, (22050, [1, 2, 3]))

    def test_generate_loads_english_bert(self) -> None:
        model = Mock()
        model.infer.return_value = (22050, [1, 2, 3])
        tone_generator = Mock()
        tone_generator.activate.return_value = nullcontext()
        tone_generator.generate.return_value = [0, 2, 1]
        model_manager = Mock()
        model_manager.load_model.return_value = model
        dictionary_manager = Mock()
        dictionary_manager.get_tonegenerator.return_value = tone_generator

        with (
            patch("voice_generator.ModelManager", return_value=model_manager),
            patch(
                "voice_generator.DictionaryManager",
                return_value=dictionary_manager,
            ),
            patch("voice_generator.ModelManager.load_english_bert") as load_bert,
        ):
            generator = VoiceGenerator(Path("models"), Path("dictionaries"))
            result = generator.generate(
                "model-a",
                "project-a",
                Languages.EN,
                "hello",
            )

        load_bert.assert_called_once_with()
        model.infer.assert_called_once_with(
            text="hello",
            language=Languages.EN,
            line_split=False,
            given_tone=[0, 2, 1],
        )
        self.assertEqual(result, (22050, [1, 2, 3]))


if __name__ == "__main__":
    unittest.main()
