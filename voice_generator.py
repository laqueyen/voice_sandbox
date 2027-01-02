from pathlib import Path
from typing import Any, Mapping, Sequence

from numpy.typing import NDArray
from style_bert_vits2.constants import Languages

from dictionary_manager import DictionaryManager
from model_manager import ModelManager
from tone_generator import normalize_language


class VoiceGenerator:
    def __init__(
        self,
        model_dir: Path,
        dictionary_dir: Path,
        device: str = "cpu",
        max_model_cache_size: int = 1,
        tone_generator_cache_count: int = 10,
    ) -> None:
        self.model_manager = ModelManager(
            model_dir,
            device=device,
            max_cache_size=max_model_cache_size,
        )
        self.dictionary_manager = DictionaryManager(
            dictionary_dir,
            cache_count=tone_generator_cache_count,
        )

    def generate(
        self,
        model_identifier: str | Path,
        project_id: str,
        language: Languages | str,
        text: str,
        request_entries: Sequence[Mapping[str, object]]
        | Mapping[str, object]
        | None = None,
    ) -> tuple[int, NDArray[Any]]:
        language = normalize_language(language)
        model = self.model_manager.load_model(model_identifier)
        tone_generator = self.dictionary_manager.get_tonegenerator(
            project_id,
            language,
            request_entries,
        )

        if language == Languages.JP:
            ModelManager.load_japanese_bert()
        else:
            ModelManager.load_english_bert()

        with tone_generator.activate():
            tones = tone_generator.generate(text)
            return model.infer(
                text=text,
                language=language,
                line_split=False,
                given_tone=tones,
            )
