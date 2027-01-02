from dataclasses import dataclass
import gc
from pathlib import Path
from threading import RLock

from huggingface_hub import snapshot_download
import torch
from style_bert_vits2.constants import Languages
from style_bert_vits2.nlp import bert_models
from style_bert_vits2.tts_model import TTSModel, TTSModelHolder


JVNV_MODEL_REPO = "litagin/style_bert_vits2_jvnv"
JAPANESE_BERT_REPO = "ku-nlp/deberta-v2-large-japanese-char-wwm"
ENGLISH_BERT_REPO = "microsoft/deberta-v3-large"
JVNV_MODEL_FILES = [
    "jvnv-F1-jp/config.json",
    "jvnv-F1-jp/jvnv-F1-jp_e160_s14000.safetensors",
    "jvnv-F1-jp/style_vectors.npy",
]


@dataclass(frozen=True, slots=True)
class ModelInfo:
    name: str
    files: tuple[Path, ...]
    speakers: tuple[str, ...]
    styles: tuple[str, ...]


class ModelManager:
    def __init__(
        self,
        model_dir: Path,
        device: str = "cpu",
        max_cache_size: int = 1,
    ) -> None:
        if max_cache_size < 0:
            raise ValueError("max_cache_sizeは0以上にしてください")

        self.model_dir = Path(model_dir).expanduser().resolve()
        self.device = device
        self.max_cache_size = max_cache_size
        self._lock = RLock()
        self._models: tuple[ModelInfo, ...] = ()
        self._models_by_name: dict[str, ModelInfo] = {}
        self._cache: dict[Path, TTSModel] = {}
        self._cache_access_counts: dict[Path, int] = {}
        self._cache_last_access: dict[Path, int] = {}
        self._access_clock = 0
        self.reload()

    def list_models(self) -> list[ModelInfo]:
        with self._lock:
            return list(self._models)

    @property
    def cached_model_count(self) -> int:
        with self._lock:
            return len(self._cache)

    def reload(self) -> list[ModelInfo]:
        with self._lock:
            if self.model_dir.exists():
                holder = TTSModelHolder(self.model_dir, self.device)
                models = tuple(
                    sorted(
                        (
                            ModelInfo(
                                name=info.name,
                                files=tuple(
                                    sorted(
                                        Path(path).resolve()
                                        for path in info.files
                                    )
                                ),
                                speakers=tuple(info.speakers),
                                styles=tuple(info.styles),
                            )
                            for info in holder.models_info
                        ),
                        key=lambda model: model.name,
                    )
                )
            else:
                models = ()

            self._models = models
            self._models_by_name = {model.name: model for model in models}
            self._cache.clear()
            self._cache_access_counts.clear()
            self._cache_last_access.clear()
            gc.collect()
            return list(models)

    @classmethod
    def download_jvnv_models(cls, model_dir: Path) -> None:
        model_dir = Path(model_dir).expanduser().resolve()
        model_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=JVNV_MODEL_REPO,
            allow_patterns=JVNV_MODEL_FILES,
            local_dir=model_dir,
        )

    @classmethod
    def load_japanese_bert(cls) -> None:
        bert_models.load_model(Languages.JP, JAPANESE_BERT_REPO).to(
            dtype=torch.float32
        )
        bert_models.load_tokenizer(Languages.JP, JAPANESE_BERT_REPO)

    @classmethod
    def load_english_bert(cls) -> None:
        bert_models.load_model(Languages.EN, ENGLISH_BERT_REPO).to(
            dtype=torch.float32
        )
        bert_models.load_tokenizer(Languages.EN, ENGLISH_BERT_REPO)

    @classmethod
    def load_japanese_bert_tokenizer(cls) -> None:
        bert_models.load_tokenizer(Languages.JP, JAPANESE_BERT_REPO)

    @classmethod
    def load_english_bert_tokenizer(cls) -> None:
        bert_models.load_tokenizer(Languages.EN, ENGLISH_BERT_REPO)

    def load_model(self, identifier: str | Path) -> TTSModel:
        with self._lock:
            model_path = self._resolve_model_path(identifier)
            cached_model = self._cache.get(model_path)
            if cached_model is not None:
                self._record_access(model_path)
                return cached_model

            if not model_path.is_file():
                raise FileNotFoundError(
                    f"モデルファイルがありません。モデル一覧をreloadしてください: {model_path}"
                )

            model_name = next(
                model.name
                for model in self._models
                if model_path in model.files
            )
            model = TTSModel(
                model_path=model_path,
                config_path=self.model_dir / model_name / "config.json",
                style_vec_path=self.model_dir / model_name / "style_vectors.npy",
                device=self.device,
            )
            model.load()

            if self.max_cache_size:
                self._cache[model_path] = model
                self._cache_access_counts[model_path] = 0
                self._record_access(model_path)
                while len(self._cache) > self.max_cache_size:
                    least_used_path = min(
                        self._cache,
                        key=lambda path: (
                            self._cache_access_counts[path],
                            self._cache_last_access[path],
                        ),
                    )
                    del self._cache[least_used_path]
                    del self._cache_access_counts[least_used_path]
                    del self._cache_last_access[least_used_path]
                    gc.collect()
            return model

    def _record_access(self, model_path: Path) -> None:
        self._access_clock += 1
        self._cache_access_counts[model_path] += 1
        self._cache_last_access[model_path] = self._access_clock

    def _resolve_model_path(self, identifier: str | Path) -> Path:
        value = str(identifier).strip()
        if not value:
            raise ValueError("モデル名またはモデルファイルを指定してください")

        model = self._models_by_name.get(value)
        if model is not None:
            if not model.files:
                raise ValueError(f"モデルファイルがありません: {value}")
            return model.files[0]

        candidate = Path(value).expanduser()
        if not candidate.is_absolute():
            candidate = self.model_dir / candidate
        candidate = candidate.resolve()

        for model in self._models:
            if candidate == (self.model_dir / model.name).resolve():
                if not model.files:
                    raise ValueError(f"モデルファイルがありません: {model.name}")
                return model.files[0]

        exact_matches = [
            path
            for model in self._models
            for path in model.files
            if path == candidate
        ]
        matches = exact_matches or [
            path
            for model in self._models
            for path in model.files
            if path.name == Path(value).name
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(f"モデルファイル名が重複しています: {value}")
        raise ValueError(f"モデル名またはモデルファイルが見つかりません: {value}")
