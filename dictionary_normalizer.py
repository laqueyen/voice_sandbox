from collections.abc import Mapping

from style_bert_vits2.nlp.japanese.mora_list import MORA_KATA_TO_MORA_PHONEMES

from dictionary_types import (
    DictionaryEntry,
    DictionaryLanguageInput,
    EnglishDictionaryEntry,
    EnglishPronunciation,
    JapaneseDictionaryEntry,
    validate_language,
)


MORA_KEYS = tuple(
    sorted(MORA_KATA_TO_MORA_PHONEMES, key=len, reverse=True)
)


class DictionaryNormalizer:
    def normalize_entries(
        self,
        language: DictionaryLanguageInput,
        raw_entries: object,
        source: str = "dictionary",
    ) -> dict[str, DictionaryEntry]:
        language = validate_language(language)
        if isinstance(raw_entries, Mapping):
            entries_to_normalize: list[object] = []
            for surface, raw_entry in raw_entries.items():
                if not isinstance(surface, str) or not isinstance(raw_entry, Mapping):
                    raise ValueError(
                        f"{source}の辞書項目はsurfaceをキーとするオブジェクトにしてください"
                    )
                item = dict(raw_entry)
                if "surface" in item and item["surface"] != surface:
                    raise ValueError(
                        f"{source}のsurfaceキーと辞書項目が一致しません: {surface}"
                    )
                item["surface"] = surface
                entries_to_normalize.append(item)
        elif isinstance(raw_entries, list):
            entries_to_normalize = raw_entries
        else:
            raise ValueError(f"{source}の辞書項目は配列にしてください")

        entries: dict[str, DictionaryEntry] = {}
        for index, raw_entry in enumerate(entries_to_normalize, start=1):
            if not isinstance(raw_entry, dict):
                raise ValueError(
                    f"{source}の辞書項目{index}はオブジェクトにしてください"
                )

            surface = raw_entry.get("surface")
            if not isinstance(surface, str) or not surface.strip():
                raise ValueError(
                    f"{source}の辞書項目{index}にsurfaceが必要です"
                )
            surface = surface.strip()
            if surface in entries:
                raise ValueError(f"{source}にsurfaceの重複があります: {surface}")

            if language == "JP":
                entry = self._normalize_japanese_entry(
                    raw_entry,
                    surface,
                    source,
                    index,
                )
            else:
                entry = self._normalize_english_entry(
                    raw_entry,
                    surface,
                    source,
                    index,
                )
            entries[surface] = entry
        return entries

    @staticmethod
    def _normalize_japanese_entry(
        raw_entry: dict[str, object],
        surface: str,
        source: str,
        index: int,
    ) -> JapaneseDictionaryEntry:
        allowed_fields = {"surface", "reading", "pronunciation", "tone", "priority"}
        if set(raw_entry) - allowed_fields:
            raise ValueError(f"{source}の辞書項目{index}に不明な項目があります")

        raw_reading = raw_entry.get("reading")
        if not isinstance(raw_reading, str) or not raw_reading.strip():
            raise ValueError(f"{source}の辞書項目{index}にreadingが必要です")
        reading = to_katakana(raw_reading.strip())
        count_mora(reading)

        raw_pronunciation = raw_entry.get("pronunciation")
        if raw_pronunciation is None or (
            isinstance(raw_pronunciation, str) and not raw_pronunciation.strip()
        ):
            pronunciation = reading
        elif isinstance(raw_pronunciation, str) and raw_pronunciation.strip():
            pronunciation = to_katakana(raw_pronunciation.strip())
        else:
            raise ValueError(
                f"{source}の辞書項目{index}のpronunciationが不正です"
            )
        mora_count = count_mora(pronunciation)

        tone = DictionaryNormalizer._normalize_tone(
            raw_entry.get("tone"),
            maximum=1,
            expected_length=mora_count,
            source=source,
            index=index,
        )
        raw_priority = raw_entry.get("priority", 5)
        if raw_priority is None or (
            isinstance(raw_priority, str) and not raw_priority.strip()
        ):
            raw_priority = 5
        if isinstance(raw_priority, bool):
            raise ValueError(f"{source}の辞書項目{index}のpriorityが不正です")
        try:
            priority = int(raw_priority)
        except (OverflowError, TypeError, ValueError) as error:
            raise ValueError(
                f"{source}の辞書項目{index}のpriorityが不正です"
            ) from error
        if isinstance(raw_priority, float) and not raw_priority.is_integer():
            raise ValueError(f"{source}の辞書項目{index}のpriorityが不正です")

        return {
            "surface": surface,
            "reading": reading,
            "pronunciation": pronunciation,
            "tone": tone,
            "priority": priority,
        }

    @staticmethod
    def _normalize_english_entry(
        raw_entry: dict[str, object],
        surface: str,
        source: str,
        index: int,
    ) -> EnglishDictionaryEntry:
        allowed_fields = {"surface", "pronunciation", "tone"}
        if set(raw_entry) - allowed_fields:
            raise ValueError(f"{source}の辞書項目{index}に不明な項目があります")

        pronunciation: EnglishPronunciation | None = None
        raw_pronunciation = raw_entry.get("pronunciation")
        phoneme_count: int | None = None
        if raw_pronunciation is not None and not (
            isinstance(raw_pronunciation, str) and not raw_pronunciation.strip()
        ):
            if not isinstance(raw_pronunciation, dict):
                raise ValueError(
                    f"{source}の辞書項目{index}のpronunciationが不正です"
                )
            if set(raw_pronunciation) != {"phonemes", "stress"}:
                raise ValueError(
                    f"{source}の辞書項目{index}のpronunciationには"
                    "phonemesとstressが必要です"
                )
            phonemes = raw_pronunciation["phonemes"]
            stress = raw_pronunciation["stress"]
            if (
                not isinstance(phonemes, list)
                or not phonemes
                or any(not isinstance(phone, str) or not phone for phone in phonemes)
                or not isinstance(stress, list)
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or not 0 <= value <= 2
                    for value in stress
                )
                or len(phonemes) != len(stress)
            ):
                raise ValueError(
                    f"{source}の辞書項目{index}のpronunciationが不正です"
                )
            pronunciation = {
                "phonemes": list(phonemes),
                "stress": list(stress),
            }
            phoneme_count = len(phonemes)

        tone = DictionaryNormalizer._normalize_tone(
            raw_entry.get("tone"),
            maximum=3,
            expected_length=phoneme_count,
            source=source,
            index=index,
        )
        return {
            "surface": surface,
            "pronunciation": pronunciation,
            "tone": tone,
        }

    @staticmethod
    def _normalize_tone(
        raw_tone: object,
        maximum: int,
        expected_length: int | None,
        source: str,
        index: int,
    ) -> list[int] | None:
        if raw_tone is None or (
            isinstance(raw_tone, str) and not raw_tone.strip()
        ):
            return None
        if (
            not isinstance(raw_tone, list)
            or any(
                isinstance(value, bool)
                or not isinstance(value, int)
                or not 0 <= value <= maximum
                for value in raw_tone
            )
        ):
            raise ValueError(f"{source}の辞書項目{index}のtoneが不正です")
        if expected_length is not None and len(raw_tone) != expected_length:
            raise ValueError(
                f"{source}の辞書項目{index}のtoneは"
                f"{expected_length}要素で指定してください"
            )
        return list(raw_tone)


def to_katakana(text: str) -> str:
    return "".join(
        chr(ord(character) + 0x60)
        if "\u3041" <= character <= "\u3096"
        else character
        for character in text
    )


def count_mora(pronunciation: str) -> int:
    return len(split_mora(pronunciation))


def split_mora(pronunciation: str) -> list[str]:
    position = 0
    moras: list[str] = []
    while position < len(pronunciation):
        if pronunciation[position] == "ー":
            moras.append("ー")
            position += 1
            continue
        mora = next(
            (
                candidate
                for candidate in MORA_KEYS
                if pronunciation.startswith(candidate, position)
            ),
            None,
        )
        if mora is None:
            raise ValueError(f"読みはカタカナで指定してください: {pronunciation}")
        position += len(mora)
        moras.append(mora)
    return moras
