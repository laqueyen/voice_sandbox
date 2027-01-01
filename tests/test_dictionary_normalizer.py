import unittest

from dictionary_normalizer import DictionaryNormalizer


class DictionaryNormalizerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.normalizer = DictionaryNormalizer()

    def test_normalizes_japanese_reading_and_validates_tone_length(self) -> None:
        normalized = self.normalizer.normalize_entries(
            "JP",
            [{"surface": "語", "reading": "ご", "tone": [1]}],
        )

        self.assertEqual(
            normalized["語"],
            {
                "surface": "語",
                "reading": "ゴ",
                "pronunciation": "ゴ",
                "tone": [1],
                "priority": 5,
            },
        )
        with self.assertRaisesRegex(ValueError, "1要素"):
            self.normalizer.normalize_entries(
                "JP",
                [{"surface": "語", "reading": "ご", "tone": [1, 0]}],
            )

    def test_normalizes_surface_keyed_mapping(self) -> None:
        normalized = self.normalizer.normalize_entries(
            "JP",
            {"語": {"reading": "ご"}},
        )

        self.assertEqual(normalized["語"]["reading"], "ゴ")

    def test_rejects_unknown_japanese_fields(self) -> None:
        with self.assertRaisesRegex(ValueError, "不明な項目"):
            self.normalizer.normalize_entries(
                "JP",
                [{"surface": "語", "reading": "ご", "accent_type": 1}],
            )

    def test_rejects_english_stress_outside_supported_range(self) -> None:
        with self.assertRaisesRegex(ValueError, "pronunciationが不正"):
            self.normalizer.normalize_entries(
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


if __name__ == "__main__":
    unittest.main()
