import unittest
from unittest.mock import patch

import style_bert_vits2.nlp.english.g2p as english_g2p
from style_bert_vits2.constants import Languages

from tone_generator import ToneGenerator


class ToneGeneratorTests(unittest.TestCase):
    def test_tone_only_japanese_entry_keeps_g2p_reading(self) -> None:
        generator = ToneGenerator(
            Languages.JP,
            {"今日は": {"surface": "今日は", "tone": [0, 1, 0]}},
        )

        with (
            patch(
                "tone_generator.japanese_g2p.g2p",
                return_value=(
                    ["_", "k", "y", "o", "w", "a", "_"],
                    [0] * 7,
                    [1, 3, 2, 1],
                ),
            ),
            patch(
                "tone_generator.japanese_g2p.text_to_sep_kata",
                return_value=(["今日", "は"], ["キョー", "ワ"]),
            ) as text_to_sep_kata,
            patch(
                "tone_generator.bert_models.load_tokenizer",
                return_value=unittest.mock.Mock(
                    tokenize=lambda _word: ["token"]
                ),
            ),
            patch(
                "tone_generator._mora_tones_to_phone_tones",
                return_value=[1, 0, 1, 1, 0],
            ) as convert_tones,
            patch("tone_generator.pyopenjtalk.mecab_dict_index") as compile_dict,
        ):
            result = generator.generate("今日は")

        self.assertEqual(result, [0, 1, 0, 1, 1, 0, 0])
        self.assertEqual(text_to_sep_kata.call_count, 2)
        self.assertEqual(
            convert_tones.call_args.args[0],
            "キョーワ",
        )
        compile_dict.assert_not_called()

    def test_japanese_user_dictionary_is_compiled_and_used(self) -> None:
        generator = ToneGenerator(
            Languages.JP,
            {
                "ほげぴよぷに": {
                    "surface": "ほげぴよぷに",
                    "reading": "ほげぴよぷに",
                }
            },
        )

        with generator.activate():
            result = "".join(
                token["read"]
                for token in generator._openjtalk.run_frontend("ほげぴよぷに")
            )

        self.assertEqual(result, "ホゲピヨプニ")

    def test_japanese_dictionary_tone_overrides_g2p_tone(self) -> None:
        generator = ToneGenerator(
            Languages.JP,
            {
                "単語": {
                    "surface": "単語",
                    "reading": "たんご",
                    "tone": [0, 1],
                }
            },
        )
        with (
            patch(
                "tone_generator.japanese_g2p.g2p",
                return_value=(["_", "t", "_"], [0, 0, 0], [1, 1, 1]),
            ),
            patch(
                "tone_generator.japanese_g2p.text_to_sep_kata",
                return_value=(["単語"], ["タンゴ"]),
            ),
            patch(
                "tone_generator.bert_models.load_tokenizer",
                return_value=unittest.mock.Mock(
                    tokenize=lambda _word: ["単語"]
                ),
            ),
            patch(
                "tone_generator._mora_tones_to_phone_tones",
                return_value=[1],
            ),
        ):
            self.assertEqual(generator.generate("単語"), [0, 1, 0])

    def test_english_dictionary_tone_and_pronunciation_are_scoped(self) -> None:
        key = "VOICE_SANDBOX_TEST"
        original = english_g2p.eng_dict.get(key)
        generator = ToneGenerator(
            Languages.EN,
            {
                key: {
                    "surface": key,
                    "pronunciation": {
                        "phonemes": ["V"],
                        "stress": [1],
                    },
                    "tone": [2],
                }
            },
        )

        def fake_g2p(_text: str) -> tuple[list[str], list[int], list[int]]:
            self.assertEqual(english_g2p.eng_dict[key], [["V1"]])
            return ["_", "v", "_"], [0, 3, 0], [1, 1, 1]

        try:
            with (
                patch("tone_generator.english_g2p.g2p", side_effect=fake_g2p),
                patch.object(
                    english_g2p,
                    "__text_to_words",
                    return_value=[[key]],
                ),
            ):
                self.assertEqual(generator.generate(key), [0, 2, 0])
            self.assertEqual(english_g2p.eng_dict.get(key), original)
        finally:
            if original is None:
                english_g2p.eng_dict.pop(key, None)


if __name__ == "__main__":
    unittest.main()
