import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from style_bert_vits2.constants import Languages

from main import load_request


class LoadRequestTests(unittest.TestCase):
    def test_language_defaults_to_japanese_and_accepts_english(self) -> None:
        with TemporaryDirectory() as temp_dir:
            request_path = Path(temp_dir) / "request.json"
            request_path.write_text(
                json.dumps({"project_id": "project-a", "text": "hello"}),
                encoding="utf-8",
            )

            self.assertEqual(load_request(request_path)[1], Languages.JP)

            request_path.write_text(
                json.dumps(
                    {
                        "project_id": "project-a",
                        "text": "hello",
                        "language": "en",
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(load_request(request_path)[1], Languages.EN)


if __name__ == "__main__":
    unittest.main()
