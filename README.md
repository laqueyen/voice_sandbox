# voice_sandbox

日本語または英語のテキストを辞書とtoneを指定して音声合成します。

```bash
uv run dl-jvnv-models.py
uv run main.py
uv run main.py request2.json
```

request JSONは`project_id`と`text`を含みます。`language`は`JP`または`EN`で、
省略時は`JP`です。

辞書ファイルは`dict_data/common.jp.csv`、`dict_data/common.en.csv`と、
`dict_data/{project_id}.jp.csv`、`dict_data/{project_id}.en.csv`です。
共通辞書にプロジェクト辞書を重ね、リクエスト辞書があればさらに重ねます。
同じ`surface`は後の辞書項目で置き換えます。リクエスト辞書から作るtone generatorは
共有キャッシュには入りません。

日本語CSVの列は`surface,reading,pronunciation,tone,priority`です。
`reading`は省略でき、省略時はStyle-Bert-VITS2が選んだ読みを維持します。
`pronunciation`を指定する場合は`reading`も指定してください。`tone`は任意の
モーラtone配列（0/1）をJSON配列文字列で指定します。readingを省略したtone-only項目は、
G2Pが選んだ読みのモーラ数に合うtoneを指定します。`priority`は既定値5です。
英語CSVの列は`surface,pronunciation,tone`です。`pronunciation`は`phonemes`と
`stress`を持つJSONオブジェクト、`tone`は任意の音素tone配列（0〜3）です。

`VoiceGenerator(model_dir, dictionary_dir, device="cpu")`が`ModelManager`と
`DictionaryManager`を保持します。`generate(model_identifier, project_id, language, text,
request_entries)`でモデルと辞書を取得し、tone生成から推論までを実行して
サンプルレートと音声波形を返します。共通・プロジェクト辞書は`DictionaryManager`が管理し、
モデルやBERTのダウンロードは明示的に実行します。

