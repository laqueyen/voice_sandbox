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
`reading`は必須、`pronunciation`は省略時に`reading`を使います。`tone`は任意の
モーラtone配列（0/1）をJSON配列文字列で指定します。`priority`は既定値5です。
英語CSVの列は`surface,pronunciation,tone`です。`pronunciation`は`phonemes`と
`stress`を持つJSONオブジェクト、`tone`は任意の音素tone配列（0〜3）です。

`DictionaryManager`は共通・プロジェクト辞書を合成して`ToneGenerator`をキャッシュします。
`update_common()`と`update_project()`は辞書ファイルを置き換え、該当する生成器を再ビルドします。
日本語のユーザー辞書は`pyopenjtalk.mecab_dict_index`でコンパイルし、
Style-Bert-VITS2のG2Pをtone生成に使います。合成時は`ToneGenerator.activate()`の中で
`generate()`と`TTSModel.infer()`を実行し、両方に同じ辞書を適用します。

モデルは`ModelManager(model_dir, device="cpu", max_cache_size=1)`で管理します。
`list_models()`で一覧を取得し、`load_model()`にはモデル名またはモデルファイルを指定します。
`reload()`はモデル一覧を再取得し、キャッシュを空にします。
モデルやBERT tokenizerのダウンロードは明示的に実行します。

