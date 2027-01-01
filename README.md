# voice_sandbox

日本語テキストを渡して、既定のボイスを生成して再生します。

```bash
uv run dl-jvnv-models.py
uv run main.py
uv run main.py request2.json
```

引数を省略すると`request.json`を使い、JSONファイルを指定するとそちらを使います。
辞書は`DictionaryManager`で管理します。日本語辞書は`dict_data/default.jp.csv`と
`dict_data/{project_id}.jp.csv`、英語辞書は`dict_data/default.en.csv`と
`dict_data/{project_id}.en.csv`に保存します。リクエスト内の`dictionary`は
プロジェクト辞書に一時合成され、同じ`surface`があれば後の項目で置き換えます。
`DictionaryManager`の`get_project_dictionary()`はデフォルトを含む合成済み辞書を返します。
プロジェクト固有辞書の取得・全体置換には`get_project_layer()`と
`update_project_dictionary()`を使います。共通辞書は`get_default_dictionary()`と
`update_default_dictionary()`で扱います。
`create_request_dictionary()`はリクエスト限りの合成辞書を返し、共有キャッシュを変更しません。
音素・tone生成には`get_tonegenerator(project_id, language[, request_entries])`を使い、
返された生成器の`generate(text)`が音素列とtone列を返します。生成器キャッシュは
`cache_count`で制限でき、更新後は該当する生成器が破棄され次回取得時に再構築されます。

モデルは`ModelManager(model_dir, device="cpu", max_cache_size=1)`で管理します。
`list_models()`で一覧を取得し、`load_model()`にはモデル名またはモデルファイルを指定します。
キャッシュ上限を超えるとアクセス頻度の低いモデルを解放し、同頻度の場合は古いアクセスから退避します。
`reload()`はモデル一覧を再取得し、キャッシュを空にします。CLI/APIでは起動中にこのインスタンスを1つ保持します。
`ModelManager.download_jvnv_models(model_dir)`でJVNVモデルをインスタンス化せずにダウンロードできます。
`load_japanese_bert()`と`load_english_bert()`は対応するBERTモデルとトークナイザーをロードし、`load_japanese_bert_tokenizer()`と`load_english_bert_tokenizer()`はトークナイザーのみロードします。
BERTはロード時にStyle-Bert-VITS2がHugging Face Hubから取得し、Hubのキャッシュを利用します。JVNVモデルを既存の`ModelManager`で使う場合は、ダウンロード後に`reload()`を呼び出してください。

日本語辞書項目は`surface,reading,pronunciation,tone,priority`で、`reading`は必須、
`pronunciation`は省略時に`reading`を使い、`priority`は既定値5です。`tone`は任意の
モーラ単位の配列で、値は0または1、要素数は発音のモーラ数と一致させます。
英語辞書項目は`surface`と任意の`pronunciation`（`phonemes`と`stress`を持つオブジェクト）、
任意の音素単位`tone`（値は0から3）です。CSVでは`pronunciation`と`tone`をJSON文字列で保存します。
`stress`は音素ごとの0から2の整数です。







