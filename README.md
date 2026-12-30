# voice_sandbox

日本語テキストを渡して、既定のボイスを生成して再生します。

```bash
uv run dl-jvnv-models.py
uv run main.py
uv run main.py request2.json
```

引数を省略すると`request.json`を使い、JSONファイルを指定するとそちらを使います。
辞書は`dict_data/default.csv`、`dict_data/{project_id}.csv`、リクエスト内の
`dictionary`の順に読み込み、同じ`surface`があれば後から読み込んだ内容を優先します。

CSVの列とリクエスト項目は`surface,reading,pronunciation,accent_type,tone`です。
`reading`は読みとして必須で、ひらがな・カタカナを指定できます。`pronunciation`は
省略可能で、省略時は`reading`を発音にも使います。`accent_type`は省略時に`0`（平板型）
となり、`n`は発音のモーラ数から計算してOpenJTalk用の`accent_type/n`に設定します。
`k`はkモーラ目の後で下がる型で、`0`から`n`の範囲で指定します。

`tone`は任意のモーラ単位のtone配列です。値は`0`（低）または`1`（高）で、
発音のモーラ数と同じ要素数にします。リクエストJSONでは配列で、CSVでは
`"[1, 0, 1]"`のようなJSON配列文字列で指定します。指定した単語では`tone`が
`accent_type`から生成されるtoneより優先され、未指定の単語は辞書アクセントを使います。







