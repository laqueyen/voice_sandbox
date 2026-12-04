import os
import sys

### 環境 #########################################################
MODEL_DIR = "model_assets/"
DEVICE = "cpu"
APP_ROOT = os.path.dirname(__file__)
LIB_DIR = os.path.join(APP_ROOT, "Style_Bert_VITS2")
OUTPUT_DIR=os.path.join(APP_ROOT, "results")
MODEL_FILES = {
    "jvnv-M1-jp": "model_assets/jvnv-M1-jp/jvnv-M1-jp_e158_s14000.safetensors",
    "jvnv-M2-jp": "model_assets/jvnv-M2-jp/jvnv-M2-jp_e159_s17000.safetensors",
    "jvnv-F1-jp": "model_assets/jvnv-F1-jp/jvnv-F1-jp_e160_s14000.safetensors",
    "jvnv-F2-jp": "model_assets/jvnv-F2-jp/jvnv-F2_e166_s20000.safetensors",
    "kina_f": "model_assets/kina_f/kina_f_e100_s900.safetensors",
    "kato_v4": "model_assets/kato_v4/kato_v4_e8_s1000.safetensors",
    "usami_v3": "model_assets/usami_v3/usami_v3_e9_s1000.safetensors",
    "motoi_v4": "model_assets/motoi_v4/motoi_v4_e106_s14000.safetensors",
    "kato_v4": "model_assets/kato_v4/kato_v4_e37_s5000.safetensors",
}
##################################################################

os.chdir(LIB_DIR)
sys.path.append(LIB_DIR)

import csv
from pathlib import Path
from typing import Optional
from scipy.io import wavfile
from pydantic import BaseModel
from style_bert_vits2.constants import (
    DEFAULT_ASSIST_TEXT_WEIGHT,
    DEFAULT_NOISE,
    DEFAULT_NOISEW,
    DEFAULT_SDP_RATIO,
    DEFAULT_STYLE,
    DEFAULT_STYLE_WEIGHT,
    Languages,
)
from style_bert_vits2.tts_model import TTSModelHolder
from style_bert_vits2.nlp.japanese.g2p_utils import g2kata_tone, kata_tone2phone_tone
from style_bert_vits2.nlp.japanese.normalizer import normalize_text
from style_bert_vits2.nlp.english.g2p import g2p as g2p_en
from style_bert_vits2.nlp.english.normalizer import normalize_text as normalize_text_en

model_holder = TTSModelHolder(Path(MODEL_DIR), DEVICE)
if len(model_holder.model_names) == 0:
    exit(f"[ERROR] Models not found in {MODEL_DIR}.", 1)
# end if

class SynthesisRequest(BaseModel):
    model: str
    speaker: Optional[str] = None
    modelFile: str
    text: str
    style: str = DEFAULT_STYLE
    styleWeight: float = DEFAULT_STYLE_WEIGHT
    assistText: str = ""
    assistTextWeight: float = DEFAULT_ASSIST_TEXT_WEIGHT
    speed: float = 1.0
    sdpRatio: float = DEFAULT_SDP_RATIO
    noise: float = DEFAULT_NOISE
    noisew: float = DEFAULT_NOISEW
    pitchScale: float = 1.0
    intonationScale: float = 1.0
    silenceAfter: float = 0.5
    language: Languages = Languages.JP
# end class

def main():
    if len(sys.argv) == 1:
        exit(f"ダイアログのCSVファイルを第１引数に指定してください", 1)
    # end if

    if len(sys.argv) > 2:
        print(f"引数が多すぎます。最初の1つ以外は無視されます。")
    # end if

    file = sys.argv[1]

    if not file.endswith(".csv"):
        exit(f"指定したファイルの拡張子が.csvではありません。ファイルを確認してください。", 1)
    # end if

    file = os.path.abspath(os.path.join(APP_ROOT, file))

    if not os.path.exists(file):
        exit(f"指定したファイル({file})が存在しません。ファイルを確認してください。", 1)
    # end if

    print(f"CSVファイルを読み込みます: {file}")

    with open(file, "r", encoding="cp932", newline="") as f:
        reader = csv.reader(f)
        rows = [row for row in reader]

        if len(rows) == 0 or len(rows[0]) == 0:
            return
        # end if

        if rows[0][0] == "出力ファイル名":
            rows = rows[1:]
        # end if

        for row in rows:
            row = [None if col == "" else col for col in row]
            filename, model, speaker, text, lang, style, style_weight, speed, sdp_ratio, noise, noisew, pitch_scale, intonation_scale, silence_after = row

            if filename is None:
                exit(f"ダイアログのCSVファイルの出力ファイル名は必須です", 1)
            # end if

            if model is None:
                exit(f"ダイアログのCSVファイルの話者（モデル）は必須です", 1)
            # end if

            if speaker is None:
                speaker = model
            # end if

            if text is None:
                exit(f"ダイアログのCSVファイルのテキストは必須です", 1)
            # end if

            if lang is None:
                lang = Languages.JP
            elif lang not in [Languages.JP, Languages.EN, Languages.ZH]:
                exit(f"ダイアログのCSVファイルに不明な言語が設定されています: {lang}", 1)
            # end if

            model_file = MODEL_FILES[model]
            if model_file is None:
                exit(f"ダイアログのCSVファイルに正しくないモデルが指定されています: {model}", 1)
            # end if

            request = SynthesisRequest(
                model=model,
                speaker=speaker,
                modelFile=model_file,
                text=text,
                style=style or DEFAULT_STYLE,
                styleWeight=style_weight or DEFAULT_STYLE_WEIGHT,
                speed=speed or 1.0,
                sdpRatio=sdp_ratio or DEFAULT_SDP_RATIO,
                noise=noise or DEFAULT_NOISE,
                noisew=noisew or DEFAULT_NOISEW,
                pitchScale=pitch_scale or 1.0,
                intonationScale=intonation_scale or 1.0,
                silenceAfter=silence_after or 0.5,
                language=lang
            )

            generate(filename, request)
        # end for
    # end with
# end def

def get_tone(text: str, lang: Languages):
    if lang == Languages.JP:
        try:
            # 最初に正規化しないと整合性がとれない
            text = normalize_text(text)
            kata_tone_list = g2kata_tone(text)
        except Exception as e:
            exit(f"[ERROR] Failed to convert {text} to katakana and tone, {e}", 1)
        # end try
        return [t for _, t in kata_tone2phone_tone(kata_tone_list)]
    elif lang == Languages.EN:
        _, tones, _ = g2p_en(normalize_text_en(text))
        return tones
    # end if
# end def

def generate(filename, request: SynthesisRequest):
    try:
        model = model_holder.get_model(
            model_name=request.model, model_path_str=request.modelFile
        )
    except Exception as e:
        exit(f"[ERROR] Failed to load model {request.model} from {request.modelFile}, {e}", 1)
    # end try

    tone = get_tone(request.text, request.language)

    try:
        sid = 0 if request.speaker is None else model.spk2id[request.speaker]
    except KeyError:
        exit(f"[ ERROR] Speaker {request.speaker} not found in {model.spk2id}", 1)
    # end try

    sr, audio = model.infer(
        text=request.text,
        language=request.language,
        sdp_ratio=request.sdpRatio,
        noise=request.noise,
        noise_w=request.noisew,
        length=1 / request.speed,
        given_tone=tone,
        style=request.style,
        style_weight=request.styleWeight,
        assist_text=request.assistText,
        assist_text_weight=request.assistTextWeight,
        use_assist_text=bool(request.assistText),
        line_split=False,
        pitch_scale=request.pitchScale,
        intonation_scale=request.intonationScale,
        speaker_id=sid,
    )

    wavfile.write(os.path.join(OUTPUT_DIR, f"{filename}.wav"), sr, audio)
# end def

def exit(msg, code=0):
    print(msg)
    sys.exit(code)
# end def

if __name__ == "__main__":
    main()
