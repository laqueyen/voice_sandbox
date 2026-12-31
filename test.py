from pprint import pp

from style_bert_vits2.nlp.english.g2p import g2p as g2p_en
from style_bert_vits2.nlp.english.normalizer import normalize_text as normalize_text_en
from style_bert_vits2.nlp.japanese.g2p_utils import g2kata_tone, kata_tone2phone_tone
from style_bert_vits2.nlp.japanese.normalizer import normalize_text

from model_manager import ModelManager

ModelManager.load_japanese_bert_tokenizer()
ModelManager.load_english_bert_tokenizer()

text = "今日は！世界！"
text = normalize_text(text)
kata_tone_list = g2kata_tone(text)
tones = [t for _, t in kata_tone2phone_tone(kata_tone_list)]
pp(tones)


text = "Hellow, world!"
_, tones, _ = g2p_en(normalize_text_en(text))
pp(tones)

