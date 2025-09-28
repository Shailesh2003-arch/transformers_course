'''

This file will hold the knowledge about pipeline() API of transformers library - by Hugging Face.
Its one of the high-level API of transformers library, which under the hood process your raw text into machine understandable vectors or math format, as well as outputs the human understandable response.


How it works internally

☑️ Task detection: Tum specify karte ho "sentiment-analysis", "text-generation", "translation", etc.

☑️ Model loading: Agar tum model specify nahi karte ho, toh Hugging Face ek default model load kar deta hai jo us task ke liye best-known hai.
Example: "sentiment-analysis" → "distilbert-base-uncased-finetuned-sst-2-english".

☑️ Tokenizer + Model Binding: Pipeline internally tokenizer aur model ko bind karke ek ready-to-use object bana deta hai.

☑️ Preprocessing + Inference + Postprocessing: Input text → tokens → model prediction → readable output (jaise "POSITIVE" ya generated text).



⚡ Different Pipelines Available

1) sentiment-analysis
2) text-generation
3) summarization
4) translation
5) question-answering
6) ner (named entity recognition)
7) fill-mask (masked language modeling)
8) text-to-imag (agar tum diffusers se jod do)
9) automatic-speech-recognition (speech → text)
10) image-classification (vision tasks bhi)



pipeline() → setup + ready-to-use object (pipeline object)

pipeline_object(input) → model run, output return.

'''
from transformers import pipeline


# Here we're performing sentiment analysis, that is if the provided sentence sound positive or Negative.

# sentiment = pipeline("sentiment-analysis")
# print(sentiment(["I hate meetings", "I love Samosa!"]))


# Here we're performing text-generation.

# text_gen = pipeline("text-generation",model="gpt2")
# print(text_gen("Once Upon a time there lived cruel king",max_length=10, truncation=True))