import spacy
from spacy_russian_tokenizer import RussianTokenizer, MERGE_PATTERNS

# text = "Не ветер, а какой-то ураган!"
# nlp = spacy.load("ru_core_news_sm")
# russian_tokenizer = RussianTokenizer(nlp, MERGE_PATTERNS)
# nlp.add_pipe("russian_tokenizer",  config={"merge_patterns": MERGE_PATTERNS})
# doc = nlp(text)
# print([token.text for token in doc])

class SpacyRussianTokenizer:

    def signature(self):
        return 'spacy_russian_tokenizer'

    def __init__(self):
        self.nlp = spacy.load("ru_core_news_sm")
        self.russian_tokenizer = RussianTokenizer(self.nlp, MERGE_PATTERNS)
        self.nlp.add_pipe("russian_tokenizer",  config={"merge_patterns": MERGE_PATTERNS})

    def __call__(self, text):
        doc = self.nlp(text)
        return " ".join([token.text for token in doc])
