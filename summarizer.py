"""
Extractive summarization using sumy.
Compression level: low=20%, medium=40%, high=60%
Metrics: compression, sentence reduction, word counts, avg sent len,
         lexical density, ROUGE-1/2/L precision scores.
"""

import re
from collections import Counter
from fastapi import HTTPException

from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lsa import LsaSummarizer
from sumy.summarizers.lex_rank import LexRankSummarizer
from sumy.summarizers.luhn import LuhnSummarizer
from sumy.nlp.stemmers import Stemmer
from sumy.utils import get_stop_words

LANGUAGE = "english"
SUMMARIZERS = {
    "lsa": LsaSummarizer,
    "lexrank": LexRankSummarizer,
    "luhn": LuhnSummarizer,
}
COMPRESSION_MAP = {"low": 20, "medium": 40, "high": 60}

_STOPWORDS = {
    "the","a","an","is","are","was","were","be","been","being","have","has","had",
    "do","does","did","will","would","could","should","may","might","shall","can",
    "to","of","in","for","on","with","at","by","from","as","into","through","during",
    "before","after","above","below","and","but","or","nor","not","so","yet","both",
    "either","neither","each","few","more","most","other","some","such","than","too",
    "very","just","that","this","these","those","it","its","i","he","she","they","we",
    "you","me","him","her","them","us","my","his","her","their","our","your",
}

def _tok(text):
    return re.findall(r'\b[a-z]+\b', text.lower())

def _ngrams(tokens, n):
    return [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]

def _rouge_n(ref, hyp, n):
    r, h = Counter(_ngrams(_tok(ref), n)), Counter(_ngrams(_tok(hyp), n))
    overlap = sum(min(r[g], h[g]) for g in h)
    prec = overlap / max(sum(h.values()), 1)
    rec  = overlap / max(sum(r.values()), 1)
    f1   = 2*prec*rec/(prec+rec) if (prec+rec) > 0 else 0.0
    return {k: round(v, 4) for k, v in [("precision", prec), ("recall", rec), ("f1", f1)]}

def _rouge_l(ref, hyp):
    rt, ht = _tok(ref), _tok(hyp)
    m, n = len(rt), len(ht)
    if not m or not n:
        return 0.0
    dp = [[0]*(n+1) for _ in range(2)]
    for i in range(1, m+1):
        for j in range(1, n+1):
            dp[i%2][j] = dp[(i-1)%2][j-1]+1 if rt[i-1]==ht[j-1] else max(dp[(i-1)%2][j], dp[i%2][j-1])
    lcs = dp[m%2][n]
    p, r = lcs/n, lcs/m
    return round(2*p*r/(p+r) if (p+r) > 0 else 0.0, 4)

def _sent_count(text):
    return max(1, len(re.findall(r'[.!?]+', text)))

def _pct_to_sentences(text, pct):
    words = len(_tok(text))
    sents = _sent_count(text)
    avg = words / sents
    return max(1, min(sents, round((words * pct / 100) / avg)))

def compute_metrics(original, summary):
    ow, sw = _tok(original), _tok(summary)
    os_, ss_ = _sent_count(original), _sent_count(summary)
    comp = len(sw) / max(len(ow), 1)
    content = [w for w in sw if w not in _STOPWORDS]
    r1 = _rouge_n(original, summary, 1)
    r2 = _rouge_n(original, summary, 2)
    return {
        "compression_percent":  round(comp * 100, 1),
        "sentence_reduction":   round((1 - ss_/max(os_,1))*100, 1),
        "word_count_original":  len(ow),
        "word_count_summary":   len(sw),
        "avg_sentence_length":  round(len(sw)/max(ss_,1), 1),
        "lexical_density":      round(len(set(content))/max(len(sw),1)*100, 1),
        "rouge_1_precision":    r1["precision"],
        "rouge_2_precision":    r2["precision"],
        "rouge_l_f1":           _rouge_l(original, summary),
    }


class ExtractiveSummarizer:
    def __init__(self, language=LANGUAGE):
        self.language = language
        self.stemmer = Stemmer(language)
        self.stop_words = get_stop_words(language)

    def summarize(self, text, num_sentences=3, method="lsa"):
        if method not in SUMMARIZERS:
            raise HTTPException(400, f"Unknown method '{method}'.")
        parser = PlaintextParser.from_string(text, Tokenizer(self.language))
        s = SUMMARIZERS[method](self.stemmer)
        s.stop_words = self.stop_words
        return " ".join(str(sent) for sent in s(parser.document, num_sentences))

    def summarize_with_metrics(self, text, compression="medium", method="lsa"):
        pct = COMPRESSION_MAP.get(compression, 40)
        num_sentences = _pct_to_sentences(text, pct)
        summary = self.summarize(text, num_sentences, method)
        return {"summary": summary, "metrics": compute_metrics(original=text, summary=summary)}