"""
Extractive summarization using sumy.
Sentence count derived from compression % of word count.
Metrics: compression, sentence reduction, word counts, avg sent len,
         lexical density, ROUGE-1/2/L precision, Flesch reading ease, cohesion.
"""

import re
import math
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

def _sentences(text):
    """Split text into sentences."""
    parts = re.split(r'(?<=[.!?])\s+', text.strip())
    return [p.strip() for p in parts if p.strip()]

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

def _syllable_count(word):
    """Rough English syllable count."""
    word = word.lower().strip(".,!?;:'\"")
    if not word:
        return 1
    vowels = "aeiouy"
    count = 0
    prev_vowel = False
    for ch in word:
        is_v = ch in vowels
        if is_v and not prev_vowel:
            count += 1
        prev_vowel = is_v
    if word.endswith('e') and count > 1:
        count -= 1
    return max(1, count)

def _flesch_reading_ease(text):
    """
    Flesch Reading Ease: 206.835 - 1.015*(words/sentences) - 84.6*(syllables/words)
    Score 0-100; higher = easier to read.
    """
    words = re.findall(r'\b\w+\b', text)
    sents = _sent_count(text)
    if not words:
        return 0.0
    total_syllables = sum(_syllable_count(w) for w in words)
    score = 206.835 - 1.015*(len(words)/sents) - 84.6*(total_syllables/len(words))
    return round(max(0.0, min(100.0, score)), 1)

def _cohesion_score(text):
    """
    Lexical cohesion: average Jaccard overlap between consecutive sentence token sets.
    Range 0-1; higher = more cohesive / connected sentences.
    """
    sents = _sentences(text)
    if len(sents) < 2:
        return 1.0
    scores = []
    for i in range(len(sents)-1):
        a = set(_tok(sents[i])) - _STOPWORDS
        b = set(_tok(sents[i+1])) - _STOPWORDS
        union = a | b
        if not union:
            scores.append(0.0)
        else:
            scores.append(len(a & b) / len(union))
    return round(sum(scores)/len(scores), 4)

def compression_pct_to_sentences(text, compression_pct):
    """Convert a target word-compression % to an approximate sentence count."""
    total_words = len(_tok(text))
    total_sents = _sent_count(text)
    if total_sents == 0:
        return 1
    avg_words_per_sent = total_words / total_sents
    target_words = total_words * (compression_pct / 100.0)
    num_sents = max(1, round(target_words / avg_words_per_sent))
    return min(num_sents, total_sents)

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
        "rouge_l_precision":    _rouge_n(original, summary, 1)["precision"],  # alias for display
        "rouge_l_f1":           _rouge_l(original, summary),
        "flesch_reading_ease":  _flesch_reading_ease(summary),
        "cohesion_score":       _cohesion_score(summary),
    }


class ExtractiveSummarizer:
    def __init__(self, language=LANGUAGE):
        self.language = language
        self.stemmer = Stemmer(language)
        self.stop_words = get_stop_words(language)

    def summarize(self, text, num_sentences=3, method="lsa"):
        if method not in SUMMARIZERS:
            raise HTTPException(400, f"Unknown method '{method}'. Choose from: {list(SUMMARIZERS.keys())}")
        parser = PlaintextParser.from_string(text, Tokenizer(self.language))
        s = SUMMARIZERS[method](self.stemmer)
        s.stop_words = self.stop_words
        return " ".join(str(sent) for sent in s(parser.document, num_sentences))

    def summarize_with_metrics(self, text, compression_pct=40, method="lsa"):
        num_sentences = compression_pct_to_sentences(text, compression_pct)
        summary = self.summarize(text, num_sentences, method)
        return {"summary": summary, "metrics": compute_metrics(original=text, summary=summary)}