# SETUP: Run once
# %pip install nltk spacy scikit-learn numpy torch transformers fastcoref
# !python -m spacy download en_core_web_sm

import nltk

for pkg in ["punkt_tab", "stopwords", "wordnet", "omw-1.4",
            "averaged_perceptron_tagger_eng"]:
    nltk.download(pkg, quiet=True)


# ============================================================
# 1(a). Word Tokenization, Sentence Tokenization and Stop-word Removal
# ============================================================

from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords

text = "Natural Language Processing is interesting. It helps computers understand human language."

sentences = sent_tokenize(text)
words = word_tokenize(text)
stop_words = set(stopwords.words("english"))
filtered = [w for w in words if w.isalpha() and w.lower() not in stop_words]

print("Sentences:", sentences)
print("Words:", words)
print("After stop-word removal:", filtered)


# ============================================================
# 1(b). Stemming and Lemmatization
# ============================================================

from nltk.stem import PorterStemmer, WordNetLemmatizer

stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

# (word, part of speech): v = verb, n = noun, a = adjective
words = [("playing", "v"), ("studies", "v"), ("running", "v"),
         ("cars", "n"), ("better", "a")]

print(f"{'Word':<12}{'Stem':<12}{'Lemma':<12}")

for word, pos in words:
    print(f"{word:<12}{stemmer.stem(word):<12}{lemmatizer.lemmatize(word, pos):<12}")


# ============================================================
# 2(a). Constituency Parse Tree and Dependency Parse Tree
# ============================================================

# Constituency Parse Tree

import nltk
from nltk import CFG

grammar = CFG.fromstring("""
S -> NP VP
NP -> Det N | Det Adj N
VP -> V NP
Det -> 'the' | 'a'
Adj -> 'little' | 'big'
N -> 'girl' | 'dog'
V -> 'saw'
""")

sentence = "the little girl saw a big dog"
parser = nltk.ChartParser(grammar)

for tree in parser.parse(sentence.split()):
    print(tree)
    tree.pretty_print()


# Dependency Parse Tree

import spacy
from spacy import displacy

nlp = spacy.load("en_core_web_sm")
doc = nlp("The little girl saw a big dog.")

print(f"{'Word':<10}{'Relation':<10}{'Head':<10}")

for token in doc:
    print(f"{token.text:<10}{token.dep_:<10}{token.head.text:<10}")

displacy.render(doc, style="dep", jupyter=True, options={"distance": 90})


# ============================================================
# 2(b). Text Processing and POS Tagging Using NLTK
# ============================================================

from nltk import pos_tag
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

text = "The students are studying natural language processing."

tokens = word_tokenize(text)
stop_words = set(stopwords.words("english"))
filtered = [w for w in tokens if w.isalpha() and w.lower() not in stop_words]

print("Tokens:", tokens)
print("After stop-word removal:", filtered)
print("\nPOS tags:")

for word, tag in pos_tag(tokens):
    print(f"{word:<12}{tag}")


# ============================================================
# 3. Bigram Model Trained on Three Sentences
# ============================================================

from collections import Counter

train = [
    "I love natural language processing",
    "I love machine learning",
    "I enjoy natural language processing"
]

test = "I love natural language processing"

unigrams, bigrams = Counter(), Counter()

for sentence in train:
    tokens = ["<s>"] + sentence.lower().split() + ["</s>"]
    unigrams.update(tokens)
    bigrams.update(zip(tokens, tokens[1:]))

def bigram_prob(w1, w2):
    return bigrams[(w1, w2)] / unigrams[w1] if unigrams[w1] else 0

tokens = ["<s>"] + test.lower().split() + ["</s>"]
probability = 1

for w1, w2 in zip(tokens, tokens[1:]):
    p = bigram_prob(w1, w2)
    probability *= p
    print(f"P({w2} | {w1}) = {bigrams[(w1, w2)]}/{unigrams[w1]} = {p:.4f}")

print("\nTest sentence:", test)
print("Probability:", round(probability, 4))


# ============================================================
# 4. Add-one (Laplace) Smoothing
# ============================================================

from collections import Counter

corpus = ["the cat sat on the mat", "the dog sat on the mat"]

unigrams, bigrams = Counter(), Counter()

for sentence in corpus:
    tokens = sentence.split()
    unigrams.update(tokens)
    bigrams.update(zip(tokens, tokens[1:]))

V = len(unigrams)

def without_smoothing(w1, w2):
    return bigrams[(w1, w2)] / unigrams[w1] if unigrams[w1] else 0

def with_smoothing(w1, w2):
    return (bigrams[(w1, w2)] + 1) / (unigrams[w1] + V)

print("Unigrams:", dict(unigrams))
print("Bigrams:", dict(bigrams))
print("Vocabulary size V =", V)

for w1, w2 in [("a", "dog"), ("the", "dog")]:
    print(f"\nP({w2} | {w1}) without smoothing = {without_smoothing(w1, w2):.4f}")
    print(f"P({w2} | {w1}) with smoothing    = {with_smoothing(w1, w2):.4f}")


# ============================================================
# 5. Good-Turing Smoothing
# ============================================================

from collections import Counter

corpus = "I love natural language processing and I love artificial intelligence"
test = "I love machine learning"

tokens = corpus.lower().split()
bigrams = Counter(zip(tokens, tokens[1:]))
N = sum(bigrams.values())            # total bigrams
Nr = Counter(bigrams.values())       # frequency of frequencies

def good_turing(bigram):
    c = bigrams[bigram]
    if c == 0:
        return Nr[1] / N             # unseen bigram
    if Nr[c + 1]:
        c = (c + 1) * Nr[c + 1] / Nr[c]   # adjusted count c'
    return c / N

print("Total bigrams N =", N)
print("Frequency of frequencies:", dict(Nr))

print("\nCorpus probabilities:")

for bg, count in bigrams.items():
    print(f"{' '.join(bg):<26} count={count}        P={good_turing(bg):.4f}")

print("\nTest sentence:", test)
words = test.lower().split()
probability = 1

for bg in zip(words, words[1:]):
    p = good_turing(bg)
    probability *= p
    print(f"{' '.join(bg):<26} count={bigrams[bg]} P={p:.4f}")

print("Probability of test sentence:", round(probability, 4))


# ============================================================
# 6. Text Classification: Positive or Negative with Classification Report
# ============================================================

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

train_texts = [
    "I love this movie", "This product is excellent", "What a great experience",
    "The food was amazing", "I am very happy with the service", "A wonderful and good film",
    "I hate this movie", "This product is terrible", "What a bad experience",
    "The food was awful", "I am very disappointed with the service", "A boring and poor film"
]

train_labels = ["positive"] * 6 + ["negative"] * 6

test_texts = ["The movie was excellent", "I love the food", "Such a great service",
              "The movie was terrible", "I hate the food", "Such a bad service"]

test_labels = ["positive"] * 3 + ["negative"] * 3

vectorizer = TfidfVectorizer()
X_train = vectorizer.fit_transform(train_texts)
X_test = vectorizer.transform(test_texts)

model = LogisticRegression()
model.fit(X_train, train_labels)
predictions = model.predict(X_test)

for text, label in zip(test_texts, predictions):
    print(f"{text:<28} -> {label}")

print("\nClassification Report:")
print(classification_report(test_labels, predictions))

new_sentence = "The experience was wonderful"
print(new_sentence, "->", model.predict(vectorizer.transform([new_sentence]))[0])


# ============================================================
# 7. Vector Similarity of Four Sentences
# ============================================================

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sentences = [
    "I love natural language processing",
    "I enjoy studying natural language processing",
    "Machine learning helps computers understand language",
    "The weather is very hot today"
]

vectors = TfidfVectorizer(stop_words="english").fit_transform(sentences)
similarity = cosine_similarity(vectors)

print("Similarity matrix:")
print(similarity.round(3))

print("\nPairwise similarity:")

for i in range(len(sentences)):
    for j in range(i + 1, len(sentences)):
        print(f"S{i+1} and S{j+1}: {similarity[i][j]:.3f}")


# ============================================================
# 8. TF-IDF: TF and IDF Scores for "cat"
# ============================================================

import math
import re
from sklearn.feature_extraction.text import TfidfVectorizer

docs = [
    "The cat sat on the mat.",
    "The dog played in the park.",
    "cat and dog are great pets."
]

word = "cat"

tokenized = [re.findall(r"\w+", d.lower()) for d in docs]
df = sum(word in tokens for tokens in tokenized)
idf = math.log(len(docs) / df)

print(f"IDF({word}) = ln({len(docs)}/{df}) = {idf:.4f}\n")

for i, tokens in enumerate(tokenized, 1):
    tf = tokens.count(word) / len(tokens)
    print(f"Doc{i}: TF = {tokens.count(word)}/{len(tokens)} = {tf:.4f}     TF-IDF = {tf * idf:.4f}")

# Vectorization with sklearn
vectorizer = TfidfVectorizer()
matrix = vectorizer.fit_transform(docs).toarray()
col = vectorizer.vocabulary_[word]

print(f"\nsklearn IDF({word}) = {vectorizer.idf_[col]:.4f}")
print("sklearn TF-IDF per document:", matrix[:, col].round(4))


# ============================================================
# 9. Simple Lesk Algorithm (Word Sense Disambiguation)
# ============================================================

from nltk.corpus import wordnet, stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

stemmer = PorterStemmer()
stop_words = set(stopwords.words("english"))

def clean(text):
    return {stemmer.stem(w) for w in word_tokenize(text.lower())
            if w.isalpha() and w not in stop_words}

def simple_lesk(word, sentence):
    context = clean(sentence) - {stemmer.stem(word)}
    print("Context:", sorted(context), "\n")

    best_sense, best_score = None, -1

    for sense in wordnet.synsets(word):
        # signature = definition + examples + synonyms
        text = " ".join([sense.definition()] + sense.examples() + sense.lemma_names())
        signature = clean(text.replace("_", " "))
        overlap = context & signature

        print(f"{sense.name():<34} score={len(overlap)} {sorted(overlap)}")

        if len(overlap) > best_score:
            best_sense, best_score = sense, len(overlap)

    return best_sense, best_score

sentence = "He went to the bank to deposit money"
sense, score = simple_lesk("bank", sentence)

print("\nSentence:", sentence)
print("Best sense:", sense.name())
print("Definition:", sense.definition())
print("Overlap score:", score)


# ============================================================
# 10. Information Retrieval: Indexing, Stop-word Removal, Stemming
# ============================================================

from collections import defaultdict
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

documents = {
    "doc1": "Information Retrieval is a technique to search relevant documents.",
    "doc2": "Retrieval systems use indexing to improve search efficiency.",
    "doc3": "Search engines use natural language processing to understand queries."
}

stemmer = PorterStemmer()
stop_words = set(stopwords.words("english"))

def preprocess(text):
    return [stemmer.stem(w) for w in word_tokenize(text.lower())
            if w.isalpha() and w not in stop_words]

index = defaultdict(set)

for doc_id, text in documents.items():
    for word in preprocess(text):
        index[word].add(doc_id)

print("Inverted Index:")

for word in sorted(index):
    print(f"{word:<12}{sorted(index[word])}")

def search(query):
    words = preprocess(query)
    if not words:
        return []
    return sorted(set.intersection(*(index.get(w, set()) for w in words)))

# For user input, use: queries = [input("Enter query: ")]
queries = ["retrieval", "searching queries", "football"]

for query in queries:
    print("\nQuery:", query)
    results = search(query)

    for doc_id in results:
        print(f" {doc_id}: {documents[doc_id]}")

    if not results:
        print(" No documents found.")


# ============================================================
# 11. Positional Encoding and Final Embeddings
# ============================================================

import numpy as np

def positional_encoding(n, d):
    P = np.zeros((n, d))

    for pos in range(n):
        for i in range(0, d, 2):
            angle = pos / (10000 ** (i / d))
            P[pos, i] = np.sin(angle)

            if i + 1 < d:
                P[pos, i + 1] = np.cos(angle)

    return P

tokens = ["The", "cat", "sleeps"]

embeddings = np.array([
    [0.2, 0.5, 0.1, 0.7],
    [0.3, 0.6, 0.8, 0.1],
    [0.4, 0.9, 0.2, 0.5]
])

PE = positional_encoding(*embeddings.shape)
final = embeddings + PE

for i, token in enumerate(tokens):
    print(f"Token: {token} (position {i})")
    print(" Word embedding      :", embeddings[i])
    print(" Positional encoding:", PE[i].round(4))
    print(" Final embedding     :", final[i].round(4))


# ============================================================
# 12(a). Coreference Resolution with a Pretrained Transformer
# ============================================================

# %pip install fastcoref

from fastcoref import FCoref
from fastcoref.coref_models.modeling_fcoref import FCorefModel

FCorefModel.all_tied_weights_keys = {}  # fix needed for transformers version 5

text = "Alice met Bob after she left the office. He told her the report was ready, and Alice thanked him."

model = FCoref(device="cpu")
result = model.predict(texts=[text])[0]

print("Clusters:")

for cluster in result.get_clusters():
    print(cluster)

# Replace each mention with the main name of its cluster
replacements = []

for spans in result.get_clusters(as_strings=False):
    spans = [span for span in spans if span]
    mentions = [text[s:e] for s, e in spans]

    names = [m for m in mentions if m[0].isupper()
             and m.lower() not in ("he", "she", "it", "they")]

    main = max(names or mentions, key=len)
    replacements += [(s, e, main) for s, e in spans]

resolved = text

for s, e, main in sorted(replacements, reverse=True):
    resolved = resolved[:s] + main + resolved[e:]

print("\nOriginal:", text)
print("Resolved:", resolved)


# ============================================================
# 12(b). Output at Temperature 0.5, 1.0 and 2.0
# Version 1: GPT-2 Text Generation (Internet required initially)
# ============================================================

from transformers import pipeline, set_seed

generator = pipeline("text-generation", model="gpt2")
prompt = "Artificial intelligence will"

for t in [0.5, 1.0, 2.0]:
    set_seed(42)

    output = generator(prompt, max_new_tokens=30, do_sample=True,
                       temperature=t, pad_token_id=50256)

    print(f"\nTemperature = {t}")
    print(output[0]["generated_text"])


# ============================================================
# 12(b). Version 2: Temperature Using NumPy (Offline)
# ============================================================

import numpy as np

words = ["mat", "sofa", "floor", "roof", "moon"]
logits = np.array([4.0, 3.0, 2.0, 1.0, 0.1])  # model scores for the next word
rng = np.random.default_rng(42)

print("Prompt: The cat sat on the ...")

for t in [0.5, 1.0, 2.0]:
    scaled = logits / t
    probs = np.exp(scaled) / np.exp(scaled).sum()  # softmax with temperature
    samples = [str(w) for w in rng.choice(words, size=10, p=probs)]

    print(f"\nTemperature = {t}")
    print("Probabilities:", {w: round(float(p), 3) for w, p in zip(words, probs)})
    print("Sampled words:", samples)
