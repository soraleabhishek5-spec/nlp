NLP SEE Part B: Programs 1 to 12
Run the setup cell once, then any question on its own.
# SETUP: run once
# %pip install nltk spacy scikit-learn numpy torch transformers fastcoref
# !python -m spacy download en_core_web_sm
import nltk
for pkg in ["punkt_tab", "stopwords", "wordnet", "omw-1.4", 
"averaged_perceptron_tagger_eng"]:
nltk.download(pkg, quiet=True)
1(a) Word tokenization, sentence tokenization and stop-word removal
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
text = "Natural Language Processing is interesting. It helps computers understand human 
language."
sentences = sent_tokenize(text)
words = word_tokenize(text)
stop_words = set(stopwords.words("english"))
filtered = [w for w in words if w.isalpha() and w.lower() not in stop_words]
print("Sentences:", sentences)
print("Words:", words)
print("After stop-word removal:", filtered)
Output
Sentences: ['Natural Language Processing is interesting.', 'It helps computers 
understand human language.']
Words: ['Natural', 'Language', 'Processing', 'is', 'interesting', '.', 'It', 'helps', 
'computers', 'understand', 'human', 'language', '.']
After stop-word removal: ['Natural', 'Language', 'Processing', 'interesting', 'helps', 
'computers', 'understand', 'human', 'language']
Key points: sent_tokenize splits text into sentences and word_tokenize into words and
punctuation. isalpha() drops punctuation. Stop words are common words (is, it, the) that carry little
meaning.
1(b) Stemming and lemmatization
from nltk.stem import PorterStemmer, WordNetLemmatizer
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()
# (word, part of speech): v = verb, n = noun, a = adjective
words = [("playing", "v"), ("studies", "v"), ("running", "v"), ("cars", "n"), ("better", 
"a")]
print(f"{'Word':<12}{'Stem':<12}{'Lemma':<12}")
for word, pos in words:
print(f"{word:<12}{stemmer.stem(word):<12}{lemmatizer.lemmatize(word, pos):<12}")
Output
Word        Stem        Lemma       
Output
playing     play        play        
studies     studi       study       
running     run         run         
cars        car         car         
better      better      good        
Key points: Stemming cuts endings by rule, so the result may not be a real word (studies → studi).
Lemmatization returns the dictionary form (studies → study). NLTK treats every word as a noun unless
you pass the POS.
2(a) Constituency parse tree and dependency parse tree
# Constituency parse tree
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
Output
(S
(NP (Det the) (Adj little) (N girl))
(VP (V saw) (NP (Det a) (Adj big) (N dog))))
S                 
__________|_______           
|                  VP        
|           _______|___       
NP         |           NP    
____|_____     |    _______|___   
Det  Adj    N    V  Det     Adj  N 
|    |     |    |   |       |   |  
the little girl saw  a      big dog
# Dependency parse tree
import spacy
from spacy import displacy
nlp = spacy.load("en_core_web_sm")
doc = nlp("The little girl saw a big dog.")
print(f"{'Word':<10}{'Relation':<10}{'Head':<10}")
for token in doc:
print(f"{token.text:<10}{token.dep_:<10}{token.head.text:<10}")
displacy.render(doc, style="dep", jupyter=True, options={"distance": 90})
Output
Word      Relation  Head      
The       det       girl      
little    amod      girl      
girl      nsubj     saw       
saw       ROOT      saw       
a         det       dog       
big       amod      dog       
dog       dobj      saw       
.         punct     saw       
j
d
b
t
o
e
d
u
d
j
o
b
t
o
d
e
d
m
The 
little 
girl 
saw 
s
a 
big 
dog. 
m
DET
ADJ
NOUN
VERB
a
DET
n
ADJ
NOUN
Key points: A constituency tree groups words into phrases (NP, VP) using a grammar. A dependency
tree links each word to its head word (nsubj, dobj, det). If you change the constituency sentence, add
its words to the grammar.
a
2(b) Text processing and POS tagging using NLTK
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
Output
Tokens: ['The', 'students', 'are', 'studying', 'natural', 'language', 'processing', '.']
After stop-word removal: ['students', 'studying', 'natural', 'language', 'processing']
POS tags:
The         DT
students    NNS
are         VBP
studying    VBG
natural     JJ
language    NN
processing  NN
.           .
Key points: Tag the full sentence, not the filtered list, because the tagger uses neighbouring words.
DT = determiner, NN/NNS = singular/plural noun, VBP = present verb, VBG = -ing verb, JJ = adjective.
3. Bigram model trained on three sentences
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
Output
P(i | <s>) = 3/3 = 1.0000
P(love | i) = 2/3 = 0.6667
P(natural | love) = 1/2 = 0.5000
P(language | natural) = 2/2 = 1.0000
P(processing | language) = 2/2 = 1.0000
P(</s> | processing) = 2/2 = 1.0000
Test sentence: I love natural language processing
Probability: 0.3333
Formula: P(w2 | w1) = count(w1 w2) / count(w1). The sentence probability is the product of its bigram
probabilities. <s> and </s> mark the start and end of a sentence.
4. Add-one (Laplace) smoothing: P("a dog")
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
Output
Unigrams: {'the': 4, 'cat': 1, 'sat': 2, 'on': 2, 'mat': 2, 'dog': 1}
Bigrams: {('the', 'cat'): 1, ('cat', 'sat'): 1, ('sat', 'on'): 2, ('on', 'the'): 2, 
('the', 'mat'): 2, ('the', 'dog'): 1, ('dog', 'sat'): 1}
Vocabulary size V = 6
P(dog | a) without smoothing = 0.0000
P(dog | a) with smoothing    = 0.1667
P(dog | the) without smoothing = 0.2500
P(dog | the) with smoothing    = 0.2000
Formula: P(w2 | w1) = (count(w1 w2) + 1) / (count(w1) + V).
For "a dog": "a" is not in the corpus, so the unsmoothed value is 0/0, taken as 0. With smoothing it is
(0 + 1) / (0 + 6) = 0.1667. "the dog" is shown only for comparison.
5. Good-Turing
from collections import Counter
corpus = "I love natural language processing and I love artificial intelligence"
test = "I love machine learning"
tokens = corpus.lower().split()
bigrams = Counter(zip(tokens, tokens[1:]))
N = sum(bigrams.values())            
# total bigrams
Nr = Counter(bigrams.values())       
def good_turing(bigram):
c = bigrams[bigram]
if c == 0:
return Nr[1] / N             
if Nr[c + 1]:
# frequency of frequencies
# unseen bigram
c = (c + 1) * Nr[c + 1] / Nr[c]   # adjusted count c'
return c / N
print("Total bigrams N =", N)
print("Frequency of frequencies:", dict(Nr))
print("\nCorpus probabilities:")
for bg, count in bigrams.items():
print(f"{' '.join(bg):<26} count={count}  P={good_turing(bg):.4f}")
print("\nTest sentence:", test)
words = test.lower().split()
probability = 1
for bg in zip(words, words[1:]):
p = good_turing(bg)
probability *= p
print(f"{' '.join(bg):<26} count={bigrams[bg]}  P={p:.4f}")
print("Probability of test sentence:", round(probability, 4))
Output
Total bigrams N = 9
Frequency of frequencies: {2: 1, 1: 7}
Corpus probabilities:
i love                     count=2  P=0.2222
love natural               count=1  P=0.0317
natural language           count=1  P=0.0317
language processing        count=1  P=0.0317
processing and             count=1  P=0.0317
and i                      count=1  P=0.0317
love artificial            count=1  P=0.0317
artificial intelligence    count=1  P=0.0317
Test sentence: I love machine learning
i love                     count=2  P=0.2222
love machine               count=0  P=0.7778
machine learning           count=0  P=0.7778
Probability of test sentence: 0.1344
Formulas: adjusted count c' = (c + 1) N(c+1) / N(c), P(seen) = c' / N, P(unseen) = N1 / N.
Viva point: N1/N = 7/9 is the total probability shared by all unseen bigrams. As in your IA1 code, this
program uses it directly for each unseen bigram. A stricter version divides it by the number of possible
unseen bigrams.
6. Text classification: positive or negative, with classification report
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
train_texts = [
"I love this movie", "This product is excellent", "What a great experience",
"The food was amazing", "I am very happy with the service", "A wonderful and good 
film",
"I hate this movie", "This product is terrible", "What a bad experience",
"The food was awful", "I am very disappointed with the service", "A boring and poor 
film"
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
Output
The movie was excellent      -> positive
I love the food              -> positive
Such a great service         -> positive
The movie was terrible       -> negative
I hate the food              -> negative
Such a bad service           -> negative
Classification Report:
Output
precision    recall  f1-score   support
negative       1.00      1.00      1.00         3
positive       1.00      1.00      1.00         3
accuracy                           1.00         6
macro avg       1.00      1.00      1.00         6
weighted avg       1.00      1.00      1.00         6
The experience was wonderful -> positive
Key points: Use fit_transform on training data and only transform on test data. Precision =
TP/(TP+FP), recall = TP/(TP+FN), F1 is their harmonic mean, support is the number of true samples.
The scores here are high because the dataset is tiny and simple.
7. Vector similarity of four sentences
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
Output
Similarity matrix:
[[1.    0.531 0.108 0.   ]
[0.531 1.    0.092 0.   ]
[0.108 0.092 1.    0.   ]
[0.    0.    0.    1.   ]]
Pairwise similarity:
S1 and S2: 0.531
S1 and S3: 0.108
S1 and S4: 0.000
S2 and S3: 0.092
S2 and S4: 0.000
S3 and S4: 0.000
Formula: cosine similarity = (A · B) / (|A| |B|). Here 1 means same direction and 0 means no shared
terms. TF-IDF compares shared words; embeddings such as BERT also capture meaning.
8. TF-IDF: TF and IDF scores for "cat"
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
print(f"Doc{i}: TF = {tokens.count(word)}/{len(tokens)} = {tf:.4f}   TF-IDF = {tf * 
idf:.4f}")
# Vectorization with sklearn
vectorizer = TfidfVectorizer()
matrix = vectorizer.fit_transform(docs).toarray()
col = vectorizer.vocabulary_[word]
print(f"\nsklearn IDF({word}) = {vectorizer.idf_[col]:.4f}")
print("sklearn TF-IDF per document:", matrix[:, col].round(4))
Output
IDF(cat) = ln(3/2) = 0.4055
Doc1: TF = 1/6 = 0.1667   TF-IDF = 0.0676
Doc2: TF = 0/6 = 0.0000   TF-IDF = 0.0000
Doc3: TF = 1/6 = 0.1667   TF-IDF = 0.0676
sklearn IDF(cat) = 1.2877
sklearn TF-IDF per document: [0.3133 0.     0.3349]
Formulas: TF = count of word / words in the document, IDF = ln(N / df).
Viva point: sklearn gives different numbers because it uses IDF = ln((1 + N) / (1 + df)) + 1 and then
normalizes each row.
9. Simple Lesk algorithm (WSD)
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
print(f"{sense.name():<34} score={len(overlap)}  {sorted(overlap)}")
if len(overlap) > best_score:
best_sense, best_score = sense, len(overlap)
return best_sense, best_score
sentence = "He went to the bank to deposit money"
sense, score = simple_lesk("bank", sentence)
print("\nSentence:", sentence)
print("Best sense:", sense.name())
print("Definition:", sense.definition())
print("Overlap score:", score)
Output
Context: ['deposit', 'money', 'went'] 
bank.n.01                          score=0  []
depository_financial_institution.n.01 score=2  ['deposit', 'money']
bank.n.03                          score=0  []
bank.n.04                          score=0  []
bank.n.05                          score=0  []
bank.n.06                          score=0  []
bank.n.07                          score=0  []
savings_bank.n.02                  score=1  ['money']
bank.n.09                          score=0  []
bank.n.10                          score=1  ['went']
bank.v.01                          score=0  []
bank.v.02                          score=0  []
bank.v.03                          score=0  []
bank.v.04                          score=0  []
bank.v.05                          score=0  []
deposit.v.02                       score=1  ['deposit']
bank.v.07                          score=0  []
trust.v.01                         score=0  []
Sentence: He went to the bank to deposit money
Best sense: depository_financial_institution.n.01
Definition: a financial institution that accepts deposits and channels the money into 
lending activities
Overlap score: 2
Key points: Lesk picks the sense whose signature shares the most words with the sentence. If two
senses tie, the first (most common in WordNet) wins. Stemming lets deposit match deposits. The
target word is removed from the context because it would match almost every sense.
10. Information retrieval: indexing, stop-word removal, stemming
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
print(f"  {doc_id}: {documents[doc_id]}")
if not results:
print("  No documents found.")
Output
Inverted Index:
document    ['doc1']
effici      ['doc2']
engin       ['doc3']
improv      ['doc2']
index       ['doc2']
inform      ['doc1']
languag     ['doc3']
natur       ['doc3']
process     ['doc3']
queri       ['doc3']
relev       ['doc1']
retriev     ['doc1', 'doc2']
search      ['doc1', 'doc2', 'doc3']
system      ['doc2']
techniqu    ['doc1']
understand  ['doc3']
use         ['doc2', 'doc3']
Query: retrieval
doc1: Information Retrieval is a technique to search relevant documents.
doc2: Retrieval systems use indexing to improve search efficiency.
Query: searching queries
doc3: Search engines use natural language processing to understand queries.
Query: football
No documents found.
Key points: An inverted index maps each stem to the documents containing it, so a search does not
scan every document. Queries go through the same preprocessing. This is AND search: a document
must contain every query term.
11. Positional encoding and final embeddings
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
print("  Word embedding     :", embeddings[i])
print("  Positional encoding:", PE[i].round(4))
print("  Final embedding    :", final[i].round(4))
Output
Token: The (position 0)
Word embedding     : [0.2 0.5 0.1 0.7]
Positional encoding: [0. 1. 0. 1.]
Final embedding    : [0.2 1.5 0.1 1.7]
Token: cat (position 1)
Word embedding     : [0.3 0.6 0.8 0.1]
Positional encoding: [0.8415 0.5403 0.01   1.    ]
Final embedding    : [1.1415 1.1403 0.81   1.1   ]
Token: sleeps (position 2)
Word embedding     : [0.4 0.9 0.2 0.5]
Positional encoding: [ 0.9093 -0.4161  0.02    0.9998]
Final embedding    : [1.3093 0.4839 0.22   1.4998]
Formulas: PE(pos, 2i) = sin(pos / 10000^(2i/d)), PE(pos, 2i+1) = cos(pos / 10000^(2i/d)). In the code,
i already steps by 2, so it plays the role of 2i. Final embedding = word embedding + positional
encoding.
Viva point: Sinusoidal encoding is from the original Transformer. GPT models such as GPT-2 learn
their position embeddings instead.
12(a) Coreference resolution with a pretrained transformer
Not run with the real model here, so no output is shown. It needs internet the first time to download the
model.
# %pip install fastcoref
from fastcoref import FCoref
from fastcoref.coref_models.modeling_fcoref import FCorefModel
FCorefModel.all_tied_weights_keys = {}   # fix needed for transformers version 5
text = "Alice met Bob after she left the office. He told her the report was ready, and 
Alice thanked him."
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
names = [m for m in mentions if m[0].isupper() and m.lower() not in ("he", "she", 
"it", "they")]
main = max(names or mentions, key=len)
replacements += [(s, e, main) for s, e in spans]
resolved = text
for s, e, main in sorted(replacements, reverse=True):
resolved = resolved[:s] + main + resolved[e:]
print("\nOriginal:", text)
print("Resolved:", resolved)
Key points: Coreference resolution finds expressions that refer to the same entity. The expected
clusters are Alice/she/her/Alice and Bob/He/him. Replacement runs from the end of the text so earlier
positions stay valid.
12(b) Output at temperature 0.5, 1.0 and 2.0
Version 1: GPT-2 text generation. Not run with the real model here, so no output is shown. It needs
internet the first time. The text changes between machines.
from transformers import pipeline, set_seed
generator = pipeline("text-generation", model="gpt2")
prompt = "Artificial intelligence will"
for t in [0.5, 1.0, 2.0]:
set_seed(42)
output = generator(prompt, max_new_tokens=30, do_sample=True, temperature=t, 
pad_token_id=50256)
print(f"\nTemperature = {t}")
print(output[0]["generated_text"])
Version 2: no download needed. Use this if the lab has no internet.
import numpy as np
words = ["mat", "sofa", "floor", "roof", "moon"]
logits = np.array([4.0, 3.0, 2.0, 1.0, 0.1])     
rng = np.random.default_rng(42)
print("Prompt: The cat sat on the ...")
for t in [0.5, 1.0, 2.0]:
scaled = logits / t
probs = np.exp(scaled) / np.exp(scaled).sum()     
# model scores for the next word
# softmax with temperature
samples = [str(w) for w in rng.choice(words, size=10, p=probs)]
print(f"\nTemperature = {t}")
print("Probabilities:", {w: round(float(p), 3) for w, p in zip(words, probs)})
print("Sampled words:", samples)
Output
Prompt: The cat sat on the ...
Temperature = 0.5
Probabilities: {'mat': 0.865, 'sofa': 0.117, 'floor': 0.016, 'roof': 0.002, 'moon': 0.0}
Sampled words: ['mat', 'mat', 'mat', 'mat', 'mat', 'sofa', 'mat', 'mat', 'mat', 'mat']
Temperature = 1.0
Probabilities: {'mat': 0.636, 'sofa': 0.234, 'floor': 0.086, 'roof': 0.032, 'moon': 
0.013}
Sampled words: ['mat', 'floor', 'sofa', 'sofa', 'mat', 'mat', 'mat', 'mat', 'sofa', 
'mat']
Temperature = 2.0
Probabilities: {'mat': 0.427, 'sofa': 0.259, 'floor': 0.157, 'roof': 0.095, 'moon': 
0.061}
Sampled words: ['floor', 'mat', 'moon', 'roof', 'floor', 'mat', 'sofa', 'mat', 'mat', 
'sofa']
Formula: P(i) = exp(z_i / T) / Σ exp(z_j / T). A low temperature (0.5) gives focused, predictable output,
1.0 is the model's normal output, and a high temperature (2.0) gives more random output.