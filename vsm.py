"""
NOVELTY FEATURES ADDED
Stemming: Normalizes words to their root form (e.g., 'computing' -> 'comput').
Query Expansion: Expands search queries with synonyms from a thesaurus.
"""

import glob
import math
import re
import sys
from collections import defaultdict

import nltk
# --- NOVELTY FEATURE --- Added 'wordnet' and 'omw-1.4' for thesaurus
nltk.download("punkt", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)


from nltk.corpus import stopwords
from nltk.corpus import wordnet  # A large lexical database of English for finding synonyms.
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

#global variables
CORPUS = "corpus/*.txt" 

STOPWORDS = set(stopwords.words("english"))
document_filenames = dict()
N = 0
vocabulary = set()
postings = defaultdict(dict)
document_frequency = defaultdict(int)
length = defaultdict(float)


#main 
def main():
    get_corpus()
    initialize_terms_and_postings()
    initialize_document_frequencies()
    initialize_lengths()

    while True:
        scores = do_search()
        if scores:
            print_scores(scores)



# Corpus Handling
def get_corpus():
    """Load all documents in the corpus folder into a dictionary."""
    global document_filenames, N
    documents = glob.glob(CORPUS)
    if not documents:
        print(f"Error: No .txt files found at the specified CORPUS path: {CORPUS}")
        sys.exit(1)
    N = len(documents)
    document_filenames = dict(zip(range(N), documents))


def initialize_terms_and_postings():
    """Read each document, tokenize, and build postings lists."""
    global vocabulary, postings
    for id in document_filenames:
        with open(document_filenames[id], "r", encoding='utf-8', errors='ignore') as f:
            document = f.read()

        document = remove_special_characters(document)
        document = remove_digits(document)
        terms = tokenize(document) # tokenize includes stemming

        unique_terms = set(terms)
        vocabulary.update(unique_terms)

        for term in unique_terms:
            postings[term][id] = terms.count(term)


# Tokenization & Preprocessing
def tokenize(document):
    """Tokenize, lowercase, remove stopwords, and stem words."""
    #used PorterStemmer
    stemmer = PorterStemmer()
    terms = word_tokenize(document)
    
    # Stem terms, remove stopwords, and convert to lowercase
    stemmed_terms = [
        stemmer.stem(term.lower())
        for term in terms
        if term.lower() not in STOPWORDS and term.isalpha()
    ]
    return stemmed_terms


def remove_special_characters(text):
    """Remove special characters using regex substitution."""
    regex = re.compile(r"[^a-zA-Z0-9\s]")
    return re.sub(regex, "", text)


def remove_digits(text):
    """Remove digits using regex substitution."""
    regex = re.compile(r"\d")
    return re.sub(regex, "", text)



# Weighting Functions
def term_frequency(term, id):
    if id in postings[term]:
        tf = postings[term][id]
        return 1 + math.log10(tf)
    else:
        return 0.0


def inverse_document_frequency(term):
    if term in vocabulary and document_frequency[term] > 0:
        return math.log10(N / document_frequency[term])
    else:
        return 0.0


def initialize_document_frequencies():
    global document_frequency
    for term in vocabulary:
        document_frequency[term] = len(postings[term])


def initialize_lengths():
    global length
    for id in document_filenames:
        l = 0
        doc_terms = [term for term, doc_postings in postings.items() if id in doc_postings]
        
        for term in doc_terms:
            tf = postings[term][id]
            w = 1 + math.log10(tf)
            l += w ** 2
        length[id] = math.sqrt(l)


# Cosine Similarity
def similarity(query_weights, id):
    """Return cosine similarity between a query vector and a document vector."""
    similarity_score = 0.0
    for term, q_weight in query_weights.items():
        d_weight = term_frequency(term, id) 
        similarity_score += q_weight * d_weight
    
    if length[id] != 0:
        similarity_score = similarity_score / length[id]

    return similarity_score


# Soundex Implementation
def soundex(term):
    """Compute the Soundex code for a given term."""
    term = term.upper()
    if not term or not term[0].isalpha():
        return ""
    soundex_code = term[0]
    mappings = {"BFPV": "1", "CGJKQSXZ": "2", "DT": "3", "L": "4", "MN": "5", "R": "6"}
    code_map = {char: code for chars, code in mappings.items() for char in chars}
    last_code = code_map.get(soundex_code, '0')

    for char in term[1:]:
        code = code_map.get(char)
        if code and code != last_code:
            soundex_code += code
            last_code = code
        elif char not in "AEIOUHWY":
             last_code = '0'
        if len(soundex_code) == 4:
            break
    return (soundex_code + "000")[:4]


def expand_query_with_soundex(query_terms):
    """If a query term not in vocabulary, try to match by Soundex."""
    expanded = []
    vocab_soundex = {t: soundex(t) for t in vocabulary}
    for term in query_terms:
        if term in vocabulary:
            expanded.append(term)
        else:
            term_code = soundex(term)
            if not term_code: continue
            matches = [t for t, code in vocab_soundex.items() if code == term_code]
            if matches:
                expanded.extend(matches)
            else:
                expanded.append(term) 
    return list(dict.fromkeys(expanded))


# QUERY EXPANSION WITH SYNONYMS
def expand_query_with_synonyms(query_terms):
    expanded_query = list(query_terms)
    for term in query_terms:
        synonyms = set()
        for syn in wordnet.synsets(term):
            for lemma in syn.lemmas():
                # Add the synonym if it's a single word and not the original term
                synonym = lemma.name().replace('_', ' ').lower()
                if ' ' not in synonym and synonym != term:
                    synonyms.add(synonym)
        
        # Add the top 2 most relevant synonyms (for brevity)
        expanded_query.extend(list(synonyms)[:2])

    # Return unique terms, now including stemmed synonyms
    return tokenize(' '.join(list(dict.fromkeys(expanded_query))))



# Searching
def do_search():
    """Take user query, process it, and return ranked documents."""
    query_input = input("Search query >> ")
    if not query_input:
        sys.exit(0)
    
    # The tokenize function now also stems the query
    query = tokenize(query_input)

    #q expansion y or no
    use_expansion = input("Enable synonym query expansion? (yes/no) >> ").lower()
    if use_expansion == 'yes':
        print("... expanding query with synonyms")
        query = expand_query_with_synonyms(query)
    
    query = expand_query_with_soundex(query)
    
    print(f"Final query terms being searched: {query}")

    if not query:
        print("No matching terms found in vocabulary.")
        return []



    #Vector Space Model Calculation 
    query_weights = defaultdict(float)
    query_tf = defaultdict(int)

    for term in query:
        query_tf[term] += 1
    
    for term, tf in query_tf.items():
        if term in vocabulary:
            query_weights[term] = (1 + math.log10(tf)) * inverse_document_frequency(term)

    query_length = math.sqrt(sum(w**2 for w in query_weights.values()))

    if query_length != 0:
        for term in query_weights:
            query_weights[term] /= query_length

    scores = [(id, similarity(query_weights, id)) for id in range(N)]
    scores = sorted(scores, key=lambda x: (-x[1], x[0]))
    return scores


def print_scores(scores):
    #print top 10 results
    print("-" * 52)
    print("| %-10s | %-35s |" % ("Score", "Document"))
    print("-" * 52)
    count = 0
    for (id, score) in scores:
        if score > 0.0 and count < 10:
            filename_display = document_filenames[id].split('/')[-1]
            print("| %-10s | %-35s |" % (str(round(score, 5)), filename_display))
            count += 1
    if count == 0:
        print("| %-48s |" % "No results found.")
    print("-" * 52, end="\n\n")

if __name__ == "__main__":
    main()