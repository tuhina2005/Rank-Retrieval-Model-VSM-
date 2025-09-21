# Vector Space Model for Ranked Information Retrieval

This project is a Python implementation of a ranked information retrieval system based on the classic **Vector Space Model (VSM)**. It processes a local corpus of text documents, indexes them, and allows a user to enter free-text queries to find the most relevant documents, sorted by cosine similarity.

## 📜 Features

This search engine supports a variety of standard and advanced features:

* **Core Model:** Implements the `lnc.ltc` weighting scheme for document and query vectors.
* **Ranking:** Ranks documents based on **Cosine Similarity** and displays the top 10 results.
* **Tie-Breaking:** If two documents have the same score, the one with the lower document ID is ranked first.
* **Text Preprocessing:** Includes tokenization, stopword removal, and removal of digits and special characters.
* **Stemming:** Uses the Porter Stemmer to normalize words to their root form (e.g., "computing" and "computer" are treated similarly).
* **Query Expansion:**
    * **Thesaurus-based:** Intelligently expands queries with relevant synonyms using WordNet and Part-of-Speech tagging to improve relevance.
    * **Phonetic-based:** Uses the Soundex algorithm to find potential matches for query terms that might be misspelled.
* **Interactive Search:** Provides a command-line interface for users to enter queries and choose whether to enable synonym expansion.

## 🚀 Getting Started

### Prerequisites

You need to have Python 3 installed. You will also need the `nltk` library.

```bash
pip install nltk