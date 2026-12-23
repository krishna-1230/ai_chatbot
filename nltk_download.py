"""Download the one NLTK data package the lemmatiser needs: python nltk_download.py"""
import sys

import nltk

if not nltk.download("wordnet"):
    sys.exit("Could not download WordNet. Check your network connection and try again.")
