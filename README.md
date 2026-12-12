# NLP Mini Project: Sentiment Analysis Across English Varieties

This repository contains the notebook for a mini-project in **Natural Language Processing**. It compares statistical, word-embedding, and transformer-based approaches to sentiment classification on Reddit data from the BESSTIE dataset.

## Project overview

The project focuses on binary sentiment classification for two English varieties:

- **en-IN** — Indian English
- **en-AU** — Australian English

The experiments use the **Reddit** domain of BESSTIE and compare three modelling approaches:

1. **Statistical NLP:** Logistic Regression with TF-IDF features derived from cleaned tokens, part-of-speech (POS) tags, dependency parses, and word-shape features.
2. **Word embeddings:** Custom FastText embeddings trained on the English portion of `cardiffnlp/tweet_eval`, compared with the pretrained `fasttext-wiki-news-subwords-300` embeddings. A Logistic Regression classifier evaluates the resulting document vectors.
3. **Transformer modelling:** Separate `bert-base-uncased` sequence-classification models fine-tuned for en-IN and en-AU.

The notebook also includes a qualitative inspection of spaCy POS tagging and dependency parsing.

## Dataset

### BESSTIE

The notebook loads BESSTIE from Hugging Face:

```python
from datasets import load_dataset

dataset = load_dataset("unswnlporg/BESSTIE")
```

The experiments filter the data to:

| Setting | Value |
|---|---|
| Task | Sentiment |
| Domain/source | Reddit |
| Varieties | en-IN and en-AU |
| Splits used | Train and validation |

### External corpus for custom embeddings

To avoid training the custom embeddings on the evaluation dataset, the notebook uses the English sentiment subset of `cardiffnlp/tweet_eval` as an external corpus. The notebook reports a corpus size of **83,345 sentences** and **877,516 tokens** after its counting procedure.

## Methods

### 1. Statistical model

The notebook preprocesses Reddit text by expanding contractions, removing non-alphanumeric characters, normalizing whitespace, lowercasing, tokenizing, removing stopwords, and lemmatizing. It then extracts:

- cleaned and lemmatized tokens;
- POS tags;
- dependency-parse features;
- word-shape features.

Each feature column is vectorized separately with TF-IDF (`max_features=5000`, unigrams and bigrams), and the feature matrices are concatenated. Logistic Regression is used for classification.

The notebook's qualitative analysis notes that spaCy generally identifies common syntactic roles, but makes errors with informal Reddit language, domain-specific abbreviations, and some en-IN text containing Hindi or non-standard English.

### 2. FastText embeddings

A custom FastText model is trained on the external TweetEval corpus. The notebook specifies a vector size of 300, window size of 5, minimum token count of 5, skip-gram training (`sg=1`), and 10 epochs.

The custom embeddings are compared with the pretrained `fasttext-wiki-news-subwords-300` model. Tweets are represented using TF-IDF-weighted word vectors, then classified with Logistic Regression.

### 3. Transformer model

The transformer experiments use `bert-base-uncased` with a two-label classification head. Separate models are trained for en-IN and en-AU. Text is tokenized with truncation and a maximum sequence length of 128. The notebook trains for five epochs and evaluates using accuracy and weighted F1.

## Reported results

The following values are transcribed from the result tables and discussion in the notebook. They are the notebook's reported **validation** results, not a separately documented held-out test-set evaluation.

### Statistical model

| Variety | Accuracy | Weighted F1 |
|---|---:|---:|
| en-IN | 0.800 | 0.761 |
| en-AU | 0.797 | 0.780 |

### FastText models

| Variety | Embedding | Accuracy | Weighted F1 |
|---|---|---:|---:|
| en-IN | Custom FastText | 0.711 | 0.627 |
| en-IN | Pretrained FastText | 0.715 | 0.616 |
| en-AU | Custom FastText | 0.597 | 0.512 |
| en-AU | Pretrained FastText | 0.613 | 0.484 |

### BERT

The notebook's discussion reports the following final extrinsic evaluation:

| Variety | Accuracy | Weighted F1 |
|---|---:|---:|
| en-IN | 0.796 | 0.781 |
| en-AU | 0.871 | 0.871 |

The epoch-by-epoch validation tables are also included in the notebook. Small differences between those epoch values and the final evaluation figures may reflect the selected checkpoint or evaluation run.

## Main observations

- The statistical TF-IDF model gives a reasonably strong baseline, with accuracy around 80% for both varieties.
- The FastText + Logistic Regression experiments perform less well than the statistical baseline in the reported results.
- BERT gives the strongest reported performance, particularly for en-AU.
- The notebook identifies class imbalance, limited training data, domain mismatch, and differences between English varieties as possible sources of error.
- The statistical pipeline removes stopwords. The notebook specifically notes that removing **“not”** can be harmful to sentiment classification because it changes the meaning of expressions such as “not good”.
- English-only pretrained models and tools may struggle with en-IN examples containing Hindi or other non-English material.

## Running the notebook

Open `NLP_exam submission.ipynb` in Jupyter Notebook, JupyterLab, or Google Colab and execute the cells in order.

The notebook downloads datasets and pretrained models from Hugging Face and Gensim, and loads the spaCy English model. A typical environment will need the following packages:

```bash
pip install pandas numpy datasets transformers torch \
    scikit-learn scipy spacy nltk contractions gensim
python -m spacy download en_core_web_sm
```

The notebook also uses NLTK resources for English stopwords and WordNet lemmatization. If they are not already installed, run:

```python
import nltk
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")
```

A compatible PyTorch installation is required for the BERT section. Training and loading the embedding models can require substantial memory and time; a GPU is recommended for transformer fine-tuning, but is not required by the project description itself.

## Files and generated outputs

The primary project artifact is:

- `NLP_exam submission.ipynb` — data loading, preprocessing, feature extraction, model training, evaluation, qualitative analysis, and bibliography.

During execution, the notebook saves model artifacts such as:

- `custom_fasttext.model`
- `bert_sentiment_model_in/`
- `bert_sentiment_model_au/`

These are generated when the relevant cells run successfully.

## Notes and limitations

- The notebook uses the BESSTIE **validation** split for the reported evaluation. Do not describe these figures as test-set results.
- The project reports weighted F1, which can be influenced by class imbalance; per-class precision, recall, and F1 should also be considered when interpreting performance.
- The exact package versions and full environment are not pinned in the notebook, so results may vary across library versions and hardware.
- Check that the notebook cells execute successfully from top to bottom before relying on saved outputs. Some notebook sections may depend on variables or models created in earlier cells.

## References

- [BESSTIE dataset](https://huggingface.co/datasets/unswnlporg/BESSTIE)
- [TweetEval dataset](https://huggingface.co/datasets/cardiffnlp/tweet_eval)
- [Gensim FastText documentation](https://radimrehurek.com/gensim/models/fasttext.html)
- [Hugging Face Transformers documentation](https://huggingface.co/docs/transformers/index)
- [spaCy documentation](https://spacy.io/usage)
