# N-gram Autocomplete Project

**Project by Khalid**

A next-word ranking project that compares maximum likelihood, Laplace, Lidstone, Stupid Backoff, and interpolated Kneser–Ney on bigrams.

In the supplied Brown news experiment, **“in the”** ranked first across the five methods. The words *in* and *itself* were in the training vocabulary, but their bigram was unseen. MLE assigned it zero, while all four alternatives produced positive scores. Stupid Backoff scores rank candidates and are not normalized probabilities.

## Run the project

```bash
python autocomplete.py
```

The default six-sentence demonstration needs Python 3.10+ and no third-party packages. It uses the same candidates as the reported experiment and writes [demo scores](results/demo_scores.csv). The [reported Brown results](results/reported_brown_scores.csv) were transcribed from the original output.

To use the original corpus with the new implementation, install NLTK and obtain its Brown corpus:

```bash
python -m pip install nltk
python -m nltk.downloader brown
python autocomplete.py --brown --output results/brown_rerun.csv
```

The Brown option uses the first 80% of cleaned news sentences. This implementation handles sentence boundary vocabulary differently from the source notebook, so exact scores can differ. The included offline run was verified. The Brown run was not repeated, and one candidate ranking does not measure autocomplete quality across a corpus.

[NLTK language models](https://www.nltk.org/api/nltk.lm.html)
