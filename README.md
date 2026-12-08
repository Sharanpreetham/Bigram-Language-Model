# Character Bigrams

![Character Bigrams — From transition counts to learned logits.](docs/banner.svg)

Two views of the same character-level language model: a smoothed transition table and a PyTorch network that learns next-character probabilities.

**[Explore the visual demo](docs/index.html)** · **[Read the notebook](MakeMore.ipynb)** · **[See the project collection](https://github.com/Sharanpreetham/SharanPreetham)**

The browser explorer runs locally: download this repository, then open `docs/index.html`. GitHub displays HTML source rather than executing it. The explorer is an educational companion; its toy examples are labelled separately from notebook results.

## What is implemented

Count adjacent characters, normalize each row into a distribution, sample new strings, and express the same problem with one-hot inputs, logits and negative log-likelihood.

## Run it

Use Python 3.12 in a virtual environment. From this repository's root:

```shell
python -m pip install -r requirements.txt
python prepare_data.py
python -m jupyterlab MakeMore.ipynb
```

The dataset is downloaded only by the explicit setup command. It is not bundled in this repository.

## Evidence and limits

The historical notebook reports a count-model training negative log-likelihood of about 2.4544. It uses the same corpus for fitting and scoring; this is not a held-out result. The browser demo recomputes a smaller table from editable example names.

A bigram sees only the immediately preceding character. It can model local spelling patterns but cannot reason about long-range structure.

![Original character transition counts](heatmap.png)

## A useful question to explore

**Why does row normalization turn counts into a next-character model?** The source and visual explorer show the mechanics behind the answer.

## Learning context

This is a learning implementation in the progression covered by Andrej Karpathy's [makemore](https://github.com/karpathy/makemore) and [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html). The repository demonstrates implementation practice and investigation; it is not presented as a novel architecture. External datasets and dependencies retain their own terms.
