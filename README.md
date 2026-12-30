# Character Bigrams

> **Moved.** This project now lives in [zero-to-hero/1-bigram](https://github.com/Sharanpreetham/zero-to-hero/tree/main/1-bigram). This copy is archived and kept for its history.

![Character transition count matrix for four example names](docs/cover.png)

Two views of the same character-level language model: a smoothed transition table and a PyTorch network that learns next-character probabilities.

**[Get the browser explorer](docs/index.html)** · **[Read the notebook](MakeMore.ipynb)** · **[See the project collection](https://github.com/Sharanpreetham/SharanPreetham)**

To run the browser explorer, download this repository and open `docs/index.html`. It uses small examples you can change and replay.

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

<details>
<summary>Add a name twice</summary>

Select one of its characters in the heatmap and compare that row before and after. The model estimates a distribution for each preceding character.

</details>

## Learning context

This is a learning implementation in the progression covered by Andrej Karpathy's [makemore](https://github.com/karpathy/makemore) and [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html). The repository demonstrates implementation practice and investigation; it is not presented as a novel architecture. External datasets and dependencies retain their own terms.
