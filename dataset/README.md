# Dataset

This project uses the **ISOT Fake and Real News Dataset** (two CSV files):

| File | Contents | Rows |
|------|----------|------|
| `True.csv` | genuine news articles (all from Reuters) | 21,417 |
| `Fake.csv` | articles from websites flagged as unreliable by fact-checkers | 23,481 |

Columns: `title`, `text`, `subject`, `date`. Articles are mainly US political and world news from 2016-2017.

## Where it comes from

* Created by the ISOT research lab, University of Victoria (Ahmed, Traore & Saad, 2017).
* Commonly downloaded from Kaggle: search for **"Fake and Real News Dataset"** (author: Clement Bisaillon),
  or from the University of Victoria ISOT lab website. (Links change over time - search by the dataset name.)

The two files are **already included** in this folder in the ZIP you received. If they are missing, download the
dataset, unzip it and copy `Fake.csv` and `True.csv` into this `dataset/` folder, then train:

```
python -m src.model_training --models lr rf --rebuild-data
```

## Important limitations (please read)

* All real articles come from a single agency and all fake ones from other sites, so a model can learn *which
  publisher wrote it* instead of *whether it is true*. The training code removes the obvious giveaways (the
  "WASHINGTON (Reuters) -" prefix, the word "Reuters", some boilerplate) and removes duplicates and body-less rows,
  but style differences remain. That is why the app calls its output a **prediction about writing style, not a
  fact-check**, and why the Model Performance page includes a test on news sections the models never saw.
* The data covers 2015-2018 English-language political news only.
