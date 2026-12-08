# LLM-Based Aspect-Based Sentiment Analysis for Customer Reviews

Code, results and analysis for the MSc thesis of the same name.
Anshul Ahuja (1229655), MSc Machine Learning and Artificial Intelligence,
Liverpool John Moores University. Supervisor: Dr Nirav Bhatt.

The study asks how much supervision a generative LLM needs before it matches a
purpose-built discriminative ABSA model, and whether it keeps that position on
sentences where several opinions collide. One model, one output format, one
pre-processing pipeline and one scoring script are held fixed; only the amount
of supervision changes.

| Config | What it is | Module |
|---|---|---|
| **C0** | BERT-base / RoBERTa-base, BIO tagging + polarity head, 3 seeds | `absa.baselines` |
| **C1** | Zero-shot prompting | `absa.prompting` |
| **C2** | Few-shot prompting, k = 2, 5, 10 | `absa.prompting` |
| **C3** | LoRA fine-tuning on 25 / 50 / 100 % of the training data | `absa.lora_ft` |

Base model: `Qwen/Qwen2.5-7B-Instruct`, loaded in 4-bit (NF4).
Datasets: [NEUDM/semeval-2014](https://huggingface.co/datasets/NEUDM/semeval-2014)
(laptop and restaurant reviews) and [NEUDM/mams](https://huggingface.co/datasets/NEUDM/mams).

---

## Headline results (pair-level F1 on the test splits)

| Configuration | SemEval-2014 (n = 271) | MAMS (n = 500) |
|---|---|---|
| C0 BERT-base (mean ± SD, 3 seeds) | 0.631 ± 0.015 | 0.622 ± 0.006 |
| C0 RoBERTa-base (mean ± SD, 3 seeds) | 0.687 ± 0.010 | 0.654 ± 0.003 |
| C1 Zero-shot | 0.404 | 0.314 |
| C2 Few-shot (k = 10) | 0.587 | 0.392 |
| C3 LoRA 25 % | 0.675 | 0.588 |
| C3 LoRA 50 % | 0.692 | 0.607 |
| C3 LoRA 100 % | **0.739** | 0.624 |

All run outputs are in `results/`: `all_results.csv` holds every metric for every
run and slice, `predictions/<run>/` holds the predictions and scores for each
run, and `selected_*.json` records the settings chosen on the development split.

---

## How to reproduce

### Option A: JarvisLabs notebook (recommended)

`notebook/run_all_jupyter_jarvis.ipynb` is the notebook used for the final runs on a
JarvisLabs NVIDIA A100 40 GB GPU instance. It is self-contained: the whole
`absa` package (the same code as `src/absa`) and its tests are embedded in the
first code cell, so it is the only file you need to upload to a JarvisLabs (or
any Jupyter) GPU instance. Run it top to bottom. Results are written to
`absa_llm/results` next to the notebook, and re-running skips configurations
that are already complete.

The notebook has a `RETRAIN` switch in step 4:

- `RETRAIN = False` (default): the saved results of the thesis run are
  downloaded from this repository and nothing is retrained, so a fresh run
  reproduces the thesis tables exactly (section 10 of the notebook).
- `RETRAIN = True`: all 26 configurations are trained and evaluated from
  scratch on a GPU. The numbers come out very close to the thesis but not
  identical, because GPU training is not bit-for-bit repeatable.

On a GPU with 35 GB or more, the notebook turns gradient checkpointing off and
uses LoRA batch 4 with accumulation 4. The effective batch is 16 either way, so
the training is the same as on a 16 GB T4, just faster. On an A100 the full
study (26 runs plus dev-split selection) takes a few hours.

### Option B: command line

```bash
python3 -m pip install -r requirements.txt
export PYTHONPATH=src                          # run from the repository root
python3 download_data.py --subfolders          # downloads both datasets
python3 -m absa.pipeline prepare               # pre-process both datasets
python3 -m absa.pipeline c0 --dataset semeval2014 --seeds 42 43 44
python3 -m absa.pipeline c1 --dataset semeval2014
python3 -m absa.pipeline c2 --dataset semeval2014
python3 -m absa.pipeline c3 --dataset semeval2014
python3 -m absa.pipeline collect               # build results/all_results.csv
```

Repeat the model runs with `--dataset mams`. On macOS the interpreter is
usually `python3`.

### Tests

```bash
python3 -m pytest tests -q
```

41 tests cover the serialisation format and parser, task-variant filtering,
aspect grounding, the scorer, the confusion matrix and the bootstrap
statistics. They need no GPU and no network access.

---

## How settings were chosen

Every setting was chosen on the development split, never on the test split.

- **Baselines:** learning rate chosen from 2e-5, 3e-5 and 5e-5 by best
  development pair F1, training for up to 8 epochs and keeping the best epoch.
  The chosen setting was then trained under seeds 42, 43 and 44.
- **LoRA:** rank and learning rate chosen from (8, 2e-4), (16, 2e-4) and
  (16, 1e-4) on 25 % of the SemEval-2014 training data for two epochs, then
  reused for MAMS. Each run trains for up to 3 epochs and keeps the epoch with
  the lowest loss on 300 development examples. The chosen setting was rank 16,
  learning rate 2e-4.
- **Statistics:** paired bootstrap tests (500 resamples, bootstrap seed 1)
  against each of the three RoBERTa seeds, plus 95 % bootstrap confidence
  intervals (`absa.stats`). Section 10 of the notebook reproduces Table 4.5 of
  the thesis exactly from the saved predictions in `results/`.

---

## Layout

```
absa_llm/
├── notebook/
│   └── run_all_jupyter_jarvis.ipynb   JarvisLabs notebook, self-contained runner
├── src/absa/
│   ├── config.py          all settings
│   ├── serialization.py   target string format and parser
│   ├── data.py            loading, variant filter, aspect grounding, EDA stats
│   ├── baselines.py       C0: BIO tagging + polarity model
│   ├── prompting.py       C1/C2: prompt construction and generation
│   ├── lora_ft.py         C3: LoRA training and inference
│   ├── evaluate.py        shared F1 protocol and error categories
│   ├── stats.py           bootstrap CIs, paired tests, seed summaries
│   ├── analysis.py        figures and tables
│   ├── utils.py           seeds, logging, run persistence
│   └── pipeline.py        end-to-end runners and CLI
├── tests/                 unit tests (no GPU, no network)
├── results/               final results, predictions and selected settings
├── data/processed/        pre-processed records (filled when the pipeline runs)
├── download_data.py       dataset download helper
├── requirements.txt       Python dependencies
└── README.md              this file
```

---

## Notes on the data

- The NEUDM releases are instruction-formatted JSON. The review sentence is in
  `input[0]`, and `output` holds a Python literal: a list of
  `[aspect, polarity]` pairs, or a dictionary for SemEval-2014's combined
  variant (where the restaurant sentences live). Aspect terms are read from
  both variants. MAMS aspect-category rows are set aside by reading the Task
  clause of each instruction.
- No character offsets are supplied, so aspect spans are found by string
  matching. Records whose aspect cannot be located are counted and dropped,
  never guessed.
- Generated output that cannot be parsed is counted as a metric and scored as
  an empty prediction, not dropped.
- Seeds are fixed in `config.py`. GPU generation is not bit-for-bit
  deterministic, so small differences between reruns are expected.
