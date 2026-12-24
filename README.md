# Is it the data? Prompt compression for Chinese

[LLMLingua-2](https://github.com/microsoft/LLMLingua) shortens a prompt by deleting the words a language model needs least. It works well in English and poorly in Chinese. The usual explanation is that it was trained only on English. We tested that.

**Short answer: partly. The released code also has a word-splitting problem in Chinese. Fixing it recovered most of the lost accuracy without any training. Training on a small amount of Chinese data then helped further, and the same amount of extra English data did not significantly help.**

[Report (PDF)](https://github.com/DezhaoFeng/crosslingual-prompt-compression/blob/final-report/report/report.pdf) · [Full results](RESULTS.md) · [中文结果](RESULTS_zh.md)

## Results

A reader model (Qwen2.5-7B-Instruct) answers 900 multiple-choice questions per language from [Belebele](https://github.com/facebookresearch/belebele). Only the passage is compressed. The table shows accuracy when about one third of the words are kept, the rate we chose before running the evaluation.

| Compressor | English | Chinese |
|---|---|---|
| Full passage, no compression | 92.1% | 89.2% |
| LLMLingua-2 as released | 70.7% | 53.3% |
| + our word splitting and exact word budget | 75.1% | 65.8% |
| + trained on 1,567 English samples (control) | 75.0% | 67.1% |
| **+ trained on 1,567 Chinese samples** | **74.3%** | **71.3%** |
| Random words | 55.9% | 52.7% |
| No passage at all | 55.9% | 52.8% |

![Accuracy at three compression rates, English and Chinese](results/figures/fig1_rate_accuracy_curves.png)

In the figure, M0 is the released model, M1 is trained on Chinese and M4 is the English control.

## What we learned

1. **Check the inference code before blaming the model.** The released code finds words by looking for spaces. Chinese has none, so whole clauses are kept or dropped at once, and the result was no better than giving the reader no passage.
2. **The language of the training data matters.** Chinese training added 5.6 points on Chinese (95% CI 2.4 to 8.7). That is 4.2 points more than the matched English control added (95% CI 0.9 to 7.5).
3. **The gap between languages shrank, but may not be closed.** It fell from 9.3 to 3.0 points at this rate. The remaining 3.0 is not statistically significant, but the interval reaches 6.2.
4. **It matters less at mild compression.** With half the words kept, Chinese training was not significantly better than English training.

## Limits

- One training run per model, one reader model and one test set. Only Chinese was tested against English; we dropped Swahili because no teacher model could label it reliably.
- Only 58% of the teacher's Chinese labels passed our checks, against 85% in English, so the two training sets are not perfectly matched.

## How it works

1. Sample Wikipedia passages and remove any that contain Belebele text.
2. Ask a teacher model (DeepSeek) to shorten each passage by deleting words only.
3. Align its output to the original to get a keep or drop label for every word.
4. Continue training LLMLingua-2 on those labels, with the same schedule for Chinese and English.
5. Compress the Belebele passages, run the reader, and compare accuracy with a paired bootstrap over passages.

| Step | Files |
|---|---|
| Data | `sample_wiki.py`, `contamination.py`, `scan_contamination.py` |
| Teacher and labels | `run_teacher.py`, `constrained.py`, `distill_full.py`, `segment.py`, `align.py`, `export_labels.py` |
| Label review | `report_teacher.py`, `make_review.py` |
| Training | `train_student.py` |
| Evaluation | `compress.py`, `run_reader.py`, `evaluate.py`, `plot_results.py` |

Trained models: [Chinese](https://huggingface.co/supermaxxxx/713-crosslingual-compression-m1) · [English control](https://huggingface.co/supermaxxxx/713-crosslingual-compression-m4)

## Run it

```bash
pip install -r requirements.lock   # on a GPU machine, use a CUDA build of torch
pytest
```

The compressed passages and reader answers are in `results/`, so the analysis can be repeated without a GPU:

```bash
python evaluate.py --reader Qwen/Qwen2.5-7B-Instruct --reader-dir results/reader --compress-dir results/compress
```

Other commands are in the docstring at the top of each script. Design decisions are logged in [DECISIONS.md](DECISIONS.md) and [plan.md](plan.md), in Chinese.

## Data and licences

`data/` contains Wikipedia text (`wikimedia/wikipedia`, revision in `data/pilot/manifest.json`), licensed CC BY-SA 4.0. `results/teacher/` contains the same text with model outputs. The contamination scan also contains Belebele passages; see its [sources and licences](results/contamination/README.md). The label files are described in [data/labels/README.md](data/labels/README.md), in Chinese.

## Authors

Simon Fraser University, Fall 2026.

- **Dezhao Feng:** data sampling, contamination filter, word splitting and alignment, teacher runs and labels.
- **Jiehuan Zhao:** training pipeline and both trained models.
- **Jonathan Yang:** compression runs, reader, statistical evaluation and figures.
