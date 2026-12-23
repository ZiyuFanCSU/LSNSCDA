# LSNSCDA: Unraveling CircRNA–Drug Sensitivity via Local Smoothing Graph Neural Network and Credible Negative Samples

## Introduction
We propose LSNSCDA, a novel prediction algorithm leveraging Local Smoothing Graph Neural Networks and Credible Negative Samples to enhance accuracy in identifying circRNA-drug associations. Our method addresses the limitations of fixed-length propagation in graph neural networks and the unreliability of randomly sampled negative instances. Experimental results demonstrate that LSNSCDA outperforms existing models, providing robust predictions and valuable insights for improving cancer treatment outcomes.

## Repository layout

- `dataset/` contains the original association, candidate pair, similarity and drug data.
- `folds.py` reads external positive splits and applies the negative sampler.
- `train.py` runs cross-validation using the network in `code/GNN_models.py`.
- `result_files/` contains positive association predictions.
- `case study/` contains the ranking tables and their analysis notebook.
- `paper_info/` contains the model figures and supplementary material.

## Running the benchmark

The benchmark files are in `dataset/`. Supply your own split directory
using `--split-dir`. The repository contains no predefined folds and the script
does not generate them. For ten folds, supply `0.json` through `9.json`. Each file
must contain `train_interact_pos` and `val_interact_pos`, both lists of zero-based
`[circRNA index, drug index]` pairs. Together they must partition the 4,134 known
associations exactly once. The loader offsets the circRNA index by 218 internally.

For a CPU run with Python 3.12, install the training dependencies and replace
`/path/to/splits` with your local directory.

```bash
python -m pip install -r requirements.txt
python train.py --device cpu --epoch 2 --split-dir /path/to/splits
```

Use `python train.py --help` for options. `environment.yml` describes the Linux environment. Some plotting notebooks reference external files.

## Evaluation protocol

- The negative sampler can reuse some training negatives in evaluation.
  The loader warns about overlapping pairs on stderr without changing the sample.
  Scores from overlapping folds are not independent estimates of generalization.
- Each fold uses fresh similarity matrices. Only training positives enter the
  GIP matrix. GCN layers propagate sequentially with explicit zero-hop handling.
- Training prints one metric line per epoch per fold. It does not select a best
  epoch, aggregate across folds or save results. AUC uses continuous scores and
  AUPR uses average precision.
- Run `python -m unittest -v test_training` to check the model and metrics.

## Positive association predictions

The ten CSV files in `result_files/` contain binary predictions for 4,131 of the
4,134 known associations. All rows have ground-truth label 1, including examples
that the model predicts as negative. Three drug and circRNA node pairs have no
prediction in these files, namely (26, 303), (99, 232) and (165, 470).

Computing the full set of metrics in the paper requires both classes and
continuous prediction scores. These CSV files alone are insufficient.

## Model
Overview of LSNSCDA. (a) The overall model workflow proceeds from left to right, encompassing initial node feature encoding, node feature updating based on the local smoothing algorithm of the graph neural network, and concatenating the updated circRNA and drug node encodings for input into the predictor for prediction. (b) The node-dependent local smoothing algorithm. (c) High-credible negative sampling strategy.
![1.png](paper_info%2Fmodel_overview.png)

## Contact

We thank all the researchers who contributed to this work.

If you have any questions, please contact fzychina@csu.edu.cn.
