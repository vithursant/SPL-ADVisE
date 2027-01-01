# SPL-ADVisE

This code was used in the BMVC publication: "Self-Paced Learning with Adaptive Deep Visual Embeddings" by [Vithursan Thangarasa](https://vithursant.com) and [Graham W. Taylor](https://www.gwtaylor.ca/) ([arXiv:1807.09200](https://arxiv.org/abs/1807.09200)).

SPL-ADVisE trains two CNNs. An embedding CNN learns a representation space with the
[Magnet Loss](https://arxiv.org/abs/1511.05939), and its per-class k-means clusters
define diversity groups. A student CNN (the classifier) is trained with self-paced
learning with diversity (SPLD): after every epoch, each training example is ranked by
its cross-entropy loss within its cluster, and the example of rank `i` is selected when

```
loss < lambda + gamma / (sqrt(i) + sqrt(i - 1))
```

`lambda` (easiness) and `gamma` (diversity) grow every epoch, so harder and more
diverse examples are introduced as training progresses. The embedding CNN keeps
training alongside the student, and the clusters are refreshed from it before each
selection.

## Setup

Python 3.9 or newer. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The code runs on CUDA, Apple Silicon (`mps`) or CPU. `--device auto` (the default)
picks CUDA, then MPS, then CPU; `--device cpu` or `--no-cuda` forces the CPU.
Datasets are downloaded to `./data` (change it with `--data-dir`).

Run the unit tests with `python -m pytest tests`.

## Usage

Pick one training mode:

| Flag | What it trains |
| --- | --- |
| `--random` | Baseline: the student on uniformly shuffled mini-batches of the full training set. |
| `--spld` | Baseline: SPLD with fixed k-means clusters of the student's initial outputs. |
| `--magnet` | Only the embedding CNN, with the magnet loss. |
| `--spladvise` | SPL-ADVisE: the embedding CNN and the self-paced student. |

Examples on Fashion-MNIST with a ResNet-18 student and a LeNet embedding CNN:

```bash
# Random sampling baseline
python spl_advise.py --random --dataset fashionmnist --model resnet18 --epochs 20

# SPLD baseline
python spl_advise.py --spld --dataset fashionmnist --model resnet18 --epochs 40 --max-updates 9380

# SPL-ADVisE
python spl_advise.py --spladvise --dataset fashionmnist --model resnet18 \
    --shallow-model magnetlenet --epochs 40 --max-updates 9380

# Magnet loss embedding only, with embedding plots
python spl_advise.py --magnet --dataset fashionmnist --embed-iters 6000 --plot
```

An SPL epoch is one pass over the selected subset, which starts smaller than the
training set. To compare methods at equal cost, cap the number of student mini-batch
updates with `--max-updates` (9380 updates are 20 full epochs at batch size 128).

Other datasets: `mnist`, `cifar10`, `cifar100`, `svhn` (train and extra splits
combined) and `tinyimagenet` (expects `data/tiny-imagenet-200` with `val/` arranged in
class folders). Student models: `resnet18/34/50/101/152` (pre-activation), `vgg`,
`wideresnet`, `lenet`, `magnetlenet`, `magnetfashion`.

Main options (see `python spl_advise.py --help` for all of them):

| Option | Default | Meaning |
| --- | --- | --- |
| `--batch-size` | 128 | student mini-batch size |
| `--learning-rate1` | 0.1 | student SGD (Nesterov) learning rate |
| `--en-scheduler`, `--lr-milestones` | off, `60 120 160` | 10x decays, in full epochs worth of updates |
| `--learning-rate2` | 1e-4 | embedding CNN Adam learning rate |
| `--embedding-dim` | 2 | embedding size |
| `--k`, `--m`, `--d`, `--alpha` | 8, 8, 8, 1.0 | clusters per class, clusters per magnet batch, examples per cluster, margin |
| `--embed-iters` | 15 epochs worth (MNIST) | total embedding CNN iterations |
| `--embed-warmup-iters` | 1000 | embedding iterations before the student starts |
| `--embed-iters-per-epoch` | 500 | embedding iterations between student epochs (0 trains the embedding fully first) |
| `--refresh-interval` | 1000 | embedding iterations between k-means refreshes |
| `--spl-per-cluster` | 500 (10 for CIFAR-100) | initial selection size per cluster, which sets `lambda` from the ranked losses |
| `--spl-gamma` | 0.5 | initial diversity weight `gamma` |
| `--spl-beta1`, `--spl-beta2` | 0.1, 0.1 | per-epoch growth of `lambda` and `gamma` |

Logs are written as CSV files under `results/<mode>/` (override with `--output-dir`).
Student logs record the epoch, the number of updates, the size of the selected subset,
train and test loss and accuracy. Embedding logs record the magnet loss and the test
accuracy of a nearest-centroid classifier on the embedding.

## Citation

To cite our work, please use the following bibtex entry.

```bibtex
@inproceedings{DBLP:conf/bmvc/ThangarasaT18,
  author    = {Vithursan Thangarasa and
               Graham W. Taylor},
  title     = {Self-Paced Learning with Adaptive Deep Visual Embeddings},
  booktitle = {British Machine Vision Conference 2018, {BMVC} 2018, Northumbria University,
               Newcastle, UK, September 3-6, 2018},
  pages     = {276},
  year      = {2018},
  crossref  = {DBLP:conf/bmvc/2018},
  url       = {http://bmvc2018.org/contents/papers/1033.pdf},
  timestamp = {Mon, 17 Sep 2018 15:40:26 +0200},
  biburl    = {https://dblp.org/rec/bib/conf/bmvc/ThangarasaT18},
  bibsource = {dblp computer science bibliography, https://dblp.org}
}
```
