# Copyright 2018 Vithursan Thangarasa.
#
# This file is part of SPL-ADVisE.
#
# SPL-ADVisE is free software: you can redistribute it and/or modify it
# under the terms of the GNU General Public License as published by the Free
# Software Foundation, either version 3 of the License, or (at your option) any
# later version.
#
# SPL-ADVisE is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
# FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more
# details.
#
# You should have received a copy of the GNU General Public License along with
# SPL-ADVisE. If not, see <http://www.gnu.org/licenses/>.

"""Self-Paced Learning with Adaptive Deep Visual Embeddings (SPL-ADVisE).

Training modes (pick one):
  --random     Baseline: uniformly shuffled mini-batches over the full set.
  --spld       Baseline: SPLD with fixed k-means clusters of the student's
               initial outputs.
  --magnet     Train only the embedding CNN with the magnet loss.
  --spladvise  SPL-ADVisE: the embedding CNN is trained with the magnet loss
               alongside the student, and its per-class k-means clusters
               define the diversity groups of the self-paced selection.
"""

import argparse
import copy
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, SubsetRandomSampler
from torchvision import datasets, transforms
from tqdm import tqdm

from magnet_loss.magnet_loss import MagnetLoss
from magnet_loss.magnet_tools import (ClusterBatchBuilder, compute_losses,
                                      compute_reps, spld_select)
from magnet_loss.utils import plot_embedding, plot_smooth
from models.fashion_model import FashionSimpleNet
from models.lenet import LeNet
from models.magnet_lenet import MagnetLeNet
from models.preact_resnet import (PreActResNet18, PreActResNet34,
                                  PreActResNet50, PreActResNet101,
                                  PreActResNet152)
from models.vgg_cifar import VGG
from models.wide_resnet import Wide_ResNet
from utils.logger import CSVLogger

model_names = ['vgg', 'resnet18', 'resnet34', 'resnet50', 'resnet101',
               'resnet152', 'wideresnet', 'lenet', 'magnetlenet', 'magnetfashion']
dataset_names = ['cifar10', 'cifar100', 'svhn', 'mnist', 'fashionmnist', 'tinyimagenet']

# Original SPL pace settings per dataset:
# [examples per cluster (sets lambda), gamma, beta1 (lambda growth), beta2 (gamma growth)]
SPL_DEFAULTS = {
    'cifar10': [500, 5e-1, 1e-1, 1e-1],
    'svhn': [500, 5e-1, 1e-1, 1e-1],
    'mnist': [500, 5e-1, 1e-1, 1e-1],
    'fashionmnist': [500, 5e-1, 1e-1, 1e-1],
    'cifar100': [10, 5e-1, 1e-1, 1e-1],
    'tinyimagenet': [10, 5e-1, 1e-1, 1e-1],
}
# Embedding CNN budget of the original code, in passes over the training set.
EMBED_EPOCHS = {'mnist': 15, 'fashionmnist': 15, 'cifar10': 30, 'cifar100': 30,
                'svhn': 30, 'tinyimagenet': 50}


def get_args(argv=None):
    parser = argparse.ArgumentParser(description='SPL-ADVisE')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--random', action='store_true', help='random sampling baseline')
    mode.add_argument('--spld', action='store_true', help='SPLD baseline (fixed clusters)')
    mode.add_argument('--magnet', action='store_true', help='train only the magnet loss embedding')
    mode.add_argument('--spladvise', action='store_true', help='SPL-ADVisE')

    parser.add_argument('--dataset', '-d', metavar='D', default='cifar10', choices=dataset_names)
    parser.add_argument('--data-dir', default='./data', help='dataset root (default: ./data)')
    parser.add_argument('--model', '-a', metavar='ARCH', default='resnet18', choices=model_names,
                        help='student (classifier) CNN')
    parser.add_argument('--shallow-model', '-s', metavar='ARCH', default='magnetlenet',
                        choices=model_names, help='embedding CNN')
    parser.add_argument('--embedding-dim', type=int, default=2,
                        help='output size of the embedding CNN (default: 2)')
    parser.add_argument('--batch-size', '--batch_size', dest='batch_size', type=int, default=128,
                        help='student mini-batch size (default: 128)')
    parser.add_argument('--epochs', type=int, default=200,
                        help='student epochs; an SPL epoch is one pass over the selected subset')
    parser.add_argument('--max-updates', type=int, default=0,
                        help='stop the student after this many mini-batch updates (0: no limit)')
    parser.add_argument('--learning-rate1', '--learning_rate1', dest='learning_rate1', type=float,
                        default=0.1, help='student SGD learning rate (default: 0.1)')
    parser.add_argument('--learning-rate2', '--learning_rate2', dest='learning_rate2', type=float,
                        default=1e-4, help='embedding CNN Adam learning rate (default: 1e-4)')
    parser.add_argument('--weight-decay', type=float, default=5e-4)
    parser.add_argument('--en-scheduler', action='store_true',
                        help='decay the student learning rate by 10x at --lr-milestones')
    parser.add_argument('--lr-milestones', type=float, nargs='+', default=None,
                        help='milestones in full-dataset epochs worth of updates '
                             '(default: 80 120 for SVHN, 60 120 160 otherwise)')
    parser.add_argument('--data-augmentation', '--data_augmentation', dest='data_augmentation',
                        action='store_true', help='random crop (and flip, except digits)')
    parser.add_argument('--dropout-rate', '--dropout_rate', dest='dropout_rate', type=float,
                        default=0.3, help='WideResNet dropout rate')

    # Magnet loss / clustering
    parser.add_argument('--k', type=int, default=8, help='k-means clusters per class')
    parser.add_argument('--m', type=int, default=8, help='clusters per magnet mini-batch')
    parser.add_argument('--d', type=int, default=8, help='examples per cluster in a magnet mini-batch')
    parser.add_argument('--alpha', type=float, default=1.0, help='magnet loss margin')
    parser.add_argument('--max-iter', type=int, default=20, help='k-means iterations')
    parser.add_argument('--embed-iters', type=int, default=None,
                        help='total embedding CNN iterations (default: 15/30/50 passes '
                             'worth as in the original code; 8000 for SVHN)')
    parser.add_argument('--embed-warmup-iters', type=int, default=1000,
                        help='embedding iterations before the student starts (--spladvise)')
    parser.add_argument('--embed-iters-per-epoch', type=int, default=500,
                        help='embedding iterations between student epochs (--spladvise); '
                             '0 trains the embedding fully before the student')
    parser.add_argument('--refresh-interval', type=int, default=1000,
                        help='embedding iterations between k-means refreshes')

    # Self-paced learning
    parser.add_argument('--spl-per-cluster', type=float, default=None,
                        help='initial number of selected examples per cluster (sets lambda)')
    parser.add_argument('--spl-gamma', type=float, default=None, help='initial diversity weight gamma')
    parser.add_argument('--spl-beta1', type=float, default=None, help='lambda growth per epoch')
    parser.add_argument('--spl-beta2', type=float, default=None, help='gamma growth per epoch')

    parser.add_argument('--device', default='auto', choices=['auto', 'cuda', 'mps', 'cpu'])
    parser.add_argument('--no-cuda', action='store_true', help='force CPU training')
    parser.add_argument('--workers', type=int, default=2, help='data loader workers')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output-dir', default='results')
    parser.add_argument('--plot', action='store_true', help='save embedding and loss plots')
    parser.add_argument('--quiet', action='store_true', help='no progress bars')
    args = parser.parse_args(argv)

    spl = SPL_DEFAULTS[args.dataset]
    for i, name in enumerate(['spl_per_cluster', 'spl_gamma', 'spl_beta1', 'spl_beta2']):
        if getattr(args, name) is None:
            setattr(args, name, spl[i])
    if args.dataset == 'svhn':
        # parameters from https://arxiv.org/pdf/1605.07146.pdf
        args.learning_rate1 = 0.01
        args.dropout_rate = 0.4
    if args.model != 'wideresnet':
        args.dropout_rate = 0.0
    if args.lr_milestones is None:
        args.lr_milestones = [80, 120] if args.dataset == 'svhn' else [60, 120, 160]
    return args


def get_device(args):
    if args.no_cuda or args.device == 'cpu':
        return torch.device('cpu')
    if args.device in ('auto', 'cuda') and torch.cuda.is_available():
        return torch.device('cuda')
    if args.device in ('auto', 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    if args.device != 'auto':
        print('Requested device %s is not available, falling back to CPU' % args.device)
    return torch.device('cpu')


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_targets(dataset):
    for name in ('targets', 'labels'):
        if hasattr(dataset, name):
            t = getattr(dataset, name)
            return t.cpu().numpy() if torch.is_tensor(t) else np.asarray(t)
    raise AttributeError('dataset has no targets')


def build_datasets(args):
    """Returns train set, train set with test-time transform (for loss and
    embedding passes), test set, number of classes, channels, image size."""
    root = args.data_dir
    if args.dataset in ['mnist', 'fashionmnist']:
        mean_std = ((0.1307,), (0.3081,))
        channels, size, num_classes = 1, 28, 10
    elif args.dataset == 'svhn':
        mean_std = ([x / 255.0 for x in [109.9, 109.7, 113.8]], [x / 255.0 for x in [50.1, 50.6, 50.8]])
        channels, size, num_classes = 3, 32, 10
    elif args.dataset in ['cifar10', 'cifar100']:
        mean_std = ([x / 255.0 for x in [125.3, 123.0, 113.9]], [x / 255.0 for x in [63.0, 62.1, 66.7]])
        channels, size, num_classes = 3, 32, 10 if args.dataset == 'cifar10' else 100
    else:
        mean_std = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        channels, size, num_classes = 3, 64, 200
    normalize = transforms.Normalize(*mean_std)

    train_transform = []
    if args.data_augmentation:
        train_transform.append(transforms.RandomCrop(size, padding=size // 8))
        if args.dataset not in ['mnist', 'svhn']:
            # Flipping digits changes their meaning.
            train_transform.append(transforms.RandomHorizontalFlip())
    train_transform = transforms.Compose(train_transform + [transforms.ToTensor(), normalize])
    test_transform = transforms.Compose([transforms.ToTensor(), normalize])

    if args.dataset in ['mnist', 'fashionmnist', 'cifar10', 'cifar100']:
        cls = {'mnist': datasets.MNIST, 'fashionmnist': datasets.FashionMNIST,
               'cifar10': datasets.CIFAR10, 'cifar100': datasets.CIFAR100}[args.dataset]
        train_dataset = cls(root=root, train=True, transform=train_transform, download=True)
        test_dataset = cls(root=root, train=False, transform=test_transform, download=True)
    elif args.dataset == 'svhn':
        train_dataset = datasets.SVHN(root=root, split='train', transform=train_transform, download=True)
        extra_dataset = datasets.SVHN(root=root, split='extra', transform=train_transform, download=True)
        # Combine both training splits, as is common practice for SVHN
        train_dataset.data = np.concatenate([train_dataset.data, extra_dataset.data], axis=0)
        train_dataset.labels = np.concatenate([train_dataset.labels, extra_dataset.labels], axis=0)
        test_dataset = datasets.SVHN(root=root, split='test', transform=test_transform, download=True)
    else:
        # Expects tiny-imagenet-200 with val/ reorganized into class folders.
        train_dataset = datasets.ImageFolder(os.path.join(root, 'tiny-imagenet-200', 'train'),
                                             transform=train_transform)
        test_dataset = datasets.ImageFolder(os.path.join(root, 'tiny-imagenet-200', 'val'),
                                            transform=test_transform)

    train_eval_dataset = copy.copy(train_dataset)
    train_eval_dataset.transform = test_transform
    return train_dataset, train_eval_dataset, test_dataset, num_classes, channels, size


def build_model(name, num_outputs, channels, size, args):
    if name.startswith('resnet'):
        ctor = {'resnet18': PreActResNet18, 'resnet34': PreActResNet34, 'resnet50': PreActResNet50,
                'resnet101': PreActResNet101, 'resnet152': PreActResNet152}[name]
        return ctor(channels=channels, num_classes=num_outputs)
    if name == 'vgg':
        return VGG(depth=16, num_classes=num_outputs, channels=channels)
    if name == 'wideresnet':
        if args.dataset == 'svhn':
            return Wide_ResNet(depth=16, widen_factor=8, dropout_rate=args.dropout_rate,
                               num_classes=num_outputs, channels=channels)
        return Wide_ResNet(depth=28, widen_factor=10, dropout_rate=args.dropout_rate,
                           num_classes=num_outputs, channels=channels)
    if name == 'lenet':
        return LeNet(num_outputs, channels=channels, image_size=size)
    if name == 'magnetlenet':
        return MagnetLeNet(num_outputs, channels=channels, image_size=size)
    if name == 'magnetfashion':
        return FashionSimpleNet(num_outputs, channels=channels, image_size=size)
    raise ValueError(name)


@torch.no_grad()
def test(cnn, loader, device):
    cnn.eval()    # Change model to 'eval' mode (BN uses moving mean/var).
    correct = 0
    total = 0
    test_loss = 0.
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        pred, _ = cnn(images)
        test_loss += F.cross_entropy(pred, labels, reduction='sum').item()
        correct += (pred.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    cnn.train()
    return correct / total, test_loss / total


@torch.no_grad()
def nearest_centroid_accuracy(net, loader, builder, device):
    """Test accuracy of the embedding when each test example takes the class
    of its nearest k-means centroid (a cheap check that the embedding learns)."""
    reps = compute_reps(net, loader, device)
    labels = get_targets(loader.dataset)
    d2 = ((reps[:, None, :] - builder.centroids[None, :, :]) ** 2).sum(axis=2)
    pred = builder.get_class_ind(d2.argmin(axis=1))
    return float((pred == labels).mean())


class Embedding(object):
    """Embedding CNN trained with the magnet loss (Algorithm 1)."""

    def __init__(self, args, net, train_dataset, train_eval_loader, test_loader, labels, device,
                 logger=None):
        self.args = args
        self.net = net.to(device)
        self.device = device
        self.train_dataset = train_dataset
        self.train_eval_loader = train_eval_loader
        self.test_loader = test_loader
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=args.learning_rate2)
        self.loss_fn = MagnetLoss(alpha=args.alpha)
        self.builder = ClusterBatchBuilder(labels, args.k, args.m, args.d, seed=args.seed)
        self.iters = 0
        self.losses = []
        self.logger = logger
        self.refresh()

    def refresh(self):
        """Re-index the training set with k-means on the current embedding."""
        reps = compute_reps(self.net, self.train_eval_loader, self.device)
        self.builder.update_clusters(reps, max_iter=self.args.max_iter)
        return reps

    def train(self, n_iters, quiet=False):
        self.net.train()
        a = self.args
        bar = tqdm(range(n_iters), desc='embedding', disable=quiet, leave=False)
        chunk = []
        for _ in bar:
            idx, batch_classes = self.builder.gen_batch()
            images = torch.stack([self.train_dataset[i][0] for i in idx]).to(self.device)
            emb, _ = self.net(images)
            loss, example_losses = self.loss_fn(emb, batch_classes, a.m, a.d, a.alpha)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            self.builder.update_losses(idx, example_losses)

            self.iters += 1
            self.losses.append(loss.item())
            chunk.append(loss.item())
            bar.set_postfix(magnetloss='%.3f' % np.mean(chunk[-100:]))
            if a.refresh_interval and self.iters % a.refresh_interval == 0:
                self.refresh()
                self.log(np.mean(chunk))
        return float(np.mean(chunk)) if chunk else float('nan')

    def train_and_refresh(self, n_iters, quiet=False):
        """Train, then make sure the cluster index reflects the final weights."""
        mean_loss = self.train(n_iters, quiet=quiet)
        if not self.args.refresh_interval or self.iters % self.args.refresh_interval != 0:
            self.refresh()
            self.log(mean_loss)
        return mean_loss

    def log(self, mean_loss):
        acc = nearest_centroid_accuracy(self.net, self.test_loader, self.builder, self.device)
        print('  embedding iter %d: magnet loss %.4f, nearest-centroid test acc %.4f'
              % (self.iters, mean_loss, acc), flush=True)
        if self.logger is not None:
            self.logger.writerow({'iteration': self.iters, 'magnet_loss': '%.5f' % mean_loss,
                                  'centroid_test_acc': '%.5f' % acc})
        return acc


def make_output(args, mode):
    out_dir = os.path.join(args.output_dir, mode)
    os.makedirs(out_dir, exist_ok=True)
    i = 0
    while os.path.isfile(os.path.join(out_dir, '%s_%s_log_%d.csv' % (args.dataset, mode, i))):
        i += 1
    return os.path.join(out_dir, '%s_%s' % (args.dataset, mode)), i


def run_student(args, mode, cnn, train_dataset, train_eval_loader, test_loader, device,
                builder=None, embedding=None):
    """Train the student CNN with random sampling or self-paced selection."""
    prefix, run_id = make_output(args, mode)
    logger = CSVLogger('%s_log_%d.csv' % (prefix, run_id),
                       ['epoch', 'updates', 'n_selected', 'train_acc', 'train_loss',
                        'test_acc', 'test_loss', 'lr', 'time'], args)
    cnn = cnn.to(device)
    optimizer = torch.optim.SGD(cnn.parameters(), lr=args.learning_rate1, momentum=0.9,
                                nesterov=True, weight_decay=args.weight_decay)
    n_train = len(train_dataset)
    full_epoch_steps = math.ceil(n_train / args.batch_size)
    milestones = [int(m * full_epoch_steps) for m in args.lr_milestones]

    # Epoch 0 always uses the whole (shuffled) training set; SPL then selects.
    sampler = SubsetRandomSampler(np.arange(n_train))
    loader_kw = dict(num_workers=args.workers, pin_memory=device.type == 'cuda',
                     persistent_workers=args.workers > 0)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=sampler, **loader_kw)

    per_cluster, gamma = args.spl_per_cluster, args.spl_gamma
    updates = 0
    start = time.time()
    for epoch in range(args.epochs):
        cnn.train()
        loss_sum, correct, total = 0., 0, 0
        bar = tqdm(train_loader, desc='epoch %d' % epoch, disable=args.quiet, leave=False)
        for images, labels in bar:
            lr = args.learning_rate1
            if args.en_scheduler:
                lr *= 0.1 ** sum(updates >= m for m in milestones)
            for group in optimizer.param_groups:
                group['lr'] = lr
            images, labels = images.to(device), labels.to(device)
            pred, _ = cnn(images)
            loss = F.cross_entropy(pred, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loss_sum += loss.item() * labels.size(0)
            correct += (pred.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
            updates += 1
            bar.set_postfix(xentropy='%.3f' % (loss_sum / total), acc='%.3f' % (correct / total))
            if args.max_updates and updates >= args.max_updates:
                break

        test_acc, test_loss = test(cnn, test_loader, device)
        row = {'epoch': epoch, 'updates': updates, 'n_selected': len(sampler.indices),
               'train_acc': '%.5f' % (correct / total), 'train_loss': '%.5f' % (loss_sum / total),
               'test_acc': '%.5f' % test_acc, 'test_loss': '%.5f' % test_loss,
               'lr': lr, 'time': '%.1f' % (time.time() - start)}
        logger.writerow(row)
        print('[%s] epoch %d updates %d selected %d | train loss %.4f acc %.4f | '
              'test loss %.4f acc %.4f | %.0fs'
              % (mode, epoch, updates, len(sampler.indices), loss_sum / total, correct / total,
                 test_loss, test_acc, time.time() - start), flush=True)
        if args.max_updates and updates >= args.max_updates:
            break

        if builder is not None:
            if embedding is not None:
                # Keep training the embedding alongside the student, then take
                # the clusters of the updated embedding (Algorithm 2, step 6).
                remaining = args.embed_iters - embedding.iters
                n_iters = min(args.embed_iters_per_epoch, max(remaining, 0))
                if n_iters > 0:
                    embedding.train_and_refresh(n_iters, quiet=args.quiet)
            # Rank every training example by its loss under the current student.
            losses = compute_losses(cnn, train_eval_loader, device)
            n_select = min(n_train, int(round(per_cluster * builder.n_clusters)))
            sampler.indices = spld_select(losses, builder.cluster_assignments, n_select, gamma)
            # Increase the learning pace.
            per_cluster *= (1 + args.spl_beta1)
            gamma *= (1 + args.spl_beta2)

    logger.close()
    return test_acc


def main(argv=None):
    args = get_args(argv)
    device = get_device(args)
    seed_everything(args.seed)
    print(args)
    print('device:', device)

    train_dataset, train_eval_dataset, test_dataset, num_classes, channels, size = build_datasets(args)
    labels = get_targets(train_dataset)
    eval_kw = dict(batch_size=500, shuffle=False, num_workers=args.workers,
                   persistent_workers=args.workers > 0)
    train_eval_loader = DataLoader(train_eval_dataset, **eval_kw)
    test_loader = DataLoader(test_dataset, **eval_kw)

    if args.embed_iters is None:
        if args.dataset == 'svhn':
            args.embed_iters = 8000
        else:
            args.embed_iters = EMBED_EPOCHS[args.dataset] * math.ceil(len(train_dataset) / (args.m * args.d))

    if args.random:
        cnn = build_model(args.model, num_classes, channels, size, args)
        run_student(args, 'random', cnn, train_dataset, train_eval_loader, test_loader, device)

    elif args.spld:
        cnn = build_model(args.model, num_classes, channels, size, args).to(device)
        # SPLD baseline: fixed clusters of the student's initial outputs.
        builder = ClusterBatchBuilder(labels, args.k, args.m, args.d, seed=args.seed)
        builder.update_clusters(compute_reps(cnn, train_eval_loader, device), max_iter=args.max_iter)
        run_student(args, 'spld', cnn, train_dataset, train_eval_loader, test_loader, device,
                    builder=builder)

    else:
        mode = 'magnet' if args.magnet else 'spladvise'
        prefix, run_id = make_output(args, mode + '_embedding')
        magnet_logger = CSVLogger('%s_log_%d.csv' % (prefix, run_id),
                                  ['iteration', 'magnet_loss', 'centroid_test_acc'], args)
        shallow_net = build_model(args.shallow_model, args.embedding_dim, channels, size, args)
        embedding = Embedding(args, shallow_net, train_dataset, train_eval_loader, test_loader,
                              labels, device, logger=magnet_logger)
        if args.magnet or args.embed_iters_per_epoch == 0:
            warmup = args.embed_iters
        else:
            warmup = min(args.embed_warmup_iters, args.embed_iters)
        embedding.train_and_refresh(warmup, quiet=args.quiet)

        if args.spladvise:
            cnn = build_model(args.model, num_classes, channels, size, args)
            run_student(args, 'spladvise', cnn, train_dataset, train_eval_loader, test_loader,
                        device, builder=embedding.builder, embedding=embedding)

        if args.plot:
            n_plot = 8000
            reps = compute_reps(embedding.net, train_eval_loader, device)
            plot_embedding(reps[:n_plot], labels[:n_plot], '%s_embedding_%d' % (prefix, run_id))
            plot_smooth(embedding.losses, '%s_batch_losses_%d' % (prefix, run_id))
        magnet_logger.close()


if __name__ == '__main__':
    main()
