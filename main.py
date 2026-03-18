from __future__ import print_function
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
import os

# ---- Argument Parsing ----
parser = argparse.ArgumentParser(description='Traffic Sign Recognition')
parser.add_argument('--data', type=str, default='data', metavar='D',
                    help='folder where data will be stored')
parser.add_argument('--batch-size', type=int, default=50, metavar='B',
                    help='input batch size for training (default: 50)')
parser.add_argument('--epochs', type=int, default=100, metavar='N',
                    help='number of epochs to train (default: 100)')
parser.add_argument('--lr', type=float, default=1e-3, metavar='LR',
                    help='learning rate base for AdamW (default: 1e-3)')
parser.add_argument('--seed', type=int, default=1, metavar='S',
                    help='random seed (default: 1)')
parser.add_argument('--log-interval', type=int, default=10, metavar='N',
                    help='how many batches to wait before logging training status')
parser.add_argument('--resume', action='store_true', default=False,
                    help='resume training from checkpoint')
parser.add_argument('--model-path', type=str, default='', metavar='MP',
                    help='path to model checkpoint to resume from')
args = parser.parse_args()


# ---- Focal Loss ----
class FocalLoss(nn.Module):
    """
    Focal Loss để giải quyết mất cân bằng dữ liệu (class imbalance) trên GTSRB.
    Tự động down-weight các mẫu dễ (easy examples, đa số) và tập trung
    vào các mẫu khó (hard examples, thiểu số).
    Lin et al. (2017) - Focal Loss for Dense Object Detection.
    """
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        # inputs: raw logits (batch, nclasses)
        # targets: class indices
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        return focal_loss.sum()


def validation(model, val_loader, device, criterion):
    model.eval()
    validation_loss = 0.0
    correct = 0
    with torch.no_grad():
        for data, target in val_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)  # raw logits
            validation_loss += criterion(output, target).item() * data.size(0)
            pred = output.data.max(1, keepdim=True)[1]
            correct += pred.eq(target.data.view_as(pred)).cpu().sum()
    validation_loss /= len(val_loader.dataset)
    acc = 100. * correct / len(val_loader.dataset)
    print('\nValidation set: Average loss: {:.4f}, Accuracy: {}/{} ({:.2f}%)\n'.format(
        validation_loss, correct, len(val_loader.dataset), acc))
    return validation_loss


def train(epoch, model, train_loader, optimizer, scheduler, device, log_interval, criterion):
    model.train()
    correct = 0
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)  # raw logits
        pred = output.data.max(1, keepdim=True)[1]
        correct += pred.eq(target.data.view_as(pred)).cpu().sum()
        loss = criterion(output, target)
        loss.backward()
        # Gradient Clipping để bảo vệ STN khỏi bùng nổ gradient
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        # OneCycleLR cập nhật theo từng batch, không phải epoch
        scheduler.step()
        if batch_idx % log_interval == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, batch_idx * len(data), len(train_loader.dataset),
                100. * batch_idx / len(train_loader), loss.item()))
    acc = 100. * correct / len(train_loader.dataset)
    return float(acc)


if __name__ == '__main__':
    # ---- Determinism ----
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # ---- Device Setup ----
    cuda = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")
    print(f"Using device: {device}")

    # ---- Data Transforms (import từ data.py) ----
    from data import data_transforms, val_transforms

    # ---- Data Loading (GTSRB via torchvision) ----
    os.makedirs(args.data, exist_ok=True)

    print("Loading GTSRB training data...")
    train_dataset = datasets.GTSRB(
        root=args.data,
        split='train',
        transform=data_transforms,    # Train: CLAHE + RandAugment
        download=True
    )

    print("Loading GTSRB test data...")
    val_dataset = datasets.GTSRB(
        root=args.data,
        split='test',
        transform=val_transforms,     # Test: chỉ CLAHE, không RandAugment
        download=True
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batch_size, shuffle=True, num_workers=0)

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=args.batch_size, shuffle=False, num_workers=0)

    print(f"Train samples: {len(train_dataset)}, Val/Test samples: {len(val_dataset)}")

    # ---- Model ----
    from model import Net
    model = Net()
    model = model.to(device)

    if args.resume and args.model_path:
        print(f"Loading checkpoint from {args.model_path}")
        state_dict = torch.load(args.model_path, map_location=device)
        model.load_state_dict(state_dict)

    # ---- Focal Loss ----
    criterion = FocalLoss(alpha=0.25, gamma=2.0)

    # ---- Optimizer: AdamW với Decoupled Weight Decay ----
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)

    # ---- Scheduler: OneCycleLR (Super-Convergence) ----
    steps_per_epoch = len(train_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=5e-3,
        steps_per_epoch=steps_per_epoch,
        epochs=args.epochs,
        pct_start=0.3,             # 30% warm-up
        anneal_strategy='cos',
        div_factor=10.0,
        final_div_factor=1e4
    )

    # ---- Main Training Loop ----
    step = 10
    s1 = []
    s2 = []
    temp = float('inf')

    for epoch in range(1, args.epochs + 1):
        tran_acc = train(epoch, model, train_loader, optimizer, scheduler,
                         device, args.log_interval, criterion)
        val_loss = validation(model, val_loader, device, criterion)
        if epoch % step == 0:
            print(f"Epoch {epoch} - Train Acc: {tran_acc:.2f}%, Val Loss: {val_loss:.4f}")
            s1.append(tran_acc)
            s2.append(val_loss)
        if val_loss < temp:
            temp = val_loss
            model_file = f'model_{epoch}.pth'
            torch.save(model.state_dict(), model_file)
            print(f'\nSaved model to {model_file}.')

    print("Training complete!")
