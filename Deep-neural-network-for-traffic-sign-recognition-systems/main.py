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
parser.add_argument('--lr', type=float, default=0.01, metavar='LR',
                    help='learning rate (default: 0.01)')
parser.add_argument('--seed', type=int, default=1, metavar='S',
                    help='random seed (default: 1)')
parser.add_argument('--log-interval', type=int, default=10, metavar='N',
                    help='how many batches to wait before logging training status')
parser.add_argument('--resume', action='store_true', default=False,
                    help='resume training from checkpoint')
parser.add_argument('--model-path', type=str, default='', metavar='MP',
                    help='path to model checkpoint to resume from')
args = parser.parse_args()


def validation(model, val_loader, device):
    model.eval()
    validation_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in val_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            validation_loss += F.nll_loss(output, target, reduction='sum').item()
            pred = output.data.max(1, keepdim=True)[1]
            correct += pred.eq(target.data.view_as(pred)).cpu().sum()
    validation_loss /= len(val_loader.dataset)
    acc = 100. * correct / len(val_loader.dataset)
    print('\nValidation set: Average loss: {:.4f}, Accuracy: {}/{} ({:.2f}%)\n'.format(
        validation_loss, correct, len(val_loader.dataset), acc))
    return validation_loss


def train(epoch, model, train_loader, optimizer, device, log_interval):
    model.train()
    correct = 0
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        pred = output.data.max(1, keepdim=True)[1]
        correct += pred.eq(target.data.view_as(pred)).cpu().sum()
        loss = F.nll_loss(output, target)
        loss.backward()
        optimizer.step()
        if batch_idx % log_interval == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, batch_idx * len(data), len(train_loader.dataset),
                100. * batch_idx / len(train_loader), loss.item()))
    acc = 100. * correct / len(train_loader.dataset)
    return float(acc)


if __name__ == '__main__':
    torch.manual_seed(args.seed)

    # ---- Device Setup ----
    cuda = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")
    print(f"Using device: {device}")

    # ---- Data Transforms ----
    data_transforms = transforms.Compose([
        transforms.Resize((48, 48)),
        transforms.ToTensor(),
        transforms.Normalize((0.3337, 0.3064, 0.3171), (0.2672, 0.2564, 0.2629))
    ])

    # ---- Data Loading (GTSRB via torchvision) ----
    os.makedirs(args.data, exist_ok=True)

    print("Loading GTSRB training data...")
    train_dataset = datasets.GTSRB(
        root=args.data,
        split='train',
        transform=data_transforms,
        download=True
    )

    print("Loading GTSRB test data...")
    val_dataset = datasets.GTSRB(
        root=args.data,
        split='test',
        transform=data_transforms,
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

    # ---- Optimizer ----
    optimizer = optim.ASGD(model.parameters(), lr=args.lr, lambd=0.0001, alpha=0.75,
                           t0=1000000.0, weight_decay=0.0001)

    # ---- Main Training Loop ----
    step = 10
    s1 = []
    s2 = []
    temp = float('inf')

    for epoch in range(1, args.epochs + 1):
        tran_acc = train(epoch, model, train_loader, optimizer, device, args.log_interval)
        val_loss = validation(model, val_loader, device)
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
