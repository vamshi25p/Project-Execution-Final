import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import cv2
import numpy as np
import pandas as pd
import argparse

# GATv2 Layer (Pure PyTorch)


class GATv2Layer(nn.Module):
    def __init__(self, in_features, out_features, heads=4, dropout=0.2):
        super().__init__()
        self.heads = heads
        self.dropout = dropout
        self.W = nn.Linear(in_features, out_features * heads)
        self.attn = nn.Sequential(
            nn.Linear(2 * out_features, 1),
            nn.LeakyReLU(0.2)
        )

    def forward(self, x, edge_index):
        N = x.size(0)
        x = self.W(x).view(N, self.heads, -1)

        row, col = edge_index
        x_cat = torch.cat([x[row], x[col]], dim=-1)
        alpha = F.softmax(self.attn(x_cat).squeeze(-1), dim=0)
        alpha = F.dropout(alpha, self.dropout, self.training)

        out = torch.zeros_like(x)
        for h in range(self.heads):
            out[:, h] = torch.zeros_like(x[:, h])
            out[:, h].index_add_(0, row, x[col, h] * alpha[:, h].unsqueeze(-1))

        return out.mean(dim=1)

# Model Architecture


class DRModel(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.cnn = models.densenet121(pretrained=True)
        self.features = nn.Sequential(*list(self.cnn.features.children()))

        self.gat1 = GATv2Layer(1024, 512)
        self.gat2 = GATv2Layer(512, 256)

        self.fc = nn.Sequential(
            nn.Linear(1024 + 256, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )  # Added closing parenthesis here

        # Moved this line after the fc definition
        self.edge_index = self._create_grid_edges(7, 7).to(
            'cuda' if torch.cuda.is_available() else 'cpu')

    def _create_grid_edges(self, h, w):
        idx = torch.arange(h * w).view(h, w)
        edges = []
        for i in range(h):
            for j in range(w):
                if i > 0:
                    edges.append([idx[i, j], idx[i-1, j]])
                if j > 0:
                    edges.append([idx[i, j], idx[i, j-1]])
                if i < h-1:
                    edges.append([idx[i, j], idx[i+1, j]])
                if j < w-1:
                    edges.append([idx[i, j], idx[i, j+1]])
        return torch.tensor(edges).t().contiguous()

    def forward(self, x):
        batch_size = x.size(0)
        cnn_feats = self.features(x).view(
            batch_size, 1024, -1).permute(0, 2, 1)

        # Graph Processing
        node_feats = cnn_feats.reshape(-1, 1024)
        edge_index = torch.cat(
            [self.edge_index + i*49 for i in range(batch_size)], dim=1)

        gat_feats = F.elu(self.gat1(node_feats, edge_index))
        gat_feats = F.elu(self.gat2(gat_feats, edge_index)
                          ).view(batch_size, 49, -1)

        # Fusion
        combined = torch.cat([
            torch.mean(cnn_feats, dim=1),
            torch.max(gat_feats, dim=1)[0]
        ], dim=1)

        return self.fc(combined)

# Dataset


class APTOSDataset(Dataset):
    def __init__(self, root_dir, csv_name, img_dir, transform=None):
        self.data = pd.read_csv(os.path.join(root_dir, csv_name))
        self.img_dir = os.path.join(root_dir, img_dir)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path = os.path.join(
            self.img_dir, self.data.iloc[idx]['id_code'] + '.png')
        image = Image.open(img_path).convert('RGB')
        label = self.data.iloc[idx]['diagnosis']

        # CLAHE Preprocessing
        img_array = np.array(image)
        lab = cv2.cvtColor(img_array, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl, a, b))
        enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)
        image = Image.fromarray(enhanced)

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.long)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', type=str,
                        default=os.environ['SM_CHANNEL_TRAIN'])
    parser.add_argument('--val', type=str,
                        default=os.environ['SM_CHANNEL_VAL'])
    parser.add_argument('--model-dir', type=str,
                        default=os.environ['SM_MODEL_DIR'])
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=0.0001)
    args = parser.parse_args()

    # Initialize
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = DRModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    # Data Transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Datasets
    train_dataset = APTOSDataset(
        root_dir=args.train,
        csv_name='train_1.csv',
        img_dir='train_images',
        transform=transform
    )
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True)

    # Training
    for epoch in range(args.epochs):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        print(f'Epoch {epoch+1}/{args.epochs}, Loss: {loss.item():.4f}')

    # Save Model
    torch.save(model.state_dict(), os.path.join(args.model_dir, 'model.pth'))


if __name__ == '__main__':
    main()
