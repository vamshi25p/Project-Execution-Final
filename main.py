import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models
from torch.utils.data import Dataset, DataLoader
from torch_geometric.nn import GATv2Conv
import pandas as pd
import numpy as np
from PIL import Image
import cv2
import os
from pathlib import Path
import sys
from sklearn.metrics import cohen_kappa_score, accuracy_score
from tqdm import tqdm
import time

# ==================
# Data Preprocessing
# ==================


class APTOSDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.data = pd.read_csv(csv_file)
        self.img_dir = Path(img_dir)
        self.transform = transform
        self.valid_extensions = ['.png', '.jpg', '.jpeg']

        self._verify_files_exist()

    def _verify_files_exist(self):
        missing_files = []
        for idx in range(len(self.data)):
            img_id = self.data.iloc[idx]['id_code']
            img_path = self._find_image_file(img_id)
            if not img_path.exists():
                missing_files.append(img_id)

        if missing_files:
            print(
                f"Error: {len(missing_files)} images missing in {self.img_dir}")
            print("First 5 missing files:", missing_files[:5])
            sys.exit(1)

    def _find_image_file(self, img_id):
        for ext in self.valid_extensions:
            path = self.img_dir / f"{img_id}{ext}"
            if path.exists():
                return path
        return self.img_dir / f"{img_id}.png"

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_id = self.data.iloc[idx]['id_code']
        label = self.data.iloc[idx]['diagnosis']

        img_path = self._find_image_file(img_id)
        image = Image.open(img_path)

        # Preprocessing pipeline
        image = self.preprocess_image(np.array(image))

        if self.transform:
            image = self.transform(image)

        return image, label

    def preprocess_image(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        _, thresh = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnt = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(cnt)
        crop = img[y:y+h, x:x+w]

        lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl, a, b))
        enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)

        return Image.fromarray(enhanced)

# ==============
# Data Transforms
# ==============


train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ===============
# Model Architecture
# ===============


class DRGradingSystem(nn.Module):
    def __init__(self, num_classes=5):
        super(DRGradingSystem, self).__init__()

        self.cnn = models.densenet121(
            weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        num_ftrs = self.cnn.classifier.in_features
        self.cnn = nn.Sequential(*list(self.cnn.features.children())[:-1])

        # Reduced complexity GAT
        self.gat1 = GATv2Conv(num_ftrs, 256, heads=2, dropout=0.2)
        self.gat2 = GATv2Conv(256*2, 128, heads=1, dropout=0.2)

        self.fc = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

        self.register_buffer('edge_index', self.create_edge_index(49))

    def create_edge_index(self, num_nodes):
        edge_index = []
        for i in range(num_nodes):
            for j in range(num_nodes):
                if i != j and abs(i-j) < 7:  # Sparse connections
                    edge_index.append([i, j])
        return torch.tensor(edge_index).t().contiguous()

    def forward(self, x):
        batch_size = x.size(0)

        features = self.cnn(x)
        features = features.view(batch_size, 1024, -1).permute(0, 2, 1)
        node_features = features.reshape(-1, 1024)

        edge_indices = [self.edge_index + i*49 for i in range(batch_size)]
        edge_index = torch.cat(edge_indices, dim=1)

        x = self.gat1(node_features, edge_index)
        x = nn.functional.relu(x)
        x = self.gat2(x, edge_index)
        x = nn.functional.relu(x)

        x = x.view(batch_size, 49, -1)
        x = torch.mean(x, dim=1)

        return self.fc(x)

# ==============
# Training Setup
# ==============


def main():
    torch.multiprocessing.freeze_support()  # Windows-specific fix

    # Dataset paths
    base_path = Path("Dataset-APTOS-2019")
    train_path = Path("train_images")
    val_path = Path("val_images")
    print("Initializing datasets...")
    train_dataset = APTOSDataset(
        csv_file=base_path / "train_1.csv",
        img_dir=base_path / train_path / "train_images",
        transform=train_transform
    )

    val_dataset = APTOSDataset(
        csv_file=base_path / "valid.csv",
        img_dir=base_path / val_path / "val_images",
        transform=val_transform
    )

    print(
        f"Training images: {len(train_dataset)}, Validation images: {len(val_dataset)}")

    # Class balancing
    class_counts = np.bincount(train_dataset.data['diagnosis'])
    class_counts = np.clip(class_counts, 1, None)
    class_weights = torch.tensor(1.0 / class_counts, dtype=torch.float32)
    print("Class weights:", class_weights.numpy())

    # Data loaders
    train_loader = DataLoader(
        train_dataset, batch_size=16, shuffle=True,
        num_workers=0, persistent_workers=False
    )
    val_loader = DataLoader(
        val_dataset, batch_size=16, shuffle=False,
        num_workers=0, persistent_workers=False
    )

    # Model setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")

    model = DRGradingSystem().to(device)
    torch.compile(model, mode="reduce-overhead")  # Optimize for CPU

    # Training parameters
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 'max', patience=3, verbose=True
    )

    # Training loop
    best_kappa = 0
    patience_counter = 0

    try:
        for epoch in range(50):
            epoch_start = time.time()
            model.train()
            total_loss = 0

            # Training phase
            with tqdm(train_loader, unit="batch", desc=f"Epoch {epoch+1}/50") as pbar:
                for images, labels in pbar:
                    images, labels = images.to(device), labels.to(device)

                    optimizer.zero_grad()
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

                    total_loss += loss.item()
                    pbar.set_postfix(loss=loss.item())

            # Validation phase
            model.eval()
            val_preds = []
            val_labels = []
            with torch.no_grad(), tqdm(val_loader, unit="batch", desc="Validating") as pbar:
                for images, labels in pbar:
                    images, labels = images.to(device), labels.to(device)
                    outputs = model(images)
                    val_preds.extend(torch.argmax(outputs, 1).cpu().numpy())
                    val_labels.extend(labels.cpu().numpy())

            # Metrics
            kappa = cohen_kappa_score(
                val_labels, val_preds, weights='quadratic')
            epoch_time = time.time() - epoch_start

            print(f"\nEpoch {epoch+1} Summary:")
            print(f"  Duration: {epoch_time//60:.0f}m {epoch_time%60:.0f}s")
            print(f"  Train Loss: {total_loss/len(train_loader):.4f}")
            print(f"  Val Kappa: {kappa:.4f}")
            print(f"  Best Kappa: {best_kappa:.4f}")

            # Early stopping
            if kappa > best_kappa:
                best_kappa = kappa
                patience_counter = 0
                torch.save(model.state_dict(), 'best_model.pth')
                print("  ↳ New best model saved!")
            else:
                patience_counter += 1
                if patience_counter >= 5:
                    print("\nEarly stopping: No improvement for 5 epochs")
                    break

            scheduler.step(kappa)

            # Intermediate save
            torch.save(model.state_dict(), f'epoch_{epoch+1}_checkpoint.pth')

    except KeyboardInterrupt:
        print("\nTraining interrupted! Saving current model...")
        torch.save(model.state_dict(), 'interrupted_model.pth')

    print(f"\nTraining completed. Best validation kappa: {best_kappa:.4f}")


if __name__ == '__main__':
    main()
