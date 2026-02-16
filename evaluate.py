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
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, classification_report
import warnings

# Suppress potential warnings from models or libraries
warnings.filterwarnings("ignore")

# --- Copy necessary definitions from your training script ---

# GATv2 Layer (Pure PyTorch)


class GATv2Layer(nn.Module):
    def __init__(self, in_features, out_features, heads=4, dropout=0.2):
        super().__init__()
        self.heads = heads
        self.dropout = dropout  # Dropout is applied during training only by default
        self.W = nn.Linear(in_features, out_features * heads)
        self.attn = nn.Sequential(
            nn.Linear(2 * out_features, 1),
            nn.LeakyReLU(0.2)
        )

    def forward(self, x, edge_index):
        N = x.size(0)
        x = self.W(x).view(N, self.heads, -1)

        row, col = edge_index
        # Ensure indices are within bounds (important if batch size changes graph structure)
        # Note: This assumes edge_index is correctly adjusted for the batch
        x_row = x[row]
        x_col = x[col]
        x_cat = torch.cat([x_row, x_col], dim=-1)

        # Attention mechanism
        attn_lin_input = x_cat  # Shape: [num_edges, heads, 2 * out_features]
        # Shape: [num_edges, heads]
        attn_scores = self.attn(attn_lin_input).squeeze(-1)

        # Corrected Softmax and Dropout
        # Softmax needs to be applied per node based on incoming edges.
        # This requires scatter_softmax or similar for efficiency.
        # For simplicity here, approximating with dim=0 softmax (less accurate graph-wise)
        # A proper implementation would use PyTorch Geometric's GATv2Conv or manual scatter ops.
        # Using dim=0 as in training code for consistency, but be aware of limitations.
        alpha = F.softmax(attn_scores, dim=0)
        # Dropout uses self.training flag
        alpha = F.dropout(alpha, self.dropout, self.training)

        # Aggregation
        out = torch.zeros_like(x)  # Shape: [N, heads, out_features]
        # Use index_add for sparse aggregation
        # Ensure alpha has the correct shape for broadcasting
        # Features of source nodes for edges (col -> row)
        source_nodes_features = x[col]
        weighted_features = source_nodes_features * \
            alpha.unsqueeze(-1)  # Element-wise multiplication

        # Aggregate features for each node (row)
        # Add features from source nodes (col) to target nodes (row)
        out.index_add_(0, row, weighted_features)

        # If using mean aggregation across heads
        return out.mean(dim=1)

# Model Architecture


class DRModel(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        # Load DenseNet, ensuring weights='DEFAULT' for the latest pretrained weights
        self.cnn = models.densenet121(
            weights=models.DenseNet121_Weights.DEFAULT)
        self.features = nn.Sequential(*list(self.cnn.features.children()))

        # Freeze CNN layers if desired (common during fine-tuning evaluation)
        # for param in self.features.parameters():
        #     param.requires_grad = False

        self.gat1 = GATv2Layer(1024, 512)
        self.gat2 = GATv2Layer(512, 256)

        self.fc = nn.Sequential(
            nn.Linear(1024 + 256, 512),
            nn.ReLU(),
            # Dropout is automatically handled by model.eval()
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

        # Create edge index once, move later based on device
        self._grid_edges = self._create_grid_edges(7, 7)
        self.edge_index = None  # Will be moved to device in forward

    def _create_grid_edges(self, h, w):
        idx = torch.arange(h * w).view(h, w)
        edges = []
        nodes = h * w
        for r in range(h):
            for c in range(w):
                node_idx = r * w + c
                # Connect to up, down, left, right neighbors
                if r > 0:
                    edges.append([node_idx, (r - 1) * w + c])  # Up
                if r < h - 1:
                    edges.append([node_idx, (r + 1) * w + c])  # Down
                if c > 0:
                    edges.append([node_idx, r * w + (c - 1)])  # Left
                if c < w - 1:
                    edges.append([node_idx, r * w + (c + 1)])  # Right
        # Consider adding self-loops if needed by GAT implementation
        # for i in range(nodes): edges.append([i, i])
        return torch.tensor(edges, dtype=torch.long).t().contiguous()

    def forward(self, x):
        batch_size = x.size(0)
        device = x.device  # Get device from input tensor

        # Move edge_index to the correct device if not already done
        if self.edge_index is None or self.edge_index.device != device:
            self.edge_index = self._grid_edges.to(device)

        # CNN Feature Extraction
        cnn_feats = self.features(x)  # Output shape: [batch_size, 1024, 7, 7]
        cnn_feats_flat = cnn_feats.view(
            batch_size, 1024, -1).permute(0, 2, 1)  # [batch_size, 49, 1024]

        # Graph Processing
        num_nodes_per_graph = 49
        total_nodes = batch_size * num_nodes_per_graph
        node_feats = cnn_feats_flat.reshape(
            total_nodes, 1024)  # [batch_size * 49, 1024]

        # Adjust edge_index for the batch
        row, col = self.edge_index
        rows, cols = [], []
        for i in range(batch_size):
            offset = i * num_nodes_per_graph
            rows.append(row + offset)
            cols.append(col + offset)
        batch_edge_index = torch.stack(
            [torch.cat(rows), torch.cat(cols)], dim=0)

        # Apply GAT layers
        # Ensure edge_index is passed correctly
        gat_feats1 = F.elu(self.gat1(node_feats, batch_edge_index))
        # Output: [total_nodes, 256]
        gat_feats2 = F.elu(self.gat2(gat_feats1, batch_edge_index))

        # Reshape GAT features back to batch format
        gat_feats_batch = gat_feats2.view(
            batch_size, num_nodes_per_graph, -1)  # [batch_size, 49, 256]

        # Global Average Pooling for CNN features
        cnn_pooled = torch.mean(cnn_feats_flat, dim=1)  # [batch_size, 1024]

        # Global Max Pooling for GAT features
        gat_pooled = torch.max(gat_feats_batch, dim=1)[0]  # [batch_size, 256]

        # Fusion
        # [batch_size, 1024 + 256]
        combined = torch.cat([cnn_pooled, gat_pooled], dim=1)

        # Final Classification
        out = self.fc(combined)
        return out


# Dataset
class APTOSDataset(Dataset):
    def __init__(self, root_dir, csv_name, img_dir_relative, transform=None, is_test=False):
        self.data_path = os.path.join(root_dir, csv_name)
        self.img_dir = os.path.join(root_dir, img_dir_relative)
        self.transform = transform
        self.is_test = is_test  # Flag to check if labels are expected

        try:
            self.data = pd.read_csv(self.data_path)
            # Check if essential columns exist
            if 'id_code' not in self.data.columns:
                raise ValueError("CSV file must contain 'id_code' column.")
            if not self.is_test and 'diagnosis' not in self.data.columns:
                raise ValueError(
                    "Training/Validation CSV must contain 'diagnosis' column.")

        except FileNotFoundError:
            print(f"Error: CSV file not found at {self.data_path}")
            raise
        except ValueError as e:
            print(f"Error: {e}")
            raise

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_name = self.data.iloc[idx]['id_code'] + '.png'
        img_path = os.path.join(self.img_dir, img_name)

        try:
            image = Image.open(img_path).convert('RGB')
        except FileNotFoundError:
            print(f"Error: Image file not found at {img_path}")
            # Return None or raise error, depending on how you want to handle missing files
            # Returning dummy data might skew results, raising is safer
            raise FileNotFoundError(f"Image file not found: {img_path}")

        # --- CLAHE Preprocessing ---
        img_array = np.array(image)
        if img_array.ndim == 2:  # Grayscale image
            img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
        elif img_array.shape[2] == 4:  # RGBA image
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)

        lab = cv2.cvtColor(img_array, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl, a, b))
        enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)
        image = Image.fromarray(enhanced)
        # --- End CLAHE ---

        if self.transform:
            image = self.transform(image)

        # Get label if not in test mode (or if test CSV has labels)
        if not self.is_test or 'diagnosis' in self.data.columns:
            label = self.data.iloc[idx]['diagnosis']
            label_tensor = torch.tensor(label, dtype=torch.long)
            return image, label_tensor
        else:
            # If it's test mode and no labels, return image and maybe image ID
            return image, img_name  # Or just image, depending on need


def evaluate_model(args):
    """Loads the model and evaluates it on the test dataset."""

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # --- Data Transforms (use the same as validation/test, without augmentation) ---
    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # --- Dataset and DataLoader ---
    try:
        # Adjust relative paths as needed based on where evaluate.py is run from
        test_dataset = APTOSDataset(
            root_dir=args.data_dir,
            csv_name='test.csv',
            img_dir_relative='test_images/test_images',  # Relative path within data_dir
            transform=eval_transform,
            is_test=True  # Set flag
        )
    except (FileNotFoundError, ValueError) as e:
        print(f"Error initializing dataset: {e}")
        return  # Exit if dataset cannot be loaded

    # Check if the dataset returns labels (needed for evaluation metrics)
    # Peek at the first item
    try:
        first_item = test_dataset[0]
        has_labels = isinstance(first_item[1], torch.Tensor)
        if not has_labels:
            print(
                "Warning: Test dataset does not seem to provide labels. Cannot calculate evaluation metrics.")
            # Decide whether to proceed with prediction only or exit
            # return
    except Exception as e:
        print(f"Error accessing dataset item: {e}")
        return

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,  # No shuffling needed for evaluation
        num_workers=args.num_workers  # Use multiple workers if available
    )

    # --- Load Model ---
    model = DRModel(num_classes=5).to(device)
    model_path = os.path.join(args.model_dir, 'model.pth')

    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}")
        return

    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Model loaded successfully from {model_path}")
    except Exception as e:
        print(f"Error loading model state_dict: {e}")
        # This could happen if the model architecture definition here
        # doesn't exactly match the one used for saving the model.
        return

    model.eval()  # Set model to evaluation mode (disables dropout, batchnorm updates)

    # --- Evaluation Loop ---
    all_preds = []
    all_labels = []

    print("Starting evaluation...")
    with torch.no_grad():  # Disable gradient calculations
        for i, data in enumerate(test_loader):
            # Ensure data loading didn't fail and labels are present
            if not has_labels:
                # Assuming it returns (image, img_name) if no labels
                images, _ = data
            else:
                images, labels = data
                labels = labels.to(device)
                all_labels.extend(labels.cpu().numpy())

            images = images.to(device)

            outputs = model(images)
            probabilities = F.softmax(outputs, dim=1)
            predictions = torch.argmax(probabilities, dim=1)

            all_preds.extend(predictions.cpu().numpy())

            if (i + 1) % 50 == 0:  # Print progress
                print(f"  Processed batch {i+1}/{len(test_loader)}")

    print("Evaluation finished.")

    # --- Calculate and Print Metrics ---
    if not has_labels:
        print("Cannot calculate metrics as test labels are not available.")
        # Optionally save predictions to a file
        # test_ids = [item[1] for item in test_dataset] # Assuming dataset returns (img, id)
        # submission = pd.DataFrame({'id_code': test_ids, 'diagnosis': all_preds})
        # submission.to_csv('predictions.csv', index=False)
        # print("Predictions saved to predictions.csv")
        return

    if not all_labels or not all_preds:
        print("Error: No labels or predictions were collected.")
        return

    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)

    print("\n--- Evaluation Results ---")

    accuracy = accuracy_score(all_labels, all_preds)
    # Use quadratic weighted kappa for ordinal classification like DR grades
    kappa = cohen_kappa_score(all_labels, all_preds, weights='quadratic')

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Quadratic Weighted Kappa: {kappa:.4f}")

    print("\nConfusion Matrix:")
    cm = confusion_matrix(all_labels, all_preds)
    print(cm)

    print("\nClassification Report:")
    # Define target names if you know the class mapping (0-4)
    target_names = ['Class 0', 'Class 1', 'Class 2', 'Class 3', 'Class 4']
    report = classification_report(
        all_labels, all_preds, target_names=target_names)
    print(report)

    print("--- End of Report ---")


def main():
    parser = argparse.ArgumentParser(description="Evaluate DR Model")
    parser.add_argument('--data-dir', type=str, default='Dataset-APTOS-2019',
                        help='Directory containing test.csv and test_images/ folder')
    parser.add_argument('--model-dir', type=str, default='output',  # Assuming model saved in 'output' or similar
                        help='Directory where the trained model.pth is saved')
    parser.add_argument('--batch-size', type=int, default=32,  # Use a larger batch size for evaluation if memory allows
                        help='Batch size for evaluation')
    parser.add_argument('--num-workers', type=int, default=2,  # Adjust based on your system
                        help='Number of data loading workers')

    args = parser.parse_args()

    # Basic validation of paths
    if not os.path.isdir(args.data_dir):
        print(f"Error: Data directory not found at {args.data_dir}")
        return
    if not os.path.isdir(args.model_dir):
        print(f"Error: Model directory not found at {args.model_dir}")
        return

    evaluate_model(args)


if __name__ == '__main__':
    main()
