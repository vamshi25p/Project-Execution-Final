import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from torch_geometric.nn import GATv2Conv
from torch_geometric.utils import grid
import pandas as pd
from PIL import Image
import os
import numpy as np
import cv2
from sklearn.metrics import (classification_report, confusion_matrix,
                             cohen_kappa_score, roc_auc_score, average_precision_score)
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
from tqdm import tqdm

# Configuration
warnings.filterwarnings("ignore")
plt.style.use('seaborn')
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.bbox'] = 'tight'
CLASS_NAMES = ['No DR', 'Mild', 'Moderate', 'Severe', 'Proliferative']

# 1. Enhanced Dataset with Error Analysis Support


class APTOSDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None, analysis_mode=False):
        self.data = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform
        # Enables saving original images for error analysis
        self.analysis_mode = analysis_mode
        self.class_weights = self._calculate_class_weights()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_name = os.path.join(
            self.img_dir, self.data.iloc[idx]['id_code'] + '.png')
        try:
            image = Image.open(img_name).convert('RGB')
            label = self.data.iloc[idx]['diagnosis']

            # Store original image for error analysis
            original_img = np.array(
                image.copy()) if self.analysis_mode else None

            # Preprocessing pipeline
            image = self._preprocess_image(np.array(image))
            if self.transform:
                image = self.transform(image)

            return image, torch.tensor(label, dtype=torch.long), original_img

        except Exception as e:
            print(f"Error loading {img_name}: {str(e)}")
            return None, None, None

    def _preprocess_image(self, img):
        """Enhanced preprocessing with adaptive CLAHE"""
        # Contrast-limited adaptive histogram equalization
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)

        # Adaptive CLAHE based on image brightness
        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8) if np.mean(l) < 100 else (16, 16))
        cl = clahe.apply(l)

        # Merge channels and convert back to RGB
        limg = cv2.merge((cl, a, b))
        enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)

        # Vessel enhancement (for proliferative cases)
        if np.mean(enhanced) < 80:  # Dark image
            green = enhanced[:, :, 1]
            enhanced[:, :, 1] = cv2.equalizeHist(green)

        return Image.fromarray(enhanced)

    def _calculate_class_weights(self):
        counts = self.data['diagnosis'].value_counts().sort_index()
        return 1. / (counts / counts.sum())

# 2. Enhanced Model Architecture


class DRGradingSystem(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()

        # Base CNN with attention
        base_model = models.densenet121(weights=None)
        self.features = nn.Sequential(
            *list(base_model.features.children())[:-1])

        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Conv2d(1024, 512, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(512, 1, kernel_size=1),
            nn.Sigmoid())

        # Graph Attention Networks
        self.gat1 = GATv2Conv(1024, 512, heads=4, dropout=0.3, edge_dim=1)
        self.gat2 = GATv2Conv(512*4, 256, heads=2, dropout=0.3, edge_dim=1)

        # Enhanced classifier
        self.classifier = nn.Sequential(
            nn.Linear(256*2, 256),
            nn.BatchNorm1d(256),
            nn.ELU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

        # Edge attributes
        self.edge_index, _ = grid(7, 7)
        self.edge_attr = torch.ones(self.edge_index.size(1), 1)  # Edge weights

    def forward(self, x):
        batch_size = x.size(0)

        # Feature extraction with attention
        features = self.features(x)
        attention = self.attention(features)
        features = features * attention

        # Prepare graph inputs
        features = features.view(batch_size, 1024, -1).permute(0, 2, 1)
        node_features = features.reshape(-1, 1024)

        # Graph processing
        edge_index = self.edge_index.to(x.device)
        edge_attr = self.edge_attr.to(x.device)
        edge_indices = [edge_index + i * 49 for i in range(batch_size)]
        edge_index = torch.cat(edge_indices, dim=1)
        edge_attr = edge_attr.repeat(batch_size)

        x = F.elu(self.gat1(node_features, edge_index, edge_attr))
        x = F.dropout(x, p=0.3, training=self.training)
        x = F.elu(self.gat2(x, edge_index, edge_attr))

        # Classification
        x = x.view(batch_size, 49, -1)
        x = torch.cat([torch.mean(x, dim=1), torch.max(x, dim=1)[0]], dim=1)
        return self.classifier(x)

# 3. Comprehensive Evaluation Suite


class DREvaluator:
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.results = {}

    def evaluate(self, dataloader):
        self.model.eval()
        true_labels, pred_labels, pred_probs = [], [], []
        misclassified = []

        with torch.no_grad():
            for images, labels, originals in tqdm(dataloader, desc="Evaluating"):
                if images is None:
                    continue

                images = images.to(self.device)
                outputs = self.model(images)
                probs = F.softmax(outputs, dim=1)
                _, preds = torch.max(outputs, 1)

                # Store predictions
                true_labels.extend(labels.cpu().numpy())
                pred_labels.extend(preds.cpu().numpy())
                pred_probs.extend(probs.cpu().numpy())

                # Collect misclassified examples
                for i in range(len(labels)):
                    if labels[i] != preds[i]:
                        misclassified.append({
                            'image': originals[i],
                            'true': labels[i].item(),
                            'pred': preds[i].item(),
                            'prob': probs[i].max().item()
                        })

        self._save_results(true_labels, pred_labels,
                           np.array(pred_probs), misclassified)
        self._generate_reports()
        return self.results

    def _save_results(self, true, pred, probs, misclassified):
        """Save all evaluation metrics and artifacts"""
        self.results.update({
            'true_labels': true,
            'pred_labels': pred,
            'pred_probs': probs,
            'misclassified': misclassified[:100]  # Save first 100 for analysis
        })

        # Save predictions
        pd.DataFrame({
            'true': true,
            'pred': pred,
            **{f'prob_{i}': probs[:, i] for i in range(5)}
        }).to_csv('detailed_predictions.csv', index=False)

        # Save misclassified examples
        self._save_misclassified_images(misclassified)

    def _save_misclassified_images(self, examples):
        """Save misclassified images with annotations"""
        os.makedirs('misclassified', exist_ok=True)

        for idx, example in enumerate(examples[:50]):  # Save first 50
            plt.figure(figsize=(8, 8))
            plt.imshow(example['image'])
            plt.title(
                f"True: {CLASS_NAMES[example['true']]}\nPred: {CLASS_NAMES[example['pred']]}\nConfidence: {example['prob']:.2f}")
            plt.axis('off')
            plt.savefig(f'misclassified/{idx}.png')
            plt.close()

    def _generate_reports(self):
        """Generate all evaluation reports and visualizations"""
        # Classification report
        report = classification_report(
            self.results['true_labels'],
            self.results['pred_labels'],
            target_names=CLASS_NAMES,
            output_dict=True)
        self.results['report'] = report

        # Confusion matrices
        self._plot_confusion_matrices()

        # ROC and PR curves
        self._plot_curves()

        # Class-specific analysis
        self._class_analysis()

        # Generate improvement recommendations
        self._generate_recommendations()

    def _plot_confusion_matrices(self):
        """Generate normalized and count-based confusion matrices"""
        cm = confusion_matrix(
            self.results['true_labels'], self.results['pred_labels'])
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))

        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax1,
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
        ax1.set_title('Confusion Matrix (Counts)')

        sns.heatmap(cm_norm, annot=True, fmt='.2%', cmap='Blues', ax=ax2,
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
        ax2.set_title('Normalized Confusion Matrix')

        plt.savefig('confusion_matrices.png')
        plt.close()

    def _plot_curves(self):
        """Generate ROC and Precision-Recall curves"""
        # One-vs-Rest ROC curves
        fpr, tpr, roc_auc = {}, {}, {}
        for i in range(5):
            fpr[i], tpr[i], _ = roc_curve(
                (np.array(self.results['true_labels']) == i).astype(int),
                self.results['pred_probs'][:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])

        plt.figure(figsize=(10, 8))
        for i in range(5):
            plt.plot(fpr[i], tpr[i],
                     label=f'{CLASS_NAMES[i]} (AUC = {roc_auc[i]:.2f})')
        plt.plot([0, 1], [0, 1], 'k--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves by Class')
        plt.legend()
        plt.savefig('roc_curves.png')
        plt.close()

    def _class_analysis(self):
        """Generate detailed class-specific analysis"""
        metrics = []
        for i, name in enumerate(CLASS_NAMES):
            metrics.append({
                'Class': name,
                'Precision': self.results['report'][name]['precision'],
                'Recall': self.results['report'][name]['recall'],
                'F1': self.results['report'][name]['f1-score'],
                'Support': self.results['report'][name]['support'],
                'ROC AUC': roc_auc_score(
                    (np.array(self.results['true_labels']) == i).astype(int),
                    self.results['pred_probs'][:, i]),
                'PR AUC': average_precision_score(
                    (np.array(self.results['true_labels']) == i).astype(int),
                    self.results['pred_probs'][:, i])
            })

        df_metrics = pd.DataFrame(metrics)
        df_metrics.to_csv('class_metrics.csv', index=False)

        # Plot class metrics
        plt.figure(figsize=(12, 6))
        df_metrics.set_index('Class')[
            ['Precision', 'Recall', 'F1']].plot(kind='bar')
        plt.title('Class-wise Performance Metrics')
        plt.ylabel('Score')
        plt.xticks(rotation=45)
        plt.savefig('class_performance.png')
        plt.close()

    def _generate_recommendations(self):
        """Generate actionable improvement recommendations"""
        recs = []
        report = self.results['report']

        # Class-specific recommendations
        if report['Mild']['recall'] < 0.6:
            recs.append({
                'Class': 'Mild',
                'Issue': 'Low Recall (misses many mild cases)',
                'Recommendations': [
                    "Increase data augmentation for mild cases (small microaneurysms)",
                    "Adjust class weights in loss function",
                    "Add attention to early-stage lesions"
                ]
            })

        if report['Severe']['precision'] < 0.7:
            recs.append({
                'Class': 'Severe',
                'Issue': 'Low Precision (false positives)',
                'Recommendations': [
                    "Add hard negative mining for severe-like artifacts",
                    "Increase IRB/pre-retinal hemorrhage examples",
                    "Use segmentation to verify severe features"
                ]
            })

        if report['Proliferative']['recall'] < 0.6:
            recs.append({
                'Class': 'Proliferative',
                'Issue': 'Misses many proliferative cases',
                'Recommendations': [
                    "Enhance vessel segmentation preprocessing",
                    "Add synthetic neovascularization examples",
                    "Increase model focus on optic disc region"
                ]
            })

        # General recommendations
        if report['macro avg']['f1-score'] < 0.7:
            recs.append({
                'Class': 'Overall',
                'Issue': 'Class imbalance affecting performance',
                'Recommendations': [
                    "Implement focal loss or class-balanced sampling",
                    "Add more samples for rare classes (especially Severe)",
                    "Try ensemble methods with class-specific models"
                ]
            })

        pd.DataFrame(recs).to_csv(
            'improvement_recommendations.csv', index=False)

        # Print key recommendations
        print("\n=== Key Improvement Recommendations ===")
        for rec in recs:
            print(f"\nFor {rec['Class']} ({rec['Issue']}):")
            for i, suggestion in enumerate(rec['Recommendations'], 1):
                print(f"{i}. {suggestion}")

# Main Execution


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Initialize model
    model = DRGradingSystem().to(device)

    # Load weights
    model_path = 'model.pth'
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}")

    model.load_state_dict(torch.load(model_path, map_location=device))

    # Data transformations
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Load data
    test_dataset = APTOSDataset(
        csv_file='test.csv',
        img_dir='test_images/test_images',
        transform=transform,
        analysis_mode=True  # Enable saving original images for error analysis
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=16,
        shuffle=False,
        num_workers=4
    )

    # Run evaluation
    evaluator = DREvaluator(model, device)
    results = evaluator.evaluate(test_loader)

    print("\n=== Evaluation Complete ===")
    print(f"Overall Accuracy: {results['report']['accuracy']:.2%}")
    print(f"Macro F1-Score: {results['report']['macro avg']['f1-score']:.2%}")
    print(
        f"Cohen's Kappa: {cohen_kappa_score(results['true_labels'], results['pred_labels']):.3f}")
    print("\nReports saved to:")
    print("- detailed_predictions.csv")
    print("- class_metrics.csv")
    print("- improvement_recommendations.csv")
    print("- Visualizations in PNG format")


if __name__ == '__main__':
    main()
