import torch
from torchvision import transforms
from PIL import Image
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import seaborn as sns
from tqdm import tqdm
from train import DRModel, APTOSDataset, config


def evaluate_model():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = DRModel(config["num_classes"]).to(device)
    model.load_state_dict(torch.load('model.pth'))
    model.eval()

    # Test Transform (No Augmentation)
    test_transform = transforms.Compose([
        transforms.Resize((config["img_size"], config["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Load Test Data
    test_dataset = APTOSDataset(
        root_dir='Dataset-APTOS-2019/',
        csv_name='test.csv',
        img_dir='test_images/test_images/',
        transform=test_transform,
        is_train=False
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=config["batch_size"],
        shuffle=False
    )

    # Evaluate
    y_true = []
    y_pred = []
    y_score = []

    with torch.no_grad():
        for images, labels in tqdm(test_loader):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)

            _, preds = torch.max(outputs, 1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
            y_score.extend(F.softmax(outputs, dim=1).cpu().numpy())

    # Metrics
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))

    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.show()

    # ROC-AUC
    y_score = np.array(y_score)
    roc_auc = roc_auc_score(
        pd.get_dummies(y_true).values,
        y_score,
        multi_class='ovr'
    )
    print(f"\nROC-AUC Score: {roc_auc:.4f}")


if __name__ == '__main__':
    evaluate_model()
