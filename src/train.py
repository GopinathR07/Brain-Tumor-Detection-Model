import os
import sys
import time
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import shutil

# Ensure we can import from the local src folder
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from model import BrainTumorModel

# Set random seeds for reproducibility
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

class MRIDataset(Dataset):
    """
    Custom Dataset class for MRI Images.
    Loads images on the fly, applies transformation, and handles binary labels.
    """
    def __init__(self, file_paths, labels, transform=None):
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        path = self.file_paths[idx]
        # Open image as RGB
        try:
            image = Image.open(path).convert('RGB')
        except Exception as e:
            # Fallback if image load fails
            print(f"Error loading image {path}: {e}")
            image = Image.new('RGB', (224, 224), color=0)
            
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
            
        # Return as float tensor for BCEWithLogitsLoss
        return image, torch.tensor(label, dtype=torch.float32)


def get_data_splits(data_dir, test_size=0.15, val_size=0.15, seed=42):
    """
    Scans data directory and creates stratified train/validation/test splits.
    """
    yes_dir = os.path.join(data_dir, 'yes')
    no_dir = os.path.join(data_dir, 'no')
    
    file_paths = []
    labels = []
    
    # 1 represents Tumor (Yes), 0 represents No Tumor (No)
    for fname in os.listdir(yes_dir):
        fpath = os.path.join(yes_dir, fname)
        if os.path.isfile(fpath) and fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
            file_paths.append(fpath)
            labels.append(1)
            
    for fname in os.listdir(no_dir):
        fpath = os.path.join(no_dir, fname)
        if os.path.isfile(fpath) and fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
            file_paths.append(fpath)
            labels.append(0)
            
    # First split into Train and Temp (Val + Test)
    temp_size = val_size + test_size
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        file_paths, labels, test_size=temp_size, random_state=seed, stratify=labels
    )
    
    # Split Temp into Val and Test
    val_ratio = val_size / temp_size
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths, temp_labels, test_size=1.0 - val_ratio, random_state=seed, stratify=temp_labels
    )
    
    print(f"Dataset split summary:")
    print(f"  Total images: {len(file_paths)}")
    print(f"  Train: {len(train_paths)} (Tumor: {sum(train_labels)}, No Tumor: {len(train_labels) - sum(train_labels)})")
    print(f"  Val: {len(val_paths)} (Tumor: {sum(val_labels)}, No Tumor: {len(val_labels) - sum(val_labels)})")
    print(f"  Test: {len(test_paths)} (Tumor: {sum(test_labels)}, No Tumor: {len(test_labels) - sum(test_labels)})")
    
    return (train_paths, train_labels), (val_paths, val_labels), (test_paths, test_labels)


def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs=25, device='cpu'):
    """
    Runs the training and validation loops.
    """
    best_val_f1 = 0.0
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [],
        'val_precision': [], 'val_recall': [], 'val_f1': []
    }
    
    model = model.to(device)
    
    for epoch in range(num_epochs):
        t0 = time.time()
        
        # Training Phase
        model.train()
        running_loss = 0.0
        all_preds = []
        all_labels = []
        
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device).unsqueeze(1) # shape [B, 1]
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            
            # Sigmoid for binary prediction
            probs = torch.sigmoid(outputs)
            preds = (probs >= 0.5).float()
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
        epoch_train_loss = running_loss / len(train_loader.dataset)
        epoch_train_acc = accuracy_score(all_labels, all_preds)
        
        # Validation Phase
        model.eval()
        val_running_loss = 0.0
        val_preds = []
        val_labels = []
        
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device).unsqueeze(1)
                
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_running_loss += loss.item() * images.size(0)
                
                probs = torch.sigmoid(outputs)
                preds = (probs >= 0.5).float()
                
                val_preds.extend(preds.cpu().numpy())
                val_labels.extend(labels.cpu().numpy())
                
        epoch_val_loss = val_running_loss / len(val_loader.dataset)
        epoch_val_acc = accuracy_score(val_labels, val_preds)
        
        # Compute metrics
        precision, recall, f1, _ = precision_recall_fscore_support(
            val_labels, val_preds, average='binary', zero_division=0
        )
        
        scheduler.step()
        
        # Save metrics
        history['train_loss'].append(epoch_train_loss)
        history['train_acc'].append(epoch_train_acc)
        history['val_loss'].append(epoch_val_loss)
        history['val_acc'].append(epoch_val_acc)
        history['val_precision'].append(precision)
        history['val_recall'].append(recall)
        history['val_f1'].append(f1)
        
        epoch_time = time.time() - t0
        print(f"Epoch {epoch+1}/{num_epochs} [{epoch_time:.1f}s]: "
              f"Train Loss: {epoch_train_loss:.4f} | Acc: {epoch_train_acc:.4f} || "
              f"Val Loss: {epoch_val_loss:.4f} | Acc: {epoch_val_acc:.4f} | "
              f"Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}")
              
        # Keep best weights based on Val F1 (important in medical AI to balance precision and recall)
        if f1 > best_val_f1:
            best_val_f1 = f1
            torch.save(model.state_dict(), 'best_model.pth')
            print(f"  --> Saved new best model checkpoint! (Val F1: {f1:.4f})")
            
    return history


def evaluate_on_test_set(model, test_loader, device='cpu'):
    """
    Evaluates the model on the test set and calculates key medical performance metrics.
    """
    model.eval()
    test_preds = []
    test_probs = []
    test_labels = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.sigmoid(outputs).squeeze(1)
            preds = (probs >= 0.5).float()
            
            test_preds.extend(preds.cpu().numpy())
            test_probs.extend(probs.cpu().numpy())
            test_labels.extend(labels.numpy())
            
    test_acc = accuracy_score(test_labels, test_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        test_labels, test_preds, average='binary', zero_division=0
    )
    cm = confusion_matrix(test_labels, test_preds)
    
    print("\n================== TEST SET EVALUATION ==================")
    print(f"Test Accuracy: {test_acc*100:.2f}%")
    print(f"Test Precision: {precision*100:.2f}%")
    print(f"Test Recall (Sensitivity): {recall*100:.2f}%")
    print(f"Test F1-score: {f1*100:.2f}%")
    
    # Specificity = TN / (TN + FP)
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    print(f"Test Specificity: {specificity*100:.2f}%")
    print("=========================================================\n")
    
    return test_acc, precision, recall, f1, specificity, cm


def plot_and_save_metrics(history, cm, output_dir):
    """
    Saves visual indicators (loss curves, learning rate, confusion matrix).
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Plot Learning Curves (Loss & Accuracy)
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss', color='#e74c3c', linewidth=2)
    plt.plot(history['val_loss'], label='Val Loss', color='#3498db', linewidth=2)
    plt.title('Loss Curves', fontsize=14, fontweight='bold', pad=10)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    
    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], label='Train Accuracy', color='#2ecc71', linewidth=2)
    plt.plot(history['val_acc'], label='Val Accuracy', color='#f1c40f', linewidth=2)
    plt.title('Accuracy Curves', fontsize=14, fontweight='bold', pad=10)
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'learning_curves.png'), dpi=300)
    plt.close()
    
    # 2. Plot Confusion Matrix
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues', 
        xticklabels=['No Tumor', 'Tumor'], 
        yticklabels=['No Tumor', 'Tumor'],
        cbar=False, annot_kws={"size": 16, "weight": "bold"}
    )
    plt.title('Confusion Matrix (Test Set)', fontsize=14, fontweight='bold', pad=15)
    plt.ylabel('True Diagnosis', fontsize=12)
    plt.xlabel('Predicted Diagnosis', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'), dpi=300)
    plt.close()
    
    print(f"Visual metrics saved in {output_dir}")


def main():
    set_seed(42)
    
    data_dir = 'asset'
    artifacts_dir = 'artifacts'
    os.makedirs(artifacts_dir, exist_ok=True)
    
    # Get Splits
    (train_paths, train_labels), (val_paths, val_labels), (test_paths, test_labels) = get_data_splits(
        data_dir, test_size=0.15, val_size=0.15, seed=42
    )
    
    # Transformations
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomRotation(15),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Datasets
    train_dataset = MRIDataset(train_paths, train_labels, transform=train_transform)
    val_dataset = MRIDataset(val_paths, val_labels, transform=val_transform)
    test_dataset = MRIDataset(test_paths, test_labels, transform=val_transform)
    
    # DataLoaders
    # Using smaller batch sizes for training stability on CPU
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
    
    # Calculate pos_weight dynamically
    num_neg = sum(1 for l in train_labels if l == 0)
    num_pos = sum(1 for l in train_labels if l == 1)
    pos_weight_val = num_neg / num_pos if num_pos > 0 else 1.0
    print(f"Calculated dynamic pos_weight: {pos_weight_val:.4f} to handle class imbalance.")
    
    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Initialize Model
    model = BrainTumorModel(num_classes=1, pretrained=True)
    
    # Loss Function (weighted)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val]).to(device))
    
    # Optimizer (AdamW is suitable for Transfer Learning)
    # We apply weight decay to act as L2 regularization and prevent overfitting
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-3)
    
    # Learning Rate Scheduler: reduces LR by half every 7 epochs
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.5)
    
    # Train the Model
    print("\nStarting Training Loop...")
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        num_epochs=22,
        device=device
    )
    
    # Load Best Model Weights for Test set evaluation
    print("\nLoading best model checkpoint for evaluation on test set...")
    if os.path.exists('best_model.pth'):
        model.load_state_dict(torch.load('best_model.pth'))
    else:
        print("Warning: best_model.pth was not found. Using current weights.")
        
    # Evaluate Model on Test Set
    test_acc, precision, recall, f1, specificity, cm = evaluate_on_test_set(
        model=model,
        test_loader=test_loader,
        device=device
    )
    
    # Save visualizations
    plot_and_save_metrics(history, cm, artifacts_dir)
    
    # Save evaluation summary in artifacts
    eval_text = (
        f"Brain Tumor Detection Model Evaluation Summary\n"
        f"=============================================\n"
        f"Test Accuracy: {test_acc*100:.2f}%\n"
        f"Precision (Positive Predictive Value): {precision*100:.2f}%\n"
        f"Recall (Sensitivity / True Positive Rate): {recall*100:.2f}%\n"
        f"Specificity (True Negative Rate): {specificity*100:.2f}%\n"
        f"F1-score: {f1*100:.2f}%\n\n"
        f"Confusion Matrix:\n"
        f"True Neg (No Tumor): {cm[0][0]} | False Pos: {cm[0][1]}\n"
        f"False Neg: {cm[1][0]} | True Pos (Tumor): {cm[1][1]}\n"
    )
    with open(os.path.join(artifacts_dir, 'evaluation_summary.txt'), 'w') as f:
        f.write(eval_text)
        
    print("\nEvaluation metrics written to artifacts/evaluation_summary.txt")

if __name__ == '__main__':
    main()
