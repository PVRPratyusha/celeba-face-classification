# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
import pandas as pd
import numpy as np
from PIL import Image
import os
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import seaborn as sns
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ==================== DATASET CLASSES ====================

class CelebADataset(Dataset):
    """Dataset for pure CNN models (image only)"""
    def __init__(self, img_dir, attr_file, transform=None, target_attr='Male'):
        self.img_dir = img_dir
        self.transform = transform
        self.target_attr = target_attr

        # Load attributes
        self.attr_df = pd.read_csv(attr_file)
        self.attr_df = self.attr_df.replace(-1, 0)

        self.img_names = self.attr_df.index.tolist()
        self.labels = self.attr_df[target_attr].values

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, idx):
        img_name = f"{self.img_names[idx]:06d}.jpg"
        img_path = os.path.join(self.img_dir, img_name)

        try:
            image = Image.open(img_path).convert('RGB')
        except:
            image = Image.new('RGB', (218, 178), (0, 0, 0))

        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, label


class CelebAMultiModalDataset(Dataset):
    """Dataset for hybrid CNN-RNN models (image + attributes)"""
    def __init__(self, img_dir, attr_file, transform=None, target_attr='Male'):
        self.img_dir = img_dir
        self.transform = transform
        self.target_attr = target_attr

        # Load attributes
        self.attr_df = pd.read_csv(attr_file)

        # Handle different CSV formats
        first_col = self.attr_df.columns[0]
        if first_col.lower() in ['image_id', 'unnamed: 0', 'image', 'filename'] or '.jpg' in str(self.attr_df[first_col].iloc[0]):
            self.attr_df = self.attr_df.set_index(self.attr_df.columns[0])

        self.attr_df = self.attr_df.replace(-1, 0)

        # Get feature columns (all except target)
        self.feature_columns = [col for col in self.attr_df.columns if col != target_attr]
        self.features = self.attr_df[self.feature_columns].values.astype(np.float32)

        # Extract image names
        if isinstance(self.attr_df.index[0], str) and '.jpg' in self.attr_df.index[0]:
            self.img_names = [int(idx.replace('.jpg', '')) for idx in self.attr_df.index]
        else:
            self.img_names = self.attr_df.index.tolist()

        self.labels = self.attr_df[target_attr].values

        print(f"Number of facial attributes used: {len(self.feature_columns)}")

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, idx):
        img_name = f"{self.img_names[idx]:06d}.jpg"
        img_path = os.path.join(self.img_dir, img_name)

        try:
            image = Image.open(img_path).convert('RGB')
        except:
            image = Image.new('RGB', (218, 178), (0, 0, 0))

        if self.transform:
            image = self.transform(image)

        features = torch.FloatTensor(self.features[idx])
        label = self.labels[idx]

        return image, features, label


# ==================== DATA TRANSFORMS ====================

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


# ==================== MODEL DEFINITIONS ====================

class ResNetModel(nn.Module):
    """ResNet50-based CNN for image classification"""
    def __init__(self, num_classes=2, pretrained=True):
        super(ResNetModel, self).__init__()
        self.resnet = models.resnet50(pretrained=pretrained)
        self.resnet.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(self.resnet.fc.in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.resnet(x)


class CNNLSTMModel(nn.Module):
    """Hybrid CNN + LSTM for multi-modal learning"""
    def __init__(self, num_attributes, num_classes=2, hidden_size=128, num_layers=2):
        super(CNNLSTMModel, self).__init__()

        # CNN branch for images
        self.cnn = models.resnet50(pretrained=True)
        self.cnn_features = self.cnn.fc.in_features
        self.cnn.fc = nn.Identity()

        # LSTM branch for attributes
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.3 if num_layers > 1 else 0
        )

        # Fusion and classification
        self.fusion = nn.Sequential(
            nn.Linear(self.cnn_features + hidden_size, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, images, attributes):
        cnn_features = self.cnn(images)
        attributes = attributes.unsqueeze(-1)
        lstm_out, (h_n, c_n) = self.lstm(attributes)
        lstm_features = h_n[-1]
        combined = torch.cat([cnn_features, lstm_features], dim=1)
        return self.fusion(combined)


class CNNBiLSTMModel(nn.Module):
    """Hybrid CNN + Bidirectional LSTM"""
    def __init__(self, num_attributes, num_classes=2, hidden_size=128, num_layers=2):
        super(CNNBiLSTMModel, self).__init__()

        # CNN branch
        self.cnn = models.resnet50(pretrained=True)
        self.cnn_features = self.cnn.fc.in_features
        self.cnn.fc = nn.Identity()

        # Bidirectional LSTM branch
        self.bilstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.3 if num_layers > 1 else 0,
            bidirectional=True
        )

        # Fusion (bidirectional doubles hidden size)
        self.fusion = nn.Sequential(
            nn.Linear(self.cnn_features + hidden_size * 2, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, images, attributes):
        cnn_features = self.cnn(images)
        attributes = attributes.unsqueeze(-1)
        lstm_out, (h_n, c_n) = self.bilstm(attributes)
        lstm_features = torch.cat([h_n[-2], h_n[-1]], dim=1)
        combined = torch.cat([cnn_features, lstm_features], dim=1)
        return self.fusion(combined)


class CNNGRUModel(nn.Module):
    """Hybrid CNN + GRU"""
    def __init__(self, num_attributes, num_classes=2, hidden_size=128, num_layers=2):
        super(CNNGRUModel, self).__init__()

        # CNN branch
        self.cnn = models.resnet50(pretrained=True)
        self.cnn_features = self.cnn.fc.in_features
        self.cnn.fc = nn.Identity()

        # GRU branch
        self.gru = nn.GRU(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.3 if num_layers > 1 else 0
        )

        # Fusion
        self.fusion = nn.Sequential(
            nn.Linear(self.cnn_features + hidden_size, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, images, attributes):
        cnn_features = self.cnn(images)
        attributes = attributes.unsqueeze(-1)
        gru_out, h_n = self.gru(attributes)
        gru_features = h_n[-1]
        combined = torch.cat([cnn_features, gru_features], dim=1)
        return self.fusion(combined)


# ==================== TRAINING FUNCTIONS ====================

def train_cnn_model(model, train_loader, val_loader, num_epochs=5, learning_rate=0.001):
    """Training function for pure CNN models"""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.5)

    history = {'train_losses': [], 'val_losses': [], 'train_accuracies': [], 'val_accuracies': []}
    best_val_acc = 0.0
    best_model_state = None

    for epoch in range(num_epochs):
        # Training
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        train_pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Train]')
        for images, labels in train_pbar:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()

            train_pbar.set_postfix({'Loss': f'{loss.item():.4f}', 'Acc': f'{100 * correct_train / total_train:.2f}%'})

        train_loss = running_loss / len(train_loader)
        train_acc = 100 * correct_train / total_train

        # Validation
        model.eval()
        val_loss = 0.0
        correct_val = 0
        total_val = 0

        with torch.no_grad():
            val_pbar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Val]')
            for images, labels in val_pbar:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()

                val_pbar.set_postfix({'Loss': f'{loss.item():.4f}', 'Acc': f'{100 * correct_val / total_val:.2f}%'})

        val_loss = val_loss / len(val_loader)
        val_acc = 100 * correct_val / total_val

        scheduler.step(val_loss)

        history['train_losses'].append(train_loss)
        history['val_losses'].append(val_loss)
        history['train_accuracies'].append(train_acc)
        history['val_accuracies'].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()

        print(f'Epoch [{epoch+1}/{num_epochs}] - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
        print('-' * 80)

    if best_model_state:
        model.load_state_dict(best_model_state)

    history['best_val_acc'] = best_val_acc
    return model, history


def train_hybrid_model(model, train_loader, val_loader, num_epochs=5, learning_rate=0.001):
    """Training function for hybrid CNN-RNN models"""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.5)

    history = {'train_losses': [], 'val_losses': [], 'train_accuracies': [], 'val_accuracies': []}
    best_val_acc = 0.0
    best_model_state = None

    for epoch in range(num_epochs):
        # Training
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        train_pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Train]')
        for images, attributes, labels in train_pbar:
            images = images.to(device)
            attributes = attributes.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images, attributes)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()

            train_pbar.set_postfix({'Loss': f'{loss.item():.4f}', 'Acc': f'{100 * correct_train / total_train:.2f}%'})

        train_loss = running_loss / len(train_loader)
        train_acc = 100 * correct_train / total_train

        # Validation
        model.eval()
        val_loss = 0.0
        correct_val = 0
        total_val = 0

        with torch.no_grad():
            val_pbar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Val]')
            for images, attributes, labels in val_pbar:
                images = images.to(device)
                attributes = attributes.to(device)
                labels = labels.to(device)

                outputs = model(images, attributes)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()

                val_pbar.set_postfix({'Loss': f'{loss.item():.4f}', 'Acc': f'{100 * correct_val / total_val:.2f}%'})

        val_loss = val_loss / len(val_loader)
        val_acc = 100 * correct_val / total_val

        scheduler.step(val_loss)

        history['train_losses'].append(train_loss)
        history['val_losses'].append(val_loss)
        history['train_accuracies'].append(train_acc)
        history['val_accuracies'].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()

        print(f'Epoch [{epoch+1}/{num_epochs}] - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
        print('-' * 80)

    if best_model_state:
        model.load_state_dict(best_model_state)

    history['best_val_acc'] = best_val_acc
    return model, history


# ==================== EVALUATION FUNCTIONS ====================

def evaluate_cnn_model(model, test_loader, model_name):
    """Evaluate pure CNN model"""
    model.eval()
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc=f'Evaluating {model_name}'):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)

            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = accuracy_score(all_labels, all_predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_predictions, average='weighted')

    print(f"\n{model_name} Test Results:")
    print(f"Accuracy: {accuracy:.4f} | Precision: {precision:.4f} | Recall: {recall:.4f} | F1-Score: {f1:.4f}")

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'predictions': all_predictions,
        'labels': all_labels
    }


def evaluate_hybrid_model(model, test_loader, model_name):
    """Evaluate hybrid CNN-RNN model"""
    model.eval()
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for images, attributes, labels in tqdm(test_loader, desc=f'Evaluating {model_name}'):
            images = images.to(device)
            attributes = attributes.to(device)
            labels = labels.to(device)

            outputs = model(images, attributes)
            _, predicted = torch.max(outputs.data, 1)

            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = accuracy_score(all_labels, all_predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_predictions, average='weighted')

    print(f"\n{model_name} Test Results:")
    print(f"Accuracy: {accuracy:.4f} | Precision: {precision:.4f} | Recall: {recall:.4f} | F1-Score: {f1:.4f}")

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'predictions': all_predictions,
        'labels': all_labels
    }


# ==================== VISUALIZATION ====================

def plot_results(history, model_name):
    """Plot training history"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    ax1.plot(history['train_losses'], 'b-', label='Training Loss')
    ax1.plot(history['val_losses'], 'r-', label='Validation Loss')
    ax1.set_title(f'{model_name} - Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)

    ax2.plot(history['train_accuracies'], 'b-', label='Training Accuracy')
    ax2.plot(history['val_accuracies'], 'r-', label='Validation Accuracy')
    ax2.set_title(f'{model_name} - Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.show()


def plot_confusion_matrix(y_true, y_pred, model_name):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Female', 'Male'],
                yticklabels=['Female', 'Male'])
    plt.title(f'Confusion Matrix - {model_name}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.show()


# ==================== MAIN EXECUTION ====================

def main():
    # Configuration
    IMG_DIR = '/content/drive/MyDrive/celebA/img_align_celeba'
    ATTR_FILE = '/content/drive/MyDrive/celebA/list_attr_celeba.csv'
    SUBSET_SIZE = 20000
    BATCH_SIZE = 32
    NUM_EPOCHS = 5

    print("="*80)
    print("CELEBA FACE CLASSIFICATION - 4 MODELS")
    print("="*80)

    # ========== ResNet50 (Pure CNN) ==========
    print("\n[1/4] Training ResNet50...")
    cnn_dataset = CelebADataset(IMG_DIR, ATTR_FILE, transform=train_transform, target_attr='Male')

    # Create subset
    indices = torch.randperm(len(cnn_dataset))[:SUBSET_SIZE]
    cnn_dataset = torch.utils.data.Subset(cnn_dataset, indices)

    # Split dataset
    train_size = int(0.7 * len(cnn_dataset))
    val_size = int(0.15 * len(cnn_dataset))
    test_size = len(cnn_dataset) - train_size - val_size

    train_ds, val_ds, test_ds = torch.utils.data.random_split(cnn_dataset, [train_size, val_size, test_size])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    print(f"Dataset: Train={len(train_ds)}, Val={len(val_ds)}, Test={len(test_ds)}")

    resnet_model = ResNetModel(num_classes=2, pretrained=True).to(device)
    resnet_model, resnet_history = train_cnn_model(resnet_model, train_loader, val_loader, num_epochs=NUM_EPOCHS)
    resnet_results = evaluate_cnn_model(resnet_model, test_loader, 'ResNet50')

    plot_results(resnet_history, 'ResNet50')
    plot_confusion_matrix(resnet_results['labels'], resnet_results['predictions'], 'ResNet50')

    # ========== Hybrid Models (CNN + RNN) ==========
    print("\n[2/4] Preparing hybrid models...")
    hybrid_dataset = CelebAMultiModalDataset(IMG_DIR, ATTR_FILE, transform=train_transform, target_attr='Male')
    num_attributes = len(hybrid_dataset.feature_columns)

    # Create subset
    indices = torch.randperm(len(hybrid_dataset))[:SUBSET_SIZE]
    hybrid_dataset = torch.utils.data.Subset(hybrid_dataset, indices)

    # Split dataset
    train_size = int(0.7 * len(hybrid_dataset))
    val_size = int(0.15 * len(hybrid_dataset))
    test_size = len(hybrid_dataset) - train_size - val_size

    train_ds, val_ds, test_ds = torch.utils.data.random_split(hybrid_dataset, [train_size, val_size, test_size])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    print(f"Dataset: Train={len(train_ds)}, Val={len(val_ds)}, Test={len(test_ds)}")

    # CNN + LSTM
    print("\n[3/4] Training CNN + LSTM...")
    lstm_model = CNNLSTMModel(num_attributes=num_attributes, num_classes=2).to(device)
    lstm_model, lstm_history = train_hybrid_model(lstm_model, train_loader, val_loader, num_epochs=NUM_EPOCHS)
    lstm_results = evaluate_hybrid_model(lstm_model, test_loader, 'CNN + LSTM')

    plot_results(lstm_history, 'CNN + LSTM')
    plot_confusion_matrix(lstm_results['labels'], lstm_results['predictions'], 'CNN + LSTM')

    # CNN + BiLSTM
    print("\n[4/4] Training CNN + BiLSTM...")
    bilstm_model = CNNBiLSTMModel(num_attributes=num_attributes, num_classes=2).to(device)
    bilstm_model, bilstm_history = train_hybrid_model(bilstm_model, train_loader, val_loader, num_epochs=NUM_EPOCHS)
    bilstm_results = evaluate_hybrid_model(bilstm_model, test_loader, 'CNN + BiLSTM')

    plot_results(bilstm_history, 'CNN + BiLSTM')
    plot_confusion_matrix(bilstm_results['labels'], bilstm_results['predictions'], 'CNN + BiLSTM')

    # CNN + GRU
    print("\n[5/4] Training CNN + GRU...")
    gru_model = CNNGRUModel(num_attributes=num_attributes, num_classes=2).to(device)
    gru_model, gru_history = train_hybrid_model(gru_model, train_loader, val_loader, num_epochs=NUM_EPOCHS)
    gru_results = evaluate_hybrid_model(gru_model, test_loader, 'CNN + GRU')

    plot_results(gru_history, 'CNN + GRU')
    plot_confusion_matrix(gru_results['labels'], gru_results['predictions'], 'CNN + GRU')

    # ========== Final Comparison ==========
    print("\n" + "="*80)
    print("FINAL COMPARISON - ALL MODELS")
    print("="*80)

    results_summary = pd.DataFrame([
        {
            'Model': 'ResNet50',
            'Test Accuracy': f"{resnet_results['accuracy']:.4f}",
            'Precision': f"{resnet_results['precision']:.4f}",
            'Recall': f"{resnet_results['recall']:.4f}",
            'F1-Score': f"{resnet_results['f1']:.4f}",
            'Best Val Acc': f"{resnet_history['best_val_acc']:.2f}%"
        },
        {
            'Model': 'CNN + LSTM',
            'Test Accuracy': f"{lstm_results['accuracy']:.4f}",
            'Precision': f"{lstm_results['precision']:.4f}",
            'Recall': f"{lstm_results['recall']:.4f}",
            'F1-Score': f"{lstm_results['f1']:.4f}",
            'Best Val Acc': f"{lstm_history['best_val_acc']:.2f}%"
        },
        {
            'Model': 'CNN + BiLSTM',
            'Test Accuracy': f"{bilstm_results['accuracy']:.4f}",
            'Precision': f"{bilstm_results['precision']:.4f}",
            'Recall': f"{bilstm_results['recall']:.4f}",
            'F1-Score': f"{bilstm_results['f1']:.4f}",
            'Best Val Acc': f"{bilstm_history['best_val_acc']:.2f}%"
        },
        {
            'Model': 'CNN + GRU',
            'Test Accuracy': f"{gru_results['accuracy']:.4f}",
            'Precision': f"{gru_results['precision']:.4f}",
            'Recall': f"{gru_results['recall']:.4f}",
            'F1-Score': f"{gru_results['f1']:.4f}",
            'Best Val Acc': f"{gru_history['best_val_acc']:.2f}%"
        }
    ])

    print(results_summary.to_string(index=False))

    # Determine best model
    accuracies = {
        'ResNet50': resnet_results['accuracy'],
        'CNN + LSTM': lstm_results['accuracy'],
        'CNN + BiLSTM': bilstm_results['accuracy'],
        'CNN + GRU': gru_results['accuracy']
    }

    best_model = max(accuracies, key=accuracies.get)
    print(f"\n🏆 Best Model: {best_model} with {accuracies[best_model]:.4f} accuracy")

    return {
        'ResNet50': {'model': resnet_model, 'history': resnet_history, 'results': resnet_results},
        'CNN+LSTM': {'model': lstm_model, 'history': lstm_history, 'results': lstm_results},
        'CNN+BiLSTM': {'model': bilstm_model, 'history': bilstm_history, 'results': bilstm_results},
        'CNN+GRU': {'model': gru_model, 'history': gru_history, 'results': gru_results}
    }


if __name__ == "__main__":
    all_results = main()