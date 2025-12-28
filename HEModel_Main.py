import joblib
import torch
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.nn import BCELoss
from tqdm import tqdm
from model.HEModel import SResFormer
from dataset.dataset import MultimodalDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve
from sklearn.metrics import roc_curve, auc
import numpy as np
from utils import set_seed
import os
import config
from sklearn.metrics import roc_auc_score, confusion_matrix, accuracy_score
import pandas as pd
import statsmodels.formula.api as smf
import argparse
import sys
from datetime import datetime
from torch.cuda.amp import GradScaler, autocast
import torch.nn as nn
import torch.nn.functional as F

class Trainer:
    def __init__(self, model, num_structured_features, batch_size=config.BATCH_SIZE, learning_rate=1e-4):
        self.model = model
        self.num_structured_features = num_structured_features
        self.batch_size = batch_size
        self.epochs = config.NUM_EPOCHS
        self.learning_rate = learning_rate

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

        self.criterion = BCELoss()
        self.optimizer = Adam(self.model.parameters(), lr=self.learning_rate)

        self.train_losses = []
        self.test_metrics = {
            'accuracy': [],
            'auc': [],
            'sensitivity': [],
            'specificity': []
        }
        self.best_auc = 0.0

    def prepare_data(self, dataset):
        train_data, test_data = train_test_split(dataset, test_size=0.2, random_state=42)

        self.train_loader = DataLoader(
            train_data,
            batch_size=self.batch_size,
            shuffle=True,
            pin_memory=True,
            num_workers=4
        )

        self.test_loader = DataLoader(
            test_data,
            batch_size=self.batch_size,
            shuffle=False,
            pin_memory=True,
            num_workers=4
        )

    def train(self):
        if not hasattr(self, 'train_loader'):
            raise RuntimeError("Data not prepared. Call prepare_data() first.")

        scaler = GradScaler()

        for epoch in range(self.epochs):
            self.model.train()
            epoch_loss = 0.0
            correct_preds = 0
            total_preds = 0

            with tqdm(self.train_loader, desc=f'Epoch {epoch + 1}/{self.epochs}', unit='batch') as pbar:
                for batch in pbar:
                    ct_images = batch['ct_images'].to(self.device, non_blocking=True)
                    mask_images = batch['mask_images'].to(self.device, non_blocking=True)
                    struct_data = batch['structured_data'].to(self.device)
                    targets = batch['label'].to(self.device).float()
                    patient_names = batch['patient_name']

                    outputs = self.model(ct_images, mask_images, struct_data)
                    outputs = outputs.squeeze()

                    if outputs.dim() == 0:
                        outputs = outputs.unsqueeze(0)
                    targets = targets.float()
                    loss = self.criterion(outputs, targets)

                    scaler.scale(loss).backward()
                    scaler.step(self.optimizer)
                    scaler.update()
                    self.optimizer.zero_grad()

                    epoch_loss += loss.item()
                    preds = (outputs.detach() > 0.5).float()
                    correct_preds += (preds == targets).sum().item()
                    total_preds += targets.size(0)

                    pbar.set_postfix({
                        'loss': epoch_loss / (pbar.n + 1),
                        'acc': correct_preds / total_preds
                    })

            avg_loss = epoch_loss / len(self.train_loader)
            self.train_losses.append(avg_loss)

            test_metrics = self.test()
            for k, v in test_metrics.items():
                self.test_metrics[k].append(v)

    def test(self):
        self.model.eval()
        all_targets = []
        all_outputs = []
        all_patient_names = []

        with torch.no_grad():
            for batch in tqdm(self.test_loader, desc='Testing', unit='batch'):
                ct_images = batch['ct_images'].to(self.device, non_blocking=True)
                mask_images = batch['mask_images'].to(self.device, non_blocking=True)
                struct_data = batch['structured_data'].to(self.device)
                targets = batch['label'].cpu().numpy()
                patient_names = batch['patient_name']

                outputs = self.model(ct_images, mask_images, struct_data)
                outputs = outputs.squeeze().cpu().numpy()

                all_outputs.extend(outputs)
                all_targets.extend(targets)
                all_patient_names.extend(patient_names)

        return self._calculate_metrics(np.array(all_targets), np.array(all_outputs))

    def validate_external_data(self,
                               external_csv_list,
                               external_dcm_dirs,
                               external_mask_dirs,
                               scaler,
                               selector,
                               epoch,
                               batch_size=16):
        external_dataset = MultimodalDataset(
            data_files=external_csv_list,
            image_dirs=external_dcm_dirs,
            mask_dir=external_mask_dirs,
            target_image_count=config.TARGET_IMAGE_COUNT,
            selected_feature_count=config.SELECTED_FEATURE_COUNT,
            transform=None,
            augment=False,
            img_dimensions=config.IMAGE_DIMENSIONS,
            scaler=scaler,
            selector=selector,
        )

        external_loader = DataLoader(external_dataset, batch_size=batch_size, shuffle=False)

        self.model.eval()
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        all_labels, all_predictions = [], []
        correct_0, total_0, correct_1, total_1 = 0, 0, 0, 0

        with torch.no_grad():
            for batch in external_loader:
                ct_images = batch['ct_images'].to(device)
                mask_images = batch['mask_images'].to(device)
                struct_data = batch['structured_data'].to(device)
                labels = batch['label'].to(device)
                patient_name = batch['patient_name']

                outputs = self.model(ct_images, mask_images, struct_data)
                predicted = (outputs.squeeze() > 0.5).float()

                all_labels.extend(labels.cpu().numpy())
                all_predictions.extend(outputs.squeeze().cpu().numpy())

                for i in range(len(labels)):
                    if labels[i].item() == 0:
                        total_0 += 1
                        correct_0 += (predicted[i].item() == 0)
                    elif labels[i].item() == 1:
                        total_1 += 1
                        correct_1 += (predicted[i].item() == 1)

    def _calculate_metrics(self, targets, outputs):
        metrics = {}
        metrics['auc'] = roc_auc_score(targets, outputs)

        preds = (outputs > 0.5).astype(int)
        metrics['accuracy'] = accuracy_score(targets, preds)

        tn, fp, fn, tp = confusion_matrix(targets, preds).ravel()
        metrics['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0
        metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0

        return metrics

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Model Training and Testing")
    parser.add_argument("--mode", type=str, choices=["train", "test"], required=True, help="Choose 'train' or 'test'")
    args = parser.parse_args()

    if args.mode == "train":
        os.environ['OMP_NUM_THREADS'] = '1'

        set_seed(seed=42)

        train_dataset = MultimodalDataset(
            data_files=config.CSV_FILE_PATH,
            image_dirs=config.DCM_DIR_PATH,
            mask_dir=config.IMAGE_DIR_PATH,
            target_image_count=config.TARGET_IMAGE_COUNT,
            img_dimensions=config.IMAGE_DIMENSIONS,
            augment=config.USE_AUGMENTATION,
            selected_feature_count=config.SELECTED_FEATURE_COUNT,
        )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = SResFormer()

        trainer = Trainer(model, num_structured_features=config.SELECTED_FEATURE_COUNT, batch_size=config.BATCH_SIZE)

        trainer.prepare_data(train_dataset)

        trainer.train()
    elif args.mode == "test":
        set_seed(seed=42)

        scaler = joblib.load('your_scaler_path.pkl')
        selector = joblib.load('your_selector_path.pkl')

        external_csv_list = config.EXTERNAL_CSV_FILE_PATH
        external_dcm_dirs = config.EXTERNAL_DCM_DIRS
        external_mask_dirs = config.EXTERNAL_MASK_DIRS

        model_path = "your_model_dir_path"
        model = SResFormer()
        trainer = Trainer(model, num_structured_features=config.SELECTED_FEATURE_COUNT)

        trainer.model.load_state_dict(torch.load(model_path), strict=False)

        trainer.validate_external_data(external_csv_list=external_csv_list,
                                        external_dcm_dirs=external_dcm_dirs,
                                        external_mask_dirs=external_mask_dirs,
                                        scaler=scaler,
                                        selector=selector,
                                        epoch=epoch,)

            
