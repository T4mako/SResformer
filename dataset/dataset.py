import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import cv2
import pydicom
from scipy.interpolate import interp1d
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
import torchio as tio

class CTAugmenter:
    def __init__(self):
        self.transform = tio.Compose([
            tio.RandomFlip(axes=(0, 1), flip_probability=0.5),
            tio.RandomAffine(scales=(0.9, 1.1), degrees=10, translation=(5, 5, 3)),
            tio.RandomGamma(log_gamma=(0.8, 1.2))
        ])

    def __call__(self, image):
        if isinstance(image, np.ndarray):
            image = torch.tensor(image)
            image = self.transform(image)
        return image


class MultimodalDataset(Dataset):
    def __init__(self,
                 data_files,
                 image_dirs,
                 mask_dir,
                 target_image_count,
                 img_dimensions,
                 selected_feature_count,
                 transform=None,
                 augment=None,
                 scaler=None,
                 selector=None,
                 image_scaler=None,
                 image_selector=None):
        if not isinstance(data_files, list):
            raise ValueError("data_files must be a list of CSV file paths")

        data_list = []
        for file in data_files:
            if not os.path.exists(file):
                raise FileNotFoundError(f"File not found: {file}")
            df = pd.read_csv(file)
            data_list.append(df)

        self.data = pd.concat(data_list, ignore_index=True).drop_duplicates()
        self.image_dirs = image_dirs if isinstance(image_dirs, list) else [image_dirs]
        self.mask_dir = mask_dir
        self.image_dimensions = img_dimensions
        self.target_image_count = target_image_count
        self.transform = transform
        self.augment = augment
        self.selected_feature_count = selected_feature_count

        X = self.data.iloc[:, 2:]
        y = self.data.iloc[:, 1]

        if scaler is None and selector is None:
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X)
            self.selector = SelectKBest(f_classif, k=selected_feature_count)
            self.X_selected = self.selector.fit_transform(X_scaled, y)
        else:
            self.scaler = scaler
            self.selector = selector
            X_scaled = self.scaler.transform(X)
            self.X_selected = self.selector.transform(X_scaled)
            feature_names = X.columns
            mask = self.selector.get_support()
            selected_feature_names = feature_names[mask]
        self.y = y


    def __len__(self):
        return len(self.data)

    def find_patient_folder(self, patient_name):
        for image_dir in self.image_dirs:
            potential_path = os.path.join(image_dir, patient_name)
            if os.path.exists(potential_path):
                return potential_path
        return None

    def load_dicom_series(self, folder_path, target_image_count, image_dimensions):
        dicom_paths = []
        for root, _, files in os.walk(folder_path):
            dicom_paths.extend([os.path.join(root, f) for f in files if f.lower().endswith('.dcm')])

        if not dicom_paths:
            raise RuntimeError(f"No DICOM files found in {folder_path}")

        slices = []
        for path in dicom_paths:
            try:
                ds = pydicom.dcmread(path, stop_before_pixels=True)
                slice_pos = float(getattr(ds, 'SliceLocation', 0))
                instance_num = int(getattr(ds, 'InstanceNumber', 0))
                image_pos = list(map(float, getattr(ds, 'ImagePositionPatient', [0, 0, 0])))

                slices.append({
                    'path': path,
                    'instance_number': instance_num,
                    'slice_location': slice_pos,
                    'image_position': image_pos
                })
            except Exception as e:
                raise RuntimeError(f"Failed to read DICOM metadata: {path} - {str(e)}")

        try:
            slices.sort(key=lambda s: (s['image_position'][2], s['instance_number']))
        except:
            slices.sort(key=lambda s: (s['slice_location'], s['instance_number']))

        all_images = []
        for slice_info in slices:
            ds = pydicom.dcmread(slice_info['path'])
            img = ds.pixel_array.astype(np.float32)

            rescale_slope = getattr(ds, 'RescaleSlope', 1.0)
            rescale_intercept = getattr(ds, 'RescaleIntercept', 0.0)
            hu_img = img * rescale_slope + rescale_intercept

            hu_img = np.clip(hu_img, -100, 300)

            img_resized = cv2.resize(hu_img, image_dimensions)
            all_images.append(img_resized)

        all_images = np.array(all_images, dtype=np.float32)

        if len(all_images) < target_image_count:
            num_frames, height, width = all_images.shape
            x = np.linspace(0, num_frames - 1, num_frames)
            x_new = np.linspace(0, num_frames - 1, target_image_count)

            interpolated_images = np.zeros((target_image_count, height, width))

            for i in range(height):
                for j in range(width):
                    interpolator = interp1d(x, all_images[:, i, j], kind='linear', fill_value="extrapolate")
                    interpolated_images[:, i, j] = interpolator(x_new)

            images = interpolated_images

        elif len(all_images) > target_image_count:
            indices = np.linspace(0, len(all_images) - 1, target_image_count).astype(int)
            images = all_images[indices]

        else:
            images = all_images

        return np.stack(images, axis=0)

    def load_mask_series(self, mask_folder):
        mask_slices = []

        for file_name in os.listdir(mask_folder):
            if not file_name.endswith('.dcm'):
                continue
            path = os.path.join(mask_folder, file_name)
            try:
                ds = pydicom.dcmread(path, stop_before_pixels=True)
                slice_pos = float(getattr(ds, 'SliceLocation', 0))
                instance_num = int(getattr(ds, 'InstanceNumber', 0))
                image_pos = list(map(float, getattr(ds, 'ImagePositionPatient', [0, 0, 0])))

                mask_slices.append({
                    'path': path,
                    'instance_number': instance_num,
                    'slice_location': slice_pos,
                    'image_position': image_pos
                })
            except Exception as e:
                raise RuntimeError(f"Failed to read mask DICOM metadata: {path} - {str(e)}")

        try:
            mask_slices.sort(key=lambda s: (s['image_position'][2], s['instance_number']))
        except:
            mask_slices.sort(key=lambda s: (s['slice_location'], s['instance_number']))

        all_masks = []
        for slice_info in mask_slices:
            ds = pydicom.dcmread(slice_info['path'])
            mask = ds.pixel_array.astype(np.float32)
            mask = (mask - np.min(mask)) / (np.max(mask) - np.min(mask) + 1e-6)
            mask_resized = cv2.resize(mask, self.image_dimensions)
            all_masks.append(mask_resized)

        return np.array(all_masks, dtype=np.float32)

    def resample_images(self, images):
        num_frames, height, width = images.shape
        if num_frames < self.target_image_count:
            x = np.linspace(0, num_frames - 1, num_frames)
            x_new = np.linspace(0, num_frames - 1, self.target_image_count)
            interpolated_images = np.zeros((self.target_image_count, height, width))
            for i in range(height):
                for j in range(width):
                    interpolator = interp1d(x, images[:, i, j], kind='linear', fill_value="extrapolate")
                    interpolated_images[:, i, j] = interpolator(x_new)
            return interpolated_images
        elif num_frames > self.target_image_count:
            indices = np.linspace(0, num_frames - 1, self.target_image_count).astype(int)
            return images[indices]
        else:
            return images

    def __getitem__(self, idx):
        patient_name = self.data.iloc[idx, 0]
        label = int(self.y.iloc[idx])

        ct_folder_path = self.find_patient_folder(patient_name)
        if ct_folder_path is None:
            raise FileNotFoundError(f"CT image folder not found for patient {patient_name}")

        ct_images = self.load_dicom_series(folder_path=ct_folder_path,
                                           target_image_count=self.target_image_count,
                                           image_dimensions=self.image_dimensions)
        ct_images = self.resample_images(ct_images)

        mask_folder_path = None
        if isinstance(self.mask_dir, list):
            for dir_path in self.mask_dir:
                potential_path = os.path.join(dir_path, patient_name)
                if os.path.exists(potential_path):
                    mask_folder_path = potential_path
                    break
        else:
            mask_folder_path = os.path.join(self.mask_dir, patient_name)

        if mask_folder_path is None or not os.path.exists(mask_folder_path):
            raise FileNotFoundError(f"Mask folder not found for patient {patient_name}")

        mask_images = self.load_mask_series(mask_folder_path)
        mask_images = self.resample_images(mask_images)

        ct_images = np.expand_dims(ct_images, axis=1)
        mask_images = np.expand_dims(mask_images, axis=1)

        if self.augment:
            augmenter = CTAugmenter()
            ct_images = augmenter(ct_images)
            mask_images = augmenter(mask_images)

        if self.transform:
            ct_images = self.transform(ct_images)
            mask_images = self.transform(mask_images)

        structured_data = torch.tensor(self.X_selected[idx], dtype=torch.float32)

        return {
            'ct_images': ct_images if isinstance(ct_images, torch.Tensor) else torch.tensor(ct_images,dtype=torch.float32),
            'mask_images': mask_images if isinstance(mask_images, torch.Tensor) else torch.tensor(mask_images,dtype=torch.float32),
            'structured_data': structured_data,
            'label': label if isinstance(label, torch.Tensor) else torch.tensor(label, dtype=torch.long),
            'patient_name': patient_name
        }
