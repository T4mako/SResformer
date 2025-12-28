import os
import numpy as np
import pydicom
import cv2
import random
from multiprocessing import Pool
from functools import partial


def load_dcm_image(dcm_path):
    ds = pydicom.dcmread(dcm_path)
    img = ds.pixel_array
    return img, ds


def save_dcm_image(ds, img, output_path):
    if img.dtype != ds.pixel_array.dtype:
        img = img.astype(ds.pixel_array.dtype)
    ds.PixelData = img.tobytes()
    ds.save_as(output_path)


def random_flip(img, mask, p=0.5):
    if random.random() < p:
        flip_code = random.choice([-1, 0, 1])
        img = cv2.flip(img, flip_code)
        mask = cv2.flip(mask, flip_code)
    return img, mask


def random_rotate(img, mask, max_angle=15):
    angle = random.uniform(-max_angle, max_angle)
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)

    border_value = 0 if img.dtype.kind in ['u', 'i'] else 0.0
    img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=border_value)
    mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=border_value)
    return img, mask


def random_scale(img, mask, scale_range=(0.8, 1.2)):
    scale = random.uniform(*scale_range)
    h, w = img.shape[:2]
    new_h, new_w = int(h * scale), int(w * scale)

    img_interpolation = cv2.INTER_LINEAR if img.dtype.kind == 'f' else cv2.INTER_LINEAR_EXACT
    mask_interpolation = cv2.INTER_NEAREST

    img = cv2.resize(img, (new_w, new_h), interpolation=img_interpolation)
    mask = cv2.resize(mask, (new_w, new_h), interpolation=mask_interpolation)

    border_value = 0 if img.dtype.kind in ['u', 'i'] else 0.0

    if scale < 1.0:
        pad_h = h - new_h
        pad_w = w - new_w
        img = cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=border_value)
        mask = cv2.copyMakeBorder(mask, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=border_value)
    else:
        img = img[:h, :w]
        mask = mask[:h, :w]

    return img, mask


def augment_patient(patient_name, dcm_dir, mask_dir, output_dir, num_augment=3):
    for i in range(1, num_augment + 1):
        os.makedirs(os.path.join(output_dir, 'dcm', f'{patient_name}_{i}'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'mask', f'{patient_name}_{i}'), exist_ok=True)

    dcm_files = sorted([
        os.path.join(root, file)
        for root, _, files in os.walk(os.path.join(dcm_dir, patient_name))
        for file in files if file.lower().endswith('.dcm')
    ])
    mask_files = sorted([
        os.path.join(root, file)
        for root, _, files in os.walk(os.path.join(mask_dir, patient_name))
        for file in files if file.lower().endswith('.dcm')
    ])

    dcm_imgs, dcm_dss = zip(*(load_dcm_image(path) for path in dcm_files))
    mask_imgs, mask_dss = zip(*(load_dcm_image(path) for path in mask_files))

    for i in range(1, num_augment + 1):
        flip_flag = random.random() < 0.5
        flip_code = random.choice([-1, 0, 1]) if flip_flag else None
        rotate_angle = random.uniform(-15, 15)
        scale_factor = random.uniform(0.8, 1.2)

        for idx, (dcm_img, dcm_ds, mask_img, mask_ds) in enumerate(zip(dcm_imgs, dcm_dss, mask_imgs, mask_dss)):
            h, w = dcm_img.shape[:2]

            if dcm_img.shape != mask_img.shape:
                mask_img = cv2.resize(mask_img, (w, h), interpolation=cv2.INTER_NEAREST)

            aug_dcm = dcm_img.copy()
            aug_mask = mask_img.copy()

            if flip_flag:
                aug_dcm = cv2.flip(aug_dcm, flip_code)
                aug_mask = cv2.flip(aug_mask, flip_code)

            center = (w // 2, h // 2)
            M_rotate = cv2.getRotationMatrix2D(center, rotate_angle, 1.0)
            border_value = 0 if aug_dcm.dtype.kind in ['u', 'i'] else 0.0
            aug_dcm = cv2.warpAffine(aug_dcm, M_rotate, (w, h), flags=cv2.INTER_LINEAR, borderValue=border_value)
            aug_mask = cv2.warpAffine(aug_mask, M_rotate, (w, h), flags=cv2.INTER_NEAREST, borderValue=border_value)

            new_h, new_w = int(h * scale_factor), int(w * scale_factor)
            img_interp = cv2.INTER_LINEAR if aug_dcm.dtype.kind == 'f' else cv2.INTER_LINEAR_EXACT
            aug_dcm = cv2.resize(aug_dcm, (new_w, new_h), interpolation=img_interp)
            aug_mask = cv2.resize(aug_mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

            if scale_factor < 1.0:
                pad_h = h - new_h
                pad_w = w - new_w
                aug_dcm = cv2.copyMakeBorder(aug_dcm, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=border_value)
                aug_mask = cv2.copyMakeBorder(aug_mask, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=border_value)
            else:
                aug_dcm = aug_dcm[:h, :w]
                aug_mask = aug_mask[:h, :w]

            dcm_filename = os.path.basename(dcm_files[idx])
            mask_filename = os.path.basename(mask_files[idx])
            save_dcm_image(dcm_ds, aug_dcm, os.path.join(output_dir, 'dcm', f'{patient_name}_{i}', dcm_filename))
            save_dcm_image(mask_ds, aug_mask, os.path.join(output_dir, 'mask', f'{patient_name}_{i}', mask_filename))


def main():
    input_dcm_dir = 'your_dcm_dir'
    input_mask_dir = 'your_mask_dir'
    output_dir = 'your_output_dir'

    patient_names = [d for d in os.listdir(input_dcm_dir) if os.path.isdir(os.path.join(input_dcm_dir, d))]

    with Pool(processes=os.cpu_count()) as pool:
        pool.map(partial(augment_patient,
                         dcm_dir=input_dcm_dir,
                         mask_dir=input_mask_dir,
                         output_dir=output_dir,
                         num_augment=3),
                 patient_names)


if __name__ == "__main__":
    main()
