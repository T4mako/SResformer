import os
import pandas as pd
import numpy as np
import pydicom
import cv2
import random
from glob import glob
from tqdm import tqdm

CSV_PATH = "your_csv_path"
DCM_DIR = ["your_dcm_dir"]
MASK_DIR = "your_mask_dir"
OUTPUT_DCM_DIR = "your_output_dcm_dir"
OUTPUT_MASK_DIR = "your_output_mask_dir"

ROTATE_RANGE = 30

def get_rotation_matrix(shape, angle):
    center = (shape[1] // 2, shape[0] // 2)
    return cv2.getRotationMatrix2D(center, angle, 1.0)

def rotate_image(img, angle):
    rot_mat = get_rotation_matrix(img.shape, angle)
    return cv2.warpAffine(img, rot_mat, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR)

def rotate_dicom_file(dcm_path, angle):
    ds = pydicom.dcmread(dcm_path)
    img = ds.pixel_array
    rotated = rotate_image(img, angle)

    if rotated.dtype != img.dtype:
        rotated = rotated.astype(img.dtype)

    ds.PixelData = rotated.tobytes()
    ds.Rows, ds.Columns = rotated.shape
    return ds

def find_patient_dir(patient_name, dcm_dirs):
    for base_dir in dcm_dirs:
        patient_path = os.path.join(base_dir, patient_name)
        if os.path.isdir(patient_path):
            return patient_path
    return None

def process_patient(source_name, new_name):
    angle = random.uniform(-ROTATE_RANGE, ROTATE_RANGE)

    dcm_input = find_patient_dir(source_name, DCM_DIR)
    if dcm_input is None:
        return
    mask_input = os.path.join(MASK_DIR, source_name)
    if not os.path.isdir(mask_input):
        return

    dcm_output = os.path.join(OUTPUT_DCM_DIR, new_name)
    mask_output = os.path.join(OUTPUT_MASK_DIR, new_name)
    os.makedirs(dcm_output, exist_ok=True)
    os.makedirs(mask_output, exist_ok=True)

    dcm_files = sorted(glob(os.path.join(dcm_input, "**", "*.dcm"), recursive=True))
    mask_files = sorted(glob(os.path.join(mask_input, "*.dcm")))

    if len(dcm_files) != len(mask_files):
        return

    for dcm_fp, mask_fp in zip(dcm_files, mask_files):
        try:
            dcm_ds = rotate_dicom_file(dcm_fp, angle)
            mask_ds = rotate_dicom_file(mask_fp, angle)

            dcm_filename = os.path.basename(dcm_fp)
            mask_filename = os.path.basename(mask_fp)

            dcm_ds.save_as(os.path.join(dcm_output, dcm_filename))
            mask_ds.save_as(os.path.join(mask_output, mask_filename))

        except Exception as e:
            pass

def main():
    df = pd.read_csv(CSV_PATH)
    target_rows = df[df["患者姓名"].str.contains("_")]

    for name in tqdm(target_rows["患者姓名"]):
        if "_" in name:
            original_name = name.split("_")[0]
            process_patient(original_name, name)

if __name__ == "__main__":
    main()
