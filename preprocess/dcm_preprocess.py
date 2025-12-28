import os
import numpy as np
import pydicom
import cv2
from multiprocessing import Pool


def hu_window(img, ds, hu_min=0, hu_max=200):
    intercept = ds.RescaleIntercept if 'RescaleIntercept' in ds else 0
    slope = ds.RescaleSlope if 'RescaleSlope' in ds else 1

    hu_img = img.astype(np.float32) * slope + intercept
    mask = (hu_img >= hu_min) & (hu_img <= hu_max)
    filtered = img.copy()
    filtered[~mask] = 0
    return filtered, mask.astype(np.uint8)


def morphological_cleanup(mask, kernel_size=5, iterations=1):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=iterations)


def apply_mask(original_img, cleaned_mask):
    result = original_img.copy()
    result[cleaned_mask == 0] = 0
    return result


def preprocess_dicom_folder(input_dir, output_dir):
    try:
        os.makedirs(output_dir, exist_ok=True)
        processed_count = 0

        for root, _, files in os.walk(input_dir):
            for file in files:
                if not file.lower().endswith('.dcm'):
                    continue

                input_path = os.path.join(root, file)
                output_path = os.path.join(output_dir, file)

                try:
                    ds = pydicom.dcmread(input_path)
                    img = ds.pixel_array

                    filtered_img, mask = hu_window(img, ds)
                    cleaned_mask = morphological_cleanup(mask)
                    final_img = apply_mask(filtered_img, cleaned_mask)

                    if final_img.dtype != ds.pixel_array.dtype:
                        final_img = final_img.astype(ds.pixel_array.dtype)

                    ds.PixelData = final_img.tobytes()
                    ds.Rows, ds.Columns = final_img.shape
                    ds.save_as(output_path)

                    processed_count += 1

                except Exception as e:
                    pass

        return True

    except Exception as e:
        return False


def process_single_patient(patient_folder):
    input_base = os.path.normpath("your_input_base_path")
    output_base = os.path.normpath("your_output_base_path")

    input_dir = os.path.join(input_base, patient_folder)
    output_dir = os.path.join(output_base, patient_folder)

    if os.path.isdir(input_dir):
        return preprocess_dicom_folder(input_dir, output_dir)
    return False


if __name__ == "__main__":
    input_base_dir = os.path.normpath("your_input_base_path")
    output_base_dir = os.path.normpath("your_output_base_path")

    patient_folders = [
        f for f in os.listdir(input_base_dir)
        if os.path.isdir(os.path.join(input_base_dir, f))
    ]

    os.makedirs(output_base_dir, exist_ok=True)

    with Pool(processes=os.cpu_count()) as pool:
        results = pool.map(process_single_patient, patient_folders)

    success_count = sum(results)
