import cv2
import os
import glob

# Tentukan jalur dataset dan subfolder
dataset_path = r'data/CardiacMRIDataset'  # Ganti dengan jalur dataset Anda

# Fungsi untuk melakukan rotasi pada gambar
def rotate_image(image, angle):
    (h, w) = image.shape[:2]  # Dapatkan tinggi dan lebar gambar
    center = (w / 2, h / 2)  # Tentukan titik pusat rotasi
    M = cv2.getRotationMatrix2D(center, angle, 1.0)  # Matriks rotasi dengan sudut tertentu dan skala 1.0
    rotated = cv2.warpAffine(image, M, (w, h))  # Terapkan rotasi pada gambar
    return rotated  # Kembalikan gambar hasil rotasi

# Fungsi untuk melakukan augmentasi pada gambar dan masker
def augment_images_and_masks(angle, rotation_folder):
    # Augmentasi Gambar
    output_base_dir_image = os.path.join(dataset_path, 'augmentasi', rotation_folder, 'image')  # Direktori untuk menyimpan gambar hasil augmentasi
    if not os.path.exists(output_base_dir_image):  # Cek apakah direktori ada, jika tidak buat direktori
        os.makedirs(output_base_dir_image)

    # Iterasi melalui direktori gambar di dalam dataset
    for subfolder_name in ['es_training', 'ed_training']:
        subfolder_path = os.path.join(dataset_path, subfolder_name)  # Direktori gambar input
        output_subfolder_path = os.path.join(output_base_dir_image, subfolder_name)  # Direktori output untuk menyimpan gambar yang dirotasi

        # Pastikan direktori output subfolder ada, jika tidak buat direktori
        if not os.path.exists(output_subfolder_path):
            os.makedirs(output_subfolder_path)

        # Iterasi melalui setiap file gambar dalam subdirektori
        for img_path in glob.glob(os.path.join(subfolder_path, '*.jpg')):
            # Baca gambar
            image = cv2.imread(img_path)

            if image is None:  # Cek apakah gambar berhasil dimuat
                print(f"Error: Tidak dapat memuat gambar {img_path}")
                continue  # Lewati gambar jika tidak dapat dimuat

            # Lakukan rotasi pada gambar
            rotated_image = rotate_image(image, angle)

            # Tentukan jalur penyimpanan gambar hasil rotasi
            base_name, ext = os.path.splitext(os.path.basename(img_path))
            save_path = os.path.join(output_subfolder_path, f"{base_name}_rotated{ext}")

            # Simpan gambar hasil rotasi
            cv2.imwrite(save_path, rotated_image)

            print(f"Gambar hasil rotasi disimpan di: {save_path}")

    # Augmentasi Masker
    output_base_dir_mask = os.path.join(dataset_path, 'augmentasi', rotation_folder, 'mask')  # Direktori untuk menyimpan masker hasil augmentasi
    if not os.path.exists(output_base_dir_mask):  # Cek apakah direktori ada, jika tidak buat direktori
        os.makedirs(output_base_dir_mask)

    # Iterasi melalui direktori masker di dalam dataset
    for subfolder_name in ['es_training_gt', 'ed_training_gt']:
        subfolder_path = os.path.join(dataset_path, subfolder_name)  # Direktori masker input
        output_subfolder_path = os.path.join(output_base_dir_mask, subfolder_name)  # Direktori output untuk menyimpan masker yang dirotasi

        # Pastikan direktori output subfolder ada, jika tidak buat direktori
        if not os.path.exists(output_subfolder_path):
            os.makedirs(output_subfolder_path)

        # Iterasi melalui setiap file masker dalam subdirektori
        for img_path in glob.glob(os.path.join(subfolder_path, '*.jpg')):
            # Baca masker
            image = cv2.imread(img_path)

            if image is None:  # Cek apakah masker berhasil dimuat
                print(f"Error: Tidak dapat memuat masker {img_path}")
                continue  # Lewati masker jika tidak dapat dimuat

            # Lakukan rotasi pada masker
            rotated_image = rotate_image(image, angle)

            # Tentukan jalur penyimpanan masker hasil rotasi
            base_name, ext = os.path.splitext(os.path.basename(img_path))
            save_path = os.path.join(output_subfolder_path, f"{base_name}_rotated{ext}")

            # Simpan masker hasil rotasi
            cv2.imwrite(save_path, rotated_image)

            print(f"Masker hasil rotasi disimpan di: {save_path}")

# Rotasi gambar dan masker sebesar 15 derajat
augment_images_and_masks(15, 'rotate_15')

# Rotasi gambar dan masker sebesar 30 derajat
augment_images_and_masks(30, 'rotate_30')
