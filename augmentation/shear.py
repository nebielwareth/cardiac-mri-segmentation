import cv2
import numpy as np
import os
import glob

# Tentukan jalur dataset dan subfolder
dataset_path = r'data/CardiacMRIDataset'  # Ganti dengan jalur dataset Anda

# Fungsi untuk menerapkan transformasi shear pada gambar
def shear_image(image, shear_angle):
    (h, w) = image.shape[:2]  # Dapatkan tinggi dan lebar gambar

    # Konversi sudut shear dari derajat ke radian
    shear_radians = np.deg2rad(shear_angle)

    # Tentukan matriks shear untuk transformasi shear horizontal
    shear_matrix = np.array([[1, np.tan(shear_radians), 0], [0, 1, 0]])

    # Terapkan transformasi affine pada gambar (shear)
    sheared_image = cv2.warpAffine(image, shear_matrix, (w, h))

    return sheared_image  # Kembalikan gambar yang sudah di-shear

# Fungsi untuk melakukan augmentasi shear dengan sudut tertentu dan menyimpan hasilnya
def augment_shear(shear_angle, subfolder, save_folder_name):
    # Tentukan direktori untuk menyimpan gambar yang di-augmentasi
    output_base_dir_image = os.path.join(dataset_path, 'augmentasi', save_folder_name, 'image')
    if not os.path.exists(output_base_dir_image):  # Buat direktori jika belum ada
        os.makedirs(output_base_dir_image)

    # Iterasi melalui direktori gambar dalam dataset ('es_training' dan 'ed_training')
    for subfolder_name in ['es_training', 'ed_training']:
        subfolder_path = os.path.join(dataset_path, subfolder_name)  # Jalur ke direktori gambar asli
        output_subfolder_path = os.path.join(output_base_dir_image, subfolder_name)  # Jalur untuk menyimpan gambar yang sudah di-shear

        # Buat direktori untuk menyimpan gambar hasil shear jika belum ada
        if not os.path.exists(output_subfolder_path):
            os.makedirs(output_subfolder_path)

        # Iterasi melalui setiap file gambar di subfolder saat ini
        for img_path in glob.glob(os.path.join(subfolder_path, '*.jpg')):
            # Baca file gambar
            image = cv2.imread(img_path)

            if image is None:  # Periksa apakah gambar berhasil dimuat
                print(f"Error: Tidak dapat memuat gambar {img_path}")
                continue  # Lewati gambar saat ini jika ada error

            # Lakukan augmentasi shear pada gambar
            sheared_image = shear_image(image, shear_angle)

            # Tentukan jalur untuk menyimpan gambar hasil shear
            base_name, ext = os.path.splitext(os.path.basename(img_path))
            save_path = os.path.join(output_subfolder_path, f"{base_name}_sheared_{shear_angle}{ext}")

            # Simpan gambar hasil shear ke jalur yang ditentukan
            cv2.imwrite(save_path, sheared_image)

            # Cetak pesan untuk konfirmasi bahwa gambar berhasil disimpan
            print(f"Gambar hasil shear disimpan di: {save_path}")

    # Tentukan direktori untuk menyimpan masker yang di-augmentasi
    output_base_dir_mask = os.path.join(dataset_path, 'augmentasi', save_folder_name, 'mask')
    if not os.path.exists(output_base_dir_mask):  # Buat direktori jika belum ada
        os.makedirs(output_base_dir_mask)

    # Iterasi melalui direktori masker dalam dataset ('es_training_gt' dan 'ed_training_gt')
    for subfolder_name in ['es_training_gt', 'ed_training_gt']:
        subfolder_path = os.path.join(dataset_path, subfolder_name)  # Jalur ke direktori masker asli
        output_subfolder_path = os.path.join(output_base_dir_mask, subfolder_name)  # Jalur untuk menyimpan masker hasil shear

        # Buat direktori untuk menyimpan masker hasil shear jika belum ada
        if not os.path.exists(output_subfolder_path):
            os.makedirs(output_subfolder_path)

        # Iterasi melalui setiap file masker di subfolder saat ini
        for img_path in glob.glob(os.path.join(subfolder_path, '*.jpg')):
            # Baca file masker
            image = cv2.imread(img_path)

            if image is None:  # Periksa apakah masker berhasil dimuat
                print(f"Error: Tidak dapat memuat masker {img_path}")
                continue  # Lewati masker saat ini jika ada error

            # Lakukan augmentasi shear pada masker
            sheared_image = shear_image(image, shear_angle)

            # Tentukan jalur untuk menyimpan masker hasil shear
            base_name, ext = os.path.splitext(os.path.basename(img_path))
            save_path = os.path.join(output_subfolder_path, f"{base_name}_sheared_{shear_angle}{ext}")

            # Simpan masker hasil shear ke jalur yang ditentukan
            cv2.imwrite(save_path, sheared_image)

            # Cetak pesan untuk konfirmasi bahwa masker berhasil disimpan
            print(f"Masker hasil shear disimpan di: {save_path}")

# Lakukan augmentasi shear untuk sudut 15 dan 30 derajat, simpan hasilnya di folder terpisah
augment_shear(15, dataset_path, 'shearing_15_degrees')  # Simpan transformasi shear dengan sudut 15 derajat di satu folder
augment_shear(30, dataset_path, 'shearing_30_degrees')  # Simpan transformasi shear dengan sudut 30 derajat di folder lain
