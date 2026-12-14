import os  # Mengimpor modul os untuk berinteraksi dengan struktur file sistem operasi
import cv2  # Mengimpor OpenCV untuk pemrosesan gambar
import glob  # Mengimpor glob untuk pencocokan pola jalur file

# Mendefinisikan path dataset
dataset_path = r'data/CardiacMRIDataset'  # Jalur utama dataset tempat gambar dan masker asli disimpan

# Fungsi untuk melakukan augmentasi flipping pada gambar dan masker
def flip_images_and_masks(flip_code, flip_type):
    # Augmentasi untuk gambar
    # Membuat direktori output untuk menyimpan gambar yang di-flip berdasarkan tipe flipping (horizontal/vertikal)
    output_base_dir_image = os.path.join(dataset_path, 'augmentasi', f'flipping_{flip_type}', 'image')
    if not os.path.exists(output_base_dir_image):  # Mengecek apakah direktori sudah ada
        os.makedirs(output_base_dir_image)  # Jika belum ada, buat direktori baru

    # Melakukan iterasi pada direktori gambar dalam dataset
    for subfolder_name in ['es_training', 'ed_training']:  # Subfolder untuk gambar pelatihan
        subfolder_path = os.path.join(dataset_path, subfolder_name)  # Jalur ke direktori gambar asli
        output_subfolder_path = os.path.join(output_base_dir_image, subfolder_name)  # Jalur untuk menyimpan gambar yang sudah di-flip

        # Memastikan bahwa subdirektori output ada
        if not os.path.exists(output_subfolder_path):  # Jika tidak ada, buat direktori
            os.makedirs(output_subfolder_path)

        # Melakukan iterasi pada file gambar di setiap subdirektori
        for img_path in glob.glob(os.path.join(subfolder_path, '*.jpg')):  # Mencari semua file gambar dengan ekstensi .jpg
            # Membaca gambar
            image = cv2.imread(img_path)

            if image is None:  # Jika gambar gagal dimuat
                print(f"Error: Tidak dapat memuat gambar {img_path}")
                continue  # Lanjutkan ke gambar berikutnya

            # Melakukan flipping (vertikal, horizontal, atau keduanya)
            flipped_image = cv2.flip(image, flip_code)

            # Membuat jalur simpan untuk gambar yang sudah di-flip
            base_name, ext = os.path.splitext(os.path.basename(img_path))  # Mendapatkan nama dasar dan ekstensi file
            save_path = os.path.join(output_subfolder_path, f"{base_name}_flipped_{flip_type}{ext}")  # Membuat nama file baru

            # Menyimpan gambar yang sudah di-flip
            cv2.imwrite(save_path, flipped_image)

            print(f"Gambar yang di-flip disimpan di: {save_path}")

    # Augmentasi untuk masker
    # Membuat direktori output untuk menyimpan masker yang di-flip berdasarkan tipe flipping
    output_base_dir_mask = os.path.join(dataset_path, 'augmentasi', f'flipping_{flip_type}', 'mask')
    if not os.path.exists(output_base_dir_mask):  # Mengecek apakah direktori sudah ada
        os.makedirs(output_base_dir_mask)  # Jika belum ada, buat direktori baru

    # Melakukan iterasi pada direktori masker dalam dataset
    for subfolder_name in ['es_training_gt', 'ed_training_gt']:  # Subfolder untuk masker pelatihan
        subfolder_path = os.path.join(dataset_path, subfolder_name)  # Jalur ke direktori masker asli
        output_subfolder_path = os.path.join(output_base_dir_mask, subfolder_name)  # Jalur untuk menyimpan masker yang sudah di-flip

        # Memastikan bahwa subdirektori output ada
        if not os.path.exists(output_subfolder_path):  # Jika tidak ada, buat direktori
            os.makedirs(output_subfolder_path)

        # Melakukan iterasi pada file masker di setiap subdirektori
        for img_path in glob.glob(os.path.join(subfolder_path, '*.jpg')):  # Mencari semua file masker dengan ekstensi .jpg
            # Membaca masker
            mask_image = cv2.imread(img_path)

            if mask_image is None:  # Jika masker gagal dimuat
                print(f"Error: Tidak dapat memuat masker {img_path}")
                continue  # Lanjutkan ke masker berikutnya

            # Melakukan flipping (vertikal, horizontal, atau keduanya)
            flipped_mask = cv2.flip(mask_image, flip_code)

            # Membuat jalur simpan untuk masker yang sudah di-flip
            base_name, ext = os.path.splitext(os.path.basename(img_path))  # Mendapatkan nama dasar dan ekstensi file
            save_path = os.path.join(output_subfolder_path, f"{base_name}_flipped_{flip_type}{ext}")  # Membuat nama file baru

            # Menyimpan masker yang sudah di-flip
            cv2.imwrite(save_path, flipped_mask)

            print(f"Masker yang di-flip disimpan di: {save_path}")

# Flip secara horizontal (flip_code = 1)
flip_images_and_masks(1, 'horizontal')

# Flip secara vertikal (flip_code = 0)
flip_images_and_masks(0, 'vertical')
