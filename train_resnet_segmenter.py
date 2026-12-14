# %%
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms
from PIL import Image
import os
import re
import matplotlib.pyplot as plt
import numpy as np


# %%
torch.cuda.is_available()
torch.cuda.get_device_name(0)

# %%
# Kelas Dataset
class MRIDataset(Dataset):
    def __init__(self, image_dir, label_dir, transform=None, label_transform=None):
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.transform = transform
        self.label_transform = label_transform
        
        # Mengurutkan file berdasarkan angka yang terkandung dalam nama file
        self.images = sorted(os.listdir(image_dir), key=self._get_number_from_filename)
        self.labels = sorted(os.listdir(label_dir), key=self._get_number_from_filename)

    def _get_number_from_filename(self, filename):
        # Ekstrak angka dari nama file, misalnya dari 'image_001.jpg' menjadi 1
        match = re.search(r'(\d+)', filename)
        return int(match.group(1)) if match else 0

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.images[idx])
        label_path = os.path.join(self.label_dir, self.labels[idx])
        
        image = Image.open(img_path).convert("RGB")
        label = Image.open(label_path).convert("L")  # Mask segmentasi dalam grayscale
        
        if self.transform:
            image = self.transform(image)
        
        if self.label_transform:
            label = self.label_transform(label)
        
        # Memastikan ukuran label dan gambar sama
        if image.size()[-2:] != label.size()[-2:]:
            raise ValueError(f"Ukuran gambar dan label tidak cocok: {image.size()} vs {label.size()}")
        
        return image, label


# %%
# Path direktori
# Pastikan untuk memilih satu set data ('ed' atau 'es') dengan mengomentari yang lain
# Contoh untuk 'ed' dataset:
# train_image_dir = r"data/ed_training"
# train_label_dir = r"data/ed_training_gt"
# test_image_dir = r"data/ed_testing"
# test_label_dir = r"data/ed_testing_gt"

# Contoh untuk 'es' dataset:
train_image_dir = r"data/es_training"
train_label_dir = r"data/es_training_gt"
test_image_dir = r"data/es_testing"
test_label_dir = r"data/es_testing_gt"


# %%
# Mendapatkan daftar semua file dan folder di dalam train_image_dir
files = os.listdir(train_image_dir)
files1 = os.listdir(test_image_dir)

# Menghitung jumlah file/folder
print(f"Jumlah file/folder di '{train_image_dir}': {len(files)}")
print(f"Jumlah file/folder di '{train_image_dir}': {len(files1)}")


# %%
# Transformasi untuk gambar dan label
train_transform = transforms.Compose([
    transforms.Resize((256, 256)),                # Resize gambar ke ukuran tetap
    transforms.ToTensor(),
])

label_transform = transforms.Compose([
    transforms.Resize((256, 256)),  # Memastikan ukuran label cocok dengan ukuran input
    transforms.ToTensor(),
])


# %%
# Dataset dan DataLoader
full_train_dataset = MRIDataset(train_image_dir, train_label_dir, train_transform, label_transform)
test_dataset = MRIDataset(test_image_dir, test_label_dir, train_transform, label_transform)

# Membagi full_train_dataset menjadi train dan val dengan rasio 80-20
train_size = int(0.8 * len(full_train_dataset))
val_size = len(full_train_dataset) - train_size
train_dataset, val_dataset = random_split(full_train_dataset, [train_size, val_size])

print(f"Total data: {len(full_train_dataset)}, Train: {len(train_dataset)}, Validation: {len(val_dataset)}, Test: {len(test_dataset)}")

# DataLoader
batch_size = 16
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)


# %%
# Definisi manual ResNet Block
class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = self.relu(out)
        return out


# %%
# Arsitektur ResNet untuk Segmentasi
class ResNetSegmenter(nn.Module):
    def __init__(self, num_classes):
        super(ResNetSegmenter, self).__init__()
        
        # Layer pertama
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Layer Residual
        self.layer1 = self._make_layer(64, 64, 2, stride=1)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.layer4 = self._make_layer(256, 512, 2, stride=2)

        # Decoder untuk segmentasi
        self.decoder = nn.ConvTranspose2d(512, num_classes, kernel_size=16, stride=16)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(BasicBlock(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(BasicBlock(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.decoder(x)
        x = self.upsample(x)  # Upsample ke 256x256
        return x


# %%
# Fungsi untuk mendapatkan learning rate saat ini
def get_lr(optimizer):
    for param_group in optimizer.param_groups:
        return param_group['lr']

# Inisialisasi model
device = torch.device("cuda")
model = ResNetSegmenter(num_classes=1).to(device)

# Loss dan optimizer
criterion = nn.BCEWithLogitsLoss()  # Binary Cross-Entropy Loss untuk segmentasi
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# Scheduler learning rate
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=1)


# %%
# Menghitung akurasi
def calculate_accuracy(output, target, threshold=0.5):
    output = torch.sigmoid(output)
    output = (output > threshold).float()
    correct = (output == target).sum().item()
    total = torch.numel(output)
    return correct / total

# Fungsi untuk menghitung Dice Coefficient
def calculate_dice(output, target, threshold=0.5):
    output = (torch.sigmoid(output) > threshold).float()
    target = (target > threshold).float()
    
    intersection = torch.sum(output * target)
    union = torch.sum(output) + torch.sum(target)
    
    dice = (2. * intersection + 1e-6) / (union + 1e-6)  # Menghindari pembagian dengan nol
    return dice.item()

# Fungsi untuk menghitung IoU
def calculate_iou(output, target, threshold=0.5):
    output = (torch.sigmoid(output) > threshold).float()
    target = (target > threshold).float()
    
    intersection = torch.sum(output * target)
    union = torch.sum(output) + torch.sum(target) - intersection
    
    iou = (intersection + 1e-6) / (union + 1e-6)  # Menghindari pembagian dengan nol
    return iou.item()


# %%
# Loop training
def train(model, dataloader, criterion, optimizer, device, steps_per_epoch=None):
    model.train()
    running_loss = 0.0
    running_acc = 0.0
    running_dice = 0.0
    running_iou = 0.0
    total_steps = len(dataloader)
    
    for step, (images, labels) in enumerate(dataloader):
        images, labels = images.to(device), labels.to(device)
        
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Hitung akurasi, Dice, dan IoU
        running_loss += loss.item()
        running_acc += calculate_accuracy(outputs, labels)
        running_dice += calculate_dice(outputs, labels)
        running_iou += calculate_iou(outputs, labels)
        
        # Print steps per epoch
        if steps_per_epoch and (step + 1) % steps_per_epoch == 0:
            print(f"    Step {step + 1}/{total_steps}, Loss: {loss.item():.4f}, "
                  f"Acc: {running_acc / (step + 1):.4f}, Dice: {running_dice / (step + 1):.4f}, "
                  f"IoU: {running_iou / (step + 1):.4f}")
        
    return running_loss / total_steps, running_acc / total_steps, running_dice / total_steps, running_iou / total_steps

# Loop validasi
def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    running_acc = 0.0
    running_dice = 0.0
    running_iou = 0.0
    total_steps = len(dataloader)
    
    with torch.no_grad():
        for step, (images, labels) in enumerate(dataloader):
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Hitung akurasi, Dice, dan IoU
            running_loss += loss.item()
            running_acc += calculate_accuracy(outputs, labels)
            running_dice += calculate_dice(outputs, labels)
            running_iou += calculate_iou(outputs, labels)
        
    return running_loss / total_steps, running_acc / total_steps, running_dice / total_steps, running_iou / total_steps


# %%
# Fungsi untuk menampilkan gambar
def imshow(image, title=None, cmap=None):
    # Convert image to numpy array (from tensor)
    image = image.cpu().numpy().transpose(1, 2, 0)  # CxHxW to HxWxC
    plt.imshow(image, cmap=cmap)
    if title:
        plt.title(title)
    plt.axis('off')  # Matikan axis

# Fungsi untuk menampilkan dataset, ground truth, dan prediksi
def display_predictions(model, dataloader, device, num_images=5):
    model.eval()
    
    # Ambil beberapa gambar dari dataloader
    for i, (images, labels) in enumerate(dataloader):
        if i == 0:  # Ambil batch pertama
            images, labels = images.to(device), labels.to(device)
            with torch.no_grad():
                outputs = model(images)
                outputs = torch.sigmoid(outputs)  # Terapkan sigmoid untuk prediksi biner
                outputs = (outputs > 0.5).float()  # Binarisasi hasil prediksi (0 atau 1)

                # Tampilkan beberapa gambar, ground truth, dan prediksi
                fig, axes = plt.subplots(num_images, 3, figsize=(12, num_images * 4))
                for j in range(num_images):
                    # Input Image
                    ax1 = axes[j, 0]
                    imshow(images[j], title=f"Input Image {j+1}")
                    ax1.imshow(images[j].cpu().numpy().transpose(1, 2, 0))  # RGB
                    ax1.axis('off')
                    
                    # Ground Truth
                    ax2 = axes[j, 1]
                    label_img = labels[j].cpu().numpy().squeeze()  # Hapus dimensi ekstra (1, H, W) -> (H, W)
                    ax2.imshow(label_img, cmap='gray')  # Menampilkan ground truth dalam grayscale
                    ax2.set_title(f"Ground Truth {j+1}")
                    ax2.axis('off')
                    
                    # Prediksi
                    ax3 = axes[j, 2]
                    output_img = outputs[j].cpu().numpy().squeeze()  # Hapus dimensi ekstra (1, H, W) -> (H, W)
                    ax3.imshow(output_img, cmap='gray')  # Menampilkan output prediksi dalam grayscale
                    ax3.set_title(f"Prediction {j+1}")
                    ax3.axis('off')

                # Tampilkan gambar
                plt.tight_layout()
                plt.show()
                break  # Menampilkan hanya satu batch


# %%
# Menyimpan model terbaik
best_val_loss = float('inf')
best_model_wts = None

# Menyimpan riwayat metrik untuk grafik
val_losses = []
val_accuracies = []
val_dices = []
val_ious = []


# %%
# Main training and validation loop
num_epochs = 100
steps_per_epoch = 10  # Menampilkan status pada setiap 10 steps

for epoch in range(num_epochs):
    print(f"Epoch {epoch+1}/{num_epochs}")
    print("-" * 30)
    
    train_loss, train_acc, train_dice, train_iou = train(model, train_loader, criterion, optimizer, device, steps_per_epoch)
    val_loss, val_acc, val_dice, val_iou = validate(model, val_loader, criterion, device)
    
    # Simpan model jika val_loss lebih baik
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_model_wts = model.state_dict()  # Simpan weights model terbaik
    
    # Scheduler untuk learning rate
    scheduler.step(val_loss)
    
    current_lr = get_lr(optimizer)
    
    # Print informasi setelah setiap epoch
    print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
          f"Train Dice: {train_dice:.4f}, Train IoU: {train_iou:.4f}")
    print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, "
          f"Val Dice: {val_dice:.4f}, Val IoU: {val_iou:.4f}")
    print(f"Learning Rate: {current_lr:.6f}")
    print("-" * 30)
    
    # Simpan nilai val_loss dan val_metrics untuk grafik
    val_losses.append(val_loss)
    val_accuracies.append(val_acc)
    val_dices.append(val_dice)
    val_ious.append(val_iou)
    
    # Opsional: Simpan prediksi setelah setiap epoch
    # display_predictions(model, val_loader, device, num_images=5)


# %%
# Setelah training selesai, simpan model terbaik
if best_model_wts:
    model.load_state_dict(best_model_wts)
    torch.save(model.state_dict(), 'best_resnet_segmenter.pth')
    print("Model terbaik telah disimpan sebagai 'best_resnet_segmenter.pth'")


# %%
# Membuat grafik untuk val_loss, val_acc, val_dices, dan val_ious
epochs = range(1, num_epochs + 1)

plt.figure(figsize=(16, 12))

# Grafik untuk Validation Loss
plt.subplot(2, 2, 1)
plt.plot(epochs, val_losses, label='Validation Loss', color='blue')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Validation Loss per Epoch')
plt.grid(True)
plt.legend()

# Grafik untuk Validation Accuracy
plt.subplot(2, 2, 2)
plt.plot(epochs, val_accuracies, label='Validation Accuracy', color='orange')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Validation Accuracy per Epoch')
plt.grid(True)
plt.legend()

# Grafik untuk Validation Dice Coefficient
plt.subplot(2, 2, 3)
plt.plot(epochs, val_dices, label='Validation Dice', color='green')
plt.xlabel('Epochs')
plt.ylabel('Dice Coefficient')
plt.title('Validation Dice per Epoch')
plt.grid(True)
plt.legend()

# Grafik untuk Validation IoU
plt.subplot(2, 2, 4)
plt.plot(epochs, val_ious, label='Validation IoU', color='red')
plt.xlabel('Epochs')
plt.ylabel('IoU')
plt.title('Validation IoU per Epoch')
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.savefig('validation_performance.png')
plt.show()


# %%
# Evaluasi model pada data uji
def evaluate_test(model, dataloader, device):
    model.eval()
    total_dice = 0.0
    total_iou = 0.0
    total_samples = 0
    
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            outputs = torch.sigmoid(outputs)
            outputs = (outputs > 0.5).float()
            
            dice = calculate_dice(outputs, labels)
            iou = calculate_iou(outputs, labels)
            
            total_dice += dice * images.size(0)
            total_iou += iou * images.size(0)
            total_samples += images.size(0)
    
    average_dice = total_dice / total_samples
    average_iou = total_iou / total_samples
    
    return average_dice, average_iou

# Hitung Dice dan IoU pada data uji
test_dice, test_iou = evaluate_test(model, test_loader, device)
print(f"Test Dice Coefficient: {test_dice:.4f}")
print(f"Test IoU: {test_iou:.4f}")


# %%
# Fungsi untuk menampilkan gambar beserta Ground Truth dan Prediksi dari data uji
def display_test_predictions(model, dataloader, device):
    model.eval()
    
    # Iterasi melalui semua batch dalam dataloader
    for i, (images, labels) in enumerate(dataloader):
        images, labels = images.to(device), labels.to(device)
        with torch.no_grad():
            outputs = model(images)
            outputs = torch.sigmoid(outputs)  # Terapkan sigmoid untuk prediksi biner
            outputs = (outputs > 0.5).float()  # Binarisasi hasil prediksi (0 atau 1)

            batch_size = images.size(0)
            fig, axes = plt.subplots(batch_size, 3, figsize=(15, batch_size * 5))
            if batch_size == 1:
                axes = [axes]  # Pastikan axes adalah list

            for j in range(batch_size):
                # Input Image
                ax1 = axes[j][0] if batch_size > 1 else axes[0]
                imshow(images[j], title=f"Input Image {j+1}")
                ax1.imshow(images[j].cpu().numpy().transpose(1, 2, 0))  # RGB
                ax1.axis('off')
                
                # Ground Truth
                ax2 = axes[j][1] if batch_size > 1 else axes[1]
                label_img = labels[j].cpu().numpy().squeeze()  # Hapus dimensi ekstra (1, H, W) -> (H, W)
                ax2.imshow(label_img, cmap='gray')  # Menampilkan ground truth dalam grayscale
                ax2.set_title(f"Ground Truth {j+1}")
                ax2.axis('off')
                
                # Prediksi
                ax3 = axes[j][2] if batch_size > 1 else axes[2]
                output_img = outputs[j].cpu().numpy().squeeze()  # Hapus dimensi ekstra (1, H, W) -> (H, W)
                ax3.imshow(output_img, cmap='gray')  # Menampilkan output prediksi dalam grayscale
                ax3.set_title(f"Prediction {j+1}")
                ax3.axis('off')

            # Tampilkan gambar
            plt.tight_layout()
            plt.show()
    
    print("Semua prediksi pada data uji telah ditampilkan.")

# Tampilkan prediksi pada data uji
display_test_predictions(model, test_loader, device)



