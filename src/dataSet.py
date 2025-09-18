from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# 1️⃣ Define transforms (resize, convert to tensor, normalize)
transform = transforms.Compose([
    transforms.Resize((64, 64)),   # all images same size
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # scale RGB between -1 and 1
])

# 2️⃣ Load dataset from folder
dataset = datasets.ImageFolder(root="G:\My Drive\AI\DeepLearing\Projects\PokemonClassifcation", transform=transform)

# 3️⃣ Split into train/test (optional)
from torch.utils.data import random_split
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size
train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

# 4️⃣ Create DataLoaders
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# ✅ Test iteration
for images, labels in train_loader:
    print(images.shape, labels.shape)  # should show: [32, 3, 64, 64] [32]
    break
