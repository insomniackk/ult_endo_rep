from utils.get_dataset_image import CancerImageDataset
from torchvision import transforms

transform1 = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])
transform2 = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

print("Starting test.py script")

dataset = CancerImageDataset(root_dir="data/train", 
                            view_transform_1=transform1, 
                            view_transform_2=transform2)

print(f"Number of samples: {len(dataset)}")

v1, v2, label = dataset[0]
print(f"v1 shape: {v1.shape}, v2 shape: {v2.shape}, label: {label}")
