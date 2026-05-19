import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

def get_inversion_transforms(img_size=512):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]) 
    ])

def get_target_class_loader(data_dir, target_class_name, batch_size, img_size=512):
    transform = get_inversion_transforms(img_size)
    
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Data directory does not exist: {data_dir}")
        
    full_dataset = datasets.ImageFolder(root=data_dir, transform=transform)
    
    class_to_idx = full_dataset.class_to_idx
    if target_class_name not in class_to_idx:
        raise ValueError(
            f"Class '{target_class_name}' does not exist {data_dir}. "
            f"Available subfolders (classes) are: {list(class_to_idx.keys())}"
        )
    
    target_idx = class_to_idx[target_class_name]
    
    target_indices = [
        idx for idx, (_, class_id) in enumerate(full_dataset.imgs) 
        if class_id == target_idx
    ]
    
    if len(target_indices) == 0:
        raise ValueError(f"Folder '{target_class_name}' is empty or does not contain valid images.")
    
    
    target_subset = Subset(full_dataset, target_indices)
    loader = DataLoader(target_subset, batch_size=batch_size, shuffle=False, num_workers=2, drop_last=False)
    
    return loader, len(target_subset)