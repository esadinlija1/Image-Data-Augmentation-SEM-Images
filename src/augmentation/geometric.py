from torchvision import transforms

_IMAGENET_NORM = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def build_geometric_transforms(img_size: int = 240):
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=36, fill=0),
        transforms.RandomAffine(
            degrees=0,
            translate=(0.05, 0.05),
            scale=(0.95, 1.05),
            interpolation=transforms.InterpolationMode.NEAREST,
        ),
        transforms.ColorJitter(brightness=0.3, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(*_IMAGENET_NORM),
    ])
    test_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(*_IMAGENET_NORM),
    ])
    return train_tf, test_tf