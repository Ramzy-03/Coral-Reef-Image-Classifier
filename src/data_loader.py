import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def get_transforms():
    """
    Returns the standard ImageNet transforms for training and validation.
    """
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    
    data_transforms = {
        "train": transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
            transforms.RandomPerspective(distortion_scale=0.3, p=0.3),
            transforms.RandomGrayscale(p=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]),
        "val": transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ]),
        "test": transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ]),
    }
    return data_transforms

def get_dataloaders(data_dir, batch_size=32, num_workers=4):
    """
    Creates dataloaders for train, val, and test sets.
    """
    data_transforms = get_transforms()
    
    image_datasets = {
        x: datasets.ImageFolder(os.path.join(data_dir, x), data_transforms[x])
        for x in ["train", "val", "test"]
    }
    
    dataloaders = {
        x: DataLoader(image_datasets[x], batch_size=batch_size, 
                      shuffle=(x == "train"), pin_memory=True, num_workers=num_workers)
        for x in ["train", "val", "test"]
    }
    
    class_names = image_datasets["train"].classes
    return dataloaders, class_names
