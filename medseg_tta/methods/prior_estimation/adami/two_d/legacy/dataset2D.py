from medseg_tta.common.privacy import public_traceback
import os
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from typing import Tuple


def get_dataset_type_from_path(data_path: str) -> str:
    data_path = data_path.replace('\\', '/').lower()

    if 'tta-2dcxr' in data_path:
        return 'CXR'
    elif 'tta-2ddermoscopy' in data_path:
        return 'dermoscopy'
    elif 'tta-2dpath' in data_path:
        return 'PATH'
    elif 'tta-2dus' in data_path:
        return 'US'
    else:
        return 'CXR'


def get_dataset_paths(dataset_type: str, base_dir: str = None, subfolder: str = None) -> Tuple[str, str]:
    dataset_mapping = {
        'CXR': 'TTA-2DCXR',
        'dermoscopy': 'TTA-2Ddermoscopy',
        'PATH': 'TTA-2DPATH',
        'US': 'TTA-2DUS'
    }

    if dataset_type not in dataset_mapping:
        raise ValueError(f"Unsupported dataset type: {dataset_type}. "
                        f"Supported types: {list(dataset_mapping.keys())}")

    dataset_folder = dataset_mapping[dataset_type]
    base_dir = base_dir or os.getenv("MEDSEG_DATA_ROOT")
    if not base_dir:
        raise ValueError("Specify base_dir or MEDSEG_DATA_ROOT.")
    dataset_path = os.path.join(base_dir, dataset_folder)

    if subfolder is None:
        subfolder = _auto_select_subfolder(dataset_path, dataset_type)

    if subfolder:
        image_dir = os.path.join(dataset_path, subfolder, 'image')
        mask_dir = os.path.join(dataset_path, subfolder, 'mask')
    else:
        image_dir = os.path.join(dataset_path, 'image')
        mask_dir = os.path.join(dataset_path, 'mask')

    return image_dir, mask_dir


def _auto_select_subfolder(dataset_path: str, dataset_type: str) -> str:
    if not os.path.exists(dataset_path):
        if dataset_type == 'CXR':
            return 'Shenzhen_'
        else:
            return ''

    try:
        subfolders = [f for f in os.listdir(dataset_path)
                     if os.path.isdir(os.path.join(dataset_path, f))]
    except PermissionError:
        return ''

    if not subfolders:
        return ''

    underscore_folders = [f for f in subfolders if f.endswith('_')]
    
    if underscore_folders:
        underscore_folders.sort()
        return underscore_folders[0]

    subfolders.sort()
    return subfolders[0]


class MedicalImageDataset2D(Dataset):

    def __init__(self,
                 image_dir: str,
                 mask_dir: str,
                 phase: str = 'train',
                 image_size: Tuple[int, int] = (256, 256),
                 normalize: bool = True):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.phase = phase
        self.image_size = image_size
        self.normalize = normalize

        self.dataset_type = get_dataset_type_from_path(image_dir)

        self.supported_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff']

        if not os.path.exists(image_dir):
            raise ValueError("Image directory does not exist: <images>")
        
        self.image_files = []
        for ext in self.supported_extensions:
            self.image_files.extend([f for f in os.listdir(image_dir) if f.lower().endswith(ext)])
        self.image_files.sort()

        if len(self.image_files) == 0:
            raise ValueError("No image files found in <images>")

        self.valid_files = []
        for img_file in self.image_files:
            mask_candidates = [
                img_file,
                os.path.splitext(img_file)[0] + '.png',
                os.path.splitext(img_file)[0] + '.jpg',
                os.path.splitext(img_file)[0] + '.bmp',
                os.path.splitext(img_file)[0] + '.tif',
                os.path.splitext(img_file)[0] + '.tiff',
            ]
            
            for mask_file in mask_candidates:
                mask_path = os.path.join(mask_dir, mask_file)
                if os.path.exists(mask_path):
                    self.valid_files.append(img_file)
                    break

        if len(self.valid_files) == 0:
            raise ValueError("No valid image-mask pairs found. Image dir: <images>, Mask dir: <masks>")

        self.transforms = self._get_transforms()

    def _get_transforms(self):
        if self.phase == 'train':
            return transforms.Compose([
                transforms.Resize(self.image_size),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(),
            ])
        else:
            return transforms.Compose([
                transforms.Resize(self.image_size),
                transforms.ToTensor(),
            ])

    def _load_image(self, image_path: str) -> np.ndarray:
        try:
            image = Image.open(image_path).convert('L')
            image = np.array(image)
            return image
        except Exception as e:
            raise ValueError(f"Cannot load image: <images>, Error: {type(e).__name__}")

    def _load_mask(self, mask_path: str) -> np.ndarray:
        try:
            mask = Image.open(mask_path).convert('L')
            mask = np.array(mask)

            mask = (mask > 127).astype(np.uint8)
            return mask
        except Exception as e:
            raise ValueError(f"Cannot load mask: <masks>, Error: {type(e).__name__}")

    def _find_mask_path(self, img_file: str) -> str:
        base_name = os.path.splitext(img_file)[0]
        img_ext = os.path.splitext(img_file)[1]
        
        mask_candidates = [
            img_file,
            
            base_name + '.png',
            base_name + '.jpg',
            base_name + '.jpeg',
            base_name + '.bmp',
            base_name + '.tif',
            base_name + '.tiff',
            
            base_name + '-1.png',
            base_name + '-1.jpg',
            base_name + '-1.jpeg',
            base_name + '-1.bmp',
            base_name + '-1.tif',
            base_name + '-1.tiff',
            
            base_name + '_segmentation.png',
            base_name + '_segmentation.jpg',
            base_name + '_segmentation.jpeg',
            base_name + '_segmentation.bmp',
            base_name + '_segmentation.tif',
            base_name + '_segmentation.tiff',
        ]
        
        for mask_file in mask_candidates:
            mask_path = os.path.join(self.mask_dir, mask_file)
            if os.path.exists(mask_path):
                return mask_path
        
        raise ValueError(f"Cannot find mask file for image: {img_file}")

    def __len__(self) -> int:
        return len(self.valid_files)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        filename = self.valid_files[idx]

        image_path = os.path.join(self.image_dir, filename)
        mask_path = self._find_mask_path(filename)

        image = self._load_image(image_path)
        mask = self._load_mask(mask_path)

        image_pil = Image.fromarray(image)
        mask_pil = Image.fromarray((mask * 255).astype(np.uint8))

        if self.phase == 'train':
            seed = np.random.randint(2147483647)

            np.random.seed(seed)
            torch.manual_seed(seed)
            image_tensor = self.transforms(image_pil)

            np.random.seed(seed)
            torch.manual_seed(seed)
            mask_transforms = transforms.Compose([
                transforms.Resize(self.image_size, interpolation=transforms.InterpolationMode.NEAREST),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10, interpolation=transforms.InterpolationMode.NEAREST),
                transforms.ToTensor(),
            ])
            mask_tensor = mask_transforms(mask_pil)
        else:
            image_tensor = self.transforms(image_pil)
            mask_transforms = transforms.Compose([
                transforms.Resize(self.image_size, interpolation=transforms.InterpolationMode.NEAREST),
                transforms.ToTensor(),
            ])
            mask_tensor = mask_transforms(mask_pil)

        mask_tensor = (mask_tensor > 0.5).long().squeeze(0)

        if self.normalize:
            image_tensor = (image_tensor - image_tensor.mean()) / (image_tensor.std() + 1e-8)

        return image_tensor, mask_tensor, filename


class DatasetWithPhase(Dataset):
    def __init__(self, subset_dataset, phase):
        self.subset_dataset = subset_dataset
        self.phase = phase
        
        self.original_dataset = subset_dataset.dataset
        
        self.original_dataset.phase = phase
        
        self.original_dataset.transforms = self.original_dataset._get_transforms()
    
    def __len__(self):
        return len(self.subset_dataset)
    
    def __getitem__(self, idx):
        return self.subset_dataset[idx]


def get_data_loaders_2d(image_dir: str = None,
                       mask_dir: str = None,
                       dataset_type: str = None,
                       subfolder: str = None,
                       base_dir: str = None,
                       batch_size_train: int = 8,
                       batch_size_val: int = 4,
                       num_workers: int = 4,
                       train_split: float = 0.9,
                       image_size: Tuple[int, int] = (256, 256)) -> Tuple[DataLoader, DataLoader, str]:
    if dataset_type is not None:
        image_dir, mask_dir = get_dataset_paths(dataset_type, base_dir, subfolder)
    elif image_dir is not None:
        dataset_type = get_dataset_type_from_path(image_dir)
    else:
        raise ValueError("Either provide image_dir/mask_dir or dataset_type")
    
    full_dataset = MedicalImageDataset2D(
        image_dir=image_dir,
        mask_dir=mask_dir,
        phase='train',
        image_size=image_size
    )

    total_size = len(full_dataset)
    train_size = int(train_split * total_size)
    val_size = total_size - train_size

    train_indices, val_indices = torch.utils.data.random_split(
        range(total_size), [train_size, val_size]
    )

    train_dataset = torch.utils.data.Subset(full_dataset, train_indices.indices)
    val_dataset = torch.utils.data.Subset(full_dataset, val_indices.indices)

    train_dataset = DatasetWithPhase(train_dataset, 'train')
    val_dataset = DatasetWithPhase(val_dataset, 'val')

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size_train,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size_val,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False
    )

    return train_loader, val_loader, dataset_type


def main():
    print("Testing Medical Image Dataset 2D...")
    
    try:
        import tempfile
        test_image_dir = os.path.join(tempfile.gettempdir(), "test_images")
        test_mask_dir = os.path.join(tempfile.gettempdir(), "test_masks")
        
        os.makedirs(test_image_dir, exist_ok=True)
        os.makedirs(test_mask_dir, exist_ok=True)
        
        for i in range(5):
            test_img = np.random.randint(0, 255, (256, 256), dtype=np.uint8)
            test_mask = np.random.randint(0, 2, (256, 256), dtype=np.uint8) * 255
            
            img_path = os.path.join(test_image_dir, f"test_{i:03d}.png")
            mask_path = os.path.join(test_mask_dir, f"test_{i:03d}.png")
            
            Image.fromarray(test_img).save(img_path)
            Image.fromarray(test_mask).save(mask_path)
        
        print(f"Created test dataset with {len(os.listdir(test_image_dir))} images")
        
        dataset = MedicalImageDataset2D(
            image_dir=test_image_dir,
            mask_dir=test_mask_dir,
            phase='train',
            image_size=(128, 128),
            normalize=True
        )
        
        print(f"Dataset created successfully with {len(dataset)} samples")
        print(f"Dataset type detected: {dataset.dataset_type}")
        
        sample_image, sample_mask, sample_filename = dataset[0]
        print(f"Sample loaded: {sample_filename}")
        print(f"Image shape: {sample_image.shape}, dtype: {sample_image.dtype}")
        print(f"Mask shape: {sample_mask.shape}, dtype: {sample_mask.dtype}")
        print(f"Image range: [{sample_image.min():.4f}, {sample_image.max():.4f}]")
        print(f"Mask range: [{sample_mask.min()}, {sample_mask.max()}]")
        
        train_loader = DataLoader(dataset, batch_size=2, shuffle=True, num_workers=0)
        
        for batch_idx, (images, masks, filenames) in enumerate(train_loader):
            print(f"Batch {batch_idx}: images shape {images.shape}, masks shape {masks.shape}")
            if batch_idx >= 1:
                break
        
        print("Basic dataset test passed!")
        
        import shutil
        shutil.rmtree(test_image_dir)
        shutil.rmtree(test_mask_dir)
        
    except Exception as e:
        print(f"Error during testing: {type(e).__name__}")
        print(public_traceback(e))
    
    print("\nTesting dataset type detection...")
    test_paths = [
        os.path.join(test_image_dir, dataset, "image")
        for dataset in ("TTA-2DCXR", "TTA-2Ddermoscopy", "TTA-2DPATH", "TTA-2DUS", "unknown")
    ]
    
    for path in test_paths:
        detected_type = get_dataset_type_from_path(path)
        print(f"Dataset type: {detected_type}")
    
    print("\nAll tests completed!")


if __name__ == "__main__":
    main()
