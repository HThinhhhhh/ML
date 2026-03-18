from __future__ import print_function
import zipfile
import os

import cv2
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from torchvision.transforms import v2


class AdaptiveContrastNormalization(object):
    """
    Cải tiến: Áp dụng CLAHE trên kênh Y (độ sáng) của không gian YUV
    thay vì Global Normalization truyền thống. Tuân thủ nguyên lý
    tăng cường cạnh cục bộ (local edge enhancement) theo đề xuất từ
    báo cáo phản biện.
    """
    def __init__(self, clip_limit=2.0, tile_grid_size=(4, 4)):
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

    def __call__(self, img_pil):
        # Chuyển đổi PIL Image sang Numpy array (RGB)
        img_np = np.array(img_pil)

        # Chuyển đổi sang không gian màu YUV để tách biệt độ sáng và sắc độ
        img_yuv = cv2.cvtColor(img_np, cv2.COLOR_RGB2YUV)

        # Áp dụng CLAHE lên kênh Y (Luminance)
        img_yuv[:, :, 0] = self.clahe.apply(img_yuv[:, :, 0])

        # Chuyển ngược lại RGB và trả về PIL Image
        img_rgb = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2RGB)
        return Image.fromarray(img_rgb)


# ---- Transform cho tập TRAIN ----
# Resize → CLAHE → RandAugment → ToTensor → Normalize
data_transforms = transforms.Compose([
    transforms.Resize((48, 48)),
    AdaptiveContrastNormalization(clip_limit=2.0, tile_grid_size=(4, 4)),
    transforms.RandAugment(num_ops=2, magnitude=9),
    transforms.ToTensor(),
    transforms.Normalize((0.3337, 0.3064, 0.3171), (0.2672, 0.2564, 0.2629))
])

# ---- Transform cho tập TEST / VALIDATION ----
# Tuyệt đối không dùng RandAugment cho tập test
val_transforms = transforms.Compose([
    transforms.Resize((48, 48)),
    AdaptiveContrastNormalization(clip_limit=2.0, tile_grid_size=(4, 4)),
    transforms.ToTensor(),
    transforms.Normalize((0.3337, 0.3064, 0.3171), (0.2672, 0.2564, 0.2629))
])


def initialize_data(folder):
    train_zip = folder + '/train_images.zip'
    test_zip = folder + '/test_images.zip'
    if not os.path.exists(train_zip) or not os.path.exists(test_zip):
        raise(RuntimeError("Could not find " + train_zip + " and " + test_zip
              + ', please download them from https://www.kaggle.com/c/nyu-cv-fall-2017/data '))
    # extract train_data.zip to train_data
    train_folder = folder + '/train_images'
    if not os.path.isdir(train_folder):
        print(train_folder + ' not found, extracting ' + train_zip)
        zip_ref = zipfile.ZipFile(train_zip, 'r')
        zip_ref.extractall(folder)
        zip_ref.close()
    # extract test_data.zip to test_data
    test_folder = folder + '/test_images'
    if not os.path.isdir(test_folder):
        print(test_folder + ' not found, extracting ' + test_zip)
        zip_ref = zipfile.ZipFile(test_zip, 'r')
        zip_ref.extractall(folder)
        zip_ref.close()

    # make validation_data by using images 00000*, 00001* and 00002* in each class
    val_folder = folder + '/val_images'
    if not os.path.isdir(val_folder):
        print(val_folder + ' not found, making a validation set')
        os.mkdir(val_folder)
        for dirs in os.listdir(train_folder):
            if dirs.startswith('000'):
                os.mkdir(val_folder + '/' + dirs)
                for f in os.listdir(train_folder + '/' + dirs):
                    if f.startswith('00000') or f.startswith('00001') or f.startswith('00002'):
                        # move file to validation folder
                        os.rename(train_folder + '/' + dirs + '/' + f, val_folder + '/' + dirs + '/' + f)
