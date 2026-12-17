class transformData:
    """多模态医学图像归一化与截断工具。"""

    def __init__(self, data_range=None):
        self.r = data_range
        self.data_range = {
            "CT": [-1024.0, 3072.0],
            "PET": [0.0, 10.0],
            "MRI": [0.0, 4095.0],
        }
        self.test_trucate_data_range = {
            "CT": [-160.0, 240.0],
            "PET": [0.0, 10.0],
            "MRI": [0.0, 4095.0],
        }

    def truncate(self, img, d_min, d_max):
        img[img > d_max] = d_max
        img[img < d_min] = d_min
        return img

    def truncate_test(self, img, modality):
        d_min, d_max = self.test_trucate_data_range[modality]
        img[img > d_max] = d_max
        img[img < d_min] = d_min
        return img

    def normalize(self, img, modality):
        d_min, d_max = self.data_range[modality]
        img = self.truncate(img, d_min, d_max)
        img = (img - d_min) / (d_max - d_min)
        return img

    def denormalize(self, img, modality):
        d_min, d_max = self.data_range[modality]
        img = img * (d_max - d_min) + d_min
        img = self.truncate(img, d_min, d_max)
        return img
