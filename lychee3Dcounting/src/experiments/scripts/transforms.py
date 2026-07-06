"""
Simple transforms for Mask R-CNN training.
"""
import torch
import torchvision.transforms.functional as F
import random


class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image, target):
        for t in self.transforms:
            image, target = t(image, target)
        return image, target


class ToTensor:
    def __call__(self, image, target):
        image = F.to_tensor(image)
        return image, target


class RandomHorizontalFlip:
    def __init__(self, prob=0.5):
        self.prob = prob

    def __call__(self, image, target):
        if random.random() < self.prob:
            image = F.hflip(image)
            if target is not None:
                boxes = target["boxes"]
                img_w = image.shape[2]
                boxes[:, [0, 2]] = img_w - boxes[:, [2, 0]]
                target["boxes"] = boxes
                if "masks" in target:
                    target["masks"] = target["masks"].flip(-1)
        return image, target
