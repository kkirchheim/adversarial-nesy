import json
import os
import torch
import numpy as np
from torchvision.datasets import VisionDataset
from torchvision.datasets.utils import check_integrity, download_and_extract_archive
from torchvision.transforms.functional import to_pil_image

import paths


class LISA(VisionDataset):
    base_folder = 'lisa-batches'
    url = "https://github.com/AminJun/lisa/releases/download/v1/lisa.tar.gz"

    zipped = {
        'filename': 'lisa.tar.gz',
        'md5': 'd3e7bd49dc55c2d9240d4b5473848dcb',
    }

    # Output size of each trained head; a model has one head per key (no colour head).
    head_classes = {"label": 47, "shape": 8}

    label_file = 'labels.tensor'
    meta_file = 'meta.js'
    images_list = ['images_0.tensor', 'images_1.tensor', 'images_2.tensor']

    checksum = {
        'images_0.tensor': 'ac59f173c4d374859e73be64cee9de41',
        'images_1.tensor': '13df95c1f3b05fc9a90a83cb0febe50f',
        'images_2.tensor': '235f29c99e67019b1ba47dfe2492b461',
        label_file: 'a68f3549adbf898b26f1ab76ab515d38',
        meta_file: 'c52f0f118ff7e03c366608f7ea960d8f',
    }

    # Shapes: 0=triangle, 1=circle, 2=square, 3=octagon, 4=inv-triangle,
    #         5=diamond, 6=rectangle, 7=pentagon
    shape_to_name = {
        0: "triangle", 1: "circle", 2: "square", 3: "octagon",
        4: "inv-triangle", 5: "diamond", 6: "rectangle", 7: "pentagon",
    }

    # Mapping from class index to shape ID.
    #
    # Checked visually against sample crops of all 47 classes. Names alone are not a
    # reliable guide to shape; these five differ from what MUTCD conventions suggest:
    #
    #   21 thruMergeLeft  rectangle -> diamond   (mirror of 25, which was already diamond)
    #   38 roundabout     rectangle -> diamond
    #   39 turnRight      rectangle -> diamond   (mirror of 5, which was already diamond)
    #   29 noRightTurn    rectangle -> square    (same plate format as 36, already square)
    #   33 noLeftTurn     rectangle -> square    (mirror of 29)
    #
    # This map trains the shape head AND builds the KB constraints
    # (mln.get_lisa_constraints), and eval_core/profiles.py derives the Shape ground
    # truth from it at scoring time. Changing it invalidates the trained shape heads and
    # the LISA MLN weights -- all three move together or not at all.
    class_to_shape = {
        0:  3,  # stop -> octagon
        1:  6,  # speedLimitUrdbl -> rectangle
        2:  6,  # speedLimit25 -> rectangle
        3:  5,  # pedestrianCrossing -> diamond
        4:  6,  # speedLimit35 -> rectangle
        5:  5,  # turnLeft -> diamond
        6:  5,  # slow -> diamond (warning)
        7:  6,  # speedLimit15 -> rectangle
        8:  6,  # speedLimit45 -> rectangle
        9:  6,  # rightLaneMustTurn -> rectangle (regulatory)
        10: 5,  # signalAhead -> diamond
        11: 6,  # keepRight -> rectangle (regulatory)
        12: 5,  # laneEnds -> diamond (warning)
        13: 7,  # school -> pentagon
        14: 5,  # merge -> diamond
        15: 5,  # addedLane -> diamond
        16: 6,  # rampSpeedAdvisory40 -> rectangle
        17: 6,  # rampSpeedAdvisory45 -> rectangle
        18: 5,  # curveRight -> diamond
        19: 6,  # speedLimit65 -> rectangle
        20: 6,  # truckSpeedLimit55 -> rectangle
        21: 5,  # thruMergeLeft -> diamond
        22: 6,  # speedLimit30 -> rectangle
        23: 5,  # stopAhead -> diamond
        24: 4,  # yield -> inv-triangle
        25: 5,  # thruMergeRight -> diamond
        26: 5,  # dip -> diamond
        27: 6,  # schoolSpeedLimit25 -> rectangle
        28: 5,  # thruTrafficMergeLeft -> diamond
        29: 2,  # noRightTurn -> square
        30: 6,  # rampSpeedAdvisory35 -> rectangle
        31: 5,  # curveLeft -> diamond
        32: 6,  # rampSpeedAdvisory20 -> rectangle
        33: 2,  # noLeftTurn -> square
        34: 6,  # zoneAhead25 -> rectangle
        35: 6,  # zoneAhead45 -> rectangle
        36: 2,  # doNotEnter -> square
        37: 5,  # yieldAhead -> diamond
        38: 5,  # roundabout -> diamond
        39: 5,  # turnRight -> diamond
        40: 6,  # speedLimit50 -> rectangle
        41: 6,  # rampSpeedAdvisoryUrdbl -> rectangle
        42: 6,  # rampSpeedAdvisory50 -> rectangle
        43: 6,  # speedLimit40 -> rectangle
        44: 6,  # speedLimit55 -> rectangle
        45: 6,  # doNotPass -> rectangle (regulatory)
        46: 5,  # intersection -> diamond
    }

    def _get_path(self, file: str) -> str:
        return os.path.join(self.root, self.base_folder, file)

    def __init__(self, root=None, train: bool | None = None, download=False, transform=None, target_transform=None, ignore_labels=None):
        # ``root`` defaults to the anchored benchmark root; 'lisa-batches' below it
        # is fixed by ``base_folder``.
        # `train` keeps no default: silently defaulting a train/test switch would
        # evaluate the wrong split without erroring.
        if train is None:
            raise TypeError("LISA() requires train=True or train=False")
        root = str(paths.LISA_ROOT) if root is None else str(root)
        super(LISA, self).__init__(root=root, transform=transform, target_transform=target_transform)

        if download:
            self.download()

        if not self._check_integrity():
            raise RuntimeError('Dataset not found or corrupted. You can use download=True to download it')

        self.images = torch.cat([torch.load(self._get_path(file)) for file in self.images_list], 0)
        self.labels = torch.load(self._get_path(self.label_file))

        if ignore_labels:
            for l in ignore_labels:
                mask = self.labels != l
                self.images = self.images[mask]
                self.labels = self.labels[mask]

        self._load_meta()

        self.train = train
        self._train_test_split()

    def _load_meta(self):
        with open(self._get_path(self.meta_file), 'r') as file:
            data = json.load(file)
            self.classes = data['classes']
            self.class_to_idx = data['name_to_label']

    def __getitem__(self, index):
        """
        Args:
            index (int): Index

        Returns:
            tuple: (image, target) where target is np.array([label, shape]).
        """
        img, label = self.images[index], self.labels[index].item()
        img = to_pil_image(img)
        img = img if self.transform is None else self.transform(img)

        shape = self.class_to_shape[label]
        target = np.array([label, shape])

        target = target if self.target_transform is None else self.target_transform(target)
        return img, target

    def __len__(self) -> int:
        return len(self.images)

    def _check_integrity(self) -> bool:
        return all(check_integrity(self._get_path(filename), md5) for filename, md5 in self.checksum.items())

    def download(self):
        if self._check_integrity():
            print('Files already downloaded and verified')
            return
        download_and_extract_archive(self.url, self.root, **self.zipped)

    def _train_test_split(self, test_percent: float = 0.16):
        classes = {}
        for i, cl in enumerate(self.labels.numpy()):
            arr = classes.get(cl, [])
            arr.append(i)
            classes[cl] = arr

        train, test = [], []
        for cl, arr in classes.items():
            split_index = int(len(arr) * test_percent)
            test = test + arr[:split_index]
            train = train + arr[split_index:]

        sub = train if self.train else test
        self.images, self.labels = self.images[sub], self.labels[sub]
