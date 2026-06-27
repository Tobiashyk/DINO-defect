import glob as glob
import os
from xml.etree import ElementTree as et

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.detection.custom_utils import collate_fn, get_train_transform, get_valid_transform


LABEL_ALIASES = {
    '10_yaozhed': '10_yaozhe',
}


class CustomDataset(Dataset):
    def __init__(
        self,
        img_path,
        annot_path,
        width,
        height,
        classes,
        transforms=None,
    ):
        self.transforms = transforms
        self.img_path = img_path
        self.annot_path = annot_path
        self.height = height
        self.width = width
        self.classes = classes
        self.image_file_types = ['*.jpg', '*.jpeg', '*.png', '*.ppm', '*.JPG']
        self.samples = self._build_samples()

    def _build_image_index(self):
        image_paths = []
        for file_type in self.image_file_types:
            image_paths.extend(glob.glob(os.path.join(self.img_path, file_type)))
        image_paths = sorted(image_paths)
        image_index = {
            os.path.basename(image_path): image_path
            for image_path in image_paths
        }
        return image_paths, image_index

    def _resolve_image_path(self, image_name, annot_file_path, image_index, all_image_paths):
        image_path = image_index.get(image_name)
        if image_path is not None:
            return image_path

        annot_stem = os.path.splitext(os.path.basename(annot_file_path))[0]
        for image_path_candidate in all_image_paths:
            if os.path.splitext(os.path.basename(image_path_candidate))[0] == annot_stem:
                return image_path_candidate

        suffix_matches = [
            image_path_candidate
            for image_path_candidate in all_image_paths
            if os.path.basename(image_path_candidate).endswith(image_name)
        ]
        if len(suffix_matches) == 1:
            return suffix_matches[0]

        return None

    def _normalize_label(self, label_name, annot_file_path):
        normalized = LABEL_ALIASES.get(label_name, label_name)
        if normalized not in self.classes:
            raise ValueError(
                f"Unknown class '{label_name}' in annotation: {annot_file_path}"
            )
        return normalized

    def _build_samples(self):
        all_image_paths, image_index = self._build_image_index()
        annotation_paths = sorted(glob.glob(os.path.join(self.annot_path, '*.xml')))
        if not annotation_paths:
            raise FileNotFoundError(f'No XML files found in annotation directory: {self.annot_path}')

        samples = []
        for annot_file_path in annotation_paths:
            root = et.parse(annot_file_path).getroot()
            image_name = root.findtext('filename', default='').strip()
            if not image_name:
                raise ValueError(f'Missing <filename> in annotation: {annot_file_path}')

            image_path = self._resolve_image_path(
                image_name,
                annot_file_path,
                image_index,
                all_image_paths,
            )
            if image_path is None:
                raise FileNotFoundError(
                    f"Image '{image_name}' referenced by {annot_file_path} was not found in {self.img_path}"
                )

            object_names = []
            for member in root.findall('object'):
                label_name = member.findtext('name', default='').strip()
                if not label_name:
                    raise ValueError(f'Missing object name in annotation: {annot_file_path}')
                object_names.append(self._normalize_label(label_name, annot_file_path))

            size_width = int(root.findtext('size/width', default=0))
            size_height = int(root.findtext('size/height', default=0))
            samples.append({
                'image_name': image_name,
                'image_path': image_path,
                'annot_path': annot_file_path,
                'object_names': object_names,
                'original_width': size_width,
                'original_height': size_height,
            })

        return samples

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image_path = sample['image_path']
        annot_file_path = sample['annot_path']

        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f'Failed to read image: {image_path}')
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)
        image_resized = cv2.resize(image, (self.width, self.height))
        image_resized /= 255.0

        boxes = []
        labels = []
        tree = et.parse(annot_file_path)
        root = tree.getroot()

        image_width = image.shape[1]
        image_height = image.shape[0]
        xml_width = int(root.findtext('size/width', default=image_width))
        xml_height = int(root.findtext('size/height', default=image_height))
        if xml_width > image_width or xml_height > image_height:
            raise ValueError(
                f'XML size ({xml_width}, {xml_height}) exceeds image size '
                f'({image_width}, {image_height}) for {annot_file_path}'
            )

        for member in root.findall('object'):
            label_name = member.findtext('name', default='').strip()
            normalized_label = self._normalize_label(label_name, annot_file_path)
            labels.append(self.classes.index(normalized_label))

            xmin = int(member.find('bndbox').find('xmin').text)
            xmax = int(member.find('bndbox').find('xmax').text)
            ymin = int(member.find('bndbox').find('ymin').text)
            ymax = int(member.find('bndbox').find('ymax').text)

            if xmin >= xmax or ymin >= ymax:
                raise ValueError(f'Invalid bbox in annotation: {annot_file_path}')

            xmin_final = (xmin / image_width) * self.width
            xmax_final = (xmax / image_width) * self.width
            ymin_final = (ymin / image_height) * self.height
            ymax_final = (ymax / image_height) * self.height

            if xmax_final == xmin_final:
                xmin_final -= 1
            if ymax_final == ymin_final:
                ymin_final -= 1
            if xmax_final > self.width:
                xmax_final = self.width
            if ymax_final > self.height:
                ymax_final = self.height

            boxes.append([xmin_final, ymin_final, xmax_final, ymax_final])

        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        area = (
            (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])
            if len(boxes) > 0
            else torch.as_tensor(boxes, dtype=torch.float32)
        )
        iscrowd = torch.zeros((boxes.shape[0],), dtype=torch.int64)

        target = {
            'boxes': boxes,
            'labels': labels,
            'area': area,
            'iscrowd': iscrowd,
            'image_id': torch.tensor([idx]),
        }

        if self.transforms:
            sample_transformed = self.transforms(
                image=image_resized,
                bboxes=target['boxes'],
                labels=labels,
            )
            image_resized = sample_transformed['image']
            target['boxes'] = torch.Tensor(sample_transformed['bboxes'])
            target['labels'] = torch.as_tensor(sample_transformed['labels'], dtype=torch.int64)
        else:
            image_resized = torch.from_numpy(np.transpose(image_resized, (2, 0, 1))).float()
            target['labels'] = torch.as_tensor(labels, dtype=torch.int64)

        if np.isnan(target['boxes'].numpy()).any() or target['boxes'].shape == torch.Size([0]):
            target['boxes'] = torch.zeros((0, 4), dtype=torch.int64)
        return image_resized, target

    def __len__(self):
        return len(self.samples)


def create_train_dataset(img_dir, annot_dir, classes, resize=(640, 640)):
    return CustomDataset(
        img_dir,
        annot_dir,
        resize[0],
        resize[1],
        classes,
        get_train_transform(),
    )


def create_valid_dataset(img_dir, annot_dir, classes, resize=(640, 640)):
    return CustomDataset(
        img_dir,
        annot_dir,
        resize[0],
        resize[1],
        classes,
        get_valid_transform(),
    )


def create_train_loader(train_dataset, batch_size, num_workers=0):
    return DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        drop_last=False,
        pin_memory=True,
    )


def create_valid_loader(valid_dataset, batch_size, num_workers=0):
    return DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        drop_last=False,
        pin_memory=True,
    )


def create_test_dataset(img_dir, annot_dir, classes, resize=(640, 640)):
    return CustomDataset(
        img_dir,
        annot_dir,
        resize[0],
        resize[1],
        classes,
        get_valid_transform(),
    )


def create_test_loader(test_dataset, batch_size, num_workers=0):
    return DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        drop_last=False,
        pin_memory=True,
    )


if __name__ == '__main__':
    import argparse
    import yaml

    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--config',
        help='path to the configuration yaml file in detection_configs folder',
        default='detection_configs/voc.yaml',
    )
    args = parser.parse_args()
    print(args)

    with open(args.config, 'r') as file:
        config = yaml.safe_load(file)

    TRAIN_IMG = config['TRAIN_IMG']
    TRAIN_ANNOT = config['TRAIN_ANNOT']
    CLASSES = config['CLASSES']

    dataset = CustomDataset(
        TRAIN_IMG,
        TRAIN_ANNOT,
        640,
        640,
        CLASSES,
        get_train_transform(),
    )
    print(f'Number of training images: {len(dataset)}')
