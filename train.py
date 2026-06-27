from src.detection.custom_utils import (
    Averager,
    SaveBestModel,
    append_metrics_row,
    save_classwise_metrics,
    save_loss_plot,
    save_mAP,
    save_predictions,
    save_run_config,
    save_validation_visualizations,
)
from src.detection.datasets import (
    create_train_dataset,
    create_train_loader,
    create_valid_dataset,
    create_valid_loader,
)
from src.detection.model import dinov3_detection
from src.utils.common import get_dinov3_paths
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from tqdm.auto import tqdm

import argparse
import os
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


set_seed()
torch.multiprocessing.set_sharing_strategy('file_system')
plt.style.use('ggplot')

parser = argparse.ArgumentParser()
parser.add_argument('--epochs', default=100, type=int, help='number of epochs to train for')
parser.add_argument('--lr', default=0.0001, type=float, help='learning rate for optimizer')
parser.add_argument('--batch', default=16, type=int, help='batch size for data loader')
parser.add_argument('--imgsz', default=[1280, 1024], type=int, nargs='+', help='width, height')
parser.add_argument(
    '--out-dir',
    dest='out_dir',
    default='img_det',
    help='output sub-directory path inside the outputs directory',
)
parser.add_argument(
    '--weights',
    default='dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth',
    help='pretrained backbone weights filename or absolute path',
)
parser.add_argument('--repo-dir', dest='repo_dir', help='path to the cloned DINOv3 repository')
parser.add_argument('--weights-dir', dest='weights_dir', help='path to the directory containing pretrained DINOv3 weights')
parser.add_argument(
    '--model-name',
    dest='model_name',
    default='dinov3_vits16plus',
    help='DINOv3 model name exposed through torch hub',
)
parser.add_argument('--fine-tune', dest='fine_tune', action='store_true')
parser.add_argument(
    '--backbone',
    dest='backbone',
    default='dinov3',
    choices=['dinov3', 'resnet50_fpn'],
    help='backbone to use for RetinaNet',
)
parser.add_argument('--workers', default=4, type=int, help='number of parallel workers for the data loader')
parser.add_argument('--optimizer', default='AdamW', choices=['SGD', 'AdamW'])
parser.add_argument(
    '--config',
    default='data/gc10.yaml',
    help='path to the detection configuration yaml file',
)
args = parser.parse_args()
print(args)

with open(args.config, 'r', encoding='utf-8') as file:
    config = yaml.safe_load(file)

TRAIN_IMG = config['TRAIN_IMG']
TRAIN_ANNOT = config['TRAIN_ANNOT']
VALID_IMG = config['VALID_IMG']
VALID_ANNOT = config['VALID_ANNOT']
CLASSES = config['CLASSES']
NUM_CLASSES = len(CLASSES)
VISUALIZE_TRANSFORMED_IMAGES = config['VISUALIZE_TRANSFORMED_IMAGES']

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if args.backbone == 'dinov3':
    DINOV3_REPO, DINOV3_WEIGHTS = get_dinov3_paths(
        repo_dir=args.repo_dir,
        weights_dir=args.weights_dir,
    )
else:
    DINOV3_REPO, DINOV3_WEIGHTS = None, None


def train(train_data_loader, model, optimizer, train_loss_hist):
    print('Training')
    model.train()
    prog_bar = tqdm(train_data_loader, total=len(train_data_loader))
    loss_trackers = {}

    for images, targets in prog_bar:
        optimizer.zero_grad()
        images = [image.to(DEVICE) for image in images]
        targets = [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())
        loss_value = losses.item()
        train_loss_hist.send(loss_value)

        for loss_name, loss_value_tensor in loss_dict.items():
            if loss_name not in loss_trackers:
                loss_trackers[loss_name] = Averager()
            loss_trackers[loss_name].send(loss_value_tensor.item())

        losses.backward()
        optimizer.step()
        prog_bar.set_description(desc=f'Loss: {loss_value:.4f}')

    loss_summary = {loss_name: tracker.value for loss_name, tracker in loss_trackers.items()}
    return train_loss_hist.value, loss_summary


def validate(valid_data_loader, model, dataset, classes, max_visualizations=5):
    print('Validating')
    model.eval()
    prog_bar = tqdm(valid_data_loader, total=len(valid_data_loader))
    target = []
    preds = []
    prediction_records = []
    visualizations = []
    total_images = 0
    inference_time_seconds = 0.0

    for images, targets in prog_bar:
        images = [image.to(DEVICE) for image in images]
        targets = [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        inference_start = time.perf_counter()
        with torch.no_grad():
            outputs = model(images)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        inference_time_seconds += time.perf_counter() - inference_start
        total_images += len(images)

        for i in range(len(images)):
            image_id = int(targets[i]['image_id'].item())
            gt_boxes = targets[i]['boxes'].detach().cpu()
            gt_labels = targets[i]['labels'].detach().cpu()
            pred_boxes = outputs[i]['boxes'].detach().cpu()
            pred_scores = outputs[i]['scores'].detach().cpu()
            pred_labels = outputs[i]['labels'].detach().cpu()

            target.append({
                'boxes': gt_boxes,
                'labels': gt_labels,
            })
            preds.append({
                'boxes': pred_boxes,
                'scores': pred_scores,
                'labels': pred_labels,
            })

            prediction_records.append({
                'image_id': image_id,
                'image_name': dataset.samples[image_id]['image_name'],
                'pred_boxes': pred_boxes.tolist(),
                'pred_scores': pred_scores.tolist(),
                'pred_labels': pred_labels.tolist(),
                'gt_boxes': gt_boxes.tolist(),
                'gt_labels': gt_labels.tolist(),
            })

            if len(visualizations) < max_visualizations:
                image_tensor = images[i].detach().cpu().permute(1, 2, 0).numpy()
                visualizations.append({
                    'image_id': image_id,
                    'image': np.clip(image_tensor, 0, 1),
                    'gt_boxes': gt_boxes.tolist(),
                    'gt_labels': gt_labels.tolist(),
                    'pred_boxes': pred_boxes[:20].tolist(),
                    'pred_labels': pred_labels[:20].tolist(),
                    'pred_scores': pred_scores[:20].tolist(),
                })

    metric = MeanAveragePrecision(class_metrics=True, max_detection_thresholds=[100, 300, 1000])
    metric.update(preds, target)
    metric_summary = metric.compute()
    fps = total_images / inference_time_seconds if inference_time_seconds > 0 else 0.0
    latency_ms = (inference_time_seconds / total_images) * 1000 if total_images > 0 else 0.0
    efficiency = {
        'num_images': total_images,
        'inference_time_seconds': inference_time_seconds,
        'fps': fps,
        'latency_ms_per_image': latency_ms,
    }
    return metric_summary, prediction_records, visualizations, efficiency


if __name__ == '__main__':
    out_dir = os.path.join('results', args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    train_dataset = create_train_dataset(TRAIN_IMG, TRAIN_ANNOT, CLASSES, args.imgsz)
    valid_dataset = create_valid_dataset(VALID_IMG, VALID_ANNOT, CLASSES, args.imgsz)
    train_loader = create_train_loader(train_dataset=train_dataset, batch_size=args.batch, num_workers=args.workers)
    valid_loader = create_valid_loader(valid_dataset=valid_dataset, batch_size=args.batch, num_workers=args.workers)
    print(f'Number of training samples: {len(train_dataset)}')
    print(f'Number of validation samples: {len(valid_dataset)}\n')

    weights_path = None
    if args.backbone == 'dinov3':
        weights_path = args.weights if os.path.isabs(args.weights) else os.path.join(DINOV3_WEIGHTS, args.weights)
    model = dinov3_detection(
        fine_tune=args.fine_tune,
        num_classes=NUM_CLASSES,
        weights=weights_path,
        model_name=args.model_name,
        repo_dir=DINOV3_REPO,
        resolution=args.imgsz,
        backbone_name=args.backbone,
    )
    model = model.to(DEVICE)
    print(model)

    total_params = sum(p.numel() for p in model.parameters())
    print(f'{total_params:,} total parameters.')
    total_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'{total_trainable_params:,} training parameters.')
    params = [p for p in model.parameters() if p.requires_grad]

    if args.optimizer == 'SGD':
        optimizer = torch.optim.SGD(params, lr=args.lr, momentum=0.9, nesterov=True)
    else:
        optimizer = torch.optim.AdamW(params, lr=args.lr)
    print(f'Using {optimizer} for {args.model_name}')

    save_run_config(
        out_dir,
        vars(args),
        config,
        total_params,
        total_trainable_params,
        DEVICE,
    )

    train_loss_hist = Averager()
    train_loss_list = []
    map_50_list = []
    map_list = []
    save_best_model = SaveBestModel()

    if VISUALIZE_TRANSFORMED_IMAGES:
        from src.detection.custom_utils import show_tranformed_image
        show_tranformed_image(train_loader, device=DEVICE, classes=CLASSES)

    for epoch in range(args.epochs):
        print(f'\nEPOCH {epoch + 1} of {args.epochs}')
        train_loss_hist.reset()

        start = time.time()
        train_loss, train_loss_summary = train(train_loader, model, optimizer, train_loss_hist)
        metric_summary, prediction_records, visualizations, efficiency = validate(valid_loader, model, valid_dataset, CLASSES)
        end = time.time()

        epoch_minutes = (end - start) / 60
        map_value = float(metric_summary['map'])
        map_50_value = float(metric_summary['map_50'])
        current_lr = optimizer.param_groups[0]['lr']
        max_memory_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0

        print(f'Epoch #{epoch + 1} train loss: {train_loss:.3f}')
        print(f"Epoch #{epoch + 1} mAP@0.50:0.95: {metric_summary['map']}")
        print(f"Epoch #{epoch + 1} mAP@0.50: {metric_summary['map_50']}")
        print(f"Epoch #{epoch + 1} validation FPS: {efficiency['fps']:.3f}")
        print(f"Epoch #{epoch + 1} validation latency/image: {efficiency['latency_ms_per_image']:.3f} ms")
        print(f'Took {epoch_minutes:.3f} minutes for epoch {epoch + 1}')

        train_loss_list.append(train_loss)
        map_50_list.append(map_50_value)
        map_list.append(map_value)

        metrics_row = {
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'loss_classification': train_loss_summary.get('classification'),
            'loss_bbox_regression': train_loss_summary.get('bbox_regression'),
            'map': map_value,
            'map_50': map_50_value,
            'mar_100': float(metric_summary['mar_100']),
            'val_fps': efficiency['fps'],
            'val_latency_ms_per_image': efficiency['latency_ms_per_image'],
            'val_inference_time_seconds': efficiency['inference_time_seconds'],
            'val_num_images': efficiency['num_images'],
            'lr': current_lr,
            'epoch_minutes': epoch_minutes,
            'max_gpu_memory_mb': max_memory_mb,
        }
        append_metrics_row(out_dir, metrics_row)
        save_classwise_metrics(out_dir, epoch, CLASSES, metric_summary)
        save_predictions(out_dir, epoch, prediction_records)
        save_validation_visualizations(out_dir, epoch, visualizations, CLASSES)

        save_best_model(
            model,
            map_50_value,
            epoch,
            out_dir,
            optimizer=optimizer,
            metrics=metrics_row,
        )
        save_loss_plot(out_dir, train_loss_list)
        save_mAP(out_dir, map_50_list, map_list)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
