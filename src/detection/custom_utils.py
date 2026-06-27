import csv
import json
import os

import albumentations as A
import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2

plt.style.use('ggplot')


class Averager:
    def __init__(self):
        self.current_total = 0.0
        self.iterations = 0.0

    def send(self, value):
        self.current_total += value
        self.iterations += 1

    @property
    def value(self):
        if self.iterations == 0:
            return 0
        return 1.0 * self.current_total / self.iterations

    def reset(self):
        self.current_total = 0.0
        self.iterations = 0.0


class SaveBestModel:
    def __init__(self, best_valid_map_50=float(0)):
        self.best_valid_map_50 = best_valid_map_50

    def __call__(
        self,
        model,
        current_valid_map_50,
        epoch,
        OUT_DIR,
        optimizer=None,
        scheduler=None,
        metrics=None,
    ):
        if current_valid_map_50 > self.best_valid_map_50:
            self.best_valid_map_50 = current_valid_map_50
            print(f"\nBEST VALIDATION mAP@0.50: {self.best_valid_map_50}")
            print(f"\nSAVING BEST MODEL FOR EPOCH: {epoch+1}\n")
            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
            }
            if optimizer is not None:
                checkpoint['optimizer_state_dict'] = optimizer.state_dict()
            if scheduler is not None:
                checkpoint['scheduler_state_dict'] = scheduler.state_dict()
            if metrics is not None:
                checkpoint['metrics'] = metrics
            torch.save(checkpoint, f"{OUT_DIR}/best_model.pth")


def collate_fn(batch):
    return tuple(zip(*batch))


def get_train_transform():
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        ToTensorV2(p=1.0),
    ], bbox_params={
        'format': 'pascal_voc',
        'label_fields': ['labels']
    })


def get_valid_transform():
    return A.Compose([
        ToTensorV2(p=1.0),
    ], bbox_params={
        'format': 'pascal_voc',
        'label_fields': ['labels']
    })


def show_tranformed_image(train_loader, device, classes):
    if len(train_loader) > 0:
        for i in range(1):
            images, targets = next(iter(train_loader))
            images = list(image.to(device) for image in images)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            boxes = targets[i]['boxes'].cpu().numpy().astype(np.int32)
            labels = targets[i]['labels'].cpu().numpy().astype(np.int32)
            sample = images[i].permute(1, 2, 0).cpu().numpy()
            sample = cv2.cvtColor(sample, cv2.COLOR_RGB2BGR)
            for box_num, box in enumerate(boxes):
                cv2.rectangle(sample, (box[0], box[1]), (box[2], box[3]), (0, 0, 255), 2)
                cv2.putText(
                    sample,
                    classes[labels[box_num]],
                    (box[0], box[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 0, 255),
                    2,
                )
            cv2.imshow('Transformed image', sample)
            cv2.waitKey(0)
            cv2.destroyAllWindows()


def save_model(epoch, model, optimizer, out_dir, scheduler=None, metrics=None, save_epoch_checkpoint=False):
    checkpoint = {
        'epoch': epoch + 1,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }
    if scheduler is not None:
        checkpoint['scheduler_state_dict'] = scheduler.state_dict()
    if metrics is not None:
        checkpoint['metrics'] = metrics

    torch.save(checkpoint, f"{out_dir}/last_model.pth")
    if save_epoch_checkpoint:
        torch.save(checkpoint, f"{out_dir}/checkpoint_epoch_{epoch+1:03d}.pth")


def save_loss_plot(OUT_DIR, train_loss_list, x_label='iterations', y_label='train loss', save_name='train_loss'):
    figure_1 = plt.figure(figsize=(10, 7), num=1, clear=True)
    train_ax = figure_1.add_subplot()
    train_ax.plot(train_loss_list, color='tab:blue')
    train_ax.set_xlabel(x_label)
    train_ax.set_ylabel(y_label)
    figure_1.savefig(f"{OUT_DIR}/{save_name}.png")
    print('SAVING PLOTS COMPLETE...')


def save_mAP(OUT_DIR, map_05, map):
    figure = plt.figure(figsize=(10, 7), num=1, clear=True)
    ax = figure.add_subplot()
    ax.plot(map_05, color='tab:orange', linestyle='-', label='mAP@0.5')
    ax.plot(map, color='tab:red', linestyle='-', label='mAP@0.5:0.95')
    ax.set_xlabel('Epochs')
    ax.set_ylabel('mAP')
    ax.legend()
    figure.savefig(f"{OUT_DIR}/map.png")


def _to_python(value):
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.detach().cpu().item()
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def save_run_config(out_dir, args_dict, config, total_params, trainable_params, device):
    payload = {
        'args': args_dict,
        'config': config,
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'device': str(device),
    }
    with open(os.path.join(out_dir, 'run_config.json'), 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def append_metrics_row(out_dir, row):
    path = os.path.join(out_dir, 'metrics.csv')
    file_exists = os.path.exists(path)
    with open(path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def save_classwise_metrics(out_dir, epoch, classes, metric_summary):
    path = os.path.join(out_dir, f'classwise_metrics_epoch_{epoch+1:03d}.json')
    class_ids = _to_python(metric_summary.get('classes', []))
    map_per_class = _to_python(metric_summary.get('map_per_class', []))
    mar_100_per_class = _to_python(metric_summary.get('mar_100_per_class', []))

    records = []
    for idx, class_id in enumerate(class_ids):
        class_id = int(class_id)
        class_name = classes[class_id] if 0 <= class_id < len(classes) else str(class_id)
        records.append({
            'class_index': class_id,
            'class_name': class_name,
            'map': map_per_class[idx] if idx < len(map_per_class) else None,
            'mar_100': mar_100_per_class[idx] if idx < len(mar_100_per_class) else None,
        })

    with open(path, 'w', encoding='utf-8') as f:
        json.dump(records, f, indent=2, ensure_ascii=False)


def save_predictions(out_dir, epoch, predictions):
    path = os.path.join(out_dir, f'predictions_epoch_{epoch+1:03d}.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(predictions, f, indent=2, ensure_ascii=False)


def save_validation_visualizations(out_dir, epoch, visualizations, classes):
    vis_dir = os.path.join(out_dir, f'val_samples_epoch_{epoch+1:03d}')
    os.makedirs(vis_dir, exist_ok=True)

    for item in visualizations:
        image = item['image'].copy()

        for box, label in zip(item['gt_boxes'], item['gt_labels']):
            label = int(label)
            x1, y1, x2, y2 = [int(v) for v in box]
            class_name = classes[label] if 0 <= label < len(classes) else str(label)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(image, f"GT:{class_name}", (x1, max(20, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        for box, label, score in zip(item['pred_boxes'], item['pred_labels'], item['pred_scores']):
            label = int(label)
            x1, y1, x2, y2 = [int(v) for v in box]
            class_name = classes[label] if 0 <= label < len(classes) else str(label)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(
                image,
                f"PR:{class_name} {score:.2f}",
                (x1, min(image.shape[0] - 10, y2 + 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )

        image_bgr = cv2.cvtColor((np.clip(image, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        cv2.imwrite(os.path.join(vis_dir, f"sample_{item['image_id']:04d}.jpg"), image_bgr)


def save_test_metrics(out_dir, metrics):
    with open(os.path.join(out_dir, 'test_metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)


def save_test_predictions(out_dir, predictions):
    with open(os.path.join(out_dir, 'test_predictions.json'), 'w', encoding='utf-8') as f:
        json.dump(predictions, f, indent=2, ensure_ascii=False)


def _draw_boxes(image, boxes, labels, classes, color, scores=None):
    canvas = image.copy()
    for idx, box in enumerate(boxes):
        label = int(labels[idx])
        x1, y1, x2, y2 = [int(v) for v in box]
        class_name = classes[label] if 0 <= label < len(classes) else str(label)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        text = class_name if scores is None else f'{class_name} {float(scores[idx]):.2f}'
        cv2.putText(canvas, text, (x1, max(20, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return canvas


def save_test_visualizations(out_dir, records, classes):
    vis_dir = os.path.join(out_dir, 'visualizations')
    os.makedirs(vis_dir, exist_ok=True)

    for record in records:
        image = cv2.imread(record['image_path'], cv2.IMREAD_COLOR)
        if image is None:
            continue
        original_panel = image.copy()
        gt_panel = _draw_boxes(
            image,
            record['gt_boxes_original'],
            record['gt_labels'],
            classes,
            (0, 255, 0),
        )
        pred_panel = _draw_boxes(
            image,
            record['pred_boxes_original'],
            record['pred_labels'],
            classes,
            (0, 0, 255),
            record['pred_scores'],
        )

        header_height = 40
        panels = [original_panel, gt_panel, pred_panel]
        titled_panels = []
        for title, panel in zip(['Original', 'GT', 'Prediction'], panels):
            header = np.full((header_height, panel.shape[1], 3), 255, dtype=np.uint8)
            cv2.putText(header, title, (15, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
            titled_panels.append(np.vstack([header, panel]))

        composite = np.hstack(titled_panels)
        output_name = os.path.splitext(record['image_name'])[0] + '.jpg'
        cv2.imwrite(os.path.join(vis_dir, output_name), composite)
