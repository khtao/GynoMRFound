import argparse
import math
import os

import torch
from monai.data import Dataset
from monai.networks.nets import UNETR, UNet, BasicUNetPlusPlus, SwinUNETR
from monai.utils import set_determinism
from torch.utils.data import DataLoader
from loss import DC_and_CE_loss, MemoryEfficientSoftDiceLoss
from data.augmentations import get_train_seg_transforms, get_val_seg_transforms
from utils.logger import Visualizer
from monai.metrics import DiceHelper
from collections import defaultdict
from checkpoints import read_state, load_gyno_encoder, DEFAULT_CHECKPOINT
import csv
from tqdm import tqdm


def loop_segmentation(
        epochs, model, loss_fn, opt, scheduler, train_dl, valid_dl, device, path_to_save, visualizer
):
    dice_func = DiceHelper(include_background=False, reduction="mean_batch", softmax=True, sigmoid=False)
    metrics = defaultdict(list)
    best_dice = -1
    best_epoch = 0
    for epoch in range(epochs):
        visualizer.plot('lr', opt.param_groups[0]["lr"])
        print(f"Epoch {epoch + 1}/{epochs}")
        print("-" * 10)
        model.train()
        epoch_loss = 0.0

        for i, batch_data in enumerate(tqdm(train_dl, desc="Training...")):
            inputs, mask = (batch_data["image"].to(device), batch_data["label"].to(device).long())
            validate_mask(batch_data["label"], model)
            opt.zero_grad()
            outputs = model(inputs)
            if type(outputs) is list:
                outputs = outputs[0]
            loss = loss_fn(outputs, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 12)
            opt.step()
            epoch_loss += float(loss.item())
            if i == 0:
                max_layer = mask[0, 0].sum(dim=[0, 1]).argmax()
                max_mask = mask[0, 0, :, :, max_layer] / (outputs.size(1) - 1)
                img = inputs[0, 0, :, :, max_layer]
                img = (img - img.min()) / (img.max() - img.min()).clamp_min(1e-8)
                max_pred = outputs.softmax(dim=1)[0].argmax(dim=0)[:, :, max_layer] / (outputs.size(1) - 1)
                visualizer.img_many({'train_image': img, 'train_mask': max_mask, 'train_out': max_pred})

        scheduler.step()
        epoch_loss /= max(1, len(train_dl))
        print(f"Training loss: {epoch_loss:.4f}, Training learning rate: {scheduler.get_last_lr()[0]:.8f}")
        visualizer.plot('train_loss', epoch_loss)

        model.eval()
        with torch.no_grad():
            val_dice, val_nans = None, None
            val_loss = 0.0
            for i, batch_data in enumerate(tqdm(valid_dl, desc="Validation...")):
                inputs, mask = (batch_data["image"].to(device), batch_data["label"].to(device).long())
                validate_mask(batch_data["label"], model)
                outputs = model(inputs)
                if type(outputs) is list:
                    outputs = outputs[0]
                loss = loss_fn(outputs, mask)
                val_loss += float(loss.item())
                try:
                    outputs = outputs.as_tensor()
                except AttributeError:
                    pass
                outputs = outputs.cpu()
                mask = mask.cpu()
                if i == 0:
                    max_layer = mask[0, 0].sum(dim=[0, 1]).argmax()
                    max_mask = mask[0, 0, :, :, max_layer] / (outputs.size(1) - 1)
                    img = inputs[0, 0, :, :, max_layer]
                    img = (img - img.min()) / (img.max() - img.min()).clamp_min(1e-8)
                    max_pred = outputs.softmax(dim=1)[0].argmax(dim=0)[:, :, max_layer] / (outputs.size(1) - 1)
                    visualizer.img_many({'val_image': img, 'val_mask': max_mask, 'val_out': max_pred})
                socre, not_nans = dice_func(y_pred=outputs, y=mask)
                if val_dice is None:
                    val_dice = socre * not_nans
                else:
                    val_dice += socre * not_nans
                if val_nans is None:
                    val_nans = not_nans
                else:
                    val_nans += not_nans
            dice = (val_dice[val_nans > 0] / val_nans[val_nans > 0]).mean()
            if not torch.isfinite(dice):
                raise ValueError("No valid foreground Dice in validation set")
            print(val_dice / val_nans, val_nans)
            visualizer.plot('val_dice', dice)
            val_loss /= max(1, len(valid_dl))
            visualizer.plot('val_loss', val_loss)
            if path_to_save is not None:
                if best_dice < dice:
                    visualizer.save_model(model.state_dict(), path_to_save)
                    best_dice = dice
                    print(f"Best Dice: {best_dice:.4f}")
                    best_epoch = epoch

            print(
                f"Validation loss: {val_loss:.4f}\n"
                f"Dice: {dice:.4f}\n "
            )

    return model, metrics


def validate_mask(mask, model):
    if not torch.isfinite(mask).all() or not torch.equal(mask, mask.round()) or mask.min() < 0 or mask.max() >= model.num_label_channels:
        raise ValueError("Mask must contain integer labels 0..num_classes-1 (including background)")


def read_pairs(path, root):
    with open(path, encoding='utf-8-sig', newline='') as handle:
        rows=list(csv.reader(handle, skipinitialspace=True))
    if rows and rows[0][:2]==['image','label']: rows=rows[1:]
    if not rows or any(len(r)!=2 for r in rows): raise ValueError('Expected image,label CSV')
    return [{'image':os.path.join(root,r[0]),'label':os.path.join(root,r[1])} for r in rows]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str,
                        default="./data/segmentation",
                        help="Path to the data directory")
    parser.add_argument("--epochs", type=int, default=400, help="Number of epochs to train the model")
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size for training")
    parser.add_argument("--n_cpus", type=int, default=4, help="Number of cpus to use for data loading")
    parser.add_argument("--lr", type=float, default=5e-4, help="Learning rate for training")
    parser.add_argument("--weight_decay", type=float, default=0.05, help="Weight decay for training")
    parser.add_argument("--patch_size", type=int, default=16, help="Patch size for the model")
    parser.add_argument("--img_size", type=int, default=128, help="Image size for the model")
    parser.add_argument("--hidden_size", type=int, default=768, help="Hidden size for the model")
    parser.add_argument("--mlp_dim", type=int, default=3072, help="Number of layers for the model")
    parser.add_argument("--num_heads", type=int, default=12, help="Number of heads for the model")
    parser.add_argument("--dropout_rate", type=float, default=0.1, help="Dropout rate for the model")
    parser.add_argument("--num_classes", type=int, required=True, help="Total label channels including background (UMD: 5)")
    parser.add_argument("--checkpoint", type=str,
                        default=None,
                        help="Path to the pretrained encoder weights")
    parser.add_argument("--project", type=str, default="endometrial_cancer_segmentation",
                        help="Project for wandb logging")
    parser.add_argument("--seed", type=int, default=1999, help="Seed for reproducibility")
    parser.add_argument("--device", type=str, default="auto", help="auto, cpu or cuda device")
    parser.add_argument("--model", type=str, default='GynoMRFound', choices=['GynoMRFound','UNETR','UNETRScratch','UNet'])
    parser.add_argument("--train_manifest", required=True)
    parser.add_argument("--val_manifest", required=True)
    args = parser.parse_args()
    if args.patch_size != 16: parser.error("MONAI UNETR uses patch size 16")
    visualizer = Visualizer(args.project + f'-{args.model}', vis_root='segmentation_results')
    visualizer.print_args(args)
    set_determinism(seed=args.seed)
    if args.num_classes < 2: raise ValueError('num_classes includes background')
    train_files=read_pairs(args.train_manifest,args.data_path)
    val_files=read_pairs(args.val_manifest,args.data_path)
    if {os.path.realpath(r['image']) for r in train_files} & {os.path.realpath(r['image']) for r in val_files}:
        raise ValueError('Training and validation images overlap')
    train_dataset = Dataset(data=train_files, transform=get_train_seg_transforms(args.img_size))
    val_dataset = Dataset(data=val_files, transform=get_val_seg_transforms(args.img_size))

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.n_cpus,
        pin_memory=True,
        persistent_workers=args.n_cpus > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.n_cpus,
        pin_memory=True,
        persistent_workers=args.n_cpus > 0,
    )
    if args.model == 'UNet':
        print("Using model - UNet")
        model = UNet(
            spatial_dims=3,
            in_channels=1,
            out_channels=args.num_classes,
            channels=(16, 32, 64, 128, 256),
            strides=(2, 2, 2, 2),
        )

    else:
        model = UNETR(
            in_channels=1,
            out_channels=args.num_classes,
            img_size=(args.img_size, args.img_size, args.img_size),
            hidden_size=args.hidden_size,
            mlp_dim=args.mlp_dim,
            num_heads=args.num_heads,
            dropout_rate=args.dropout_rate,
            proj_type="conv",
            qkv_bias=True,
        )

    model.num_label_channels = args.num_classes
    if args.model == 'GynoMRFound':
        load_gyno_encoder(model.vit, read_state(args.checkpoint or DEFAULT_CHECKPOINT), segmentation=True)
    elif args.model == 'UNETR':
        state=read_state(args.checkpoint or 'pretrained_models/UNETR/UNETR_model_best_acc.pth')
        # Transfer the encoder only; decoder initialization is matched across UNETR variants.
        vit_state={k[len('vit.'):]:v for k,v in state.items() if k.startswith('vit.')}
        model.vit.load_state_dict(vit_state,strict=True)
    print(f"Number of parameters : {sum(p.numel() for p in model.parameters() if p.requires_grad)}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == 'auto' \
        else torch.device(args.device)

    model = model.to(device)
    loss_fn = DC_and_CE_loss({'batch_dice': False,
                              'smooth': 1e-5, 'do_bg': False}, {},
                             weight_ce=1,
                             weight_dice=1,
                             ignore_label=None,
                             dice_class=MemoryEfficientSoftDiceLoss)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)

    print(lr_scheduler.get_last_lr())
    path_to_save = f"{args.project}_{args.model}.pth"
    _, _ = loop_segmentation(
        epochs=args.epochs,
        model=model,
        loss_fn=loss_fn,
        opt=optimizer,
        scheduler=lr_scheduler,
        train_dl=train_loader,
        valid_dl=val_loader,
        device=device,
        path_to_save=path_to_save,
        visualizer=visualizer,
    )
