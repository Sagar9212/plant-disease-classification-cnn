from pathlib import Path
import csv
import random
import time

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from sklearn.metrics import f1_score
from tqdm import tqdm

from baseline_model import BaselineModel


# ============================================================
# E0 - BASELINE TRAINING
# ============================================================
#
# This file trains ONLY the E0 baseline model.
#
# It intentionally does NOT contain:
#
#   - Batch Normalization
#   - Data augmentation
#   - Class-weighted loss
#   - ImprovedModel
#
# The purpose is to reproduce the original E0 training
# configuration independently from E1-E4.
#
# ============================================================

EXPERIMENT_NAME = "E0"


# ============================================================
# TRAINING CONFIGURATION
# ============================================================

SEED = 42

NUM_CLASSES = 38
IMAGE_SIZE = 224

EPOCHS = 58
BATCH_SIZE = 32

LEARNING_RATE = 0.001
MOMENTUM = 0.9
WEIGHT_DECAY = 0.0005
NESTEROV = False

NUM_WORKERS = 4

USE_AMP = True

# ------------------------------------------------------------
# False:
#     Start a completely new E0 run.
#
# True:
#     Continue from latest.pt.
# ------------------------------------------------------------

RESUME_TRAINING = False


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parent
    .parent
)


DATASET_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "PlantVillage-Dataset"
    / "raw"
    / "color"
)


SPLIT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "splits"
)


TRAIN_MANIFEST = (
    SPLIT_DIR
    / "train.csv"
)


VAL_MANIFEST = (
    SPLIT_DIR
    / "validation.csv"
)


# ============================================================
# E0 OUTPUT DIRECTORY
# ============================================================
#
# E0 is now stored safely in:
#
# outputs/
#     experiments/
#         E0/
#             best.pt
#             latest.pt
#             training.csv
#
# ============================================================

EXPERIMENT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "experiments"
    / EXPERIMENT_NAME
)


EXPERIMENT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


BEST_CHECKPOINT_PATH = (
    EXPERIMENT_DIR
    / "best.pt"
)


LATEST_CHECKPOINT_PATH = (
    EXPERIMENT_DIR
    / "latest.pt"
)


LOG_PATH = (
    EXPERIMENT_DIR
    / "training.csv"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(
        seed
    )

    np.random.seed(
        seed
    )

    torch.manual_seed(
        seed
    )


    if torch.cuda.is_available():

        torch.cuda.manual_seed(
            seed
        )

        torch.cuda.manual_seed_all(
            seed
        )


    # Same fixed-size 224x224 input used in the original E0.
    #
    # benchmark=True allows cuDNN to select efficient
    # convolution algorithms for the fixed input size.

    torch.backends.cudnn.benchmark = True


# ============================================================
# PLANTVILLAGE DATASET
# ============================================================

class PlantVillageDataset(Dataset):

    def __init__(
        self,
        manifest_path,
        dataset_dir,
        transform=None,
        class_to_index=None,
    ):

        self.data = pd.read_csv(
            manifest_path
        )


        self.dataset_dir = (
            dataset_dir
        )


        self.transform = (
            transform
        )


        # ----------------------------------------------------
        # Create the class -> integer mapping from the
        # training manifest.
        # ----------------------------------------------------

        if class_to_index is None:

            classes = sorted(

                self.data[
                    "class_name"
                ].unique()
            )


            self.class_to_index = {

                class_name: index

                for index, class_name
                in enumerate(classes)
            }


        else:

            self.class_to_index = (
                class_to_index
            )


    def __len__(self):

        return len(
            self.data
        )


    def __getitem__(
        self,
        index,
    ):

        row = self.data.iloc[
            index
        ]


        image_path = (

            self.dataset_dir

            / row[
                "relative_path"
            ]
        )


        # ----------------------------------------------------
        # Every image is explicitly converted to RGB.
        #
        # This also handles the single RGBA PNG discovered
        # during the dataset audit.
        # ----------------------------------------------------

        with Image.open(
            image_path
        ) as image:

            image = image.convert(
                "RGB"
            )


            if self.transform is not None:

                image = self.transform(
                    image
                )


        label = self.class_to_index[
            row["class_name"]
        ]


        return (
            image,
            label,
        )


# ============================================================
# E0 PREPROCESSING
# ============================================================

def create_transform():

    # --------------------------------------------------------
    # ORIGINAL E0 PREPROCESSING
    #
    # No random augmentation.
    #
    # Resize:
    #     224 x 224
    #
    # ToTensor:
    #     pixel values [0,255] -> [0,1]
    #
    # --------------------------------------------------------

    transform = transforms.Compose(
        [

            transforms.Resize(
                (
                    IMAGE_SIZE,
                    IMAGE_SIZE,
                )
            ),

            transforms.ToTensor(),
        ]
    )


    return transform


# ============================================================
# DATA LOADERS
# ============================================================

def create_dataloaders():

    transform = (
        create_transform()
    )


    # --------------------------------------------------------
    # TRAINING DATASET
    # --------------------------------------------------------

    train_dataset = PlantVillageDataset(

        manifest_path=(
            TRAIN_MANIFEST
        ),

        dataset_dir=(
            DATASET_DIR
        ),

        transform=(
            transform
        ),
    )


    # --------------------------------------------------------
    # VALIDATION DATASET
    #
    # Uses exactly the same class mapping as training.
    # --------------------------------------------------------

    val_dataset = PlantVillageDataset(

        manifest_path=(
            VAL_MANIFEST
        ),

        dataset_dir=(
            DATASET_DIR
        ),

        transform=(
            transform
        ),

        class_to_index=(
            train_dataset
            .class_to_index
        ),
    )


    loader_options = {

        "batch_size":
            BATCH_SIZE,

        "num_workers":
            NUM_WORKERS,

        "pin_memory":
            True,
    }


    if NUM_WORKERS > 0:

        loader_options[
            "persistent_workers"
        ] = True


        loader_options[
            "prefetch_factor"
        ] = 4


    train_loader = DataLoader(

        train_dataset,

        shuffle=True,

        **loader_options,
    )


    val_loader = DataLoader(

        val_dataset,

        shuffle=False,

        **loader_options,
    )


    return (
        train_loader,
        val_loader,
        train_dataset,
        val_dataset,
    )


# ============================================================
# CREATE E0 MODEL
# ============================================================

def create_model():

    # --------------------------------------------------------
    # IMPORTANT:
    #
    # E0 uses BaselineModel only.
    #
    # Dropout remains 0.65.
    # --------------------------------------------------------

    model = BaselineModel(

        num_classes=NUM_CLASSES,

        dropout=0.65,
    )


    return model


# ============================================================
# TRAIN ONE EPOCH
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler,
    device,
    epoch,
):

    model.train()


    running_loss = 0.0

    correct = 0

    total = 0


    progress_bar = tqdm(

        loader,

        desc=(
            f"E0 Epoch "
            f"{epoch:02d} Training"
        ),

        unit="batch",

        dynamic_ncols=True,
    )


    for images, labels in progress_bar:

        # ----------------------------------------------------
        # Transfer batch to GPU
        # ----------------------------------------------------

        images = images.to(

            device,

            non_blocking=True,
        )


        labels = labels.to(

            device,

            non_blocking=True,
        )


        # ----------------------------------------------------
        # Clear gradients
        # ----------------------------------------------------

        optimizer.zero_grad(
            set_to_none=True
        )


        # ----------------------------------------------------
        # Forward pass using AMP
        # ----------------------------------------------------

        with torch.amp.autocast(

            device_type="cuda",

            enabled=(
                USE_AMP
                and
                device.type == "cuda"
            ),
        ):

            outputs = model(
                images
            )


            loss = criterion(
                outputs,
                labels,
            )


        # ----------------------------------------------------
        # Backpropagation
        # ----------------------------------------------------

        scaler.scale(
            loss
        ).backward()


        scaler.step(
            optimizer
        )


        scaler.update()


        # ----------------------------------------------------
        # Statistics
        # ----------------------------------------------------

        current_batch_size = (
            labels.size(0)
        )


        running_loss += (

            loss.item()

            * current_batch_size
        )


        predictions = (
            outputs.argmax(
                dim=1
            )
        )


        correct += (

            predictions
            == labels

        ).sum().item()


        total += (
            current_batch_size
        )


        current_loss = (
            running_loss
            / total
        )


        current_accuracy = (

            100.0

            * correct

            / total
        )


        progress_bar.set_postfix(

            loss=(
                f"{current_loss:.4f}"
            ),

            acc=(
                f"{current_accuracy:.2f}%"
            ),
        )


    train_loss = (
        running_loss
        / total
    )


    train_accuracy = (

        100.0

        * correct

        / total
    )


    return (
        train_loss,
        train_accuracy,
    )


# ============================================================
# VALIDATION
# ============================================================

def validate(
    model,
    loader,
    criterion,
    device,
    epoch,
):

    model.eval()


    running_loss = 0.0

    correct = 0

    total = 0


    all_predictions = []

    all_labels = []


    progress_bar = tqdm(

        loader,

        desc=(
            f"E0 Epoch "
            f"{epoch:02d} Validation"
        ),

        unit="batch",

        dynamic_ncols=True,
    )


    with torch.inference_mode():

        for images, labels in progress_bar:

            images = images.to(

                device,

                non_blocking=True,
            )


            labels = labels.to(

                device,

                non_blocking=True,
            )


            with torch.amp.autocast(

                device_type="cuda",

                enabled=(
                    USE_AMP
                    and
                    device.type == "cuda"
                ),
            ):

                outputs = model(
                    images
                )


                loss = criterion(
                    outputs,
                    labels,
                )


            current_batch_size = (
                labels.size(0)
            )


            running_loss += (

                loss.item()

                * current_batch_size
            )


            predictions = (
                outputs.argmax(
                    dim=1
                )
            )


            correct += (

                predictions
                == labels

            ).sum().item()


            total += (
                current_batch_size
            )


            all_predictions.extend(

                predictions
                .cpu()
                .tolist()
            )


            all_labels.extend(

                labels
                .cpu()
                .tolist()
            )


            current_loss = (
                running_loss
                / total
            )


            current_accuracy = (

                100.0

                * correct

                / total
            )


            progress_bar.set_postfix(

                loss=(
                    f"{current_loss:.4f}"
                ),

                acc=(
                    f"{current_accuracy:.2f}%"
                ),
            )


    validation_loss = (
        running_loss
        / total
    )


    validation_accuracy = (

        100.0

        * correct

        / total
    )


    # --------------------------------------------------------
    # Macro-F1
    #
    # Every class contributes equally.
    #
    # Important because PlantVillage has severe class
    # imbalance.
    # --------------------------------------------------------

    macro_f1 = (

        100.0

        * f1_score(

            all_labels,

            all_predictions,

            average="macro",

            zero_division=0,
        )
    )


    return (
        validation_loss,
        validation_accuracy,
        macro_f1,
    )


# ============================================================
# CHECKPOINT CREATION
# ============================================================

def create_checkpoint(
    model,
    optimizer,
    scaler,
    epoch,
    validation_accuracy,
    best_validation_accuracy,
    best_epoch,
    class_to_index,
):

    parameter_count = sum(

        parameter.numel()

        for parameter
        in model.parameters()

        if parameter.requires_grad
    )


    checkpoint = {

        "experiment":
            EXPERIMENT_NAME,

        "epoch":
            epoch,

        "validation_accuracy":
            validation_accuracy,

        "best_validation_accuracy":
            best_validation_accuracy,

        "best_epoch":
            best_epoch,

        "model_state_dict":
            model.state_dict(),

        "optimizer_state_dict":
            optimizer.state_dict(),

        "scaler_state_dict":
            scaler.state_dict(),

        "class_to_index":
            class_to_index,

        "configuration": {

            "seed":
                SEED,

            "epochs":
                EPOCHS,

            "image_size":
                IMAGE_SIZE,

            "batch_size":
                BATCH_SIZE,

            "learning_rate":
                LEARNING_RATE,

            "momentum":
                MOMENTUM,

            "weight_decay":
                WEIGHT_DECAY,

            "nesterov":
                NESTEROV,

            "amp":
                USE_AMP,

            "workers":
                NUM_WORKERS,

            "parameter_count":
                parameter_count,

            "dropout":
                0.65,

            "batchnorm":
                False,

            "augmentation":
                False,

            "class_weighted_loss":
                False,

            "loss":
                "CrossEntropyLoss",
        },
    }


    return checkpoint


# ============================================================
# TRAINING LOG
# ============================================================

def initialize_log():

    with open(

        LOG_PATH,

        "w",

        newline="",

        encoding="utf-8",

    ) as file:

        writer = csv.writer(
            file
        )


        writer.writerow(
            [

                "epoch",

                "train_loss",

                "train_accuracy",

                "validation_loss",

                "validation_accuracy",

                "macro_f1",

                "learning_rate",

                "epoch_time_seconds",
            ]
        )


def append_log(
    epoch,
    train_loss,
    train_accuracy,
    validation_loss,
    validation_accuracy,
    macro_f1,
    learning_rate,
    epoch_time,
):

    with open(

        LOG_PATH,

        "a",

        newline="",

        encoding="utf-8",

    ) as file:

        writer = csv.writer(
            file
        )


        writer.writerow(
            [

                epoch,

                train_loss,

                train_accuracy,

                validation_loss,

                validation_accuracy,

                macro_f1,

                learning_rate,

                epoch_time,
            ]
        )


# ============================================================
# MAIN E0 TRAINING
# ============================================================

def train():

    print("=" * 70)

    print(
        "E0 - FINAL BASELINE TRAINING"
    )

    print("=" * 70)


    # --------------------------------------------------------
    # Reproducibility
    # --------------------------------------------------------

    set_seed(
        SEED
    )


    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    device = torch.device(

        "cuda"

        if torch.cuda.is_available()

        else "cpu"
    )


    print()

    print(
        f"Device      : "
        f"{device}"
    )


    if torch.cuda.is_available():

        print(
            f"GPU         : "
            f"{torch.cuda.get_device_name(0)}"
        )


        gpu_memory = (

            torch.cuda
            .get_device_properties(0)
            .total_memory

            / (1024 ** 3)
        )


        print(
            f"GPU memory  : "
            f"{gpu_memory:.2f} GB"
        )


    # --------------------------------------------------------
    # Data
    # --------------------------------------------------------

    (
        train_loader,
        val_loader,
        train_dataset,
        val_dataset,

    ) = create_dataloaders()


    # --------------------------------------------------------
    # Baseline model
    # --------------------------------------------------------

    model = create_model().to(
        device
    )


    parameter_count = sum(

        parameter.numel()

        for parameter
        in model.parameters()

        if parameter.requires_grad
    )


    print()

    print(
        f"Training    : "
        f"{len(train_dataset):,}"
    )


    print(
        f"Validation  : "
        f"{len(val_dataset):,}"
    )


    print(
        f"Classes     : "
        f"{len(train_dataset.class_to_index)}"
    )


    print(
        f"Parameters  : "
        f"{parameter_count:,}"
    )


    # --------------------------------------------------------
    # Safety verification
    # --------------------------------------------------------

    expected_parameters = 2_423_290


    if parameter_count != expected_parameters:

        raise RuntimeError(

            "\nE0 parameter count does not match "
            "the established baseline.\n\n"

            f"Expected : "
            f"{expected_parameters:,}\n"

            f"Found    : "
            f"{parameter_count:,}\n\n"

            "Training stopped to prevent an "
            "incorrect E0 experiment."
        )


    # ========================================================
    # LOSS
    # ========================================================
    #
    # ORIGINAL E0:
    #
    # Standard CrossEntropyLoss.
    #
    # NO class weighting.
    # ========================================================

    criterion = (
        nn.CrossEntropyLoss()
    )


    # ========================================================
    # OPTIMIZER
    # ========================================================

    optimizer = torch.optim.SGD(

        model.parameters(),

        lr=LEARNING_RATE,

        momentum=MOMENTUM,

        weight_decay=WEIGHT_DECAY,

        nesterov=NESTEROV,
    )


    # ========================================================
    # AMP
    # ========================================================

    scaler = torch.amp.GradScaler(

        "cuda",

        enabled=(
            USE_AMP
            and
            device.type == "cuda"
        ),
    )


    # ========================================================
    # CONFIGURATION DISPLAY
    # ========================================================

    print()

    print(
        "TRAINING CONFIGURATION"
    )

    print("-" * 70)


    print(
        f"Epochs       : "
        f"{EPOCHS}"
    )


    print(
        f"Batch size   : "
        f"{BATCH_SIZE}"
    )


    print(
        f"Workers      : "
        f"{NUM_WORKERS}"
    )


    print(
        f"Learning rate: "
        f"{LEARNING_RATE}"
    )


    print(
        f"Momentum     : "
        f"{MOMENTUM}"
    )


    print(
        f"Weight decay : "
        f"{WEIGHT_DECAY}"
    )


    print(
        f"Nesterov     : "
        f"{NESTEROV}"
    )


    print(
        f"AMP          : "
        f"{USE_AMP}"
    )


    print(
        f"Loss         : "
        f"CrossEntropyLoss"
    )


    print(
        f"BatchNorm    : "
        f"False"
    )


    print(
        f"Augmentation : "
        f"False"
    )


    print(
        f"Class weights: "
        f"False"
    )


    print(
        f"Resume       : "
        f"{RESUME_TRAINING}"
    )


    print(
        f"Output       : "
        f"{EXPERIMENT_DIR}"
    )


    print()


    # ========================================================
    # START / RESUME STATE
    # ========================================================

    start_epoch = 1

    best_validation_accuracy = 0.0

    best_epoch = 0


    # ========================================================
    # RESUME
    # ========================================================

    if RESUME_TRAINING:

        if not LATEST_CHECKPOINT_PATH.exists():

            raise FileNotFoundError(

                "RESUME_TRAINING is True, "
                "but no E0 latest checkpoint exists:\n"

                f"{LATEST_CHECKPOINT_PATH}"
            )


        checkpoint = torch.load(

            LATEST_CHECKPOINT_PATH,

            map_location=device,
        )


        # ----------------------------------------------------
        # Make sure we are actually loading E0.
        # ----------------------------------------------------

        if (
            checkpoint.get(
                "experiment"
            )
            != "E0"
        ):

            raise RuntimeError(

                "The checkpoint is not an "
                "E0 baseline checkpoint."
            )


        model.load_state_dict(

            checkpoint[
                "model_state_dict"
            ]
        )


        optimizer.load_state_dict(

            checkpoint[
                "optimizer_state_dict"
            ]
        )


        if (
            "scaler_state_dict"
            in checkpoint
        ):

            scaler.load_state_dict(

                checkpoint[
                    "scaler_state_dict"
                ]
            )


        start_epoch = (

            checkpoint[
                "epoch"
            ]

            + 1
        )


        best_validation_accuracy = (

            checkpoint[
                "best_validation_accuracy"
            ]
        )


        best_epoch = (

            checkpoint[
                "best_epoch"
            ]
        )


        print(
            f"Resuming from epoch "
            f"{checkpoint['epoch']}."
        )


        print(
            f"Next epoch: "
            f"{start_epoch}"
        )


        print(
            f"Best validation accuracy so far: "
            f"{best_validation_accuracy:.2f}%"
        )


        print()


    # ========================================================
    # NEW E0 RUN
    # ========================================================

    else:

        existing_files = [

            BEST_CHECKPOINT_PATH,

            LATEST_CHECKPOINT_PATH,

            LOG_PATH,
        ]


        if any(
            path.exists()
            for path
            in existing_files
        ):

            raise FileExistsError(

                "\nExisting E0 experiment data detected:\n\n"

                f"{EXPERIMENT_DIR}\n\n"

                "Training has NOT started.\n\n"

                "This protection prevents another accidental "
                "E0 overwrite.\n\n"

                "If this is an interrupted E0 run, set:\n"

                "RESUME_TRAINING = True"
            )


        initialize_log()


    # ========================================================
    # ALREADY COMPLETE CHECK
    # ========================================================

    if start_epoch > EPOCHS:

        print(
            "E0 training is already complete."
        )

        return


    total_start_time = (
        time.time()
    )


    # ========================================================
    # EPOCH LOOP
    # ========================================================

    for epoch in range(
        start_epoch,
        EPOCHS + 1,
    ):

        epoch_start_time = (
            time.time()
        )


        # ----------------------------------------------------
        # TRAIN
        # ----------------------------------------------------

        (
            train_loss,
            train_accuracy,

        ) = train_one_epoch(

            model,

            train_loader,

            criterion,

            optimizer,

            scaler,

            device,

            epoch,
        )


        # ----------------------------------------------------
        # VALIDATE
        # ----------------------------------------------------

        (
            validation_loss,
            validation_accuracy,
            macro_f1,

        ) = validate(

            model,

            val_loader,

            criterion,

            device,

            epoch,
        )


        epoch_time = (

            time.time()

            - epoch_start_time
        )


        learning_rate = (

            optimizer
            .param_groups[0]["lr"]
        )


        # ----------------------------------------------------
        # LOG
        # ----------------------------------------------------

        append_log(

            epoch,

            train_loss,

            train_accuracy,

            validation_loss,

            validation_accuracy,

            macro_f1,

            learning_rate,

            epoch_time,
        )


        # ----------------------------------------------------
        # BEST MODEL CHECK
        # ----------------------------------------------------

        is_best = (

            validation_accuracy

            > best_validation_accuracy
        )


        if is_best:

            best_validation_accuracy = (
                validation_accuracy
            )

            best_epoch = (
                epoch
            )


        # ----------------------------------------------------
        # CREATE CHECKPOINT
        # ----------------------------------------------------

        checkpoint = create_checkpoint(

            model,

            optimizer,

            scaler,

            epoch,

            validation_accuracy,

            best_validation_accuracy,

            best_epoch,

            train_dataset.class_to_index,
        )


        # ----------------------------------------------------
        # SAVE LATEST
        # ----------------------------------------------------

        torch.save(

            checkpoint,

            LATEST_CHECKPOINT_PATH,
        )


        # ----------------------------------------------------
        # SAVE BEST
        # ----------------------------------------------------

        if is_best:

            torch.save(

                checkpoint,

                BEST_CHECKPOINT_PATH,
            )


            best_marker = (
                " <-- BEST"
            )


        else:

            best_marker = ""


        # ----------------------------------------------------
        # EPOCH SUMMARY
        # ----------------------------------------------------

        print()


        print(
            f"E0 Epoch "
            f"{epoch:02d}/{EPOCHS} | "

            f"Train Loss: "
            f"{train_loss:.4f} | "

            f"Train Acc: "
            f"{train_accuracy:.2f}% | "

            f"Val Loss: "
            f"{validation_loss:.4f} | "

            f"Val Acc: "
            f"{validation_accuracy:.2f}% | "

            f"Macro-F1: "
            f"{macro_f1:.2f}% | "

            f"Time: "
            f"{epoch_time:.1f}s"

            f"{best_marker}"
        )


        print(
            f"Best so far: "
            f"{best_validation_accuracy:.2f}% "
            f"(epoch {best_epoch})"
        )


        if torch.cuda.is_available():

            peak_memory = (

                torch.cuda
                .max_memory_allocated()

                / (1024 ** 3)
            )


            print(
                f"Peak GPU memory: "
                f"{peak_memory:.2f} GB"
            )


            torch.cuda.reset_peak_memory_stats()


        print()


    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    total_time = (

        time.time()

        - total_start_time
    )


    print("=" * 70)

    print(
        "E0 BASELINE TRAINING COMPLETE"
    )

    print("=" * 70)


    print(
        f"Best epoch               : "
        f"{best_epoch}"
    )


    print(
        f"Best validation accuracy : "
        f"{best_validation_accuracy:.2f}%"
    )


    print(
        f"Parameters               : "
        f"{parameter_count:,}"
    )


    print(
        f"Session training time     : "
        f"{total_time / 60:.2f} minutes"
    )


    print()


    print(
        f"Best model:\n"
        f"{BEST_CHECKPOINT_PATH}"
    )


    print()


    print(
        f"Latest checkpoint:\n"
        f"{LATEST_CHECKPOINT_PATH}"
    )


    print()


    print(
        f"Training log:\n"
        f"{LOG_PATH}"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    train()