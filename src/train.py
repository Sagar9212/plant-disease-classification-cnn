from pathlib import Path
import csv
import random
import time

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn

from torch.utils.data import (
    Dataset,
    DataLoader,
)

from torchvision import transforms

from sklearn.metrics import f1_score

from tqdm import tqdm

from baseline_model import BaselineModel
from improved_model import ImprovedModel


# ============================================================
# EXPERIMENT
# ============================================================
#
# E0 = Baseline
#
# E1 = E0 + additional convolution
#
# E2 = E1 + Batch Normalization
#
# E3 = E2 + data augmentation
#
# E4 = E2 + class-weighted CrossEntropyLoss
#
# IMPORTANT:
# E4 is based on E2, NOT E3.
# Therefore E4 does NOT use data augmentation.
#
# ============================================================

EXPERIMENT_NAME = "E4"


# ============================================================
# CONFIGURATION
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
# EXPERIMENT OUTPUT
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


CLASS_WEIGHT_PATH = (
    EXPERIMENT_DIR
    / "class_weights.csv"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)


    if torch.cuda.is_available():

        torch.cuda.manual_seed(seed)

        torch.cuda.manual_seed_all(seed)


    torch.backends.cudnn.benchmark = True


# ============================================================
# DATASET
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


    def __getitem__(self, index):

        row = self.data.iloc[
            index
        ]


        image_path = (

            self.dataset_dir

            / row[
                "relative_path"
            ]
        )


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
# PREPROCESSING
# ============================================================

def create_transforms():

    # --------------------------------------------------------
    # E4 deliberately returns to the exact preprocessing
    # used by E2.
    #
    # NO augmentation.
    #
    # This ensures the only E2 -> E4 change is the loss.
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
        create_transforms()
    )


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
# MODEL SELECTION
# ============================================================

def create_model():

    # --------------------------------------------------------
    # E0
    # --------------------------------------------------------

    if EXPERIMENT_NAME == "E0":

        return BaselineModel(

            num_classes=(
                NUM_CLASSES
            ),

            dropout=0.65,
        )


    # --------------------------------------------------------
    # E1
    # --------------------------------------------------------

    elif EXPERIMENT_NAME == "E1":

        return ImprovedModel(

            num_classes=(
                NUM_CLASSES
            ),

            dropout=0.65,

            use_batchnorm=False,
        )


    # --------------------------------------------------------
    # E2
    # --------------------------------------------------------

    elif EXPERIMENT_NAME == "E2":

        return ImprovedModel(

            num_classes=(
                NUM_CLASSES
            ),

            dropout=0.65,

            use_batchnorm=True,
        )


    # --------------------------------------------------------
    # E3
    #
    # Architecture is identical to E2.
    # --------------------------------------------------------

    elif EXPERIMENT_NAME == "E3":

        return ImprovedModel(

            num_classes=(
                NUM_CLASSES
            ),

            dropout=0.65,

            use_batchnorm=True,
        )


    # --------------------------------------------------------
    # E4
    #
    # Architecture is also identical to E2.
    #
    # E4's change is class-weighted loss only.
    # --------------------------------------------------------

    elif EXPERIMENT_NAME == "E4":

        return ImprovedModel(

            num_classes=(
                NUM_CLASSES
            ),

            dropout=0.65,

            use_batchnorm=True,
        )


    else:

        raise ValueError(

            f"Unknown experiment: "
            f"{EXPERIMENT_NAME}"
        )


# ============================================================
# CLASS WEIGHTS
# ============================================================

def calculate_class_weights(
    train_dataset,
    device,
):

    # --------------------------------------------------------
    # Count classes using TRAINING DATA ONLY.
    # --------------------------------------------------------

    class_counts = (

        train_dataset
        .data[
            "class_name"
        ]
        .value_counts()
    )


    total_samples = len(
        train_dataset
    )


    number_of_classes = len(
        train_dataset.class_to_index
    )


    # --------------------------------------------------------
    # Balanced inverse-frequency formula:
    #
    # weight_c =
    #
    # total samples
    # -----------------------------
    # number classes * class count
    #
    # This gives minority classes larger loss weights.
    # --------------------------------------------------------

    weights = torch.zeros(
        number_of_classes,
        dtype=torch.float32,
    )


    weight_rows = []


    # Sort by integer class index so the weight tensor exactly
    # matches the model's output class ordering.
    ordered_classes = sorted(

        train_dataset
        .class_to_index
        .items(),

        key=lambda item: item[1],
    )


    for (
        class_name,
        class_index,

    ) in ordered_classes:

        count = int(
            class_counts[
                class_name
            ]
        )


        weight = (

            total_samples

            / (
                number_of_classes
                * count
            )
        )


        weights[
            class_index
        ] = weight


        weight_rows.append(
            {

                "class_index":
                    class_index,

                "class_name":
                    class_name,

                "training_samples":
                    count,

                "class_weight":
                    weight,
            }
        )


    # --------------------------------------------------------
    # Save weights for project evidence.
    # --------------------------------------------------------

    pd.DataFrame(
        weight_rows
    ).to_csv(

        CLASS_WEIGHT_PATH,

        index=False,
    )


    return weights.to(
        device
    )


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
            f"{EXPERIMENT_NAME} "
            f"Epoch {epoch:02d} Training"
        ),

        unit="batch",

        dynamic_ncols=True,
    )


    for images, labels in progress_bar:

        images = images.to(

            device,

            non_blocking=True,
        )


        labels = labels.to(

            device,

            non_blocking=True,
        )


        optimizer.zero_grad(
            set_to_none=True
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


        scaler.scale(
            loss
        ).backward()


        scaler.step(
            optimizer
        )


        scaler.update()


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
            f"{EXPERIMENT_NAME} "
            f"Epoch {epoch:02d} Validation"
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
# CHECKPOINT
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


    return {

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

            "batchnorm":
                True,

            "augmentation":
                False,

            "class_weighted_loss":
                True,

            "class_weight_formula":
                "N / (C * n_c)",
        },
    }


# ============================================================
# LOGGING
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
# TRAIN
# ============================================================

def train():

    print("=" * 70)

    print(
        f"{EXPERIMENT_NAME} - FULL TRAINING"
    )

    print("=" * 70)


    set_seed(
        SEED
    )


    device = torch.device(

        "cuda"

        if torch.cuda.is_available()

        else "cpu"
    )


    print()

    print(
        f"Experiment        : "
        f"{EXPERIMENT_NAME}"
    )


    print(
        f"Device            : "
        f"{device}"
    )


    if torch.cuda.is_available():

        print(
            f"GPU               : "
            f"{torch.cuda.get_device_name(0)}"
        )


    (
        train_loader,
        val_loader,
        train_dataset,
        val_dataset,

    ) = create_dataloaders()


    model = create_model().to(
        device
    )


    parameter_count = sum(

        parameter.numel()

        for parameter
        in model.parameters()

        if parameter.requires_grad
    )


    # ========================================================
    # CLASS WEIGHTS
    # ========================================================

    class_weights = calculate_class_weights(

        train_dataset,

        device,
    )


    # ========================================================
    # WEIGHTED CROSS ENTROPY
    # ========================================================

    criterion = nn.CrossEntropyLoss(

        weight=class_weights
    )


    optimizer = torch.optim.SGD(

        model.parameters(),

        lr=LEARNING_RATE,

        momentum=MOMENTUM,

        weight_decay=WEIGHT_DECAY,

        nesterov=NESTEROV,
    )


    scaler = torch.amp.GradScaler(

        "cuda",

        enabled=(
            USE_AMP
            and
            device.type == "cuda"
        ),
    )


    print()

    print(
        f"Training          : "
        f"{len(train_dataset):,}"
    )


    print(
        f"Validation        : "
        f"{len(val_dataset):,}"
    )


    print(
        f"Classes           : "
        f"{len(train_dataset.class_to_index)}"
    )


    print(
        f"Parameters        : "
        f"{parameter_count:,}"
    )


    print(
        "BatchNorm         : True"
    )


    print(
        "Augmentation      : False"
    )


    print(
        "Class-weighted CE : True"
    )


    print()

    print("=" * 70)

    print(
        "CLASS WEIGHT SUMMARY"
    )

    print("=" * 70)


    print(
        f"Minimum weight : "
        f"{class_weights.min().item():.4f}"
    )


    print(
        f"Maximum weight : "
        f"{class_weights.max().item():.4f}"
    )


    print(
        f"Mean weight    : "
        f"{class_weights.mean().item():.4f}"
    )


    print(
        f"Weights saved  : "
        f"{CLASS_WEIGHT_PATH}"
    )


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
        f"Resume       : "
        f"{RESUME_TRAINING}"
    )


    print(
        f"Output       : "
        f"{EXPERIMENT_DIR}"
    )


    print()


    start_epoch = 1

    best_validation_accuracy = 0.0

    best_epoch = 0


    # ========================================================
    # RESUME
    # ========================================================

    if RESUME_TRAINING:

        if not LATEST_CHECKPOINT_PATH.exists():

            raise FileNotFoundError(

                "Resume requested, but no "
                "latest checkpoint exists."
            )


        checkpoint = torch.load(

            LATEST_CHECKPOINT_PATH,

            map_location=device,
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

            checkpoint["epoch"]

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


    # ========================================================
    # NEW EXPERIMENT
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

                "\nExisting E4 experiment detected:\n"

                f"{EXPERIMENT_DIR}\n\n"

                "Nothing was overwritten.\n"

                "Set RESUME_TRAINING = True "
                "if you want to continue it."
            )


        initialize_log()


    if start_epoch > EPOCHS:

        print(
            "Experiment already complete."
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
        # Save latest
        # ----------------------------------------------------

        torch.save(

            checkpoint,

            LATEST_CHECKPOINT_PATH,
        )


        # ----------------------------------------------------
        # Save best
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


        print()


        print(
            f"{EXPERIMENT_NAME} "
            f"Epoch {epoch:02d}/{EPOCHS} | "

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
    # COMPLETE
    # ========================================================

    total_time = (

        time.time()

        - total_start_time
    )


    print("=" * 70)

    print(
        f"{EXPERIMENT_NAME} "
        f"TRAINING COMPLETE"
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


    print()


    print(
        f"Class weights:\n"
        f"{CLASS_WEIGHT_PATH}"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    train()