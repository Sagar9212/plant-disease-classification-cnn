from pathlib import Path

import numpy as np
import pandas as pd

from PIL import Image

import torch

from torch.utils.data import (
    Dataset,
    DataLoader,
)

from torchvision import transforms

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

import matplotlib.pyplot as plt

from tqdm import tqdm

from baseline_model import BaselineModel
from improved_model import ImprovedModel


# ============================================================
# FINAL MODEL EVALUATION
# ============================================================
#
# Models evaluated:
#
# E0:
#   Baseline CNN
#
# E2:
#   Improved CNN
#   + additional convolution
#   + Batch Normalization
#
# IMPORTANT:
#
# The TEST split has not been used during training or
# validation.
#
# This script is the first stage that loads test.csv.
#
# ============================================================


# ============================================================
# CONFIGURATION
# ============================================================

NUM_CLASSES = 38

IMAGE_SIZE = 224

BATCH_SIZE = 32

NUM_WORKERS = 4

USE_AMP = True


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


TEST_MANIFEST = (
    SPLIT_DIR
    / "test.csv"
)


# ============================================================
# TRAINED CHECKPOINTS
# ============================================================

E0_CHECKPOINT = (
    PROJECT_ROOT
    / "outputs"
    / "experiments"
    / "E0"
    / "best.pt"
)


E2_CHECKPOINT = (
    PROJECT_ROOT
    / "outputs"
    / "experiments"
    / "E2"
    / "best.pt"
)


# ============================================================
# OUTPUT DIRECTORY
# ============================================================

EVALUATION_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "evaluation"
)


EVALUATION_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# TEST DATASET
# ============================================================

class PlantVillageTestDataset(Dataset):

    def __init__(
        self,
        manifest_path,
        dataset_dir,
        class_to_index,
        transform=None,
    ):

        self.data = pd.read_csv(
            manifest_path
        )


        self.dataset_dir = (
            dataset_dir
        )


        self.class_to_index = (
            class_to_index
        )


        self.transform = (
            transform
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


        class_name = (
            row["class_name"]
        )


        label = self.class_to_index[
            class_name
        ]


        return (
            image,
            label,
            str(row["relative_path"]),
        )


# ============================================================
# TEST PREPROCESSING
# ============================================================

def create_test_transform():

    # --------------------------------------------------------
    # Test preprocessing must NOT contain random augmentation.
    #
    # This matches validation preprocessing.
    # --------------------------------------------------------

    return transforms.Compose(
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


# ============================================================
# MODEL CREATION
# ============================================================

def create_model(
    experiment,
):

    # --------------------------------------------------------
    # E0
    # --------------------------------------------------------

    if experiment == "E0":

        model = BaselineModel(

            num_classes=NUM_CLASSES,

            dropout=0.65,
        )


    # --------------------------------------------------------
    # E2
    #
    # Additional convolution + BatchNorm
    # --------------------------------------------------------

    elif experiment == "E2":

        model = ImprovedModel(

            num_classes=NUM_CLASSES,

            dropout=0.65,

            use_batchnorm=True,
        )


    else:

        raise ValueError(

            f"Unknown experiment: "
            f"{experiment}"
        )


    return model


# ============================================================
# LOAD CHECKPOINT
# ============================================================

def load_model(
    experiment,
    checkpoint_path,
    device,
):

    if not checkpoint_path.exists():

        raise FileNotFoundError(

            f"\nCheckpoint not found:\n"
            f"{checkpoint_path}"
        )


    checkpoint = torch.load(

        checkpoint_path,

        map_location=device,
    )


    checkpoint_experiment = (
        checkpoint.get(
            "experiment"
        )
    )


    if (
        checkpoint_experiment is not None
        and
        checkpoint_experiment != experiment
    ):

        raise RuntimeError(

            f"Checkpoint mismatch.\n\n"

            f"Expected experiment : "
            f"{experiment}\n"

            f"Checkpoint contains : "
            f"{checkpoint_experiment}"
        )


    model = create_model(
        experiment
    )


    model.load_state_dict(

        checkpoint[
            "model_state_dict"
        ]
    )


    model = model.to(
        device
    )


    model.eval()


    class_to_index = checkpoint[
        "class_to_index"
    ]


    parameter_count = sum(

        parameter.numel()

        for parameter
        in model.parameters()

        if parameter.requires_grad
    )


    return (
        model,
        checkpoint,
        class_to_index,
        parameter_count,
    )


# ============================================================
# CREATE TEST LOADER
# ============================================================

def create_test_loader(
    class_to_index,
):

    transform = (
        create_test_transform()
    )


    dataset = PlantVillageTestDataset(

        manifest_path=(
            TEST_MANIFEST
        ),

        dataset_dir=(
            DATASET_DIR
        ),

        class_to_index=(
            class_to_index
        ),

        transform=(
            transform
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


    loader = DataLoader(

        dataset,

        shuffle=False,

        **loader_options,
    )


    return (
        dataset,
        loader,
    )


# ============================================================
# RUN INFERENCE
# ============================================================

def run_inference(
    experiment,
    model,
    loader,
    device,
):

    all_labels = []

    all_predictions = []

    all_confidences = []

    all_paths = []


    progress_bar = tqdm(

        loader,

        desc=(
            f"{experiment} Test"
        ),

        unit="batch",

        dynamic_ncols=True,
    )


    with torch.inference_mode():

        for (
            images,
            labels,
            paths,

        ) in progress_bar:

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


            probabilities = torch.softmax(

                outputs,

                dim=1,
            )


            confidences, predictions = (
                probabilities.max(
                    dim=1
                )
            )


            all_labels.extend(

                labels
                .cpu()
                .numpy()
                .tolist()
            )


            all_predictions.extend(

                predictions
                .cpu()
                .numpy()
                .tolist()
            )


            all_confidences.extend(

                confidences
                .cpu()
                .float()
                .numpy()
                .tolist()
            )


            all_paths.extend(
                list(paths)
            )


    return (
        np.array(
            all_labels
        ),

        np.array(
            all_predictions
        ),

        np.array(
            all_confidences
        ),

        all_paths,
    )


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    y_true,
    y_pred,
):

    accuracy = accuracy_score(

        y_true,
        y_pred,
    )


    macro_precision = precision_score(

        y_true,
        y_pred,

        average="macro",

        zero_division=0,
    )


    macro_recall = recall_score(

        y_true,
        y_pred,

        average="macro",

        zero_division=0,
    )


    macro_f1 = f1_score(

        y_true,
        y_pred,

        average="macro",

        zero_division=0,
    )


    weighted_f1 = f1_score(

        y_true,
        y_pred,

        average="weighted",

        zero_division=0,
    )


    return {

        "accuracy":
            accuracy,

        "macro_precision":
            macro_precision,

        "macro_recall":
            macro_recall,

        "macro_f1":
            macro_f1,

        "weighted_f1":
            weighted_f1,
    }


# ============================================================
# SAVE PER-CLASS METRICS
# ============================================================

def save_classification_report(
    experiment,
    y_true,
    y_pred,
    index_to_class,
    output_dir,
):

    labels = list(
        range(
            NUM_CLASSES
        )
    )


    class_names = [

        index_to_class[index]

        for index
        in labels
    ]


    report = classification_report(

        y_true,

        y_pred,

        labels=labels,

        target_names=class_names,

        output_dict=True,

        zero_division=0,
    )


    rows = []


    for (
        class_index,
        class_name,

    ) in zip(
        labels,
        class_names,
    ):

        metrics = report[
            class_name
        ]


        rows.append(
            {

                "class_index":
                    class_index,

                "class_name":
                    class_name,

                "precision":
                    metrics[
                        "precision"
                    ],

                "recall":
                    metrics[
                        "recall"
                    ],

                "f1_score":
                    metrics[
                        "f1-score"
                    ],

                "support":
                    int(
                        metrics[
                            "support"
                        ]
                    ),
            }
        )


    dataframe = pd.DataFrame(
        rows
    )


    dataframe.to_csv(

        output_dir
        / "per_class_metrics.csv",

        index=False,
    )


    return dataframe


# ============================================================
# SAVE PREDICTIONS
# ============================================================

def save_predictions(
    y_true,
    y_pred,
    confidences,
    paths,
    index_to_class,
    output_dir,
):

    rows = []


    for (
        path,
        true_index,
        predicted_index,
        confidence,

    ) in zip(

        paths,
        y_true,
        y_pred,
        confidences,
    ):

        rows.append(
            {

                "relative_path":
                    path,

                "true_class":
                    index_to_class[
                        int(true_index)
                    ],

                "predicted_class":
                    index_to_class[
                        int(predicted_index)
                    ],

                "confidence":
                    float(
                        confidence
                    ),

                "correct":
                    bool(
                        true_index
                        == predicted_index
                    ),
            }
        )


    dataframe = pd.DataFrame(
        rows
    )


    dataframe.to_csv(

        output_dir
        / "predictions.csv",

        index=False,
    )


# ============================================================
# CONFUSION MATRIX
# ============================================================

def save_confusion_matrix(
    experiment,
    y_true,
    y_pred,
    index_to_class,
    output_dir,
):

    labels = list(
        range(
            NUM_CLASSES
        )
    )


    matrix = confusion_matrix(

        y_true,

        y_pred,

        labels=labels,
    )


    class_names = [

        index_to_class[index]

        for index
        in labels
    ]


    # Shorten names slightly for readability.
    display_names = [

        name.replace(
            "___",
            "\n"
        )

        for name
        in class_names
    ]


    figure = plt.figure(

        figsize=(
            20,
            18,
        )
    )


    axis = figure.add_subplot(
        111
    )


    image = axis.imshow(
        matrix
    )


    figure.colorbar(
        image,
        ax=axis,
    )


    axis.set_title(

        f"{experiment} - Test Confusion Matrix",

        fontsize=16,
    )


    axis.set_xlabel(
        "Predicted Class"
    )


    axis.set_ylabel(
        "True Class"
    )


    axis.set_xticks(
        np.arange(
            NUM_CLASSES
        )
    )


    axis.set_yticks(
        np.arange(
            NUM_CLASSES
        )
    )


    axis.set_xticklabels(

        display_names,

        rotation=90,

        fontsize=6,
    )


    axis.set_yticklabels(

        display_names,

        fontsize=6,
    )


    figure.tight_layout()


    figure.savefig(

        output_dir
        / "confusion_matrix.png",

        dpi=200,

        bbox_inches="tight",
    )


    plt.close(
        figure
    )


# ============================================================
# SAVE METRICS TEXT
# ============================================================

def save_metrics(
    experiment,
    checkpoint,
    parameter_count,
    test_samples,
    metrics,
    output_dir,
):

    path = (
        output_dir
        / "metrics.txt"
    )


    with open(

        path,

        "w",

        encoding="utf-8",

    ) as file:

        file.write(
            f"{experiment} TEST RESULTS\n"
        )

        file.write(
            "=" * 60
            + "\n\n"
        )


        file.write(

            f"Checkpoint epoch       : "
            f"{checkpoint.get('epoch', 'N/A')}\n"
        )


        file.write(

            f"Validation accuracy    : "
            f"{checkpoint.get('validation_accuracy', 0):.2f}%\n"
        )


        file.write(

            f"Parameters             : "
            f"{parameter_count:,}\n"
        )


        file.write(

            f"Test images            : "
            f"{test_samples:,}\n\n"
        )


        file.write(

            f"Test accuracy          : "
            f"{metrics['accuracy'] * 100:.2f}%\n"
        )


        file.write(

            f"Macro precision        : "
            f"{metrics['macro_precision'] * 100:.2f}%\n"
        )


        file.write(

            f"Macro recall           : "
            f"{metrics['macro_recall'] * 100:.2f}%\n"
        )


        file.write(

            f"Macro F1               : "
            f"{metrics['macro_f1'] * 100:.2f}%\n"
        )


        file.write(

            f"Weighted F1            : "
            f"{metrics['weighted_f1'] * 100:.2f}%\n"
        )


# ============================================================
# EVALUATE ONE MODEL
# ============================================================

def evaluate_model(
    experiment,
    checkpoint_path,
    device,
):

    print()

    print("=" * 70)

    print(
        f"{experiment} - TEST EVALUATION"
    )

    print("=" * 70)


    (
        model,
        checkpoint,
        class_to_index,
        parameter_count,

    ) = load_model(

        experiment,

        checkpoint_path,

        device,
    )


    # --------------------------------------------------------
    # Convert:
    #
    # class name -> index
    #
    # into:
    #
    # index -> class name
    # --------------------------------------------------------

    index_to_class = {

        index: class_name

        for (
            class_name,
            index,

        ) in class_to_index.items()
    }


    (
        test_dataset,
        test_loader,

    ) = create_test_loader(

        class_to_index
    )


    print()

    print(
        f"Checkpoint  : "
        f"{checkpoint_path}"
    )


    print(
        f"Best epoch  : "
        f"{checkpoint.get('epoch', 'N/A')}"
    )


    print(
        f"Parameters  : "
        f"{parameter_count:,}"
    )


    print(
        f"Test images : "
        f"{len(test_dataset):,}"
    )


    # --------------------------------------------------------
    # Verify expected test size
    # --------------------------------------------------------

    expected_test_size = 5429


    if (
        len(test_dataset)
        != expected_test_size
    ):

        raise RuntimeError(

            "\nUnexpected test-set size.\n\n"

            f"Expected : "
            f"{expected_test_size:,}\n"

            f"Found    : "
            f"{len(test_dataset):,}\n\n"

            "Evaluation stopped."
        )


    (
        y_true,
        y_pred,
        confidences,
        paths,

    ) = run_inference(

        experiment,

        model,

        test_loader,

        device,
    )


    metrics = calculate_metrics(

        y_true,
        y_pred,
    )


    output_dir = (

        EVALUATION_DIR
        / experiment
    )


    output_dir.mkdir(

        parents=True,

        exist_ok=True,
    )


    save_classification_report(

        experiment,

        y_true,

        y_pred,

        index_to_class,

        output_dir,
    )


    save_predictions(

        y_true,

        y_pred,

        confidences,

        paths,

        index_to_class,

        output_dir,
    )


    save_confusion_matrix(

        experiment,

        y_true,

        y_pred,

        index_to_class,

        output_dir,
    )


    save_metrics(

        experiment,

        checkpoint,

        parameter_count,

        len(test_dataset),

        metrics,

        output_dir,
    )


    print()

    print("-" * 70)


    print(
        f"Test Accuracy   : "
        f"{metrics['accuracy'] * 100:.2f}%"
    )


    print(
        f"Macro Precision : "
        f"{metrics['macro_precision'] * 100:.2f}%"
    )


    print(
        f"Macro Recall    : "
        f"{metrics['macro_recall'] * 100:.2f}%"
    )


    print(
        f"Macro F1        : "
        f"{metrics['macro_f1'] * 100:.2f}%"
    )


    print(
        f"Weighted F1     : "
        f"{metrics['weighted_f1'] * 100:.2f}%"
    )


    print("-" * 70)


    return {

        "experiment":
            experiment,

        "checkpoint_epoch":
            checkpoint.get(
                "epoch",
                None,
            ),

        "parameters":
            parameter_count,

        "test_images":
            len(test_dataset),

        "test_accuracy":
            metrics[
                "accuracy"
            ],

        "macro_precision":
            metrics[
                "macro_precision"
            ],

        "macro_recall":
            metrics[
                "macro_recall"
            ],

        "macro_f1":
            metrics[
                "macro_f1"
            ],

        "weighted_f1":
            metrics[
                "weighted_f1"
            ],
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)

    print(
        "PLANTVILLAGE FINAL TEST EVALUATION"
    )

    print("=" * 70)


    device = torch.device(

        "cuda"

        if torch.cuda.is_available()

        else "cpu"
    )


    print()

    print(
        f"Device : "
        f"{device}"
    )


    if torch.cuda.is_available():

        print(
            f"GPU    : "
            f"{torch.cuda.get_device_name(0)}"
        )


    # --------------------------------------------------------
    # Safety checks
    # --------------------------------------------------------

    if not TEST_MANIFEST.exists():

        raise FileNotFoundError(

            f"Test manifest not found:\n"
            f"{TEST_MANIFEST}"
        )


    test_manifest_data = pd.read_csv(

        TEST_MANIFEST
    )


    print()

    print(
        f"Test manifest : "
        f"{TEST_MANIFEST}"
    )


    print(
        f"Test samples  : "
        f"{len(test_manifest_data):,}"
    )


    print()

    print(
        "The test split is used only for final evaluation."
    )


    # ========================================================
    # E0
    # ========================================================

    e0_results = evaluate_model(

        experiment="E0",

        checkpoint_path=(
            E0_CHECKPOINT
        ),

        device=device,
    )


    # ========================================================
    # E2
    # ========================================================

    e2_results = evaluate_model(

        experiment="E2",

        checkpoint_path=(
            E2_CHECKPOINT
        ),

        device=device,
    )


    # ========================================================
    # MODEL COMPARISON
    # ========================================================

    comparison = pd.DataFrame(
        [
            e0_results,
            e2_results,
        ]
    )


    # Convert proportions to percentages for easier reading.

    percentage_columns = [

        "test_accuracy",

        "macro_precision",

        "macro_recall",

        "macro_f1",

        "weighted_f1",
    ]


    for column in percentage_columns:

        comparison[
            column
        ] = (

            comparison[
                column
            ]

            * 100.0
        )


    comparison.to_csv(

        EVALUATION_DIR
        / "model_comparison.csv",

        index=False,
    )


    # ========================================================
    # FINAL COMPARISON
    # ========================================================

    print()

    print("=" * 70)

    print(
        "FINAL TEST COMPARISON"
    )

    print("=" * 70)


    print()

    print(
        comparison.to_string(
            index=False
        )
    )


    e0_accuracy = (
        e0_results[
            "test_accuracy"
        ]
        * 100.0
    )


    e2_accuracy = (
        e2_results[
            "test_accuracy"
        ]
        * 100.0
    )


    accuracy_improvement = (

        e2_accuracy

        - e0_accuracy
    )


    e0_macro_f1 = (
        e0_results[
            "macro_f1"
        ]
        * 100.0
    )


    e2_macro_f1 = (
        e2_results[
            "macro_f1"
        ]
        * 100.0
    )


    macro_f1_improvement = (

        e2_macro_f1

        - e0_macro_f1
    )


    print()

    print("-" * 70)


    print(
        f"E0 Test Accuracy : "
        f"{e0_accuracy:.2f}%"
    )


    print(
        f"E2 Test Accuracy : "
        f"{e2_accuracy:.2f}%"
    )


    print(
        f"Accuracy change  : "
        f"{accuracy_improvement:+.2f} "
        f"percentage points"
    )


    print()


    print(
        f"E0 Macro-F1      : "
        f"{e0_macro_f1:.2f}%"
    )


    print(
        f"E2 Macro-F1      : "
        f"{e2_macro_f1:.2f}%"
    )


    print(
        f"Macro-F1 change  : "
        f"{macro_f1_improvement:+.2f} "
        f"percentage points"
    )


    print("-" * 70)


    print()

    print(
        "Evaluation outputs saved to:"
    )


    print(
        EVALUATION_DIR
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()