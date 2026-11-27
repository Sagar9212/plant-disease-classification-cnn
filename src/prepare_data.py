from pathlib import Path
from collections import Counter
import hashlib
import json
import random

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split


# CONFIGURATION

SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.20
TEST_RATIO = 0.10

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

random.seed(SEED)


# PATHS

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "PlantVillage-Dataset"
    / "raw"
    / "color"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs"
LOG_DIR = OUTPUT_DIR / "logs"
FIGURE_DIR = OUTPUT_DIR / "figures"

SPLIT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "splits"
)

LOG_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
SPLIT_DIR.mkdir(parents=True, exist_ok=True)


# HELPER FUNCTIONS

def calculate_sha256(file_path):
    """Return SHA-256 fingerprint of one image."""

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        while True:
            chunk = file.read(1024 * 1024)

            if not chunk:
                break

            sha256.update(chunk)

    return sha256.hexdigest()


def clean_class_name(class_name):
    """Convert raw PlantVillage folder names to readable labels."""

    return (
        class_name
        .replace("___", "\n")
        .replace("_", " ")
    )


# 1. DATASET AUDIT + HASHING

def audit_dataset():

    print("=" * 70)
    print("1. DATASET AUDIT")
    print("=" * 70)

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Dataset not found:\n{DATASET_DIR}"
        )

    class_dirs = sorted(
        folder
        for folder in DATASET_DIR.iterdir()
        if folder.is_dir()
    )

    records = []
    corrupt_files = []
    unexpected_files = []

    format_counter = Counter()
    mode_counter = Counter()
    dimension_counter = Counter()

    print(f"Dataset path : {DATASET_DIR}")
    print(f"Class folders: {len(class_dirs)}")
    print()

    processed = 0

    for class_dir in class_dirs:

        print(f"Auditing: {class_dir.name}")

        for file_path in class_dir.iterdir():

            if not file_path.is_file():
                continue

            extension = file_path.suffix.lower()

            if extension not in VALID_EXTENSIONS:
                unexpected_files.append(str(file_path))
                continue

            try:
                # Verify that PIL can decode the image.
                with Image.open(file_path) as image:
                    image.verify()

                # Reopen because verify() invalidates the image object.
                with Image.open(file_path) as image:

                    width, height = image.size
                    mode = image.mode
                    image_format = image.format

                # Calculate hash ONCE.
                file_hash = calculate_sha256(file_path)

                records.append(
                    {
                        "class_name": class_dir.name,
                        "file_name": file_path.name,
                        "relative_path": str(
                            file_path.relative_to(DATASET_DIR)
                        ),
                        "width": width,
                        "height": height,
                        "mode": mode,
                        "format": image_format,
                        "extension": extension,
                        "sha256": file_hash,
                    }
                )

                dimension_counter[(width, height)] += 1
                mode_counter[mode] += 1
                format_counter[image_format] += 1

                processed += 1

                if processed % 5000 == 0:
                    print(f"Processed {processed:,} images")

            except (
                UnidentifiedImageError,
                OSError,
                ValueError,
            ) as error:

                corrupt_files.append(
                    {
                        "file": str(file_path),
                        "error": str(error),
                    }
                )

    df = pd.DataFrame(records)

    if df.empty:
        raise RuntimeError("No valid images found.")

    class_distribution = (
        df.groupby("class_name")
        .size()
        .sort_values(ascending=False)
        .rename("image_count")
        .reset_index()
    )

    largest_class = class_distribution.iloc[0]
    smallest_class = class_distribution.iloc[-1]

    imbalance_ratio = (
        largest_class["image_count"]
        / smallest_class["image_count"]
    )

    summary = {
        "dataset": "PlantVillage RGB / color",
        "valid_images": int(len(df)),
        "class_count": int(df["class_name"].nunique()),
        "corrupt_images": len(corrupt_files),
        "unexpected_files": len(unexpected_files),

        "largest_class": {
            "name": largest_class["class_name"],
            "count": int(largest_class["image_count"]),
        },

        "smallest_class": {
            "name": smallest_class["class_name"],
            "count": int(smallest_class["image_count"]),
        },

        "largest_to_smallest_ratio": round(
            float(imbalance_ratio),
            3,
        ),

        "image_modes": dict(mode_counter),

        "image_formats": {
            str(key): value
            for key, value in format_counter.items()
        },

        "unique_dimensions": len(dimension_counter),
    }

    # Save results.

    df.to_csv(
        LOG_DIR / "image_metadata.csv",
        index=False,
    )

    class_distribution.to_csv(
        LOG_DIR / "class_distribution.csv",
        index=False,
    )

    with open(
        LOG_DIR / "dataset_audit_summary.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(summary, file, indent=4)

    with open(
        LOG_DIR / "corrupt_files.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(corrupt_files, file, indent=4)

    print()
    print(f"Valid images     : {len(df):,}")
    print(f"Classes          : {df['class_name'].nunique()}")
    print(f"Corrupt images   : {len(corrupt_files)}")
    print(f"Unexpected files : {len(unexpected_files)}")

    print(
        f"Largest class    : "
        f"{largest_class['class_name']} "
        f"({largest_class['image_count']})"
    )

    print(
        f"Smallest class   : "
        f"{smallest_class['class_name']} "
        f"({smallest_class['image_count']})"
    )

    print(
        f"Imbalance ratio  : "
        f"{imbalance_ratio:.2f}:1"
    )

    print(f"Image modes      : {dict(mode_counter)}")
    print(f"Image formats    : {dict(format_counter)}")
    print()

    return df, class_distribution


# 2. DUPLICATE ANALYSIS

def analyse_duplicates(df):

    print("=" * 70)
    print("2. EXACT-DUPLICATE ANALYSIS")
    print("=" * 70)

    hash_counts = (
        df.groupby("sha256")
        .size()
    )

    duplicate_hashes = hash_counts[
        hash_counts > 1
    ]

    duplicate_df = df[
        df["sha256"].isin(duplicate_hashes.index)
    ].copy()

    cross_class = (
        duplicate_df.groupby("sha256")["class_name"]
        .nunique()
    )

    cross_class = cross_class[
        cross_class > 1
    ]

    if len(cross_class) > 0:
        raise RuntimeError(
            "Identical images exist under different "
            "class labels. Manual inspection required."
        )

    duplicate_summary = {
        "total_images": int(len(df)),
        "unique_hashes": int(df["sha256"].nunique()),
        "duplicate_groups": int(len(duplicate_hashes)),
        "files_in_duplicate_groups": int(
            duplicate_hashes.sum()
        ),
        "cross_class_duplicate_groups": int(
            len(cross_class)
        ),
    }

    with open(
        LOG_DIR / "duplicate_audit_summary.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            duplicate_summary,
            file,
            indent=4,
        )

    duplicate_df.to_csv(
        LOG_DIR / "exact_duplicate_files.csv",
        index=False,
    )

    print(
        f"Unique SHA-256 hashes       : "
        f"{df['sha256'].nunique():,}"
    )

    print(
        f"Exact duplicate groups      : "
        f"{len(duplicate_hashes):,}"
    )

    print(
        f"Files in duplicate groups   : "
        f"{duplicate_hashes.sum():,}"
    )

    print(
        f"Cross-class duplicate groups: "
        f"{len(cross_class)}"
    )

    print()

    return duplicate_hashes


# 3. DUPLICATE-AWARE STRATIFIED SPLIT

def create_duplicate_aware_splits(df):

    print("=" * 70)
    print("3. DUPLICATE-AWARE STRATIFIED SPLIT")
    print("=" * 70)

    # Every unique hash becomes one splitting unit.
    groups = (
        df.groupby("sha256")
        .agg(
            class_name=("class_name", "first"),
            group_size=("relative_path", "size"),
        )
        .reset_index()
    )

    duplicate_groups = groups[
        groups["group_size"] > 1
    ]

    train_groups, temp_groups = train_test_split(
        groups,
        test_size=(VAL_RATIO + TEST_RATIO),
        random_state=SEED,
        stratify=groups["class_name"],
    )

    relative_test_ratio = (
        TEST_RATIO
        / (VAL_RATIO + TEST_RATIO)
    )

    val_groups, test_groups = train_test_split(
        temp_groups,
        test_size=relative_test_ratio,
        random_state=SEED,
        stratify=temp_groups["class_name"],
    )

    train_groups = train_groups.copy()
    val_groups = val_groups.copy()
    test_groups = test_groups.copy()

    train_groups["split"] = "train"
    val_groups["split"] = "validation"
    test_groups["split"] = "test"

    assignments = pd.concat(
        [
            train_groups[["sha256", "split"]],
            val_groups[["sha256", "split"]],
            test_groups[["sha256", "split"]],
        ],
        ignore_index=True,
    )

    split_df = df.merge(
        assignments,
        on="sha256",
        how="left",
    )

    if split_df["split"].isna().any():
        raise RuntimeError(
            "Some images did not receive a split."
        )

    train_df = split_df[
        split_df["split"] == "train"
    ].copy()

    val_df = split_df[
        split_df["split"] == "validation"
    ].copy()

    test_df = split_df[
        split_df["split"] == "test"
    ].copy()

    sort_columns = [
        "class_name",
        "relative_path",
    ]

    train_df = train_df.sort_values(sort_columns)
    val_df = val_df.sort_values(sort_columns)
    test_df = test_df.sort_values(sort_columns)

    train_df.to_csv(
        SPLIT_DIR / "train.csv",
        index=False,
    )

    val_df.to_csv(
        SPLIT_DIR / "validation.csv",
        index=False,
    )

    test_df.to_csv(
        SPLIT_DIR / "test.csv",
        index=False,
    )

    all_splits = pd.concat(
        [train_df, val_df, test_df],
        ignore_index=True,
    )

    all_splits.to_csv(
        SPLIT_DIR / "all_splits.csv",
        index=False,
    )

    duplicate_assignments = (
        duplicate_groups.merge(
            assignments,
            on="sha256",
            how="left",
        )
    )

    duplicate_assignments.to_csv(
        SPLIT_DIR / "duplicate_group_assignments.csv",
        index=False,
    )

    print(
        f"Training   : {len(train_df):6d} "
        f"({len(train_df) / len(df):.2%})"
    )

    print(
        f"Validation : {len(val_df):6d} "
        f"({len(val_df) / len(df):.2%})"
    )

    print(
        f"Test       : {len(test_df):6d} "
        f"({len(test_df) / len(df):.2%})"
    )

    print(
        f"Duplicate groups kept together: "
        f"{len(duplicate_groups)}"
    )

    print()

    return train_df, val_df, test_df


# 4. SPLIT VERIFICATION

def verify_splits(
    df,
    train_df,
    val_df,
    test_df,
):

    print("=" * 70)
    print("4. SPLIT VERIFICATION")
    print("=" * 70)

    # Ensure all images were retained.
    total_split_images = (
        len(train_df)
        + len(val_df)
        + len(test_df)
    )

    assert total_split_images == len(df)

    # Ensure all classes exist in all splits.
    expected_classes = set(df["class_name"])

    assert set(train_df["class_name"]) == expected_classes
    assert set(val_df["class_name"]) == expected_classes
    assert set(test_df["class_name"]) == expected_classes

    # Exact duplicate leakage check.
    train_hashes = set(train_df["sha256"])
    val_hashes = set(val_df["sha256"])
    test_hashes = set(test_df["sha256"])

    train_val_overlap = train_hashes & val_hashes
    train_test_overlap = train_hashes & test_hashes
    val_test_overlap = val_hashes & test_hashes

    assert len(train_val_overlap) == 0
    assert len(train_test_overlap) == 0
    assert len(val_test_overlap) == 0

    print(f"All images retained : {total_split_images:,}")

    print(
        f"Classes in train    : "
        f"{train_df['class_name'].nunique()}"
    )

    print(
        f"Classes in val      : "
        f"{val_df['class_name'].nunique()}"
    )

    print(
        f"Classes in test     : "
        f"{test_df['class_name'].nunique()}"
    )

    print()

    print(
        f"Train ↔ Validation exact duplicates : "
        f"{len(train_val_overlap)}"
    )

    print(
        f"Train ↔ Test exact duplicates       : "
        f"{len(train_test_overlap)}"
    )

    print(
        f"Validation ↔ Test exact duplicates  : "
        f"{len(val_test_overlap)}"
    )

    print()
    print("PASS: Exact-duplicate leakage check passed.")
    print()


# 5. VISUALIZATIONS

def create_visualizations(
    df,
    class_distribution,
    train_df,
    val_df,
    test_df,
):

    print("=" * 70)
    print("5. VISUALIZATIONS")
    print("=" * 70)

    # Figure A: Class distribution

    plot_data = class_distribution.sort_values(
        "image_count",
        ascending=True,
    ).copy()

    plot_data["display_name"] = (
        plot_data["class_name"]
        .apply(clean_class_name)
    )

    plt.figure(figsize=(13, 12))

    plt.barh(
        plot_data["display_name"],
        plot_data["image_count"],
    )

    plt.xlabel("Number of Images")
    plt.ylabel("PlantVillage Class")

    plt.title(
        "PlantVillage RGB Dataset — Class Distribution"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "class_distribution.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # Figure B: Representative samples

    sample_rows = 4
    sample_cols = 5
    sample_count = sample_rows * sample_cols

    classes = sorted(
        df["class_name"].unique()
    )

    sample_classes = random.sample(
        classes,
        sample_count,
    )

    fig, axes = plt.subplots(
        sample_rows,
        sample_cols,
        figsize=(15, 12),
    )

    axes = axes.flatten()

    for axis, class_name in zip(
        axes,
        sample_classes,
    ):

        class_rows = df[
            df["class_name"] == class_name
        ]

        sample_row = class_rows.sample(
            n=1,
            random_state=SEED,
        ).iloc[0]

        image_path = (
            DATASET_DIR
            / sample_row["relative_path"]
        )

        with Image.open(image_path) as image:

            image = image.convert("RGB")
            axis.imshow(image)

        axis.set_title(
            clean_class_name(class_name),
            fontsize=9,
        )

        axis.axis("off")

    fig.suptitle(
        "Representative Samples from the PlantVillage RGB Dataset",
        fontsize=18,
    )

    plt.tight_layout(
        rect=[0, 0, 1, 0.96]
    )

    plt.savefig(
        FIGURE_DIR / "representative_samples.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # Figure C: Overall split

    split_names = [
        "Training",
        "Validation",
        "Test",
    ]

    split_counts = [
        len(train_df),
        len(val_df),
        len(test_df),
    ]

    fig, axis = plt.subplots(
        figsize=(9, 6)
    )

    bars = axis.bar(
        split_names,
        split_counts,
    )

    axis.set_title(
        "PlantVillage Dataset Split"
    )

    axis.set_ylabel(
        "Number of Images"
    )

    for bar in bars:

        height = bar.get_height()

        axis.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f"{int(height):,}",
            ha="center",
            va="bottom",
        )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "dataset_split.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # Figure D: Per-class split distribution

    train_counts = (
        train_df.groupby("class_name")
        .size()
        .rename("Training")
    )

    val_counts = (
        val_df.groupby("class_name")
        .size()
        .rename("Validation")
    )

    test_counts = (
        test_df.groupby("class_name")
        .size()
        .rename("Test")
    )

    class_split = pd.concat(
        [
            train_counts,
            val_counts,
            test_counts,
        ],
        axis=1,
    ).fillna(0)

    class_split["Total"] = (
        class_split["Training"]
        + class_split["Validation"]
        + class_split["Test"]
    )

    class_split = class_split.sort_values(
        "Total",
        ascending=True,
    )

    class_split.to_csv(
        LOG_DIR / "class_split_distribution.csv"
    )

    display_labels = [
        clean_class_name(name)
        for name in class_split.index
    ]

    fig, axis = plt.subplots(
        figsize=(14, 16)
    )

    axis.barh(
        display_labels,
        class_split["Training"],
        label="Training",
    )

    axis.barh(
        display_labels,
        class_split["Validation"],
        left=class_split["Training"],
        label="Validation",
    )

    axis.barh(
        display_labels,
        class_split["Test"],
        left=(
            class_split["Training"]
            + class_split["Validation"]
        ),
        label="Test",
    )

    axis.set_title(
        "Per-Class Distribution Across Train, Validation and Test Splits"
    )

    axis.set_xlabel(
        "Number of Images"
    )

    axis.set_ylabel(
        "PlantVillage Class"
    )

    axis.legend()

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "class_split_distribution.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print("Figures generated successfully.")
    print()


# MAIN PIPELINE

def main():

    print()
    print("=" * 70)
    print("PLANTVILLAGE DATA PREPARATION PIPELINE")
    print("=" * 70)
    print(f"Random seed: {SEED}")
    print()

    # Step 1
    df, class_distribution = audit_dataset()

    # Step 2
    analyse_duplicates(df)

    # Step 3
    train_df, val_df, test_df = (
        create_duplicate_aware_splits(df)
    )

    # Step 4
    verify_splits(
        df,
        train_df,
        val_df,
        test_df,
    )

    # Step 5
    create_visualizations(
        df,
        class_distribution,
        train_df,
        val_df,
        test_df,
    )

    print("=" * 70)
    print("FINAL DATA PREPARATION SUMMARY")
    print("=" * 70)

    print(f"Total images              : {len(df):,}")
    print(f"Classes                   : {df['class_name'].nunique()}")
    print(f"Unique SHA-256 images     : {df['sha256'].nunique():,}")

    duplicate_counts = (
    df.groupby("sha256")
    .size()
    )

    duplicate_groups = duplicate_counts[
    duplicate_counts > 1
    ]

    duplicate_files = duplicate_groups.sum()

    print(f"Exact duplicate groups    : {len(duplicate_groups)}")
    print(f"Files in duplicate groups : {duplicate_files}")

    print()
    print("FINAL DUPLICATE-AWARE SPLIT")
    print(f"Training                  : {len(train_df):,}")
    print(f"Validation                : {len(val_df):,}")
    print(f"Test                      : {len(test_df):,}")

    print()
    print("LEAKAGE VERIFICATION")
    print("Train <-> Validation exact duplicates : 0")
    print("Train <-> Test exact duplicates       : 0")
    print("Validation <-> Test exact duplicates  : 0")

    print()
    print(
    "All exact duplicate groups were kept within "
    "a single dataset split."
    )

    print()
    print(
        "PlantVillage data preparation completed successfully."
    )


# PROGRAM ENTRY POINT

if __name__ == "__main__":
    main()