from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

from PIL import Image, ImageTk

import torch
from torchvision import transforms

from improved_model import ImprovedModel


# ============================================================
# FINAL E2 CROP DISEASE PREDICTION GUI
# ============================================================
#
# Final selected model:
#
# E2
#   Baseline CNN
#   + additional 128 -> 128 convolution
#   + Batch Normalization
#
# Final evaluation:
#
# Test Accuracy : 98.49%
# Macro-F1      : 97.84%
#
# This GUI allows the user to:
#
#   1. Browse for an image
#   2. Display the selected image
#   3. Run inference using E2
#   4. Display predicted class
#   5. Display confidence
#   6. Display top-3 predictions
#
# ============================================================


# ============================================================
# CONFIGURATION
# ============================================================

NUM_CLASSES = 38

IMAGE_SIZE = 224

TOP_K = 3


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parent
    .parent
)


CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "experiments"
    / "E2"
    / "best.pt"
)


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(

    "cuda"

    if torch.cuda.is_available()

    else "cpu"
)


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

TRANSFORM = transforms.Compose(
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
# FORMAT DATASET CLASS NAME
# ============================================================

def format_class_name(
    class_name,
):

    # Example:
    #
    # Tomato___Late_blight
    #
    # becomes:
    #
    # Tomato - Late blight

    class_name = class_name.replace(
        "___",
        " - "
    )


    class_name = class_name.replace(
        "_",
        " "
    )


    return class_name


# ============================================================
# LOAD E2 MODEL
# ============================================================

def load_model():

    if not CHECKPOINT_PATH.exists():

        raise FileNotFoundError(

            f"E2 checkpoint not found:\n"
            f"{CHECKPOINT_PATH}"
        )


    checkpoint = torch.load(

        CHECKPOINT_PATH,

        map_location=DEVICE,
    )


    # --------------------------------------------------------
    # Safety check
    # --------------------------------------------------------

    checkpoint_experiment = (
        checkpoint.get(
            "experiment"
        )
    )


    if (
        checkpoint_experiment is not None
        and
        checkpoint_experiment != "E2"
    ):

        raise RuntimeError(

            "Wrong checkpoint loaded.\n\n"

            f"Expected: E2\n"

            f"Found: "
            f"{checkpoint_experiment}"
        )


    # --------------------------------------------------------
    # Create final E2 architecture
    # --------------------------------------------------------

    model = ImprovedModel(

        num_classes=NUM_CLASSES,

        dropout=0.65,

        use_batchnorm=True,
    )


    # --------------------------------------------------------
    # Load trained weights
    # --------------------------------------------------------

    model.load_state_dict(

        checkpoint[
            "model_state_dict"
        ]
    )


    model = model.to(
        DEVICE
    )


    model.eval()


    # --------------------------------------------------------
    # Class mapping
    # --------------------------------------------------------

    class_to_index = checkpoint[
        "class_to_index"
    ]


    index_to_class = {

        index: class_name

        for (
            class_name,
            index,

        ) in class_to_index.items()
    }


    return (
        model,
        checkpoint,
        index_to_class,
    )


# ============================================================
# LOAD MODEL ONCE
# ============================================================

MODEL, CHECKPOINT, INDEX_TO_CLASS = (
    load_model()
)


# ============================================================
# PREDICTION
# ============================================================

def predict_image(
    image_path,
):

    # --------------------------------------------------------
    # Load image
    # --------------------------------------------------------

    with Image.open(
        image_path
    ) as image:

        image = image.convert(
            "RGB"
        )


        image_tensor = TRANSFORM(
            image
        )


    # --------------------------------------------------------
    # Add batch dimension
    #
    # [3,224,224]
    #
    # ->
    #
    # [1,3,224,224]
    # --------------------------------------------------------

    image_tensor = (

        image_tensor

        .unsqueeze(0)

        .to(DEVICE)
    )


    # --------------------------------------------------------
    # Forward pass
    # --------------------------------------------------------

    with torch.inference_mode():

        output = MODEL(
            image_tensor
        )


        # Model produces logits.
        #
        # Softmax converts logits into probabilities.

        probabilities = torch.softmax(

            output,

            dim=1,
        )


    # --------------------------------------------------------
    # Top-3 predictions
    # --------------------------------------------------------

    top_probabilities, top_indices = (
        torch.topk(

            probabilities,

            k=TOP_K,

            dim=1,
        )
    )


    top_probabilities = (

        top_probabilities[0]

        .cpu()

        .float()

        .numpy()
    )


    top_indices = (

        top_indices[0]

        .cpu()

        .numpy()
    )


    results = []


    for (
        rank,
        (
            probability,
            class_index,
        ),

    ) in enumerate(

        zip(
            top_probabilities,
            top_indices,
        ),

        start=1,
    ):

        class_name = (
            INDEX_TO_CLASS[
                int(class_index)
            ]
        )


        results.append(
            {

                "rank":
                    rank,

                "class_name":
                    class_name,

                "display_name":
                    format_class_name(
                        class_name
                    ),

                "confidence":
                    float(
                        probability
                    ),
            }
        )


    return results


# ============================================================
# GUI
# ============================================================

class CropDiseaseGUI:

    def __init__(
        self,
        root,
    ):

        self.root = root


        # ----------------------------------------------------
        # Window
        # ----------------------------------------------------

        self.root.title(
            "Crop Disease Detection"
        )


        self.root.geometry(
            "800x720"
        )


        self.root.minsize(
            700,
            650
        )


        # ----------------------------------------------------
        # Title
        # ----------------------------------------------------

        self.title_label = tk.Label(

            root,

            text=(
                "Crop Disease Detection"
            ),

            font=(
                "Arial",
                22,
                "bold",
            ),
        )


        self.title_label.pack(
            pady=15
        )


        # ----------------------------------------------------
        # Model information
        # ----------------------------------------------------

        self.model_label = tk.Label(

            root,

            text=(
                "Final Model: E2 | "
                "38 PlantVillage Classes"
            ),

            font=(
                "Arial",
                10,
            ),
        )


        self.model_label.pack(
            pady=2
        )


        self.device_label = tk.Label(

            root,

            text=(
                f"Device: {DEVICE}"
            ),

            font=(
                "Arial",
                9,
            ),
        )


        self.device_label.pack(
            pady=2
        )


        # ----------------------------------------------------
        # Select image button
        # ----------------------------------------------------

        self.select_button = tk.Button(

            root,

            text=(
                "Select Leaf Image"
            ),

            command=(
                self.select_image
            ),

            font=(
                "Arial",
                13,
                "bold",
            ),

            width=20,

            height=2,
        )


        self.select_button.pack(
            pady=15
        )


        # ----------------------------------------------------
        # Selected filename
        # ----------------------------------------------------

        self.filename_label = tk.Label(

            root,

            text=(
                "No image selected"
            ),

            font=(
                "Arial",
                9,
            ),

            wraplength=700,
        )


        self.filename_label.pack(
            pady=5
        )


        # ----------------------------------------------------
        # Image display
        # ----------------------------------------------------

        self.image_label = tk.Label(
            root
        )


        self.image_label.pack(
            pady=10
        )


        # ----------------------------------------------------
        # Prediction heading
        # ----------------------------------------------------

        self.prediction_title = tk.Label(

            root,

            text="Prediction",

            font=(
                "Arial",
                14,
                "bold",
            ),
        )


        self.prediction_title.pack(
            pady=5
        )


        # ----------------------------------------------------
        # Main prediction
        # ----------------------------------------------------

        self.prediction_label = tk.Label(

            root,

            text=(
                "Select an image to run prediction"
            ),

            font=(
                "Arial",
                15,
                "bold",
            ),

            wraplength=700,
        )


        self.prediction_label.pack(
            pady=5
        )


        # ----------------------------------------------------
        # Confidence
        # ----------------------------------------------------

        self.confidence_label = tk.Label(

            root,

            text="",

            font=(
                "Arial",
                13,
            ),
        )


        self.confidence_label.pack(
            pady=3
        )


        # ----------------------------------------------------
        # Top predictions heading
        # ----------------------------------------------------

        self.top_predictions_title = (
            tk.Label(

                root,

                text=(
                    "Top 3 Predictions"
                ),

                font=(
                    "Arial",
                    12,
                    "bold",
                ),
            )
        )


        self.top_predictions_title.pack(
            pady=(15, 5)
        )


        # ----------------------------------------------------
        # Top predictions
        # ----------------------------------------------------

        self.top_predictions_label = (
            tk.Label(

                root,

                text="",

                font=(
                    "Arial",
                    11,
                ),

                justify="left",

                wraplength=700,
            )
        )


        self.top_predictions_label.pack(
            pady=5
        )


    # ========================================================
    # SELECT IMAGE
    # ========================================================

    def select_image(
        self,
    ):

        # ----------------------------------------------------
        # Open Windows file browser
        # ----------------------------------------------------

        file_path = filedialog.askopenfilename(

            title=(
                "Select a Leaf Image"
            ),

            filetypes=[
                (
                    "Image Files",
                    "*.jpg *.jpeg *.png *.bmp *.webp"
                ),

                (
                    "JPEG Images",
                    "*.jpg *.jpeg"
                ),

                (
                    "PNG Images",
                    "*.png"
                ),

                (
                    "All Files",
                    "*.*"
                ),
            ],
        )


        # User cancelled selection.

        if not file_path:

            return


        try:

            # ------------------------------------------------
            # Display selected image
            # ------------------------------------------------

            self.display_image(
                file_path
            )


            # ------------------------------------------------
            # Run E2 prediction
            # ------------------------------------------------

            results = predict_image(
                file_path
            )


            # ------------------------------------------------
            # Display results
            # ------------------------------------------------

            self.display_prediction(
                results
            )


            self.filename_label.config(

                text=(
                    f"Selected image: "
                    f"{file_path}"
                )
            )


        except Exception as error:

            messagebox.showerror(

                "Prediction Error",

                str(error),
            )


    # ========================================================
    # DISPLAY IMAGE
    # ========================================================

    def display_image(
        self,
        image_path,
    ):

        with Image.open(
            image_path
        ) as image:

            image = image.convert(
                "RGB"
            )


            # -----------------------------------------------
            # Resize only for GUI display.
            #
            # This does NOT affect model preprocessing.
            # -----------------------------------------------

            display_image = image.copy()


        display_image.thumbnail(
            (
                300,
                300,
            )
        )


        photo = ImageTk.PhotoImage(
            display_image
        )


        self.image_label.config(
            image=photo
        )


        # Keep reference so Tkinter does not delete image.

        self.image_label.image = (
            photo
        )


    # ========================================================
    # DISPLAY PREDICTION
    # ========================================================

    def display_prediction(
        self,
        results,
    ):

        best_result = (
            results[0]
        )


        # ----------------------------------------------------
        # Main prediction
        # ----------------------------------------------------

        self.prediction_label.config(

            text=(
                best_result[
                    "display_name"
                ]
            )
        )


        # ----------------------------------------------------
        # Confidence
        # ----------------------------------------------------

        self.confidence_label.config(

            text=(

                f"Confidence: "

                f"{best_result['confidence'] * 100:.2f}%"
            )
        )


        # ----------------------------------------------------
        # Top-3 predictions
        # ----------------------------------------------------

        prediction_lines = []


        for result in results:

            prediction_lines.append(

                f"{result['rank']}. "

                f"{result['display_name']}"

                f"    "

                f"{result['confidence'] * 100:.2f}%"
            )


        self.top_predictions_label.config(

            text="\n".join(
                prediction_lines
            )
        )


# ============================================================
# START GUI
# ============================================================

def main():

    root = tk.Tk()


    app = CropDiseaseGUI(
        root
    )


    root.mainloop()


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()