import torch
import torch.nn as nn


# ============================================================
# E0 - IMPROVED CIFAR-10 BASELINE MODEL
# ============================================================

class BaselineModel(nn.Module):
    """
    E0 baseline model based on the Improved Cifar-10 architecture
    evaluated by Saleem et al. (2020) on PlantVillage.

    Architecture:
        - 3 convolutional stages
        - ReLU activations
        - Max Pool -> Max Pool -> Average Pool
        - 2 fully connected layers
        - Dropout between fully connected layers

    Input:
        224 x 224 RGB image

    Output:
        38 PlantVillage classes

    Model parameters:
        2.423 million

    Published reference:
        ~2.43 million parameters
        89.74% validation accuracy
    """

    def __init__(
        self,
        num_classes=38,
        dropout=0.65,
    ):
        super().__init__()

        # ====================================================
        # CONVOLUTIONAL FEATURE EXTRACTOR
        # ====================================================

        self.features = nn.Sequential(

            # ------------------------------------------------
            # Convolution Block 1
            # Input: 3 x 224 x 224
            # ------------------------------------------------

            nn.Conv2d(
                in_channels=3,
                out_channels=32,
                kernel_size=5,
                padding=2,
            ),

            nn.ReLU(inplace=True),

            nn.MaxPool2d(
                kernel_size=2,
                stride=2,
            ),

            # Output: 32 x 112 x 112


            # ------------------------------------------------
            # Convolution Block 2
            # ------------------------------------------------

            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=5,
                padding=2,
            ),

            nn.ReLU(inplace=True),

            nn.MaxPool2d(
                kernel_size=2,
                stride=2,
            ),

            # Output: 64 x 56 x 56


            # ------------------------------------------------
            # Convolution Block 3
            # ------------------------------------------------

            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                padding=1,
            ),

            nn.ReLU(inplace=True),

            nn.AvgPool2d(
                kernel_size=2,
                stride=2,
            ),

            # Output: 128 x 28 x 28
        )


        # ====================================================
        # ADAPTIVE POOLING
        # ====================================================

        self.adaptive_pool = nn.AdaptiveAvgPool2d(
            output_size=(4, 4)
        )


        # ====================================================
        # CLASSIFIER
        # ====================================================
        #
        # 128 x 4 x 4 = 2048 input features
        # ====================================================

        self.classifier = nn.Sequential(

            nn.Flatten(),

            # ------------------------------------------------
            # Fully Connected Layer 1
            # 2048 -> 1100
            # ------------------------------------------------

            nn.Linear(
                in_features=128 * 4 * 4,
                out_features=1100,
            ),

            nn.ReLU(inplace=True),

            nn.Dropout(
                p=dropout
            ),

            # ------------------------------------------------
            # Fully Connected Layer 2
            # 1100 -> 38 classes
            # ------------------------------------------------

            nn.Linear(
                in_features=1100,
                out_features=num_classes,
            ),
        )


        # Initialize model weights
        self._initialize_weights()


    # ========================================================
    # WEIGHT INITIALIZATION
    # ========================================================

    def _initialize_weights(self):

        for module in self.modules():

            if isinstance(module, nn.Conv2d):

                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )

                if module.bias is not None:
                    nn.init.zeros_(
                        module.bias
                    )

            elif isinstance(module, nn.Linear):

                nn.init.normal_(
                    module.weight,
                    mean=0.0,
                    std=0.01,
                )

                nn.init.zeros_(
                    module.bias
                )


    # ========================================================
    # FORWARD PASS
    # ========================================================

    def forward(self, x):

        # Extract image features
        x = self.features(x)

        # Reduce spatial feature-map dimensions
        x = self.adaptive_pool(x)

        # Produce 38 class logits
        x = self.classifier(x)

        return x


# ============================================================
# PARAMETER COUNTER
# ============================================================

def count_parameters(model):

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


# ============================================================
# MODEL TEST
# ============================================================

def test_model():

    print("=" * 70)
    print("E0 - BASELINE MODEL TEST")
    print("=" * 70)


    # --------------------------------------------------------
    # Select GPU if available
    # --------------------------------------------------------

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print()
    print(f"Device : {device}")

    if torch.cuda.is_available():

        print(
            f"GPU    : "
            f"{torch.cuda.get_device_name(0)}"
        )


    # --------------------------------------------------------
    # Create baseline model
    # --------------------------------------------------------

    model = BaselineModel(
        num_classes=38,
        dropout=0.65,
    )

    model = model.to(device)


    # --------------------------------------------------------
    # Parameter comparison
    # --------------------------------------------------------

    parameters = count_parameters(model)

    published_parameters = 2_430_000

    difference = abs(
        parameters
        - published_parameters
    )

    difference_percent = (
        difference
        / published_parameters
        * 100
    )


    print()
    print("=" * 70)
    print("MODEL ARCHITECTURE")
    print("=" * 70)

    print(model)


    print()
    print("=" * 70)
    print("PARAMETER COMPARISON")
    print("=" * 70)

    print(
        f"Our model parameters : "
        f"{parameters:,}"
    )

    print(
        f"Our model size       : "
        f"{parameters / 1_000_000:.3f} M"
    )

    print(
        "Published reference  : "
        "~2.43 M"
    )

    print(
        f"Difference           : "
        f"{difference:,}"
    )

    print(
        f"Difference percent   : "
        f"{difference_percent:.2f}%"
    )


    # --------------------------------------------------------
    # Forward-pass test
    #
    # Simulates two 224 x 224 RGB PlantVillage images.
    # --------------------------------------------------------

    dummy_input = torch.randn(
        2,
        3,
        224,
        224,
        device=device,
    )


    model.eval()

    with torch.no_grad():

        output = model(
            dummy_input
        )


    print()
    print("=" * 70)
    print("FORWARD PASS TEST")
    print("=" * 70)

    print(
        f"Input shape  : "
        f"{tuple(dummy_input.shape)}"
    )

    print(
        f"Output shape : "
        f"{tuple(output.shape)}"
    )


    expected_output_shape = (
        2,
        38,
    )

    assert (
        output.shape
        == expected_output_shape
    ), (
        f"Expected output shape "
        f"{expected_output_shape}, "
        f"but received "
        f"{tuple(output.shape)}"
    )


    print()
    print(
        "PASS: Baseline model accepts "
        "224x224 RGB images and produces "
        "38 class logits."
    )


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    test_model()