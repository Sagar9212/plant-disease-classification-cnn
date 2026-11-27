import torch
import torch.nn as nn


# ============================================================
# IMPROVED CNN MODEL
# ============================================================
#
# E1:
#   E0 + one additional 128 -> 128 convolutional layer
#
# E2:
#   E1 + Batch Normalization
#
# E3:
#   Same architecture as E2.
#   Data augmentation is introduced in train.py only.
#
# E4:
#   Same architecture as E2.
#   Class-weighted CrossEntropyLoss is introduced
#   in train.py only.
#
# Therefore:
#
# E1:
#   use_batchnorm = False
#
# E2 / E3 / E4:
#   use_batchnorm = True
#
# ============================================================


class ImprovedModel(nn.Module):

    def __init__(
        self,
        num_classes=38,
        dropout=0.65,
        use_batchnorm=False,
    ):
        super().__init__()

        self.use_batchnorm = use_batchnorm


        # ====================================================
        # CONVOLUTION BLOCK 1
        #
        # Input:
        # 3 x 224 x 224
        #
        # Output after MaxPool:
        # 32 x 112 x 112
        # ====================================================

        block1 = [

            nn.Conv2d(
                in_channels=3,
                out_channels=32,
                kernel_size=5,
                padding=2,
            )
        ]


        if use_batchnorm:

            block1.append(
                nn.BatchNorm2d(32)
            )


        block1.extend(
            [

                nn.ReLU(
                    inplace=True
                ),

                nn.MaxPool2d(
                    kernel_size=2,
                    stride=2,
                ),
            ]
        )


        # ====================================================
        # CONVOLUTION BLOCK 2
        #
        # Input:
        # 32 x 112 x 112
        #
        # Output after MaxPool:
        # 64 x 56 x 56
        # ====================================================

        block2 = [

            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=5,
                padding=2,
            )
        ]


        if use_batchnorm:

            block2.append(
                nn.BatchNorm2d(64)
            )


        block2.extend(
            [

                nn.ReLU(
                    inplace=True
                ),

                nn.MaxPool2d(
                    kernel_size=2,
                    stride=2,
                ),
            ]
        )


        # ====================================================
        # CONVOLUTION BLOCK 3
        #
        # 64 -> 128 feature maps
        # ====================================================

        block3 = [

            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                padding=1,
            )
        ]


        if use_batchnorm:

            block3.append(
                nn.BatchNorm2d(128)
            )


        block3.append(

            nn.ReLU(
                inplace=True
            )
        )


        # ====================================================
        # CONVOLUTION BLOCK 4
        #
        # Added as the E1 architectural improvement.
        #
        # 128 -> 128
        #
        # Keeping the output at 128 channels increases
        # convolutional depth without doubling the size
        # of the fully connected classifier.
        # ====================================================

        block4 = [

            nn.Conv2d(
                in_channels=128,
                out_channels=128,
                kernel_size=3,
                padding=1,
            )
        ]


        if use_batchnorm:

            block4.append(
                nn.BatchNorm2d(128)
            )


        block4.extend(
            [

                nn.ReLU(
                    inplace=True
                ),

                nn.AvgPool2d(
                    kernel_size=2,
                    stride=2,
                ),
            ]
        )


        # ====================================================
        # FEATURE EXTRACTOR
        # ====================================================

        self.features = nn.Sequential(

            *block1,

            *block2,

            *block3,

            *block4,
        )


        # ====================================================
        # ADAPTIVE POOLING
        #
        # Produces:
        #
        # 128 x 4 x 4
        #
        # regardless of the previous spatial dimensions.
        # ====================================================

        self.adaptive_pool = nn.AdaptiveAvgPool2d(
            output_size=(4, 4)
        )


        # ====================================================
        # CLASSIFIER
        #
        # 128 x 4 x 4 = 2048 features
        #
        # 2048 -> 1100 -> 38
        #
        # Dropout remains 0.65 for controlled comparison
        # with the baseline.
        # ====================================================

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(
                in_features=128 * 4 * 4,
                out_features=1100,
            ),

            nn.ReLU(
                inplace=True
            ),

            nn.Dropout(
                p=dropout
            ),

            nn.Linear(
                in_features=1100,
                out_features=num_classes,
            ),
        )


        self._initialize_weights()


    # ========================================================
    # WEIGHT INITIALIZATION
    # ========================================================

    def _initialize_weights(self):

        for module in self.modules():


            # ------------------------------------------------
            # Convolutional layers
            # ------------------------------------------------

            if isinstance(
                module,
                nn.Conv2d,
            ):

                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )


                if module.bias is not None:

                    nn.init.zeros_(
                        module.bias
                    )


            # ------------------------------------------------
            # Batch Normalization
            # ------------------------------------------------

            elif isinstance(
                module,
                nn.BatchNorm2d,
            ):

                nn.init.ones_(
                    module.weight
                )

                nn.init.zeros_(
                    module.bias
                )


            # ------------------------------------------------
            # Fully connected layers
            # ------------------------------------------------

            elif isinstance(
                module,
                nn.Linear,
            ):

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

    def forward(
        self,
        x,
    ):

        x = self.features(
            x
        )

        x = self.adaptive_pool(
            x
        )

        x = self.classifier(
            x
        )

        return x


# ============================================================
# PARAMETER COUNTER
# ============================================================

def count_parameters(
    model,
):

    return sum(

        parameter.numel()

        for parameter
        in model.parameters()

        if parameter.requires_grad
    )


# ============================================================
# ARCHITECTURE TEST
# ============================================================

def test_model():

    print("=" * 70)

    print(
        "IMPROVED MODEL ARCHITECTURE TEST"
    )

    print("=" * 70)


    device = torch.device(

        "cuda"

        if torch.cuda.is_available()

        else "cpu"
    )


    print()

    print(
        f"Device : {device}"
    )


    if torch.cuda.is_available():

        print(
            f"GPU    : "
            f"{torch.cuda.get_device_name(0)}"
        )


    # ========================================================
    # E1
    #
    # Additional convolution.
    # BatchNorm disabled.
    # ========================================================

    e1_model = ImprovedModel(

        num_classes=38,

        dropout=0.65,

        use_batchnorm=False,

    ).to(device)


    # ========================================================
    # E2 / E3 / E4
    #
    # All three use the exact same CNN architecture.
    #
    # E2:
    #   BatchNorm
    #
    # E3:
    #   E2 architecture + augmentation in train.py
    #
    # E4:
    #   E2 architecture + weighted loss in train.py
    # ========================================================

    e2_e3_e4_model = ImprovedModel(

        num_classes=38,

        dropout=0.65,

        use_batchnorm=True,

    ).to(device)


    e1_parameters = count_parameters(
        e1_model
    )


    e2_e3_e4_parameters = count_parameters(
        e2_e3_e4_model
    )


    # ========================================================
    # PARAMETER COMPARISON
    # ========================================================

    print()

    print("=" * 70)

    print(
        "PARAMETER COMPARISON"
    )

    print("=" * 70)


    print(
        f"E1 parameters       : "
        f"{e1_parameters:,}"
    )


    print(
        f"E2/E3/E4 parameters : "
        f"{e2_e3_e4_parameters:,}"
    )


    print(
        f"BN parameters       : "
        f"{e2_e3_e4_parameters - e1_parameters:,}"
    )


    print(
        f"Increase            : "
        f"{((e2_e3_e4_parameters - e1_parameters) / e1_parameters) * 100:.4f}%"
    )


    # ========================================================
    # FORWARD PASS TEST
    # ========================================================

    dummy_input = torch.randn(

        2,

        3,

        224,

        224,

        device=device,
    )


    e2_e3_e4_model.eval()


    with torch.no_grad():

        output = e2_e3_e4_model(
            dummy_input
        )


    print()

    print("=" * 70)

    print(
        "E2/E3/E4 FORWARD PASS"
    )

    print("=" * 70)


    print(
        f"Input shape  : "
        f"{tuple(dummy_input.shape)}"
    )


    print(
        f"Output shape : "
        f"{tuple(output.shape)}"
    )


    assert output.shape == (
        2,
        38,
    )


    print()

    print(
        "PASS: E2/E3/E4 architecture accepts "
        "224x224 RGB images and produces "
        "38 class logits."
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    test_model()