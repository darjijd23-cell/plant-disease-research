import os
import re
import json
import time
import random
import argparse
import base64
import io
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from pandas.errors import EmptyDataError

from PIL import Image
from dotenv import load_dotenv

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# ============================================================
# CONFIGURATION
# ============================================================

DEFAULT_MODEL = "gpt-5.6-terra"
API_KEY_ENV_VAR = "OPENAI_API_KEY"
RESULT_FILE_PREFIX = "openai"
DEFAULT_DATASET_PATH = os.getenv("PLANTVILLAGE_DATASET", "data/PlantVillage/raw/color")

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}

HEALTHY_CLASS = "Grape___healthy"
UNKNOWN_CLASS = "Unknown"
TARGET_CLASS = "Grape___Esca"
BINARY_MODE = "binary-esca"
APPLE_HEALTHY_CLASS = "Apple___healthy"
APPLE_TARGET_CLASS = "Apple___Cedar_apple_rust"
APPLE_BINARY_MODE = "binary-apple-rust"

CLASS_METADATA = {
    "Grape___Black_rot": {
        "disease": "Black rot",
        "directory_names": [
            "Grape___Black_rot"
        ],
        "aliases": [
            "black rot",
            "black dot",
            "guignardia bidwellii"
        ]
    },
    "Grape___Esca": {
        "disease": "Esca",
        "directory_names": [
            "Grape___Esca",
            "Grape___Esca_(Black_Measles)"
        ],
        "aliases": [
            "esca",
            "black measles",
            "grape esca",
            "grapevine esca",
            "esca disease",
            "grapevine trunk disease",
            "grape trunk disease"
        ]
    },
    "Grape___Leaf_blight": {
        "disease": "Leaf blight",
        "directory_names": [
            "Grape___Leaf_blight",
            "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)"
        ],
        "aliases": [
            "leaf blight",
            "isariopsis leaf spot",
            "isariopsis",
            "leaf spot"
        ]
    },
    HEALTHY_CLASS: {
        "disease": "Healthy",
        "directory_names": [
            "Grape___healthy"
        ],
        "aliases": [
            "healthy",
            "no disease",
            "no visible disease",
            "no disease detected",
            "disease free",
            "disease-free",
            "normal leaf",
            "appears healthy",
            "none"
        ]
    }
}

APPLE_CLASS_METADATA = {
    "Apple___Apple_scab": {
        "disease": "Apple scab",
        "directory_names": [
            "Apple___Apple_scab"
        ],
        "aliases": [
            "apple scab",
            "scab",
            "venturia inaequalis"
        ]
    },
    "Apple___Black_rot": {
        "disease": "Black rot",
        "directory_names": [
            "Apple___Black_rot"
        ],
        "aliases": [
            "black rot",
            "frogeye leaf spot",
            "botryosphaeria obtusa"
        ]
    },
    APPLE_TARGET_CLASS: {
        "disease": "Cedar apple rust",
        "directory_names": [
            "Apple___Cedar_apple_rust"
        ],
        "aliases": [
            "cedar apple rust",
            "cedar-apple rust",
            "rust",
            "gymnosporangium juniperi-virginianae"
        ]
    },
    APPLE_HEALTHY_CLASS: {
        "disease": "Healthy",
        "directory_names": [
            "Apple___healthy"
        ],
        "aliases": [
            "healthy",
            "no disease",
            "no visible disease",
            "no disease detected",
            "disease free",
            "disease-free",
            "normal leaf",
            "appears healthy",
            "none"
        ]
    }
}

EXPERIMENT_CLASSES = list(CLASS_METADATA.keys())
DISEASE_CLASSES = [
    class_name
    for class_name in EXPERIMENT_CLASSES
    if class_name != HEALTHY_CLASS
]

DEFAULT_CLASS_COUNT = 100
DEFAULT_SEED = 42
DEFAULT_MIN_CONFIDENCE = 0.70

MAX_RETRIES = 5
RETRY_BASE_SECONDS = 3
DEFAULT_REQUEST_DELAY_SECONDS = 15

RESULT_COLUMNS = [
    "experiment_id",
    "image_path",
    "actual_class",
    "actual_disease",
    "plant_prediction",
    "disease_prediction",
    "health_status",
    "predicted_class",
    "is_target_disease",
    "is_esca",
    "alternative_disease",
    "confidence",
    "reason",
    "disease_checks",
    "parse_error",
    "raw_response"
]


class QuotaLimitError(RuntimeError):
    """
    Raised when OpenAI reports that a quota limit has been reached.
    """


class TransientServiceError(RuntimeError):
    """
    Raised when OpenAI is temporarily unavailable after retries.
    """


def is_transient_service_error(error_text):
    """
    Detect temporary OpenAI service/capacity errors.
    """

    error_text = str(error_text).lower()

    transient_terms = [
        "503",
        "temporarily unavailable",
        "service unavailable",
        "server error",
        "internal server error",
        "timeout",
        "timed out",
        "rate limit"
    ]

    return any(
        term in error_text
        for term in transient_terms
    )


def extract_retry_delay_seconds(error_text):
    """
    Read retry timing from API error text when it is available.
    """

    retry_delay_match = re.search(
        r"retryDelay['\"]?\s*:\s*['\"]?(\d+(?:\.\d+)?)s",
        error_text
    )

    if retry_delay_match:
        return float(retry_delay_match.group(1))

    retry_in_match = re.search(
        r"retry in (\d+(?:\.\d+)?)\s*(ms|s)",
        error_text,
        re.IGNORECASE
    )

    if not retry_in_match:
        return None

    value = float(retry_in_match.group(1))
    unit = retry_in_match.group(2).lower()

    if unit == "ms":
        return value / 1000

    return value


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def create_openai_client():
    """
    Create the OpenAI client only when an API call is needed.

    This keeps --help and --inspect usable even before the API key is set.
    """

    load_dotenv()

    api_key = os.getenv(API_KEY_ENV_VAR)

    if not api_key:
        raise RuntimeError(
            f"{API_KEY_ENV_VAR} was not found.\n"
            "Create a .env file in this folder containing:\n"
            f"{API_KEY_ENV_VAR}=your_openai_api_key"
        )

    try:
        from openai import OpenAI
    except ImportError as error:
        raise RuntimeError(
            "The OpenAI Python package is not installed.\n"
            "Install it with:\n"
            "python -m pip install openai"
        ) from error

    return OpenAI(api_key=api_key)

def normalize_text(text):
    """
    Normalize text for easier comparison.
    """

    if text is None:
        return ""

    text = str(text).lower().strip()

    text = text.replace("_", " ")
    text = text.replace("-", " ")

    text = re.sub(r"\s+", " ", text)

    return text


def has_text(value):
    """
    Return True only for non-empty, non-NaN text-like values.
    """

    if value is None:
        return False

    if pd.isna(value):
        return False

    return bool(str(value).strip())


def parse_confidence(confidence):
    """
    Convert model confidence to a float when possible.
    """

    if confidence is None:
        return None

    try:
        value = float(confidence)
    except (TypeError, ValueError):
        return None

    return max(0.0, min(1.0, value))


def canonicalize_prediction(
    plant,
    disease,
    health_status,
    confidence=None,
    min_confidence=DEFAULT_MIN_CONFIDENCE
):
    """
    Convert the model's free-form answer into one of the
    experiment's canonical classes.

    IMPORTANT:
    This function does NOT receive the ground-truth label.
    Therefore the model prediction cannot be influenced
    by the actual answer.
    """

    plant_text = normalize_text(plant)
    disease_text = normalize_text(disease)
    health_text = normalize_text(health_status)

    combined = " ".join([
        plant_text,
        disease_text,
        health_text
    ])

    confidence_value = parse_confidence(confidence)

    if confidence_value is not None and confidence_value < min_confidence:
        return UNKNOWN_CLASS

    if plant_text and (
        "grape" not in plant_text
        and "grapevine" not in plant_text
    ):
        return UNKNOWN_CLASS

    # --------------------------------------------------------
    # Healthy detection
    # --------------------------------------------------------

    healthy_terms = CLASS_METADATA[HEALTHY_CLASS]["aliases"]

    if any(term in combined for term in healthy_terms):

        return HEALTHY_CLASS

    # --------------------------------------------------------
    # Disease detection
    # --------------------------------------------------------

    for class_name in DISEASE_CLASSES:
        aliases = CLASS_METADATA[class_name]["aliases"]

        if any(term in combined for term in aliases):
            return class_name

    # --------------------------------------------------------
    # Unknown prediction
    # --------------------------------------------------------

    return UNKNOWN_CLASS


def find_class_directories(dataset_path):
    """
    Find directories matching the PlantVillage class names.
    """

    dataset_path = Path(dataset_path)

    class_directories = {
        class_name: []
        for class_name in EXPERIMENT_CLASSES
    }

    for path in dataset_path.rglob("*"):

        if not path.is_dir():
            continue

        folder_name = path.name.strip()

        for class_name, metadata in CLASS_METADATA.items():
            if folder_name in metadata["directory_names"]:
                class_directories[class_name].append(path)

    return class_directories


def collect_images_from_directory(directory):
    """
    Collect all image files recursively from a directory.
    """

    images = []

    for path in directory.rglob("*"):

        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            images.append(path)

    return images


def find_images_for_class(dataset_path, class_name, metadata_map=None):
    """
    Find images belonging to a PlantVillage class.
    """

    dataset_path = Path(dataset_path)
    metadata_map = metadata_map or CLASS_METADATA

    directory_names = metadata_map[class_name]["directory_names"]

    matching_directories = []

    for path in dataset_path.rglob("*"):

        if path.is_dir() and path.name in directory_names:
            matching_directories.append(path)

    if not matching_directories:
        return []

    images = []

    for directory in matching_directories:
        images.extend(
            collect_images_from_directory(directory)
        )

    return sorted(set(images))


def create_manifest(
    dataset_path,
    output_dir,
    class_count=DEFAULT_CLASS_COUNT,
    seed=42
):
    """
    Select a fixed set of images and create manifest.csv.

    The manifest is extremely important because all models
    should later use exactly the same images.
    """

    random.seed(seed)

    print("\nSearching for PlantVillage classes...")

    records = []
    experiment_id = 1

    for class_name in EXPERIMENT_CLASSES:

        class_images = find_images_for_class(
            dataset_path,
            class_name
        )

        print(
            f"Found {len(class_images)} images for {class_name}"
        )

        if len(class_images) < class_count:
            raise RuntimeError(
                f"Not enough {class_name} images. "
                f"Requested {class_count}, found {len(class_images)}."
            )

        selected_images = random.sample(
            class_images,
            class_count
        )

        for image_path in selected_images:

            records.append({
                "experiment_id": experiment_id,
                "image_path": str(image_path.resolve()),
                "plant": "Grape",
                "actual_class": class_name,
                "actual_disease": CLASS_METADATA[class_name]["disease"]
            })

            experiment_id += 1

    # Shuffle final order
    random.shuffle(records)

    # Re-number after shuffle
    for i, record in enumerate(records, start=1):
        record["experiment_id"] = i

    manifest = pd.DataFrame(records)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = output_dir / "manifest.csv"

    manifest.to_csv(
        manifest_path,
        index=False
    )

    print("\nManifest created:")
    print(manifest_path)

    print("\nClass distribution:")
    print(
        manifest["actual_class"].value_counts()
    )

    return manifest


def create_binary_esca_manifest(
    dataset_path,
    output_dir,
    positive_count=DEFAULT_CLASS_COUNT,
    negative_count=None,
    seed=DEFAULT_SEED
):
    """Create an Esca-positive manifest with mixed, traceable negatives."""

    random.seed(seed)
    negative_count = negative_count or positive_count
    negative_classes = [
        class_name
        for class_name in EXPERIMENT_CLASSES
        if class_name != TARGET_CLASS
    ]

    class_targets = {TARGET_CLASS: positive_count}
    base_count, remainder = divmod(negative_count, len(negative_classes))

    for index, class_name in enumerate(negative_classes):
        class_targets[class_name] = base_count + (index < remainder)

    records = []

    for class_name, sample_count in class_targets.items():
        class_images = find_images_for_class(dataset_path, class_name)

        print(f"Found {len(class_images)} images for {class_name}")

        if len(class_images) < sample_count:
            raise RuntimeError(
                f"Not enough {class_name} images. "
                f"Requested {sample_count}, found {len(class_images)}."
            )

        for image_path in random.sample(class_images, sample_count):
            records.append({
                "image_path": str(image_path.resolve()),
                "plant": "Grape",
                "actual_class": class_name,
                "actual_disease": CLASS_METADATA[class_name]["disease"],
                "actual_binary": "Esca" if class_name == TARGET_CLASS else "Not Esca",
                "negative_source": (
                    "" if class_name == TARGET_CLASS
                    else CLASS_METADATA[class_name]["disease"]
                )
            })

    random.shuffle(records)

    for experiment_id, record in enumerate(records, start=1):
        record["experiment_id"] = experiment_id

    manifest = pd.DataFrame(records)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "binary_esca_manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    print(f"\nBinary Esca manifest created:\n{manifest_path}")
    print(manifest["actual_binary"].value_counts())
    print("\nNegative-source distribution:")
    print(manifest["negative_source"].replace("", pd.NA).value_counts())

    return manifest


def create_binary_apple_rust_manifest(
    dataset_path,
    output_dir,
    positive_count=DEFAULT_CLASS_COUNT,
    negative_count=None,
    seed=DEFAULT_SEED
):
    """Create a Cedar-apple-rust-positive manifest against healthy apple leaves."""

    random.seed(seed)
    negative_count = negative_count or positive_count

    class_targets = {
        APPLE_TARGET_CLASS: positive_count,
        APPLE_HEALTHY_CLASS: negative_count
    }

    records = []

    for class_name, sample_count in class_targets.items():
        class_images = find_images_for_class(
            dataset_path,
            class_name,
            metadata_map=APPLE_CLASS_METADATA
        )

        print(f"Found {len(class_images)} images for {class_name}")

        if len(class_images) < sample_count:
            raise RuntimeError(
                f"Not enough {class_name} images. "
                f"Requested {sample_count}, found {len(class_images)}."
            )

        for image_path in random.sample(class_images, sample_count):
            records.append({
                "image_path": str(image_path.resolve()),
                "plant": "Apple",
                "actual_class": class_name,
                "actual_disease": APPLE_CLASS_METADATA[class_name]["disease"],
                "actual_binary": (
                    "Cedar apple rust"
                    if class_name == APPLE_TARGET_CLASS
                    else "Healthy"
                ),
                "negative_source": (
                    "" if class_name == APPLE_TARGET_CLASS else "Healthy"
                )
            })

    random.shuffle(records)

    for experiment_id, record in enumerate(records, start=1):
        record["experiment_id"] = experiment_id

    manifest = pd.DataFrame(records)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "binary_apple_rust_manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    print(f"\nBinary Cedar apple rust manifest created:\n{manifest_path}")
    print(manifest["actual_binary"].value_counts())

    return manifest


def load_existing_manifest(output_dir):
    """
    Load an existing manifest so the same images can be
    reused for additional models.
    """

    manifest_path = Path(output_dir) / "manifest.csv"

    if not manifest_path.exists():
        return None

    return pd.read_csv(manifest_path)


def load_binary_esca_manifest(output_dir):
    """Load the dedicated binary manifest without reusing an old multi-class one."""

    manifest_path = Path(output_dir) / "binary_esca_manifest.csv"

    if not manifest_path.exists():
        return None

    return pd.read_csv(manifest_path)


def load_binary_apple_rust_manifest(output_dir):
    """Load the dedicated Apple Cedar rust binary manifest."""

    manifest_path = Path(output_dir) / "binary_apple_rust_manifest.csv"

    if not manifest_path.exists():
        return None

    return pd.read_csv(manifest_path)


# ============================================================
# PROMPTS
# ============================================================

def build_open_world_prompt():
    """
    Open-world prompt.

    IMPORTANT:
    No possible disease classes are provided.
    """

    return """
You are evaluating a plant disease identification system.

Analyze the provided leaf image.

Identify:

1. The plant species or crop.
2. Whether the leaf appears healthy or diseased.
3. If diseased, identify the most likely disease.
4. Give your confidence from 0 to 1.

This is an OPEN-WORLD classification task.

Do NOT assume that the disease must belong to a predefined list.
Do NOT use information about the dataset or filename.
Do NOT ask for additional information.

Return ONLY valid JSON in this exact format:

{
  "plant": "string",
  "disease": "string",
  "health_status": "healthy or diseased",
  "predicted_class": "one of: Grape___Black_rot, Grape___Esca, Grape___Leaf_blight, Grape___healthy, Unknown",
  "confidence": 0.0,
  "reason": "brief visual reason, 20 words or fewer"
}

If the leaf appears healthy, use:
"disease": "None"
and:
"predicted_class": "Grape___healthy"

If you cannot determine the disease, use:
"disease": "Unknown"
and:
"predicted_class": "Unknown"

Only predict a disease when there are clear visual symptoms. If disease
evidence is weak, ambiguous, hidden, or could be normal leaf variation,
return Unknown instead of guessing.
"""


def build_closed_world_prompt():
    """
    Closed-world prompt.

    The model is explicitly told the possible classes.
    """

    return """
You are evaluating a plant disease identification system.

Analyze the provided grape leaf image.

This is a CLOSED-WORLD classification task.

You MUST classify the image into exactly ONE of these classes:

1. Grape___Black_rot
2. Grape___Esca
3. Grape___Leaf_blight
4. Grape___healthy
5. Unknown

Definitions:

- Grape___Black_rot = grape/grapevine leaf affected by black rot.
- Grape___Esca = grape/grapevine leaf affected by Esca / black measles.
- Grape___Leaf_blight = grape/grapevine leaf affected by leaf blight / Isariopsis leaf spot.
- Grape___healthy = healthy grape leaf without visible disease.
- Unknown = symptoms are unclear, image quality is insufficient, or the leaf does not confidently match one of the listed classes.

Use Unknown instead of guessing when disease evidence is weak. This task
prioritizes a low false-positive rate over forcing every image into a
disease class.

Return ONLY valid JSON in this exact format:

{
  "plant": "Grape",
  "disease": "Black rot, Esca, Leaf blight, None, or Unknown",
  "health_status": "healthy or diseased",
  "predicted_class": "Grape___Black_rot, Grape___Esca, Grape___Leaf_blight, Grape___healthy, or Unknown",
  "confidence": 0.0,
  "reason": "brief visual reason, 20 words or fewer"
}
"""


def build_one_vs_rest_prompt():
    """
    Ask for three independent disease-vs-rest decisions.

    The checks are deliberately not mutually exclusive. This avoids making a
    possible Esca case compete with the other disease labels before the model
    has examined its characteristic pattern.
    """

    return """
You are evaluating a grape leaf disease detection system.

Analyze the provided image as THREE INDEPENDENT disease-vs-everything-else
checks. Do not force exactly one disease label: more than one check may be
present, and uncertain is allowed for every check.

For every check, use one of: present, absent, or uncertain.

Esca / black measles visual profile:
- Look for the classic tiger-stripe pattern: irregular yellow or pale-green
  interveinal bands that progress to reddish-brown or dark necrotic bands.
- The damage is often patchy and follows the spaces between veins, while
  portions of the veins or surrounding tissue can remain green.
- Advanced leaves may show broad, irregular zones of yellowing and browning,
  not just isolated round spots.
- Do NOT call Esca present from one small brown spot, edge damage, glare,
  senescence, or generic yellowing alone. If the striped/interveinal pattern
  is not visible, use absent or uncertain.

Leaf blight / Isariopsis leaf spot visual profile:
- Look for many irregular or angular dark brown to black lesions, often with
  yellowing, merging lesions, and tissue death near veins or margins.
- Do not treat a few round, well-defined spots as sufficient evidence.

Black rot visual profile:
- Look for relatively round tan, brown, or purplish lesions with darker
  borders, sometimes with tiny black fruiting dots inside older lesions.
- The dataset label is Black rot. Treat "black dot" as an informal synonym
  only for this check, not as a separate disease class.

Do not use the dataset name, filename, or ground-truth label. Reject weak,
ambiguous, blurred, or non-grape evidence with uncertain rather than guessing.

Return ONLY valid JSON in exactly this format:

{
  "plant": "Grape or Unknown",
  "checks": {
    "esca": {
      "decision": "present, absent, or uncertain",
      "confidence": 0.0,
      "reason": "brief visual evidence, 25 words or fewer"
    },
    "leaf_blight": {
      "decision": "present, absent, or uncertain",
      "confidence": 0.0,
      "reason": "brief visual evidence, 25 words or fewer"
    },
    "black_rot": {
      "decision": "present, absent, or uncertain",
      "confidence": 0.0,
      "reason": "brief visual evidence, 25 words or fewer"
    }
  }
}
"""


def build_binary_esca_prompt():
    """Build a focused Esca-vs-not-Esca prompt with contrastive context."""

    return """
You are evaluating a binary grape-leaf disease detector.

Question: Is this grape leaf an example of Esca (also called black measles)?

Esca positive visual context:
- Look for the characteristic tiger-stripe pattern: irregular pale-yellow or
  pale-green areas between veins that become red-brown or dark necrotic bands.
- Symptoms are usually broad, patchy, and interveinal. Green vein tissue or
  green areas may remain between discolored bands.
- Advanced Esca can show irregular zones of yellowing, reddening, browning,
  and drying across a large part of the leaf.
- A single round brown spot, small edge injury, generic yellowing, glare, or
  aging alone is NOT enough to identify Esca.

Important non-Esca contrasts:
- Black rot (Guignardia bidwellii): young leaves can show circular to angular
  reddish-brown spots. Older spots may have tan centers, black margins, and a
  ring of tiny black fruiting bodies. Merged spots form blotches, but this is
  not the broad interveinal tiger-striping typical of Esca.
- Leaf blight / Isariopsis leaf spot: often has many irregular or angular dark
  brown lesions, sometimes merging with yellowing and marginal tissue death.
- Healthy leaves should have no clear disease lesion pattern.

Do not use the filename, dataset name, or ground-truth label. Be conservative:
choose false when Esca's characteristic interveinal tiger-striping is absent.

Return ONLY valid JSON in exactly this format:

{
  "plant": "Grape or Unknown",
  "is_esca": true,
  "confidence": 0.0,
  "alternative_disease": "Esca, Healthy, Black rot, Leaf blight, Other, or Unknown",
  "reason": "brief visual evidence, 30 words or fewer"
}

`confidence` must be the estimated probability from 0 to 1 that this image is
Esca, regardless of whether `is_esca` is true or false. Set `is_esca` to true
only when Esca is more likely than not. When false, use `alternative_disease`
to name the most likely non-Esca explanation when possible.
"""


def build_binary_apple_rust_prompt():
    """Build a focused Cedar-apple-rust-vs-healthy apple prompt."""

    return """
You are evaluating a binary apple-leaf disease detector.

Question: Is this apple leaf an example of Cedar apple rust?

Cedar apple rust positive visual context:
- Look for bright yellow, orange, or rusty-orange circular spots on the leaf.
- Spots may have a red or darker orange border or ring.
- Lesions are often scattered across the leaf surface and can become larger
  orange-brown patches as disease progresses.
- Some infected leaves show yellowing around the orange rust lesions.
- Do NOT call Cedar apple rust from plain green texture, glare, shadows, insect
  chewing, edge damage, or one vague brown mark without orange/rust coloration.

Healthy apple leaf visual context:
- Healthy apple leaves are usually green, with normal vein structure and no
  clear disease lesion pattern.
- Minor natural variation, lighting glare, small speckles, or harmless texture
  should still be considered healthy when there are no distinct rust lesions.
- A healthy label means no visible Cedar apple rust symptoms are present.

Important contrast:
- This binary task only compares Cedar apple rust against healthy apple leaves.
- If the leaf looks healthy or lacks the characteristic orange/yellow rust
  spots, choose false.

Do not use the filename, dataset name, or ground-truth label. Be conservative:
choose false when Cedar apple rust's characteristic orange/yellow spot pattern
is absent.

Return ONLY valid JSON in exactly this format:

{
  "plant": "Apple or Unknown",
  "is_cedar_apple_rust": true,
  "confidence": 0.0,
  "alternative_disease": "Cedar apple rust, Healthy, Other, or Unknown",
  "reason": "brief visual evidence, 30 words or fewer"
}

`confidence` must be the estimated probability from 0 to 1 that this image is
Cedar apple rust, regardless of whether `is_cedar_apple_rust` is true or false.
Set `is_cedar_apple_rust` to true only when Cedar apple rust is more likely
than healthy. When false, use `alternative_disease` to name the most likely
non-rust explanation when possible.
"""


# ============================================================
# OPENAI API CALL
# ============================================================

def encode_image_data_url(image_path):
    """
    Convert an image to a JPEG data URL for OpenAI vision input.
    """

    with Image.open(image_path) as img:

        image = img.convert("RGB")
        buffer = io.BytesIO()

        image.save(
            buffer,
            format="JPEG",
            quality=95
        )

    encoded_image = base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")

    return f"data:image/jpeg;base64,{encoded_image}"


def call_openai(client, image_path, prompt, model_name):
    """
    Send exactly one image to OpenAI.

    Retries temporary API failures.
    """

    image_path = Path(image_path)

    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            image_url = encode_image_data_url(image_path)

            response = client.responses.create(
                model=model_name,
                input=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_text",
                                "text": prompt
                            },
                            {
                                "type": "input_image",
                                "image_url": image_url
                            }
                        ]
                    }
                ],
                max_output_tokens=1000
            )

            response_text = response.output_text

            if not response_text:
                raise RuntimeError(
                    "OpenAI returned an empty response."
                )

            return response_text

        except Exception as error:

            last_error = error
            error_text = str(error)

            if any(
                term in error_text.lower()
                for term in [
                    "insufficient_quota",
                    "quota",
                    "billing"
                ]
            ):
                raise QuotaLimitError(
                    "OpenAI request quota or billing limit reached for "
                    f"{model_name}. Check your OpenAI billing, limits, "
                    "or try another model."
                ) from error

            print(
                f"  API attempt {attempt}/{MAX_RETRIES} failed: "
                f"{error}"
            )

            if attempt < MAX_RETRIES:

                backoff_seconds = (
                    RETRY_BASE_SECONDS *
                    (2 ** (attempt - 1))
                )

                retry_delay_seconds = extract_retry_delay_seconds(
                    error_text
                )

                sleep_time = max(
                    backoff_seconds,
                    retry_delay_seconds or 0
                )

                print(
                    f"  Waiting {sleep_time:.1f} seconds before retry..."
                )

                time.sleep(sleep_time)

    if last_error and is_transient_service_error(str(last_error)):
        raise TransientServiceError(
            "OpenAI is temporarily unavailable or rate limited "
            f"after {MAX_RETRIES} attempts. "
            "No prediction was recorded for this image."
        ) from last_error

    raise RuntimeError(
        f"OpenAI API failed after {MAX_RETRIES} attempts: "
        f"{last_error}"
    )


# ============================================================
# JSON PARSING
# ============================================================

ONE_VS_REST_CHECKS = {
    "esca": "Grape___Esca",
    "leaf_blight": "Grape___Leaf_blight",
    "black_rot": "Grape___Black_rot"
}


def normalize_detector_decision(value):
    """Normalize a model decision to the supported detector states."""

    decision = normalize_text(value)

    if decision in {"present", "yes", "positive", "detected"}:
        return "present"

    if decision in {"absent", "no", "negative", "not present"}:
        return "absent"

    return "uncertain"


def parse_one_vs_rest_response(data, response_text, min_confidence):
    """Parse independent disease checks and retain each check in the CSV."""

    plant = str(data.get("plant", ""))
    plant_text = normalize_text(plant)
    checks = data.get("checks", {})

    if not isinstance(checks, dict):
        checks = {}

    normalized_checks = {}
    positive_classes = []

    for check_name, class_name in ONE_VS_REST_CHECKS.items():
        check = checks.get(check_name, {})
        check = check if isinstance(check, dict) else {}
        confidence = parse_confidence(check.get("confidence"))
        decision = normalize_detector_decision(check.get("decision"))

        if confidence is not None and confidence < min_confidence:
            decision = "uncertain"

        normalized_checks[check_name] = {
            "decision": decision,
            "confidence": confidence,
            "reason": str(check.get("reason", ""))
        }

        if decision == "present":
            positive_classes.append(class_name)

    if plant_text and "grape" not in plant_text and "grapevine" not in plant_text:
        positive_classes = []
        for check in normalized_checks.values():
            check["decision"] = "uncertain"

    predicted_class = (
        positive_classes[0]
        if len(positive_classes) == 1
        else UNKNOWN_CLASS
    )

    disease_prediction = ", ".join(
        CLASS_METADATA[class_name]["disease"]
        for class_name in positive_classes
    ) or "None"

    confidences = [
        check["confidence"]
        for check in normalized_checks.values()
        if check["confidence"] is not None
    ]

    return {
        "plant_prediction": plant,
        "disease_prediction": disease_prediction,
        "health_status": "diseased" if positive_classes else "unknown",
        "predicted_class": predicted_class,
        "is_target_disease": "",
        "is_esca": "",
        "alternative_disease": "",
        "confidence": max(confidences) if confidences else None,
        "reason": " | ".join(
            f"{name}: {check['reason']}"
            for name, check in normalized_checks.items()
            if check["reason"]
        ),
        "disease_checks": json.dumps(normalized_checks),
        "parse_error": "",
        "raw_response": response_text
    }


def parse_binary_esca_response(data, response_text, min_confidence):
    """Parse a focused Esca score without using the ground-truth class."""

    plant = str(data.get("plant", ""))
    plant_text = normalize_text(plant)
    score = parse_confidence(data.get("confidence"))
    is_esca = data.get("is_esca") is True
    alternative_disease = str(data.get("alternative_disease", "Unknown"))
    reason = str(data.get("reason", ""))

    if plant_text and "grape" not in plant_text and "grapevine" not in plant_text:
        is_esca = False
        score = 0.0
        alternative_disease = "Unknown"

    predicted_class = (
        TARGET_CLASS
        if is_esca and score is not None and score >= min_confidence
        else UNKNOWN_CLASS
    )

    return {
        "plant_prediction": plant,
        "disease_prediction": "Esca" if is_esca else alternative_disease,
        "health_status": "diseased" if is_esca else "not_esca",
        "predicted_class": predicted_class,
        "is_target_disease": is_esca,
        "is_esca": is_esca,
        "alternative_disease": alternative_disease,
        "confidence": score,
        "reason": reason,
        "disease_checks": "",
        "parse_error": "",
        "raw_response": response_text
    }


def parse_binary_apple_rust_response(data, response_text, min_confidence):
    """Parse a focused Cedar apple rust score without using ground truth."""

    plant = str(data.get("plant", ""))
    plant_text = normalize_text(plant)
    score = parse_confidence(data.get("confidence"))
    is_rust = data.get("is_cedar_apple_rust") is True
    alternative_disease = str(data.get("alternative_disease", "Unknown"))
    reason = str(data.get("reason", ""))

    if plant_text and "apple" not in plant_text:
        is_rust = False
        score = 0.0
        alternative_disease = "Unknown"

    predicted_class = (
        APPLE_TARGET_CLASS
        if is_rust and score is not None and score >= min_confidence
        else UNKNOWN_CLASS
    )

    return {
        "plant_prediction": plant,
        "disease_prediction": (
            "Cedar apple rust" if is_rust else alternative_disease
        ),
        "health_status": "diseased" if is_rust else "not_cedar_apple_rust",
        "predicted_class": predicted_class,
        "is_target_disease": is_rust,
        "is_esca": is_rust,
        "alternative_disease": alternative_disease,
        "confidence": score,
        "reason": reason,
        "disease_checks": "",
        "parse_error": "",
        "raw_response": response_text
    }


def parse_model_response(
    response_text,
    experiment_mode,
    min_confidence=DEFAULT_MIN_CONFIDENCE
):
    """
    Parse the model's JSON response.

    Ground truth is NEVER passed into this function.
    """

    try:

        data = json.loads(response_text)

    except json.JSONDecodeError:

        # Try extracting JSON if model added extra text
        match = re.search(
            r"\{.*\}",
            response_text,
            re.DOTALL
        )

        if not match:

            return {
                "plant_prediction": "",
                "disease_prediction": "",
                "health_status": "",
                "predicted_class": "Unknown",
                "is_target_disease": "",
                "is_esca": "",
                "alternative_disease": "",
                "confidence": None,
                "reason": "",
                "disease_checks": "",
                "parse_error": "Invalid JSON",
                "raw_response": response_text
            }

        try:
            data = json.loads(match.group(0))

        except Exception:

            return {
                "plant_prediction": "",
                "disease_prediction": "",
                "health_status": "",
                "predicted_class": "Unknown",
                "is_target_disease": "",
                "is_esca": "",
                "alternative_disease": "",
                "confidence": None,
                "reason": "",
                "disease_checks": "",
                "parse_error": "Could not parse JSON",
                "raw_response": response_text
            }

    if experiment_mode == BINARY_MODE:
        return parse_binary_esca_response(
            data,
            response_text,
            min_confidence
        )

    if experiment_mode == APPLE_BINARY_MODE:
        return parse_binary_apple_rust_response(
            data,
            response_text,
            min_confidence
        )

    if experiment_mode == "one-vs-rest":
        return parse_one_vs_rest_response(
            data,
            response_text,
            min_confidence
        )

    plant = data.get(
        "plant",
        ""
    )

    disease = data.get(
        "disease",
        ""
    )

    health_status = data.get(
        "health_status",
        ""
    )

    confidence = data.get(
        "confidence",
        None
    )

    reason = data.get(
        "reason",
        ""
    )

    predicted_class = str(
        data.get("predicted_class", "")
    ).strip()

    confidence_value = parse_confidence(confidence)
    plant_text = normalize_text(plant)
    health_text = normalize_text(health_status)

    if predicted_class not in EXPERIMENT_CLASSES:
        predicted_class = canonicalize_prediction(
            plant,
            disease,
            health_status,
            confidence=confidence,
            min_confidence=min_confidence
        )

    if confidence_value is not None and confidence_value < min_confidence:
        predicted_class = UNKNOWN_CLASS

    if plant_text and (
        "grape" not in plant_text
        and "grapevine" not in plant_text
    ):
        predicted_class = UNKNOWN_CLASS

    if (
        predicted_class in DISEASE_CLASSES
        and "healthy" in health_text
        and "diseased" not in health_text
    ):
        predicted_class = UNKNOWN_CLASS

    return {
        "plant_prediction": str(plant),
        "disease_prediction": str(disease),
        "health_status": str(health_status),
        "predicted_class": predicted_class,
        "is_target_disease": "",
        "is_esca": "",
        "alternative_disease": "",
        "confidence": confidence,
        "reason": str(reason),
        "disease_checks": "",
        "parse_error": "",
        "raw_response": response_text
    }


# ============================================================
# RUN EXPERIMENT
# ============================================================

def run_experiment(
    manifest,
    output_dir,
    experiment_mode,
    model_name,
    client,
    request_delay,
    min_confidence
):
    """
    Run one complete experiment.

    experiment_mode:
        binary-esca
        open
        closed
        one-vs-rest
    """

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        output_dir /
        f"{RESULT_FILE_PREFIX}_{experiment_mode}.csv"
    )

    # --------------------------------------------------------
    # Load existing results for resume support
    # --------------------------------------------------------

    existing_results = {}

    if output_file.exists():

        try:
            old_df = pd.read_csv(
                output_file
            )
        except EmptyDataError:
            print(
                "\nExisting results file is empty. "
                "Starting this mode from the first image."
            )
            old_df = pd.DataFrame(columns=RESULT_COLUMNS)

        retry_count = 0

        for _, row in old_df.iterrows():

            if str(row.get("predicted_class", "")) == "API_ERROR":
                retry_count += 1
                continue

            if has_text(row.get("parse_error", "")):
                retry_count += 1
                continue

            existing_results[
                int(row["experiment_id"])
            ] = row.to_dict()

        print(
            f"\nFound {len(existing_results)} "
            f"existing results."
        )

        if retry_count:
            print(
                f"Found {retry_count} retryable rows "
                "(API_ERROR or parse_error); "
                "they will be retried."
            )

    # --------------------------------------------------------
    # Prompt
    # --------------------------------------------------------

    if experiment_mode == BINARY_MODE:
        prompt = build_binary_esca_prompt()

    elif experiment_mode == APPLE_BINARY_MODE:
        prompt = build_binary_apple_rust_prompt()

    elif experiment_mode == "open":
        prompt = build_open_world_prompt()

    elif experiment_mode == "closed":
        prompt = build_closed_world_prompt()

    else:
        prompt = build_one_vs_rest_prompt()

    results = []

    total = len(manifest)

    print("\n" + "=" * 70)

    print(
        f"Running OpenAI {experiment_mode.upper()}-WORLD experiment"
    )

    print("=" * 70)

    for index, row in manifest.iterrows():

        experiment_id = int(
            row["experiment_id"]
        )

        image_path = row["image_path"]

        print(
            f"\n[{index + 1}/{total}] "
            f"Experiment ID: {experiment_id}"
        )

        print(
            f"Image: {Path(image_path).name}"
        )

        # ----------------------------------------------------
        # Resume
        # ----------------------------------------------------

        if experiment_id in existing_results:

            print("Already processed. Skipping.")

            results.append(
                existing_results[experiment_id]
            )

            continue

        # ----------------------------------------------------
        # API call
        # ----------------------------------------------------

        try:

            raw_response = call_openai(
                client=client,
                image_path=image_path,
                prompt=prompt,
                model_name=model_name
            )

            parsed = parse_model_response(
                raw_response,
                experiment_mode,
                min_confidence=min_confidence
            )

            result = {
                "experiment_id": experiment_id,
                "image_path": image_path,

                "actual_class": row["actual_class"],
                "actual_disease": row["actual_disease"],

                "plant_prediction":
                    parsed["plant_prediction"],

                "disease_prediction":
                    parsed["disease_prediction"],

                "health_status":
                    parsed["health_status"],

                "predicted_class":
                    parsed["predicted_class"],

                "is_target_disease":
                    parsed["is_target_disease"],

                "is_esca":
                    parsed["is_esca"],

                "alternative_disease":
                    parsed["alternative_disease"],

                "confidence":
                    parsed["confidence"],

                "reason":
                    parsed["reason"],

                "disease_checks":
                    parsed["disease_checks"],

                "parse_error":
                    parsed["parse_error"],

                "raw_response":
                    parsed["raw_response"]
            }

            results.append(result)

            print(
                f"Prediction: "
                f"{parsed['predicted_class']}"
            )

            print(
                f"Detected disease: "
                f"{parsed['disease_prediction']}"
            )

            print(
                f"Actual disease: "
                f"{row['actual_disease']}"
            )

            print(
                f"Confidence: "
                f"{parsed['confidence']}"
            )

        except (QuotaLimitError, TransientServiceError) as error:

            print(
                "\nSTOPPING EARLY: "
                f"{error}"
            )

            pd.DataFrame(
                results,
                columns=RESULT_COLUMNS
            ).to_csv(
                output_file,
                index=False
            )

            print(
                "Partial results saved. Re-run the same command later "
                "to resume from the next unprocessed image."
            )

            break

        except Exception as error:

            print(
                f"ERROR processing image: {error}"
            )

            result = {
                "experiment_id": experiment_id,
                "image_path": image_path,

                "actual_class": row["actual_class"],
                "actual_disease": row["actual_disease"],

                "plant_prediction": "",
                "disease_prediction": "",
                "health_status": "",

                "predicted_class": "API_ERROR",

                "is_target_disease": "",
                "is_esca": "",
                "alternative_disease": "",

                "confidence": None,
                "reason": "",
                "disease_checks": "",
                "parse_error": str(error),

                "raw_response": ""
            }

            results.append(result)

        # ----------------------------------------------------
        # Save after every image
        # ----------------------------------------------------

        results_df = pd.DataFrame(
            results,
            columns=RESULT_COLUMNS
        )

        results_df.to_csv(
            output_file,
            index=False
        )

        if request_delay > 0:
            time.sleep(request_delay)

    print(
        f"\nResults saved to:\n{output_file}"
    )

    return pd.DataFrame(results)


# ============================================================
# EVALUATION
# ============================================================

def evaluate_binary_esca_results(results_df, output_dir, default_threshold):
    """Evaluate Esca-vs-not-Esca predictions and diagnose mix-ups."""
    evaluate_binary_target_results(
        results_df=results_df,
        output_dir=output_dir,
        default_threshold=default_threshold,
        target_class=TARGET_CLASS,
        target_name="Esca",
        negative_name="Not Esca",
        file_prefix="esca"
    )


def evaluate_binary_apple_rust_results(results_df, output_dir, default_threshold):
    """Evaluate Cedar-apple-rust-vs-healthy predictions."""
    evaluate_binary_target_results(
        results_df=results_df,
        output_dir=output_dir,
        default_threshold=default_threshold,
        target_class=APPLE_TARGET_CLASS,
        target_name="Cedar apple rust",
        negative_name="Healthy",
        file_prefix="cedar_apple_rust"
    )


def evaluate_binary_target_results(
    results_df,
    output_dir,
    default_threshold,
    target_class,
    target_name,
    negative_name,
    file_prefix
):
    """Evaluate a scored binary target-vs-rest disease detector."""

    output_dir = Path(output_dir)
    records = []

    for _, row in results_df.iterrows():
        score = parse_confidence(row.get("confidence"))

        if score is None:
            continue

        records.append({
            "actual_target": row["actual_class"] == target_class,
            "actual_class": row["actual_class"],
            "actual_disease": row["actual_disease"],
            "score": score,
            "alternative_disease": str(
                row.get("alternative_disease", "Unknown")
            )
        })

    if not records:
        print(f"\nNo scored binary {target_name} results available for evaluation.")
        return

    evaluation_df = pd.DataFrame(records)
    thresholds = [index / 100 for index in range(101)]
    threshold_rows = []

    for threshold in thresholds:
        predicted = evaluation_df["score"] >= threshold
        precision, recall, f1, _ = precision_recall_fscore_support(
            evaluation_df["actual_target"],
            predicted,
            labels=[True],
            average=None,
            zero_division=0
        )

        threshold_rows.append({
            "threshold": threshold,
            "precision": precision[0],
            "recall": recall[0],
            "f1": f1[0],
            f"predicted_{file_prefix}": int(predicted.sum())
        })

    threshold_df = pd.DataFrame(threshold_rows)
    threshold_path = output_dir / f"{file_prefix}_threshold_metrics.csv"
    threshold_df.to_csv(threshold_path, index=False)

    predicted_default = evaluation_df["score"] >= default_threshold
    cm = confusion_matrix(
        evaluation_df["actual_target"],
        predicted_default,
        labels=[False, True]
    )

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[negative_name, target_name]
    ).plot(ax=ax, values_format="d", colorbar=False)
    ax.set_title(
        f"{target_name} Binary Confusion Matrix "
        f"(threshold={default_threshold:.2f})"
    )
    plt.tight_layout()
    confusion_path = output_dir / f"{file_prefix}_confusion_matrix.png"
    plt.savefig(confusion_path, dpi=300)
    plt.close()

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(threshold_df["threshold"], threshold_df["precision"], label="Precision")
    ax.plot(threshold_df["threshold"], threshold_df["recall"], label="Recall")
    ax.plot(threshold_df["threshold"], threshold_df["f1"], label="F1")
    ax.set_xlabel(f"{target_name} confidence threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    threshold_plot_path = (
        output_dir / f"{file_prefix}_precision_recall_by_threshold.png"
    )
    plt.savefig(threshold_plot_path, dpi=300)
    plt.close()

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(threshold_df["recall"], threshold_df["precision"], marker=".")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    pr_curve_path = output_dir / f"{file_prefix}_precision_recall_curve.png"
    plt.savefig(pr_curve_path, dpi=300)
    plt.close()

    false_positive_df = evaluation_df[
        (~evaluation_df["actual_target"]) & predicted_default
    ].groupby(
        ["actual_class", "actual_disease"],
        dropna=False
    ).size().reset_index(name="false_positives_as_esca")
    false_positive_df = false_positive_df.rename(
        columns={"false_positives_as_esca": f"false_positives_as_{file_prefix}"}
    )
    false_positive_path = output_dir / f"{file_prefix}_false_positive_sources.csv"
    false_positive_df.to_csv(false_positive_path, index=False)

    false_negative_df = evaluation_df[
        evaluation_df["actual_target"] & (~predicted_default)
    ].groupby(
        "alternative_disease",
        dropna=False
    ).size().reset_index(name=f"{file_prefix}_false_negatives")
    false_negative_path = (
        output_dir / f"{file_prefix}_false_negative_alternatives.csv"
    )
    false_negative_df.to_csv(false_negative_path, index=False)

    selected_metrics = threshold_df.loc[
        (threshold_df["threshold"] - default_threshold).abs().idxmin()
    ]

    print(f"\n{target_name} binary evaluation")
    print(f"Scored images: {len(evaluation_df)}")
    print(
        f"Threshold {default_threshold:.2f}: "
        f"precision={selected_metrics['precision']:.4f}, "
        f"recall={selected_metrics['recall']:.4f}, "
        f"F1={selected_metrics['f1']:.4f}"
    )
    print("\nFalse positives by true negative source:")
    print(false_positive_df.to_string(index=False))
    print(f"\n{target_name} false negatives by model alternative diagnosis:")
    print(false_negative_df.to_string(index=False))
    print(f"\nThreshold metrics: {threshold_path}")
    print(f"Confusion matrix: {confusion_path}")
    print(f"Precision/recall-by-threshold plot: {threshold_plot_path}")
    print(f"Precision-recall curve: {pr_curve_path}")


def evaluate_one_vs_rest_results(results_df, output_dir):
    """Calculate a separate binary report for each disease-vs-rest check."""

    if results_df.empty:
        print("\nNo results available for one-vs-rest evaluation.")
        return

    output_dir = Path(output_dir)
    rows = []
    threshold_rows = []
    thresholds = [index / 100 for index in range(101)]

    for check_name, class_name in ONE_VS_REST_CHECKS.items():
        actual = []
        predicted = []
        raw_decisions = []
        confidences = []
        uncertain = 0

        for _, row in results_df.iterrows():
            actual.append(row["actual_class"] == class_name)

            checks = extract_one_vs_rest_checks(row)

            check = checks.get(check_name, {}) if isinstance(checks, dict) else {}
            decision = normalize_detector_decision(
                check.get("decision") if isinstance(check, dict) else None
            )
            confidence = parse_confidence(
                check.get("confidence") if isinstance(check, dict) else None
            )

            if decision == "uncertain":
                uncertain += 1

            predicted.append(decision == "present")
            raw_decisions.append(decision)
            confidences.append(confidence)

        precision, recall, f1, support = precision_recall_fscore_support(
            actual,
            predicted,
            labels=[True],
            average=None,
            zero_division=0
        )

        false_positives = sum(
            predicted_value and not actual_value
            for actual_value, predicted_value in zip(actual, predicted)
        )

        rows.append({
            "check": check_name,
            "disease": CLASS_METADATA[class_name]["disease"],
            "positive_support": int(support[0]),
            "true_positives": sum(
                actual_value and predicted_value
                for actual_value, predicted_value in zip(actual, predicted)
            ),
            "false_positives": false_positives,
            "uncertain": uncertain,
            "precision": precision[0],
            "recall": recall[0],
            "f1": f1[0]
        })

        for threshold in thresholds:
            threshold_predicted = [
                decision == "present"
                and confidence is not None
                and confidence >= threshold
                for decision, confidence in zip(raw_decisions, confidences)
            ]

            threshold_precision, threshold_recall, threshold_f1, _ = (
                precision_recall_fscore_support(
                    actual,
                    threshold_predicted,
                    labels=[True],
                    average=None,
                    zero_division=0
                )
            )

            threshold_rows.append({
                "check": check_name,
                "disease": CLASS_METADATA[class_name]["disease"],
                "threshold": threshold,
                "precision": threshold_precision[0],
                "recall": threshold_recall[0],
                "f1": threshold_f1[0],
                "predicted_positive": int(sum(threshold_predicted))
            })

    metrics_df = pd.DataFrame(rows)
    metrics_path = output_dir / "one_vs_rest_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    threshold_df = pd.DataFrame(threshold_rows)
    threshold_path = output_dir / "one_vs_rest_threshold_metrics.csv"
    threshold_df.to_csv(threshold_path, index=False)

    threshold_plot_path = output_dir / "one_vs_rest_threshold_graph.png"
    plot_one_vs_rest_thresholds(threshold_df, threshold_plot_path)

    print("\nOne-vs-rest disease metrics:")
    print(metrics_df.to_string(index=False))
    print(f"\nMetrics saved to:\n{metrics_path}")
    print(f"Threshold metrics saved to:\n{threshold_path}")
    print(f"Threshold graph saved to:\n{threshold_plot_path}")


def extract_one_vs_rest_checks(row):
    """Read one-vs-rest checks, preferring raw model output when available."""

    raw_response = row.get("raw_response", "")

    try:
        raw_data = json.loads(raw_response)
        raw_checks = raw_data.get("checks", {})
        if isinstance(raw_checks, dict):
            return raw_checks
    except (TypeError, ValueError, json.JSONDecodeError):
        pass

    try:
        checks = json.loads(row.get("disease_checks", ""))
    except (TypeError, ValueError, json.JSONDecodeError):
        checks = {}

    return checks if isinstance(checks, dict) else {}


def plot_one_vs_rest_thresholds(threshold_df, output_path):
    """Plot precision, recall, and F1 across thresholds for each disease check."""

    if threshold_df.empty:
        return

    diseases = list(threshold_df["disease"].drop_duplicates())
    fig, axes = plt.subplots(
        len(diseases),
        1,
        figsize=(8, 4 * len(diseases)),
        sharex=True
    )

    if len(diseases) == 1:
        axes = [axes]

    for ax, disease in zip(axes, diseases):
        disease_df = threshold_df[threshold_df["disease"] == disease]

        ax.plot(
            disease_df["threshold"],
            disease_df["precision"],
            label="Precision"
        )
        ax.plot(
            disease_df["threshold"],
            disease_df["recall"],
            label="Recall"
        )
        ax.plot(
            disease_df["threshold"],
            disease_df["f1"],
            label="F1"
        )
        ax.set_title(f"{disease} vs rest")
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend()

    axes[-1].set_xlabel("Positive decision confidence threshold")
    fig.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close(fig)


def evaluate_results(
    results_df,
    output_dir,
    experiment_mode
):
    """
    Calculate Accuracy, Precision, Recall and F1.
    """

    output_dir = Path(output_dir)

    if results_df.empty:
        print("\nNo results available for evaluation.")
        return

    results_df = results_df.copy()

    if "predicted_class" not in results_df.columns:
        raise RuntimeError(
            "Results are missing the predicted_class column."
        )

    if "actual_class" not in results_df.columns:
        raise RuntimeError(
            "Results are missing the actual_class column."
        )

    # Keep track of valid predictions, but evaluate every attempted image.
    valid_df = results_df[
        results_df["predicted_class"].isin(
            EXPERIMENT_CLASSES
        )
    ].copy()

    if results_df["actual_class"].isna().any():
        raise RuntimeError(
            "Results contain missing actual_class values."
        )

    y_true = results_df[
        "actual_class"
    ].astype(str)

    y_pred = results_df[
        "predicted_class"
    ].fillna("Unknown").astype(str)

    if y_true.empty:

        print(
            "\nNo valid predictions available "
            "for evaluation."
        )

        return

    # --------------------------------------------------------
    # Accuracy
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    # --------------------------------------------------------
    # Precision / Recall / F1
    # --------------------------------------------------------

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=EXPERIMENT_CLASSES,
            average=None,
            zero_division=0
        )
    )

    macro_precision = precision.mean()
    macro_recall = recall.mean()
    macro_f1 = f1.mean()

    # --------------------------------------------------------
    # Print metrics
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print(
        f"OPENAI {experiment_mode.upper()}-WORLD RESULTS"
    )
    print("=" * 70)

    print(f"\nTotal images:       {len(results_df)}")
    print(f"Valid predictions:  {len(valid_df)}")
    print(f"Rejected/API errors:{len(results_df) - len(valid_df)}")

    print(
        f"Accuracy:          {accuracy:.4f}"
    )

    print(
        f"Macro Precision:   {macro_precision:.4f}"
    )

    print(
        f"Macro Recall:      {macro_recall:.4f}"
    )

    print(
        f"Macro F1:          {macro_f1:.4f}"
    )

    healthy_mask = y_true == HEALTHY_CLASS
    disease_prediction_mask = y_pred.isin(DISEASE_CLASSES)
    disease_actual_mask = y_true.isin(DISEASE_CLASSES)

    healthy_false_positives = int(
        (healthy_mask & disease_prediction_mask).sum()
    )

    disease_false_positives = {
        class_name: int(
            (
                (y_pred == class_name)
                & (y_true != class_name)
            ).sum()
        )
        for class_name in DISEASE_CLASSES
    }

    disease_rejections = int(
        (
            disease_actual_mask
            & ~y_pred.isin(EXPERIMENT_CLASSES)
        ).sum()
    )

    healthy_support = int(healthy_mask.sum())
    healthy_fp_rate = (
        healthy_false_positives / healthy_support
        if healthy_support
        else 0
    )

    print(
        f"Healthy false positives: "
        f"{healthy_false_positives}/{healthy_support} "
        f"({healthy_fp_rate:.4f})"
    )

    print(
        f"Diseased images rejected as Unknown/API_ERROR: "
        f"{disease_rejections}"
    )

    # --------------------------------------------------------
    # Per-class metrics
    # --------------------------------------------------------

    metrics_df = pd.DataFrame({
        "class": EXPERIMENT_CLASSES,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support
    })

    print("\nPer-class metrics:")
    print(
        metrics_df.to_string(
            index=False
        )
    )

    false_positive_df = pd.DataFrame([
        {
            "class": class_name,
            "false_positives": count
        }
        for class_name, count in disease_false_positives.items()
    ])

    print("\nDisease false positives:")
    print(
        false_positive_df.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Per-image disease predictions
    # --------------------------------------------------------

    per_image_columns = [
        "experiment_id",
        "actual_disease",
        "disease_prediction",
        "actual_class",
        "predicted_class",
        "confidence"
    ]

    available_columns = [
        column
        for column in per_image_columns
        if column in results_df.columns
    ]

    if available_columns:
        per_image_df = results_df[available_columns].copy()

        if "disease_prediction" in per_image_df.columns:
            per_image_df["disease_prediction"] = (
                per_image_df["disease_prediction"].fillna("None")
            )

        if "confidence" in per_image_df.columns:
            per_image_df["confidence"] = (
                per_image_df["confidence"].fillna("")
            )

        print("\nDetected disease per image:")
        print(
            per_image_df.to_string(
                index=False
            )
        )

    # --------------------------------------------------------
    # Classification report
    # --------------------------------------------------------

    report = classification_report(
        y_true,
        y_pred,
        labels=EXPERIMENT_CLASSES,
        zero_division=0
    )

    print("\nClassification report:")
    print(report)

    # --------------------------------------------------------
    # Save metrics
    # --------------------------------------------------------

    metrics_summary = pd.DataFrame([{
        "model": "OpenAI",
        "experiment": experiment_mode,
        "total_images": len(results_df),
        "valid_predictions": len(valid_df),
        "rejected_or_error_predictions": len(results_df) - len(valid_df),
        "healthy_false_positives": healthy_false_positives,
        "healthy_false_positive_rate": healthy_fp_rate,
        "diseased_rejected_or_error": disease_rejections,
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1
    }])

    metrics_path = (
        output_dir /
        f"metrics_{experiment_mode}.csv"
    )

    metrics_summary.to_csv(
        metrics_path,
        index=False
    )

    per_class_path = (
        output_dir /
        f"per_class_metrics_{experiment_mode}.csv"
    )

    metrics_df.to_csv(
        per_class_path,
        index=False
    )

    false_positive_path = (
        output_dir /
        f"false_positives_{experiment_mode}.csv"
    )

    false_positive_df.to_csv(
        false_positive_path,
        index=False
    )

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    cm_labels = EXPERIMENT_CLASSES + ["Invalid/API_ERROR/Unknown"]

    y_pred_for_cm = y_pred.where(
        y_pred.isin(EXPERIMENT_CLASSES),
        "Invalid/API_ERROR/Unknown"
    )

    cm = confusion_matrix(
        y_true,
        y_pred_for_cm,
        labels=cm_labels
    )

    print("\nConfusion Matrix:")
    print(cm)

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[
            label.replace("Grape___", "Grape ")
            for label in cm_labels
        ]
    )

    display.plot(
        ax=ax,
        values_format="d"
    )

    ax.set_title(
        f"OpenAI {experiment_mode.title()}-World\n"
        "Grape Disease Classification"
    )

    plt.tight_layout()

    cm_path = (
        output_dir /
        f"confusion_matrix_{experiment_mode}.png"
    )

    plt.savefig(
        cm_path,
        dpi=300
    )

    plt.close()

    print(
        f"\nMetrics saved to:\n{metrics_path}"
    )

    print(
        f"False-positive counts saved to:\n{false_positive_path}"
    )

    print(
        f"Confusion matrix saved to:\n{cm_path}"
    )


# ============================================================
# DATASET INSPECTION
# ============================================================

def inspect_dataset(dataset_path):
    """
    Print detected PlantVillage classes.
    """

    dataset_path = Path(dataset_path)

    if not dataset_path.exists():

        raise RuntimeError(
            f"Dataset path does not exist:\n"
            f"{dataset_path}"
        )

    print("\nScanning dataset...")

    class_directories = {}

    for path in dataset_path.rglob("*"):

        if not path.is_dir():
            continue

        image_count = sum(
            1
            for file in path.iterdir()
            if file.is_file()
            and file.suffix.lower()
            in IMAGE_EXTENSIONS
        )

        if image_count > 0:

            class_directories[
                path.name
            ] = image_count

    print("\nDetected image directories:\n")

    for class_name, count in sorted(
        class_directories.items()
    ):

        print(
            f"{class_name:40} {count}"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "OpenAI PlantVillage VLM evaluation"
        )
    )

    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET_PATH,
        help=(
            "Path to PlantVillage repository, "
            "raw/color directory, or containing directory. "
            f"Default: {DEFAULT_DATASET_PATH}"
        )
    )

    parser.add_argument(
        "--output",
        default="experiment_results",
        help="Output directory"
    )

    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="OpenAI model name"
    )

    parser.add_argument(
        "--disease-count",
        type=int,
        default=None,
        help=(
            "Deprecated alias for --class-count. "
            "Kept for older commands."
        )
    )

    parser.add_argument(
        "--healthy-count",
        type=int,
        default=None,
        help=(
            "Deprecated alias for --class-count. "
            "Kept for older commands."
        )
    )

    parser.add_argument(
        "--class-count",
        type=int,
        default=DEFAULT_CLASS_COUNT,
        help=(
            "Number of positive images in binary modes. "
            "For binary-esca this means Esca; for binary-apple-rust "
            "this means Cedar apple rust."
        )
    )

    parser.add_argument(
        "--negative-count",
        type=int,
        default=None,
        help=(
            "Total negative images in binary modes. For binary-esca they are "
            "split across healthy, black rot, and leaf blight. For "
            "binary-apple-rust they are healthy apple leaves."
        )
    )

    parser.add_argument(
        "--min-confidence",
        type=float,
        default=DEFAULT_MIN_CONFIDENCE,
        help=(
            "Target disease score threshold for the binary confusion matrix "
            "and false-positive/false-negative reports."
        )
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed"
    )

    parser.add_argument(
        "--request-delay",
        type=float,
        default=DEFAULT_REQUEST_DELAY_SECONDS,
        help=(
            "Seconds to wait between OpenAI image requests. "
            "Increase this for larger runs or free-tier rate limits."
        )
    )

    parser.add_argument(
        "--mode",
        choices=[
            BINARY_MODE,
            APPLE_BINARY_MODE,
            "open",
            "closed",
            "one-vs-rest",
            "both",
            "all"
        ],
        default=BINARY_MODE,
        help=(
            "Experiment mode. binary-esca detects Esca against a mixed "
            "healthy/black-rot/leaf-blight negative set. "
            "binary-apple-rust detects Cedar apple rust against healthy "
            "apple leaves."
        )
    )

    parser.add_argument(
        "--inspect",
        action="store_true",
        help="Inspect dataset and exit"
    )

    parser.add_argument(
        "--evaluate-only",
        action="store_true",
        help=(
            "Skip OpenAI API calls and evaluate existing "
            "result CSV files for the selected mode"
        )
    )

    args = parser.parse_args()

    dataset_path = Path(
        args.dataset
    )

    output_dir = Path(
        args.output
    )

    class_count = args.class_count

    legacy_counts = [
        count
        for count in [
            args.disease_count,
            args.healthy_count
        ]
        if count is not None
    ]

    if legacy_counts:
        class_count = min(legacy_counts)
        print(
            "\nUsing deprecated count flags as --class-count="
            f"{class_count}."
        )

    # --------------------------------------------------------
    # Inspect only
    # --------------------------------------------------------

    if args.inspect:

        inspect_dataset(
            dataset_path
        )

        return

    # --------------------------------------------------------
    # Check dataset
    # --------------------------------------------------------

    if not dataset_path.exists():

        raise RuntimeError(
            f"Dataset path does not exist:\n"
            f"{dataset_path}"
        )

    # --------------------------------------------------------
    # Create or load manifest
    # --------------------------------------------------------

    if args.mode in [APPLE_BINARY_MODE]:
        manifest = load_binary_apple_rust_manifest(output_dir)
    elif args.mode in [BINARY_MODE, "all"]:
        manifest = load_binary_esca_manifest(output_dir)
    else:
        manifest = load_existing_manifest(output_dir)

    if manifest is None:

        if args.mode == APPLE_BINARY_MODE:
            manifest = create_binary_apple_rust_manifest(
                dataset_path=dataset_path,
                output_dir=output_dir,
                positive_count=class_count,
                negative_count=args.negative_count,
                seed=args.seed
            )
        elif args.mode in [BINARY_MODE, "all"]:
            manifest = create_binary_esca_manifest(
                dataset_path=dataset_path,
                output_dir=output_dir,
                positive_count=class_count,
                negative_count=args.negative_count,
                seed=args.seed
            )
        else:
            manifest = create_manifest(
                dataset_path=dataset_path,
                output_dir=output_dir,
                class_count=class_count,
                seed=args.seed
            )

    else:

        print(
            "\nExisting manifest found."
        )

        print(
            "Using the existing image selection."
        )

        print(
            f"Images: {len(manifest)}"
        )

        manifest_classes = set(
            manifest["actual_class"].dropna().astype(str)
        )

        missing_classes = [
            class_name
            for class_name in EXPERIMENT_CLASSES
            if class_name not in manifest_classes
        ]

        if missing_classes and args.mode not in [APPLE_BINARY_MODE]:
            print(
                "\nWARNING: This manifest does not contain every "
                "multi-class grape label."
            )
            print(
                "Missing classes: "
                + ", ".join(missing_classes)
            )
            print(
                "Use a new --output folder or delete the old manifest "
                "to create a fresh multi-class sample."
            )

    # --------------------------------------------------------
    # Evaluate existing results only
    # --------------------------------------------------------

    if args.evaluate_only:

        modes = (
            [BINARY_MODE, "open", "closed", "one-vs-rest"]
            if args.mode == "all"
            else ["open", "closed"]
            if args.mode == "both"
            else [args.mode]
        )

        for mode in modes:

            results_path = output_dir / f"{RESULT_FILE_PREFIX}_{mode}.csv"

            if not results_path.exists():
                print(
                    f"\nNo existing results found for {mode}: "
                    f"{results_path}"
                )
                continue

            print(
                f"\nEvaluating existing results: "
                f"{results_path}"
            )

            try:
                results_df = pd.read_csv(results_path)
            except EmptyDataError:
                print(
                    "Results file is empty. Nothing to evaluate yet."
                )
                continue

            if mode == BINARY_MODE:
                evaluate_binary_esca_results(
                    results_df=results_df,
                    output_dir=output_dir,
                    default_threshold=args.min_confidence
                )
            elif mode == APPLE_BINARY_MODE:
                evaluate_binary_apple_rust_results(
                    results_df=results_df,
                    output_dir=output_dir,
                    default_threshold=args.min_confidence
                )
            elif mode == "one-vs-rest":
                evaluate_one_vs_rest_results(
                    results_df=results_df,
                    output_dir=output_dir
                )
            else:
                evaluate_results(
                    results_df=results_df,
                    output_dir=output_dir,
                    experiment_mode=mode
                )

        return

    client = create_openai_client()

    # --------------------------------------------------------
    # Run experiments
    # --------------------------------------------------------

    if args.mode in [BINARY_MODE, "all"]:

        binary_results = run_experiment(
            manifest=manifest,
            output_dir=output_dir,
            experiment_mode=BINARY_MODE,
            model_name=args.model,
            client=client,
            request_delay=args.request_delay,
            min_confidence=args.min_confidence
        )

        evaluate_binary_esca_results(
            results_df=binary_results,
            output_dir=output_dir,
            default_threshold=args.min_confidence
        )

    if args.mode == APPLE_BINARY_MODE:

        apple_binary_results = run_experiment(
            manifest=manifest,
            output_dir=output_dir,
            experiment_mode=APPLE_BINARY_MODE,
            model_name=args.model,
            client=client,
            request_delay=args.request_delay,
            min_confidence=args.min_confidence
        )

        evaluate_binary_apple_rust_results(
            results_df=apple_binary_results,
            output_dir=output_dir,
            default_threshold=args.min_confidence
        )

    if args.mode in [
        "open",
        "both",
        "all"
    ]:

        open_results = run_experiment(
            manifest=manifest,
            output_dir=output_dir,
            experiment_mode="open",
            model_name=args.model,
            client=client,
            request_delay=args.request_delay,
            min_confidence=args.min_confidence
        )

        evaluate_results(
            results_df=open_results,
            output_dir=output_dir,
            experiment_mode="open"
        )

    if args.mode in [
        "closed",
        "both",
        "all"
    ]:

        closed_results = run_experiment(
            manifest=manifest,
            output_dir=output_dir,
            experiment_mode="closed",
            model_name=args.model,
            client=client,
            request_delay=args.request_delay,
            min_confidence=args.min_confidence
        )

        evaluate_results(
            results_df=closed_results,
            output_dir=output_dir,
            experiment_mode="closed"
        )

    if args.mode in [
        "one-vs-rest",
        "all"
    ]:

        one_vs_rest_results = run_experiment(
            manifest=manifest,
            output_dir=output_dir,
            experiment_mode="one-vs-rest",
            model_name=args.model,
            client=client,
            request_delay=args.request_delay,
            min_confidence=args.min_confidence
        )

        evaluate_one_vs_rest_results(
            results_df=one_vs_rest_results,
            output_dir=output_dir
        )

    print("\n")
    print("=" * 70)
    print("EXPERIMENT COMPLETE")
    print("=" * 70)

    print(
        f"\nResults directory:\n"
        f"{output_dir.resolve()}"
    )


if __name__ == "__main__":
    main()
