import os
from datetime import datetime

from config import (
    OUTPUT_DIR,
    NUM_INFERENCE_STEPS,
    GUIDANCE_SCALE,
    IMAGE_WIDTH,
    IMAGE_HEIGHT
)


def generate_image(pipe, prompt):

    print("\nGenerating image using AI...")

    result = pipe(
        prompt=prompt,
        num_inference_steps=NUM_INFERENCE_STEPS,
        guidance_scale=GUIDANCE_SCALE,
        width=IMAGE_WIDTH,
        height=IMAGE_HEIGHT
    )

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    filename = datetime.now().strftime(
        "generated_%Y%m%d_%H%M%S.png"
    )

    image_path = os.path.join(
        OUTPUT_DIR,
        filename
    )

    image = result.images[0]

    image.save(image_path)

    print("\nImage generated successfully!")

    print("Image saved at:", image_path)

    return image_path