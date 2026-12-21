import torch  # type: ignore[reportMissingImports]
from diffusers import StableDiffusionPipeline  # type: ignore[reportMissingImports]

from config import MODEL_ID


def load_model():

    device = "cuda" if torch.cuda.is_available() else "cpu"

    dtype = torch.float16 if device == "cuda" else torch.float32

    print("Loading Stable Diffusion model...")

    print("Device:", device)

    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype
    )

    pipe = pipe.to(device)

    if device == "cuda":
        pipe.enable_attention_slicing()

    print("Model loaded successfully!")

    return pipe