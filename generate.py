import torch
from diffusers import StableDiffusionPipeline

class TextToImageGenerator:
    def __init__(self, model_id="runwayml/stable-diffusion-v1-5"):
        print("🔄 Loading Stable Diffusion model... This may take a while on first run.")
        self.pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float16)
        self.pipe = self.pipe.to("cuda" if torch.cuda.is_available() else "cpu")
        print("✅ Model loaded successfully!")

    def generate(self, prompt, output_path="static/generated/output.png"):
        image = self.pipe(prompt).images[0]
        image.save(output_path)
        return output_path
