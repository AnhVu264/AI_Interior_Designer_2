import gradio as gr
import os
import cv2
import numpy as np
from PIL import Image
import torch
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, StableDiffusionInpaintPipeline
import base64
import io
from datetime import datetime

# Disable safety checker để tiết kiệm bộ nhớ
os.environ["DISABLE_TELEMETRY"] = "1"

# Global models
idcn_pipeline = None
inpaint_pipeline = None

def initialize_models():
    """Khởi tạo các models"""
    global idcn_pipeline, inpaint_pipeline
    
    try:
        print("Loading ControlNet model...")
        controlnet = ControlNetModel.from_pretrained(
            "lllyasviel/control_v11p_sd15_canny",
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        )
        
        print("Loading Stable Diffusion pipeline...")
        idcn_pipeline = StableDiffusionControlNetPipeline.from_pretrained(
            "CompVis/stable-diffusion-v1-4",
            controlnet=controlnet,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            safety_checker=None,
            requires_safety_checker=False
        )
        
        print("Loading Inpaint pipeline...")
        inpaint_pipeline = StableDiffusionInpaintPipeline.from_pretrained(
            "runwayml/stable-diffusion-inpainting",
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            safety_checker=None,
            requires_safety_checker=False
        )
        
        # Optimize for memory
        if torch.cuda.is_available():
            idcn_pipeline = idcn_pipeline.to("cuda")
            inpaint_pipeline = inpaint_pipeline.to("cuda")
        
        idcn_pipeline.enable_attention_slicing()
        inpaint_pipeline.enable_attention_slicing()
        
        print("Models loaded successfully!")
        return "✅ Models loaded successfully!"
        
    except Exception as e:
        print(f"Error loading models: {e}")
        return f"❌ Error loading models: {str(e)}"

def preprocess_image(image):
    """Preprocess image for ControlNet"""
    if isinstance(image, str):
        image = cv2.imread(image)
    elif isinstance(image, Image.Image):
        image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (512, 512))
    
    # Create canny edge detection
    canny_image = cv2.Canny(image, 100, 200)
    canny_image = canny_image[:, :, None]
    canny_image = np.concatenate([canny_image, canny_image, canny_image], axis=2)
    
    return Image.fromarray(canny_image)

def virtual_staging(image, style):
    """Virtual Staging function"""
    try:
        if idcn_pipeline is None:
            return None, "❌ Model not loaded. Please initialize models first."
        
        # Preprocess image
        control_image = preprocess_image(image)
        
        # Style prompts
        style_prompts = {
            "modern": "modern interior design, minimalist furniture, clean lines, neutral colors, contemporary style, high quality, detailed",
            "classic": "classic interior design, elegant furniture, traditional style, warm colors, sophisticated, high quality, detailed",
            "scandinavian": "scandinavian interior design, light wood furniture, white walls, natural light, cozy, minimalist, high quality, detailed",
        }
        
        prompt = style_prompts.get(style, style_prompts["modern"])
        
        # Generate image
        result = idcn_pipeline(
            prompt=prompt,
            image=control_image,
            negative_prompt="low quality, blurry, distorted",
            num_inference_steps=20,
            guidance_scale=7.0,
            height=512,
            width=512
        )
        
        return result.images[0], "✅ Virtual staging completed!"
        
    except Exception as e:
        return None, f"❌ Error: {str(e)}"

def virtual_renovation(image, style):
    """Virtual Renovation function"""
    try:
        if inpaint_pipeline is None:
            return None, "❌ Inpaint model not loaded. Please initialize models first."
        
        # Simple mask (center area)
        mask = Image.new("L", (512, 512), 0)
        # Create a simple mask in the center
        import ImageDraw
        draw = ImageDraw.Draw(mask)
        draw.rectangle([128, 128, 384, 384], fill=255)
        
        # Resize input image
        image = image.resize((512, 512))
        
        # Style prompts
        style_prompts = {
            "modern": "modern furniture, clean design, minimalist, contemporary style, high quality, detailed",
            "classic": "classic furniture, elegant design, traditional style, sophisticated, high quality, detailed",
            "scandinavian": "scandinavian furniture, light wood, clean lines, cozy, minimalist, high quality, detailed",
        }
        
        prompt = style_prompts.get(style, style_prompts["modern"])
        
        # Generate image
        result = inpaint_pipeline(
            prompt=prompt,
            image=image,
            mask_image=mask,
            negative_prompt="low quality, blurry, distorted, old furniture",
            num_inference_steps=20,
            guidance_scale=7.5,
            height=512,
            width=512
        )
        
        return result.images[0], "✅ Virtual renovation completed!"
        
    except Exception as e:
        return None, f"❌ Error: {str(e)}"

# Initialize models on startup
print("Initializing models...")
init_message = initialize_models()

# Create Gradio interface
with gr.Blocks(title="AI Interior Designer", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🏠 AI Interior Designer")
    gr.Markdown("Upload a room image and choose between Virtual Staging or Virtual Renovation")
    
    with gr.Tab("Virtual Staging"):
        with gr.Row():
            with gr.Column():
                staging_input = gr.Image(type="pil", label="Upload Room Image")
                staging_style = gr.Dropdown(
                    choices=["modern", "classic", "scandinavian"],
                    value="modern",
                    label="Design Style"
                )
                staging_btn = gr.Button("Generate Design", variant="primary")
            
            with gr.Column():
                staging_output = gr.Image(label="Result")
                staging_status = gr.Textbox(label="Status", interactive=False)
        
        staging_btn.click(
            virtual_staging,
            inputs=[staging_input, staging_style],
            outputs=[staging_output, staging_status]
        )
    
    with gr.Tab("Virtual Renovation"):
        with gr.Row():
            with gr.Column():
                renovation_input = gr.Image(type="pil", label="Upload Room Image")
                renovation_style = gr.Dropdown(
                    choices=["modern", "classic", "scandinavian"],
                    value="modern",
                    label="Design Style"
                )
                renovation_btn = gr.Button("Generate Renovation", variant="primary")
            
            with gr.Column():
                renovation_output = gr.Image(label="Result")
                renovation_status = gr.Textbox(label="Status", interactive=False)
        
        renovation_btn.click(
            virtual_renovation,
            inputs=[renovation_input, renovation_style],
            outputs=[renovation_output, renovation_status]
        )
    
    gr.Markdown(f"**Model Status:** {init_message}")

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
