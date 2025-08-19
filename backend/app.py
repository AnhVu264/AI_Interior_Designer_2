from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import os
import cv2
import numpy as np
from PIL import Image
import torch
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, StableDiffusionInpaintPipeline
from diffusers.utils import load_image
import base64
import io
import uuid
from datetime import datetime
import traceback
from ultralytics import YOLO
from rembg import remove
from skimage import measure, morphology
import matplotlib.pyplot as plt
# Imports cho 3 chức năng mới
from controlnet_aux import OpenposeDetector, MLSDdetector, HEDdetector
from lama_cleaner.model.lama import LaMa
from basicsr.archs.rrdbnet_arch import RRDBNet
from basicsr.utils.download_util import load_file_from_url
from realesrgan import RealESRGANer
from gfpgan import GFPGANer

app = Flask(__name__)
CORS(app)

# Cấu hình
UPLOAD_FOLDER = 'uploads'
RESULT_FOLDER = 'results'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}

# Tạo thư mục nếu chưa tồn tại
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# Global models
idcn_pipeline = None
inpaint_pipeline = None
furniture_detection_model = None
# Models cho 3 chức năng mới
day_to_dusk_pipeline = None
depth_controlnet = None
lama_cleaner_model = None
gfpgan_model = None
realesrgan_model = None

# Khởi tạo model IDCN
def initialize_idcn_model():
    """Khởi tạo IDCN model cho thiết kế nội thất"""
    try:
        print("==> Bắt đầu load ControlNetModel", flush=True)
        controlnet = ControlNetModel.from_pretrained(
            "lllyasviel/control_v11p_sd15_canny",
            torch_dtype=torch.float32,  # Sử dụng float32
            low_cpu_mem_usage=True
        )
        print("==> Đã load ControlNetModel", flush=True)
        
        # Thử model nhẹ hơn nếu có lỗi bộ nhớ
        try:
            pipe = StableDiffusionControlNetPipeline.from_pretrained(
                "CompVis/stable-diffusion-v1-4",
                controlnet=controlnet,
                torch_dtype=torch.float32,  # Sử dụng float32
                low_cpu_mem_usage=True,
                safety_checker=None,  # Tắt safety checker để tiết kiệm bộ nhớ
                requires_safety_checker=False
            )
        except Exception as e:
            print(f"==> Lỗi với model v1-4, thử model nhẹ hơn: {e}", flush=True)
            # Fallback to smaller model
            pipe = StableDiffusionControlNetPipeline.from_pretrained(
                "CompVis/stable-diffusion-v1-2",  # Model nhẹ hơn
                controlnet=controlnet,
                torch_dtype=torch.float32,
                low_cpu_mem_usage=True,
                safety_checker=None,
                requires_safety_checker=False
            )
        print("==> Đã load StableDiffusionControlNetPipeline", flush=True)
        
        # Tối ưu hóa bộ nhớ
        pipe.enable_attention_slicing()
        pipe.enable_vae_slicing()
        
        if torch.cuda.is_available():
            pipe = pipe.to("cuda")
            print("==> Sử dụng CUDA", flush=True)
        else:
            print("==> Sử dụng CPU", flush=True)
            
        print("==> Model đã sẵn sàng", flush=True)
        return pipe
    except Exception as e:
        print(f"Error initializing model: {e}", flush=True)
        import traceback; traceback.print_exc()
        return None

def initialize_inpaint_model():
    """Khởi tạo Inpaint model cho virtual renovation"""
    try:
        print("==> Bắt đầu load InpaintModel", flush=True)
        inpaint_pipe = StableDiffusionInpaintPipeline.from_pretrained(
            "runwayml/stable-diffusion-inpainting",
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
            safety_checker=None,
            requires_safety_checker=False
        )
        
        # Tối ưu hóa bộ nhớ
        inpaint_pipe.enable_attention_slicing()
        inpaint_pipe.enable_vae_slicing()
        
        if torch.cuda.is_available():
            inpaint_pipe = inpaint_pipe.to("cuda")
            print("==> Inpaint model sử dụng CUDA", flush=True)
        else:
            print("==> Inpaint model sử dụng CPU", flush=True)
            
        print("==> Inpaint model đã sẵn sàng", flush=True)
        return inpaint_pipe
    except Exception as e:
        print(f"Error initializing inpaint model: {e}", flush=True)
        import traceback; traceback.print_exc()
        return None

def initialize_furniture_detection():
    """Khởi tạo model phát hiện đồ đạc"""
    try:
        print("==> Bắt đầu load Furniture Detection Model", flush=True)
        # Sử dụng YOLO model đã được train sẵn cho furniture detection
        model = YOLO('yolov8n.pt')  # Có thể thay bằng model chuyên dụng cho furniture
        print("==> Furniture Detection Model đã sẵn sàng", flush=True)
        return model
    except Exception as e:
        print(f"Error initializing furniture detection model: {e}", flush=True)
        import traceback; traceback.print_exc()
        return None

def initialize_day_to_dusk_model():
    """Khởi tạo model cho day to dusk conversion"""
    try:
        print("==> Bắt đầu load Day to Dusk Model", flush=True)
        
        # Load depth controlnet
        depth_controlnet = ControlNetModel.from_pretrained(
            "lllyasviel/control_v11f1p_sd15_depth",
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True
        )
        
        # Load pipeline với model absolutereality
        pipe = StableDiffusionControlNetPipeline.from_pretrained(
            "cagliostrolab/absolutereality_v181",
            controlnet=depth_controlnet,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
            safety_checker=None,
            requires_safety_checker=False
        )
        
        # Tối ưu hóa bộ nhớ
        pipe.enable_attention_slicing()
        pipe.enable_vae_slicing()
        
        if torch.cuda.is_available():
            pipe = pipe.to("cuda")
            print("==> Day to Dusk model sử dụng CUDA", flush=True)
        else:
            print("==> Day to Dusk model sử dụng CPU", flush=True)
            
        print("==> Day to Dusk model đã sẵn sàng", flush=True)
        return pipe, depth_controlnet
    except Exception as e:
        print(f"Error initializing day to dusk model: {e}", flush=True)
        import traceback; traceback.print_exc()
        return None, None

def initialize_lama_cleaner():
    """Khởi tạo LaMa cleaner cho item removal"""
    try:
        print("==> Bắt đầu load LaMa Cleaner", flush=True)
        model = LaMa()
        print("==> LaMa Cleaner đã sẵn sàng", flush=True)
        return model
    except Exception as e:
        print(f"Error initializing LaMa cleaner: {e}", flush=True)
        import traceback; traceback.print_exc()
        return None

def initialize_gfpgan():
    """Khởi tạo GFPGAN cho face enhancement"""
    try:
        print("==> Bắt đầu load GFPGAN", flush=True)
        model = GFPGANer(model_path='https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth',
                        upscale=2, arch='clean', channel_multiplier=2, bg_upsampler=None)
        print("==> GFPGAN đã sẵn sàng", flush=True)
        return model
    except Exception as e:
        print(f"Error initializing GFPGAN: {e}", flush=True)
        import traceback; traceback.print_exc()
        return None

def initialize_realesrgan():
    """Khởi tạo RealESRGAN cho image enhancement"""
    try:
        print("==> Bắt đầu load RealESRGAN", flush=True)
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
        model_path = load_file_from_url(
            'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth',
            model_dir='weights'
        )
        upsampler = RealESRGANer(
            scale=4,
            model_path=model_path,
            model=model,
            tile=0,
            tile_pad=10,
            pre_pad=0,
            half=True
        )
        print("==> RealESRGAN đã sẵn sàng", flush=True)
        return upsampler
    except Exception as e:
        print(f"Error initializing RealESRGAN: {e}", flush=True)
        import traceback; traceback.print_exc()
        return None

# Khởi tạo model khi start app
print("==> Bắt đầu khởi tạo model...", flush=True)
idcn_pipeline = initialize_idcn_model()
inpaint_pipeline = initialize_inpaint_model()
furniture_detection_model = initialize_furniture_detection()
day_to_dusk_pipeline, depth_controlnet = initialize_day_to_dusk_model()
lama_cleaner_model = initialize_lama_cleaner()
gfpgan_model = initialize_gfpgan()
realesrgan_model = initialize_realesrgan()

if idcn_pipeline is None:
    print("==> LỖI: Không thể khởi tạo IDCN model!", flush=True)
if inpaint_pipeline is None:
    print("==> LỖI: Không thể khởi tạo Inpaint model!", flush=True)
if furniture_detection_model is None:
    print("==> LỖI: Không thể khởi tạo Furniture Detection model!", flush=True)
if day_to_dusk_pipeline is None:
    print("==> LỖI: Không thể khởi tạo Day to Dusk model!", flush=True)
if lama_cleaner_model is None:
    print("==> LỖI: Không thể khởi tạo LaMa Cleaner model!", flush=True)
if gfpgan_model is None:
    print("==> LỖI: Không thể khởi tạo GFPGAN model!", flush=True)
if realesrgan_model is None:
    print("==> LỖI: Không thể khởi tạo RealESRGAN model!", flush=True)

# Kiểm tra các model chính
main_models_loaded = (idcn_pipeline is not None and inpaint_pipeline is not None)
if main_models_loaded:
    print("==> Các model chính đã được khởi tạo thành công!", flush=True)
else:
    print("==> CÓ LỖI: Một số model chính không thể khởi tạo!", flush=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(image_path):
    print("==> preprocess_image called", flush=True)
    print("image_path:", image_path, flush=True)
    image = cv2.imread(image_path)
    print("cv2.imread result:", image is not None, flush=True)
    if image is None:
        raise Exception("Cannot read image at " + image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Resize về kích thước nhỏ hơn để tiết kiệm bộ nhớ
    image = cv2.resize(image, (384, 384))
    
    # Tạo canny edge detection cho ControlNet
    low_threshold = 100
    high_threshold = 200
    canny_image = cv2.Canny(image, low_threshold, high_threshold)
    canny_image = canny_image[:, :, None]
    canny_image = np.concatenate([canny_image, canny_image, canny_image], axis=2)
    
    return Image.fromarray(canny_image)

def detect_furniture(image_path):
    """Phát hiện đồ đạc trong ảnh"""
    try:
        results = furniture_detection_model(image_path)
        furniture_masks = []
        
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Lấy tọa độ bounding box
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    # Tạo mask cho đồ đạc
                    mask = np.zeros((int(y2-y1), int(x2-x1)), dtype=np.uint8)
                    mask.fill(255)
                    furniture_masks.append({
                        'mask': mask,
                        'bbox': [int(x1), int(y1), int(x2), int(y2)]
                    })
        
        return furniture_masks
    except Exception as e:
        print(f"Error detecting furniture: {e}")
        return []

def create_furniture_mask(image_path):
    """Tạo mask cho đồ đạc cần thay thế"""
    try:
        # Đọc ảnh
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Sử dụng rembg để tách background
        input_image = Image.fromarray(image)
        output_image = remove(input_image)
        
        # Chuyển về numpy array
        output_array = np.array(output_image)
        
        # Tạo mask từ alpha channel
        if output_array.shape[2] == 4:  # Có alpha channel
            mask = output_array[:, :, 3]
        else:
            # Nếu không có alpha channel, tạo mask từ độ sáng
            gray = cv2.cvtColor(output_array, cv2.COLOR_RGB2GRAY)
            _, mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
        
        # Làm mịn mask
        mask = cv2.medianBlur(mask, 5)
        
        return Image.fromarray(mask)
    except Exception as e:
        print(f"Error creating furniture mask: {e}")
        return None

def generate_virtual_renovation(room_image_path, style_preference="modern"):
    """Tạo virtual renovation - thay thế đồ đạc cũ bằng đồ mới"""
    print("==> generate_virtual_renovation called", flush=True)
    
    if inpaint_pipeline is None:
        print("==> LỖI: Inpaint model chưa được khởi tạo!", flush=True)
        return None
    
    try:
        # Tạo mask cho đồ đạc cần thay thế
        mask_image = create_furniture_mask(room_image_path)
        if mask_image is None:
            print("==> LỖI: Không thể tạo mask!", flush=True)
            return None
        
        # Đọc ảnh gốc
        original_image = Image.open(room_image_path).convert("RGB")
        original_image = original_image.resize((384, 384))
        
        # Resize mask
        mask_image = mask_image.resize((384, 384))
        
        # Prompt cho thiết kế nội thất mới
        style_prompts = {
            "modern": "modern furniture, clean design, minimalist, contemporary style, high quality, detailed",
            "classic": "classic furniture, elegant design, traditional style, sophisticated, high quality, detailed",
            "scandinavian": "scandinavian furniture, light wood, clean lines, cozy, minimalist, high quality, detailed",
            "industrial": "industrial furniture, metal and wood, vintage elements, urban style, high quality, detailed",
            "luxury": "luxury furniture, premium materials, elegant design, sophisticated, high quality, detailed",
            "chinese": "chinese furniture, traditional asian design, elegant, zen elements, high quality, detailed"
        }
        
        prompt = style_prompts.get(style_preference, style_prompts["modern"])
        negative_prompt = "low quality, blurry, distorted, unrealistic, poor lighting, old furniture"
        
        # Generate image với inpaint
        result = inpaint_pipeline(
            prompt=prompt,
            image=original_image,
            mask_image=mask_image,
            negative_prompt=negative_prompt,
            num_inference_steps=20,
            guidance_scale=7.5,
            height=384,
            width=384
        )
        
        return result.images[0]
    
    except Exception as e:
        print(f"Error generating virtual renovation: {e}")
        import traceback
        traceback.print_exc()
        return None

def generate_day_to_dusk(image_path):
    """Chuyển đổi ảnh từ ngày sang hoàng hôn"""
    print("==> generate_day_to_dusk called", flush=True)
    
    if day_to_dusk_pipeline is None:
        print("==> LỖI: Day to Dusk model chưa được khởi tạo!", flush=True)
        return None
    
    try:
        # Đọc và tiền xử lý ảnh
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (512, 512))
        
        # Tạo depth map
        depth_detector = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        depth_detector = cv2.resize(depth_detector, (512, 512))
        
        # Prompt cho hoàng hôn
        prompt = "dusk, sunset, golden hour, warm lighting, dramatic sky, high quality, detailed"
        negative_prompt = "day, bright sunlight, low quality, blurry"
        
        # Generate image
        result = day_to_dusk_pipeline(
            prompt=prompt,
            image=Image.fromarray(depth_detector),
            negative_prompt=negative_prompt,
            num_inference_steps=20,
            guidance_scale=7.5,
            height=512,
            width=512
        )
        
        return result.images[0]
    
    except Exception as e:
        print(f"Error generating day to dusk: {e}")
        import traceback
        traceback.print_exc()
        return None

def remove_items_from_image(image_path, mask_coordinates):
    """Xóa các vật thể khỏi ảnh sử dụng LaMa"""
    print("==> remove_items_from_image called", flush=True)
    
    if lama_cleaner_model is None:
        print("==> LỖI: LaMa Cleaner model chưa được khởi tạo!", flush=True)
        return None
    
    try:
        # Đọc ảnh
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Tạo mask từ coordinates
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        for coords in mask_coordinates:
            x1, y1, x2, y2 = coords
            mask[y1:y2, x1:x2] = 255
        
        # Xử lý với LaMa
        result = lama_cleaner_model(image, mask)
        
        return Image.fromarray(result)
    
    except Exception as e:
        print(f"Error removing items: {e}")
        import traceback
        traceback.print_exc()
        return None

def enhance_image_quality(image_path):
    """Tăng cường chất lượng ảnh sử dụng GFPGAN và RealESRGAN"""
    print("==> enhance_image_quality called", flush=True)
    
    if gfpgan_model is None or realesrgan_model is None:
        print("==> LỖI: Enhancement models chưa được khởi tạo!", flush=True)
        return None
    
    try:
        # Đọc ảnh
        image = cv2.imread(image_path)
        
        # Tăng cường với RealESRGAN trước
        enhanced_image, _ = realesrgan_model.enhance(image)
        
        # Tăng cường face với GFPGAN
        _, _, enhanced_image = gfpgan_model.enhance(enhanced_image)
        
        return Image.fromarray(enhanced_image)
    
    except Exception as e:
        print(f"Error enhancing image: {e}")
        import traceback
        traceback.print_exc()
        return None

def generate_interior_design(room_image_path, style_preference="modern"):
    print("==> generate_interior_design called", flush=True)
    print("room_image_path:", room_image_path, flush=True)
    print("idcn_pipeline is None:", idcn_pipeline is None, flush=True)
    if idcn_pipeline is None:
        print("==> LỖI: Model chưa được khởi tạo!", flush=True)
        return None
    
    try:
        # Tiền xử lý ảnh
        control_image = preprocess_image(room_image_path)
        
        # Prompt cho thiết kế nội thất
        style_prompts = {
            "modern": "modern interior design, minimalist furniture, clean lines, neutral colors, contemporary style, high quality, detailed",
            "classic": "classic interior design, elegant furniture, traditional style, warm colors, sophisticated, high quality, detailed",
            "scandinavian": "scandinavian interior design, light wood furniture, white walls, natural light, cozy, minimalist, high quality, detailed",
            "industrial": "industrial interior design, exposed brick, metal furniture, vintage elements, urban style, high quality, detailed",
            "luxury": "luxury interior design, premium furniture, gold accents, marble surfaces, elegant, sophisticated, high quality, detailed",
            "chinese": "chinese interior design, traditional asian furniture, red and gold accents, oriental style, zen elements, bamboo, silk, high quality, detailed"
        }
        
        prompt = style_prompts.get(style_preference, style_prompts["modern"])
        negative_prompt = "low quality, blurry, distorted, unrealistic, poor lighting"
        
        # Generate image với kích thước nhỏ hơn
        result = idcn_pipeline(
            prompt=prompt,
            image=control_image,
            negative_prompt=negative_prompt,
            num_inference_steps=15,  # Giảm thêm số bước
            guidance_scale=7.0,
            controlnet_conditioning_scale=0.8,
            height=384,  # Kích thước nhỏ hơn
            width=384
        )
        
        return result.images[0]
    
    except Exception as e:
        print(f"Error generating interior design: {e}")
        import traceback
        traceback.print_exc()
        return None

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    model_status = {
        "idcn_model": "loaded" if idcn_pipeline is not None else "not_loaded",
        "inpaint_model": "loaded" if inpaint_pipeline is not None else "not_loaded",
        "furniture_detection_model": "loaded" if furniture_detection_model is not None else "not_loaded",
        "day_to_dusk_model": "loaded" if day_to_dusk_pipeline is not None else "not_loaded",
        "lama_cleaner_model": "loaded" if lama_cleaner_model is not None else "not_loaded",
        "gfpgan_model": "loaded" if gfpgan_model is not None else "not_loaded",
        "realesrgan_model": "loaded" if realesrgan_model is not None else "not_loaded"
    }
    
    main_models_loaded = (idcn_pipeline is not None and inpaint_pipeline is not None)
    
    return jsonify({
        "status": "healthy" if main_models_loaded else "partial",
        "message": "IDCN Interior Designer API is running",
        "model_status": model_status,
        "features": {
            "virtual_staging": idcn_pipeline is not None,
            "virtual_renovation": inpaint_pipeline is not None,
            "day_to_dusk": day_to_dusk_pipeline is not None,
            "item_removal": lama_cleaner_model is not None,
            "image_enhancement": (gfpgan_model is not None and realesrgan_model is not None)
        }
    })

@app.route('/api/reload-model', methods=['POST'])
def reload_model():
    """Reload model endpoint"""
    global idcn_pipeline
    try:
        print("==> Bắt đầu reload model...", flush=True)
        idcn_pipeline = initialize_idcn_model()
        if idcn_pipeline is not None:
            return jsonify({"success": True, "message": "Model reloaded successfully"})
        else:
            return jsonify({"success": False, "message": "Failed to reload model"}), 500
    except Exception as e:
        print(f"Error reloading model: {e}", flush=True)
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/system-info', methods=['GET'])
def get_system_info():
    """Get system information"""
    import psutil
    try:
        info = {
            "cpu_count": psutil.cpu_count(),
            "memory_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
            "memory_available_gb": round(psutil.virtual_memory().available / (1024**3), 2),
            "memory_percent": psutil.virtual_memory().percent,
            "cuda_available": torch.cuda.is_available(),
            "model_loaded": idcn_pipeline is not None
        }
        if torch.cuda.is_available():
            info["cuda_device_count"] = torch.cuda.device_count()
            info["cuda_device_name"] = torch.cuda.get_device_name(0)
        return jsonify(info)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/upload-room', methods=['POST'])
def upload_room():
    """Upload ảnh căn phòng trống"""
    try:
        if 'image' not in request.files:
            return jsonify({"error": "No image file"}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({"error": "No file selected"}), 400
        
        if not allowed_file(file.filename):
            return jsonify({"error": "Invalid file type"}), 400
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_id = str(uuid.uuid4())[:8]
        filename = f"room_{timestamp}_{file_id}.jpg"
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        
        file.save(filepath)
        
        return jsonify({
            "success": True,
            "file_id": file_id,
            "filename": filename,
            "message": "Room image uploaded successfully"
        })
    
    except Exception as e:
        print("Error in /api/generate-design:", e, flush=True)
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route('/api/generate-design', methods=['POST'])
def generate_design():
    print("==> /api/generate-design called", flush=True)
    data = request.get_json()
    print("data:", data, flush=True)
    filename = data.get('filename')
    style = data.get('style', 'modern')
    print("filename:", filename, "style:", style, flush=True)
    room_image_path = os.path.join(UPLOAD_FOLDER, filename)
    print("room_image_path:", room_image_path, "exists:", os.path.exists(room_image_path), flush=True)
    
    try:
        if not filename:
            return jsonify({"error": "Filename required"}), 400
        
        if not os.path.exists(room_image_path):
            return jsonify({"error": "Room image not found"}), 404
        
        # Kiểm tra model trước khi generate
        if idcn_pipeline is None:
            return jsonify({"error": "Model not loaded. Please try again later or contact administrator."}), 503
        
        # Tạo thiết kế nội thất
        result_image = generate_interior_design(room_image_path, style)
        
        if result_image is None:
            return jsonify({"error": "Failed to generate interior design. Model may not be properly loaded."}), 500
        
        # Lưu kết quả
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        result_filename = f"design_{timestamp}_{filename}"
        result_path = os.path.join(RESULT_FOLDER, result_filename)
        result_image.save(result_path)
        
        # Convert to base64 để gửi về frontend
        buffered = io.BytesIO()
        result_image.save(buffered, format="JPEG")
        img_str = base64.b64encode(buffered.getvalue()).decode()
        
        return jsonify({
            "success": True,
            "result_image": img_str,
            "result_filename": result_filename,
            "style": style,
            "message": "Interior design generated successfully"
        })
    
    except Exception as e:
        print("Error in /api/generate-design:", e, flush=True)
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route('/api/result/<filename>', methods=['GET'])
def get_result_image(filename):
    """Lấy ảnh kết quả"""
    try:
        filepath = os.path.join(RESULT_FOLDER, filename)
        if os.path.exists(filepath):
            return send_file(filepath, mimetype='image/jpeg')
        else:
            return jsonify({"error": "Result image not found"}), 404
    except Exception as e:
        print("Error in /api/generate-design:", e, flush=True)
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route('/api/styles', methods=['GET'])
def get_available_styles():
    """Lấy danh sách các style có sẵn"""
    styles = [
        {"id": "modern", "name": "Modern", "description": "Thiết kế hiện đại, tối giản"},
        {"id": "classic", "name": "Classic", "description": "Thiết kế cổ điển, thanh lịch"},
        {"id": "scandinavian", "name": "Scandinavian", "description": "Thiết kế Bắc Âu, ấm cúng"},
        {"id": "industrial", "name": "Industrial", "description": "Thiết kế công nghiệp, đô thị"},
        {"id": "luxury", "name": "Luxury", "description": "Thiết kế sang trọng, cao cấp"},
        {"id": "chinese", "name": "Chinese", "description": "Thiết kế Trung Hoa truyền thống"}
    ]
    return jsonify(styles)

@app.route('/api/generate-renovation', methods=['POST'])
def generate_renovation():
    """API endpoint cho virtual renovation"""
    print("==> /api/generate-renovation called", flush=True)
    data = request.get_json()
    print("data:", data, flush=True)
    filename = data.get('filename')
    style = data.get('style', 'modern')
    print("filename:", filename, "style:", style, flush=True)
    room_image_path = os.path.join(UPLOAD_FOLDER, filename)
    print("room_image_path:", room_image_path, "exists:", os.path.exists(room_image_path), flush=True)
    
    try:
        if not filename:
            return jsonify({"error": "Filename required"}), 400
        
        if not os.path.exists(room_image_path):
            return jsonify({"error": "Room image not found"}), 404
        
        # Kiểm tra model trước khi generate
        if inpaint_pipeline is None:
            return jsonify({"error": "Renovation model not loaded. Please try again later or contact administrator."}), 503
        
        # Tạo virtual renovation
        result_image = generate_virtual_renovation(room_image_path, style)
        
        if result_image is None:
            return jsonify({"error": "Failed to generate virtual renovation. Model may not be properly loaded."}), 500
        
        # Lưu kết quả
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        result_filename = f"renovation_{timestamp}_{filename}"
        result_path = os.path.join(RESULT_FOLDER, result_filename)
        result_image.save(result_path)
        
        # Convert to base64 để gửi về frontend
        buffered = io.BytesIO()
        result_image.save(buffered, format="JPEG")
        img_str = base64.b64encode(buffered.getvalue()).decode()
        
        return jsonify({
            "success": True,
            "result_image": img_str,
            "result_filename": result_filename,
            "style": style,
            "message": "Virtual renovation generated successfully"
        })
    
    except Exception as e:
        print("Error in /api/generate-renovation:", e, flush=True)
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route('/api/day-to-dusk', methods=['POST'])
def day_to_dusk():
    """API endpoint cho day to dusk conversion"""
    print("==> /api/day-to-dusk called", flush=True)
    data = request.get_json()
    filename = data.get('filename')
    
    try:
        if not filename:
            return jsonify({"error": "Filename required"}), 400
        
        room_image_path = os.path.join(UPLOAD_FOLDER, filename)
        if not os.path.exists(room_image_path):
            return jsonify({"error": "Image not found"}), 404
        
        if day_to_dusk_pipeline is None:
            return jsonify({"error": "Day to Dusk model not loaded"}), 503
        
        result_image = generate_day_to_dusk(room_image_path)
        
        if result_image is None:
            return jsonify({"error": "Failed to generate day to dusk conversion"}), 500
        
        # Lưu kết quả
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        result_filename = f"day_to_dusk_{timestamp}_{filename}"
        result_path = os.path.join(RESULT_FOLDER, result_filename)
        result_image.save(result_path)
        
        # Convert to base64
        buffered = io.BytesIO()
        result_image.save(buffered, format="JPEG")
        img_str = base64.b64encode(buffered.getvalue()).decode()
        
        return jsonify({
            "success": True,
            "result_image": img_str,
            "result_filename": result_filename,
            "message": "Day to dusk conversion completed successfully"
        })
    
    except Exception as e:
        print("Error in /api/day-to-dusk:", e, flush=True)
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route('/api/remove-items', methods=['POST'])
def remove_items():
    """API endpoint cho item removal"""
    print("==> /api/remove-items called", flush=True)
    data = request.get_json()
    filename = data.get('filename')
    mask_coordinates = data.get('mask_coordinates', [])
    
    try:
        if not filename:
            return jsonify({"error": "Filename required"}), 400
        
        if not mask_coordinates:
            return jsonify({"error": "Mask coordinates required"}), 400
        
        room_image_path = os.path.join(UPLOAD_FOLDER, filename)
        if not os.path.exists(room_image_path):
            return jsonify({"error": "Image not found"}), 404
        
        if lama_cleaner_model is None:
            return jsonify({"error": "LaMa Cleaner model not loaded"}), 503
        
        result_image = remove_items_from_image(room_image_path, mask_coordinates)
        
        if result_image is None:
            return jsonify({"error": "Failed to remove items"}), 500
        
        # Lưu kết quả
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        result_filename = f"item_removal_{timestamp}_{filename}"
        result_path = os.path.join(RESULT_FOLDER, result_filename)
        result_image.save(result_path)
        
        # Convert to base64
        buffered = io.BytesIO()
        result_image.save(buffered, format="JPEG")
        img_str = base64.b64encode(buffered.getvalue()).decode()
        
        return jsonify({
            "success": True,
            "result_image": img_str,
            "result_filename": result_filename,
            "message": "Items removed successfully"
        })
    
    except Exception as e:
        print("Error in /api/remove-items:", e, flush=True)
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route('/api/enhance-image', methods=['POST'])
def enhance_image():
    """API endpoint cho image enhancement"""
    print("==> /api/enhance-image called", flush=True)
    data = request.get_json()
    filename = data.get('filename')
    
    try:
        if not filename:
            return jsonify({"error": "Filename required"}), 400
        
        room_image_path = os.path.join(UPLOAD_FOLDER, filename)
        if not os.path.exists(room_image_path):
            return jsonify({"error": "Image not found"}), 404
        
        if gfpgan_model is None or realesrgan_model is None:
            return jsonify({"error": "Enhancement models not loaded"}), 503
        
        result_image = enhance_image_quality(room_image_path)
        
        if result_image is None:
            return jsonify({"error": "Failed to enhance image"}), 500
        
        # Lưu kết quả
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        result_filename = f"enhanced_{timestamp}_{filename}"
        result_path = os.path.join(RESULT_FOLDER, result_filename)
        result_image.save(result_path)
        
        # Convert to base64
        buffered = io.BytesIO()
        result_image.save(buffered, format="JPEG")
        img_str = base64.b64encode(buffered.getvalue()).decode()
        
        return jsonify({
            "success": True,
            "result_image": img_str,
            "result_filename": result_filename,
            "message": "Image enhanced successfully"
        })
    
    except Exception as e:
        print("Error in /api/enhance-image:", e, flush=True)
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.errorhandler(Exception)
def handle_exception(e):
    import traceback
    print("Global error:", e, flush=True)
    traceback.print_exc()
    return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000) 