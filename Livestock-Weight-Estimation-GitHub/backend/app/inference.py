import torch
import torchvision.transforms as T
import numpy as np
from PIL import Image
from .models import load_segmentation_model, load_weight_model
from .feature_extractor import extract_features_from_mask

SEG_MODEL = load_segmentation_model()
WEIGHT_MODEL = load_weight_model()

_transform = T.Compose([
    T.ToTensor(),
    T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

def run_inference(pil_img: Image.Image, ref_object_size_cm: float = None):
    img_t = _transform(pil_img).unsqueeze(0)
    SEG_MODEL.eval()
    with torch.no_grad():
        out = SEG_MODEL(img_t)['out'][0]
        mask = out.argmax(0).cpu().numpy().astype(np.uint8)
    feat = extract_features_from_mask(mask)
    if ref_object_size_cm and feat.get('ref_pixel_length',0)>0:
        px2cm = ref_object_size_cm / feat['ref_pixel_length']
    else:
        px2cm = 0.5
    converted = {}
    for k,v in feat.items():
        if isinstance(v, (int,float)) and k.endswith('_px'):
            converted[k] = v * px2cm
        else:
            converted[k] = v
    feature_vector = np.array([
        converted.get('mask_area_px',0),
        converted.get('body_length_px',0),
        converted.get('body_height_px',0),
        converted.get('aspect_ratio',0)
    ], dtype=np.float32)
    WEIGHT_MODEL.eval()
    with torch.no_grad():
        inp = torch.from_numpy(feature_vector).unsqueeze(0)
        pred = WEIGHT_MODEL(inp).cpu().numpy().squeeze().item()
    return {
        'weight_kg': float(pred),
        'features': converted,
    }
