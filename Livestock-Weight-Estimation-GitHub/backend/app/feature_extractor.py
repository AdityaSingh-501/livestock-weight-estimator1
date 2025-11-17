import numpy as np
from scipy import ndimage

def extract_features_from_mask(mask):
    bin_mask = (mask>0).astype(np.uint8)
    labeled, n = ndimage.label(bin_mask)
    if n==0:
        return {'mask_area_px':0,'body_length_px':0,'body_height_px':0,'aspect_ratio':0,'ref_pixel_length':0}
    counts = ndimage.sum(bin_mask, labeled, range(1, n+1))
    largest = (np.argmax(counts)+1)
    animal_mask = (labeled==largest).astype(np.uint8)
    ys, xs = np.where(animal_mask)
    minx, maxx = xs.min(), xs.max()
    miny, maxy = ys.min(), ys.max()
    body_length = maxx-minx
    body_height = maxy-miny
    area = animal_mask.sum()
    aspect = float(body_length)/(body_height+1e-6)
    return {'mask_area_px':int(area), 'body_length_px':int(body_length), 'body_height_px':int(body_height), 'aspect_ratio':aspect, 'ref_pixel_length':int(body_length)}
