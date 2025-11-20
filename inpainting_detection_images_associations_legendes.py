import cv2
import layoutparser as lp
import matplotlib.pyplot as plt
import numpy as np
import os
from skimage.filters import threshold_otsu
from scipy.stats import entropy
import re
import json
import pytesseract

# Fonction d'inpainting
def perform_inpainting(image_path, output_path, langue_ocr='fra'):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image non trouvée : {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    custom_config = r'--oem 3 --psm 11'
    boxes = pytesseract.image_to_boxes(gray, config=custom_config, lang=langue_ocr)

    mask = np.zeros_like(gray)
    h = gray.shape[0]
    for b in boxes.splitlines():
        b = b.split()
        if len(b) >= 5:
            x, y, x2, y2 = int(b[1]), int(b[2]), int(b[3]), int(b[4])
            y1, y2 = h - y2, h - y
            cv2.rectangle(mask, (x, y1), (x2, y2), 255, -1)

    image_clean = cv2.inpaint(image, mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
    cv2.imwrite(output_path, image_clean)
    print(f"Image sans texte enregistrée : {output_path}")

# Paramètres
image_path = "np_guerreillustree_191812_09.jpg"
inpainted_path = "inpainted_image.jpg"

# Suppression du texte
perform_inpainting(image_path, inpainted_path)

# Chargement de l'image nettoyée
image = cv2.imread(inpainted_path)
if image is None:
    raise FileNotFoundError(f"Image non trouvée : {inpainted_path}")
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Chargement du modèle PubLayNet
model = lp.Detectron2LayoutModel(
    config_path="lp://PubLayNet/faster_rcnn_R_50_FPN_3x/config",
    model_path="/home/alain/models/layoutparser/model_final.pth",
    label_map={0: "Text", 1: "Title", 2: "List", 3: "Table", 4: "Figure"},
    extra_config=["MODEL.ROI_HEADS.SCORE_THRESH_TEST", 0.0005],
)

# Prédiction
layout = model.detect(image)
layout_with_area = [(b, b.block.width * b.block.height) for b in layout]
layout_with_area.sort(key=lambda x: x[1])

n = len(layout_with_area)
upper_bound = int(n * 0.70)
image_height, image_width = image.shape[:2]
image_area = image_width * image_height

def is_valid_block(block, image_width, image_height, image_area):
    w = block.block.width
    h = block.block.height
    area = w * h
    aspect_ratio = w / h if h != 0 else 0
    area_ratio = area / image_area

    if area_ratio > 0.4:
        return False
    if aspect_ratio > 4 and h > image_height / 10:
        return False
    if aspect_ratio > 3 and h > image_height / 3:
        return False
    if w > image_width * 0.85 and h > image_height * 0.25:
        return False
    if h > image_height * 0.85 and w > image_width * 0.2:
        return False
    if block.block.y_1 > image_height * 0.75 and w > image_width * 0.7 and h > image_height * 0.1:
        return False
    if block.block.y_2 < image_height * 0.25 and w > image_width * 0.7 and h > image_height * 0.1:
        return False
    if w > image_width * 0.8 and h > image_height * 0.2:
        return False
    if block.block.y_1 > image_height * 0.65 and w > image_width * 0.8 and h > image_height * 0.15:
        return False
    if block.block.y_2 < image_height * 0.4 and w > image_width * 0.95 and h > image_height * 0.3:
        return False
    if block.block.x_1 > image_width * 0.85 and h > image_height * 0.4:
        return False
    if block.block.x_2 < image_width * 0.15 and h > image_height * 0.4:
        return False
    if block.block.y_1 > image_height * 0.85 and w > image_width * 0.4:
        return False
    if block.block.y_2 < image_height * 0.15 and w > image_width * 0.4:
        return False
    if (block.block.x_1 < image_width * 0.05 or block.block.x_2 > image_width * 0.95) and h > image_height * 0.7:
        return False
    if (block.block.y_1 < image_height * 0.05 or block.block.y_2 > image_height * 0.95) and w > image_width * 0.7:
        return False
    if block.block.y_2 < image_height * 0.5:
        if 0.5 < aspect_ratio < 2.5 and area_ratio > 0.03:
            return True
    return True

filtered_layout = [block for block, _ in layout_with_area[:upper_bound] if is_valid_block(block, image_width, image_height, image_area)]

def is_inside(inner, outer):
    return (
        inner.block.x_1 >= outer.block.x_1 and
        inner.block.y_1 >= outer.block.y_1 and
        inner.block.x_2 <= outer.block.x_2 and
        inner.block.y_2 <= outer.block.y_2
    )

dominant_blocks = [b for b in filtered_layout if b.block.height > image_height / 15]
final_filtered_layout = []
for block in filtered_layout:
    if any(is_inside(block, dom) for dom in dominant_blocks if block != dom):
        continue
    final_filtered_layout.append(block)

def compute_iou(box1, box2):
    x1 = max(box1.x_1, box2.x_1)
    y1 = max(box1.y_1, box2.y_1)
    x2 = min(box1.x_2, box2.x_2)
    y2 = min(box1.y_2, box2.y_2)
    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    box1_area = (box1.x_2 - box1.x_1) * (box1.y_2 - box1.y_1)
    box2_area = (box2.x_2 - box2.x_1) * (box2.y_2 - box2.y_1)
    union_area = box1_area + box2_area - inter_area
    return inter_area / union_area if union_area > 0 else 0

def merge_overlapping_blocks(blocks, iou_thresh=0.05):
    merged = []
    used = [False] * len(blocks)
    for i, block1 in enumerate(blocks):
        if used[i]:
            continue
        x1, y1, x2, y2 = block1.block.coordinates
        for j, block2 in enumerate(blocks[i+1:], i+1):
            if used[j]:
                continue
            if compute_iou(block1.block, block2.block) > iou_thresh:
                x1 = min(x1, block2.block.x_1)
                y1 = min(y1, block2.block.y_1)
                x2 = max(x2, block2.block.x_2)
                y2 = max(y2, block2.block.y_2)
                used[j] = True
        used[i] = True
        merged.append(lp.Layout([lp.TextBlock(lp.Rectangle(x1, y1, x2, y2))])[0])
    return merged

merged_layout = merge_overlapping_blocks(final_filtered_layout)

# === Dossiers de sortie ===
os.makedirs("blocs_visuels", exist_ok=True)
os.makedirs("blocs_legendes", exist_ok=True)

entropies = []
cropped_blocks = []
for idx, block in enumerate(merged_layout):
    x1, y1, x2, y2 = map(int, block.block.coordinates)
    cropped = image[y1:y2, x1:x2]
    gray = cv2.cvtColor(cropped, cv2.COLOR_RGB2GRAY)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    hist_norm = hist / (hist.sum() + 1e-8)
    hist_entropy = entropy(hist_norm, base=2)
    entropies.append(hist_entropy)
    cropped_blocks.append((idx, cropped, hist_entropy))

otsu_thresh = threshold_otsu(np.array(entropies))

for idx, cropped, e in cropped_blocks:
    x1, y1, x2, y2 = map(int, merged_layout[idx].block.coordinates)
    width, height = x2 - x1, y2 - y1
    if e >= otsu_thresh:
        out_path = f"blocs_visuels/block_{idx}_x{x1}_y{y1}_w{width}_h{height}_image.jpg"
    else:
        out_path = f"blocs_legendes/block_{idx}_x{x1}_y{y1}_w{width}_h{height}_legende.jpg"
    cv2.imwrite(out_path, cv2.cvtColor(cropped, cv2.COLOR_RGB2BGR))

# Affichage final
image_with_boxes = lp.draw_box(image, merged_layout)
plt.figure(figsize=(12, 10))
plt.imshow(image_with_boxes)
plt.axis("off")
plt.title("Blocs fusionnés")
plt.savefig("output_layout_merged.png", dpi=300)

# Mapping image-légende
dir_images = "blocs_visuels"
dir_legendes = "blocs_legendes"
pattern = re.compile(r"block_(\d+)_x(\d+)_y(\d+)_w(\d+)_h(\d+)_(image|legende)\.jpg")

def parse_filename(filename):
    m = pattern.match(filename)
    if not m:
        return None
    idx, x, y, w, h, typ = m.groups()
    return {
        "idx": int(idx), "x": int(x), "y": int(y), "w": int(w), "h": int(h),
        "type": typ, "filename": filename
    }

images = [parse_filename(f) for f in os.listdir(dir_images) if parse_filename(f)]
legendes = [parse_filename(f) for f in os.listdir(dir_legendes) if parse_filename(f)]

def center_coords(block):
    return np.array([block["x"] + block["w"] / 2, block["y"] + block["h"] / 2])

associations = {img["filename"]: [] for img in images}

for lg in legendes:
    c_lg = center_coords(lg)
    min_dist = float('inf')
    closest_img = None
    for img in images:
        c_img = center_coords(img)
        dy = c_lg[1] - c_img[1]
        dx = c_lg[0] - c_img[0]
        if dy < 0:
            continue
        dist = np.sqrt(dx**2 + dy**2)
        if dist < min_dist:
            min_dist = dist
            closest_img = img
    if closest_img:
        associations[closest_img["filename"]].append(lg["filename"])

with open("associations_images_legendes.json", "w", encoding="utf-8") as f:
    json.dump(associations, f, indent=4, ensure_ascii=False)

print("Mapping sauvegardé dans associations_images_legendes.json")
