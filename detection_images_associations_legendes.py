import cv2
import layoutparser as lp
import matplotlib.pyplot as plt
import numpy as np
import os
from skimage.filters import threshold_otsu
from scipy.stats import entropy
import re
import json

# === Paramètres ===
image_path = "guerre_illustree/data/191812/pages/jpg/np_guerreillustree_191812_24.jpg"

# === Chargement de l'image ===
image = cv2.imread(image_path)
if image is None:
    raise FileNotFoundError(f"Image non trouvée : {image_path}")
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# === Chargement du modèle PubLayNet ===
model = lp.Detectron2LayoutModel(
    config_path="lp://PubLayNet/faster_rcnn_R_50_FPN_3x/config",
    model_path="model_final.pth",
    label_map={0: "Text", 1: "Title", 2: "List", 3: "Table", 4: "Figure"},
    extra_config=["MODEL.ROI_HEADS.SCORE_THRESH_TEST", 0.0005],
)

# === Prédiction ===
layout = model.detect(image)

# === Surface des blocs ===
layout_with_area = [(b, b.block.width * b.block.height) for b in layout]
layout_with_area.sort(key=lambda x: x[1])

# === Seuils sur les tailles ===
n = len(layout_with_area)
upper_bound = int(n * 0.70)
image_height, image_width = image.shape[:2]
image_area = image_width * image_height

# === Filtres personnalisés ===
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

# === Filtrage ===
filtered_layout = []
for block, _ in layout_with_area[:upper_bound]:
    if is_valid_block(block, image_width, image_height, image_area):
        filtered_layout.append(block)

# === Suppression des blocs imbriqués ===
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

# === Fusion des blocs chevauchants ===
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


# === Répertoires de sortie ===
output_dir_images = "blocs_visuels"
output_dir_legendes = "blocs_legendes"
os.makedirs(output_dir_images, exist_ok=True)
os.makedirs(output_dir_legendes, exist_ok=True)

# === Analyse entropie pour chaque bloc fusionné ===
entropies = []
cropped_blocks = []

for idx, block in enumerate(merged_layout):
    x1, y1, x2, y2 = map(int, block.block.coordinates)
    cropped = image[y1:y2, x1:x2]

    # Convertir en niveaux de gris
    gray = cv2.cvtColor(cropped, cv2.COLOR_RGB2GRAY)

    # Histogramme normalisé
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    hist_norm = hist / (hist.sum() + 1e-8)

    # Entropie de l'histogramme
    hist_entropy = entropy(hist_norm, base=2)
    entropies.append(hist_entropy)
    cropped_blocks.append((idx, cropped, hist_entropy))

# === Seuil automatique avec Otsu ===
otsu_thresh = threshold_otsu(np.array(entropies))
print(f"Seuil Otsu d'entropie : {otsu_thresh:.3f}")

# === Sauvegarde selon classification
for idx, cropped, e in cropped_blocks:
    x1, y1, x2, y2 = map(int, merged_layout[idx].block.coordinates)
    width = x2 - x1
    height = y2 - y1

    if e >= otsu_thresh:
        filename = f"block_{idx}_x{x1}_y{y1}_w{width}_h{height}_image.jpg"
        output_path = os.path.join(output_dir_images, filename)
        print(f"[Image] Bloc {idx} (entropie={e:.2f}) → {output_path}")
    else:
        filename = f"block_{idx}_x{x1}_y{y1}_w{width}_h{height}_legende.jpg"
        output_path = os.path.join(output_dir_legendes, filename)
        print(f"[Légende] Bloc {idx} (entropie={e:.2f}) → {output_path}")

    cv2.imwrite(output_path, cv2.cvtColor(cropped, cv2.COLOR_RGB2BGR))




# === Affichage final de l'image annotée ===
image_with_merged_boxes = lp.draw_box(image, merged_layout)
plt.figure(figsize=(12, 10))
plt.imshow(image_with_merged_boxes)
plt.axis("off")
plt.title("Blocs fusionnés")
plt.savefig("output_layout_merged.png", dpi=300)
print("Image finale sauvegardée dans output_layout_merged.png")


# Dossiers
dir_images = "blocs_visuels"
dir_legendes = "blocs_legendes"

# Regex pour extraire les infos de nom de fichier
pattern = re.compile(r"block_(\d+)_x(\d+)_y(\d+)_w(\d+)_h(\d+)_(image|legende)\.jpg")

def parse_filename(filename):
    m = pattern.match(filename)
    if not m:
        return None
    idx, x, y, w, h, typ = m.groups()
    return {
        "idx": int(idx),
        "x": int(x),
        "y": int(y),
        "w": int(w),
        "h": int(h),
        "type": typ,
        "filename": filename
    }

# Charger les blocs images et légendes avec leurs coordonnées
images = [parse_filename(f) for f in os.listdir(dir_images)]
legendes = [parse_filename(f) for f in os.listdir(dir_legendes)]

images = [img for img in images if img is not None]
legendes = [lg for lg in legendes if lg is not None]

# Fonction distance entre centres de blocs (euclidienne)
def center_coords(block):
    cx = block["x"] + block["w"] / 2
    cy = block["y"] + block["h"] / 2
    return np.array([cx, cy])

# Association légendes → images
associations = {img["filename"]: [] for img in images}

for lg in legendes:
    c_lg = center_coords(lg)

    min_dist = float('inf')
    closest_img = None
    for img in images:
        c_img = center_coords(img)
        dy = c_lg[1] - c_img[1]  # positive if image is above the legend
        dx = c_lg[0] - c_img[0]
        if dy < 0:
            continue  # ignore images below the legend
        dist = np.sqrt(dx**2 + dy**2)
        if dist < min_dist:
            min_dist = dist
            closest_img = img

    if closest_img:
        associations[closest_img["filename"]].append(lg["filename"])

# Sauvegarde dans un fichier JSON
output_json_path = "associations_images_legendes.json"
with open(output_json_path, "w", encoding="utf-8") as f:
    json.dump(associations, f, indent=4, ensure_ascii=False)

print(f"Mapping sauvegardé dans {output_json_path}")

# === Code d'évaluation des associations légende-image ===
# À ajouter à la fin du fichier detection_images_associations_legendes.py

import pandas as pd
from typing import Dict, List, Tuple
import re

def get_ground_truth_associations(excel_path: str, page_number: int) -> Dict[int, str]:
    """
    Extrait les associations photo-légende depuis le fichier Excel
    Retourne un dictionnaire {num_photo: legende}
    """
    try:
        df = pd.read_excel(excel_path)
        # Filtrer les données pour la page spécifiée
        page_data = df[df['num page'] == page_number]
        
        associations_gt = {}
        for _, row in page_data.iterrows():
            if pd.notna(row['num photo']) and row['num photo'] != '/':
                photo_num = int(row['num photo'])
                legende = row['legende'] if pd.notna(row['legende']) else 'Pas de légende'
                associations_gt[photo_num] = legende
        
        return associations_gt
    
    except Exception as e:
        print(f"Erreur lors de la lecture du fichier Excel : {e}")
        return {}

def normalize_text(text: str) -> str:
    """
    Normalise le texte pour la comparaison (supprime ponctuation, espaces, etc.)
    """
    if not text:
        return ""
    
    # Convertir en minuscules
    text = text.lower()
    
    # Supprimer la ponctuation et caractères spéciaux
    text = re.sub(r'[^\w\s]', ' ', text)
    
    # Supprimer les espaces multiples
    text = re.sub(r'\s+', ' ', text)
    
    # Supprimer les espaces en début/fin
    text = text.strip()
    
    return text

def compute_text_similarity(text1: str, text2: str) -> float:
    """
    Calcule la similarité entre deux textes (Jaccard similarity sur les mots)
    """
    words1 = set(normalize_text(text1).split())
    words2 = set(normalize_text(text2).split())
    
    if not words1 and not words2:
        return 1.0
    if not words1 or not words2:
        return 0.0
    
    intersection = words1.intersection(words2)
    union = words1.union(words2)
    
    return len(intersection) / len(union)

def extract_legend_text_from_image(legend_image_path: str) -> str:
    """
    Extrait le texte d'une image de légende en utilisant OCR
    Cette fonction doit être adaptée selon votre méthode d'extraction de texte
    """
    # Placeholder - vous devrez implémenter l'OCR ici
    # Par exemple avec pytesseract, EasyOCR, ou votre méthode préférée
    
    try:
        import pytesseract
        from PIL import Image
        
        # Charger l'image
        img = Image.open(legend_image_path)
        
        # Extraire le texte avec OCR
        text = pytesseract.image_to_string(img, lang='fra')  # Français
        
        return text.strip()
    
    except ImportError:
        print("PyTesseract non installé. Retour d'un texte placeholder.")
        return f"texte_extrait_de_{os.path.basename(legend_image_path)}"
    except Exception as e:
        print(f"Erreur OCR pour {legend_image_path}: {e}")
        return f"erreur_ocr_{os.path.basename(legend_image_path)}"

def evaluate_associations(detected_associations: Dict[str, List[str]], 
                         gt_associations: Dict[int, str],
                         dir_legendes: str,
                         similarity_threshold: float = 0.3) -> Dict:
    """
    Évalue la qualité des associations détectées par rapport à la vérité terrain
    """
    results = {
        'correct_associations': [],
        'incorrect_associations': [],
        'missing_associations': [],
        'extra_associations': [],
        'statistics': {}
    }
    
    # Extraire le texte des légendes détectées
    detected_legends_with_text = {}
    for img_file, legend_files in detected_associations.items():
        for legend_file in legend_files:
            legend_path = os.path.join(dir_legendes, legend_file)
            if os.path.exists(legend_path):
                legend_text = extract_legend_text_from_image(legend_path)
                detected_legends_with_text[legend_file] = legend_text
    
    # Comparer avec la vérité terrain
    used_gt_associations = set()
    
    for img_file, legend_files in detected_associations.items():
        if not legend_files:
            continue
        
        # Pour chaque association détectée, trouver la meilleure correspondance GT
        for legend_file in legend_files:
            if legend_file not in detected_legends_with_text:
                continue
                
            detected_text = detected_legends_with_text[legend_file]
            
            best_match = None
            best_similarity = 0
            best_photo_num = None
            
            # Chercher la meilleure correspondance dans la vérité terrain
            for photo_num, gt_legend in gt_associations.items():
                if photo_num in used_gt_associations:
                    continue
                
                similarity = compute_text_similarity(detected_text, gt_legend)
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_match = gt_legend
                    best_photo_num = photo_num
            
            # Évaluer la qualité de l'association
            if best_similarity >= similarity_threshold and best_match:
                results['correct_associations'].append({
                    'image_file': img_file,
                    'legend_file': legend_file,
                    'detected_text': detected_text,
                    'gt_photo_num': best_photo_num,
                    'gt_legend': best_match,
                    'similarity': best_similarity
                })
                used_gt_associations.add(best_photo_num)
            else:
                results['incorrect_associations'].append({
                    'image_file': img_file,
                    'legend_file': legend_file,
                    'detected_text': detected_text,
                    'best_gt_match': best_match,
                    'best_similarity': best_similarity,
                    'reason': 'low_similarity' if best_match else 'no_match'
                })
    
    # Identifier les associations manquées
    for photo_num, gt_legend in gt_associations.items():
        if photo_num not in used_gt_associations:
            results['missing_associations'].append({
                'photo_num': photo_num,
                'gt_legend': gt_legend
            })
    
    # Calculer les statistiques
    correct = len(results['correct_associations'])
    incorrect = len(results['incorrect_associations'])
    missing = len(results['missing_associations'])
    total_gt = len(gt_associations)
    total_detected = sum(len(legends) for legends in detected_associations.values())
    
    precision = correct / (correct + incorrect) if (correct + incorrect) > 0 else 0
    recall = correct / total_gt if total_gt > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    results['statistics'] = {
        'correct_associations': correct,
        'incorrect_associations': incorrect,
        'missing_associations': missing,
        'total_gt_associations': total_gt,
        'total_detected_associations': total_detected,
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score
    }
    
    return results

def print_evaluation_results(eval_results: Dict):
    """
    Affiche les résultats d'évaluation de manière formatée
    """
    stats = eval_results['statistics']
    
    print(f"\n{'='*60}")
    print(f"=== ÉVALUATION DES ASSOCIATIONS LÉGENDE-IMAGE ===")
    print(f"{'='*60}")
    
    print(f"\nSTATISTIQUES GLOBALES:")
    print(f"- Associations correctes     : {stats['correct_associations']}")
    print(f"- Associations incorrectes   : {stats['incorrect_associations']}")
    print(f"- Associations manquées      : {stats['missing_associations']}")
    print(f"- Total vérité terrain       : {stats['total_gt_associations']}")
    print(f"- Total détections           : {stats['total_detected_associations']}")
    
    print(f"\nMÉTRIQUES DE PERFORMANCE:")
    print(f"- Précision                  : {stats['precision']:.3f}")
    print(f"- Rappel                     : {stats['recall']:.3f}")
    print(f"- F1-Score                   : {stats['f1_score']:.3f}")
    
    # Détails des associations correctes
    if eval_results['correct_associations']:
        print(f"\n=== ASSOCIATIONS CORRECTES ({len(eval_results['correct_associations'])}) ===")
        for i, assoc in enumerate(eval_results['correct_associations'], 1):
            print(f"{i}. Image: {assoc['image_file']}")
            print(f"   Légende: {assoc['legend_file']}")
            print(f"   Texte détecté: {assoc['detected_text'][:100]}...")
            print(f"   Vérité terrain: {assoc['gt_legend'][:100]}...")
            print(f"   Similarité: {assoc['similarity']:.3f}")
            print()
    
    # Détails des associations incorrectes
    if eval_results['incorrect_associations']:
        print(f"\n=== ASSOCIATIONS INCORRECTES ({len(eval_results['incorrect_associations'])}) ===")
        for i, assoc in enumerate(eval_results['incorrect_associations'], 1):
            print(f"{i}. Image: {assoc['image_file']}")
            print(f"   Légende: {assoc['legend_file']}")
            print(f"   Texte détecté: {assoc['detected_text'][:100]}...")
            if assoc['best_gt_match']:
                print(f"   Meilleure correspondance GT: {assoc['best_gt_match'][:100]}...")
                print(f"   Similarité: {assoc['best_similarity']:.3f}")
            print(f"   Raison: {assoc['reason']}")
            print()
    
    # Associations manquées
    if eval_results['missing_associations']:
        print(f"\n=== ASSOCIATIONS MANQUÉES ({len(eval_results['missing_associations'])}) ===")
        for i, assoc in enumerate(eval_results['missing_associations'], 1):
            print(f"{i}. Photo {assoc['photo_num']}: {assoc['gt_legend'][:100]}...")

def save_evaluation_report(eval_results: Dict, page_number: int, output_path: str):
    """
    Sauvegarde un rapport détaillé d'évaluation
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        stats = eval_results['statistics']
        
        f.write(f"RAPPORT D'ÉVALUATION DES ASSOCIATIONS - PAGE {page_number}\n")
        f.write("="*70 + "\n\n")
        
        f.write("STATISTIQUES GLOBALES:\n")
        f.write(f"- Associations correctes     : {stats['correct_associations']}\n")
        f.write(f"- Associations incorrectes   : {stats['incorrect_associations']}\n")
        f.write(f"- Associations manquées      : {stats['missing_associations']}\n")
        f.write(f"- Total vérité terrain       : {stats['total_gt_associations']}\n")
        f.write(f"- Total détections           : {stats['total_detected_associations']}\n\n")
        
        f.write("MÉTRIQUES DE PERFORMANCE:\n")
        f.write(f"- Précision                  : {stats['precision']:.3f}\n")
        f.write(f"- Rappel                     : {stats['recall']:.3f}\n")
        f.write(f"- F1-Score                   : {stats['f1_score']:.3f}\n\n")
        
        # Détails complets
        f.write("DÉTAILS DES ASSOCIATIONS CORRECTES:\n")
        f.write("-" * 40 + "\n")
        for i, assoc in enumerate(eval_results['correct_associations'], 1):
            f.write(f"{i}. Image: {assoc['image_file']}\n")
            f.write(f"   Légende: {assoc['legend_file']}\n")
            f.write(f"   Texte détecté: {assoc['detected_text']}\n")
            f.write(f"   Vérité terrain (Photo {assoc['gt_photo_num']}): {assoc['gt_legend']}\n")
            f.write(f"   Similarité: {assoc['similarity']:.3f}\n\n")
        
        f.write("DÉTAILS DES ASSOCIATIONS INCORRECTES:\n")
        f.write("-" * 40 + "\n")
        for i, assoc in enumerate(eval_results['incorrect_associations'], 1):
            f.write(f"{i}. Image: {assoc['image_file']}\n")
            f.write(f"   Légende: {assoc['legend_file']}\n")
            f.write(f"   Texte détecté: {assoc['detected_text']}\n")
            if assoc['best_gt_match']:
                f.write(f"   Meilleure correspondance GT: {assoc['best_gt_match']}\n")
                f.write(f"   Similarité: {assoc['best_similarity']:.3f}\n")
            f.write(f"   Raison: {assoc['reason']}\n\n")
        
        f.write("ASSOCIATIONS MANQUÉES:\n")
        f.write("-" * 40 + "\n")
        for i, assoc in enumerate(eval_results['missing_associations'], 1):
            f.write(f"{i}. Photo {assoc['photo_num']}: {assoc['gt_legend']}\n")

# === FONCTION UTILITAIRE POUR EXTRAIRE LE NUMÉRO DE PAGE ===
def extract_page_number(image_path):
    """
    Extrait le numéro de page du nom de fichier
    (Copié du second script pour éviter les dépendances)
    """
    filename = os.path.basename(image_path)
    # Pour np_guerreillustree_191812_12.jpg, extraire le "12"
    page_num = filename.split('_')[-1].split('.')[0]
    return int(page_num)

# === INTÉGRATION DANS LE SCRIPT PRINCIPAL ===
# À ajouter à la fin du fichier detection_images_associations_legendes.py

if __name__ == "__main__":
    # Paramètres pour l'évaluation
    excel_path_eval = "guerre_illustree/data/191812/191812.xlsx"
    page_number_eval = extract_page_number(image_path)  # Fonction du second script
    
    print(f"\n{'='*60}")
    print(f"=== ÉVALUATION DES ASSOCIATIONS ===")
    print(f"{'='*60}")
    
    # Charger la vérité terrain
    gt_associations = get_ground_truth_associations(excel_path_eval, page_number_eval)
    
    print(f"Page analysée: {page_number_eval}")
    print(f"Associations vérité terrain: {len(gt_associations)}")
    
    if gt_associations:
        print("Vérité terrain:")
        for photo_num, legend in gt_associations.items():
            print(f"  Photo {photo_num}: {legend[:100]}{'...' if len(legend) > 100 else ''}")
    
    # Évaluer les associations détectées
    if gt_associations:
        eval_results = evaluate_associations(
            associations, 
            gt_associations, 
            output_dir_legendes,
            similarity_threshold=0.3
        )
        
        # Afficher les résultats
        print_evaluation_results(eval_results)
        
        # Sauvegarder le rapport
        report_path = f"evaluation_associations_page_{page_number_eval}.txt"
        save_evaluation_report(eval_results, page_number_eval, report_path)
        print(f"\nRapport d'évaluation sauvegardé dans: {report_path}")
        
        # Sauvegarder les résultats en JSON pour analyse ultérieure
        import json
        eval_json_path = f"evaluation_results_page_{page_number_eval}.json"
        
        # Convertir les résultats pour JSON (enlever les objets non sérialisables)
        json_results = {
            'page_number': page_number_eval,
            'statistics': eval_results['statistics'],
            'correct_count': len(eval_results['correct_associations']),
            'incorrect_count': len(eval_results['incorrect_associations']),
            'missing_count': len(eval_results['missing_associations']),
            'ground_truth_associations': gt_associations
        }
        
        with open(eval_json_path, 'w', encoding='utf-8') as f:
            json.dump(json_results, f, indent=4, ensure_ascii=False)
        
        print(f"Résultats JSON sauvegardés dans: {eval_json_path}")
    
    else:
        print("⚠️  Aucune association dans la vérité terrain trouvée pour cette page.")