import cv2
import layoutparser as lp
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
from skimage.filters import threshold_otsu
from scipy.stats import entropy
import xml.etree.ElementTree as ET
from typing import List, Tuple, Dict
import glob
from tqdm import tqdm
import json
from datetime import datetime

# === Configuration ===
BASE_DATA_DIR = "guerre_illustree/data"
OUTPUT_DIR = "analyse_complete"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# === Classes pour gérer les bounding boxes ===
class BoundingBox:
    def __init__(self, x1, y1, x2, y2, type_element="unknown"):
        self.x1 = min(x1, x2)
        self.y1 = min(y1, y2)
        self.x2 = max(x1, x2)
        self.y2 = max(y1, y2)
        self.type = type_element
    
    def area(self):
        return (self.x2 - self.x1) * (self.y2 - self.y1)
    
    def center(self):
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)
    
    def __str__(self):
        return f"{self.type}({self.x1}, {self.y1}, {self.x2}, {self.y2})"

def compute_iou_boxes(box1: BoundingBox, box2: BoundingBox) -> float:
    """Calcule l'IoU entre deux bounding boxes"""
    x1 = max(box1.x1, box2.x1)
    y1 = max(box1.y1, box2.y1)
    x2 = min(box1.x2, box2.x2)
    y2 = min(box1.y2, box2.y2)
    
    if x2 <= x1 or y2 <= y1:
        return 0.0
    
    inter_area = (x2 - x1) * (y2 - y1)
    union_area = box1.area() + box2.area() - inter_area
    
    return inter_area / union_area if union_area > 0 else 0.0

def compute_overlap_ratio(detected_box: BoundingBox, gt_box: BoundingBox) -> float:
    """Calcule le ratio de chevauchement (area_intersection / area_detected)"""
    x1 = max(detected_box.x1, gt_box.x1)
    y1 = max(detected_box.y1, gt_box.y1)
    x2 = min(detected_box.x2, gt_box.x2)
    y2 = min(detected_box.y2, gt_box.y2)
    
    if x2 <= x1 or y2 <= y1:
        return 0.0
    
    inter_area = (x2 - x1) * (y2 - y1)
    return inter_area / detected_box.area() if detected_box.area() > 0 else 0.0

def parse_alto_xml(xml_path: str) -> Tuple[List[BoundingBox], List[BoundingBox]]:
    """Parse un fichier XML ALTO et extrait les bounding boxes des illustrations et du texte"""
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        # Namespace ALTO
        ns = {'alto': 'http://www.loc.gov/standards/alto/ns-v3#'}
        
        illustrations = []
        text_blocks = []
        
        # Chercher les éléments Illustration
        for illustration in root.findall('.//alto:Illustration', ns):
            hpos = int(illustration.get('HPOS', 0))
            vpos = int(illustration.get('VPOS', 0))
            width = int(illustration.get('WIDTH', 0))
            height = int(illustration.get('HEIGHT', 0))
            
            bbox = BoundingBox(hpos, vpos, hpos + width, vpos + height, "Illustration")
            illustrations.append(bbox)
        
        # Chercher les éléments TextBlock
        for textblock in root.findall('.//alto:TextBlock', ns):
            hpos = int(textblock.get('HPOS', 0))
            vpos = int(textblock.get('VPOS', 0))
            width = int(textblock.get('WIDTH', 0))
            height = int(textblock.get('HEIGHT', 0))
            
            bbox = BoundingBox(hpos, vpos, hpos + width, vpos + height, "TextBlock")
            text_blocks.append(bbox)
        
        return illustrations, text_blocks
    
    except Exception as e:
        print(f"Erreur lors du parsing du fichier XML {xml_path}: {e}")
        return [], []

def get_ground_truth_images(excel_path, page_number):
    """Extrait le nombre d'images pour une page donnée depuis le fichier Excel"""
    try:
        df = pd.read_excel(excel_path)
        page_data = df[df['num page'] == page_number]
        images_count = len(page_data[(page_data['num photo'] != '/') & (page_data['num photo'].notna())])
        
        images_details = []
        for _, row in page_data.iterrows():
            if row['num photo'] != '/' and pd.notna(row['num photo']):
                images_details.append({
                    'photo_num': row['num photo'],
                    'legend': row['legende'] if pd.notna(row['legende']) else 'Pas de légende'
                })
        
        return images_count, images_details
    except Exception as e:
        print(f"Erreur lors de la lecture du fichier Excel {excel_path}: {e}")
        return 0, []

def extract_page_number(image_path):
    """Extrait le numéro de page du nom de fichier"""
    filename = os.path.basename(image_path)
    page_num = filename.split('_')[-1].split('.')[0]
    return int(page_num)

def analyze_detections(detected_boxes: List[BoundingBox], 
                      gt_illustrations: List[BoundingBox], 
                      gt_text_blocks: List[BoundingBox],
                      iou_threshold: float = 0.3,
                      overlap_threshold: float = 0.5) -> Dict:
    """Analyse les détections par rapport à la vérité terrain"""
    results = {
        'true_positives': [],
        'false_positives': [],
        'false_negatives': [],
        'statistics': {}
    }
    
    used_gt_illustrations = set()
    
    for i, detected in enumerate(detected_boxes):
        best_match = None
        best_iou = 0
        best_gt_idx = -1
        
        for j, gt_illustration in enumerate(gt_illustrations):
            if j in used_gt_illustrations:
                continue
                
            iou = compute_iou_boxes(detected, gt_illustration)
            if iou > best_iou:
                best_iou = iou
                best_match = gt_illustration
                best_gt_idx = j
        
        if best_iou >= iou_threshold:
            results['true_positives'].append({
                'detected_box': detected,
                'gt_box': best_match,
                'iou': best_iou,
                'detected_idx': i
            })
            used_gt_illustrations.add(best_gt_idx)
        else:
            is_false_positive = False
            overlapping_text = []
            
            for gt_text in gt_text_blocks:
                overlap_ratio = compute_overlap_ratio(detected, gt_text)
                if overlap_ratio >= overlap_threshold:
                    overlapping_text.append({
                        'text_box': gt_text,
                        'overlap_ratio': overlap_ratio
                    })
                    is_false_positive = True
            
            results['false_positives'].append({
                'detected_box': detected,
                'detected_idx': i,
                'reason': 'text_overlap' if is_false_positive else 'no_gt_match',
                'overlapping_text': overlapping_text,
                'best_illustration_iou': best_iou
            })
    
    for j, gt_illustration in enumerate(gt_illustrations):
        if j not in used_gt_illustrations:
            results['false_negatives'].append({
                'gt_box': gt_illustration,
                'gt_idx': j
            })
    
    tp = len(results['true_positives'])
    fp = len(results['false_positives'])
    fn = len(results['false_negatives'])
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    results['statistics'] = {
        'true_positives': tp,
        'false_positives': fp,
        'false_negatives': fn,
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score,
        'total_gt_illustrations': len(gt_illustrations),
        'total_detections': len(detected_boxes)
    }
    
    return results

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

def is_inside(inner, outer):
    return (
        inner.block.x_1 >= outer.block.x_1 and
        inner.block.y_1 >= outer.block.y_1 and
        inner.block.x_2 <= outer.block.x_2 and
        inner.block.y_2 <= outer.block.y_2
    )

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

def process_single_image(image_path, excel_path, xml_dir, model):
    """Traite une seule image et retourne les résultats"""
    try:
        # Chargement de l'image
        image = cv2.imread(image_path)
        if image is None:
            return None
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Extraction du numéro de page
        page_number = extract_page_number(image_path)
        
        # Vérité terrain Excel
        ground_truth_count, ground_truth_details = get_ground_truth_images(excel_path, page_number)
        
        # Vérité terrain XML
        xml_filename = f"np_guerreillustree_{os.path.basename(os.path.dirname(excel_path))}_{page_number:02d}.xml"
        xml_path = os.path.join(xml_dir, xml_filename)
        
        gt_illustrations, gt_text_blocks = [], []
        if os.path.exists(xml_path):
            gt_illustrations, gt_text_blocks = parse_alto_xml(xml_path)

        # Détection avec le modèle
        layout = model.detect(image)
        
        # Traitement avec filtres
        layout_with_area = [(b, b.block.width * b.block.height) for b in layout]
        layout_with_area.sort(key=lambda x: x[1])

        n = len(layout_with_area)
        upper_bound = int(n * 0.70)
        image_height, image_width = image.shape[:2]
        image_area = image_width * image_height

        # Filtrage
        filtered_layout = []
        for block, _ in layout_with_area[:upper_bound]:
            if is_valid_block(block, image_width, image_height, image_area):
                filtered_layout.append(block)

        # Suppression des blocs imbriqués
        dominant_blocks = [b for b in filtered_layout if b.block.height > image_height / 15]
        final_filtered_layout = []
        for block in filtered_layout:
            if any(is_inside(block, dom) for dom in dominant_blocks if block != dom):
                continue
            final_filtered_layout.append(block)

        # Fusion des blocs chevauchants
        merged_layout = merge_overlapping_blocks(final_filtered_layout)

        # Analyse par entropie
        entropies = []
        for idx, block in enumerate(merged_layout):
            x1, y1, x2, y2 = map(int, block.block.coordinates)
            cropped = image[y1:y2, x1:x2]
            gray = cv2.cvtColor(cropped, cv2.COLOR_RGB2GRAY)
            hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
            hist_norm = hist / (hist.sum() + 1e-8)
            hist_entropy = entropy(hist_norm, base=2)
            entropies.append(hist_entropy)

        # Seuil automatique et détection
        detected_boxes = []
        if len(entropies) > 0:
            otsu_thresh = threshold_otsu(np.array(entropies))
            
            for idx, block in enumerate(merged_layout):
                entropy_val = entropies[idx]
                if entropy_val >= otsu_thresh:
                    x1, y1, x2, y2 = map(int, block.block.coordinates)
                    detected_box = BoundingBox(x1, y1, x2, y2, "Detection")
                    detected_boxes.append(detected_box)

        # Analyse des performances
        analysis_results = None
        if gt_illustrations and detected_boxes:
            analysis_results = analyze_detections(detected_boxes, gt_illustrations, gt_text_blocks)

        return {
            'image_path': image_path,
            'page_number': page_number,
            'ground_truth_excel': ground_truth_count,
            'ground_truth_xml': len(gt_illustrations),
            'detected_count': len(detected_boxes),
            'analysis_results': analysis_results,
            'entropies': entropies,
            'otsu_threshold': otsu_thresh if len(entropies) > 0 else None
        }
        
    except Exception as e:
        print(f"Erreur lors du traitement de {image_path}: {e}")
        return None

def find_all_directories():
    """Trouve tous les dossiers de données disponibles"""
    directories = []
    if os.path.exists(BASE_DATA_DIR):
        for item in os.listdir(BASE_DATA_DIR):
            item_path = os.path.join(BASE_DATA_DIR, item)
            if os.path.isdir(item_path) and item.isdigit():
                directories.append(item)
    return sorted(directories)

def find_all_images_in_directory(directory):
    """Trouve toutes les images dans un dossier donné"""
    images_dir = os.path.join(BASE_DATA_DIR, directory, "pages", "jpg")
    if os.path.exists(images_dir):
        return glob.glob(os.path.join(images_dir, "*.jpg"))
    return []

def main():
    """Fonction principale pour analyser toute la base de données"""
    print("=== ANALYSE COMPLÈTE DE LA BASE DE DONNÉES ===")
    print(f"Répertoire de base: {BASE_DATA_DIR}")
    print(f"Répertoire de sortie: {OUTPUT_DIR}")
    
    # Initialisation du modèle
    print("\nChargement du modèle PubLayNet...")
    try:
        model = lp.Detectron2LayoutModel(
            config_path="lp://PubLayNet/faster_rcnn_R_50_FPN_3x/config",
            model_path="model_final.pth",
            label_map={0: "Text", 1: "Title", 2: "List", 3: "Table", 4: "Figure"},
            extra_config=["MODEL.ROI_HEADS.SCORE_THRESH_TEST", 0.0005],
        )
        print("Modèle chargé avec succès.")
    except Exception as e:
        print(f"Erreur lors du chargement du modèle: {e}")
        return

    # Trouver tous les dossiers
    directories = find_all_directories()
    print(f"\nDossiers trouvés: {directories}")
    
    # Statistiques globales
    global_stats = {
        'total_images_processed': 0,
        'total_images_failed': 0,
        'total_ground_truth_excel': 0,
        'total_ground_truth_xml': 0,
        'total_detected': 0,
        'total_true_positives': 0,
        'total_false_positives': 0,
        'total_false_negatives': 0,
        'directories_processed': [],
        'detailed_results': []
    }
    
    # Traitement de chaque dossier
    for directory in tqdm(directories, desc="Traitement des dossiers"):
        print(f"\n=== Traitement du dossier {directory} ===")
        
        # Chemins pour ce dossier
        excel_path = os.path.join(BASE_DATA_DIR, directory, f"{directory}.xlsx")
        xml_dir = os.path.join(BASE_DATA_DIR, directory, "pages", "xml")
        
        # Vérifier que les fichiers nécessaires existent
        if not os.path.exists(excel_path):
            print(f"Fichier Excel non trouvé: {excel_path}")
            continue
            
        if not os.path.exists(xml_dir):
            print(f"Dossier XML non trouvé: {xml_dir}")
            continue
        
        # Trouver toutes les images de ce dossier
        image_paths = find_all_images_in_directory(directory)
        print(f"Images trouvées: {len(image_paths)}")
        
        if not image_paths:
            continue
        
        # Statistiques pour ce dossier
        directory_stats = {
            'directory': directory,
            'images_processed': 0,
            'images_failed': 0,
            'ground_truth_excel': 0,
            'ground_truth_xml': 0,
            'detected': 0,
            'true_positives': 0,
            'false_positives': 0,
            'false_negatives': 0,
            'precision': 0,
            'recall': 0,
            'f1_score': 0,
            'pages_results': []
        }
        
        # Traitement de chaque image
        for image_path in tqdm(image_paths[:10], desc=f"Images du dossier {directory}", leave=False):  # Limite à 10 pour test
            result = process_single_image(image_path, excel_path, xml_dir, model)
            
            if result is None:
                directory_stats['images_failed'] += 1
                global_stats['total_images_failed'] += 1
                continue
            
            # Mise à jour des statistiques
            directory_stats['images_processed'] += 1
            directory_stats['ground_truth_excel'] += result['ground_truth_excel']
            directory_stats['ground_truth_xml'] += result['ground_truth_xml']
            directory_stats['detected'] += result['detected_count']
            
            if result['analysis_results']:
                stats = result['analysis_results']['statistics']
                directory_stats['true_positives'] += stats['true_positives']
                directory_stats['false_positives'] += stats['false_positives']
                directory_stats['false_negatives'] += stats['false_negatives']
            
            directory_stats['pages_results'].append(result)
            global_stats['detailed_results'].append(result)
        
        # Calcul des métriques pour ce dossier
        if (directory_stats['true_positives'] + directory_stats['false_positives']) > 0:
            directory_stats['precision'] = directory_stats['true_positives'] / (directory_stats['true_positives'] + directory_stats['false_positives'])
        
        if (directory_stats['true_positives'] + directory_stats['false_negatives']) > 0:
            directory_stats['recall'] = directory_stats['true_positives'] / (directory_stats['true_positives'] + directory_stats['false_negatives'])
        
        if (directory_stats['precision'] + directory_stats['recall']) > 0:
            directory_stats['f1_score'] = 2 * (directory_stats['precision'] * directory_stats['recall']) / (directory_stats['precision'] + directory_stats['recall'])
        
        # Mise à jour des statistiques globales
        global_stats['total_images_processed'] += directory_stats['images_processed']
        global_stats['total_ground_truth_excel'] += directory_stats['ground_truth_excel']
        global_stats['total_ground_truth_xml'] += directory_stats['ground_truth_xml']
        global_stats['total_detected'] += directory_stats['detected']
        global_stats['total_true_positives'] += directory_stats['true_positives']
        global_stats['total_false_positives'] += directory_stats['false_positives']
        global_stats['total_false_negatives'] += directory_stats['false_negatives']
        
        global_stats['directories_processed'].append(directory_stats)
        
        print(f"Dossier {directory} terminé:")
        print(f"  Images traitées: {directory_stats['images_processed']}")
        print(f"  Précision: {directory_stats['precision']:.3f}")
        print(f"  Rappel: {directory_stats['recall']:.3f}")
        print(f"  F1-Score: {directory_stats['f1_score']:.3f}")
    
    # Calcul des métriques globales
    if (global_stats['total_true_positives'] + global_stats['total_false_positives']) > 0:
        global_precision = global_stats['total_true_positives'] / (global_stats['total_true_positives'] + global_stats['total_false_positives'])
    else:
        global_precision = 0
    
    if (global_stats['total_true_positives'] + global_stats['total_false_negatives']) > 0:
        global_recall = global_stats['total_true_positives'] / (global_stats['total_true_positives'] + global_stats['total_false_negatives'])
    else:
        global_recall = 0
    
    if (global_precision + global_recall) > 0:
        global_f1 = 2 * (global_precision * global_recall) / (global_precision + global_recall)
    else:
        global_f1 = 0
    
    # Ajout des métriques globales
    global_stats['global_precision'] = global_precision
    global_stats['global_recall'] = global_recall
    global_stats['global_f1_score'] = global_f1
    
    # Sauvegarde des résultats
    results_file = os.path.join(OUTPUT_DIR, f"analyse_complete_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(global_stats, f, indent=2, ensure_ascii=False, default=str)
    
    # Génération du rapport de synthèse
    rapport_file = os.path.join(OUTPUT_DIR, f"rapport_synthese_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
    with open(rapport_file, 'w', encoding='utf-8') as f:
        f.write("=== RAPPORT DE SYNTHÈSE - ANALYSE COMPLÈTE ===\n")
        f.write(f"Date d'analyse: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("=== STATISTIQUES GLOBALES ===\n")
        f.write(f"Images traitées avec succès: {global_stats['total_images_processed']}\n")
        f.write(f"Images échouées: {global_stats['total_images_failed']}\n")
        f.write(f"Vérité terrain (Excel): {global_stats['total_ground_truth_excel']} images\n")
        f.write(f"Vérité terrain (XML): {global_stats['total_ground_truth_xml']} illustrations\n")
        f.write(f"Détections automatiques: {global_stats['total_detected']} images\n\n")
        
        f.write("=== MÉTRIQUES DE PERFORMANCE GLOBALES ===\n")
        f.write(f"Vrais positifs: {global_stats['total_true_positives']}\n")
        f.write(f"Faux positifs: {global_stats['total_false_positives']}\n")
        f.write(f"Faux négatifs: {global_stats['total_false_negatives']}\n")
        f.write(f"Précision globale: {global_precision:.3f}\n")
        f.write(f"Rappel global: {global_recall:.3f}\n")
        f.write(f"F1-Score global: {global_f1:.3f}\n\n")
        
        f.write("=== RÉSULTATS PAR DOSSIER ===\n")
        for dir_stats in global_stats['directories_processed']:
            f.write(f"\nDossier {dir_stats['directory']}:\n")
            f.write(f"  Images traitées: {dir_stats['images_processed']}\n")
            f.write(f"  Images échouées: {dir_stats['images_failed']}\n")
            f.write(f"  Vérité terrain (Excel): {dir_stats['ground_truth_excel']} images\n")
            f.write(f"  Vérité terrain (XML): {dir_stats['ground_truth_xml']} illustrations\n")
            f.write(f"  Détections automatiques: {dir_stats['detected']} images\n")
            f.write(f"  Vrais positifs: {dir_stats['true_positives']}\n")
            f.write(f"  Faux positifs: {dir_stats['false_positives']}\n")
            f.write(f"  Faux négatifs: {dir_stats['false_negatives']}\n")
            f.write(f"  Précision: {dir_stats['precision']:.3f}\n")
            f.write(f"  Rappel: {dir_stats['recall']:.3f}\n")
            f.write(f"  F1-Score: {dir_stats['f1_score']:.3f}\n")
        f.write("\n=== DÉTAILS DES RÉSULTATS PAR PAGE ===\n")
        for result in global_stats['detailed_results']:
            f.write(f"\nPage {result['page_number']} ({result['image_path']}):\n")
            f.write(f"  Nombre d'illustrations détectées: {result['detected_count']}\n")
            if result['analysis_results']:
                stats = result['analysis_results']['statistics']
                f.write(f"  Vrais positifs: {stats['true_positives']}\n")
                f.write(f"  Faux positifs: {stats['false_positives']}\n")
                f.write(f"  Faux négatifs: {stats['false_negatives']}\n")
                f.write(f"  Précision: {stats['precision']:.3f}\n")
                f.write(f"  Rappel: {stats['recall']:.3f}\n")
                f.write(f"  F1-Score: {stats['f1_score']:.3f}\n")
            else:
                f.write("  Aucune analyse de performance disponible.\n")
    print(f"\nAnalyse complète terminée. Résultats sauvegardés dans {results_file} et {rapport_file}.")
    
if __name__ == "__main__":
    main()