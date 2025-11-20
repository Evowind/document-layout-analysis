# Document layout analysis : Extraction d’images/légendes à partir de journaux anciens

Ce projet propose un pipeline en plusieurs étapes pour détecter, classifier et associer automatiquement les images et leurs légendes dans des journaux anciens. L’approche combine des techniques d’analyse de mise en page, de traitement d’image, et de raisonnement géométrique/statistique. La base utilisée ici est le journal La Guerre illustrée.

## Architecture Générale du Pipeline

Le pipeline se compose de **sept étapes principales** :

### 1. Détection Initiale des Blocs
- Utilisation du modèle **PubLayNet** via la bibliothèque `LayoutParser` (basée sur `Detectron2`).
- Identification des blocs potentiels dans chaque page : texte, titres, figures, tableaux, etc.
- Chaque bloc est annoté avec ses **coordonnées** et une **catégorie** prédite.

### 2. Filtrage Géométrique
- Application de **règles empiriques** basées sur des propriétés géométriques :
  - Aire
  - Rapport d’aspect
  - Position relative (marges, largeur excessive…)
- Objectif : **éliminer les blocs aberrants** pour se concentrer sur les blocs sémantiquement plausibles.

### 3. Post-Traitement et Regroupement
- **Fusion des blocs chevauchants** (basée sur l’IoU – Intersection over Union).
- **Suppression des blocs imbriqués** dans des blocs dominants pour éviter les doublons.

### 4. Analyse Statistique par Entropie
- Conversion de chaque bloc retenu en **niveaux de gris**.
- Calcul d’un **histogramme de luminance** et de l’**entropie de Shannon**.
- Classification automatique selon l’entropie (avec **seuil d’Otsu**) :
  - **Blocs à forte entropie** → **Images**
  - **Blocs à faible entropie** → **Légendes**

### 5. Association Image–Légende
- Pour chaque bloc classé comme **légende** :
  - Recherche du **bloc image le plus proche situé au-dessus** (coordonnée Y inférieure).
- Les paires **image-légende** sont enregistrées dans un **dictionnaire exporté en JSON**.

### 6. Visualisation et Export
- Annotation de l’image originale avec les **blocs finaux fusionnés**.
- Export des résultats dans deux dossiers :
  - `blocs_visuels/` → Blocs d’images
  - `blocs_legendes/` → Blocs de légendes

### 7. Version avec Inpainting (optionnel)
- Étape de **prétraitement** pour améliorer la séparation image/texte :
  - Détection de texte avec **Tesseract OCR**
  - Suppression du texte via **inpainting TELEA** (OpenCV)
- Objectif : **réduire l’influence du texte imprimé** sur les mesures d’entropie dans les blocs mixtes.
