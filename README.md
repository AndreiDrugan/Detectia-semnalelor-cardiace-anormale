# Detecția semnalelor cardiace anormale (Computer Vision / PyTorch)

O soluție de Computer Vision bazată pe Deep Learning și Transfer Learning pentru clasificarea imaginilor electrocardiogramei (ECG) în două categorii: **ECG Normal** (`0`) și **ECG Anormal** (`1`).

Modelul folosește o arhitectură **ResNet18** preantrenată pe ImageNet, adaptată prin fine-tuning și un cap de clasificare custom (Linear + ReLU + Dropout), obținând o acuratețe pe setul de validare de **>99.7%**.

## Structura proiectului

- `main.ipynb` — Pipeline-ul complet în PyTorch: definirea `Dataset`-urilor personalizate, transformările și normalizarea imaginilor, arhitectura rețelei de la ResNet18, bucla de antrenare/validare pe GPU (`cuda`) și generarea predicțiilor.
- `.gitignore` — Ignoră folderul cu imagini (`images/`), seturile de date CSV (`train.csv`, `test.csv`) și fișierul de ieșire (`submission.csv`).

## Abordare Tehnică

1. **Data Pipeline & Preprocesare (PyTorch `Dataset` & `DataLoader`):**
   - Redimensionarea imaginilor ECG la dimensiunea standard $224 \times 224$ pixeli.
   - Normalizarea canalelor RGB folosind mediile și deviațiile standard ImageNet (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
   - Împărțirea setului de antrenare în Train (90%) și Validation (10%) folosind `random_split` cu un seed fixat pentru reproducibilitate.
2. **Arhitectura Modelului (Transfer Learning):**
   - Baza: `ResNet18` cu ponderi preantrenate (`ResNet18_Weights.DEFAULT`).
   - Classifier Custom: Straturile finale complet conectate au fost înlocuite cu o secvență `Linear(in_features, 512)` $\rightarrow$ `ReLU()` $\rightarrow$ `Dropout(p=0.5)` $\rightarrow$ `Linear(512, 2)`.
3. **Antrenare & Optimizare:**
   - **Loss Function:** `CrossEntropyLoss`
   - **Optimizer:** `Adam` (learning rate = $3 \times 10^{-4}$)
   - Antrenat pe GPU (`cuda`) timp de 10 epoci, atingând o pierdere de validare scăzută ($\sim 0.02$) și o acuratețe excelentă ($\ge 99.5\%$).

## Cum se rulează

1. Clonează repository-ul.
2. Asigură-te că folderul `images/` și fișierele `train.csv` și `test.csv` se află în directorul rădăcină.
3. Instalează dependențele:
   ```bash
   pip install torch torchvision pandas numpy pillow matplotlib scikit-learn
   ```
