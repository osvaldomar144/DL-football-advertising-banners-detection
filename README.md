# ⚽ DL-football-detection-tracking

Pipeline completa per il rilevamento e il tracking di **banner pubblicitari**, **giocatori** e **porte da calcio** in video di partite, basata su tecniche di **Deep Learning (YOLOv8 + ByteTrack)** e **Computer Vision classica**.  

Il progetto nasce a partire dal dataset *Football Advertising Banners Detection* (Kaggle), ma è stato successivamente esteso per includere anche il tracking dei calciatori e il riconoscimento delle porte, con un’integrazione finale in un unico video annotato.

---

## 📂 Contenuti della repository
- `notebook_colab.ipynb` → notebook principale con tutta la pipeline eseguibile su Google Colab.
- Codice per:
  - Conversione annotazioni (Supervisely → YOLOv8-seg).
  - Training e validazione YOLOv8 (segmentation).
  - Predizione e tracking con ByteTrack.
  - Rilevamento classico (OpenCV) delle porte da calcio.
  - Merge finale dei risultati in un unico video.

---

## ⚡ Pipeline del progetto

### 1. **Rilevamento banner pubblicitari**
- Dataset: [Football advertising banners detection (Kaggle)](https://www.kaggle.com/datasets/isaienkov/football-advertising-banners-detection).
- Conversione annotazioni da Supervisely JSON con maschere bitmap a YOLOv8-seg (poligoni normalizzati).
- Addestramento modelli `YOLOv8s-seg` su **50 e 100 epoche**, con confronto finale delle metriche.
- Tracking banner con **ByteTrack** → ID stabili tra frame.

![Banners](images/banners-detection-and-tracking.png)

### 2. **Tracking dei giocatori**
- Modello `YOLOv8x.pt` pre-addestrato (COCO, classe *person*).
- Filtri aggiuntivi:
  - maschera verde del campo (HSV);
  - esclusione aree tribuna;
  - controllo proporzioni box (evita falsi positivi).
- Tracking con ByteTrack e salvataggio in formato MOT.

![Players](images/players-detection-and-tracking.png)

### 3. **Rilevamento delle porte**
- Assenza di dataset annotato → approccio **Computer Vision classico** (no DL).
- Step principali:
  - estrazione maschere **bianco (pali/rete)** e **verde (campo)**;
  - rilevamento linee (Canny + Hough);
  - controlli di coerenza (contatto con campo, pali laterali, verde retrostante);
  - tracking basato su IoU tra frame.

![Goals](images/goals-detection-and-tracking.png)

### 4. **Elaborazione finale**
- Merge dei risultati in un unico video:
  - Banner (rosso, da YOLOv8).
  - Giocatori (verde, con ID).
  - Porte (giallo, lato L/R).
- Output: `merged_annotation_v2.mp4`.

![Result](images/result.png)

---

## 🖥️ Esempio di output
L’output finale mostra contemporaneamente:
- i banner a bordo campo segmentati,
- i giocatori con ID persistenti,
- le porte riconosciute e annotate.

---

## 📊 Confronto modelli (50 vs 100 epoche)

| Modello | mAP50-95 | mAP50 | Precision | Recall | FPS stimati |
|---------|----------|-------|-----------|--------|-------------|
| YOLOv8s-seg — 50 epoche | 0.681 | 0.971 | 0.951 | 0.948 | ~518 FPS |
| YOLOv8s-seg — 100 epoche | 0.685 | 0.972 | 0.948 | 0.948 | ~538 FPS |

![FPS](images/cmp_fps.png)
![Precision](images/cmp_precision.png)
![Recall](images/cmp_recall.png)

### GPU

```
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 550.54.15              Driver Version: 550.54.15      CUDA Version: 12.4     |
|-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA A100-SXM4-40GB          Off |   00000000:00:04.0 Off |                    0 |
| N/A   32C    P0             42W /  400W |       0MiB /  40960MiB |      0%      Default |
|                                         |                        |             Disabled |
+-----------------------------------------+------------------------+----------------------+
                                                                                         
+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI        PID   Type   Process name                              GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|  No running processes found                                                             |
+-----------------------------------------------------------------------------------------+
cuda_available: True num_gpus: 1
```

➡️ Già dopo **50 epoche** il modello è stabile e affidabile; 100 epoche portano solo a piccoli aggiustamenti.

---

## 🛠️ Requisiti
- Python 3.10+
- [Ultralytics](https://github.com/ultralytics/ultralytics) ≥ 8.3.x
- OpenCV, NumPy, Pillow, tqdm, supervision

Su Colab i requisiti principali vengono installati direttamente all’inizio del notebook.

---

## 🚀 Esecuzione rapida su Colab
1. Clonare la repo o caricare il notebook.
2. Montare Google Drive (per salvare i risultati).
3. Installare le dipendenze:
   ```bash
   !pip install "ultralytics>=8.3.0" "supervision>=0.19.0" opencv-python
   ```
4. Eseguire cella per cella:
   conversione dataset → training → valutazione → tracking → merge finale.
