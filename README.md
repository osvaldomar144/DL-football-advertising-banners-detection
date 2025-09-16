# DL-football-advertising-banners-detection

Pipeline completa: conversione annotazioni Supervisely → YOLOv8-seg, training, valutazione, predizione e tracking multi-oggetto (ByteTrack) con produzione di video annotato e file per frame (bbox/maschere + ID).

## GPU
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

## Caratteristiche 


Dataset: Football advertising banners detection (Kaggle). Annotazioni in Supervisely JSON con maschere bitmap (PNG base64 + origin [x,y]).

Conversione: decodifica bitmap, posizionamento su canvas, estrazione contorni, poligoni normalizzati in formato YOLOv8-seg.

Training: YOLOv8 pre-addestrato (nano/small/…); augm. sobrie per preservare geometria dei cartelloni.

Tracking: ByteTrack su predizioni YOLOv8 → ID stabili tra frame.

Output: video annotato + TXT per frame (bbox+ID). Opzione avanzata: salvataggio maschere+ID per frame.

## Requisiti

Python 3.10+
ultralytics ≥ 8.3.x
opencv-python, numpy, pillow, tqdm

