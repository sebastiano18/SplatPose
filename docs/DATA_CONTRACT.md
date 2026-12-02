# Contratto dati

Questi formati sono l'interfaccia fra i quattro workstream: chi produce un artefatto lo salva **esattamente così**, chi lo usa può contarci. Se serve cambiare qualcosa, si discute in una issue con label `contract` e si avvisano tutti.

Tutti i percorsi sono relativi alla radice del **Drive condiviso** (`SplatPose_shared/`). Nella repo finiscono solo codice e metriche.

```
SplatPose_shared/
├── data/
│   ├── MAD-Sim/                 # originale, non modificare
│   ├── MAD-Sim_3dgs/            # output di prepare_lego_ad.py
│   ├── MAD-Sim_Subsets/         # output di prepare_subset_lego_ad.py (ablation viste)
│   └── loftr/indoor_ds_new.ckpt
├── splats/<run>/<classe>/       # output standard 3DGS
├── runs/<run>/<classe>/         # output di SplatPose sul test set
├── synthetic/<dataset>/<classe>/
└── detector/<esperimento>/      # checkpoint e predizioni della testa
```

`<run>` identifica la configurazione, ad es. `default_s0`, `iters7k_s0`, `views42_s0`.
`<classe>` usa i nomi MAD: `02Unicorn`, `03Mallard`, `07Owl`, `16Cat`.

## 1. Splat — prodotto da A (e B per le ablation)

Output standard di `gaussian_splatting/train.py`:

```
splats/<run>/<classe>/
├── cfg_args
├── cameras.json
└── point_cloud/iteration_<N>/point_cloud.ply   # N ∈ {3000, 7000, 15000, 30000}
```

Gli splat sono addestrati con `--sh_degree 0`: il colore è solo `f_dc` (3 valori per Gaussiana).

## 2. Output di SplatPose sul test set — prodotto da A/B, usato da B, C, D

```
runs/<run>/<classe>/
├── test_index.csv        # idx, image_path, label (0 good / 1 difettosa), defect_type (good|Burrs|Missing|Stains), mask_path
├── coarse_poses.npy      # [N, 4, 4] c2w da LoFTR (riutilizzabili fra run con le stesse viste di training)
├── est_poses.npy         # [N, 4, 4] c2w dopo il refinement (k step)
├── est_poses_k.npz       # opzionale: pose a step intermedi, chiavi "k25", "k100", ...
├── refs/<idx>.png        # render privo di difetti alla posa stimata, 400×400
├── anomaly_maps.npy      # float16 [N, 224, 224], mappe NON normalizzate
├── metrics.json          # {"image_auroc":…, "pixel_auroc":…, "aupro":…, "k":…, "gs_iters":…, "n_views":…, "seed":…}
└── times.json            # tempi per immagine (coarse, refinement, scoring) in ms
```

## 3. Dataset sintetico — prodotto da C, usato da D

```
synthetic/<dataset>/<classe>/
├── index.csv             # sample_id, edit_id, view_id, defect_type, n_gaussians, seed
└── <edit_id>/<view_id>/
    ├── image.png         # render dello splat editato (400×400)
    ├── ref.png           # render dello splat pulito, stessa vista
    ├── mask.png          # 0/255, maschera del difetto visibile in questa vista
    └── meta.json         # tipo, parametri dell'edit, posa c2w della vista
```

Le viste sintetiche devono essere distribuite come quelle di test di MAD (sfera attorno all'oggetto). Nessuna immagine del test set di MAD può essere usata per generarle.

## 4. Metriche nella repo

```
results/<parte>/<esperimento>.csv
```

Colonne: `class, setting, value, seed, image_auroc, pixel_auroc, aupro`. Le tabelle del report si generano da questi CSV con `analysis/`.
