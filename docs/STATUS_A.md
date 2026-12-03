# Aggiornamento lavori — Ruolo A (Federico)

**Data:** 3 dicembre 2026  
**Branch:** `a/A1-colab-environment` (derivato da `setup/roadmap`)  
**Stato generale:** ambiente Colab verificato; prima esecuzione end-to-end con i dati MAD-Sim non ancora avviata.

## 1. Attività completate da Federico

### Ambiente Colab e CUDA

- Configurato il runtime Google Colab con GPU NVIDIA Tesla T4.
- Verificate le versioni del runtime: Python 3.13.16, PyTorch 2.14.1+cu130, CUDA 13.0.
- Verificata la disponibilità di CUDA e la capability 7.5 della T4.
- Compilata `diff-gaussian-rasterization`. Per risolvere l'errore di compilazione relativo a `std::uintptr_t`, `uint32_t` e `uint64_t`, è stato necessario aggiungere l'include `<cstdint>` e le dichiarazioni dei tipi a dimensione fissa in `rasterizer_impl.h`.
- Compilata anche `simple-knn`.
- Superato lo smoke test CUDA: import del rasterizer e chiamata dell'operazione `distCUDA2` su tensori CUDA.
- Eseguito `pytest -q`: la cella si è conclusa con codice di uscita 0.

### Notebook e Drive condiviso

- Preparato il notebook `00_setup_colab_splatpose.ipynb` per diagnostica, clone del branch, collegamento a Drive, installazione delle sole dipendenze mancanti, compilazione e verifica delle estensioni.
- Collegato il Drive condiviso e impostato `SPLATPOSE_ROOT=/content/drive/MyDrive/SplatPose_shared`.
- Verificato che `common.paths.root()` restituisca la root condivisa e che le classi configurate siano `02Unicorn`, `03Mallard`, `07Owl`, `16Cat`.
- Generato uno snapshot dell'ambiente (`colab_runtime_freeze.txt` e `colab_runtime.json`) nella cartella locale `/content/SplatPose/envs/`. Lo snapshot non è ancora stato copiato nel Drive condiviso.

## 2. Analisi della pipeline e punti da sistemare

Sono stati esaminati `train_and_pose_est.py`, `train_and_render.py`, `pose_estimation.py`, `utils_pose_est.py` e `common/paths.py`.

Sono emerse queste differenze rispetto al contratto dati:

1. I due entry point hanno come classe predefinita `01Gorilla`; per il progetto dovremo passare esplicitamente una delle classi concordate, iniziando da `02Unicorn`.
2. `train_and_pose_est.py` usa come percorso predefinito `MAD-Sim_Subsets/0.8_0/pose`.
3. `train_and_render.py` usa come percorso predefinito `MAD-Sim_3dgs/`.
4. `pose_estimation.main_pose_estimation()`, se riceve `data_dir=None`, usa `MAD-Sim/`. Inoltre carica lo splat da `point_cloud/iteration_30000/point_cloud.ply` in modo fisso.
5. `utils_pose_est.pose_retrieval_loftr()` carica il checkpoint da `PAD_utils/model/indoor_ds_new.ckpt` e istanzia/carica LoFTR all'interno della funzione chiamata per ogni immagine.
6. Questi percorsi non sono ancora instradati in modo uniforme attraverso `SPLATPOSE_ROOT` e le funzioni di `common.paths`.

Il contratto dati, invece, prevede che MAD-Sim e il checkpoint LoFTR siano nel Drive condiviso sotto `data/`, gli splat sotto `splats/<run>/<classe>/` e i risultati SplatPose sotto `runs/<run>/<classe>/`.

**Conseguenza:** non avviare ancora il training. Prima occorre concordare e implementare il passaggio esplicito dei percorsi, mantenendo compatibilità con il contratto dati.

## 3. Attività richieste o utili agli altri ruoli

Queste sono le attività previste dalla roadmap e le dipendenze che servono al workstream A.

### Marco — Ruolo B

- Scaricare/preparare MAD-Sim e il checkpoint LoFTR.
- Caricare una sola copia dei file nel Drive condiviso, rispettando i percorsi del contratto:
  - `data/MAD-Sim/`
  - `data/loftr/indoor_ds_new.ckpt`
- Preparare gli output previsti dalla pipeline di preparazione, in particolare `MAD-Sim_3dgs` e i subset per le ablation, coordinandosi con A sui percorsi definitivi.
- Segnalare quando i file sono disponibili e comunicare eventuali differenze nella struttura delle cartelle.

**Dipendenza per A:** il primo run reale su `02Unicorn` richiede almeno MAD-Sim e il checkpoint LoFTR accessibili dal Drive.

### Sebastiano — Ruolo C

- Proseguire lo studio di `GaussianModel` e delle operazioni sui tensori per l'editing dello splat.
- Sviluppare le operazioni Stains, Missing e Burrs e la generazione delle maschere, secondo il contratto dati.
- Per i test integrati, utilizzare lo splat condiviso prodotto da A quando sarà disponibile.

### Gabriele — Ruolo D

- Proseguire lo sviluppo delle teste detector single-stream e two-stream e dei relativi test con dati segnaposto/sintetici.
- Allineare input, output e percorsi al contratto dati.
- Per gli esperimenti sullo splat reale e sul dataset sintetico definitivo, coordinarsi con C e usare gli artefatti condivisi quando saranno pronti.

## 4. Prossimi passi del ruolo A

1. Ripulire il notebook: mantenere una sola cella di compilazione CUDA, con controllo/patch documentata di `rasterizer_impl.h`, ed eliminare la vecchia cella di compilazione che ha prodotto il primo errore.
2. Verificare in Colab la struttura effettiva del repository e del Drive, senza avviare training.
3. Allineare gli entry point e `pose_estimation.py` alle funzioni di `common.paths` e al contratto dati.
4. Rendere espliciti il percorso del dataset, il checkpoint LoFTR, la cartella dello splat e il numero di iterazione dello splat, evitando percorsi relativi impliciti e valori fissi non configurabili.
5. Copiare lo snapshot dell'ambiente nel Drive condiviso, se utile al team, senza inserire nel repository dataset, checkpoint, splat o immagini generate.
6. Quando Marco avrà caricato i dati, verificare la presenza dei file e lanciare il primo esperimento controllato su `02Unicorn`.

## 5. Stato delle dipendenze

- **Autonomo per A:** pulizia notebook, analisi e correzione dei percorsi, controlli statici e test che non richiedono i dati.
- **In attesa di Marco:** disponibilità di MAD-Sim e del checkpoint LoFTR sul Drive condiviso.
- **Non ancora completato:** training 3DGS, stima pose e valutazione end-to-end su `02Unicorn`.

> Questo aggiornamento documenta soltanto ciò che è stato verificato e le attività pianificate. La compilazione delle estensioni e il superamento dei test non equivalgono alla riproduzione end-to-end di SplatPose.
