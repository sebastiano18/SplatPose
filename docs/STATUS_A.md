# Aggiornamento lavori — Ruolo A (Federico)

**Data:** 3 dicembre 2026  
**Branch:** `a/A1-colab-environment` (derivato da `setup/roadmap`)  
**Stato generale:** ambiente Colab su Tesla T4 predisposto; estensioni CUDA compilate e verificate; percorsi centralizzati verificati con test automatici. La prima esecuzione end-to-end con i dati MAD-Sim non è ancora avviata.

## 1. Attività completate da Federico

### Ambiente Colab e CUDA

- Configurato il runtime Google Colab con GPU NVIDIA Tesla T4.
- Verificate le versioni del runtime: Python 3.13.16, PyTorch 2.14.1+cu130, CUDA 13.0.
- Verificata la disponibilità di CUDA e la capability 7.5 della T4.
- Compilata `diff-gaussian-rasterization`. Per risolvere l'errore di compilazione relativo a `std::uintptr_t`, `uint32_t` e `uint64_t`, è stato necessario aggiungere l'include `<cstdint>` e le dichiarazioni dei tipi a dimensione fissa in `rasterizer_impl.h`.
- Compilata anche `simple-knn`.
- Superato lo smoke test CUDA: import del rasterizer e chiamata dell'operazione `distCUDA2` su tensori CUDA.
- Eseguita la cella 5 aggiornata del notebook il 3 dicembre 2026: `TORCH_CUDA_ARCH_LIST = 7.5`, `PyTorch CUDA = 13.0` e `Compilazione terminata.`.
- Superata la verifica finale: GPU `Tesla T4`, CUDA `13.0`, import di `diff_gaussian_rasterization` e `simple_knn._C` riusciti, operazione `simple_knn_cuda.distCUDA2` su tensore CUDA completata con shape `(32,)`.

**Esito:** setup CUDA di base verificato nel runtime Colab personale di Federico. Questo non certifica ancora il setup sui runtime degli altri collaboratori, che dovranno eseguire autonomamente le celle di setup.

### Notebook, Drive condiviso e percorsi

- Preparato il notebook `00_setup_colab_splatpose.ipynb` per diagnostica, clone del branch, collegamento a Drive, installazione delle sole dipendenze mancanti, compilazione e verifica delle estensioni.
- Collegato il Drive condiviso e impostato `SPLATPOSE_ROOT=/content/drive/MyDrive/SplatPose_shared`.
- Verificato che `common.paths.root()` restituisca la root condivisa e che le classi configurate siano `02Unicorn`, `03Mallard`, `07Owl`, `16Cat`.
- Esteso `common/paths.py` con funzioni centralizzate per `data/`, `MAD-Sim_3dgs/`, `MAD-Sim_Subsets/` e `data/loftr/indoor_ds_new.ckpt`, mantenendo `mad_dir()` per il dataset originale.
- Verificato in Colab che Python carichi il modulo corretto da `/content/SplatPose/common/paths.py` e che le quattro funzioni restituiscano i percorsi attesi sotto `SPLATPOSE_ROOT`.
- **Eseguito il 3 dicembre 2026 `python -m pytest tests/test_common.py -q`: 18 passed in 6.98s.** I test del modulo `common.paths` sono quindi superati.
- Generato uno snapshot dell'ambiente (`colab_runtime_freeze.txt` e `colab_runtime.json`) nella cartella locale `/content/SplatPose/envs/`. Lo snapshot non è ancora stato copiato nel Drive condiviso.

**Nota:** la verifica dei percorsi e i test non dimostrano che dataset e checkpoint esistano già sul Drive; la loro presenza e integrità devono ancora essere controllate.

### Istruzioni per il team: come usare il notebook Colab condiviso

Il notebook è un documento condiviso, ma **ogni persona avvia il proprio runtime Colab**. Non si condivide la stessa GPU, RAM o sessione Python.

1. Aprire la cartella `SplatPose_shared` condivisa su Google Drive e aprire `00_setup_colab_splatpose.ipynb` con Google Colab.
2. Se la cartella condivisa non compare sotto `Il mio Drive`, aggiungerla come collegamento a `Il mio Drive`; in alternativa, usare nel notebook il percorso effettivo con cui è montata.
3. In Colab, scegliere un runtime con GPU (Runtime → Cambia tipo di runtime → GPU) e premere **Connetti**.
4. Eseguire le celle del notebook dall'alto verso il basso, seguendo le istruzioni. Ciascuno deve autorizzare il montaggio del proprio Drive: questo dà accesso alla cartella condivisa, non crea una seconda copia dei dati.
5. La cella 5 compila le estensioni CUDA nel runtime personale. Anche se Federico l'ha già eseguita, Marco, Sebastiano e Gabriele devono eseguirla nei rispettivi runtime: le librerie compilate nella sessione di Federico non vengono trasferite nelle loro sessioni.
6. Dopo un reset o una nuova sessione Colab, le dipendenze e le estensioni presenti solo nel runtime potrebbero dover essere reinstallate/ricompilate; seguire nuovamente le celle di setup.
7. Salvare dataset, checkpoint e risultati nella cartella Drive condivisa secondo il contratto dati. Evitare di sovrascrivere o cancellare gli artefatti degli altri; concordare nomi distinti per run ed esperimenti.

Il notebook condiviso può essere modificato da tutti gli utenti con permesso Editor: coordinare le modifiche alle celle comuni. Il codice sorgente resta versionato su GitHub; Drive è l'archivio condiviso per dati e artefatti di grandi dimensioni.



### Verifica degli artefatti condivisi — 3 dicembre 2026

Eseguito in Colab un controllo in sola lettura delle directory `splats/`, `runs/`, `synthetic/` e `detector/`.

- Tutte e quattro le directory esistono, ma risultano vuote.
- Non sono quindi disponibili splat, run, dataset sintetici o artefatti detector già prodotti nel Drive condiviso.

**Esito:** al momento non risultano artefatti di esperimenti precedenti recuperabili da queste directory. La produzione degli artefatti dipende dall'arrivo dei dati e dall'avvio della pipeline.

### Verifica effettiva del Drive condiviso — 3 dicembre 2026

Eseguito in Colab un controllo in sola lettura della struttura sotto `SPLATPOSE_ROOT`.

- Presente: `data/`.
- Assenti: `data/MAD-Sim/`, `data/MAD-Sim_3dgs/`, `data/MAD-Sim_Subsets/` e `data/loftr/`.
- Assente il checkpoint `data/loftr/indoor_ds_new.ckpt`.
- Presenti le cartelle principali `splats/`, `runs/`, `synthetic/` e `detector/`.
- Ispezionati i percorsi previsti per i tre dataset: nessuna delle tre cartelle dataset è attualmente presente.

**Esito:** i percorsi sono corretti, ma i dati richiesti non sono ancora stati caricati nel Drive condiviso. Non avviare training o pose estimation su dati reali finché MAD-Sim e il checkpoint richiesto non saranno disponibili. La disponibilità di `MAD-Sim_3dgs` e `MAD-Sim_Subsets` va verificata dopo il caricamento/preparazione da parte di Marco.

### Primo allineamento di `train_and_pose_est.py` — 3 dicembre 2026

- Il dataset di default viene ora risolto tramite `paths.mad_subsets_dir() / "0.8_0" / "pose"`; resta disponibile `-data_path` come override esplicito.
- L'output del modello 3DGS viene ora indirizzato a `paths.splat_dir(run_name, classe)`, con nome run configurabile tramite `-run_name` e default `<prefix>_s<seed>`.
- Lo script rifiuta classi fuori da `paths.CLASSES` e interrompe l'esecuzione con un errore esplicito se la directory dati della classe non esiste.
- La logica di training 3DGS, i parametri (incluse iterazioni e SH degree 0) e il calcolo delle metriche esistenti sono stati mantenuti.

**Verifica successiva di `pose_estimation.py` — 3 dicembre 2026**

L'ispezione del file sul branch ha confermato che le funzioni sono già predisposte per il contratto condiviso:
- `main_pose_estimation(..., data_dir=None, iteration=30000)` usa `paths.mad_dir()` come default per il dataset originale e costruisce il PLY usando la directory modello e l'iterazione esplicita.
- `evaluate_pose_estimation(..., data_dir=None, iteration=30000)` usa `paths.mad_subsets_dir() / "0.8_0"` per le classi del progetto e accetta override espliciti di dataset e iterazione.
- Entrambe verificano che la directory della classe e il PLY richiesto esistano prima di proseguire.
- `train_and_pose_est.py` passa già esplicitamente `data_dir=paths.mad_subsets_dir() / "0.8_0"` e `iteration=config["3dgs_iters"]`.

Non è stata introdotta una modifica artificiale a `pose_estimation.py`: il comportamento richiesto è già presente nel branch. Rimane da allineare `train_and_render.py` ai percorsi condivisi e da centralizzare il checkpoint LoFTR in `utils_pose_est.py`. La pipeline non è ancora stata eseguita end-to-end perché i dati non sono presenti sul Drive.


Sono stati esaminati `train_and_pose_est.py`, `train_and_render.py`, `pose_estimation.py`, `utils_pose_est.py` e `common/paths.py`.

Sono emerse queste differenze rispetto al contratto dati:

1. I due entry point hanno come classe predefinita `01Gorilla`; per il progetto dovremo passare esplicitamente una delle classi concordate, iniziando da `02Unicorn`.
2. `train_and_pose_est.py` usa come percorso predefinito `MAD-Sim_Subsets/0.8_0/pose`.
3. `train_and_render.py` usa come percorso predefinito `MAD-Sim_3dgs/`.
4. `pose_estimation.main_pose_estimation()`, se riceve `data_dir=None`, usa `MAD-Sim/`. Inoltre carica lo splat da `point_cloud/iteration_30000/point_cloud.ply` in modo fisso.
5. `utils_pose_est.pose_retrieval_loftr()` carica il checkpoint da `PAD_utils/model/indoor_ds_new.ckpt` e istanzia/carica LoFTR all'interno della funzione chiamata per ogni immagine.
6. Questi percorsi non sono ancora instradati in modo uniforme attraverso `SPLATPOSE_ROOT` e le funzioni di `common.paths`.

Il contratto dati prevede MAD-Sim e il checkpoint LoFTR nel Drive condiviso sotto `data/`, gli splat sotto `splats/<run>/<classe>/` e i risultati SplatPose sotto `runs/<run>/<classe>/`.

**Conseguenza:** non avviare ancora il training. Prima occorre concordare e implementare il passaggio esplicito dei percorsi, mantenendo compatibilità con il contratto dati.

## 3. Attività richieste o utili agli altri ruoli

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

1. Verificare la presenza effettiva e la struttura dei dataset e del checkpoint sul Drive condiviso, senza avviare training finché i dati necessari non sono disponibili.
2. Allineare `train_and_render.py` a `common.paths` e al contratto dati; centralizzare il checkpoint LoFTR in `utils_pose_est.py`.
3. Rendere espliciti il percorso del dataset, il checkpoint LoFTR, la cartella dello splat e il numero di iterazione dello splat, evitando percorsi relativi impliciti e valori fissi non configurabili.
4. Copiare lo snapshot dell'ambiente nel Drive condiviso, se utile al team, senza inserire nel repository dataset, checkpoint, splat o immagini generate.
5. Quando Marco avrà caricato i dati, verificare la presenza dei file e lanciare il primo esperimento controllato su `02Unicorn`.

## 5. Stato delle dipendenze

- **Completato da A:** setup CUDA nel runtime personale, compilazione e verifica delle due estensioni.
- **Completato da A:** estensione di `common.paths.py`, verifica dei percorsi in Colab e test automatici `tests/test_common.py` (18 passed).
- **Completato parzialmente da A:** primo allineamento di `train_and_pose_est.py` per dataset di training e destinazione dello splat.
- **Verificato da A:** `pose_estimation.py` usa già i percorsi MAD-Sim centralizzati, supporta dataset e iterazione espliciti e controlla la presenza di dataset e PLY.
- **Autonomo per A:** allineare `train_and_render.py` e `utils_pose_est.py`; aggiungere test mirati senza dipendere dai dataset.
- **In attesa di Marco:** caricamento di MAD-Sim e del checkpoint LoFTR sul Drive condiviso; preparazione e conferma della struttura degli output `MAD-Sim_3dgs` e dei subset. Il controllo Colab del 3 dicembre ha confermato che queste cartelle non sono ancora presenti.
- **Non ancora completato:** training 3DGS, stima pose e valutazione end-to-end su `02Unicorn`.

> Questo aggiornamento documenta soltanto ciò che è stato verificato e le attività pianificate. La compilazione delle estensioni e il superamento dei test dei percorsi non equivalgono alla riproduzione end-to-end di SplatPose.
