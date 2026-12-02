# Come lavoriamo

## Branch
- `main` è protetto: si entra solo con Pull Request approvata da almeno 1 persona.
- Un branch per issue: `<ruolo>/<id>-<descrizione>`, ad es. `c/C2-stains-op`, `a/A3-save-artifacts`.
- Branch brevi (pochi giorni). Prima di aprire la PR: `git pull --rebase origin main`.

## Commit
- Messaggi brevi all'imperativo che citano la issue: `C2: add stain editing op (#12)`.
- Mai committare dati, splat, checkpoint, immagini generate, credenziali: vanno sul Drive condiviso (vedi `docs/DATA_CONTRACT.md`).

## Pull Request
- Descrivere cosa cambia e come è stato verificato (comando, notebook, screenshot).
- Reviewer suggerito: chi usa il tuo output (es. una PR di C → review di D).
- Chi modifica il codice originale di SplatPose (`gaussian_splatting/`, `pose_estimation.py`, `utils_pose_est.py`) avvisa in chat: lo usano tutti.

## Cartelle e proprietari
| Cartella | Owner |
|---|---|
| `envs/`, `scripts/`, codice originale SplatPose | A |
| `analysis/`, `extensions/`, `report/` | B |
| `editing/` | C |
| `detector/` | D |
| `common/poses.py`, `common/paths.py` | A |
| `common/io.py`, `common/eval.py`, `tests/` | B |
| `results/` | tutti (solo CSV/JSON di metriche) |

## Esperimenti riproducibili
- Gli artefatti condivisi si leggono e scrivono **solo** con `common/` (vedi `docs/DATA_CONTRACT.md`). Prima di ogni PR: `python -m pytest`.
- Ogni esperimento si lancia da uno script o notebook con seed esplicito.
- Le metriche finiscono in `results/` nel formato del contratto; le figure del report si generano dagli script.
- Su Colab: un oggetto alla volta, salvataggio su Drive dopo ogni step.
