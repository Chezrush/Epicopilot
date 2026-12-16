# Enregistrer un dataset de vol (Uncrashed)

Ce dataset sert à entraîner le pilote par **clonage de comportement** : pour chaque image du simulateur, les 4 commandes de sticks que tu appliquais au même instant.

> Spec : `docs/superpowers/specs/2026-12-10-dataset-recorder-design.md` · Plan : `docs/superpowers/plans/2026-12-10-dataset-recorder.md`

## Pré-requis matériel

- **RadioMaster Boxer** (EdgeTX) branchée en USB-C, en mode **« USB Joystick (HID) »**
  (menu EdgeTX : *SYS → Hardware* ou via le menu USB au branchement → choisir *USB Joystick*).
- **Uncrashed** lancé, fenêtre visible (c'est elle qu'on capture à l'écran).
- Tourne sur la **machine de vol** (le PC avec GPU), pas le Mac de dev.

## Trouver le mapping des axes

Les index d'axes dépendent de ta config EdgeTX (ordre AETR, TAER…). Pour les relever, petit script :

```python
import pygame
pygame.init(); pygame.joystick.init()
j = pygame.joystick.Joystick(0); j.init()
while True:
    pygame.event.pump()
    print([round(j.get_axis(i), 2) for i in range(j.get_numaxes())])
```

Bouge **un** stick à la fois et note quel index bouge → remplis `axis_map = (roll, pitch, yaw, throttle)` de `GamepadStickReader`.

## Convention des 4 canaux (⚠️ à figer avec le binôme)

Le modèle sortira ces mêmes valeurs, et le **pont** du binôme les enverra au sim/drone. Elles **doivent** être identiques des deux côtés.

| Canal | Plage | Sens |
|---|---|---|
| `roll` | `[-1, 1]` | + = droite |
| `pitch` | `[-1, 1]` | + = cabré (à confirmer) |
| `yaw` | `[-1, 1]` | + = droite |
| `throttle` | `[0, 1]` | 0 = gaz coupés, 1 = plein |

`pygame` renvoie les axes dans `[-1, 1]` → le **throttle** est remappé en `[0, 1]` via `(v + 1) / 2`. Vérifie les **signes** (un axe peut être inversé selon EdgeTX).

## Lancer un enregistrement

Branchement typique (l'enregistreur réutilise `ScreenSource` de la perception) :

```python
from ia.perception.sources.screen import ScreenSource
from ia.training.sticks import GamepadStickReader
from ia.training.storage import SessionWriter
from ia.training.recorder import FlightRecorder

source = ScreenSource(region=(0, 0, 1280, 720))   # fenêtre Uncrashed
sticks = GamepadStickReader(axis_map=(0, 1, 3, 2))
writer = SessionWriter("datasets", fps=30,
                       convention={"roll": [-1, 1], "pitch": [-1, 1],
                                   "yaw": [-1, 1], "throttle": [0, 1]})
n = FlightRecorder(source, sticks, writer).run()   # q / Ctrl-C pour arrêter
print(f"{n} images enregistrées dans {writer.session_dir}")
```

## Format sur disque

```
datasets/<session_AAAAMMJJ_HHMMSS>/
├── frames/000000.jpg, 000001.jpg, …
├── labels.csv       # timestamp,index,roll,pitch,yaw,throttle,frame
└── manifest.json    # fps, convention, frame_count, created_at
```

- Le `timestamp` d'une ligne est celui de **l'image** (horloge `time.monotonic()`), pas de l'écriture → synchro garantie.
- Chaque ligne est écrite au fil de l'eau : un Ctrl-C en plein vol laisse un `labels.csv` lisible.

## Bonnes pratiques de capture

- **Variété > quantité** : virages, montées/descentes, vitesses variées, plusieurs maps.
- **Enregistre des rattrapages d'erreur** (mets-toi en position bancale et corrige) — sinon le modèle ne saura jamais se récupérer (*covariate shift*).
- Commence par **10-15 min** pour valider la chaîne, puis vise **1-2 h** de vol propre et varié.

## Ne jamais versionner

`datasets/` est dans `.gitignore`. Aucune image, aucun label ne part sur git.
