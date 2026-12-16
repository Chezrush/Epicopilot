# Le module de perception, expliqué — guide de soutenance

> But de ce document : comprendre et **savoir défendre à l'oral** chaque tâche et chaque fonction du module `ia/perception`. Pour chaque bloc : *ce que ça fait*, *pourquoi on l'a fait ainsi*, *les pièges*, et *les mots-clés* à ressortir.

Le module transforme chaque image d'une source vidéo (fichier, webcam, écran) en un objet `PerceptionFrame` : la cible suivie, les objets détectés, la grille d'obstacles et les latences. Tout tourne **en local** sur CUDA, MPS (Mac) ou CPU.

---

## 0. L'idée d'architecture (à dire en intro de soutenance)

Trois principes structurent tout le module :

1. **Séparer la logique pure des modèles d'IA.** La géométrie, le choix de la cible et la grille d'obstacles n'utilisent **aucun** réseau de neurones. Ce sont des maths et des structures de données. Conséquence : on les teste en millisecondes, sans GPU, sans télécharger de poids.
2. **Cacher les modèles derrière des interfaces** (`Detector`, `DepthModel`). Le pipeline ne connaît pas YOLO ni Depth Anything, il connaît deux *contrats*. On peut donc injecter de **faux modèles** en test (rapides et déterministes) et remplacer un modèle sans toucher au reste.
3. **Un contrat de données immuable** (`PerceptionFrame`). Tous les composants parlent le même langage, et une fois produit, un frame ne peut plus être modifié (`frozen`). Pas d'effet de bord surprise.

Le mot savant : **injection de dépendances** + **programmation par contrat**. C'est ce qui rend le code testable et le pilote (le contrôleur de vol, étapes suivantes) indépendant de la technologie de détection.

### Conventions valables partout
- **Angles** : azimut positif = cible **à droite** du centre ; élévation positive = cible **au-dessus**. En pixels, `y` augmente vers le bas.
- **Proximité** : nombre dans `[0, 1]`, où **1 = le plus proche**.
- **Durées** exposées en **millisecondes** (`*_ms`). Les horodatages viennent de `time.monotonic()` (en secondes) — une horloge qui ne recule jamais, contrairement à l'heure système.
- **Matériel** : choix automatique `cuda › mps › cpu`, repli vers CPU avec un avertissement si indisponible, **jamais** de plantage.

---

## Task 1 — Choix du matériel (`ia/perception/device.py`)

**Rôle :** décider sur quel processeur tourne l'IA, et ne jamais planter si le matériel demandé manque.

| Fonction | Ce qu'elle fait | Point à défendre |
|---|---|---|
| `is_available(device)` | `True` si `cuda`/`mps`/`cpu` est utilisable. | Isole les appels à PyTorch (`torch.cuda.is_available()`, `torch.backends.mps.is_available()`) en un seul endroit → facile à simuler en test (`monkeypatch`). |
| `best_available()` | Renvoie le meilleur dispo dans l'ordre `cuda → mps → cpu`. | Encode la **priorité matérielle** du projet en une boucle unique. |
| `select_device(preference="auto")` | Point d'entrée public. `"auto"` = meilleur dispo ; une préférence indisponible → **repli CPU + `RuntimeWarning`** ; valeur inconnue → `ValueError`. | La distinction **avertissement** (dégradation acceptable) vs **erreur** (faute de programmation) est un choix de conception, pas un hasard. |

**Piège classique :** confondre « matériel absent » (cas normal → warning + repli) et « valeur invalide type `"gpu"` » (bug d'appel → exception). Les deux sont traités différemment.

**Mots-clés :** CUDA, MPS (Metal Performance Shaders, le GPU des Mac Apple Silicon), *graceful degradation*, `monkeypatch`.

---

## Task 2 — Le contrat `PerceptionFrame` (`ia/perception/frame.py`)

**Rôle :** définir **une fois** toutes les structures de données que les autres modules échangent. Ce fichier **est** la documentation du contrat.

Toutes les dataclasses sont `frozen=True` (immuables) et utilisent des **tuples** (pas des listes) : une donnée produite ne peut plus être altérée par erreur en aval.

### Les structures

- **`TargetState`** (enum) : `LOCKED` (cible verrouillée), `LOST` (perdue temporairement), `NONE` (aucune). Une cible est **toujours** dans exactement un de ces états.
- **`Detection`** : une boîte détectée. `track_id` (identifiant de suivi, `None` tant que non confirmé), `class_name`, `confidence ∈ [0,1]`, `box = (x1,y1,x2,y2)`, et `keypoints` optionnels (17 points COCO pour les personnes).
  - Propriétés calculées : `width`, `height`, `area`, `center`. On les calcule à la demande plutôt que de les stocker → pas de risque d'incohérence.
- **`Target`** : une `Detection` **enrichie** par la géométrie : `azimuth_deg`, `elevation_deg`, `distance_m` (ou `None`), `torso_facing` (`"front"`/`"back"`/`"side"`/`None`).
- **`ObstacleGrid`** : la grille de proximité réduite (voir Task 6).
- **`StageLatencies`** : le temps de chaque étape (`capture_ms`, `detection_ms`, `depth_ms`, `total_ms`). `depth_ms=None` = profondeur non calculée sur cette image.
- **`PerceptionFrame`** : l'objet final qui agrège tout.

### Les validations (`__post_init__`) — le cœur de la robustesse

- `_finite_floats` : convertit en `float`, vérifie la longueur et **interdit NaN/infini**. Une valeur non finie qui se propage casse tout silencieusement plus loin ; on la bloque à la source.
- `_check_unit_interval` : force `[0,1]` pour les confiances et proximités.
- `Detection` refuse une **boîte inversée** (`x2 < x1`).
- `PerceptionFrame` impose des **invariants croisés** :
  - `error` renseigné **si et seulement si** `source_ok` est `False` ;
  - `target` présent **si et seulement si** l'état est `LOCKED` ;
  - `lost_for_ms` présent **si et seulement si** l'état est `LOST`.

**Piège classique :** croire qu'une dataclass `frozen` valide ses données toute seule. Non — c'est `__post_init__` qui le fait, et on y utilise `object.__setattr__` pour écrire malgré le `frozen`.

**Mots-clés :** dataclass immuable (`frozen`), invariant, *fail-fast*, format COCO 17 points, `FrozenInstanceError`.

---

## Task 3 — 🎓 Géométrie par sténopé (`ia/perception/geometry.py`)

**Rôle :** convertir des **pixels** en **angles** et en **distance réelle**, avec de simples maths (module `math`, aucun modèle).

### Le modèle du sténopé (*pinhole camera*)
Une caméra se modélise comme un trou minuscule : un point du monde se projette en ligne droite sur le capteur. La **focale en pixels** vaut :

```
f = (W/2) / tan(HFOV/2)
```

où `W` est la largeur de l'image et `HFOV` le champ de vision horizontal. Un point à `dx` pixels du centre est vu sous l'angle `atan(dx / f)`.

| Fonction | Formule / logique | À défendre |
|---|---|---|
| `focal_length_px(W, hfov)` | `(W/2)/tan(hfov/2)`. Rejette `hfov ∉ ]0,180[` et `W ≤ 0`. | La focale lie pixels et angles ; `HFOV=90°` sur `W=640` donne `f=320`. |
| `pixel_to_angles(x, y, W, H, hfov)` | `dx = x - W/2`, `dy = H/2 - y` (on inverse `y` car il descend), puis `atan(d/f)` en degrés. **Même focale** sur les deux axes (pixels carrés). | Centre → `(0,0)` ; bord droit à HFOV 90 → `+45°` ; haut → élévation **positive**. |
| `estimate_distance_m(h_px, H_m, W, hfov)` | `D = f·H / h_px`. Renvoie `None` si hauteur nulle/négative ou entrée non finie. | **Triangles semblables** : un objet de hauteur réelle connue (1,7 m) occupant `h` pixels donne sa distance. `None` plutôt qu'une exception = plus sûr en temps réel. |
| `torso_facing(keypoints, box_width)` | Compare les épaules COCO 5 (gauche) et 6 (droite). | Voir ci-dessous. |

**Orientation du buste — la subtilité géométrique :** une personne **de face** a son épaule gauche qui apparaît **à droite** de l'image (effet miroir). Donc `dx = x_gauche − x_droite > 0` → `"front"` ; `< 0` → `"back"` ; écart `|dx| < 0,15 × largeur` → `"side"`. Si une épaule a une confiance `< 0,5` (fréquent de dos ou si la personne est coupée), on renvoie `None` : mieux vaut **ne pas savoir** que se tromper.

**Piège classique :** oublier d'inverser l'axe `y` (`dy = H/2 - y`). Sinon le haut de l'image donnerait une élévation négative. Autre piège : utiliser une focale différente en vertical — ici on suppose des **pixels carrés**, une seule focale.

**Limite connue à assumer :** le DJI O4 est **grand-angle** ; la projection sténopé idéale ignore la distorsion de l'objectif, donc la distance se dégrade sur les bords. `HFOV` est une valeur provisoire à **mesurer**.

**Mots-clés :** modèle sténopé, focale, champ de vision (FOV), triangles semblables, keypoints COCO, effet miroir gauche/droite.

---

## Task 4 — Sources vidéo (`ia/perception/sources/`)

**Rôle :** fournir des images, quelle que soit l'origine (fichier, webcam, écran), derrière **une seule interface**.

### `base.py` — le socle
- **`VideoFrame`** (frozen) : `image` (BGR, HxWx3, uint8), `timestamp`, `index`.
- **`SourceError`** : exception maison pour toute panne de source.
- **`ensure_bgr(image)`** : convertit gris (2D) ou **BGRA** (4 canaux, ce que renvoie la capture d'écran) vers **BGR 3 canaux**. Les modèles attendent du BGR.
- **`VideoSource`** (classe abstraite) : `open()` / `read()` / `close()`, utilisable avec `with` (grâce à `__enter__`/`__exit__` qui garantit la fermeture).
- **`CaptureSource`** : socle commun aux sources basées sur `cv2.VideoCapture` (fichier + webcam). Patron **Template Method** : la logique commune de `read()` est écrite une fois, et chaque sous-classe ne redéfinit que les points variables (`_open_capture`, `_open_error_message`, `_end_of_stream`, `_pace`).

### Les trois sources
| Classe | Particularité |
|---|---|
| `FileSource(path, realtime=False)` | En mode `realtime`, `_pace()` attend jusqu'à `index / fps` secondes → relit la vidéo **à sa vitesse réelle**. Fin de fichier = `None` (normal). FPS de repli à 30 si le conteneur n'en déclare pas. |
| `WebcamSource(index=0)` | Une lecture qui échoue en plein flux = **panne** → `SourceError` (différent du fichier). |
| `ScreenSource(region=None)` | Utilise `mss`. L'image arrive en **BGRA** → `ensure_bgr`. `None` = écran principal ; sinon région `(gauche, haut, largeur, hauteur)`. |

**`open_source(kind, **kwargs)`** : fabrique une source par son nom (`"file"`/`"webcam"`/`"screen"`), sinon `ValueError`. Patron **Factory**.

**Piège classique :** traiter « fin de fichier » et « webcam qui lâche » pareil. L'un est normal (`None`), l'autre est une panne (`SourceError`) — distinction portée par `_end_of_stream()`.

**Mots-clés :** BGR vs BGRA, patrons *Template Method* et *Factory*, context manager (`with`), `cv2.VideoCapture`, `mss`, horloge monotone.

---

## Task 5 — 🎓 Machine à états de la cible (`ia/perception/tracking.py`)

**Rôle :** décider **qui** on suit et **dans quel état**, image après image.

### La machine à états
Trois états (`NONE`, `LOCKED`, `LOST`) et des transitions permises uniquement. On dessine le diagramme avant de coder :

```
NONE ──(cible choisie)──► LOCKED ──(id disparu)──► LOST
  ▲                          ▲                        │
  │                          └──(id réapparaît)───────┘
  └──────────── reset() ◄── (timeout + auto_reacquire) ─┘
```

### Les règles (et pourquoi)
- **Au verrouillage**, on choisit parmi les détections de la bonne classe **avec un `track_id`**, celle qui maximise `confidence × area` → la cible la plus sûre **et** la plus grosse (donc proche/importante).
- **Une fois verrouillé, on ne change jamais de cible tout seul** (`test_keeps_lock_even_if_better_appears`). Sécurité : le drone ne doit pas « sauter » sur un passant plus grand.
- **Si l'id verrouillé disparaît → `LOST`**, avec `lost_for_ms` mesuré depuis la dernière fois vu.
- **Ré-acquisition** uniquement si `auto_reacquire=True` **et** `lost_for_ms ≥ lost_timeout_ms`. Sinon on reste `LOST` (on attend).

| Méthode | Rôle |
|---|---|
| `update(detections, now)` | Fait avancer la machine et renvoie un `TrackingResult(state, detection, lost_for_ms)`. |
| `reset()` | Retour à `NONE`. |
| `lock(track_id)` | Verrouillage manuel d'un id (par le pilote humain). |
| `_best_candidate(...)` | La règle `confidence × area` isolée. |

**Piège classique :** laisser le suivi « re-choisir » automatiquement la meilleure cible à chaque image → la cible saute sans arrêt. Ici le verrou est **collant** par conception.

**Mots-clés :** machine à états finis (FSM), invariant d'état, verrou collant (*sticky lock*), score `confidence × area`, temporisation (*timeout*).

---

## Task 6 — 🎓 Grille d'obstacles (`ia/perception/obstacles.py`)

**Rôle :** réduire une carte de profondeur de centaines de milliers de pixels à une petite grille lisible (3×3 par défaut) exploitable par le pilote.

**`build_obstacle_grid(proximity_map, rows, cols, critical_threshold, timestamp)`**

1. **Valide les entrées** avant tout calcul : grille `≥ 1×1`, carte 2D, au moins un pixel par case, valeurs **finies dans `[0,1]`**, seuil dans `[0,1]`.
2. **Découpe** avec `np.array_split` sur l'axe 0 (lignes) puis l'axe 1 (colonnes) → gère les tailles **non divisibles** (100/3 → 34, 33, 33).
3. **Réduit chaque case par le 90ᵉ percentile** (pas le max), puis `critique = valeur ≥ seuil`.
4. **Construit** un `ObstacleGrid` avec des tuples et des `bool` Python.

**Pourquoi le 90ᵉ percentile et pas le maximum ?** Le max est **fragile** : un seul pixel aberrant (bruit du modèle, reflet) ferait croire à un obstacle critique → fausse alerte → freinage inutile. Le 90ᵉ percentile dit « 90 % des pixels sont en dessous » : un pixel isolé (~0,1 % d'une case) ne pèse rien, mais un vrai obstacle occupant ≥ 10 % de la case ressort. C'est un **estimateur robuste** aux valeurs aberrantes.

**Pièges évités dans le code :**
- `np.percentile` renvoie un `np.float64` et `valeur ≥ seuil` un `np.bool_` → on **reconvertit en `float`** pour obtenir un vrai `bool` Python (sinon les comparaisons strictes `is True` cassent).
- Garde `rows > height` : sans elle, `array_split` produirait des cases **vides** → `np.percentile([])` = `nan`.

**Mots-clés :** quantile / percentile, statistique d'ordre, robustesse aux valeurs aberrantes, *percentile pooling* (cousin du max-pooling), `np.array_split`.

---

## Task 7 — Détecteur YOLO26 + ByteTrack (`ia/perception/detection.py`)

**Rôle :** détecter et **suivre** les objets, derrière l'interface `Detector`.

| Élément | Rôle | À défendre |
|---|---|---|
| `Detector` (Protocol `@runtime_checkable`) | Le contrat : `detect(image_bgr) -> tuple[Detection, ...]`. | Le pipeline dépend de l'**interface**, pas de YOLO → injectable, testable avec des faux. |
| `default_weights(target_class, size="n")` | `"person"` → `yolo26{size}-pose.pt` (modèle *pose*, pour les 17 points) ; sinon `yolo26{size}.pt`. Valide `size ∈ {n,s,m,l,x}`. | Un seul endroit décide quels poids charger. |
| `YoloDetector` | Enveloppe Ultralytics : `model.track(persist=True, tracker="bytetrack.yaml", …)`. Import d'Ultralytics **paresseux** (dans `__init__`). | `persist=True` conserve les pistes entre images (c'est ce qui fait le *suivi*). Import tardif = tests rapides non pénalisés. |
| `_results_to_detections` | Convertit la sortie Ultralytics en nos `Detection` : `class_name` via `result.names`, `track_id=None` si `boxes.id is None`. | On transfère les tenseurs vers le CPU (`.cpu().numpy()`) avant conversion. |
| `_extract_keypoints` | Récupère les 17 points `(x, y, confiance)` par personne, ou `None` pour un modèle non-pose. | |
| `CombinedDetector(primary, secondary)` | Détections du principal (ids intacts) **puis** du secondaire avec `track_id=None` (via `dataclasses.replace`). | Deux ByteTrack indépendants produiraient des ids qui **se chevauchent** → seul le principal peut fournir la cible. |

**Le piège ByteTrack à connaître :** `boxes.id` est `None` tant que la piste n'est pas **confirmée**. Sur une image isolée on peut n'avoir aucun id ; c'est pourquoi le test passe l'image deux fois (`persist=True`). En flux réel, la confirmation arrive naturellement.

**Note licence :** Ultralytics est en **AGPL-3.0** → le dépôt l'est aussi. Le module `detection.py` est volontairement remplaçable (grâce au `Protocol`) si on voulait un modèle sous une autre licence.

**Mots-clés :** YOLO, détection d'objets, suivi multi-objets (MOT), ByteTrack, Protocol / *duck typing*, `dataclasses.replace`, AGPL-3.0.

---

## Task 8 — Profondeur Depth Anything V2 Small (`ia/perception/depth.py`)

**Rôle :** estimer, pour chaque pixel, à quel point c'est **proche** (dans `[0,1]`), derrière l'interface `DepthModel`.

| Élément | Rôle | À défendre |
|---|---|---|
| `DepthModel` (Protocol) | Contrat : `proximity(image_bgr) -> np.ndarray` (float32, même HxW, `[0,1]`, 1=proche). | Même logique d'injection que `Detector`. |
| `DEPTH_MODEL_ID` | `"depth-anything/Depth-Anything-V2-Small-hf"`. | **Seule** taille sous licence Apache-2.0. |
| `DepthEstimator(device, model_id=…)` | **Vérifie la licence AVANT de charger** : un `model_id` ≠ Small lève `ValueError` sans rien télécharger. Puis charge via `transformers` (`AutoImageProcessor` + `AutoModelForDepthEstimation`). | Base/Large/Giant sont CC-BY-NC-4.0 (non commercial) → **interdits**. La vérif précède même l'import de `transformers`. |
| `proximity(image_bgr)` | BGR→RGB, inférence en `torch.inference_mode()`, **ré-interpolation** (bicubique) à la taille d'entrée, puis normalisation. | |
| `_normalize_min_max(depth)` | Normalise `[0,1]` par image ; garde l'**image plate** (`high ≤ low` → zéros) pour éviter la division par zéro. | |

**La subtilité à expliquer :** Depth Anything renvoie une profondeur **relative inverse** (plus la valeur est grande, plus c'est proche). Après normalisation min-max, `1 = le plus proche` → exactement notre sémantique de proximité, **sans inversion**.

**La limite à assumer (c'est dans le docstring) :** la proximité est **relative à chaque image**, pas métrique. On ne peut pas comparer deux images entre elles, seulement les zones d'une même image. C'est pour ça que la **distance réelle** à la personne vient de la géométrie sténopé (Task 3), pas de la profondeur.

**Mots-clés :** estimation de profondeur monoculaire, carte de disparité / profondeur inverse, normalisation min-max, `torch.inference_mode`, interpolation bicubique, licence Apache-2.0 vs CC-BY-NC-4.0.

---

## Ce qui reste (pour situer)

- **Task 9** : configuration (`PerceptionConfig`, YAML) + `PerceptionPipeline` qui **assemble** tout ce qui précède, avec la gestion des pannes (jamais d'exception, toujours un frame `source_ok=False`).
- **Task 10** : démo (fenêtre OpenCV), benchmark (JSON de latences), overlay accessible, test de bout en bout.
- **Task 11** : licence AGPL, ADR, README.

---

## Antisèche « pourquoi ce choix »

| Question du jury | Réponse courte |
|---|---|
| Pourquoi des interfaces `Detector`/`DepthModel` ? | Testabilité (faux modèles) + remplaçabilité (licence). |
| Pourquoi `frozen` partout ? | Un frame produit ne doit jamais être modifié en aval → pas de bug d'effet de bord. |
| Pourquoi le 90ᵉ percentile ? | Robuste aux pixels aberrants, contrairement au max. |
| Pourquoi la distance par sténopé et pas par profondeur ? | La profondeur est **relative**, pas métrique ; le sténopé donne des **mètres**. |
| Pourquoi ne jamais changer de cible seul ? | Sécurité : le drone ne doit pas suivre un inconnu plus grand. |
| Pourquoi repli CPU avec warning ? | Dégrader proprement plutôt que planter en vol. |
| Pourquoi Depth Anything **Small** seulement ? | Seule taille Apache-2.0 ; les autres sont non commerciales (RGPD/licence). |
