# Module de perception — Plan d'implémentation

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal :** transformer chaque image d'une source vidéo (fichier, webcam, écran) en un `PerceptionFrame` qui contient la cible suivie, les objets détectés, la grille d'obstacles et les latences. Le tout tourne en local sur CUDA, MPS ou CPU.

**Architecture :**
- La logique pure (géométrie, choix de la cible, grille d'obstacles) n'utilise aucun modèle. Elle est testée rapidement, et c'est toi qui l'écris.
- Les modèles (YOLO26 + ByteTrack, Depth Anything V2 Small) sont enveloppés derrière deux interfaces simples (`Detector`, `DepthModel`). Le pipeline les reçoit par injection, ce qui permet de le tester avec des faux modèles.
- Deux commandes en ligne de commande : `demo` (affichage) et `bench` (mesures).

**Tech Stack :** Python 3.12, uv, Ultralytics (YOLO26, ByteTrack), PyTorch, Hugging Face `transformers` (Depth Anything V2 Small), OpenCV, mss (capture d'écran), PyYAML, pytest, ruff.

**Spec :** `docs/superpowers/specs/2026-11-05-perception-design.md`

## Global Constraints

- Python **3.12** (`uv python pin 3.12`). Dépendances verrouillées dans `uv.lock`.
- Matériel choisi automatiquement : `cuda` › `mps` › `cpu`. Si le matériel demandé est indisponible, **repli vers le CPU avec un avertissement**, jamais un plantage.
- Inférence **100 % locale** : aucun appel réseau, sauf le téléchargement des poids au premier lancement.
- Modèle de profondeur : **uniquement** `depth-anything/Depth-Anything-V2-Small-hf` (Apache-2.0). Base, Large et Giant sont interdits (CC-BY-NC-4.0).
- Licence du dépôt : **AGPL-3.0**, à cause d'Ultralytics.
- Aucun poids de modèle, aucune vidéo, aucune image de personne versionnés. Les tests génèrent leurs vidéos dans `tmp_path`.
- Convention des angles : **azimut positif = cible à droite** du centre, **élévation positive = cible au-dessus** du centre. En pixels, `y` augmente vers le bas.
- Proximité : nombre dans **[0, 1], où 1 = le plus proche**.
- Toutes les durées exposées sont en **millisecondes** (`*_ms`). Tous les horodatages viennent de `time.monotonic()`, en secondes.
- **Règle CLAUDE.md : aucun `git commit` sans ordre explicite de l'utilisateur.** Les étapes « Commit » ci-dessous consistent à **proposer** le commit (fichiers + message), pas à le faire.
- **Mode prof :** les tâches marquées 🎓 sont écrites **par l'utilisateur**. Claude fournit les tests, explique la notion, puis relit le code. Il n'écrit l'implémentation que si l'utilisateur le demande.

## Review Focus

1. **Image de capture d'écran en BGRA** (4 canaux, ce que renvoie mss) ou image en niveaux de gris : elle est convertie en BGR 3 canaux avant les modèles. → test `test_ensure_bgr_*`, tâche 4.
2. **Boîte de hauteur nulle, ou cible collée au bord de l'image** : la distance vaut `None` et les angles restent finis, sans exception. → `test_distance_zero_height_is_none`, tâche 3.
3. **Points d'épaules absents ou peu fiables** (confiance < 0,5, fréquent quand la personne est de dos ou coupée) : `torso_facing` vaut `None`. → `test_torso_low_confidence_is_none`, tâche 3.
4. **Webcam débranchée en plein flux** : le pipeline renvoie un frame `source_ok=False` avec le message d'erreur, et l'état `LOST` si une cible était verrouillée. → `test_source_error_yields_error_frame`, tâche 9.
5. **Profondeur désactivée ou trop lente** : `obstacles=None` (désactivée) ou grille réutilisée avec son ancien horodatage. Le pilote doit pouvoir faire la différence. → `test_depth_disabled_gives_none`, `test_depth_every_n_reuses_grid`, tâche 9.

---

### Task 1 : Socle du projet, choix du matériel et CI

**Files :**
- Create : `pyproject.toml`, `.python-version` (via uv), `ia/__init__.py`, `ia/perception/__init__.py`, `ia/perception/device.py`, `test/perception/test_device.py`, `.github/workflows/ci.yml`
- Delete : `ia/perception/.gitkeep`, `test/.gitkeep` (les dossiers ne sont plus vides)

**Interfaces :**
- Produces : `select_device(preference: str = "auto") -> str`, qui renvoie `"cuda"`, `"mps"` ou `"cpu"`.

- [ ] **Step 1 : Initialiser le projet.**
  - Lancer `uv init --lib --name epicopilot`, puis le réduire au strict nécessaire, et `uv python pin 3.12`.
  - Dans `pyproject.toml` :
    - le package construit est `ia` (hatchling, `packages = ["ia"]`) ;
    - dépendances : `ultralytics>=8.4`, `torch`, `transformers`, `opencv-python`, `mss`, `pyyaml`, `numpy` ;
    - groupe dev : `pytest`, `ruff` ;
    - pytest : `testpaths = ["test"]`, marqueurs `slow` (charge de vrais modèles) et `hardware` (webcam ou écran), avec `addopts = "-m 'not slow and not hardware'"` ;
    - ruff : `line-length = 100`.
  - Lancer `uv sync`.
- [ ] **Step 2 : Écrire les tests qui doivent échouer, dans `test/perception/test_device.py`.**

```python
def test_auto_prefers_cuda(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    assert select_device("auto") == "cuda"

def test_auto_uses_mps_without_cuda(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    monkeypatch.setattr("torch.backends.mps.is_available", lambda: True)
    assert select_device("auto") == "mps"

def test_unavailable_request_falls_back_to_cpu_with_warning(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    with pytest.warns(RuntimeWarning, match="cuda"):
        assert select_device("cuda") == "cpu"

def test_invalid_preference_raises():
    with pytest.raises(ValueError, match="auto, cuda, mps, cpu"):
        select_device("gpu")
```

- [ ] **Step 3 : Vérifier qu'ils échouent.** `uv run pytest test/perception/test_device.py -v`. Résultat attendu : FAIL (import error).
- [ ] **Step 4 : Implémenter `select_device` dans `ia/perception/device.py`.** Le message de `ValueError` liste les valeurs acceptées.
- [ ] **Step 5 : Vérifier.** `uv run pytest -v && uv run ruff check .`. Résultat attendu : 4 tests passés, ruff propre.
- [ ] **Step 6 : CI.** `.github/workflows/ci.yml`, déclenché sur `push` et `pull_request` : `astral-sh/setup-uv`, `uv sync`, `uv run ruff check .`, `uv run ruff format --check .`, `uv run pytest`. On lance uniquement les tests rapides : les modèles sont trop lourds pour la CI.
- [ ] **Step 7 : Proposer le commit** : `chore: socle python (uv), choix du matériel et CI`.

---

### Task 2 : Le contrat `PerceptionFrame`

**Files :**
- Create : `ia/perception/frame.py`, `test/perception/test_frame.py`

**Interfaces :**
- Produces (toutes les dataclasses sont `frozen=True` et utilisent des tuples, pas de listes) :

```python
class TargetState(Enum): LOCKED = "locked"; LOST = "lost"; NONE = "none"

Box = tuple[float, float, float, float]          # x1, y1, x2, y2 en pixels
Keypoint = tuple[float, float, float]            # x, y, confiance (format COCO, 17 points)

@dataclass(frozen=True)
class Detection:
    track_id: int | None
    class_name: str
    confidence: float
    box: Box
    keypoints: tuple[Keypoint, ...] | None = None
    # propriétés : width, height, area, center -> tuple[float, float]

@dataclass(frozen=True)
class Target:
    detection: Detection
    azimuth_deg: float
    elevation_deg: float
    distance_m: float | None
    torso_facing: Literal["front", "back", "side"] | None

@dataclass(frozen=True)
class ObstacleGrid:
    rows: int
    cols: int
    proximity: tuple[tuple[float, ...], ...]   # [ligne][colonne], dans [0,1]
    critical: tuple[tuple[bool, ...], ...]
    timestamp: float                           # horodatage de l'image qui a servi à la calculer

@dataclass(frozen=True)
class StageLatencies:
    capture_ms: float
    detection_ms: float
    depth_ms: float | None                     # None = profondeur pas calculée sur cette image
    total_ms: float

@dataclass(frozen=True)
class PerceptionFrame:
    index: int
    timestamp: float
    source_ok: bool
    error: str | None
    target_state: TargetState
    target: Target | None
    lost_for_ms: float | None
    detections: tuple[Detection, ...]
    obstacles: ObstacleGrid | None
    latencies: StageLatencies
```

- [ ] **Step 1 : Tests.**
  - `test_detection_geometry` : la boîte `(10, 20, 50, 100)` donne `width == 40`, `height == 80`, `area == 3200` et `center == (30, 60)`.
  - `test_frame_is_immutable` : assigner un champ de `PerceptionFrame` lève `dataclasses.FrozenInstanceError`.
  - `test_target_state_values` : les valeurs de l'enum sont `"locked"`, `"lost"` et `"none"`.
- [ ] **Step 2 : Les lancer et vérifier qu'ils échouent.**
- [ ] **Step 3 : Implémenter `frame.py`**, avec un docstring par champ (unité et convention). Ce fichier **est** la documentation du contrat.
- [ ] **Step 4 : Vérifier.** `uv run pytest test/perception/test_frame.py -v`. Résultat attendu : PASS.
- [ ] **Step 5 : Proposer le commit** : `feat(perception): contrat PerceptionFrame`.

---

### Task 3 : 🎓 Géométrie (angles, distance, orientation du buste)

> **Notion :** le modèle sténopé. La focale en pixels vaut `f = (W/2) / tan(HFOV/2)`. Un point situé à `dx` pixels du centre est vu sous l'angle `atan(dx / f)`. Un objet de hauteur réelle `H`, qui fait `h` pixels à l'image, est à une distance `D = f·H / h`. **À toi d'écrire l'implémentation**, les tests ci-dessous sont la spécification.

**Files :**
- Create : `ia/perception/geometry.py`, `test/perception/test_geometry.py`

**Interfaces :**
- Produces :
  - `focal_length_px(image_width: int, hfov_deg: float) -> float`
  - `pixel_to_angles(x: float, y: float, image_width: int, image_height: int, hfov_deg: float) -> tuple[float, float]`, qui renvoie `(azimut, élévation)` en degrés, avec la même focale pour les deux axes (pixels carrés)
  - `estimate_distance_m(box_height_px: float, real_height_m: float, image_width: int, hfov_deg: float) -> float | None`
  - `torso_facing(keypoints: tuple[Keypoint, ...] | None, box_width: float) -> Literal["front", "back", "side"] | None`. Il utilise les points COCO 5 (épaule gauche) et 6 (épaule droite).

- [ ] **Step 1 : Tests** (exemple : W=640, H=480, HFOV=90°, donc f=320).

```python
def test_focal():            assert focal_length_px(640, 90) == pytest.approx(320.0)
def test_center_is_zero():   assert pixel_to_angles(320, 240, 640, 480, 90) == pytest.approx((0.0, 0.0))
def test_right_edge_is_45(): assert pixel_to_angles(640, 240, 640, 480, 90) == pytest.approx((45.0, 0.0))
def test_top_is_positive():  assert pixel_to_angles(320, 0, 640, 480, 90)[1] == pytest.approx(36.8699, abs=1e-3)
def test_distance():         assert estimate_distance_m(160, 1.7, 640, 90) == pytest.approx(3.4)
def test_distance_zero_height_is_none(): assert estimate_distance_m(0, 1.7, 640, 90) is None
def test_invalid_fov_raises():
    with pytest.raises(ValueError): focal_length_px(640, 180)   # HFOV doit être dans ]0, 180[
```

  Tests de `torso_facing` (17 points, seuls les points 5 et 6 comptent ; `box_width=100`) :
  - épaule gauche à x=70 et épaule droite à x=30, confiances 0,9 → `"front"` (de face, la gauche de la personne apparaît à droite de l'image) ;
  - gauche à x=30 et droite à x=70 → `"back"` ;
  - écart `|dx| < 0.15 × box_width` (par exemple 52 et 48) → `"side"` ;
  - `test_torso_low_confidence_is_none` : une épaule avec une confiance de 0,3 → `None` ;
  - `keypoints=None` → `None`.
- [ ] **Step 2 : Vérifier qu'ils échouent.**
- [ ] **Step 3 : L'utilisateur implémente `geometry.py`** avec `math` uniquement. Claude relit et explique ses éventuelles erreurs.
- [ ] **Step 4 : Vérifier.** `uv run pytest test/perception/test_geometry.py -v`. Résultat attendu : PASS.
- [ ] **Step 5 : Proposer le commit** : `feat(perception): géométrie sténopé (angles, distance, buste)`.

---

### Task 4 : Sources vidéo

**Files :**
- Create : `ia/perception/sources/__init__.py`, `sources/base.py`, `sources/file.py`, `sources/webcam.py`, `sources/screen.py`, `test/perception/test_sources.py`

**Interfaces :**
- Produces :

```python
@dataclass(frozen=True)
class VideoFrame:
    image: np.ndarray        # BGR, HxWx3, uint8
    timestamp: float         # time.monotonic() au moment de la capture
    index: int               # 0, 1, 2… dans l'ordre de lecture

class SourceError(Exception): ...

class VideoSource(ABC):      # utilisable avec `with`
    def open(self) -> None: ...            # lève SourceError si impossible à ouvrir
    def read(self) -> VideoFrame | None: ... # None = fin du flux ; lève SourceError en cas de panne
    def close(self) -> None: ...

def ensure_bgr(image: np.ndarray) -> np.ndarray   # gris (2D) ou BGRA (4 canaux) -> BGR 3 canaux

class FileSource(VideoSource):   def __init__(self, path: str | Path, realtime: bool = False)
class WebcamSource(VideoSource): def __init__(self, index: int = 0)
class ScreenSource(VideoSource): def __init__(self, region: tuple[int, int, int, int] | None = None)  # (gauche, haut, largeur, hauteur) ; None = écran principal
def open_source(kind: str, **kwargs) -> VideoSource   # "file" | "webcam" | "screen", sinon ValueError
```

- [ ] **Step 1 : Tests.** Une fixture `tiny_video(tmp_path)` écrit 5 images de 64×48 à 10 FPS avec `cv2.VideoWriter` (codec `mp4v`).
  - `test_file_reads_all_frames_then_none` : 5 images, avec les index 0 à 4, puis `None`.
  - `test_file_missing_raises` : `FileSource("absent.mp4").open()` lève `SourceError`, et le message contient le chemin.
  - `test_file_realtime_respects_fps` : lire les 5 images avec `realtime=True` prend au moins 0,35 s.
  - `test_ensure_bgr_from_bgra` et `test_ensure_bgr_from_gray` : la sortie a la forme `(48, 64, 3)`.
  - `test_open_source_unknown_kind_raises`.
  - `test_webcam_reads_one_frame` et `test_screen_reads_one_frame`, marqués `@pytest.mark.hardware`.
- [ ] **Step 2 : Vérifier qu'ils échouent.**
- [ ] **Step 3 : Implémenter les sources.**
  - Fichier et webcam : `cv2.VideoCapture`. En mode `realtime`, on attend jusqu'à `index / fps` secondes après le début.
  - Écran : `mss`, puis `ensure_bgr` sur l'image BGRA.
  - Une capture qui échoue en plein flux (`read()` renvoie `False` sur une webcam) lève `SourceError`. Pour un fichier, c'est la fin normale du flux, donc `None`.
- [ ] **Step 4 : Vérifier.** `uv run pytest test/perception/test_sources.py -v`. Résultat attendu : PASS (les tests `hardware` sont désélectionnés). En local, avec une webcam : `uv run pytest -m hardware`.
- [ ] **Step 5 : Proposer le commit** : `feat(perception): sources vidéo fichier, webcam et écran`.

---

### Task 5 : 🎓 Choix et suivi de la cible

> **Notion :** la machine à états. La cible est toujours dans un seul état (`NONE`, `LOCKED` ou `LOST`), et seules certaines transitions sont permises. Dessine le diagramme avant de coder. **À toi d'écrire l'implémentation.**

**Files :**
- Create : `ia/perception/tracking.py`, `test/perception/test_tracking.py`

**Interfaces :**
- Consumes : `Detection` et `TargetState` (tâche 2).
- Produces :

```python
@dataclass(frozen=True)
class TrackingResult:
    state: TargetState
    detection: Detection | None
    lost_for_ms: float | None

class TargetTracker:
    def __init__(self, target_class: str, lost_timeout_ms: float = 2000.0, auto_reacquire: bool = False)
    def update(self, detections: Sequence[Detection], now: float) -> TrackingResult
    def reset(self) -> None            # retour à NONE
    def lock(self, track_id: int) -> None
```

Règles (spec §8.3 bis) :
- Au verrouillage, on choisit, parmi les détections de `target_class` qui ont un `track_id`, celle qui a le meilleur `confidence × area`.
- Une fois verrouillé, on **ne change jamais de cible tout seul**.
- Si l'identifiant verrouillé disparaît, l'état passe à `LOST`, avec `lost_for_ms` mesuré depuis la dernière fois qu'il a été vu.
- Si `auto_reacquire=True` et que `lost_for_ms >= lost_timeout_ms`, on rechoisit une cible avec la même règle. Sinon, on reste en `LOST`.

- [ ] **Step 1 : Tests.**
  - `test_initial_none`
  - `test_locks_best_score` : la personne A (confiance 0,9, aire 100) perd contre la personne B (0,6, aire 400).
  - `test_ignores_other_classes_and_untracked`
  - `test_keeps_lock_even_if_better_appears`
  - `test_lost_duration` : verrouillé à t=10,0, absent à t=10,5 → `LOST` et `lost_for_ms == pytest.approx(500)`.
  - `test_no_reacquire_by_default`
  - `test_auto_reacquire_after_timeout`
  - `test_reset_returns_none`
  - `test_manual_lock`
- [ ] **Step 2 : Vérifier qu'ils échouent.**
- [ ] **Step 3 : L'utilisateur implémente `tracking.py`.** Claude relit.
- [ ] **Step 4 : Vérifier.** Résultat attendu : PASS.
- [ ] **Step 5 : Proposer le commit** : `feat(perception): machine à états de la cible`.

---

### Task 6 : 🎓 Grille d'obstacles

> **Notion :** réduire une carte de profondeur (des centaines de milliers de pixels) à quelques cases lisibles par le pilote. On prend le **90ᵉ percentile** de chaque case, pas le maximum : un pixel aberrant ne doit pas déclencher une alerte. **À toi d'écrire l'implémentation.**

**Files :**
- Create : `ia/perception/obstacles.py`, `test/perception/test_obstacles.py`

**Interfaces :**
- Consumes : `ObstacleGrid` (tâche 2).
- Produces : `build_obstacle_grid(proximity_map: np.ndarray, rows: int, cols: int, critical_threshold: float, timestamp: float) -> ObstacleGrid`. L'entrée est un tableau HxW de float, dans [0,1], où 1 = proche. Le découpage utilise `np.array_split`, donc des tailles non divisibles sont acceptées.

- [ ] **Step 1 : Tests.**
  - `test_right_column_obstacle` : une carte 90×90 à zéro, avec la tiers droite à 1,0, en grille 3×3 et un seuil de 0,8 → la colonne 2 vaut 1,0 et `critical=True` ; les autres valent 0,0 et `False`.
  - `test_uneven_size` : une carte 100×101 en grille 3×3 produit bien 3×3 cases.
  - `test_percentile_ignores_single_outlier` : une case à 0 avec un seul pixel à 1 garde une valeur inférieure au seuil de 0,8.
  - `test_invalid_grid_raises` : `rows=0` → `ValueError`.
  - `test_out_of_range_raises` : une valeur de 1,5 dans la carte → `ValueError`.
- [ ] **Step 2 : Vérifier qu'ils échouent.**
- [ ] **Step 3 : L'utilisateur implémente `obstacles.py`.** Claude relit.
- [ ] **Step 4 : Vérifier.** Résultat attendu : PASS.
- [ ] **Step 5 : Proposer le commit** : `feat(perception): grille d'obstacles`.

---

### Task 7 : Détecteur YOLO26 + ByteTrack

**Files :**
- Create : `ia/perception/detection/__init__.py`, `detection/yolo.py`, `test/perception/test_yolo.py`

**Interfaces :**
- Consumes : `Detection` (tâche 2).
- Produces :

```python
class Detector(Protocol):
    def detect(self, image_bgr: np.ndarray) -> tuple[Detection, ...]: ...

def default_weights(target_class: str, size: str = "n") -> str
    # "person" -> f"yolo26{size}-pose.pt", sinon -> f"yolo26{size}.pt" ; size ∈ {n, s, m, l, x}, sinon ValueError

class YoloDetector:  # implémente Detector
    def __init__(self, weights: str, device: str, conf: float = 0.25, tracker: str = "bytetrack.yaml")

class CombinedDetector:  # implémente Detector (second modèle optionnel, spec §8.3 bis)
    def __init__(self, primary: Detector, secondary: Detector)
    # Renvoie les détections du principal, puis celles du secondaire avec track_id=None :
    # deux ByteTrack séparés produiraient des identifiants qui se chevauchent,
    # donc seul le principal peut fournir la cible.
```

- [ ] **Step 1 : Tests.**
  - `test_default_weights_person_uses_pose` → `"yolo26n-pose.pt"`.
  - `test_default_weights_object` : `default_weights("car", "s")` → `"yolo26s.pt"`.
  - `test_default_weights_bad_size_raises`.
  - `test_combined_strips_secondary_track_ids` : avec deux faux détecteurs, le résultat contient d'abord les détections du principal, avec leurs identifiants, puis celles du secondaire, avec `track_id is None`.
  - `test_detects_people_on_bus` (`@pytest.mark.slow`) : sur l'image `ultralytics.utils.ASSETS / "bus.jpg"`, avec le détecteur pose sur `select_device()`, on obtient au moins une détection `person` avec 17 points et un `track_id` entier.
- [ ] **Step 2 : Vérifier qu'ils échouent.**
- [ ] **Step 3 : Implémenter.**
  - Utiliser `model.track(image, persist=True, tracker=..., device=..., conf=..., verbose=False)`.
  - Convertir chaque résultat en `Detection` : `class_name` vient de `result.names` ; `track_id` vaut `None` quand `boxes.id` est `None` (ByteTrack n'a pas encore confirmé la piste).
  - Les poids sont téléchargés par Ultralytics dans son propre cache, jamais dans le dépôt.
- [ ] **Step 4 : Vérifier.** `uv run pytest test/perception/test_yolo.py -v`, puis `uv run pytest -m slow test/perception/test_yolo.py -v`. Résultat attendu : PASS.
- [ ] **Step 5 : Proposer le commit** : `feat(perception): détecteur YOLO26 avec suivi ByteTrack`.

---

### Task 8 : Estimateur de profondeur (Depth Anything V2 Small)

**Files :**
- Create : `ia/perception/depth/__init__.py`, `depth/estimator.py`, `test/perception/test_depth.py`

**Interfaces :**
- Produces :

```python
class DepthModel(Protocol):
    def proximity(self, image_bgr: np.ndarray) -> np.ndarray: ...  # float32, même HxW que l'entrée, dans [0,1], 1 = proche

DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"   # seule taille sous licence Apache-2.0

class DepthEstimator:  # implémente DepthModel
    def __init__(self, device: str, model_id: str = DEPTH_MODEL_ID)
```

- [ ] **Step 1 : Tests.**
  - `test_refuses_non_small_model` : `DepthEstimator("cpu", "depth-anything/Depth-Anything-V2-Large-hf")` lève `ValueError`, et le message mentionne la licence. Le modèle ne doit pas être téléchargé avant cette vérification.
  - `test_proximity_shape_and_range` (`@pytest.mark.slow`) : sur `bus.jpg`, la sortie a le même HxW que l'entrée, le type `float32`, un minimum ≥ 0 et un maximum ≤ 1.
- [ ] **Step 2 : Vérifier qu'ils échouent.**
- [ ] **Step 3 : Implémenter.**
  - Utiliser `transformers` (`AutoImageProcessor` + `AutoModelForDepthEstimation`), sur le bon `device`, en `torch.inference_mode()`.
  - Convertir l'image de BGR vers RGB.
  - Redimensionner la sortie à la taille de l'entrée.
  - La sortie du modèle est une profondeur relative inverse (plus c'est grand, plus c'est proche). On la normalise min-max **par image** vers [0,1].
  - Limite connue à documenter dans le docstring : la proximité est **relative à l'image**, pas métrique.
- [ ] **Step 4 : Vérifier.** `uv run pytest test/perception/test_depth.py -v`, puis avec `-m slow`. Résultat attendu : PASS.
- [ ] **Step 5 : Proposer le commit** : `feat(perception): profondeur Depth Anything V2 Small`.

---

### Task 9 : Configuration et pipeline

**Files :**
- Create : `ia/perception/config.py`, `ia/perception/pipeline.py`, `configs/perception.yaml`, `test/perception/test_config.py`, `test/perception/test_pipeline.py`

**Interfaces :**
- Consumes : tout ce qui précède.
- Produces :

```python
class ConfigError(Exception): ...

@dataclass(frozen=True)
class PerceptionConfig:
    source: str = "file"                         # file | webcam | screen
    source_path: str | None = None
    webcam_index: int = 0
    screen_region: tuple[int, int, int, int] | None = None
    realtime: bool = True
    device: str = "auto"
    target_class: str = "person"
    model_size: str = "n"
    extra_weights: str | None = None              # second modèle YOLO optionnel (spec §8.3 bis)
    hfov_deg: float = 120.0                       # À MESURER sur le DJI O4 ; valeur provisoire
    real_heights_m: dict[str, float] = {"person": 1.7}   # via field(default_factory=...)
    depth_enabled: bool = True
    depth_every_n: int = 1
    grid_rows: int = 3
    grid_cols: int = 3
    critical_threshold: float = 0.8
    lost_timeout_ms: float = 2000.0
    auto_reacquire: bool = False

def load_config(path: str | Path) -> PerceptionConfig

class PerceptionPipeline:
    def __init__(self, config: PerceptionConfig, source: VideoSource, detector: Detector,
                 depth: DepthModel | None, tracker: TargetTracker,
                 clock: Callable[[], float] = time.monotonic)
    def step(self) -> PerceptionFrame | None     # None = fin du flux

def build_pipeline(config: PerceptionConfig) -> PerceptionPipeline
    # crée les vrais objets : device via select_device, YoloDetector(default_weights(target_class, model_size)),
    # enveloppé dans CombinedDetector si extra_weights est défini, DepthEstimator si depth_enabled, TargetTracker
```

Comportement de `step()` :
1. Lire une image en chronométrant la capture.
2. `detector.detect`, puis `tracker.update`.
3. Si une détection est verrouillée, calculer le `Target` avec la géométrie (tâche 3), à partir du centre de la boîte, de sa hauteur et de `real_heights_m.get(class)`. Si la classe n'a pas de hauteur connue, `distance_m=None`.
4. Profondeur, seulement si `depth` n'est pas `None`, `depth_enabled` est vrai et `index % depth_every_n == 0`. Sinon, réutiliser la dernière grille (avec son ancien `timestamp`) et `depth_ms=None`.
5. **Toute exception** de la source (`SourceError`), du détecteur ou de la profondeur produit un frame avec `source_ok=False`, `error=str(exc)`, `detections=()`, et l'état `LOST` si une cible était verrouillée, sinon `NONE`. On ne lève jamais d'exception.

- [ ] **Step 1 : Tests de configuration.**
  - `test_load_example_config` : `configs/perception.yaml` se charge.
  - `test_unknown_key_suggests` : la clé `target_clas` lève `ConfigError`, et le message contient `target_class` (suggestion via `difflib.get_close_matches`).
  - `test_invalid_value_names_field` : `depth_every_n: 0` lève `ConfigError`, et le message contient `depth_every_n`.
  - `test_file_source_requires_path`.
- [ ] **Step 2 : Tests du pipeline**, avec des faux objets (`FakeSource`, `FakeDetector`, `FakeDepth`) et une horloge contrôlée.
  - `test_locked_target_has_angles_and_distance` : image 640×480, HFOV 90, personne centrée, boîte de 160 px de haut → azimut ≈ 0, `distance_m ≈ 3.4`.
  - `test_end_of_stream_returns_none`.
  - `test_source_error_yields_error_frame` : d'abord verrouillé, puis `SourceError` → `source_ok=False`, état `LOST`.
  - `test_detector_exception_yields_error_frame`.
  - `test_depth_disabled_gives_none` : `depth=None` → `obstacles is None` et `depth_ms is None`.
  - `test_depth_every_n_reuses_grid` : avec `depth_every_n=2`, la grille de l'image 1 a le même `timestamp` que celle de l'image 0, et `depth_ms` vaut `None` sur l'image 1.
  - `test_latencies_non_negative`.
- [ ] **Step 3 : Vérifier qu'ils échouent.**
- [ ] **Step 4 : Implémenter `config.py`, `pipeline.py` et `configs/perception.yaml`.** Le fichier YAML est commenté champ par champ, en français.
- [ ] **Step 5 : Vérifier.** `uv run pytest -v`. Résultat attendu : tous les tests rapides passent.
- [ ] **Step 6 : Proposer le commit** : `feat(perception): configuration et pipeline`.

---

### Task 10 : Démo, benchmark et test de bout en bout

**Files :**
- Create : `ia/perception/overlay.py`, `ia/perception/stats.py`, `ia/perception/cli.py`, `ia/perception/__main__.py`, `test/perception/test_stats.py`, `test/perception/test_overlay.py`, `test/perception/test_end_to_end.py`

**Interfaces :**
- Produces :
  - `latency_stats(values_ms: Sequence[float]) -> dict[str, float]`, avec les clés `mean`, `p50`, `p95`, `p99` et `fps` (`fps = 1000 / mean`). Une séquence vide lève `ValueError`.
  - `draw_overlay(image_bgr: np.ndarray, frame: PerceptionFrame) -> np.ndarray`, qui renvoie une **copie** et ne modifie pas l'entrée.
  - En ligne de commande :
    - `uv run python -m ia.perception demo --config configs/perception.yaml` : fenêtre OpenCV, `q` pour quitter ;
    - `uv run python -m ia.perception bench --config ... --frames 300` : JSON sur la sortie standard avec `platform`, `device`, `models` et `latency_stats` par étape (capture, détection, profondeur, total).

- [ ] **Step 1 : Tests.**
  - `test_latency_stats_values` : pour `[10, 20, 30, 40]`, `mean=25`, `p50=25`, `fps=40` (percentiles calculés avec `numpy.percentile`, méthode par défaut).
  - `test_latency_stats_empty_raises`.
  - `test_overlay_does_not_mutate_input`.
  - `test_overlay_handles_error_frame` : avec `source_ok=False`, ça ne lève pas d'exception.
  - `test_full_pipeline_on_bus_video` (`@pytest.mark.slow`, test de bout en bout) : écrire 10 images de `bus.jpg` dans une vidéo dans `tmp_path`, lancer `build_pipeline` avec les vrais modèles, puis vérifier que l'état est `LOCKED` au plus tard à l'image 3, et que `obstacles` est une grille 3×3.
- [ ] **Step 2 : Vérifier qu'ils échouent.**
- [ ] **Step 3 : Implémenter.**
  - L'overlay dessine les boîtes, les squelettes, la cible en surbrillance, la grille (avec un **texte** en plus de la couleur pour les cases critiques, pour l'accessibilité) et les latences.
  - Le benchmark lit en `realtime=False`.
- [ ] **Step 4 : Vérifier.** `uv run pytest -v`, puis `uv run pytest -m slow -v`, puis lancer `bench` sur une vidéo. Résultat attendu : tous les tests passent, et le JSON s'affiche.
- [ ] **Step 5 : Proposer le commit** : `feat(perception): démo, benchmark et test de bout en bout`.

---

### Task 11 : Licence, ADR et README

**Files :**
- Create : `LICENSE` (texte officiel de l'AGPL-3.0, depuis https://www.gnu.org/licenses/agpl-3.0.txt), `docs/adr/0001-licence-agpl.md`, `docs/adr/0002-structure-du-depot.md` (🎓 rédigé par l'utilisateur), `docs/adr/0003-perception-yolo26-depth-anything.md`
- Modify : `README.md` (sections Installation et Usage de l'IA)

- [ ] **Step 1 : ADR 0001 (licence)** : contexte (Ultralytics est en AGPL-3.0), options (AGPL, licence Enterprise payante, RT-DETR/YOLOX/RTMPose sous Apache-2.0), choix (AGPL-3.0), conséquences (le dépôt est public sous AGPL, et le module `detection/` est remplaçable).
- [ ] **Step 2 : ADR 0003 (perception)** : YOLO26 + ByteTrack, Depth Anything V2 **Small uniquement** (licence), un seul modèle YOLO par défaut, estimation par sténopé et sa limite liée au grand-angle.
- [ ] **Step 3 : README.**
  - Installation : `uv sync`, puis `demo` et `bench`, et les tests : `uv run pytest` (rapides) et `uv run pytest -m slow` (avec modèles).
  - Tableau « Usage de l'IA » : YOLO26 (AGPL-3.0), Depth Anything V2 Small (Apache-2.0), ByteTrack, Claude (aide au code et à la documentation).
- [ ] **Step 4 : Vérifier.** `uv run ruff check . && uv run pytest`. Résultat attendu : propre.
- [ ] **Step 5 : Proposer le commit** : `docs: licence AGPL-3.0, ADR perception, README installation`.
