# Enregistreur de dataset de vol — plan d'implémentation

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal :** enregistrer, pendant des vols manuels dans Uncrashed, des paires synchronisées image↔sticks exploitables pour entraîner un pilote par clonage de comportement.

**Architecture :** un seul processus (Approche 1) réutilise `ScreenSource` de la perception pour l'image et lit la manette RadioMaster Boxer en USB HID pour les 4 axes ; image et sticks sont lus dans le même tour de boucle, horodatés par la même horloge `time.monotonic()`, puis écrits sur disque (frames JPG + `labels.csv` + `manifest.json`). La logique pure (contrat, écriture disque) est testée avec de faux objets ; la lecture matérielle réelle est isolée derrière une interface.

**Tech Stack :** Python 3.12, uv, `mss` (via `ScreenSource` existant), `pygame` (manette HID), `opencv-python` (écriture JPG), `csv`/`json` (stdlib), pytest, ruff.

**Spec :** `docs/superpowers/specs/2026-12-10-dataset-recorder-design.md`

## Global Constraints

- Python **3.12**, `uv`, `ruff` line-length **100** — mêmes conventions que le reste du dépôt.
- Marqueurs pytest existants : `slow` et `hardware`. La lecture réelle de la manette est marquée `hardware` (nécessite la Boxer branchée).
- **Synchronisation** : le timestamp d'une ligne de label est **celui de la `VideoFrame`**, jamais l'instant d'écriture sur disque.
- **Convention des 4 canaux** (à figer avec le binôme avant enregistrement de masse) : `roll, pitch, yaw ∈ [-1, 1]`, `throttle ∈ [0, 1]`. L'ordre et les signes sont documentés dans `manifest.json` et le README du dataset.
- **Rien du dataset n'est versionné** : `datasets/` dans `.gitignore`.
- **Réutiliser `ScreenSource`** (`ia/perception/sources`) ; ne pas réécrire la capture d'écran.
- Tourne sur la machine de vol (PC avec GPU), pas forcément le Mac de dev ; bibliothèque manette portable.
- **Règle CLAUDE.md : aucun `git commit` sans ordre explicite.** Les étapes « Commit » ci-dessous **proposent** le commit (fichiers + message), elles ne le font pas.
- **Mode prof :** les tâches marquées 🎓 sont écrites **par l'utilisateur**. Claude fournit les tests, explique, puis relit. Il n'écrit l'implémentation que si l'utilisateur le demande.

## Review Focus

1. **Valeur de stick hors plage ou non finie** (manette mal calibrée, axe fantôme → NaN ou 2.0) : `StickCommand` lève `ValueError`, elle ne stocke jamais une valeur invalide. → `test_stick_out_of_range_raises`, `test_stick_non_finite_raises`, tâche 1.
2. **Fin du flux pendant l'enregistrement** (fenêtre Uncrashed fermée, source renvoie `None`) : la boucle s'arrête proprement, le manifeste est écrit. → `test_recorder_stops_at_end_of_stream`, tâche 4.
3. **Session interrompue** (Ctrl-C en plein vol) : chaque ligne est écrite au fil de l'eau (flush), `labels.csv` reste lisible même sans `close()`. → `test_rows_are_flushed_per_write`, tâche 3.
4. **Reprise** : deux enregistrements successifs créent deux dossiers de session distincts, aucun écrasement. → `test_two_sessions_do_not_collide`, tâche 3.
5. **Désynchronisation** : le label porte le timestamp de la frame, pas celui de l'écriture. → `test_label_timestamp_is_frame_timestamp`, tâche 4.

---

### Task 1 : Contrat de données (`StickCommand`)

**Files :**
- Create : `ia/training/dataset.py`, `test/training/test_dataset.py`

**Interfaces :**
- Produces :

```python
@dataclass(frozen=True)
class StickCommand:
    roll: float       # [-1, 1]
    pitch: float      # [-1, 1]
    yaw: float        # [-1, 1]
    throttle: float   # [0, 1]
    # valide les plages et la finitude dans __post_init__ ; lève ValueError sinon
    def as_row(self) -> tuple[float, float, float, float]   # (roll, pitch, yaw, throttle)
```

- [ ] **Step 1 : Tests, dans `test/training/test_dataset.py`.**

```python
def test_valid_command_keeps_values():
    c = StickCommand(roll=0.5, pitch=-0.5, yaw=0.0, throttle=0.3)
    assert c.as_row() == (0.5, -0.5, 0.0, 0.3)

def test_is_immutable():
    c = StickCommand(0.0, 0.0, 0.0, 0.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.roll = 1.0

@pytest.mark.parametrize("field,value", [
    ("roll", 1.5), ("pitch", -1.5), ("yaw", 2.0), ("throttle", 1.5), ("throttle", -0.1),
])
def test_stick_out_of_range_raises(field, value):
    with pytest.raises(ValueError):
        StickCommand(**{"roll": 0.0, "pitch": 0.0, "yaw": 0.0, "throttle": 0.0, field: value})

@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_stick_non_finite_raises(value):
    with pytest.raises(ValueError):
        StickCommand(roll=value, pitch=0.0, yaw=0.0, throttle=0.0)
```

- [ ] **Step 2 : Lancer, vérifier l'échec.** `uv run pytest test/training/test_dataset.py -v` → FAIL (import).
- [ ] **Step 3 : Implémenter `StickCommand` dans `ia/training/dataset.py`.** `__post_init__` vérifie finitude (via `math.isfinite`) puis les plages `[-1,1]` pour roll/pitch/yaw et `[0,1]` pour throttle ; le message nomme le champ fautif.
- [ ] **Step 4 : Vérifier.** `uv run pytest test/training/test_dataset.py -v` → PASS.
- [ ] **Step 5 : Proposer le commit** : `feat(training): contrat StickCommand`.

---

### Task 2 : Interface `StickReader` et lecture manette

**Files :**
- Create : `ia/training/sticks.py`, `test/training/test_sticks.py`
- Modify : `pyproject.toml` (ajout de `pygame`)

**Interfaces :**
- Consumes : `StickCommand` (tâche 1).
- Produces :

```python
@runtime_checkable
class StickReader(Protocol):
    def read(self) -> StickCommand: ...

class FakeStickReader:   # implémente StickReader, pour les tests
    def __init__(self, commands: Sequence[StickCommand]): ...
    # read() renvoie les commandes l'une après l'autre (répète la dernière une fois épuisé)

class GamepadStickReader:   # 🎓 implémentation réelle, écrite par l'utilisateur
    def __init__(self, joystick_index: int = 0,
                 axis_map: tuple[int, int, int, int] = (0, 1, 3, 2)): ...
    def read(self) -> StickCommand: ...
```

- [ ] **Step 1 : Tests du faux et du protocole.**

```python
def test_fake_reader_yields_commands_in_order():
    a = StickCommand(0.1, 0.0, 0.0, 0.2); b = StickCommand(-0.1, 0.0, 0.0, 0.3)
    r = FakeStickReader([a, b])
    assert r.read() == a and r.read() == b

def test_fake_reader_repeats_last_when_exhausted():
    a = StickCommand(0.1, 0.0, 0.0, 0.2)
    r = FakeStickReader([a])
    assert r.read() == a and r.read() == a

def test_fake_reader_implements_protocol():
    assert isinstance(FakeStickReader([StickCommand(0,0,0,0)]), StickReader)
```

- [ ] **Step 2 : Vérifier l'échec.** `uv run pytest test/training/test_sticks.py -v` → FAIL.
- [ ] **Step 3 : Implémenter `StickReader` (Protocol) et `FakeStickReader` dans `ia/training/sticks.py`.** Ajouter `pygame` aux dépendances du projet, puis `uv sync`.
- [ ] **Step 4 : Vérifier.** `uv run pytest test/training/test_sticks.py -v` → PASS.
- [ ] **Step 5 : 🎓 L'utilisateur implémente `GamepadStickReader`** avec `pygame.joystick` : `read()` appelle `pygame.event.pump()`, lit les 4 axes via `axis_map`, normalise les axes pygame (déjà dans `[-1,1]`) et **remappe le throttle** de `[-1,1]` vers `[0,1]`, puis renvoie un `StickCommand`. Claude relit et explique les pièges (sens d'axe inversé, index d'axe dépendant de la config EdgeTX).
- [ ] **Step 6 : Test matériel manuel** (marqué `@pytest.mark.hardware`) : `test_gamepad_reads_one_command` ouvre `GamepadStickReader()` avec la Boxer branchée et vérifie que `read()` renvoie un `StickCommand` valide. Lancé localement par `uv run pytest -m hardware`.
- [ ] **Step 7 : Proposer le commit** : `feat(training): lecture des sticks (interface + manette)`.

---

### Task 3 : Écriture disque et manifeste (`SessionWriter`)

**Files :**
- Create : `ia/training/storage.py`, `test/training/test_storage.py`
- Modify : `.gitignore` (ajout de `datasets/`)

**Interfaces :**
- Consumes : `StickCommand` (tâche 1).
- Produces :

```python
class SessionWriter:
    def __init__(self, root: str | Path, fps: int, convention: dict | None = None): ...
    # crée root/<session_AAAAMMJJ_HHMMSS>/{frames/, labels.csv} ; écrit l'en-tête CSV
    @property
    def session_dir(self) -> Path: ...
    def write(self, image_bgr: np.ndarray, index: int, timestamp: float, command: StickCommand) -> None: ...
    # écrit frames/<index:06d>.jpg et ajoute une ligne CSV (timestamp, index, roll, pitch, yaw, throttle, frame), puis flush
    def close(self) -> None: ...
    # écrit manifest.json (fps, convention, frame_count, created_at)
```

- [ ] **Step 1 : Tests** (avec `tmp_path` et une image factice `np.zeros((48,64,3), np.uint8)`).

```python
def test_creates_session_dir_and_frames(tmp_path):
    w = SessionWriter(tmp_path, fps=30)
    w.write(img, index=0, timestamp=1.0, command=StickCommand(0.1,0.0,0.0,0.5))
    assert (w.session_dir / "frames" / "000000.jpg").exists()

def test_labels_csv_has_header_and_row(tmp_path):
    # colonnes = timestamp,index,roll,pitch,yaw,throttle,frame ; la ligne reflète la commande

def test_rows_are_flushed_per_write(tmp_path):
    # après write() sans close(), labels.csv contient déjà la ligne (lecture dans un autre handle)

def test_two_sessions_do_not_collide(tmp_path):
    # deux SessionWriter successifs -> deux session_dir différents

def test_close_writes_manifest(tmp_path):
    # manifest.json contient fps, frame_count, convention, created_at
```

- [ ] **Step 2 : Vérifier l'échec.** `uv run pytest test/training/test_storage.py -v` → FAIL.
- [ ] **Step 3 : Implémenter `SessionWriter`.** Nom de session via `datetime.now().strftime("%Y%m%d_%H%M%S")` ; en cas de collision (même seconde), suffixe incrémental. Image écrite avec `cv2.imwrite`. CSV ouvert en écriture, `flush()` après chaque ligne. `manifest.json` via `json.dump`. Ajouter `datasets/` au `.gitignore`.
- [ ] **Step 4 : Vérifier.** `uv run pytest test/training/test_storage.py -v` → PASS.
- [ ] **Step 5 : Proposer le commit** : `feat(training): écriture des sessions de dataset`.

---

### Task 4 : 🎓 Boucle d'enregistrement (`FlightRecorder`)

> **À toi d'écrire l'implémentation.** C'est le cœur de l'enregistreur. Claude fournit les tests (avec faux objets) et relit. Notion : une boucle de capture temps réel qui lie trois composants déjà testés.

**Files :**
- Create : `ia/training/recorder.py`, `test/training/test_recorder.py`

**Interfaces :**
- Consumes : `VideoSource`/`VideoFrame` (`ia/perception/sources`), `StickReader` (tâche 2), `SessionWriter` (tâche 3), `StickCommand` (tâche 1).
- Produces :

```python
class FlightRecorder:
    def __init__(self, source: VideoSource, sticks: StickReader, writer: SessionWriter,
                 max_frames: int | None = None): ...
    def run(self) -> int: ...
    # ouvre la source ; à chaque tour : frame = source.read() ; si None -> stop ;
    # command = sticks.read() ; writer.write(frame.image, frame.index, frame.timestamp, command) ;
    # s'arrête à la fin du flux ou à max_frames ; writer.close() dans un finally ; renvoie le nb de frames
```

- [ ] **Step 1 : Tests** (avec `FakeVideoSource` renvoyant N `VideoFrame` horodatées puis `None`, `FakeStickReader`, et un `SessionWriter` sur `tmp_path`).

```python
def test_records_all_frames_then_stops(tmp_path):
    # 3 frames -> run() renvoie 3, labels.csv a 3 lignes

def test_recorder_stops_at_end_of_stream(tmp_path):
    # la source renvoie None après 2 frames -> 2 lignes, manifest écrit

def test_respects_max_frames(tmp_path):
    # source infinie, max_frames=5 -> exactement 5 lignes

def test_label_timestamp_is_frame_timestamp(tmp_path):
    # frame.timestamp = 123.5 -> la colonne timestamp du label vaut 123.5 (pas l'heure d'écriture)

def test_pairs_each_frame_with_a_stick_read(tmp_path):
    # une lecture de sticks par frame, dans l'ordre
```

- [ ] **Step 2 : Vérifier l'échec.** `uv run pytest test/training/test_recorder.py -v` → FAIL.
- [ ] **Step 3 : 🎓 L'utilisateur implémente `FlightRecorder.run()`.** Utiliser la source comme context manager (`with source:`) ou `open()/close()` ; `try/finally` pour garantir `writer.close()`. Claude relit.
- [ ] **Step 4 : Vérifier.** `uv run pytest test/training/test_recorder.py -v` → PASS.
- [ ] **Step 5 : Proposer le commit** : `feat(training): boucle d'enregistrement de vol`.

---

### Task 5 : Documentation du dataset

**Files :**
- Create : `docs/dataset.md`, `docs/dataset-recorder-expliquee.md`

- [ ] **Step 1 : `docs/dataset.md`** (README d'usage) : comment brancher la Boxer en mode USB Joystick (EdgeTX), relever l'`axis_map`, lancer un enregistrement, la **convention des 4 canaux** (à confirmer avec le binôme), le format sur disque (`frames/`, `labels.csv`, `manifest.json`), et la consigne « ne pas versionner ».
- [ ] **Step 2 : `docs/dataset-recorder-expliquee.md`** (style `perception-expliquee.md`) : explication tâche par tâche et fonction par fonction (contrat, lecture sticks, écriture disque, boucle), le *pourquoi* de l'Approche 1 et de la synchro à une horloge, et l'antisèche de soutenance.
- [ ] **Step 3 : Vérifier.** `uv run ruff check . && uv run pytest` → propre, tests rapides verts.
- [ ] **Step 4 : Proposer le commit** : `docs(training): README et explication de l'enregistreur de dataset`.
