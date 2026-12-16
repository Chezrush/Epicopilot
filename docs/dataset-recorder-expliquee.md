# L'enregistreur de dataset, expliqué — guide de soutenance

> But : comprendre et **savoir défendre** chaque brique de l'enregistreur de vol (`ia/training`). Pour chaque bloc : *ce que ça fait*, *pourquoi ainsi*, *les pièges*, les *mots-clés*.

Module : `ia/training`. Il produit, à partir de vols manuels dans Uncrashed, un dataset de **paires synchronisées image↔sticks** pour entraîner un pilote par **clonage de comportement**.

Spec : `docs/superpowers/specs/2026-12-10-dataset-recorder-design.md` · Usage : `docs/dataset.md`

---

## 0. L'idée centrale (à dire en intro)

Le clonage de comportement apprend : « vu **cette image**, le pilote appliquait **ces 4 sticks** ». Tout repose donc sur **la synchronisation** : l'image et les sticks doivent correspondre au **même instant**. Le choix d'architecture (Approche 1) est un **enregistreur en un seul processus** : à chaque tour de boucle, on lit l'image **et** les sticks ensemble, horodatés par **une seule horloge** `time.monotonic()`. La synchro est donc parfaite *par construction* — aucun recalage après coup, contrairement à une solution « OBS + log séparé » à deux horloges (qui est le piège qui ruine un dataset).

Autre principe, hérité de la perception : **réutilisation** (`ScreenSource`) et **interfaces injectables** (`StickReader`) pour tout tester avec de faux objets, sans manette ni jeu.

---

## Task 1 — Contrat `StickCommand` (`ia/training/dataset.py`)

**Rôle :** la structure qui porte une commande de vol : `roll`, `pitch`, `yaw`, `throttle`.

- `frozen=True` → immuable : une commande enregistrée ne peut plus être modifiée en aval.
- `__post_init__` **valide** : finitude (pas de NaN/inf), `roll/pitch/yaw ∈ [-1,1]`, `throttle ∈ [0,1]`. Le message nomme le champ fautif.
- `as_row()` → le tuple `(roll, pitch, yaw, throttle)`, pratique pour écrire une ligne CSV.

**Pourquoi valider ici ?** C'est le *fail-fast* : une valeur aberrante est bloquée à la source, elle ne contamine pas le dataset. (Le clamp de `GamepadStickReader`, plus bas, évite que cette validation ne fasse planter l'enregistrement.)

**Mots-clés :** dataclass immuable, *fail-fast*, invariant de plage.

---

## Task 2 — Lecture des sticks (`ia/training/sticks.py`)

**Rôle :** fournir les 4 axes, derrière une interface injectable.

| Élément | Rôle | À défendre |
|---|---|---|
| `StickReader` (Protocol `@runtime_checkable`) | Le contrat : `read() -> StickCommand`. | Le reste du code dépend de l'interface, pas de `pygame` → testable avec un faux. |
| `FakeStickReader(commands)` | Rejoue une liste de commandes ; répète la dernière une fois épuisée. | Permet de tester `FlightRecorder` sans manette, de façon déterministe. |
| `GamepadStickReader(joystick_index, axis_map)` | Lecture réelle via `pygame.joystick`. | Voir ci-dessous. |

**`GamepadStickReader` en détail :**
- `__init__` : `pygame.init()`, `pygame.joystick.init()`, ouvre la manette (`Joystick(index).init()`), mémorise `axis_map` (quels index d'axes = roll/pitch/yaw/throttle, car l'ordre dépend de la config EdgeTX de la Boxer).
- `read()` : `pygame.event.pump()` (indispensable, sinon l'état des axes n'est pas rafraîchi), lit les 4 axes, **les borne** à `[-1,1]` (`_clamp`), puis **remappe le throttle** de `[-1,1]` vers `[0,1]` via `(v+1)/2`.

**Le piège qu'on a corrigé — le clamp :** une gimbal réelle peut lire `-1.0001` (endpoints EdgeTX, bruit). Sans borne, `StickCommand` lèverait `ValueError` → **l'enregistrement crasherait en plein vol**. On sature donc les valeurs : esprit *fail-safe*, mieux vaut saturer que planter. (`test_gamepad_clamps_out_of_range`.)

**Autres pièges :** oublier `event.pump()` (axes figés) ; se tromper d'`axis_map` (un stick pilote le mauvais canal) ; un axe **inversé** en signe (à vérifier avec le script de sonde de `docs/dataset.md`).

**Mots-clés :** Protocol / injection, `pygame.joystick`, `event.pump`, saturation (*clamp*), remappage d'intervalle, convention AETR/TAER.

---

## Task 3 — Écriture des sessions (`ia/training/storage.py`)

**Rôle :** écrire le dataset sur disque, de façon robuste et reprenable.

**`SessionWriter(root, fps, convention)` :**
- À la création : fabrique un dossier **horodaté** `root/<AAAAMMJJ_HHMMSS>/` (+ suffixe `_1`, `_2`… en cas de collision à la même seconde → **deux enregistrements ne s'écrasent jamais**), crée `frames/`, écrit l'en-tête de `labels.csv`.
- `write(image, index, timestamp, command)` : écrit `frames/<index:06d>.jpg` (`cv2.imwrite`) et **ajoute** une ligne CSV `(timestamp, index, roll, pitch, yaw, throttle, frame)`.
- `close()` : écrit `manifest.json` (`fps`, `convention`, `frame_count`, `created_at`).

**Deux décisions défendables :**
- **CSV + images séparées** (pas une vidéo) : trivial à recharger pour l'entraînement, et facile à inspecter si on soupçonne un décalage de synchro.
- **Ouverture/fermeture du CSV à chaque ligne** (mode *append*) : chaque ligne est immédiatement sur disque → un **Ctrl-C en plein vol** laisse un `labels.csv` lisible. (`test_rows_are_flushed_per_write`.) C'est plus robuste que garder un fichier ouvert, et ça satisfait aussi la règle ruff SIM115.

**Mots-clés :** persistance au fil de l'eau (*flush*), robustesse à l'interruption, reprise de session, manifeste.

---

## Task 4 — Boucle d'enregistrement (`ia/training/recorder.py`)

**Rôle :** le chef d'orchestre : lier source + sticks + writer, en temps réel, sans rien perdre.

**`FlightRecorder(source, sticks, writer, max_frames=None).run() -> int` :**
```
try:
    with source:                       # open() en entrée, close() en sortie
        while True:
            if max_frames atteint: break
            frame = source.read()
            if frame is None: break    # fin du flux
            command = sticks.read()
            writer.write(frame.image, frame.index, frame.timestamp, command)
            count += 1
finally:
    writer.close()                     # manifeste écrit quoi qu'il arrive
return count
```

**Les subtilités qui font la robustesse (toutes testées) :**
- Le `with source:` est **à l'intérieur** du `try/finally` : si `open()` échoue, `close()` de la source n'est pas appelé (normal, elle n'a pas ouvert), **mais** le `finally` écrit quand même le manifeste.
- `KeyboardInterrupt` (Ctrl-C) est une `BaseException` → le `try/finally` la capture aussi → arrêt **propre** en plein vol.
- Test de `max_frames` **en haut** de boucle → `max_frames=0` ne lit ni la source ni les sticks.
- Le label porte `frame.timestamp` (l'instant de **capture**), pas l'instant d'écriture → **c'est la synchro**.

**Mots-clés :** boucle temps réel, gestion des ressources (`with`, `try/finally`), `BaseException` vs `Exception`, synchronisation par horodatage de capture.

---

## Le lanceur (`ia/training/record.py`)

Point d'entrée en ligne de commande (glue, pas de logique) : `uv run python -m ia.training.record --region … --axis-map …`. Il câble `ScreenSource` + `GamepadStickReader` + `SessionWriter` + `FlightRecorder`, et expose `--frames` (arrêt auto) / `--region` / `--fps`. **Pourquoi on peut voler et enregistrer en même temps :** la manette USB est lisible par plusieurs programmes à la fois (Uncrashed *et* pygame), et `mss` capture l'écran indépendamment du focus.

---

## Antisèche « pourquoi ce choix »

| Question du jury | Réponse courte |
|---|---|
| Pourquoi un seul processus pour enregistrer ? | Une seule horloge → synchro image/sticks parfaite, sans recalage. |
| Pourquoi pas OBS + log séparé ? | Deux horloges → recalage fragile, le piège qui ruine un dataset. |
| Pourquoi borner (clamp) les sticks ? | Une gimbal peut dépasser `[-1,1]` ; saturer évite un crash en vol (*fail-safe*). |
| Pourquoi CSV + images, pas une vidéo ? | Rechargement et débogage de la synchro bien plus simples. |
| Pourquoi ouvrir/fermer le CSV à chaque ligne ? | Durabilité : un Ctrl-C laisse un fichier lisible. |
| Pourquoi une interface `StickReader` ? | Injecter un faux lecteur → tout tester sans manette ni jeu. |
| Pourquoi réutiliser `ScreenSource` ? | La perception et l'enregistrement partagent la même brique de capture. |
| Pourquoi le timestamp de la frame et pas de l'écriture ? | C'est l'instant réel de la commande ; sinon le label est décalé. |
