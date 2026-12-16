# Enregistreur de dataset de vol — document de conception

**Date :** 2026-12-10
**Auteur :** (binôme)
**Statut :** proposé (en attente de validation)

## Intention et pourquoi

Pour entraîner l'IA à piloter le Tiny Whoop en Acro par **clonage de comportement**, il faut un jeu de données de **paires synchronisées** : pour chaque image vue par le pilote, les 4 commandes de sticks qu'il appliquait au même instant.

```
image(t)  →  (roll, pitch, yaw, throttle)(t)
```

Cet enregistreur produit ce dataset à partir de **vols manuels dans le simulateur Uncrashed**. C'est le livrable qui débloque tout le reste (Suivi 2, décembre 2026) : sans données enregistrées, pas d'entraînement possible.

**Décisions déjà actées en amont (voir conversation de cadrage) :**
- **Vision seule** : l'entrée du modèle sera l'image, rien d'autre. La position X/Y/Z et l'attitude venant d'un éventuel mod de télémétrie ne transfèrent pas au vrai drone (pas de GPS en intérieur, attitude difficile à streamer) → **exclues** du dataset.
- **Simulateur uniquement** pour cette v1 : la capture vidéo depuis les DJI Goggles N3 n'est ni gérée ni testée ici.
- **Matériel fixe** : Meteor75 Pro (réel) + Uncrashed à jour (sim), radiocommande **RadioMaster Boxer** (EdgeTX) avec module ExpressLRS, la **même** pour le sim et le réel.

## Objectifs

- Capturer, en continu pendant un vol, les **images de l'écran** du simulateur **et** les **4 axes** de la Boxer (vue comme manette USB HID).
- Garantir la **synchronisation** image↔sticks via **une seule horloge** (`time.monotonic()`).
- Stocker dans un format **trivial à recharger** pour l'entraînement (images sur disque + table de labels).
- **Reprise possible** : plusieurs sessions d'enregistrement s'ajoutent sans s'écraser.
- **Documenter la convention des 4 canaux** (quel axe = Roll/Pitch/Yaw/Throttle, signes, plages) pour qu'elle corresponde exactement à ce que le pont du binôme enverra au sim/drone à l'inférence.
- **Réutiliser `ScreenSource`** du module de perception.

## Non-objectifs (hors périmètre v1)

- Pas de télémétrie / IMU (vision seule).
- Pas de capture sur le vrai drone (sim uniquement).
- Pas de modèle ni d'entraînement (ce sera un 2ᵉ brainstorm dédié).
- Pas de garantie haute fréquence : cible **30 fps**, suffisante pour une première boucle de contrôle.
- Le **pont** (envoi des commandes de l'IA au sim/drone) est la partie du binôme, pas ici.

## Anti-objectifs (échec même si « ça marche »)

- **Labels désynchronisés** : si l'image et les sticks ne partagent pas la même horloge, le modèle apprend un décalage. C'est le piège qui ruine silencieusement un dataset de clonage.
- **Convention de canaux divergente** du pont : si l'ordre/les signes/les plages diffèrent, les sorties du modèle ne correspondront pas aux vrais canaux → inpilotable.

## Contraintes

- Python **3.12**, `uv`, `ruff` (line-length 100), `pytest` — mêmes conventions que le reste du dépôt.
- Tourne sur **la machine où tu voles** (le PC avec GPU qui fait tourner Uncrashed), pas forcément le Mac de dev.
- Lecture manette **multiplateforme** → bibliothèque portable.
- **Rien du dataset n'est versionné** (images, labels) : à ajouter au `.gitignore`. Aucune vidéo de personne (ici ce sont des images de simulateur, mais la règle RGPD du projet reste).

## Approches envisagées

**Approche 1 — Enregistreur en un seul processus** ✅ *(retenue)*
Une boucle Python unique : `ScreenSource` capture une image + on lit les 4 axes de la Boxer + on écrit une ligne, le tout horodaté avec **la même** `time.monotonic()`.
- *Avantages* : synchronisation parfaite par construction (une seule horloge, image et sticks lus ensemble), simple, réutilise `ScreenSource`, indépendant du pont du binôme, opérationnel tout de suite.
- *Inconvénients* : le débit est borné par la boucle (capture + encodage) → ~30 fps.

**Approche 2 — OBS (vidéo) + logger de sticks séparé, recalés après coup**
- *Avantages* : vidéo fluide haute fréquence, faible charge CPU.
- *Rejetée* : **deux horloges** → recalage fragile avec marqueur de synchro, source d'erreurs exactement sur le point le plus critique (la synchro).

**Approche 3 — Logger les sticks dans le pont du binôme**
- *Rejetée* : à l'enregistrement, l'input du pilote **ne passe pas** par le pont (le pont sert à l'inférence, côté sortie). Rien à logger là.

## Conception retenue (le « comment » décidé)

### Flux
Boucle à ~30 Hz, pour chaque itération :
1. `ScreenSource.read()` → une `VideoFrame` (image BGR + `timestamp` monotone + `index`).
2. `StickReader.read()` → les 4 axes normalisés, lus **juste après** la frame (même tour de boucle = même instant à quelques ms près).
3. Écrire l'image sur disque + ajouter une ligne de label portant le `timestamp` de la frame.

Comme image et sticks sont lus dans le même tour avec la même horloge, **aucun recalage a posteriori** n'est nécessaire (c'est tout l'intérêt de l'Approche 1).

### Format sur disque
```
datasets/
└── <session_AAAAMMJJ_HHMMSS>/
    ├── frames/
    │   ├── 000000.jpg
    │   ├── 000001.jpg
    │   └── …
    ├── labels.csv          # timestamp, index, roll, pitch, yaw, throttle, frame
    └── manifest.json       # fps visé, convention des axes, nb de frames, date, version sim
```
- **CSV** pour les labels en v1 : zéro dépendance, lisible, facile à déboguer si on soupçonne un décalage. (Parquet = optimisation ultérieure si le volume gêne.)
- **Une session = un dossier horodaté** → la reprise est triviale (chaque lancement crée un nouveau dossier, rien n'est écrasé).
- Images en **JPG** (compact ; PNG en option si on veut du sans-perte).

### Convention des 4 canaux (à figer avec le binôme)
- Chaque axe normalisé dans un intervalle **documenté** : proposition `roll, pitch, yaw ∈ [-1, 1]`, `throttle ∈ [0, 1]`.
- Ordre et signes documentés dans le `manifest.json` **et** un court README du dataset.
- **Doit être identique** à ce que le pont enverra au sim/drone. Point de coordination explicite avec le binôme avant d'enregistrer en masse.

### Découpage en tâches

| # | Tâche | Qui | Contenu |
|---|---|---|---|
| 1 | Socle `ia/training` | Claude | package, dépendance manette (`pygame`), ajout `.gitignore` (`datasets/`) |
| 2 | Contrat de données | Claude | dataclasse(s) du label (`StickCommand`, ligne de dataset), convention des axes documentée — le « frame.py » du dataset |
| 3 | Interface `StickReader` + faux | Claude écrit l'interface et un faux pour les tests ; **toi** l'implémentation HID réelle 🎓 | lecture des 4 axes de la Boxer, normalisation |
| 4 | Boucle d'enregistrement | **toi** 🎓 (Claude fournit les tests avec faux `VideoSource` + faux `StickReader`, et relit) | assemble `ScreenSource` + `StickReader`, écrit frames + labels |
| 5 | Écriture disque + manifeste | Claude | format sessions/frames/labels.csv/manifest.json, reprise |
| 6 | Doc | Claude | README du dataset (convention, lancement, format) + explication pédagogique (style `perception-expliquee.md`) |

> **Le script qui capture réellement l'image et les sticks (tâches 3-impl et 4) est ta partie** 🎓. Je fournis autour : structure, contrat, format disque, tests avec faux objets, et relecture.

## Ce qui est laissé au dév

- Choix fin de la bibliothèque manette si `pygame` pose problème sur la plateforme de vol (repli `hidapi`/`inputs`) — à trancher à l'implémentation.
- Mapping exact des index d'axes de la Boxer (dépend de la config EdgeTX) — à relever au branchement.
- Région d'écran exacte à capturer (fenêtre Uncrashed) — paramètre de `ScreenSource`.

## Risques

- **Débit < 30 fps** si capture+encodage trop lents sur la machine de vol → mesurer tôt ; replis : réduire la résolution capturée, ou encoder en asynchrone.
- **Convention de canaux** mal alignée avec le pont → bloquant à l'inférence ; mitigé en la figeant avec le binôme **avant** d'enregistrer beaucoup.
- **Dérive manette/écran** si un jour on passe à deux processus → on reste en un seul processus justement pour l'éviter.
