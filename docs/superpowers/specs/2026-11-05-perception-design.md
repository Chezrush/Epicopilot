# Design — Module de perception (`ia/perception/`)

- **Date** : 2026-11-05
- **Statut** : validé par l'utilisateur (2026-11-05)
- **Sous-projet** : 1 sur 6 (voir « Découpage du projet »)

## 1. Intention

Le drone (Tiny Whoop, caméra DJI O4 uniquement) doit **voir** avant de pouvoir être piloté par une IA. Ce module transforme chaque image vidéo en informations exploitables par le pilote :
- **où est la cible** (une personne en réel, n'importe quel objet en simulateur) ;
- **ce qu'il y a autour** (objets connus) ;
- **où sont les obstacles** (murs, arbres, poteaux, que YOLO ne connaît pas).

C'est la base de tout le reste : le pilote (réseau de neurones + PID de référence), le SDK de comportements et la station web consomment sa sortie.

## 2. Découpage du projet (pour situer ce document)

| # | Sous-projet | Dossier | Statut |
|---|---|---|---|
| **1** | **Perception** | `ia/perception/` | **ce document** |
| 2 | Pont matériel : capture d'Uncrashed, manette virtuelle, radio CRSF | `bridge/` | plus tard |
| 3 | Infra d'entraînement : enregistrement du dataset (vidéo + sticks), fine-tuning YOLO | `ia/training/` | plus tard |
| 4 | Contrôle : PID de référence, contrôleur de sécurité, fail-safe | `ia/control/` | plus tard |
| 5 | Pilote IA : petit réseau appris par imitation | `ia/control/` | plus tard |
| 6 | SDK de comportements et station web | `sdk/`, `web/` | plus tard |

Architecture cible du pilotage, validée :

```
            ┌──▶ Réseau de neurones (pilote IA)  ──┐
Perception ─┤                                      ├──▶ Contrôleur de sécurité ──▶ Sticks
            └──▶ PID (référence + secours)       ──┘    (fait toujours autorité)
```

## 3. Objectifs

1. Lire des images depuis **plusieurs sources interchangeables** : fichier vidéo (mode Replay), webcam, capture d'écran. Le reste du code ne sait pas d'où viennent les images.
2. **Détecter les personnes avec leur squelette** (pose) et les **objets courants** (classes COCO) avec YOLO.
3. **Suivre une cible** d'une image à l'autre (identifiant stable) et signaler sa **perte**.
4. Calculer la **position relative de la cible** : angle horizontal, angle vertical, distance estimée en mètres, orientation du buste.
5. Produire une **grille d'obstacles** à partir de l'estimation de profondeur monoculaire.
6. **Mesurer la latence** de chaque étape et l'exposer.
7. Fonctionner de façon identique sur **macOS (MPS), Linux/Windows (CUDA) et CPU**.

## 4. Non-objectifs (pour ce sous-projet)

- Aucun entraînement ni fine-tuning : c'est l'étape 2, dans `ia/training/`.
- Aucun pilotage ni aucune commande de sticks.
- Pas de récupération du flux des Goggles N3 : c'est `bridge/`, et la piste est encore à tester (zerofuss ou YStreamer sur le PC RTX 2060).
- Pas d'interface web. Une simple fenêtre de debug OpenCV suffit.

## 5. Anti-objectifs (échec même si « ça marche »)

- Un appel à un service cloud. **Tout tourne en local.**
- Un modèle ou un code sous licence **non libre ou non commerciale**.
- Une vidéo de personne versionnée dans le dépôt.
- Un code qui ne tourne que sur une seule machine ou un seul OS.
- Un module qui plante le programme quand la source vidéo coupe, au lieu de le signaler.

## 6. Contraintes

| Contrainte | Valeur | Source |
|---|---|---|
| Budget de la boucle de contrôle complète | < 30 ms, entre 30 et 60 Hz | Énoncé, slide 4 |
| Inférence | 100 % locale | Énoncé, slide 3 |
| Licences | libres, et créditées | Énoncé, slide 13 |
| Machines cibles | Mac M2 Max (MPS), PC RTX 2060 / 3060 (CUDA), CPU | Conversation |
| Pas d'achat de matériel | — | Conversation |

## 7. Décisions prises

| Sujet | Décision | Pourquoi |
|---|---|---|
| Détection + pose | **Ultralytics YOLO26**, avec les variantes `-pose` (personnes) et détection (objets) | Choix de l'utilisateur. Dernière génération, sans NMS, exportable en TensorRT, CoreML et ONNX. |
| Profondeur | **Depth Anything V2 Small** | Cité par l'énoncé. **Seule la taille Small est sous Apache-2.0** : Base, Large et Giant sont en CC-BY-NC-4.0, interdites ici. |
| Suivi | **ByteTrack**, intégré à Ultralytics | Cité par l'énoncé. Aucune dépendance supplémentaire. |
| Cible | **Générique** : n'importe quelle classe, « person » par défaut | Uncrashed ne contient pas de personnes. En simulateur, on suit un autre objet. |
| Choix du matériel | Automatique : `cuda` › `mps` › `cpu`, forçable par configuration | Multi-plateforme. |
| Langage | **Python 3.12** | L'écosystème PyTorch et Ultralytics est stable sur cette version. Le Python 3.14 du Mac est trop récent pour être sûr. |
| Gestion des dépendances | **uv** + `pyproject.toml` + `uv.lock` | Rapide, verrouille les versions (exigence de l'énoncé), tourne sur les 3 OS. |
| Poids des modèles | Téléchargés à la première utilisation, jamais versionnés | `.gitignore` + taille. |

### ⚠️ Conséquence de licence à valider

Ultralytics est sous **AGPL-3.0**. Le projet qui l'importe doit donc être publié sous une licence compatible : **AGPL-3.0 pour tout le dépôt**. C'est compatible avec un projet pédagogique open-source, mais ça doit être un choix conscient (fichier `LICENSE` et ADR).

## 8. Fonctionnement

### 8.1 Flux d'une image

```
Source vidéo ──▶ Image (horodatée) ──┬──▶ YOLO pose + détection ──▶ ByteTrack ──▶ Cible + objets
                                     └──▶ Depth Anything V2 Small ──▶ Grille d'obstacles
                                                        │
                                                        ▼
                                              PerceptionFrame (sortie)
```

### 8.2 Sources vidéo (interface commune)

Toutes les sources respectent la même interface : elles fournissent la prochaine image et son horodatage, ou signalent qu'il n'y a plus d'image ou qu'il y a une erreur. Implémentations de ce sous-projet :
- **Fichier** : mode Replay. Option pour respecter la cadence réelle ou lire le plus vite possible (benchmark).
- **Webcam** : index de périphérique.
- **Capture d'écran** : une zone de l'écran, pour une vidéo d'Uncrashed affichée sur la machine.

Le flux réseau (PC Uncrashed vers Mac) et les Goggles N3 seront ajoutés plus tard **dans `bridge/`**, avec la même interface.

### 8.3 Sortie : `PerceptionFrame`

Une structure de données immuable par image, qui contient :
- l'horodatage de l'image et le numéro d'image ;
- **la cible** (ou « aucune ») : identifiant du suivi, classe, boîte, confiance, points du squelette (si c'est une personne), angle horizontal et vertical par rapport au centre de l'image (en degrés), **distance estimée (m)**, orientation du buste (si c'est une personne) ;
- **l'état de la cible** : `VERROUILLÉE`, `PERDUE` (depuis N ms) ou `AUCUNE` ;
- la **liste des autres détections** ;
- la **grille d'obstacles** : par exemple 3×3 ou 5×5 cases, chacune avec une proximité normalisée et un indicateur « critique » ;
- les **latences par étape** (capture, YOLO, profondeur, total).

C'est le contrat entre la perception et tout le reste. Il doit être documenté et testé.

### 8.3 bis Quels modèles YOLO tournent, et quelle cible choisir

- **Un seul modèle YOLO par défaut**, choisi selon la classe cible : `-pose` si la cible est une personne, détection classique sinon. Faire tourner les deux doublerait le coût. Le second modèle reste activable par configuration, et le benchmark dira si le budget le permet. *(Choix de Claude.)*
- **Plusieurs candidats** : au verrouillage, on prend la détection de la classe cible avec le meilleur score « confiance × taille ». Ensuite on garde le même identifiant de suivi tant qu'il existe. On ne change pas de cible tout seul. Le changement de cible par clic est un bonus de l'énoncé, prévu plus tard. *(Choix de Claude.)*
- **Orientation du buste** : calculée à partir des points des épaules du squelette.

### 8.4 Distance à la cible

Avec une seule caméra, il n'y a pas de mesure directe de la distance. On l'estime avec le **modèle sténopé** : la distance est proportionnelle à la taille réelle de l'objet, divisée par sa taille en pixels, multipliée par la focale. La focale vient du champ de vision de la caméra (paramètre de configuration), et la hauteur réelle d'une personne est fixée à 1,70 m (configurable par classe). On documente que c'est une **estimation**, et sa marge d'erreur.

⚠️ La caméra du DJI O4 est un **grand-angle** : l'image est déformée sur les bords (distorsion en barillet), et le modèle sténopé y est faux. Dans ce sous-projet, on accepte l'erreur et on la documente. La correction (calibration de la caméra avec un damier OpenCV) est notée pour plus tard, quand on aura le vrai flux.

### 8.5 Grille d'obstacles

Depth Anything V2 donne une profondeur **relative** : il sait dire quoi est plus proche que quoi, pas à combien de mètres. On découpe l'image en grille, et chaque case reçoit une valeur de proximité. La version « métrique » de Depth Anything V2 Small (variantes Hypersim pour l'intérieur, VKITTI pour l'extérieur) est une option. **Le builder doit vérifier sa licence** avant de l'utiliser.

### 8.6 Latence

Chaque étape est chronométrée. Si la profondeur fait dépasser le budget, elle peut tourner **à fréquence réduite** (par exemple une image sur deux) ou **en parallèle** de YOLO, en réutilisant la dernière grille connue. La grille porte alors son propre horodatage, pour que le pilote sache qu'elle est plus ancienne.

### 8.7 Gestion des erreurs

- Source coupée ou image illisible : la sortie le signale (état explicite), le programme ne plante pas.
- Cible perdue : état `PERDUE` avec sa durée. Le pilote décidera du maintien stationnaire, ce n'est pas le rôle de la perception.
- Modèle introuvable ou matériel indisponible : message clair au démarrage, et repli vers le CPU avec un avertissement.

## 9. Outils livrés

- **Démo** : une commande qui ouvre une source et affiche l'image avec les boîtes, les squelettes, la cible, la grille et les latences dessinées par-dessus.
- **Benchmark** : une commande qui traite une vidéo et sort les FPS moyens et les latences (moyenne, p50, p95, p99) par étape et par machine. Les résultats servent à choisir la machine d'inférence (ADR) et à préparer les tests de charge de l'énoncé.
- **Configuration** : un seul fichier, qui règle la source, le matériel, les modèles, la classe cible, le champ de vision, la taille de la grille et la fréquence de la profondeur.

## 10. Tests

- **Tests unitaires sans modèle** (rapides, en CI) : calcul des angles et de la distance, découpage de la grille, états de la cible (verrouillée, perdue, aucune), sources vidéo (fichier généré à la volée), gestion des erreurs.
- **Tests d'intégration avec modèles** (marqués « lents ») : une vidéo publique courte, sous licence libre et téléchargée au moment du test, contenant une personne. On vérifie qu'une cible est verrouillée et qu'une grille est produite.
- Tout se lance en **une seule commande**.

## 11. Arborescence proposée (indicative)

```
pyproject.toml          # dépendances (uv), outils : ruff, pytest
uv.lock
ia/perception/
  sources/              # interface + fichier, webcam, écran
  detection/            # YOLO + suivi + logique de la cible
  depth/                # Depth Anything + grille d'obstacles
  frame.py              # PerceptionFrame (le contrat)
  pipeline.py           # assemble tout
  config.py
  cli.py                # démo + benchmark
test/perception/
```

## 12. Laissé au builder

- La taille exacte des modèles (n, s, m) : à choisir **avec le benchmark**, pas à l'intuition.
- La résolution d'entrée de chaque modèle.
- Le fonctionnement en parallèle ou séquentiel de la profondeur, selon les mesures.
- La bibliothèque de capture d'écran.
- La vidéo publique utilisée pour les tests (licence libre obligatoire, à créditer).

## 13. Questions ouvertes (hors de ce sous-projet)

- ~~Licence du dépôt~~ : **AGPL-3.0, validée** par l'utilisateur (imposée par Ultralytics, voir §7). À documenter dans un ADR.
- Machine d'inférence en vol (Mac ou PC 2060) : à trancher par le benchmark, dans un ADR.
- Flux Goggles N3 : à tester avec le matériel, dans `bridge/`.
