# EpiCopilot

> Faire voler un Tiny Whoop FPV grâce à une IA : vol en mode Acro (non stabilisé) piloté par l'IA, suivi de personne, plans cinématiques et détection d'obstacles.

Projet professionnel PGE3 — Epitech Paris, 2026-2027 — réalisé en binôme.
Énoncé complet : [`EpiCopilot_Tracker_Final.pptx`](./EpiCopilot_Tracker_Final.pptx)

---

## Sommaire

- [Le projet](#le-projet)
- [Objectifs](#objectifs)
- [Matériel](#matériel)
- [Architecture du dépôt](#architecture-du-dépôt)
- [Feuille de route](#feuille-de-route)
- [Installation](#installation)
- [Sécurité](#sécurité)
- [Données personnelles et RGPD](#données-personnelles-et-rgpd)
- [Usage de l'IA](#usage-de-lia)
- [Équipe](#équipe)

---

## Le projet

Le but est de faire voler notre Tiny Whoop avec une IA. Un ordinateur récupère en temps réel le flux vidéo du drone et envoie les commandes à la radiocommande. L'IA garde le drone stable alors qu'il est en mode **Acro** (aucune stabilisation automatique par défaut). Elle repère une personne, la suit et exécute des figures et des plans cinématiques commandés depuis une station web.

**Approche retenue** (voir [`docs/adr/`](./docs/adr/)) : la *perception* s'appuie sur des modèles **pré-entraînés** (YOLO-Pose, Depth Anything V2) ; le *pilotage* est assuré par des **lois de commande explicites** (stabilisation Acro, suivi, orbite, survol) exposées via un **SDK** et bridées par un **contrôleur de sécurité**. Un modèle de pilotage **appris** (clonage de comportement sur des vols enregistrés dans **Uncrashed**) est exploré **en bonus**, jamais comme pilote principal — l'énoncé exige des lois de commande explicables et un ajout d'ordre en direct via le SDK.

## Objectifs

| Objectif | Description |
|---|---|
| **Vol stabilisé par l'IA** | Garder le drone stable en mode Acro sans intervention humaine. |
| **Suivi de personne** | Verrouiller une personne dans le champ de la caméra et la suivre en gardant une distance de sécurité. |
| **Figures et plans cinématiques** | 2 ou 3 manœuvres, par exemple tourner autour de la personne (orbite 360°), la survoler, ou un plan de drone classique comme le travelling arrière (« dronie »). |
| **Détection d'objets** | Détecter les obstacles qui apparaissent dans le champ de la caméra, puis les éviter ou s'arrêter. |
| **Station de contrôle web** | Retour vidéo avec HUD, choix des modes de vol, envoi des ordres et arrêt d'urgence. |

## Matériel

- **Drone** : Tiny Whoop caréné de moins de 50 g (type Meteor75 Pro)
- **Radiocommande** : ELRS (protocole CRSF), avec un interrupteur physique d'arrêt d'urgence (*kill switch*)
- **Récepteur vidéo** : récepteur FPV branché en USB sur le PC
- **Simulateur** : [Uncrashed: FPV Drone Simulator](https://store.steampowered.com/app/1682970/Uncrashed__FPV_Drone_Simulator/)
- **PC** avec un GPU : toute l'inférence tourne en local

## Architecture du dépôt

> L'arborescence est encore en construction et va évoluer.

```
Epicopilot/
├── ia/                 # Toute la partie intelligence artificielle
│   ├── perception/     # Vision : détection et suivi de personne, profondeur, obstacles
│   ├── control/        # Contrôle : stabilisation Acro, boucle temps réel, sécurité
│   └── training/       # Dataset de vol + modèle de pilotage appris (bonus)
├── sdk/                # Kit de comportements de vol (suivi, orbite, survol…)
├── bridge/             # Pont matériel : radio (CRSF / manette virtuelle) et capture vidéo, simulateur et vrai drone
├── web/                # Station de contrôle web (HUD, ordres, débriefing)
├── test/               # Tests unitaires, fonctionnels et E2E
├── docs/               # Documentation utilisateur, technique et guide du SDK
│   └── adr/            # Journal des décisions d'architecture
└── EpiCopilot_Tracker_Final.pptx   # Énoncé du projet
```

## Feuille de route

Le projet suit quatre étapes, calées sur les suivis obligatoires de l'énoncé.

> Suivi détaillé : [tableau GitHub Projects](https://github.com/Chezrush/Epicopilot/projects) (tickets par milestone `Suivi 1-4`).

### Étape 1 — Setup *(novembre 2026, Suivi 1)*

- [x] Pont manette → simulateur : envoi des 4 axes (Roll, Pitch, Yaw, Throttle)
- [x] Capture du flux vidéo (simulateur / écran)
- [x] Modèles de perception choisis : YOLO-Pose + Depth Anything V2
- [x] Dépôt, tableau GitHub Projects et CI en place
- [x] Premiers ADR (pont radio CRSF)

### Étape 2 — Cœur technique *(décembre 2026, Suivi 2)*

- [x] Détection de la personne (YOLO-Pose) + squelette
- [x] Carte de profondeur des obstacles (Depth Anything V2) + grille
- [ ] Maintien stable en mode Acro en simulateur (contrôleur **explicite**)
- [ ] Latence de la boucle de contrôle mesurée (< 30 ms, 30-60 Hz)
- [ ] Station web déployée
- [ ] *(bonus, en parallèle)* Enregistrer un dataset de vols pour le modèle appris

### Étape 3 — SDK & premier comportement *(janvier 2027, Suivi 3)*

- [ ] SDK (consignes Acro + ordres web) et mode développeur (replay sans drone)
- [ ] Contrôleur de sécurité (vitesse max, bulle 1,5 m, arrêt obstacle)
- [ ] Comportement 1 : Suivi dynamique + évitement d'obstacles
- [ ] Connexion testée avec la vraie radiocommande et le drone
- [ ] Partie web (HUD, panneau d'ordres) et charte graphique

### Étape 4 — Validation *(février 2027, Suivi 4 puis soutenance)*

- [ ] Comportement 2 : Orbite 360° + Survol au-dessus
- [ ] *(bonus)* 3ᵉ comportement : modèle de pilotage appris
- [ ] Tests de charge/performance (FPS, latence) et audit d'accessibilité
- [ ] Conformité RGPD, documentation complète et préparation de la soutenance

## Installation

> 🚧 À compléter dès que la stack sera fixée.

Cette section décrira pas à pas :

1. Les prérequis (Python, GPU/CUDA, Node, simulateur)
2. L'installation des dépendances
3. Le lancement de la station de contrôle
4. Le mode développeur, qui permet de tester sans drone physique
5. Le lancement des tests

## Sécurité

- Tous les essais réels se font avec un micro-drone caréné de moins de 50 g.
- Un **kill switch** sur la radiocommande coupe immédiatement le contrôle du PC et rend la main au pilote.
- Le logiciel interdit au drone d'approcher à **moins de 1,5 m** de la personne suivie.
- **Fail-safe** : les gaz sont coupés automatiquement si le flux vidéo est perdu, si la radio se déconnecte ou si le modèle IA se bloque.

## Données personnelles et RGPD

- Toute l'inférence se fait **en local**, sans service cloud.
- La station s'utilise **sans créer de compte**.
- Aucune image ni vidéo de personne n'est conservée en dehors des sessions de test auxquelles les personnes filmées ont explicitement consenti.
- Les datasets vidéo ne sont jamais versionnés dans le dépôt.

## Usage de l'IA

> Déclaration obligatoire (charte IA du groupe IONIS), à compléter au fil du projet.

| Outil / modèle | Utilisation | Licence |
|---|---|---|
| YOLO26-Pose (Ultralytics) | Détection et pose de la personne (perception) | AGPL-3.0 |
| Depth Anything V2 Small | Carte de profondeur des obstacles (perception) | Apache-2.0 |
| ByteTrack | Suivi multi-objets (identifiant de cible) | — |
| PyTorch · Transformers · OpenCV | Exécution des modèles, traitement d'image | — |
| Claude (Claude Code) | Aide au code, aux tests et à la documentation | — |

## Équipe

| Membre |
|---|
| Jérémie Cousin |
| Valentin Minè |
