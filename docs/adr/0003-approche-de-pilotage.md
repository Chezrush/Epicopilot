# ADR-0003 — Approche de pilotage : lois de commande explicites, modèle appris en bonus

> Numéro à harmoniser avec le journal ADR du binôme (ADR-0001 = pont radio, ADR-0002 = découpage en processus / transport des commandes).

| Champ | Valeur |
|---|---|
| **Statut** | Accepted (décision d'équipe, 2026-12-10) |
| **Décideurs** | Équipe (2 personnes) |
| **Jalons** | Suivi 2 (maintien Acro) et suivants |
| **ADR liés** | ADR-0001 (pont radio CRSF), contrat STICK-CMD v1 (`rc_convention.py`) |

## Contexte

Le `README` initial décrivait un pilote **appris de bout en bout** (clonage de comportement : image → 4 sticks, entraîné sur des vols enregistrés dans Uncrashed). En relisant l'énoncé, cette approche entre en conflit direct avec plusieurs **exigences obligatoires** :

- Le cœur du sujet est la **plateforme + un SDK de comportements** ; les deux modes livrés doivent être « construits **uniquement avec le SDK** » avec des **lois de commande conçues par l'équipe** (énoncé p.2, p.6).
- Il faut **ajouter un ordre de vol en direct via le SDK devant le jury** (p.14) — impossible avec un modèle figé qui ne sait faire que ce qu'il a vu.
- Il faut **expliquer les algorithmes de contrôle** en soutenance (p.13) ; les lois déterministes (PID, géométrie) sont explicables, pas une boîte noire.
- La stabilisation Acro attendue combine **flux visuel (N dernières frames)** et **télémétrie d'inclinaison CRSF** sur le réel (p.4) : c'est un **asservissement**, pas un apprentissage.
- Le contrôleur de sécurité **fait autorité** et bride des consignes explicites (p.11) ; il a besoin de la perception (distance cible, grille de profondeur).

## Décision

1. **Pilotage = lois de commande explicites** (PID, géométrie), exposées via le **SDK** et bridées par le **contrôleur de sécurité**. C'est le livrable principal et noté.
2. **Perception = modèles pré-entraînés** (YOLO-Pose, Depth Anything V2). On ne les entraîne pas ; ils fournissent au SDK la position de la cible et les obstacles. C'est là qu'est l'« IA » entraînée.
3. **Modèle de pilotage appris = bonus**, au plus un **3ᵉ comportement expérimental** (énoncé p.8), déclenché depuis la station web et **soumis au même contrôleur de sécurité**. Jamais le pilote principal. L'enregistreur de dataset (`ia/training`) l'alimente.

## Options étudiées

| Option | Verdict |
|---|---|
| **Lois explicites (SDK) + perception pré-entraînée** | **Retenue.** Conforme à l'énoncé, explicable, permet l'ajout d'ordre en direct, s'appuie sur la perception déjà livrée. |
| Modèle appris de bout en bout comme pilote principal | Rejetée : viole p.6/p.13/p.14, transfert sim→réel incertain, calendrier déjà en retard. |
| Modèle appris comme **composant expérimental** (bonus) | Conservée en option, sous contrôleur de sécurité. |

## Conséquences

- **Positives** : conforme au sujet ; chaque loi de contrôle est explicable ; la perception (tâches livrées) devient le socle du SDK ; pas de dépendance à un transfert sim→réel fragile pour le livrable principal.
- **Négatives / à assumer** : le travail « IA qui vole » se déplace de l'entraînement vers la **conception de lois de commande** (contrôleur Acro, géométrie des manœuvres) ; le dataset et le modèle appris passent au rang de bonus (non bloquants).
- **Prochain livrable (Suivi 2)** : contrôleur de **stabilisation Acro explicite** (PID + attitude CRSF + mouvement visuel N frames) + mesure de latence (< 30 ms, 30-60 Hz) + station web, en plus de la perception déjà faite.

## Références

- Énoncé `EpiCopilot_Tracker_Final.pptx` : p.2, p.4, p.6, p.8, p.11, p.13, p.14.
- Perception livrée : `docs/perception-expliquee.md`.
- Enregistreur de dataset (bonus) : `docs/dataset.md`, `docs/dataset-recorder-expliquee.md`.
