# Stand de tir VR — application native pour Meta Quest

Un revolver dans la main, 16 bouteilles en verre posées de 5 à 45 m dans un décor de Far West au coucher du soleil.
Application Android native (OpenXR + OpenGL ES 3, en C++), compatible Quest 2, Quest Pro, Quest 3 et Quest 3S.

## Commandes dans le casque

| Action | Commande |
|---|---|
| Tirer | Gâchette (index) |
| Passer le revolver dans l'autre main | Gâchette de l'autre main |
| Recharger (6 balles) | Gâchette de poignée (majeur) **ou** pointer le canon vers le sol |
| Allumer / éteindre le laser | Bouton A (main droite) ou X (main gauche) |
| Recommencer une partie | Tirer sur la cible rouge **REJOUER** à droite |
| Ouvrir le menu | Bouton B (main droite) ou Y (main gauche) |

Le chrono démarre au premier tir. Plus une bouteille est loin, plus elle rapporte (20 points à 5 m, 100 points à 45 m).
À la fin, un bonus récompense le temps et la précision. Le record est gardé dans le casque.

## Le menu (au lancement, ou bouton B / Y)

Vise un bouton avec le laser et appuie sur la gâchette.
- **Nom au hasard** : te donne un nom de cow-boy (ex. « DOC WYATT »).
- **Changer le nom** : un clavier apparaît, tape ton nom au laser puis **OK**. Il est gardé dans le casque.
- **Jouer seul**, **Créer un duel**, **Rejoindre un duel**.

## Jouer à deux (duel)

Pas d'abonnement ni de compte : les deux casques passent par un serveur de messages public et gratuit (MQTT).
Il faut juste que chaque casque soit connecté à internet (Wi-Fi). Vous pouvez être chacun chez vous.

1. Le premier joueur choisit **Créer un duel** : un **code à 6 chiffres** s'affiche.
2. Il le communique à l'autre (téléphone, SMS…).
3. Le second choisit **Rejoindre un duel**, tape le code sur le pavé, puis **OK**.
4. Quand le nom de l'adversaire apparaît, le premier joueur appuie sur **Commencer**.

Vous êtes côte à côte dans le même stand : tu vois l'autre joueur (chapeau, revolver, son nom au-dessus de la tête)
et ses tirs. Les 16 bouteilles sont partagées : celui qui casse une bouteille en premier marque les points.
Quand toutes les bouteilles sont cassées, le tableau annonce le gagnant. Tirer sur **REJOUER** lance une revanche.

> Le serveur public est gratuit mais sans garantie : s'il ne répond pas, le jeu essaie automatiquement
> deux autres serveurs (broker.hivemq.com, broker.emqx.io, test.mosquitto.org).
> Les messages échangés ne contiennent que les positions, les tirs et les noms.

---

## 1. Fabriquer l'APK avec GitHub (gratuit, rien à installer)

1. Crée un compte sur **github.com** (gratuit) si tu n'en as pas.
2. En haut à droite : **+** → **New repository**. Nom : `StandDeTirVR`. Coche **Private** si tu veux. Clique **Create repository**.
3. Sur la page du dépôt vide, clique **uploading an existing file**.
4. Dézippe `StandDeTirVR.zip` sur ton PC, ouvre le dossier `StandDeTirVR`, sélectionne **tout son contenu** (y compris le dossier `.github`) et fais-le glisser dans la page. Clique **Commit changes**.
   - Le dossier `.github` est caché sous Windows/Mac. S'il n'apparaît pas dans la liste après l'envoi, voir l'encadré plus bas.
5. Va dans l'onglet **Actions**. Une construction « Construire l'APK pour le Quest » démarre toute seule (environ 5 minutes).
6. Quand elle a une coche verte ✅, va sur la page principale du dépôt : à droite, dans **Releases**,
   clique sur **Stand de tir VR — dernière version** et télécharge directement **StandDeTirVR.apk**.
   (L'APK est aussi dans l'onglet Actions → la construction → **Artifacts**, en zip.)

> **Si le dossier `.github` n'a pas été envoyé** : dans ton dépôt, clique **Add file → Create new file**,
> tape comme nom `.github/workflows/build.yml`, colle le contenu du fichier `workflow-github.yml` (fourni à la racine du projet), puis **Commit changes**.

Si la construction échoue (croix rouge ❌), ouvre-la, copie les dernières lignes rouges du journal et envoie-les à Claude.

## 2. Mettre le casque en mode développeur (une seule fois)

1. Sur **developers.meta.com/horizon**, connecte-toi avec ton compte Meta et crée une « organisation » (un simple nom suffit).
2. Sur ton téléphone, ouvre l'appli **Meta Horizon** → **Menu** → **Appareils** → ton casque → **Paramètres du casque** → **Mode développeur** → active-le.
3. Redémarre le casque.

## 3. Installer l'APK sur le Quest

**Le plus simple : Meta Quest Developer Hub (MQDH)**, l'outil officiel gratuit de Meta (Windows ou Mac).
1. Installe MQDH, branche le casque au PC avec un câble USB-C, et accepte « Autoriser le débogage USB » dans le casque.
2. Dans MQDH, va sur ton casque et fais glisser **StandDeTirVR.apk** dans la zone **Apps**.

*Alternative : SideQuest (sidequestvr.com) → icône « Installer un APK » → choisis le fichier.*

## 4. Lancer le jeu

Dans le casque : **Bibliothèque** → menu des filtres en haut à droite → **Sources inconnues** → **Stand de tir VR**.
Mets-toi debout, regarde droit devant : le stand de tir s'aligne sur la direction de ton regard au lancement.
(Maintiens le bouton Meta de la manette droite pour recentrer.)

---

## Pour modifier le jeu

Tout le jeu est dans `app/src/main/cpp/main.cpp` :
- `buildWorld()` : le décor, les supports et la position des bouteilles (`addBottle(...)`)
- `fire()`, `breakBottle()`, `finish()` : les règles du jeu et le calcul des points
- `audio.h` : les sons (fabriqués par le programme, sans fichiers audio)

Chaque fois que tu envoies une modification sur GitHub, un nouvel APK est construit automatiquement.
