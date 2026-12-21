# Suivi des mains en Rust

![Icône de l'application](assets/icons/hand-tracking.png)

Programme qui lit la webcam, détecte jusqu'à deux mains, dessine les 21 articulations et affiche le nombre de doigts levés. Avec le geste Spider-Man, un masque se colle sur le visage et suit la tête.

## Prérequis

- Rust (déjà présent si `cargo` fonctionne)
- Une webcam (`/dev/video0`)
- Un affichage graphique pour la fenêtre

## Lancer

Installe la commande `hand` une fois :

```bash
./scripts/install.sh
```

Ensuite, depuis n'importe quel terminal :

```bash
hand
```

L'application apparaît aussi dans le menu sous le nom **Suivi des mains**.

Sans fenêtre :

```bash
hand --headless --frames 30 --output output.png
```

Place la main devant la caméra et lève des doigts. Le grand chiffre en bas indique le nombre que tu montres. Avec deux mains, les doigts s'additionnent. La fenêtre s'ouvre en miroir, comme un selfie.

Fais le geste Spider-Man (index et auriculaire levés, majeur et annulaire pliés) en gardant le visage visible : le masque se colle sur ta tête, s'aligne sur tes yeux et tourne avec toi. Tes yeux restent visibles à travers les trous du masque. Si la barre du haut affiche « montre ton visage », recule un peu pour que le visage entre bien dans le cadre.

| Touche | Action |
| --- | --- |
| `Q` ou `Échap` | Quitter |
| `M` | Activer / couper le miroir |

## Analyser une photo

```bash
hand --image photo.jpg --output output.png
```

## Options

```text
--camera 0          index de la webcam
--max-hands 2       1 ou 2 mains
--no-mirror         ne pas inverser l'image
--models models     dossier des fichiers ONNX
```

## Fonctionnement

1. La webcam fournit une image RGB.
2. Un modèle MediaPipe trouve la paume.
3. Un second modèle place 21 points sur la main.
4. Tant que la main reste visible, le programme suit ces points d'une image à l'autre.
5. Chaque doigt levé est compté, puis le total s'affiche à l'écran.
6. Un modèle YuNet trouve le visage et les yeux.
7. Si une main fait le geste Spider-Man, le masque se cale sur les yeux, suit la tête et laisse voir les yeux à travers les trous.

Les modèles de mains viennent d'OpenCV Zoo (conversion ONNX des modèles Google MediaPipe, licence Apache 2.0). YuNet vient aussi d'OpenCV Zoo (licence MIT).

## Si l'image est noire

Certains PC portables ont un cache physique devant la webcam. Ouvre-le, puis relance le programme.
