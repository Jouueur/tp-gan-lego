# GAN – Briques Lego

TP 2.1 du cours *Introduction to Deep Generative Models* : un **DCGAN** en **PyTorch** qui génère des images de briques Lego en niveaux de gris (64 × 64), à partir du dataset Kaggle [Lego Brick Images](https://www.kaggle.com/datasets/joosthazelzet/lego-brick-images).

📓 Notebook : [`Brosset_TP_2_1_GAN_Lego.ipynb`](Brosset_TP_2_1_GAN_Lego.ipynb)

## Données

Images converties en niveaux de gris, redimensionnées en 64 × 64 et normalisées dans **[-1, 1]**, pour correspondre à la sortie `Tanh` du générateur.

![Dataset samples](images/dataset_samples.png)

## Modèle

- **Générateur** : bruit z (100 dimensions) → 5 convolutions transposées (512→256→128→64→1 canaux), BatchNorm, LeakyReLU, sortie `Tanh`
- **Discriminateur** : 5 convolutions (64→128→256→512→1), BatchNorm, LeakyReLU, Dropout, sortie `Sigmoid`
- **Entraînement** : BCE, Adam (lr = 2e-4, β = (0.5, 0.999)), bruit sur les labels pour éviter que le discriminateur domine

## Résultats

**Courbes d'entraînement** (2 époques) : le discriminateur atteint 100 % d'accuracy et le générateur 0 %. Le discriminateur domine, donc le générateur reçoit peu de signal utile.

![Training curves](images/training_curves.png)

**Images générées** (avec les poids pré-entraînés fournis) : les formes, l'éclairage et les tailles sont variés, donc pas de *mode collapse*. Les images restent floues et sans détails comme les tenons : un DCGAN simple demande un entraînement bien plus long pour les capturer.

![Generated bricks](images/generated_bricks.png)

## Lancer le notebook

Ouvrir `Brosset_TP_2_1_GAN_Lego.ipynb` dans [Google Colab](https://colab.research.google.com/) avec un **GPU**. Le dataset se télécharge via l'API Kaggle (un fichier `kaggle.json` est nécessaire).