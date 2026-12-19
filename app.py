
import streamlit as st
import torch
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from pathlib import Path
from streamlit_drawable_canvas import st_canvas

from src.model import ReseauCNN

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"

st.set_page_config(
    page_title="MNIST CNN | Digit Recognition",
    page_icon="🔢",
    layout="wide"
)

@st.cache_resource
def charger_modele():
    modele = ReseauCNN()
    poids = torch.load(
        ARTIFACTS / "model.pt",
        map_location="cpu",
        weights_only=True
    )
    modele.load_state_dict(poids)
    modele.eval()
    return modele

modele = charger_modele()


def pretraiter(image):
    image = ImageOps.autocontrast(image.convert("L"))

    if np.median(np.asarray(image)) > 127:
        image = ImageOps.invert(image)

    bbox = image.point(
        lambda p: 255 if p > 30 else 0
    ).getbbox()

    if bbox is None:
        return None, None

    image = image.crop(bbox)

    image = ImageOps.contain(
        image, (20, 20),
        Image.Resampling.LANCZOS
    )

    fond = Image.new("L", (28, 28), 0)

    fond.paste(
        image,
        ((28 - image.width) // 2,
         (28 - image.height) // 2)
    )

    tableau = np.asarray(fond, dtype=np.float32) / 255.0

    tenseur = torch.from_numpy(tableau)
    tenseur = tenseur.unsqueeze(0).unsqueeze(0)

    return tenseur, fond


def predire(image):
    tenseur, image_traitee = pretraiter(image)

    if tenseur is None:
        st.warning("Veuillez dessiner ou importer un chiffre.")
        return

    with torch.inference_mode():
        sorties = modele(tenseur)
        probabilites = torch.softmax(
            sorties, dim=1
        )[0].numpy()

    chiffre = int(np.argmax(probabilites))
    confiance = float(probabilites[chiffre])

    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Image prétraitée")
        st.image(
            image_traitee.resize(
                (224, 224),
                Image.Resampling.NEAREST
            ),
            width=224
        )

    with c2:
        st.subheader("Résultat de la prédiction")
        st.metric("Chiffre reconnu", chiffre)
        st.metric("Score de confiance", f"{confiance:.2%}")
        st.progress(confiance)

    st.subheader("Probabilités par classe")

    df = pd.DataFrame({
        "Chiffre": [str(i) for i in range(10)],
        "Probabilité (%)": probabilites * 100
    })

    st.bar_chart(
        df,
        x="Chiffre",
        y="Probabilité (%)"
    )


st.title("🔢 Reconnaissance de chiffres manuscrits")

st.markdown(
    "Application interactive de classification d'images "
    "basée sur un réseau de neurones convolutionnel "
    "entraîné sur le dataset MNIST."
)

c1, c2, c3, c4 = st.columns(4)

c1.metric("Accuracy MNIST", "98,38 %")
c2.metric("Classes", "10")
c3.metric("Époques", "5")
c4.metric("Paramètres", "21 840")

st.divider()

with st.sidebar:
    st.header("À propos du projet")
    st.write("Framework : PyTorch")
    st.write("Architecture : CNN")
    st.write("Optimiseur : Adam")
    st.write("Dataset : MNIST")
    st.write("Institution : ENEAM")

    st.divider()
    st.subheader("Équipe de réalisation")
    st.write("ANAGO A. Gaétan")
    st.write("BOSSA Marielle")
    st.write("GOUDEME Hamade")
    st.write("TCHEBE Mendel")

    st.markdown(
        "[Code source GitHub]"
        "(https://github.com/gillesgoudeme-cmyk/"
        "Projet-MNIST-CNN-ANAGO-BOSSA-GOUDEME-TCHEBE)"
    )

tab1, tab2, tab3 = st.tabs([
    "✍️ Dessiner un chiffre",
    "📷 Importer une image",
    "📊 Performances du modèle"
])

with tab1:
    st.subheader("Dessinez un chiffre de 0 à 9")

    canvas = st_canvas(
        fill_color="white",
        stroke_width=18,
        stroke_color="#FFFFFF",
        background_color="#000000",
        height=280,
        width=280,
        drawing_mode="freedraw",
        display_toolbar=True,
        key="digit_canvas"
    )

    if st.button("Reconnaître le chiffre", key="draw"):
        if canvas.image_data is not None:
            image = Image.fromarray(
                canvas.image_data.astype("uint8")
            ).convert("RGB")
            predire(image)

with tab2:
    fichier = st.file_uploader(
        "Importer une image de chiffre manuscrit",
        type=["png", "jpg", "jpeg", "bmp", "webp"]
    )

    if fichier is not None:
        image = Image.open(fichier)
        st.image(image, caption="Image originale", width=200)

        if st.button("Lancer la prédiction", key="upload"):
            predire(image)

with tab3:
    st.header("Évaluation scientifique du modèle")

    st.markdown(
        "Le modèle a obtenu une accuracy rapportée de "
        "**98,38 %** sur le jeu de test MNIST."
    )

    graphiques = [
        ("accuracy", "Évolution de l'accuracy"),
        ("loss", "Évolution de la fonction de perte"),
        ("confusion_matrix", "Matrice de confusion")
    ]

    for nom, titre in graphiques:
        st.subheader(titre)

        for extension in ["png", "webp", "jpg"]:
            chemin = ARTIFACTS / f"{nom}.{extension}"

            if chemin.exists():
                st.image(str(chemin))
                break
        else:
            st.caption("Graphique non disponible.")

    st.subheader("Architecture du réseau")

    st.code(
        "Input : 1 x 28 x 28\n"
        "Conv2D : 10 filtres (5 x 5)\n"
        "ReLU + MaxPooling\n"
        "Conv2D : 20 filtres (5 x 5)\n"
        "Dropout + ReLU + MaxPooling\n"
        "Flatten : 320\n"
        "Dense : 50 + ReLU\n"
        "Dropout\n"
        "Dense : 10"
    )

st.divider()
st.caption("Projet MNIST CNN — ENEAM")
