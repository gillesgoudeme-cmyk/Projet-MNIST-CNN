
import streamlit as st
import torch
import numpy as np
import matplotlib.pyplot as plt
import hashlib

from PIL import Image, ImageOps
from pathlib import Path
from streamlit_drawable_canvas import st_canvas
from src.model import ReseauCNN


# ======================================================
# CONFIGURATION
# ======================================================

st.set_page_config(
    page_title="DigitVision AI | MNIST CNN",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS / "model.pt"


def html(contenu):
    st.html(contenu)


# ======================================================
# DESIGN CSS
# ======================================================

html("""
<style>

:root {
    --bg: #080f1e;
    --card: #111d30;
    --accent: #4de0ca;
    --border: #25364e;
    --text: #e2e8f0;
    --muted: #94a3b8;
}

/* TYPOGRAPHIE */

html, body, .stApp,
h1, h2, h3, h4, h5,
p, label, button, input, textarea,
[data-testid="stMarkdownContainer"],
[data-testid="stMetricLabel"],
[data-testid="stMetricValue"] {
    font-family: "Maiandra GD", "Trebuchet MS",
                 sans-serif !important;
}

/* ARRIERE-PLAN */

.stApp {
    background: radial-gradient(
        ellipse at top right,
        #142b40 0%,
        #080f1e 55%
    );
    color: #e2e8f0;
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1350px;
    padding-top: 3rem;
    padding-bottom: 2rem;
}

/* TITRES */

h1 {
    color: #f1f5f9 !important;
    font-size: 2.2rem !important;
}

h2 {
    color: #4de0ca !important;
    font-size: 1.65rem !important;
}

h3 {
    color: #4de0ca !important;
    font-size: 1.35rem !important;
}

/* BARRE LATERALE */

[data-testid="stSidebar"] {
    background: #0d1728;
    border-right: 1px solid #25364e;
}

.sidebar-brand {
    font-size: 26px;
    color: #4de0ca;
    font-weight: bold;
}

.sidebar-subtitle {
    font-size: 11px;
    color: #94a3b8;
    letter-spacing: 2px;
    margin-bottom: 24px;
}

.sidebar-card {
    background: #111d30;
    border: 1px solid #25364e;
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 12px;
    color: #cbd5e1;
    line-height: 1.9;
}

/* BANNIERE */

.hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(
        120deg, #102a43, #134e4a
    );
    border: 1px solid #28566b;
    border-radius: 20px;
    padding: 32px;
    margin-bottom: 20px;
}

.hero-label {
    color: #5eead4;
    font-size: 11px;
    letter-spacing: 2.5px;
    font-weight: bold;
}

.hero-title {
    font-size: clamp(30px, 5vw, 48px);
    font-weight: bold;
    color: #ffffff;
    margin: 12px 0;
}

.hero-description {
    color: #cbd5e1;
    font-size: 16px;
    line-height: 1.7;
    max-width: 850px;
}

.status {
    display: inline-block;
    margin-top: 18px;
    background: rgba(45,212,191,0.12);
    border: 1px solid rgba(45,212,191,0.25);
    color: #5eead4;
    padding: 7px 15px;
    border-radius: 25px;
    font-size: 13px;
}

/* CARTES STATISTIQUES */

[data-testid="stMetric"] {
    background: linear-gradient(
        145deg, #152338, #101b2d
    );
    border: 1px solid #293c54;
    border-radius: 14px;
    padding: 18px;
    min-height: 110px;
}

[data-testid="stMetricLabel"] {
    color: #94a3b8 !important;
}

[data-testid="stMetricValue"] {
    color: #4de0ca !important;
    font-size: 1.8rem !important;
    font-weight: bold !important;
}

/* CONTENEURS */

[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: #25364e !important;
    border-radius: 15px !important;
}

.info-card {
    background: #111d30;
    border: 1px solid #25364e;
    border-radius: 14px;
    padding: 20px;
    color: #cbd5e1;
    line-height: 1.8;
    margin: 12px 0;
}

.info-title {
    color: #4de0ca;
    font-size: 18px;
    font-weight: bold;
    margin-bottom: 10px;
}

/* BOUTONS */

.stButton > button {
    background: linear-gradient(
        135deg, #0f766e, #0d9488
    );
    color: #ffffff !important;
    border: 1px solid #14b8a6;
    border-radius: 10px;
    min-height: 44px;
    width: 100%;
    font-weight: bold;
}

.stButton > button:hover {
    background: #0f766e;
    border-color: #5eead4;
    box-shadow: 0 4px 15px rgba(20,184,166,0.2);
}

/* ONGLETS */

.stTabs [data-baseweb="tab-list"] {
    background: #111d30;
    border: 1px solid #25364e;
    border-radius: 12px;
    padding: 6px;
    gap: 5px;
    overflow-x: auto;
}

.stTabs [data-baseweb="tab"] {
    color: #94a3b8;
    border-radius: 8px;
    padding: 10px 15px;
}

.stTabs [aria-selected="true"] {
    background: #164e63 !important;
    color: #4de0ca !important;
}

.stTabs [data-baseweb="tab-highlight"] {
    background-color: #4de0ca;
}

/* RESULTATS */

.prediction-card {
    background: linear-gradient(
        145deg, #132c3c, #102c2d
    );
    border: 1px solid #2b6868;
    border-radius: 18px;
    text-align: center;
    padding: 22px;
    margin-bottom: 16px;
}

.prediction-label {
    font-size: 12px;
    letter-spacing: 1.5px;
    color: #94a3b8;
}

.prediction-digit {
    color: #4de0ca;
    font-size: 95px;
    font-weight: bold;
    line-height: 1.15;
    margin: 10px 0;
}

.prediction-confidence {
    color: #f1f5f9;
    font-size: 28px;
    font-weight: bold;
}

/* TELEVERSEMENT */

[data-testid="stFileUploaderDropzone"] {
    background: #111d30;
    border: 2px dashed #34506a;
    border-radius: 14px;
    padding: 20px;
}

/* IMAGES */

[data-testid="stImage"] img {
    border-radius: 10px;
}

/* PROGRESSION */

.stProgress > div > div > div > div {
    background: #4de0ca;
}

/* ARCHITECTURE */

.architecture-layer {
    background: #111d30;
    border: 1px solid #34506a;
    border-radius: 12px;
    padding: 16px;
    text-align: center;
    margin: 5px auto;
    max-width: 520px;
}

.architecture-title {
    color: #4de0ca;
    font-size: 18px;
    font-weight: bold;
}

.architecture-detail {
    color: #94a3b8;
    font-size: 14px;
    margin-top: 5px;
}

.architecture-arrow {
    color: #4de0ca;
    font-size: 23px;
    text-align: center;
}

/* TABLEAUX */

table {
    width: 100%;
    background: #111d30;
}

th {
    background: #1e344a !important;
    color: #4de0ca !important;
}

td {
    color: #e2e8f0 !important;
    border-bottom: 1px solid #25364e !important;
}

hr {
    border-color: #25364e !important;
}

a {
    color: #4de0ca !important;
}

.custom-footer {
    text-align: center;
    color: #94a3b8;
    padding: 25px;
    font-size: 13px;
    line-height: 1.8;
}

@media (max-width: 600px) {

    .hero {
        padding: 20px;
    }

    .hero-description {
        font-size: 14px;
    }

    .prediction-digit {
        font-size: 75px;
    }

    [data-testid="stMetricValue"] {
        font-size: 1.4rem !important;
    }
}

</style>
""")


# ======================================================
# CHARGEMENT DU MODELE
# ======================================================

@st.cache_resource
def charger_modele():

    modele = ReseauCNN()

    poids = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    modele.load_state_dict(poids)
    modele.eval()

    return modele


if not MODEL_PATH.exists():

    st.error(
        "Le fichier artifacts/model.pt est introuvable."
    )

    st.stop()

try:

    modele = charger_modele()

except Exception:

    st.error(
        "Impossible de charger le modèle CNN. "
        "Vérifiez le fichier model.pt."
    )

    st.stop()


# ======================================================
# INITIALISATION DE LA SESSION
# ======================================================

valeurs_initiales = {
    "canvas_version": 0,
    "resultat_dessin": None,
    "resultat_import": None,
    "fichier_precedent": None,
    "empreinte_dessin": None
}

for cle, valeur in valeurs_initiales.items():

    if cle not in st.session_state:

        st.session_state[cle] = valeur


# ======================================================
# PRETRAITEMENT
# ======================================================

def pretraiter(image):

    image = ImageOps.exif_transpose(image)

    if image.mode in ("RGBA", "LA") or (
        image.mode == "P"
        and "transparency" in image.info
    ):

        image = image.convert("RGBA")

        fond_blanc = Image.new(
            "RGBA", image.size, "white"
        )

        fond_blanc.alpha_composite(image)

        image = fond_blanc.convert("RGB")

    image = image.convert("L")

    pixels = np.asarray(image)

    # Rejeter les images uniformes

    if int(pixels.max()) - int(pixels.min()) < 10:

        return None, None

    image = ImageOps.autocontrast(image)

    pixels = np.asarray(image)

    bordures = np.concatenate([
        pixels[0, :],
        pixels[-1, :],
        pixels[:, 0],
        pixels[:, -1]
    ])

    # MNIST utilise un chiffre blanc sur fond noir

    if np.median(bordures) > 127:

        image = ImageOps.invert(image)

    masque = image.point(
        lambda p: 255 if p > 30 else 0
    )

    bbox = masque.getbbox()

    if bbox is None:

        return None, None

    image = image.crop(bbox)

    image = ImageOps.contain(
        image,
        (20, 20),
        Image.Resampling.LANCZOS
    )

    fond = Image.new("L", (28, 28), 0)

    fond.paste(
        image,
        (
            (28 - image.width) // 2,
            (28 - image.height) // 2
        )
    )

    tableau = np.array(
        fond,
        dtype=np.float32
    ) / 255.0

    tenseur = torch.from_numpy(tableau)

    tenseur = tenseur.unsqueeze(0).unsqueeze(0)

    return tenseur, fond


# ======================================================
# PREDICTION
# ======================================================

def predire(image):

    try:

        tenseur, image_traitee = pretraiter(image)

        if tenseur is None:

            st.warning(
                "Aucun chiffre exploitable détecté."
            )

            return None

        with torch.inference_mode():

            sorties = modele(tenseur)

            probabilites = torch.softmax(
                sorties, dim=1
            )[0].cpu().numpy()

        chiffre = int(np.argmax(probabilites))

        confiance = float(probabilites[chiffre])

        return {
            "chiffre": chiffre,
            "confiance": confiance,
            "probabilites": probabilites,
            "image": image_traitee
        }

    except Exception:

        st.error(
            "Impossible d'analyser cette image."
        )

        return None


# ======================================================
# GRAPHIQUE DES PROBABILITES
# ======================================================

def graphique_probabilites(probabilites, chiffre):

    couleurs = [
        "#4de0ca" if i == chiffre else "#475569"
        for i in range(10)
    ]

    fig, ax = plt.subplots(figsize=(8, 3.6))

    fig.patch.set_facecolor("#111d30")

    ax.set_facecolor("#111d30")

    barres = ax.bar(
        range(10),
        probabilites * 100,
        color=couleurs,
        width=0.62
    )

    ax.set_xticks(range(10))

    ax.set_xlabel(
        "Chiffres",
        color="#94a3b8"
    )

    ax.set_ylabel(
        "Probabilité (%)",
        color="#94a3b8"
    )

    ax.set_ylim(0, 115)

    ax.tick_params(colors="#cbd5e1")

    for spine in ax.spines.values():

        spine.set_visible(False)

    ax.set_axisbelow(True)

    ax.grid(
        axis="y",
        linestyle="--",
        color="#334155",
        alpha=0.5
    )

    for barre, proba in zip(
        barres, probabilites
    ):

        valeur = float(proba * 100)

        ax.text(
            barre.get_x() + barre.get_width() / 2,
            valeur + 2,
            f"{valeur:.1f}%",
            ha="center",
            color="#e2e8f0",
            fontsize=8
        )

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


# ======================================================
# AFFICHAGE DES RESULTATS
# ======================================================

def afficher_attente(message):

    html(f"""
    <div class="prediction-card">
        <div class="prediction-label">
            EN ATTENTE D'ANALYSE
        </div>
        <div class="prediction-digit">?</div>
        <div style="color:#94a3b8">
            {message}
        </div>
    </div>
    """)


def afficher_resultat(resultat):

    chiffre = resultat["chiffre"]
    confiance = resultat["confiance"]
    probabilites = resultat["probabilites"]
    image_traitee = resultat["image"]

    html(f"""
    <div class="prediction-card">
        <div class="prediction-label">
            CHIFFRE RECONNU
        </div>
        <div class="prediction-digit">
            {chiffre}
        </div>
        <div class="prediction-confidence">
            {confiance:.2%}
        </div>
        <div class="prediction-label">
            SCORE DE CONFIANCE
        </div>
    </div>
    """)

    st.progress(confiance)

    if confiance >= 0.80:

        st.success("Score de confiance élevé.")

    elif confiance >= 0.50:

        st.warning(
            "Prédiction relativement incertaine."
        )

    else:

        st.warning(
            "Essayez un chiffre plus lisible."
        )

    st.subheader("Distribution des probabilités")

    graphique_probabilites(
        probabilites,
        chiffre
    )

    with st.expander("Afficher l'image prétraitée"):

        st.image(
            image_traitee.resize(
                (224, 224),
                Image.Resampling.NEAREST
            ),
            width=180,
            caption="Entrée du CNN : 28 × 28 pixels"
        )

    st.caption(
        "Le score softmax représente la confiance "
        "du modèle et non une garantie d'exactitude."
    )


# ======================================================
# BARRE LATERALE
# ======================================================

with st.sidebar:

    html("""
    <div class="sidebar-brand">
        ◈ DigitVision AI
    </div>
    <div class="sidebar-subtitle">
        DEEP LEARNING PLATFORM
    </div>
    """)

    html("""
    <div class="sidebar-card">
        <strong style="color:#4de0ca">
            INFORMATIONS DU MODELE
        </strong><br>
        Framework : PyTorch<br>
        Architecture : CNN<br>
        Dataset : MNIST<br>
        Optimiseur : Adam<br>
        Loss : CrossEntropyLoss<br>
        Batch size : 64<br>
        Époques : 5
    </div>
    """)

    html("""
    <div class="sidebar-card">
        <strong style="color:#4de0ca">
            EQUIPE DE REALISATION
        </strong><br>
        ANAGO A. Gaétan<br>
        BOSSA Marielle<br>
        GOUDEME Hamade<br>
        TCHEBE Mendel
    </div>
    """)

    html("""
    <div class="sidebar-card">
        <strong style="color:#4de0ca">
            INSTITUTION
        </strong><br>
        ENEAM<br>
        Ingénierie Statistique et Économique
    </div>
    """)

    st.markdown(
        "[Consulter le code source GitHub]"
        "(https://github.com/gillesgoudeme-cmyk/"
        "Projet-MNIST-CNN-ANAGO-BOSSA-GOUDEME-TCHEBE)"
    )

    st.caption("DigitVision AI · Version 1.1")


# ======================================================
# BANNIERE PRINCIPALE
# ======================================================

html("""
<div class="hero">

    <div class="hero-label">
        ARTIFICIAL INTELLIGENCE · COMPUTER VISION
    </div>

    <div class="hero-title">
        DigitVision AI
    </div>

    <div class="hero-description">
        Reconnaissance intelligente de chiffres
        manuscrits par un réseau de neurones
        convolutionnel.<br>
        Dessinez, importez et analysez vos chiffres
        grâce au Deep Learning.
    </div>

    <div class="status">
        ● Modèle CNN chargé
    </div>

</div>
""")


# ======================================================
# INDICATEURS
# ======================================================

nombre_parametres = sum(
    p.numel()
    for p in modele.parameters()
    if p.requires_grad
)

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Accuracy MNIST",
    "98,38 %"
)

c2.metric(
    "Classes de sortie",
    "10"
)

c3.metric(
    "Époques",
    "5"
)

c4.metric(
    "Paramètres",
    f"{nombre_parametres:,}".replace(",", " ")
)

st.caption(
    "Accuracy rapportée lors de l'évaluation "
    "originale sur le jeu de test MNIST."
)

st.divider()


# ======================================================
# NAVIGATION
# ======================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "✍️ Reconnaissance",
    "📷 Importation",
    "📊 Performances",
    "🧠 Architecture"
])


# ======================================================
# ONGLET 1 : DESSIN
# ======================================================

with tab1:

    st.subheader("Reconnaissance interactive")

    st.caption(
        "Dessinez un chiffre manuscrit de 0 à 9."
    )

    col_dessin, col_resultat = st.columns(
        [1, 1.2],
        gap="medium"
    )

    with col_dessin:

        with st.container(border=True):

            st.subheader("Zone de dessin")

            canvas = st_canvas(
                fill_color="white",
                stroke_width=20,
                stroke_color="#FFFFFF",
                background_color="#000000",
                height=240,
                width=240,
                drawing_mode="freedraw",
                display_toolbar=False,
                update_streamlit=True,
                key=(
                    f"canvas_"
                    f"{st.session_state.canvas_version}"
                )
            )

            if canvas.image_data is not None:

                empreinte = hashlib.sha256(
                    canvas.image_data.tobytes()
                ).hexdigest()

                if (
                    empreinte
                    != st.session_state.empreinte_dessin
                ):

                    st.session_state.resultat_dessin = None

                    st.session_state.empreinte_dessin = (
                        empreinte
                    )

            bouton1, bouton2 = st.columns(2)

            with bouton1:

                reconnaitre = st.button(
                    "Analyser",
                    type="primary",
                    key="prediction_dessin"
                )

            with bouton2:

                effacer = st.button(
                    "Effacer",
                    key="effacer_dessin"
                )

            if effacer:

                st.session_state.canvas_version += 1

                st.session_state.resultat_dessin = None

                st.session_state.empreinte_dessin = None

                st.rerun()

            if reconnaitre:

                if canvas.image_data is not None:

                    image = Image.fromarray(
                        canvas.image_data.astype("uint8")
                    ).convert("RGB")

                    st.session_state.resultat_dessin = (
                        predire(image)
                    )

                else:

                    st.warning(
                        "Dessinez d'abord un chiffre."
                    )

        html("""
        <div class="info-card">
            <div class="info-title">
                Conseils d'utilisation
            </div>
            • Dessinez un seul chiffre.<br>
            • Écrivez suffisamment grand.<br>
            • Évitez de toucher les bordures.<br>
            • Cliquez sur Analyser.
        </div>
        """)

    with col_resultat:

        with st.container(border=True):

            st.subheader("Résultat de l'analyse")

            if st.session_state.resultat_dessin is not None:

                afficher_resultat(
                    st.session_state.resultat_dessin
                )

            else:

                afficher_attente(
                    "Dessinez un chiffre pour commencer."
                )


# ======================================================
# ONGLET 2 : IMPORTATION
# ======================================================

with tab2:

    st.subheader("Analyse d'une image externe")

    st.caption(
        "Importez une image contenant un seul "
        "chiffre manuscrit."
    )

    col_import, col_prediction = st.columns(
        [1, 1.2],
        gap="medium"
    )

    with col_import:

        with st.container(border=True):

            fichier = st.file_uploader(
                "Sélectionner une image",
                type=[
                    "png", "jpg", "jpeg",
                    "bmp", "webp"
                ]
            )

            if fichier is not None:

                identifiant = hashlib.sha256(
                    fichier.getvalue()
                ).hexdigest()

                if (
                    identifiant
                    != st.session_state.fichier_precedent
                ):

                    st.session_state.resultat_import = None

                    st.session_state.fichier_precedent = (
                        identifiant
                    )

                try:

                    image = Image.open(fichier)

                    if image.width * image.height > 20000000:

                        st.warning(
                            "Image trop volumineuse."
                        )

                        st.session_state.resultat_import = None

                    else:

                        image = ImageOps.exif_transpose(
                            image
                        )

                        st.image(
                            image,
                            caption="Image originale",
                            width=240
                        )

                        if st.button(
                            "Analyser l'image",
                            type="primary",
                            key="prediction_image"
                        ):

                            st.session_state.resultat_import = (
                                predire(image)
                            )

                except Exception:

                    st.session_state.resultat_import = None

                    st.error(
                        "Le fichier image est invalide."
                    )

            else:

                st.session_state.resultat_import = None

                st.session_state.fichier_precedent = None

                st.info(
                    "Formats acceptés : PNG, JPG, "
                    "JPEG, BMP et WEBP."
                )

    with col_prediction:

        with st.container(border=True):

            st.subheader(
                "Résultat de la classification"
            )

            if st.session_state.resultat_import is not None:

                afficher_resultat(
                    st.session_state.resultat_import
                )

            else:

                afficher_attente(
                    "Importez une image pour commencer."
                )


# ======================================================
# AFFICHAGE DES GRAPHIQUES SCIENTIFIQUES
# ======================================================

def afficher_graphique(nom, titre, interpretation):

    with st.container(border=True):

        st.subheader(titre)

        for extension in [
            "png", "webp", "jpg", "jpeg"
        ]:

            chemin = ARTIFACTS / f"{nom}.{extension}"

            if chemin.exists():

                st.image(
                    str(chemin),
                    use_container_width=True
                )

                html(f"""
                <div class="info-card">
                    {interpretation}
                </div>
                """)

                break

        else:

            st.info(
                "Graphique non disponible."
            )


# ======================================================
# ONGLET 3 : PERFORMANCES
# ======================================================

with tab3:

    st.subheader("Évaluation scientifique")

    html("""
    <div class="info-card">

        <div class="info-title">
            Performances du réseau convolutionnel
        </div>

        Le modèle a obtenu une accuracy rapportée
        de <strong style="color:#4de0ca">
        98,38 %</strong> sur le jeu de test MNIST
        après cinq époques d'entraînement.

    </div>
    """)

    p1, p2, p3 = st.columns(3)

    p1.metric(
        "Accuracy",
        "98,38 %"
    )

    p2.metric(
        "Taux d'erreur",
        "1,62 %"
    )

    p3.metric(
        "Images de test",
        "10 000"
    )

    st.divider()

    graph1, graph2 = st.columns(2)

    with graph1:

        afficher_graphique(
            "accuracy",
            "Évolution de l'accuracy",
            "L'accuracy augmente progressivement "
            "au cours des cinq époques, traduisant "
            "une amélioration des performances "
            "sur le jeu de test."
        )

    with graph2:

        afficher_graphique(
            "loss",
            "Évolution de la perte",
            "La diminution des pertes d'entraînement "
            "et de test traduit une convergence "
            "progressive du réseau."
        )

    st.divider()

    matrice, commentaire = st.columns(2)

    with matrice:

        afficher_graphique(
            "confusion_matrix",
            "Matrice de confusion",
            "La diagonale dominante indique que "
            "la majorité des observations sont "
            "correctement classées."
        )

    with commentaire:

        html("""
        <div class="info-card">

            <div class="info-title">
                Interprétation scientifique
            </div>

            La matrice de confusion permet
            d'évaluer les performances du modèle
            pour chaque classe de chiffres.

            <br><br>

            Les valeurs diagonales représentent
            les classifications correctes.

            <br><br>

            Les valeurs hors diagonale représentent
            les erreurs de classification.

            <br><br>

            Certaines confusions peuvent concerner
            des chiffres dont les formes manuscrites
            sont visuellement proches.

        </div>
        """)

        st.warning(
            "L'accuracy obtenue sur MNIST ne garantit "
            "pas une performance identique sur des "
            "photographies ou des dessins libres."
        )


# ======================================================
# ONGLET 4 : ARCHITECTURE
# ======================================================

with tab4:

    st.subheader("Architecture du réseau neuronal")

    html("""
    <div class="info-card">

        <div class="info-title">
            Convolutional Neural Network
        </div>

        Le réseau extrait progressivement
        les caractéristiques visuelles des images
        avant de réaliser leur classification.

    </div>
    """)

    arch1, arch2 = st.columns(2)

    with arch1:

        couches = [
            (
                "Image d'entrée",
                "1 canal · 28 × 28 pixels"
            ),
            (
                "Convolution 1",
                "10 filtres · 5 × 5 · ReLU · MaxPooling"
            ),
            (
                "Convolution 2",
                "20 filtres · 5 × 5 · Dropout2D · Pooling"
            ),
            (
                "Flatten",
                "320 caractéristiques"
            ),
            (
                "Couche dense",
                "50 neurones · ReLU · Dropout"
            ),
            (
                "Couche de sortie",
                "10 neurones · Softmax pour les scores"
            )
        ]

        for i, (titre, detail) in enumerate(couches):

            html(f"""
            <div class="architecture-layer">

                <div class="architecture-title">
                    {titre}
                </div>

                <div class="architecture-detail">
                    {detail}
                </div>

            </div>
            """)

            if i < len(couches) - 1:

                html("""
                <div class="architecture-arrow">
                    ↓
                </div>
                """)

    with arch2:

        st.subheader("Hyperparamètres")

        st.markdown(
            "| Paramètre | Valeur |\n"
            "|---|---|\n"
            "| Framework | PyTorch |\n"
            "| Optimiseur | Adam |\n"
            "| Learning rate | 0,001 |\n"
            "| Batch size | 64 |\n"
            "| Époques | 5 |\n"
            "| Loss | CrossEntropyLoss |\n"
            "| Graine | 42 |\n"
            "| Classes | 10 |"
        )

        st.metric(
            "Paramètres entraînables",
            f"{nombre_parametres:,}".replace(",", " ")
        )

        html("""
        <div class="info-card">

            <div class="info-title">
                Fonctionnement du CNN
            </div>

            <strong>Convolution :</strong>
            extraction des caractéristiques visuelles.

            <br><br>

            <strong>MaxPooling :</strong>
            réduction des dimensions spatiales.

            <br><br>

            <strong>Dropout :</strong>
            régularisation pendant l'entraînement.

            <br><br>

            <strong>Dense :</strong>
            classification des caractéristiques.

            <br><br>

            <strong>Softmax :</strong>
            conversion des scores en probabilités.

        </div>
        """)


# ======================================================
# PIED DE PAGE
# ======================================================

st.divider()

html("""
<div class="custom-footer">

    <strong style="color:#4de0ca;font-size:18px">
        DigitVision AI
    </strong>

    <br><br>

    Projet MNIST CNN — ENEAM

    <br>

    Python · PyTorch · Streamlit · Computer Vision

    <br><br>

    ANAGO · BOSSA · GOUDEME · TCHEBE

</div>
""")
