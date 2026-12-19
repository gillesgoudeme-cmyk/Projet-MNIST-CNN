
import streamlit as st
import torch
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image, ImageOps
from pathlib import Path
from streamlit_drawable_canvas import st_canvas
from src.model import ReseauCNN


# ==========================================================
# CONFIGURATION GENERALE
# ==========================================================

st.set_page_config(
    page_title="DigitVision AI | MNIST CNN",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS / "model.pt"


# ==========================================================
# DESIGN ET STYLE CSS
# ==========================================================

st.markdown("""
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
        #080f1e 50%,
        #080f1e 100%
    );
    color: #e2e8f0;
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* BARRE LATERALE */

[data-testid="stSidebar"] {
    background: #0d1728;
    border-right: 1px solid #25364e;
}

[data-testid="stSidebar"] p {
    color: #cbd5e1 !important;
}

.sidebar-brand {
    font-size: 27px;
    font-weight: bold;
    color: #4de0ca;
    margin-bottom: 4px;
}

.sidebar-subtitle {
    font-size: 11px;
    letter-spacing: 2px;
    color: #94a3b8;
    margin-bottom: 25px;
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

/* TITRES */

h1 {
    color: #f1f5f9 !important;
    font-weight: 700 !important;
}

h2, h3 {
    color: #4de0ca !important;
    font-weight: 600 !important;
}

/* BANNIERE */

.hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(
        120deg, #102a43, #134e4a
    );
    border: 1px solid #28566b;
    border-radius: 22px;
    padding: 35px;
    margin-bottom: 25px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.20);
}

.hero::after {
    content: "0 1 2 3 4 5 6 7 8 9";
    position: absolute;
    right: -20px;
    bottom: -15px;
    font-size: 100px;
    font-weight: bold;
    color: rgba(255,255,255,0.035);
    pointer-events: none;
}

.hero-label {
    color: #5eead4;
    font-size: 12px;
    letter-spacing: 3px;
    font-weight: bold;
}

.hero-title {
    color: #ffffff;
    font-size: clamp(32px, 5vw, 54px);
    font-weight: bold;
    margin: 10px 0;
}

.hero-description {
    color: #cbd5e1;
    font-size: 17px;
    line-height: 1.7;
    max-width: 850px;
}

.status {
    display: inline-block;
    margin-top: 20px;
    background: rgba(45,212,191,0.12);
    border: 1px solid rgba(45,212,191,0.25);
    color: #5eead4;
    padding: 7px 16px;
    border-radius: 30px;
    font-size: 13px;
}

/* CARTES STATISTIQUES */

[data-testid="stMetric"] {
    background: linear-gradient(
        145deg, #152338, #101b2d
    );
    border: 1px solid #293c54;
    border-radius: 16px;
    padding: 22px 18px;
    box-shadow: 0 6px 24px rgba(0,0,0,0.15);
    transition: all 0.25s ease;
}

[data-testid="stMetric"]:hover {
    border-color: #4de0ca;
    transform: translateY(-3px);
}

[data-testid="stMetricLabel"] {
    color: #94a3b8 !important;
}

[data-testid="stMetricValue"] {
    color: #4de0ca !important;
    font-size: 2rem !important;
    font-weight: bold !important;
}

/* CARTES ET CONTENEURS */

[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: #25364e !important;
    border-radius: 16px !important;
}

.info-card {
    background: #111d30;
    border: 1px solid #25364e;
    border-radius: 15px;
    padding: 22px;
    color: #cbd5e1;
    line-height: 1.8;
    margin-bottom: 15px;
}

.info-title {
    color: #4de0ca;
    font-size: 20px;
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
    min-height: 46px;
    font-weight: 600;
    width: 100%;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    background: #14b8a6;
    box-shadow: 0 4px 18px rgba(20,184,166,0.25);
    transform: translateY(-1px);
}

/* ONGLETS */

.stTabs [data-baseweb="tab-list"] {
    background: #111d30;
    border: 1px solid #25364e;
    border-radius: 12px;
    padding: 7px;
    gap: 8px;
}

.stTabs [data-baseweb="tab"] {
    color: #94a3b8;
    border-radius: 8px;
    padding: 12px 18px;
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    background: #164e63 !important;
    color: #4de0ca !important;
}

.stTabs [data-baseweb="tab-highlight"] {
    background-color: #4de0ca;
}

/* TELEVERSEMENT */

[data-testid="stFileUploaderDropzone"] {
    background: #111d30;
    border: 2px dashed #34506a;
    border-radius: 14px;
    padding: 25px;
}

/* IMAGES */

[data-testid="stImage"] img {
    border-radius: 10px;
}

/* BARRES DE PROGRESSION */

.stProgress > div > div > div > div {
    background: linear-gradient(
        90deg, #0d9488, #4de0ca
    );
}

/* RESULTAT DE PREDICTION */

.prediction-card {
    background: linear-gradient(
        145deg, #132c3c, #102c2d
    );
    border: 1px solid #2b6868;
    border-radius: 20px;
    text-align: center;
    padding: 25px;
    margin-bottom: 15px;
}

.prediction-label {
    font-size: 13px;
    letter-spacing: 2px;
    color: #94a3b8;
}

.prediction-digit {
    color: #4de0ca;
    font-size: 105px;
    font-weight: bold;
    line-height: 1.2;
    margin: 8px 0;
}

.prediction-confidence {
    color: #f1f5f9;
    font-size: 29px;
    font-weight: bold;
}

/* TABLEAUX */

table {
    width: 100%;
    background: #111d30;
    border-radius: 10px;
}

th {
    background: #1e344a !important;
    color: #4de0ca !important;
}

td {
    color: #e2e8f0 !important;
    border-bottom: 1px solid #25364e !important;
}

/* ARCHITECTURE */

.architecture-layer {
    background: #111d30;
    border: 1px solid #34506a;
    border-radius: 12px;
    padding: 18px;
    text-align: center;
    margin: 5px auto;
    max-width: 520px;
    color: #e2e8f0;
}

.architecture-title {
    color: #4de0ca;
    font-size: 19px;
    font-weight: bold;
}

.architecture-detail {
    color: #94a3b8;
    font-size: 14px;
    margin-top: 5px;
}

.architecture-arrow {
    color: #4de0ca;
    font-size: 25px;
    text-align: center;
}

/* ELEMENTS GENERAUX */

hr {
    border-color: #25364e !important;
}

a {
    color: #4de0ca !important;
}

footer {
    visibility: hidden;
}

.custom-footer {
    text-align: center;
    color: #94a3b8;
    padding: 25px;
    font-size: 13px;
    letter-spacing: 1px;
}

@media (max-width: 600px) {
    .hero {
        padding: 22px;
    }

    .hero-description {
        font-size: 14px;
    }

    .prediction-digit {
        font-size: 80px;
    }
}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# CHARGEMENT DU MODELE
# ==========================================================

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

except Exception as e:

    st.error(f"Impossible de charger le modèle : {e}")
    st.stop()


# ==========================================================
# PRETRAITEMENT DES IMAGES
# ==========================================================

def pretraiter(image):

    if image.mode == "RGBA":

        fond_blanc = Image.new(
            "RGBA", image.size, "white"
        )

        fond_blanc.alpha_composite(image)
        image = fond_blanc.convert("RGB")

    image = image.convert("L")
    image = ImageOps.autocontrast(image)

    pixels = np.asarray(image)

    bordures = np.concatenate([
        pixels[0, :],
        pixels[-1, :],
        pixels[:, 0],
        pixels[:, -1]
    ])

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

    x = (28 - image.width) // 2
    y = (28 - image.height) // 2

    fond.paste(image, (x, y))

    tableau = np.array(
        fond,
        dtype=np.float32
    ) / 255.0

    tenseur = torch.from_numpy(tableau)
    tenseur = tenseur.unsqueeze(0).unsqueeze(0)

    return tenseur, fond


# ==========================================================
# GRAPHIQUE DES PROBABILITES
# ==========================================================

def graphique_probabilites(probabilites, chiffre):

    couleurs = [
        "#4de0ca" if i == chiffre else "#334155"
        for i in range(10)
    ]

    fig, ax = plt.subplots(figsize=(9, 4))

    fig.patch.set_facecolor("#111d30")
    ax.set_facecolor("#111d30")

    barres = ax.bar(
        range(10),
        probabilites * 100,
        color=couleurs,
        width=0.60
    )

    ax.set_xticks(range(10))

    ax.set_xlabel(
        "Chiffres",
        color="#94a3b8",
        fontsize=11
    )

    ax.set_ylabel(
        "Probabilité (%)",
        color="#94a3b8",
        fontsize=11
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
            fontsize=9
        )

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


# ==========================================================
# INFERENCE
# ==========================================================

def predire(image):

    try:

        tenseur, image_traitee = pretraiter(image)

        if tenseur is None:

            st.warning(
                "Veuillez dessiner ou importer un chiffre."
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

    except Exception as e:

        st.error(f"Erreur pendant la prédiction : {e}")

        return None


# ==========================================================
# AFFICHAGE DES RESULTATS
# ==========================================================

def afficher_resultat(resultat):

    if resultat is None:
        return

    chiffre = resultat["chiffre"]
    confiance = resultat["confiance"]
    probabilites = resultat["probabilites"]
    image_traitee = resultat["image"]

    st.markdown(f"""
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
    """, unsafe_allow_html=True)

    st.progress(confiance)

    if confiance >= 0.80:

        st.success("Score de confiance élevé.")

    elif confiance >= 0.50:

        st.warning("Prédiction relativement incertaine.")

    else:

        st.warning(
            "Score faible. Essayez un chiffre plus lisible."
        )

    with st.expander("Visualiser l'image prétraitée"):

        st.image(
            image_traitee.resize(
                (224, 224),
                Image.Resampling.NEAREST
            ),
            width=180,
            caption="Entrée du réseau : 28 × 28 pixels"
        )

    st.subheader("Distribution des probabilités")

    graphique_probabilites(
        probabilites,
        chiffre
    )

    st.caption(
        "Le score softmax exprime la confiance du réseau. "
        "Il ne garantit pas l'exactitude de la prédiction."
    )


# ==========================================================
# BARRE LATERALE
# ==========================================================

with st.sidebar:

    st.markdown("""
    <div class="sidebar-brand">
        ◈ DigitVision AI
    </div>

    <div class="sidebar-subtitle">
        DEEP LEARNING PLATFORM
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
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
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="sidebar-card">
        <strong style="color:#4de0ca">
            EQUIPE DE REALISATION
        </strong><br>
        ANAGO A. Gaétan<br>
        BOSSA Marielle<br>
        GOUDEME Hamade<br>
        TCHEBE Mendel
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="sidebar-card">
        <strong style="color:#4de0ca">
            INSTITUTION
        </strong><br>
        ENEAM<br>
        Ingénierie Statistique et Économique
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        "[Consulter le projet sur GitHub]"
        "(https://github.com/gillesgoudeme-cmyk/"
        "Projet-MNIST-CNN-ANAGO-BOSSA-GOUDEME-TCHEBE)"
    )

    st.divider()

    st.caption("DigitVision AI • Version 1.0")


# ==========================================================
# BANNIERE PRINCIPALE
# ==========================================================

st.markdown("""
<div class="hero">

    <div class="hero-label">
        ARTIFICIAL INTELLIGENCE · COMPUTER VISION
    </div>

    <div class="hero-title">
        DigitVision AI
    </div>

    <div class="hero-description">
        Reconnaissance intelligente de chiffres manuscrits
        par un réseau de neurones convolutionnel.
        <br>
        Dessinez, importez et analysez vos chiffres
        grâce au Deep Learning.
    </div>

    <div class="status">
        ● Modèle CNN chargé
    </div>

</div>
""", unsafe_allow_html=True)


# ==========================================================
# INDICATEURS PRINCIPAUX
# ==========================================================

nombre_parametres = sum(
    p.numel()
    for p in modele.parameters()
    if p.requires_grad
)

c1, c2, c3, c4 = st.columns(4)

c1.metric("Accuracy MNIST", "98,38 %")
c2.metric("Classes de sortie", "10")
c3.metric("Époques", "5")

c4.metric(
    "Paramètres entraînables",
    f"{nombre_parametres:,}".replace(",", " ")
)

st.caption(
    "Accuracy rapportée lors de l'évaluation originale "
    "sur le jeu de test MNIST."
)

st.divider()


# ==========================================================
# INITIALISATION DES SESSIONS
# ==========================================================

if "canvas_version" not in st.session_state:
    st.session_state.canvas_version = 0

if "resultat_dessin" not in st.session_state:
    st.session_state.resultat_dessin = None

if "resultat_import" not in st.session_state:
    st.session_state.resultat_import = None

if "fichier_precedent" not in st.session_state:
    st.session_state.fichier_precedent = None


# ==========================================================
# NAVIGATION
# ==========================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "✍️ Reconnaissance",
    "📷 Importation",
    "📊 Performances",
    "🧠 Architecture"
])


# ==========================================================
# ONGLET 1 : RECONNAISSANCE
# ==========================================================

with tab1:

    st.subheader("Reconnaissance interactive")

    st.caption(
        "Dessinez un chiffre manuscrit et laissez "
        "le réseau neuronal l'identifier."
    )

    col_dessin, col_resultat = st.columns(
        [1, 1.2],
        gap="large"
    )

    with col_dessin:

        with st.container(border=True):

            st.subheader("Zone de dessin")

            canvas = st_canvas(
                fill_color="white",
                stroke_width=20,
                stroke_color="#FFFFFF",
                background_color="#000000",
                height=280,
                width=280,
                drawing_mode="freedraw",
                display_toolbar=True,
                key=(
                    f"canvas_"
                    f"{st.session_state.canvas_version}"
                )
            )

            bouton1, bouton2 = st.columns(2)

            with bouton1:

                reconnaitre = st.button(
                    "Analyser",
                    type="primary",
                    key="prediction_dessin"
                )

            with bouton2:

                if st.button(
                    "Effacer",
                    key="effacer_dessin"
                ):

                    st.session_state.canvas_version += 1
                    st.session_state.resultat_dessin = None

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

        st.markdown("""
        <div class="info-card">

            <div class="info-title">
                Conseils d'utilisation
            </div>

            • Dessinez un seul chiffre de 0 à 9.<br>
            • Utilisez une écriture suffisamment grande.<br>
            • Évitez de toucher les bordures.<br>
            • Cliquez sur Analyser.

        </div>
        """, unsafe_allow_html=True)

    with col_resultat:

        with st.container(border=True):

            st.subheader("Résultat de l'analyse")

            if st.session_state.resultat_dessin is not None:

                afficher_resultat(
                    st.session_state.resultat_dessin
                )

            else:

                st.markdown("""
                <div class="prediction-card">

                    <div class="prediction-label">
                        EN ATTENTE D'ANALYSE
                    </div>

                    <div class="prediction-digit">
                        ?
                    </div>

                    <div style="color:#94a3b8">
                        Dessinez un chiffre pour commencer.
                    </div>

                </div>
                """, unsafe_allow_html=True)


# ==========================================================
# ONGLET 2 : IMPORTATION
# ==========================================================

with tab2:

    st.subheader("Analyse d'une image externe")

    st.caption(
        "Importez une photographie ou une image "
        "contenant un chiffre manuscrit."
    )

    col_import, col_prediction = st.columns(
        [1, 1.2],
        gap="large"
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

                identifiant = (
                    fichier.name,
                    fichier.getvalue()
                )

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

                    st.image(
                        image,
                        caption="Image originale",
                        width=250
                    )

                    if st.button(
                        "Analyser l'image",
                        type="primary",
                        key="prediction_image"
                    ):

                        st.session_state.resultat_import = (
                            predire(image)
                        )

                except Exception as e:

                    st.session_state.resultat_import = None

                    st.error(
                        f"Image non valide : {e}"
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

            st.subheader("Résultat de la classification")

            if st.session_state.resultat_import is not None:

                afficher_resultat(
                    st.session_state.resultat_import
                )

            else:

                st.markdown("""
                <div class="prediction-card">

                    <div class="prediction-label">
                        IMAGE NON ANALYSEE
                    </div>

                    <div class="prediction-digit">
                        ?
                    </div>

                    <div style="color:#94a3b8">
                        Importez une image pour commencer.
                    </div>

                </div>
                """, unsafe_allow_html=True)


# ==========================================================
# ONGLET 3 : PERFORMANCES
# ==========================================================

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

                st.markdown(f"""
                <div class="info-card">
                    {interpretation}
                </div>
                """, unsafe_allow_html=True)

                break

        else:

            st.info(
                f"Graphique {nom} non disponible."
            )


with tab3:

    st.subheader("Évaluation scientifique")

    st.markdown("""
    <div class="info-card">

        <div class="info-title">
            Performances du réseau convolutionnel
        </div>

        Le modèle a obtenu une accuracy rapportée de
        <strong style="color:#4de0ca">98,38 %</strong>
        sur le jeu de test MNIST après cinq époques
        d'entraînement.

    </div>
    """, unsafe_allow_html=True)

    p1, p2, p3 = st.columns(3)

    p1.metric("Accuracy rapportée", "98,38 %")
    p2.metric("Taux d'erreur", "1,62 %")
    p3.metric("Images de test MNIST", "10 000")

    st.divider()

    graph1, graph2 = st.columns(2)

    with graph1:

        afficher_graphique(
            "accuracy",
            "Évolution de l'accuracy",
            "L'accuracy augmente progressivement au "
            "cours des cinq époques, ce qui traduit "
            "une amélioration des performances "
            "sur le jeu de test."
        )

    with graph2:

        afficher_graphique(
            "loss",
            "Évolution de la fonction de perte",
            "La diminution des pertes d'entraînement "
            "et de test traduit une convergence "
            "progressive du réseau."
        )

    st.divider()

    matrice, commentaire = st.columns([1, 1])

    with matrice:

        afficher_graphique(
            "confusion_matrix",
            "Matrice de confusion",
            "La diagonale dominante indique que la "
            "majorité des observations sont "
            "correctement classées."
        )

    with commentaire:

        st.markdown("""
        <div class="info-card">

            <div class="info-title">
                Interprétation scientifique
            </div>

            La matrice de confusion permet d'évaluer
            les performances du modèle pour chaque
            classe de chiffres.

            <br><br>

            Les valeurs diagonales correspondent
            aux classifications correctes, tandis
            que les valeurs hors diagonale
            représentent les erreurs de classification.

            <br><br>

            Les confusions résiduelles peuvent
            notamment concerner des chiffres dont
            les formes manuscrites sont proches.

        </div>
        """, unsafe_allow_html=True)

        st.warning(
            "Les performances sur MNIST ne garantissent "
            "pas une accuracy identique sur des dessins "
            "libres ou des photographies externes."
        )


# ==========================================================
# ONGLET 4 : ARCHITECTURE
# ==========================================================

with tab4:

    st.subheader("Architecture du réseau neuronal")

    st.markdown("""
    <div class="info-card">

        <div class="info-title">
            Convolutional Neural Network
        </div>

        Le réseau extrait les caractéristiques visuelles
        des images à travers plusieurs opérations de
        convolution et de pooling, avant de réaliser
        la classification finale.

    </div>
    """, unsafe_allow_html=True)

    arch1, arch2 = st.columns([1.1, 1])

    with arch1:

        couches = [
            (
                "Image d'entrée",
                "1 canal · 28 × 28 pixels"
            ),
            (
                "Convolution 1",
                "10 filtres · Noyau 5 × 5 · ReLU · MaxPooling"
            ),
            (
                "Convolution 2",
                "20 filtres · Noyau 5 × 5 · Dropout2D · Pooling"
            ),
            (
                "Flatten",
                "320 caractéristiques"
            ),
            (
                "Couche entièrement connectée",
                "50 neurones · ReLU · Dropout"
            ),
            (
                "Couche de sortie",
                "10 neurones · Softmax pour les scores"
            )
        ]

        for i, (titre, detail) in enumerate(couches):

            st.markdown(f"""
            <div class="architecture-layer">

                <div class="architecture-title">
                    {titre}
                </div>

                <div class="architecture-detail">
                    {detail}
                </div>

            </div>
            """, unsafe_allow_html=True)

            if i < len(couches) - 1:

                st.markdown("""
                <div class="architecture-arrow">
                    ↓
                </div>
                """, unsafe_allow_html=True)

    with arch2:

        st.subheader("Hyperparamètres")

        st.markdown("""
        | Paramètre | Valeur |
        |---|---|
        | Framework | PyTorch |
        | Optimiseur | Adam |
        | Learning rate | 0,001 |
        | Batch size | 64 |
        | Époques | 5 |
        | Loss | CrossEntropyLoss |
        | Graine | 42 |
        | Classes | 10 |
        """)

        st.metric(
            "Paramètres entraînables",
            f"{nombre_parametres:,}".replace(",", " ")
        )

        st.markdown("""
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
            classification des caractéristiques extraites.

            <br><br>

            <strong>Softmax :</strong>
            conversion des scores en probabilités.

        </div>
        """, unsafe_allow_html=True)


# ==========================================================
# PIED DE PAGE
# ==========================================================

st.divider()

st.markdown("""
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
""", unsafe_allow_html=True)
