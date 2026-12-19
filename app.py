
import streamlit as st
import torch
import numpy as np
import matplotlib.pyplot as plt
import hashlib

from PIL import Image, ImageOps
from pathlib import Path
from streamlit_drawable_canvas import st_canvas
from src.model import ReseauCNN


# =====================================================
# CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="DigitVision AI | Gilles GOUDEME",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS / "model.pt"

AUTEUR = "GOUDEME Gilles Hamade Manhouèdo"

GITHUB = (
    "https://github.com/gillesgoudeme-cmyk/"
    "Projet-MNIST-CNN-ANAGO-BOSSA-GOUDEME-TCHEBE"
)


# =====================================================
# DESIGN
# =====================================================

st.html("""
<style>

:root {
    --bg: #080f1e;
    --card: #111d30;
    --accent: #4de0ca;
    --border: #25364e;
    --text: #e2e8f0;
    --muted: #94a3b8;
}

html, body, .stApp,
h1, h2, h3, h4, h5,
p, label, button, input, textarea,
[data-testid="stMarkdownContainer"],
[data-testid="stMetricLabel"],
[data-testid="stMetricValue"] {
    font-family: "Maiandra GD", "Trebuchet MS",
                 sans-serif !important;
}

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
    max-width: 1380px;
    padding-top: 3rem;
    padding-bottom: 2rem;
}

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
    font-size: 1.3rem !important;
}

/* BANNIERE PRINCIPALE */

.hero {
    background: linear-gradient(
        120deg, #102a43, #134e4a
    );
    border: 1px solid #28566b;
    border-radius: 20px;
    padding: 32px;
    margin-bottom: 18px;
}

.hero-label {
    color: #5eead4;
    font-size: 11px;
    letter-spacing: 2.5px;
    font-weight: bold;
}

.hero-title {
    font-size: clamp(32px, 5vw, 50px);
    font-weight: bold;
    color: #ffffff;
    margin: 10px 0;
}

.hero-description {
    color: #cbd5e1;
    font-size: 16px;
    line-height: 1.7;
}

.hero-author {
    color: #ffffff;
    font-size: 16px;
    margin-top: 22px;
    font-weight: bold;
}

.hero-role {
    color: #94a3b8;
    font-size: 13px;
    margin-top: 4px;
}

.status {
    display: inline-block;
    margin-top: 18px;
    background: rgba(45,212,191,0.12);
    border: 1px solid rgba(45,212,191,0.25);
    color: #5eead4;
    padding: 7px 15px;
    border-radius: 25px;
    font-size: 12px;
}

/* CARTES STATISTIQUES */

[data-testid="stMetric"] {
    background: linear-gradient(
        145deg, #152338, #101b2d
    );
    border: 1px solid #293c54;
    border-radius: 14px;
    padding: 18px;
    min-height: 105px;
}

[data-testid="stMetricLabel"] {
    color: #94a3b8 !important;
}

[data-testid="stMetricValue"] {
    color: #4de0ca !important;
    font-size: 1.8rem !important;
    font-weight: bold !important;
}

/* NAVIGATION */

div[data-testid="stRadio"] div[role="radiogroup"] {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    background: #111d30;
    border: 1px solid #25364e;
    border-radius: 14px;
    padding: 8px;
}

div[data-testid="stRadio"] label {
    background: #152338;
    border: 1px solid #293c54;
    border-radius: 9px;
    padding: 10px 16px;
    cursor: pointer;
}

div[data-testid="stRadio"] label:hover {
    background: #164e63;
    border-color: #4de0ca;
}

div[data-testid="stRadio"] label:has(
    input:checked
) {
    background: #164e63;
    border-color: #4de0ca;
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

/* CARTES INFORMATIVES */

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

[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: #25364e !important;
    border-radius: 15px !important;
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
}

/* PREDICTION */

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

/* PROBABILITES */

.prob-row {
    display: flex;
    align-items: center;
    gap: 12px;
    margin: 10px 0;
}

.prob-label {
    width: 20px;
    color: #cbd5e1;
    font-size: 15px;
}

.prob-track {
    flex: 1;
    height: 10px;
    background: #25364e;
    border-radius: 20px;
    overflow: hidden;
}

.prob-value {
    width: 65px;
    text-align: right;
    font-size: 13px;
    color: #cbd5e1;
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

/* ELEMENTS GENERAUX */

[data-testid="stFileUploaderDropzone"] {
    background: #111d30;
    border: 2px dashed #34506a;
    border-radius: 14px;
    padding: 20px;
}

[data-testid="stImage"] img {
    border-radius: 10px;
}

.stProgress > div > div > div > div {
    background: #4de0ca;
}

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
    line-height: 1.9;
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


# =====================================================
# CHARGEMENT DU MODELE
# =====================================================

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
        "Impossible de charger le modèle CNN."
    )

    st.stop()


# =====================================================
# SESSION
# =====================================================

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


# =====================================================
# PRETRAITEMENT
# =====================================================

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


# =====================================================
# PREDICTION
# =====================================================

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


# =====================================================
# GRAPHIQUE LEGER DES PROBABILITES
# =====================================================

def afficher_probabilites(probabilites, chiffre):

    contenu = ""

    for i, probabilite in enumerate(probabilites):

        valeur = float(probabilite * 100)

        couleur = (
            "#4de0ca"
            if i == chiffre
            else "#64748b"
        )

        contenu += f"""
        <div class="prob-row">

            <div class="prob-label">
                {i}
            </div>

            <div class="prob-track">

                <div style="
                    width:{valeur:.5f}%;
                    height:100%;
                    background:{couleur};
                    border-radius:20px;
                "></div>

            </div>

            <div class="prob-value">
                {valeur:.2f}%
            </div>

        </div>
        """

    st.html(contenu)


# =====================================================
# AFFICHAGE DES RESULTATS
# =====================================================

def afficher_attente(message):

    st.html(f"""
    <div class="prediction-card">

        <div class="prediction-label">
            EN ATTENTE D'ANALYSE
        </div>

        <div class="prediction-digit">
            ?
        </div>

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

    st.html(f"""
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

        st.success(
            "Score de confiance élevé."
        )

    elif confiance >= 0.50:

        st.warning(
            "Prédiction relativement incertaine."
        )

    else:

        st.warning(
            "Essayez un chiffre plus lisible."
        )

    st.subheader(
        "Distribution des probabilités"
    )

    afficher_probabilites(
        probabilites,
        chiffre
    )

    with st.expander(
        "Visualiser l'image prétraitée"
    ):

        st.image(
            image_traitee.resize(
                (224, 224),
                Image.Resampling.NEAREST
            ),
            width=180,
            caption="Entrée du CNN : 28 × 28 pixels"
        )

    st.caption(
        "Les scores softmax ne garantissent pas "
        "l'exactitude de chaque prédiction."
    )


# =====================================================
# BARRE LATERALE
# =====================================================

with st.sidebar:

    st.html("""
    <div class="sidebar-brand">
        ◈ DigitVision AI
    </div>

    <div class="sidebar-subtitle">
        DEEP LEARNING PLATFORM
    </div>
    """)

    st.html(f"""
    <div class="info-card">

        <div class="info-title">
            Développement de l'application
        </div>

        <strong>{AUTEUR}</strong>

        <br><br>

        Ingénierie Statistique et Économique

        <br>

        ENEAM

    </div>
    """)

    st.html("""
    <div class="info-card">

        <div class="info-title">
            Informations techniques
        </div>

        Framework : PyTorch<br>
        Architecture : CNN<br>
        Dataset : MNIST<br>
        Optimiseur : Adam<br>
        Loss : CrossEntropyLoss<br>
        Batch size : 64<br>
        Époques : 5

    </div>
    """)

    st.link_button(
        "Consulter le code source",
        GITHUB,
        use_container_width=True
    )

    st.caption(
        "DigitVision AI · Version 2.0"
    )


# =====================================================
# BANNIERE
# =====================================================

st.html(f"""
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

    <div class="hero-author">
        {AUTEUR}
    </div>

    <div class="hero-role">
        Ingénierie Statistique et Économique · ENEAM
    </div>

    <div class="status">
        ● Modèle CNN chargé
    </div>

</div>
""")


# =====================================================
# INDICATEURS
# =====================================================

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
    "Accuracy rapportée sur le jeu de test MNIST."
)

st.divider()


# =====================================================
# NAVIGATION CONDITIONNELLE
# =====================================================

page = st.radio(
    "Navigation",
    [
        "✍️ Reconnaissance",
        "📷 Importation",
        "📊 Performances",
        "🧠 Architecture",
        "👤 À propos"
    ],
    horizontal=True,
    label_visibility="collapsed",
    key="navigation"
)

st.divider()


# =====================================================
# PAGE 1 : RECONNAISSANCE
# =====================================================

if page == "✍️ Reconnaissance":

    st.subheader(
        "Reconnaissance interactive"
    )

    st.caption(
        "Dessinez un chiffre manuscrit de 0 à 9."
    )

    col_dessin, col_resultat = st.columns(
        [1, 1.2],
        gap="medium"
    )

    with col_dessin:

        with st.container(border=True):

            st.subheader(
                "Zone de dessin"
            )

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

        st.html("""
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

            st.subheader(
                "Résultat de l'analyse"
            )

            if st.session_state.resultat_dessin is not None:

                afficher_resultat(
                    st.session_state.resultat_dessin
                )

            else:

                afficher_attente(
                    "Dessinez un chiffre pour commencer."
                )


# =====================================================
# PAGE 2 : IMPORTATION
# =====================================================

elif page == "📷 Importation":

    st.subheader(
        "Analyse d'une image externe"
    )

    st.caption(
        "Importez une image contenant un seul chiffre."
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


# =====================================================
# CACHE DES GRAPHIQUES
# =====================================================

@st.cache_data
def charger_graphique(nom):

    for extension in [
        "png", "webp", "jpg", "jpeg"
    ]:

        chemin = ARTIFACTS / f"{nom}.{extension}"

        if chemin.exists():

            return chemin.read_bytes()

    return None


def afficher_graphique(nom, titre, interpretation):

    with st.container(border=True):

        st.subheader(titre)

        graphique = charger_graphique(nom)

        if graphique is not None:

            st.image(
                graphique,
                use_container_width=True
            )

            st.html(f"""
            <div class="info-card">
                {interpretation}
            </div>
            """)

        else:

            st.info(
                "Graphique non disponible."
            )


# =====================================================
# PAGE 3 : PERFORMANCES
# =====================================================

if page == "📊 Performances":

    st.subheader(
        "Évaluation scientifique du modèle"
    )

    st.html("""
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

        st.html("""
        <div class="info-card">

            <div class="info-title">
                Interprétation scientifique
            </div>

            Les valeurs diagonales représentent
            les classifications correctes.

            <br><br>

            Les valeurs hors diagonale représentent
            les erreurs de classification.

            <br><br>

            Les confusions résiduelles peuvent
            concerner des chiffres dont les formes
            manuscrites sont visuellement proches.

        </div>
        """)

        st.warning(
            "Les performances sur MNIST ne garantissent "
            "pas une accuracy identique sur des "
            "photographies ou des dessins libres."
        )


# =====================================================
# PAGE 4 : ARCHITECTURE
# =====================================================

elif page == "🧠 Architecture":

    st.subheader(
        "Architecture du réseau neuronal"
    )

    st.html("""
    <div class="info-card">

        <div class="info-title">
            Convolutional Neural Network
        </div>

        Le réseau extrait progressivement les
        caractéristiques visuelles des images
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

            st.html(f"""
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

                st.html("""
                <div class="architecture-arrow">
                    ↓
                </div>
                """)

    with arch2:

        st.subheader(
            "Hyperparamètres"
        )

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

        st.html("""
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


# =====================================================
# PAGE 5 : A PROPOS
# =====================================================

elif page == "👤 À propos":

    st.subheader(
        "À propos de DigitVision AI"
    )

    st.html(f"""
    <div class="hero">

        <div class="hero-label">
            DEVELOPPEMENT DE L'APPLICATION
        </div>

        <div style="
            font-size:28px;
            color:#ffffff;
            font-weight:bold;
            margin:15px 0;
        ">
            {AUTEUR}
        </div>

        <div class="hero-description">

            Ingénierie Statistique et Économique

            <br>

            École Nationale d'Économie Appliquée
            et de Management — ENEAM

        </div>

    </div>
    """)

    col1, col2 = st.columns(2)

    with col1:

        st.html("""
        <div class="info-card">

            <div class="info-title">
                Présentation du projet
            </div>

            DigitVision AI est une application
            interactive de reconnaissance de chiffres
            manuscrits reposant sur un réseau
            de neurones convolutionnel.

            <br><br>

            Elle permet d'exploiter un modèle
            entraîné sur MNIST dans une interface
            accessible directement depuis un navigateur.

        </div>
        """)

    with col2:

        st.html("""
        <div class="info-card">

            <div class="info-title">
                Technologies mobilisées
            </div>

            • Python<br>
            • PyTorch<br>
            • Deep Learning<br>
            • Computer Vision<br>
            • Traitement d'images<br>
            • Streamlit<br>
            • Git et GitHub

        </div>
        """)

    st.link_button(
        "Consulter le dépôt GitHub",
        GITHUB,
        use_container_width=True
    )

    st.caption(
        "L'application web s'appuie sur le modèle "
        "du projet académique MNIST CNN."
    )


# =====================================================
# PIED DE PAGE
# =====================================================

st.divider()

st.html(f"""
<div class="custom-footer">

    <strong style="
        color:#4de0ca;
        font-size:19px;
    ">
        DigitVision AI
    </strong>

    <br><br>

    Développement de l'application web

    <br>

    <strong style="color:#e2e8f0">
        {AUTEUR}
    </strong>

    <br>

    Ingénierie Statistique et Économique · ENEAM

    <br><br>

    Python · PyTorch · Streamlit · Computer Vision

</div>
""")
