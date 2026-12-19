
import streamlit as st
import streamlit.components.v1 as components
import torch
import numpy as np
import hashlib
import base64

from io import BytesIO
from pathlib import Path
from PIL import Image, ImageOps
from src.model import ReseauCNN


# ==================================================
# CONFIGURATION
# ==================================================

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
    "Projet-MNIST-CNN"
)


# ==================================================
# DESIGN
# ==================================================

st.html("""
<style>

html, body, .stApp, h1, h2, h3, h4,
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
        #173449 0%,
        #080f1e 60%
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
}

h2, h3 {
    color: #4de0ca !important;
    font-size: 1.4rem !important;
}

[data-testid="stSidebar"] {
    background: #0d1728;
    border-right: 1px solid #25364e;
}

.hero {
    background: linear-gradient(
        120deg, #102a43, #134e4a
    );
    border: 1px solid #28566b;
    border-radius: 22px;
    padding: 30px;
    margin-bottom: 18px;
}

.hero-label {
    color: #5eead4;
    font-size: 12px;
    letter-spacing: 2px;
}

.hero-title {
    font-size: clamp(30px, 5vw, 50px);
    font-weight: bold;
    color: white;
    margin: 10px 0;
}

.hero-description {
    color: #cbd5e1;
    font-size: 16px;
    line-height: 1.7;
}

.hero-author {
    color: white;
    font-size: 16px;
    font-weight: bold;
    margin-top: 20px;
}

.hero-role {
    color: #94a3b8;
    font-size: 13px;
    margin-top: 4px;
}

.status {
    display: inline-block;
    background: rgba(45,212,191,0.12);
    color: #5eead4;
    border: 1px solid #28566b;
    padding: 7px 15px;
    border-radius: 25px;
    margin-top: 15px;
    font-size: 12px;
}

[data-testid="stMetric"] {
    background: #111d30;
    border: 1px solid #293c54;
    border-radius: 14px;
    padding: 18px;
    min-height: 100px;
}

[data-testid="stMetricLabel"] {
    color: #94a3b8 !important;
}

[data-testid="stMetricValue"] {
    color: #4de0ca !important;
    font-size: 1.8rem !important;
}

div[data-testid="stRadio"] div[role="radiogroup"] {
    background: #111d30;
    border: 1px solid #25364e;
    border-radius: 12px;
    padding: 8px;
    gap: 8px;
    flex-wrap: wrap;
}

div[data-testid="stRadio"] label {
    background: #152338;
    border-radius: 8px;
    padding: 10px 15px;
    cursor: pointer;
}

div[data-testid="stRadio"] label:hover,
div[data-testid="stRadio"] label:has(input:checked) {
    background: #164e63;
    color: #4de0ca;
}

.stButton > button {
    background: linear-gradient(
        135deg, #0f766e, #0d9488
    );
    color: white !important;
    border: 1px solid #14b8a6;
    border-radius: 10px;
    min-height: 44px;
    width: 100%;
}

.stButton > button:hover {
    background: #14b8a6;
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

.prediction-card {
    background: linear-gradient(
        145deg, #132c3c, #102c2d
    );
    border: 1px solid #2b6868;
    border-radius: 18px;
    padding: 22px;
    text-align: center;
}

.prediction-label {
    color: #94a3b8;
    font-size: 12px;
    letter-spacing: 1.5px;
}

.prediction-digit {
    color: #4de0ca;
    font-size: 95px;
    font-weight: bold;
    line-height: 1.2;
}

.prediction-confidence {
    color: #f1f5f9;
    font-size: 28px;
    font-weight: bold;
}

.prob-row {
    display: flex;
    align-items: center;
    gap: 12px;
    margin: 12px 0;
}

.prob-label {
    width: 20px;
    color: #e2e8f0;
}

.prob-track {
    flex: 1;
    height: 10px;
    background: #25364e;
    border-radius: 20px;
    overflow: hidden;
}

.prob-value {
    width: 70px;
    text-align: right;
    color: #cbd5e1;
    font-size: 13px;
}

.architecture-layer {
    background: #111d30;
    border: 1px solid #34506a;
    border-radius: 12px;
    padding: 16px;
    text-align: center;
    margin: 5px auto;
}

.architecture-title {
    color: #4de0ca;
    font-size: 18px;
    font-weight: bold;
}

.architecture-detail {
    color: #94a3b8;
    font-size: 14px;
}

.architecture-arrow {
    color: #4de0ca;
    font-size: 24px;
    text-align: center;
}

[data-testid="stFileUploaderDropzone"] {
    background: #111d30;
    border: 2px dashed #34506a;
    border-radius: 14px;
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
    font-size: 13px;
    line-height: 1.8;
    padding: 25px;
}

@media(max-width:600px) {
    .hero {
        padding: 20px;
    }

    .prediction-digit {
        font-size: 75px;
    }
}

</style>
""")


# ==================================================
# CHARGEMENT DU MODELE
# ==================================================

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

    st.error("Impossible de charger le modèle CNN.")
    st.stop()


# ==================================================
# SESSION
# ==================================================

for cle, valeur in {
    "resultat_dessin": None,
    "resultat_import": None,
    "empreinte_dessin": None,
    "empreinte_import": None
}.items():

    if cle not in st.session_state:

        st.session_state[cle] = valeur


# ==================================================
# AFFICHAGE DES IMAGES SANS ST.IMAGE
# ==================================================

def afficher_image_html(image, largeur=500, legende=""):

    if isinstance(image, bytes):

        image = Image.open(BytesIO(image))

    image = image.convert("RGB")

    image.thumbnail((1600, 1600))

    buffer = BytesIO()

    image.save(buffer, format="PNG")

    encoded = base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")

    st.html(f"""
    <div style="
        text-align:center;
        margin:12px 0;
    ">

        <img
            src="data:image/png;base64,{encoded}"
            style="
                width:100%;
                max-width:{largeur}px;
                height:auto;
                border-radius:12px;
                border:1px solid #34506a;
            "
        >

    </div>
    """)

    if legende:

        st.caption(legende)


# ==================================================
# PRETRAITEMENT
# ==================================================

def pretraiter(image):

    image = ImageOps.exif_transpose(image)

    if image.mode in ("RGBA", "LA") or (
        image.mode == "P"
        and "transparency" in image.info
    ):

        image = image.convert("RGBA")

        fond = Image.new(
            "RGBA", image.size, "white"
        )

        fond.alpha_composite(image)

        image = fond.convert("RGB")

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


# ==================================================
# PREDICTION
# ==================================================

def predire(image):

    tenseur, image_traitee = pretraiter(image)

    if tenseur is None:

        st.warning(
            "Aucun chiffre exploitable détecté."
        )

        return None

    with torch.inference_mode():

        sorties = modele(tenseur)

        probabilites = torch.softmax(
            sorties,
            dim=1
        )[0].cpu().numpy()

    chiffre = int(np.argmax(probabilites))

    return {
        "chiffre": chiffre,
        "confiance": float(probabilites[chiffre]),
        "probabilites": probabilites,
        "image": image_traitee
    }


# ==================================================
# AFFICHAGE DES RESULTATS
# ==================================================

def afficher_resultat(resultat):

    if resultat is None:

        st.html("""
        <div class="prediction-card">

            <div class="prediction-label">
                EN ATTENTE D'ANALYSE
            </div>

            <div class="prediction-digit">?</div>

            <div style="color:#94a3b8">
                Importez un chiffre pour commencer.
            </div>

        </div>
        """)

        return

    chiffre = resultat["chiffre"]
    confiance = resultat["confiance"]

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

    st.progress(
        max(0.0, min(1.0, confiance))
    )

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

    contenu = ""

    for i, p in enumerate(
        resultat["probabilites"]
    ):

        valeur = float(p * 100)

        couleur = (
            "#4de0ca"
            if i == chiffre
            else "#64748b"
        )

        contenu += f"""
        <div class="prob-row">

            <div class="prob-label">{i}</div>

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

    with st.expander("Image prétraitée"):

        afficher_image_html(
            resultat["image"].resize(
                (224, 224),
                Image.Resampling.NEAREST
            ),
            largeur=180,
            legende="Entrée du CNN : 28 × 28 pixels"
        )

    st.caption(
        "Le score softmax ne garantit pas "
        "l'exactitude de la prédiction."
    )


# ==================================================
# ZONE DE DESSIN
# ==================================================

def zone_dessin():

    components.html(
        """
        <!DOCTYPE html>
        <html lang="fr">
        <head>
        <meta charset="UTF-8">

        <style>

        body {
            margin: 0;
            background: transparent;
            color: #e2e8f0;
            font-family: "Maiandra GD",
                         "Trebuchet MS", sans-serif;
        }

        .wrapper {
            text-align: center;
        }

        canvas {
            background: #000;
            border: 2px solid #34506a;
            border-radius: 14px;
            max-width: 95%;
            height: auto;
            touch-action: none;
            cursor: crosshair;
        }

        .buttons {
            display: flex;
            justify-content: center;
            flex-wrap: wrap;
            gap: 10px;
            margin-top: 12px;
        }

        button {
            background: #0f766e;
            border: 1px solid #14b8a6;
            color: white;
            border-radius: 9px;
            padding: 12px 15px;
            font-family: inherit;
            cursor: pointer;
        }

        button:hover {
            background: #0d9488;
        }

        p {
            color: #94a3b8;
            font-size: 13px;
        }

        </style>
        </head>

        <body>

        <div class="wrapper">

            <canvas
                id="canvas"
                width="280"
                height="280">
            </canvas>

            <div class="buttons">

                <button id="clear">
                    Effacer
                </button>

                <button id="download">
                    Télécharger le dessin
                </button>

            </div>

            <p>
                Dessinez un chiffre, téléchargez-le,
                puis importez-le pour son analyse.
            </p>

        </div>

        <script>

        const canvas =
            document.getElementById("canvas");

        const ctx = canvas.getContext("2d");

        let drawing = false;
        let hasInk = false;

        function reset() {

            ctx.fillStyle = "#000000";

            ctx.fillRect(
                0, 0, canvas.width, canvas.height
            );

            hasInk = false;
            drawing = false;
        }

        reset();

        function position(e) {

            const rect =
                canvas.getBoundingClientRect();

            return {
                x: (e.clientX - rect.left)
                   * canvas.width / rect.width,

                y: (e.clientY - rect.top)
                   * canvas.height / rect.height
            };
        }

        canvas.addEventListener(
            "pointerdown",
            function(e) {

                e.preventDefault();

                drawing = true;
                hasInk = true;

                canvas.setPointerCapture(
                    e.pointerId
                );

                const p = position(e);

                ctx.strokeStyle = "#ffffff";
                ctx.fillStyle = "#ffffff";
                ctx.lineWidth = 20;
                ctx.lineCap = "round";
                ctx.lineJoin = "round";

                ctx.beginPath();

                ctx.arc(
                    p.x, p.y, 10, 0, Math.PI * 2
                );

                ctx.fill();

                ctx.beginPath();
                ctx.moveTo(p.x, p.y);
            }
        );

        canvas.addEventListener(
            "pointermove",
            function(e) {

                if (!drawing) return;

                const p = position(e);

                ctx.lineTo(p.x, p.y);
                ctx.stroke();

                ctx.beginPath();
                ctx.moveTo(p.x, p.y);
            }
        );

        function stop() {

            drawing = false;
            ctx.beginPath();
        }

        canvas.addEventListener(
            "pointerup", stop
        );

        canvas.addEventListener(
            "pointercancel", stop
        );

        canvas.addEventListener(
            "lostpointercapture", stop
        );

        document.getElementById("clear")
            .addEventListener("click", reset);

        document.getElementById("download")
            .addEventListener("click", function() {

                if (!hasInk) {

                    alert(
                        "Dessinez d'abord un chiffre."
                    );

                    return;
                }

                const link =
                    document.createElement("a");

                link.download = "chiffre.png";

                link.href =
                    canvas.toDataURL("image/png");

                document.body.appendChild(link);

                link.click();

                link.remove();
            });

        </script>

        </body>
        </html>
        """,
        height=420,
        scrolling=False
    )


# ==================================================
# IMPORTATION ET ANALYSE
# ==================================================

def importer_image(cle):

    resultat_key = f"resultat_{cle}"
    empreinte_key = f"empreinte_{cle}"

    fichier = st.file_uploader(
        "Importer un chiffre manuscrit",
        type=["png", "jpg", "jpeg", "bmp", "webp"],
        key=f"upload_{cle}"
    )

    if fichier is None:

        st.session_state[resultat_key] = None
        st.session_state[empreinte_key] = None

        return

    empreinte = hashlib.sha256(
        fichier.getvalue()
    ).hexdigest()

    if empreinte != st.session_state[empreinte_key]:

        st.session_state[resultat_key] = None

        st.session_state[empreinte_key] = empreinte

    try:

        image = Image.open(fichier)

        if image.width * image.height > 20000000:

            st.session_state[resultat_key] = None

            st.error("Image trop volumineuse.")

            return

        image = ImageOps.exif_transpose(image)

        afficher_image_html(
            image.copy(),
            largeur=220,
            legende="Image originale"
        )

        if st.button(
            "Analyser le chiffre",
            type="primary",
            key=f"analyse_{cle}"
        ):

            st.session_state[resultat_key] = predire(
                image
            )

    except Exception:

        st.session_state[resultat_key] = None

        st.error(
            "Impossible d'analyser cette image."
        )


# ==================================================
# GRAPHIQUES SCIENTIFIQUES
# ==================================================

@st.cache_data
def charger_graphique(nom):

    for extension in [
        "png", "webp", "jpg", "jpeg"
    ]:

        chemin = ARTIFACTS / f"{nom}.{extension}"

        if chemin.exists():

            return chemin.read_bytes()

    return None


def afficher_graphique(nom, titre, commentaire):

    with st.container(border=True):

        st.subheader(titre)

        graphique = charger_graphique(nom)

        if graphique is not None:

            try:

                afficher_image_html(
                    graphique,
                    largeur=900,
                    legende=commentaire
                )

            except Exception:

                st.warning(
                    "Impossible d'afficher ce graphique."
                )

        else:

            st.info("Graphique non disponible.")


# ==================================================
# BARRE LATERALE
# ==================================================

with st.sidebar:

    st.title("DigitVision AI")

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
        Batch size : 64<br>
        Époques : 5

    </div>
    """)

    st.link_button(
        "Code source GitHub",
        GITHUB
    )


# ==================================================
# BANNIERE
# ==================================================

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
        convolutionnel.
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


# ==================================================
# INDICATEURS
# ==================================================

nombre_parametres = sum(
    p.numel()
    for p in modele.parameters()
    if p.requires_grad
)

c1, c2, c3, c4 = st.columns(4)

c1.metric("Accuracy MNIST", "98,38 %")
c2.metric("Classes", "10")
c3.metric("Époques", "5")

c4.metric(
    "Paramètres",
    f"{nombre_parametres:,}".replace(",", " ")
)

st.caption(
    "Accuracy rapportée sur le jeu de test MNIST."
)

st.divider()


# ==================================================
# NAVIGATION
# ==================================================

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


# ==================================================
# PAGE 1 : RECONNAISSANCE
# ==================================================

if page == "✍️ Reconnaissance":

    st.subheader(
        "Reconnaissance de chiffres manuscrits"
    )

    gauche, droite = st.columns(
        [1, 1.2],
        gap="medium"
    )

    with gauche:

        with st.container(border=True):

            st.subheader("Zone de dessin")

            zone_dessin()

            st.caption(
                "Téléchargez votre dessin, puis "
                "importez-le ci-dessous."
            )

            importer_image("dessin")

        st.html("""
        <div class="info-card">

            <div class="info-title">
                Conseils d'utilisation
            </div>

            • Dessinez un seul chiffre de 0 à 9.<br>
            • Écrivez suffisamment grand.<br>
            • Évitez de toucher les bordures.<br>
            • Téléchargez puis importez le dessin.

        </div>
        """)

    with droite:

        with st.container(border=True):

            st.subheader("Résultat de l'analyse")

            afficher_resultat(
                st.session_state.resultat_dessin
            )


# ==================================================
# PAGE 2 : IMPORTATION
# ==================================================

elif page == "📷 Importation":

    st.subheader("Analyse d'une image externe")

    gauche, droite = st.columns(
        [1, 1.2],
        gap="medium"
    )

    with gauche:

        with st.container(border=True):

            importer_image("import")

    with droite:

        with st.container(border=True):

            st.subheader("Résultat de la classification")

            afficher_resultat(
                st.session_state.resultat_import
            )


# ==================================================
# PAGE 3 : PERFORMANCES
# ==================================================

elif page == "📊 Performances":

    st.subheader(
        "Évaluation scientifique du CNN"
    )

    st.html("""
    <div class="info-card">

        <div class="info-title">
            Performances du modèle
        </div>

        Le réseau convolutionnel a obtenu une accuracy
        rapportée de <strong style="color:#4de0ca">
        98,38 %</strong> sur le jeu de test MNIST
        après cinq époques d'entraînement.

    </div>
    """)

    p1, p2, p3 = st.columns(3)

    p1.metric("Accuracy", "98,38 %")
    p2.metric("Taux d'erreur", "1,62 %")
    p3.metric("Images de test", "10 000")

    st.divider()

    gauche, droite = st.columns(2)

    with gauche:

        afficher_graphique(
            "accuracy",
            "Évolution de l'accuracy",
            "L'accuracy augmente progressivement "
            "au cours des cinq époques."
        )

    with droite:

        afficher_graphique(
            "loss",
            "Évolution de la perte",
            "Les pertes diminuent au fil des époques, "
            "indiquant une convergence du réseau."
        )

    st.divider()

    gauche, droite = st.columns(2)

    with gauche:

        afficher_graphique(
            "confusion_matrix",
            "Matrice de confusion",
            "La diagonale dominante indique "
            "une majorité de classifications correctes."
        )

    with droite:

        st.html("""
        <div class="info-card">

            <div class="info-title">
                Interprétation scientifique
            </div>

            La matrice de confusion permet
            d'évaluer les performances du réseau
            pour chaque classe de chiffres.

            <br><br>

            Les valeurs diagonales représentent
            les classifications correctes.

            <br><br>

            Les valeurs hors diagonale représentent
            les erreurs de classification.

            <br><br>

            Certaines confusions peuvent résulter
            de similitudes entre les formes
            manuscrites des chiffres.

        </div>
        """)

        st.warning(
            "Les performances sur MNIST ne garantissent "
            "pas une accuracy identique sur les "
            "photographies et dessins libres."
        )


# ==================================================
# PAGE 4 : ARCHITECTURE
# ==================================================

elif page == "🧠 Architecture":

    st.subheader(
        "Architecture du réseau convolutionnel"
    )

    st.html("""
    <div class="info-card">

        <div class="info-title">
            Convolutional Neural Network
        </div>

        Le réseau extrait progressivement
        les caractéristiques visuelles des images
        avant de réaliser leur classification.

    </div>
    """)

    gauche, droite = st.columns(2)

    with gauche:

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
                "20 filtres · 5 × 5 · Dropout · Pooling"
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

    with droite:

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
            classification finale.

            <br><br>

            <strong>Softmax :</strong>
            conversion des scores en probabilités.

        </div>
        """)


# ==================================================
# PAGE 5 : A PROPOS
# ==================================================

elif page == "👤 À propos":

    st.subheader("À propos de DigitVision AI")

    st.html(f"""
    <div class="hero">

        <div class="hero-label">
            DEVELOPPEMENT DE L'APPLICATION
        </div>

        <div class="hero-title"
             style="font-size:28px">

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

    st.html("""
    <div class="info-card">

        <div class="info-title">
            Présentation du projet
        </div>

        DigitVision AI est une application
        interactive de reconnaissance de chiffres
        manuscrits reposant sur un CNN entraîné
        sur le dataset MNIST.

        <br><br>

        Technologies mobilisées :

        Python, PyTorch, Deep Learning,
        Computer Vision, HTML, CSS,
        JavaScript, Streamlit et GitHub.

    </div>
    """)

    st.link_button(
        "Consulter le dépôt GitHub",
        GITHUB
    )

    st.caption(
        "L'application web s'appuie sur le modèle "
        "du projet académique MNIST CNN."
    )


# ==================================================
# PIED DE PAGE
# ==================================================

st.divider()

st.html(f"""
<div class="custom-footer">

    <strong style="color:#4de0ca;font-size:19px">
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
