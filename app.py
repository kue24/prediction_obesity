import sklearn
import numpy
import scipy
import joblib
import sys
import streamlit as st
import pandas as pd
import os

DOSSIER = "model_artifacts"

modele = joblib.load(os.path.join(DOSSIER, "modele_final.joblib"))
scaler = joblib.load(os.path.join(DOSSIER, "scaler.joblib"))
encodeur_ordinal = joblib.load(os.path.join(DOSSIER, "encodeur_ordinal.joblib"))
encodeur_cible = joblib.load(os.path.join(DOSSIER, "encodeur_cible.joblib"))
noms_features = joblib.load(os.path.join(DOSSIER, "noms_features.joblib"))
st.write("Python :", sys.version)
st.write("Scikit-learn :", sklearn.__version__)
st.write("NumPy :", numpy.__version__)
st.write("SciPy :", scipy.__version__)
st.write("Joblib :", joblib.__version__)

# Présentation
st.title("🏥 Prédiction du niveau d'obésité")
st.write("Application basée sur le Machine Learning.")
st.info("Outil pédagogique, ne constitue pas un diagnostic médical.")

st.subheader("Informations de l'utilisateur")

with st.form("formulaire"):

    genre = st.selectbox("Genre", ["Female", "Male"])
    age = st.number_input("Âge", 1, 100, 21)
    hauteur = st.number_input("Hauteur (m)", 0.5, 2.5, 1.65)
    poids = st.number_input("Poids (kg)", 1.0, 300.0, 65.0)

    antecedents = st.selectbox("Antécédents familiaux", ["yes", "no"])
    favc = st.selectbox("Aliments caloriques", ["yes", "no"])
    fcvc = st.slider("Consommation de légumes", 1.0, 3.0, 2.0)
    ncp = st.slider("Nombre de repas", 1.0, 4.0, 3.0)
    caec = st.selectbox("Grignotage", ["no", "Sometimes", "Frequently", "Always"])
    smoke = st.selectbox("Tabagisme", ["yes", "no"])
    ch2o = st.slider("Consommation d'eau", 1.0, 3.0, 2.0)
    scc = st.selectbox("Surveillance des calories", ["yes", "no"])
    faf = st.slider("Activité physique", 0.0, 3.0, 1.0)
    tue = st.slider("Temps devant les écrans", 0.0, 2.0, 1.0)
    calc = st.selectbox("Consommation d'alcool", ["no", "Sometimes", "Frequently", "Always"])
    transport = st.selectbox("Transport", ["Automobile", "Bike", "Motorbike", "Public_Transportation", "Walking"])

    submitted = st.form_submit_button("Lancer la prédiction")

if submitted:
    try:
        donnees = pd.DataFrame([{
            "Gender": genre, "Age": age, "Height": hauteur, "Weight": poids,
            "family_history_with_overweight": antecedents, "FAVC": favc,
            "FCVC": fcvc, "NCP": ncp, "CAEC": caec, "SMOKE": smoke,
            "CH2O": ch2o, "SCC": scc, "FAF": faf, "TUE": tue,
            "CALC": calc, "MTRANS": transport
        }])

        mapping = {"yes": 1, "no": 0, "Male": 1, "Female": 0}

        for col in ["Gender", "family_history_with_overweight", "FAVC", "SMOKE", "SCC"]:
            donnees[col] = donnees[col].map(mapping)

        donnees[["CAEC", "CALC"]] = encodeur_ordinal.transform(donnees[["CAEC", "CALC"]])

        donnees = pd.get_dummies(donnees, columns=["MTRANS"], prefix="MTRANS", dtype=int)
        donnees = donnees.reindex(columns=list(noms_features), fill_value=0)

        donnees = scaler.transform(donnees)
        prediction = modele.predict(donnees)
        resultat = encodeur_cible.inverse_transform(prediction.astype(int))

        st.success(f"Catégorie prédite : {resultat[0]}")

    except Exception as e:
        st.error(f"Erreur : {e}")

