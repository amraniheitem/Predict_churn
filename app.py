"""
============================================================
🚀 APPLICATION STREAMLIT - TELCO CHURN PREDICTION COMPLÈTE
============================================================
Lancer avec : streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, confusion_matrix, roc_curve)
import plotly.express as px
import plotly.graph_objects as go
import io

# ============================================================
# CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="Telco Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Style CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 42px;
        font-weight: bold;
        text-align: center;
        padding: 20px;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        margin-bottom: 30px;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================================
# FONCTIONS DE PRÉTRAITEMENT
# ============================================================
def preprocess_data(df):
    """Prétraite les données comme dans le notebook"""
    df = df.copy()
    
    # 1. Supprimer customerID
    if 'customerID' in df.columns:
        df = df.drop('customerID', axis=1)
    
    # 2. Convertir Churn si nécessaire
    if 'Churn' in df.columns and df['Churn'].dtype == 'object':
        df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    
    # 3. Convertir TotalCharges en numérique
    if 'TotalCharges' in df.columns and df['TotalCharges'].dtype == 'object':
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        df['TotalCharges'].fillna(0, inplace=True)
    
    return df

def feature_engineering(df):
    """Crée les nouvelles features"""
    df = df.copy()
    
    # Feature 1 : Tenure per Monthly Charge
    df['Tenure_per_MonthlyCharge'] = df['tenure'] / (df['MonthlyCharges'] + 1)
    
    # Feature 2 : Avg Charges per Month
    df['AvgCharges_per_Month'] = df['TotalCharges'] / (df['tenure'] + 1)
    
    # Feature 3 : High Risk Client
    df['HighRisk_Client'] = ((df['tenure'] < 12) & (df['MonthlyCharges'] > 70)).astype(int)
    
    # Feature 4 : Total Services
    services = ['PhoneService', 'MultipleLines', 'InternetService', 
                'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 
                'TechSupport', 'StreamingTV', 'StreamingMovies']
    
    df['TotalServices'] = df[services].apply(
        lambda x: sum(x.astype(str).str.contains('Yes|DSL|Fiber', case=False, na=False)), axis=1
    )
    
    return df

def encode_and_scale(df, fit_scaler=True, scaler=None):
    """Encode et normalise les données"""
    df = df.copy()
    
    # Séparer target si présente
    has_target = 'Churn' in df.columns
    if has_target:
        y = df['Churn']
        X = df.drop('Churn', axis=1)
    else:
        X = df
        y = None
    
    # Encodage OneHot
    cat_cols = X.select_dtypes(include='object').columns.tolist()
    X_encoded = pd.get_dummies(X, columns=cat_cols, drop_first=True)
    
    # Normalisation
    num_cols = ['SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges',
                'Tenure_per_MonthlyCharge', 'AvgCharges_per_Month', 'TotalServices']
    num_cols = [col for col in num_cols if col in X_encoded.columns]
    
    if fit_scaler:
        scaler = StandardScaler()
        X_encoded[num_cols] = scaler.fit_transform(X_encoded[num_cols])
    else:
        X_encoded[num_cols] = scaler.transform(X_encoded[num_cols])
    
    return X_encoded, y, scaler

# ============================================================
# CHARGEMENT DES MODÈLES
# ============================================================
@st.cache_resource
def load_models():
    """Charge les modèles"""
    models = {}
    try:
        models['Logistic Regression'] = joblib.load('lr_model.pkl')
        models['Random Forest'] = joblib.load('rf_model.pkl')
        models['XGBoost'] = joblib.load('xgb_model.pkl')
    except:
        try:
            models['Best Model'] = joblib.load('best_model_telco.pkl')
        except:
            st.error("❌ Aucun modèle trouvé !")
            st.stop()
    return models

models = load_models()

# ============================================================
# HEADER
# ============================================================
st.markdown('<div class="main-header">📊 TELCO CHURN PREDICTION</div>', 
            unsafe_allow_html=True)

# ============================================================
# SIDEBAR
# ============================================================
st.sidebar.title("🎛️ Navigation")
page = st.sidebar.radio(
    "Sections :",
    ["🏠 Accueil", "📤 Upload & Exploration", "🔧 Prétraitement", 
     "🤖 Modélisation", "🔮 Prédiction Individuelle", "📈 Comparaison"]
)

# ============================================================
# PAGE 1 : ACCUEIL
# ============================================================
if page == "🏠 Accueil":
    st.header("🎯 Bienvenue dans l'Application de Prédiction de Churn")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("🤖 Modèles", len(models))
    with col2:
        st.metric("📊 Features", "20+")
    with col3:
        st.metric("🎯 Target", "Churn (0/1)")
    
    st.markdown("---")
    
    st.subheader("📋 Pipeline Complet")
    st.write("""
    1. **📤 Upload** : Chargez votre fichier CSV
    2. **🔧 Prétraitement** : Nettoyage, feature engineering, encodage
    3. **🤖 Modélisation** : Test avec 3 modèles (LR, RF, XGBoost)
    4. **🔮 Prédiction** : Prédiction individuelle sur nouveaux clients
    5. **📈 Comparaison** : Analyse comparative des modèles
    """)
    
    st.info("👈 **Commencez par uploader votre dataset dans la section '📤 Upload & Exploration'**")

# ============================================================
# PAGE 2 : UPLOAD & EXPLORATION
# ============================================================
elif page == "📤 Upload & Exploration":
    st.header("📤 Upload de Dataset")
    
    # Option 1 : Dataset pré-chargé
    use_preloaded = st.checkbox("✅ Utiliser le dataset d'entraînement (test)", value=True)
    
    if use_preloaded:
        try:
            df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
            st.success(f"✅ Dataset pré-chargé : {df.shape[0]} lignes × {df.shape[1]} colonnes")
        except:
            st.error("❌ Dataset original introuvable. Uploadez votre fichier.")
            use_preloaded = False
    
    # Option 2 : Upload fichier
    if not use_preloaded:
        uploaded_file = st.file_uploader("📁 Choisir un fichier CSV", type=['csv'])
        
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            st.success(f"✅ Fichier chargé : {df.shape[0]} lignes × {df.shape[1]} colonnes")
        else:
            st.warning("⚠️ Veuillez uploader un fichier CSV")
            st.stop()
    
    # Sauvegarder dans session_state
    st.session_state['df_original'] = df.copy()
    
    # Exploration
    st.markdown("---")
    st.subheader("📊 Exploration du Dataset")
    
    tab1, tab2, tab3 = st.tabs(["📋 Aperçu", "📈 Statistiques", "🔍 Distribution Churn"])
    
    with tab1:
        st.dataframe(df.head(20), use_container_width=True)
        st.write(f"**Shape** : {df.shape}")
        st.write(f"**Colonnes** : {df.columns.tolist()}")
    
    with tab2:
        st.write("**Types de données :**")
        st.dataframe(df.dtypes.to_frame('Type'), use_container_width=True)
        
        st.write("**Valeurs manquantes :**")
        missing = df.isnull().sum()
        st.dataframe(missing[missing > 0].to_frame('Count'), use_container_width=True)
        if missing.sum() == 0:
            st.success("✅ Aucune valeur manquante !")
    
    with tab3:
        if 'Churn' in df.columns:
            churn_col = df['Churn'].map({'Yes': 1, 'No': 0}) if df['Churn'].dtype == 'object' else df['Churn']
            churn_counts = churn_col.value_counts()
            
            fig = px.pie(values=churn_counts.values, 
                        names=['Non-Churn', 'Churn'],
                        title='Distribution de Churn',
                        color_discrete_sequence=['#2ecc71', '#e74c3c'])
            st.plotly_chart(fig, use_container_width=True)
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Non-Churn", f"{churn_counts[0]} ({churn_counts[0]/len(churn_col)*100:.1f}%)")
            with col2:
                st.metric("Churn", f"{churn_counts[1]} ({churn_counts[1]/len(churn_col)*100:.1f}%)")
        else:
            st.warning("⚠️ Colonne 'Churn' non trouvée")

# ============================================================
# PAGE 3 : PRÉTRAITEMENT
# ============================================================
elif page == "🔧 Prétraitement":
    st.header("🔧 Prétraitement des Données")
    
    if 'df_original' not in st.session_state:
        st.warning("⚠️ Veuillez d'abord uploader un dataset dans la section 'Upload & Exploration'")
        st.stop()
    
    df = st.session_state['df_original'].copy()
    
    st.subheader("📋 Étape 1 : Nettoyage")
    
    with st.expander("🔍 Voir le code de nettoyage", expanded=False):
        st.code("""
# Supprimer customerID
# Convertir Churn (Yes/No → 1/0)
# Convertir TotalCharges en numérique
# Remplacer NaN par 0
        """)
    
    df_clean = preprocess_data(df)
    st.success(f"✅ Nettoyage terminé : {df_clean.shape}")
    
    st.markdown("---")
    st.subheader("🔧 Étape 2 : Feature Engineering")
    
    with st.expander("🔍 Nouvelles features créées", expanded=True):
        st.write("""
        1. **Tenure_per_MonthlyCharge** : Ancienneté / Prix mensuel
        2. **AvgCharges_per_Month** : Dépense moyenne par mois
        3. **HighRisk_Client** : Client nouveau + prix élevé
        4. **TotalServices** : Nombre de services actifs
        """)
    
    df_featured = feature_engineering(df_clean)
    st.success(f"✅ Feature Engineering : {df_featured.shape[1]} colonnes")
    
    # Afficher les nouvelles features
    new_features = ['Tenure_per_MonthlyCharge', 'AvgCharges_per_Month', 
                   'HighRisk_Client', 'TotalServices']
    st.dataframe(df_featured[new_features].head(10), use_container_width=True)
    
    st.markdown("---")
    st.subheader("🔤 Étape 3 : Encodage & Normalisation")
    
    X_encoded, y, scaler = encode_and_scale(df_featured, fit_scaler=True)
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Colonnes avant encodage", df_featured.shape[1])
    with col2:
        st.metric("Colonnes après encodage", X_encoded.shape[1])
    
    st.success("✅ Encodage OneHot + Normalisation StandardScaler appliqués")
    
    # Sauvegarder dans session_state
    st.session_state['X_processed'] = X_encoded
    st.session_state['y_processed'] = y
    st.session_state['scaler'] = scaler
    st.session_state['feature_names'] = X_encoded.columns.tolist()
    
    st.info("✅ Données prêtes pour la modélisation ! Passez à la section suivante.")

# ============================================================
# PAGE 4 : MODÉLISATION
# ============================================================
elif page == "🤖 Modélisation":
    st.header("🤖 Évaluation des Modèles")
    
    if 'X_processed' not in st.session_state:
        st.warning("⚠️ Veuillez d'abord prétraiter les données")
        st.stop()
    
    X = st.session_state['X_processed']
    y = st.session_state['y_processed']
    
    if y is None:
        st.error("❌ Pas de target 'Churn' dans le dataset")
        st.stop()
    
    # Split train/test
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    st.write(f"📊 **Train** : {X_train.shape[0]} | **Test** : {X_test.shape[0]}")
    
    # Sélection modèle
    model_name = st.selectbox("Choisir un modèle :", list(models.keys()))
    model = models[model_name]
    
    if st.button("🚀 Lancer l'évaluation", type="primary"):
        with st.spinner("⏳ Entraînement en cours..."):
            # Aligner les colonnes (important !)
            train_cols = model.feature_names_in_ if hasattr(model, 'feature_names_in_') else X_train.columns
            
            # Ajouter colonnes manquantes avec des 0
            for col in train_cols:
                if col not in X_test.columns:
                    X_test[col] = 0
            
            # Réordonner
            X_test_aligned = X_test[train_cols]
            
            # Prédictions
            y_pred = model.predict(X_test_aligned)
            y_pred_proba = model.predict_proba(X_test_aligned)[:, 1]
        
        # Métriques
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        st.success("✅ Évaluation terminée !")
        
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Accuracy", f"{accuracy:.3f}")
        col2.metric("Precision", f"{precision:.3f}")
        col3.metric("Recall", f"{recall:.3f}")
        col4.metric("F1-Score", f"{f1:.3f}")
        col5.metric("ROC-AUC", f"{roc_auc:.3f}")
        
        st.markdown("---")
        
        # Visualisations
        tab1, tab2, tab3 = st.tabs(["🔢 Confusion Matrix", "📈 ROC Curve", "🎯 Feature Importance"])
        
        with tab1:
            cm = confusion_matrix(y_test, y_pred)
            fig, ax = plt.subplots(figsize=(6, 5))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                       xticklabels=['Non-Churn', 'Churn'],
                       yticklabels=['Non-Churn', 'Churn'])
            ax.set_title(f'Matrice de Confusion - {model_name}')
            st.pyplot(fig)
        
        with tab2:
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', 
                                    name=f'{model_name} (AUC={roc_auc:.3f})'))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', 
                                    name='Chance', line=dict(dash='dash')))
            fig.update_layout(title='Courbe ROC', xaxis_title='FPR', yaxis_title='TPR')
            st.plotly_chart(fig, use_container_width=True)
        
        with tab3:
            if hasattr(model, 'feature_importances_'):
                importance_df = pd.DataFrame({
                    'Feature': train_cols,
                    'Importance': model.feature_importances_
                }).sort_values('Importance', ascending=False).head(15)
                
                fig = px.bar(importance_df, x='Importance', y='Feature', orientation='h',
                            title=f'Top 15 Features - {model_name}')
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("⚠️ Ce modèle ne supporte pas feature importance")

# ============================================================
# PAGE 5 : PRÉDICTION INDIVIDUELLE
# ============================================================
elif page == "🔮 Prédiction Individuelle":
    st.header("🔮 Prédiction sur un Nouveau Client")
    
    if 'scaler' not in st.session_state:
        st.warning("⚠️ Veuillez d'abord prétraiter les données")
        st.stop()
    
    model_name = st.selectbox("Choisir un modèle :", list(models.keys()))
    model = models[model_name]
    
    st.markdown("---")
    st.subheader("📝 Entrez les caractéristiques du client")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        gender = st.selectbox("Gender", ['Male', 'Female'])
        senior_citizen = st.selectbox("Senior Citizen", [0, 1])
        partner = st.selectbox("Partner", ['Yes', 'No'])
        dependents = st.selectbox("Dependents", ['Yes', 'No'])
        tenure = st.slider("Tenure (mois)", 0, 72, 12)
    
    with col2:
        phone_service = st.selectbox("Phone Service", ['Yes', 'No'])
        multiple_lines = st.selectbox("Multiple Lines", ['Yes', 'No', 'No phone service'])
        internet_service = st.selectbox("Internet Service", ['DSL', 'Fiber optic', 'No'])
        online_security = st.selectbox("Online Security", ['Yes', 'No', 'No internet service'])
        online_backup = st.selectbox("Online Backup", ['Yes', 'No', 'No internet service'])
    
    with col3:
        device_protection = st.selectbox("Device Protection", ['Yes', 'No', 'No internet service'])
        tech_support = st.selectbox("Tech Support", ['Yes', 'No', 'No internet service'])
        streaming_tv = st.selectbox("Streaming TV", ['Yes', 'No', 'No internet service'])
        streaming_movies = st.selectbox("Streaming Movies", ['Yes', 'No', 'No internet service'])
        contract = st.selectbox("Contract", ['Month-to-month', 'One year', 'Two year'])
    
    col4, col5 = st.columns(2)
    with col4:
        paperless_billing = st.selectbox("Paperless Billing", ['Yes', 'No'])
        payment_method = st.selectbox("Payment Method", 
                                     ['Electronic check', 'Mailed check', 
                                      'Bank transfer (automatic)', 'Credit card (automatic)'])
    with col5:
        monthly_charges = st.number_input("Monthly Charges ($)", 18.0, 119.0, 65.0)
        total_charges = st.number_input("Total Charges ($)", 0.0, 8700.0, 1000.0)
    
    if st.button("🔮 PRÉDIRE LE CHURN", type="primary"):
        # Créer DataFrame
        input_data = pd.DataFrame({
            'gender': [gender],
            'SeniorCitizen': [senior_citizen],
            'Partner': [partner],
            'Dependents': [dependents],
            'tenure': [tenure],
            'PhoneService': [phone_service],
            'MultipleLines': [multiple_lines],
            'InternetService': [internet_service],
            'OnlineSecurity': [online_security],
            'OnlineBackup': [online_backup],
            'DeviceProtection': [device_protection],
            'TechSupport': [tech_support],
            'StreamingTV': [streaming_tv],
            'StreamingMovies': [streaming_movies],
            'Contract': [contract],
            'PaperlessBilling': [paperless_billing],
            'PaymentMethod': [payment_method],
            'MonthlyCharges': [monthly_charges],
            'TotalCharges': [total_charges]
        })
        
        # Prétraitement
        input_featured = feature_engineering(input_data)
        X_input, _, _ = encode_and_scale(input_featured, fit_scaler=False, scaler=st.session_state['scaler'])
        
        # Aligner colonnes
        train_cols = model.feature_names_in_ if hasattr(model, 'feature_names_in_') else st.session_state['feature_names']
        for col in train_cols:
            if col not in X_input.columns:
                X_input[col] = 0
        X_input = X_input[train_cols]
        
        # Prédiction
        prediction = model.predict(X_input)[0]
        proba = model.predict_proba(X_input)[0, 1]
        
        st.markdown("---")
        st.subheader("📊 Résultat")
        
        if prediction == 1:
            st.error(f"⚠️ **CHURN PRÉDIT** - Probabilité : {proba:.1%}")
            st.write("🎯 **Actions recommandées** :")
            st.write("- Contacter le client immédiatement")
            st.write("- Proposer une offre de fidélisation")
            st.write("- Offrir une réduction temporaire")
        else:
            st.success(f"✅ **PAS DE CHURN** - Probabilité non-churn : {1-proba:.1%}")
            st.write("✨ Client fidèle - maintenir la qualité de service")

# ============================================================
# PAGE 6 : COMPARAISON
# ============================================================
elif page == "📈 Comparaison":
    st.header("📈 Comparaison des 3 Modèles")
    
    if 'X_processed' not in st.session_state:
        st.warning("⚠️ Veuillez d'abord prétraiter les données")
        st.stop()
    
    X = st.session_state['X_processed']
    y = st.session_state['y_processed']
    
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    results = []
    for name, model in models.items():
        # Aligner colonnes
        train_cols = model.feature_names_in_ if hasattr(model, 'feature_names_in_') else X_test.columns
        X_test_aligned = X_test.copy()
        for col in train_cols:
            if col not in X_test_aligned.columns:
                X_test_aligned[col] = 0
        X_test_aligned = X_test_aligned[train_cols]
        
        y_pred = model.predict(X_test_aligned)
        y_pred_proba = model.predict_proba(X_test_aligned)[:, 1]
        
        results.append({
            'Modèle': name,
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred),
            'Recall': recall_score(y_test, y_pred),
            'F1-Score': f1_score(y_test, y_pred),
            'ROC-AUC': roc_auc_score(y_test, y_pred_proba)
        })
    
    comparison_df = pd.DataFrame(results)
    
    st.dataframe(comparison_df.style.highlight_max(axis=0, 
                subset=['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'],
                color='lightgreen'), use_container_width=True)
    
    # Graphique radar
    fig = go.Figure()
    for idx, row in comparison_df.iterrows():
        fig.add_trace(go.Scatterpolar(
            r=[row['Accuracy'], row['Precision'], row['Recall'], row['F1-Score'], row['ROC-AUC']],
            theta=['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'],
            fill='toself',
            name=row['Modèle']
        ))
    
    fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                     title="Comparaison Multi-Métriques")
    st.plotly_chart(fig, use_container_width=True)
    
    best_idx = comparison_df['F1-Score'].idxmax()
    st.success(f"🏆 **Meilleur Modèle** : {comparison_df.loc[best_idx, 'Modèle']} "
              f"(F1-Score = {comparison_df.loc[best_idx, 'F1-Score']:.4f})")

# ============================================================
# FOOTER
# ============================================================
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: gray;'>
        📊 Telco Churn Prediction | Développé avec Streamlit | 2024
    </div>
""", unsafe_allow_html=True)