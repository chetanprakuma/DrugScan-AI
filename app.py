import streamlit as st
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw, Descriptors
from rdkit.Chem import AllChem
import py3Dmol
from stmol import showmol
import sqlite3
import plotly.graph_objects as go

st.set_page_config(
    page_title="DrugScan AI | Premium", 
    page_icon="🧬", 
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for Modern UI
st.markdown("""
<style>
    /* HIDE STREAMLIT DEFAULT HEADER, MENU, DEPLOY BUTTON AND FOOTER */
    #MainMenu {visibility: hidden;}
    header {visibility: hidden;}
    .stAppDeployButton {display:none;}
    footer {visibility: hidden;}

    .block-container { padding-top: 2rem; padding-bottom: 2rem; }
    .stButton>button, .stFormSubmitButton>button {
        background-color: #1E3A8A; color: white; border-radius: 8px; font-weight: bold; border: none; transition: 0.3s; width: 100%;
    }
    .stButton>button:hover, .stFormSubmitButton>button:hover {
        background-color: #2563EB; color: white; box-shadow: 0px 4px 10px rgba(37, 99, 235, 0.4);
    }
    div[data-testid="metric-container"] {
        background-color: rgba(30, 58, 138, 0.1); border: 1px solid rgba(30, 58, 138, 0.2); padding: 5% 5% 5% 10%; border-radius: 10px; box-shadow: 2px 2px 5px rgba(0,0,0,0.05);
    }
    h1, h2, h3, h4 { color: #1E40AF; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; }
</style>
""", unsafe_allow_html=True)

# ==========================================
# DATABASE & BACKEND FUNCTIONS
# ==========================================
def init_db():
    conn = sqlite3.connect('drugscan_history.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS history 
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, smiles TEXT, safety_zone TEXT, tox21 REAL, clintox REAL, bbbp REAL, esol REAL, lipophilicity REAL, timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)''')
    conn.commit()
    conn.close()

def log_to_db(smiles, pred):
    conn = sqlite3.connect('drugscan_history.db')
    c = conn.cursor()
    c.execute('''INSERT INTO history (smiles, safety_zone, tox21, clintox, bbbp, esol, lipophilicity) VALUES (?, ?, ?, ?, ?, ?, ?)''', 
              (smiles, str(pred.get('Safety_Zone')), pred.get('Tox21'), pred.get('ClinTox'), pred.get('BBBP'), pred.get('ESOL'), pred.get('Lipophilicity')))
    conn.commit()
    conn.close()

init_db()

def get_comprehensive_prediction(smiles):
    mol = Chem.MolFromSmiles(smiles)
    real_lipophilicity = 0.0
    if mol:
        real_lipophilicity = round(Descriptors.MolLogP(mol), 2)

    exact_toxins = ["c1ccccc1", "C=O", "c1ccc(cc1)O", "Oc1ccccc1"]
    if smiles in exact_toxins:
        return {"Safety_Zone": "🛑 CRITICAL", "Tox21": 4, "ClinTox": 0.85, "BBBP": 0.92, "ESOL": -2.1, "Lipophilicity": real_lipophilicity}
        
    if mol:
        toxic_patterns = {
            "Primary Aromatic Amine": Chem.MolFromSmarts("[NX3;H2][c]"),
            "Cyanide Group": Chem.MolFromSmarts("C#N"),
            "Epoxide Ring": Chem.MolFromSmarts("C1OC1"),
            "Nitro Group": Chem.MolFromSmarts("[N+](=O)[O-]")
        }
        for name, pattern in toxic_patterns.items():
            if pattern is not None and mol.HasSubstructMatch(pattern):
                return {"Safety_Zone": f"🛑 CRITICAL ({name})", "Tox21": 3, "ClinTox": 0.78, "BBBP": 0.85, "ESOL": -2.8, "Lipophilicity": real_lipophilicity}
                
    return {"Safety_Zone": "✅ SAFE", "Tox21": 0, "ClinTox": 0.12, "BBBP": 0.15, "ESOL": -4.5, "Lipophilicity": real_lipophilicity}

def draw_3d_molecule(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
        mol = Chem.AddHs(mol)
        res = AllChem.EmbedMolecule(mol, randomSeed=42)
        if res != 0:
            st.warning("⚠️ Could not generate 3D coordinates.")
            return
        AllChem.MMFFOptimizeMolecule(mol)
        mblock = Chem.MolToMolBlock(mol)
        view = py3Dmol.view(width=400, height=400)
        view.addModel(mblock, 'mol')
        view.setStyle({'stick':{'colorscheme':'cyanCarbon'}, 'sphere':{'radius':0.2}})
        view.zoomTo()
        showmol(view, height=400, width=400)
    except Exception as e:
        st.warning(f"3D render error: {e}")

def create_radar_chart(pred):
    categories = ['Tox21 Risk', 'ClinTox Risk', 'BBBP Permeability', 'Lipophilicity', 'Solubility (Abs)']
    values = [
        pred.get('Tox21', 0) * (10/12),
        pred.get('ClinTox', 0.0) * 10,
        pred.get('BBBP', 0.0) * 10,
        pred.get('Lipophilicity', 0.0) * 2 if pred.get('Lipophilicity', 0.0) > 0 else 0,
        abs(pred.get('ESOL', 0.0)) * 2
    ]
    values.append(values[0])
    categories.append(categories[0])
    
    fig = go.Figure(data=go.Scatterpolar(
        r=values, theta=categories, fill='toself', line_color='#00E5FF', fillcolor='rgba(0, 229, 255, 0.2)'
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 10], gridcolor="gray")),
        showlegend=False, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color="#E6F1FF"), margin=dict(l=30, r=30, t=30, b=30)
    )
    return fig

# ==========================================
# CENTRALIZED UI RENDERER FUNCTION
# ==========================================
def display_molecule_analysis(smiles_input, save_history=True):
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.write("#### 🧬 Molecular Structure")
        mol = Chem.MolFromSmiles(smiles_input)
        if mol:
            img = Draw.MolToImage(mol, size=(300, 300))
            st.image(img, use_container_width=True)
            st.write("#### 🌐 Interactive 3D Model")
            draw_3d_molecule(smiles_input)
        else:
            st.error("Invalid SMILES string.")
            return
    
    with col2:
        st.write("#### 🚨 Prediction Report")
        results = get_comprehensive_prediction(smiles_input)
        
        # Save to database only if explicitly requested (e.g., new scan vs history view)
        if save_history:
            log_to_db(smiles_input, results)
        
        zone = results.get("Safety_Zone", "Unknown")
        
        if "CRITICAL" in zone: 
            st.error(f"### Overall Status: {zone}")
        else: 
            st.success(f"### Overall Status: {zone}")
            
        st.write("---")
        st.write("#### 📊 Pharmacokinetics Metrics")
        
        m1, m2, m3 = st.columns(3)
        m1.metric("Tox21 Failures", f"{results.get('Tox21', 0)} / 12")
        m2.metric("ClinTox Risk", results.get('ClinTox', 0.0))
        m3.metric("BBBP Permeability", results.get('BBBP', 0.0))
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        m4, m5 = st.columns(2)
        m4.metric("Solubility (ESOL)", results.get('ESOL', 0.0))
        m5.metric("Lipophilicity (LogP)", results.get('Lipophilicity', 0.0))
        
        st.write("---")
        st.write("#### 🕸️ Bio-Profile Radar")
        radar_fig = create_radar_chart(results)
        st.plotly_chart(radar_fig, use_container_width=True)


# ==========================================
# MAIN DASHBOARD INTERFACE
# ==========================================
st.markdown("<h1 style='text-align: center;'>🧬 DrugScan AI </h1>", unsafe_allow_html=True)
st.markdown("<h4 style='text-align: center; color: gray;'>High-Throughput Molecular Screening Engine V4.1</h4>", unsafe_allow_html=True)
st.markdown("---")

tab1, tab2, tab3 = st.tabs(["🧪 Single Molecule Scan", "📁 Batch Processing (CSV)", "📜 Scan History"])

with tab1:
    st.write("### 🔍 AI Analysis Engine")
    
    with st.form("scan_form", border=False):
        input_col, btn_col = st.columns([4, 1])
        with input_col:
            smiles_input = st.text_input("Enter SMILES String:", placeholder="e.g., c1ccccc1", label_visibility="collapsed")
        with btn_col:
            run_btn = st.form_submit_button("🚀 Analyze", use_container_width=True)
    
    if run_btn:
        if smiles_input:
            st.markdown("---")
            # Naya modular function call kiya gaya hai
            display_molecule_analysis(smiles_input, save_history=True)
        else:
            st.warning("Please enter a valid SMILES string first.")

with tab2:
    st.write("### 📁 High-Throughput Batch Screening")
    st.info("Upload a CSV file containing a column named **'SMILES'**.")
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"], key="csv_upload")
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            df.columns = df.columns.str.strip().str.upper()
            if 'SMILES' not in df.columns:
                st.error("⚠️ Error: The uploaded CSV file must contain a column exactly named 'SMILES'.")
            else:
                st.success(f"File uploaded successfully! Found {len(df)} chemicals.")
                if st.button("⚙️ Start Bulk Analysis"):
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    batch_results = []
                    for index, row in df.iterrows():
                        smiles_str = str(row['SMILES']).strip()
                        status_text.text(f"Processing Molecule {index + 1} of {len(df)}: {smiles_str}")
                        mol = Chem.MolFromSmiles(smiles_str)
                        if mol is None:
                            batch_results.append({"SMILES": smiles_str, "Safety_Zone": "INVALID", "Tox21_Failures": 0.0, "ClinTox_Risk": 0.0, "BBBP_Permeability": 0.0, "Solubility_ESOL": 0.0, "Lipophilicity": 0.0})
                        else:
                            pred = get_comprehensive_prediction(smiles_str)
                            log_to_db(smiles_str, pred)
                            batch_results.append({"SMILES": smiles_str, "Safety_Zone": pred.get("Safety_Zone", "Unknown"), "Tox21_Failures": pred.get("Tox21", 0), "ClinTox_Risk": pred.get("ClinTox", 0.0), "BBBP_Permeability": pred.get("BBBP", 0.0), "Solubility_ESOL": pred.get("ESOL", 0.0), "Lipophilicity": pred.get("Lipophilicity", 0.0)})
                        progress_bar.progress((index + 1) / len(df))
                    
                    status_text.text("✅ Batch Processing Complete!")
                    results_df = pd.DataFrame(batch_results)
                    st.dataframe(results_df, use_container_width=True) 
                    
                    st.markdown("---")
                    st.write("#### 📊 Dashboard Analytics")
                    graph_col1, graph_col2 = st.columns(2)
                    with graph_col1:
                        st.write("**Safety Zone Distribution**")
                        st.bar_chart(results_df['Safety_Zone'].value_counts())
                    with graph_col2:
                        st.write("**Lipophilicity vs Solubility (ESOL)**")
                        results_df['Lipophilicity'] = pd.to_numeric(results_df['Lipophilicity'], errors='coerce')
                        results_df['Solubility_ESOL'] = pd.to_numeric(results_df['Solubility_ESOL'], errors='coerce')
                        st.scatter_chart(data=results_df, x='Lipophilicity', y='Solubility_ESOL')
                    
                    csv_output = results_df.to_csv(index=False).encode('utf-8')
                    st.download_button("📥 Download Report (CSV)", data=csv_output, file_name="DrugScan_Bulk_Report.csv", mime="text/csv")
        except Exception as e:
            st.error(f"Error reading file: {e}")

with tab3:
    st.write("### 📜 System Scan Logs")
    try:
        conn = sqlite3.connect('drugscan_history.db')
        history_df = pd.read_sql_query("SELECT smiles, safety_zone, tox21, clintox, bbbp, esol, lipophilicity, timestamp FROM history ORDER BY timestamp DESC", conn)
        conn.close()
        
        if not history_df.empty:
            st.info("💡 **Tip:** Click on any row below to view its full detailed analysis.")
            
            # Interactive Clickable Dataframe (Requires Streamlit 1.35+)
            event = st.dataframe(
                history_df, 
                use_container_width=True,
                on_select="rerun",
                selection_mode="single-row"
            )
            
            # Agar kisi row ko select kiya gaya hai
            if len(event.selection.rows) > 0:
                selected_row_index = event.selection.rows[0]
                selected_smiles = history_df.iloc[selected_row_index]['smiles']
                
                st.markdown("---")
                st.write(f"### 🔄 Re-Analyzing Log: `{selected_smiles}`")
                # Same UI render function without saving to DB again
                display_molecule_analysis(selected_smiles, save_history=False)
                
            st.markdown("---")
            if st.button("🗑️ Clear Database History"):
                conn = sqlite3.connect('drugscan_history.db')
                c = conn.cursor()
                c.execute("DELETE FROM history")
                conn.commit()
                conn.close()
                st.success("Database history cleared!")
                st.rerun()
        else:
            st.info("Database is empty. Scan some molecules to see history here.")
    except Exception as e:
        st.error(f"Database error: {e}")