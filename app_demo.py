import streamlit as st
import pandas as pd
import os
from Bio import SeqIO
from config import *

# Importo los agentes
from agente_alineamiento import AgenteAlineamiento
from agente_embeddings import AgenteEmbeddings
from agente_taxonomo import AgenteTaxonomo
from agente_ecologo import AgenteEcologo

# Config de la página para que se vea Pro
st.set_page_config(page_title="BioScan AI", layout="wide", page_icon="🧬")

st.title("🧬 BioScan AI: eDNA Classifier")
st.markdown("**Hackathon Build** | Detectando especies y *Dark Taxa* en tiempo real con IA Híbrida.")

# --- SIDEBAR ---
with st.sidebar:
    st.header("🎛️ Control Panel")
    archivo = st.file_uploader("Subir FASTA", type=["fasta"])
    start_btn = st.button("🔥 EJECUTAR ANÁLISIS")
    st.divider()
    st.caption(f"Motor: {MODELO_IA} | Threads: {CORES}")

# --- INICIALIZACIÓN ---
if 'data' not in st.session_state: st.session_state.data = pd.DataFrame()

def correr_sistema():
    # Levanto los agentes
    a_align = AgenteAlineamiento()
    a_embed = AgenteEmbeddings()
    a_taxo = AgenteTaxonomo()
    
    # Guardo el archivo temporal
    with open("temp_upload.fasta", "wb") as f:
        f.write(archivo.getbuffer())

    # Contenedores para ver el progreso en vivo
    progreso = st.progress(0)
    log = st.empty()
    tabla_live = st.empty()
    
    resultados = []
    ids, seqs = [], []
    total_leido = 0
    
    # Leo el archivo de a poco
    for record in SeqIO.parse("temp_upload.fasta", "fasta"):
        ids.append(record.id)
        seqs.append(str(record.seq).upper())
        
        # Cuando lleno el batch, proceso
        if len(ids) >= BATCH_SIZE:
            total_leido += len(ids)
            log.info(f"⚡ Moliendo lote de {len(ids)} secuencias... (Total: {total_leido})")
            
            # 1. Alineamiento
            with open("batch.fasta", "w") as f:
                for i, s in enumerate(ids): f.write(f">{s}\n{seqs[i]}\n")
            df_blast = a_align.buscar_similitudes("batch.fasta")
            
            # 2. Embeddings (Aprende y predice)
            a_embed.aprender_sobre_la_marcha(seqs)
            df_emb = a_embed.predecir_grupo(seqs)
            
            # 3. Decisión Final
            df_res = a_taxo.tomar_decision(ids, df_blast, df_emb)
            resultados.append(df_res)
            
            # Actualizo la UI
            tabla_live.dataframe(df_res[['id', 'especie', 'metodo']].head(5))
            progreso.progress(min(total_leido / 20000, 1.0)) # Barra fake para demo
            
            # Limpio para el siguiente
            ids, seqs = [], []
            
            # TRUCO HACKATHON: Corto en 20k para la demo, así no esperamos 2M
            if total_leido >= 20000: 
                st.warning("🛑 Paramos en 20k para la Demo en vivo.")
                break
    
    # Junto todo
    if resultados:
        return pd.concat(resultados)
    return pd.DataFrame()

# --- EJECUCIÓN ---
if start_btn and archivo:
    st.divider()
    with st.spinner("🤖 Los agentes están trabajando..."):
        df_final = correr_sistema()
        st.session_state.data = df_final
    st.success("✅ ¡Análisis Terminado!")

# --- RESULTADOS VISUALES ---
if not st.session_state.data.empty:
    df = st.session_state.data
    ecologo = AgenteEcologo()
    
    tab1, tab2, tab3 = st.tabs(["📊 Dashboard", "🌍 Mapa 3D", "📝 Reporte IA"])
    
    with tab1:
        col1, col2 = st.columns(2)
        col1.metric("Total Secuencias", len(df))
        col2.metric("Especies Únicas", df['especie'].nunique())
        st.bar_chart(df['especie'].value_counts().head(10))
        
    with tab2:
        st.caption("Navegá por los clusters de ADN. Los puntos aislados son potenciales nuevas especies.")
        fig = ecologo.plotear_mapa_3d(df)
        st.plotly_chart(fig, use_container_width=True)
        
    with tab3:
        if st.button("Generar Informe con Llama3"):
            with st.spinner("Escribiendo..."):
                texto = ecologo.escribir_reporte(df)
                st.markdown(texto)