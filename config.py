import os

ARCHIVO_INPUT = "sin_duplicados.fasta"
CARPETA_OUT = "output_hackathon"
DB_BLAST = "C:/blast_db/midori2_db"  # Mi DB local indexada

if not os.path.exists(CARPETA_OUT): os.makedirs(CARPETA_OUT)

# --- CONFIG IA ---
# Uso Llama3 local con Ollama. Gratis y sin internet.
MODELO_IA = "llama3"

# --- PERFORMANCE ---
# Voy de a 5000 para que mi compu no muera
BATCH_SIZE = 5000
CORES = 8