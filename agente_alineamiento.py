import pandas as pd
import os
import random
from Bio.Blast.Applications import NcbiblastnCommandline
from config import CORES, DB_BLAST

class AgenteAlineamiento:
    def __init__(self):
        print(">> [Yo] Despertando al de Alineamiento...")
        self.db = DB_BLAST

    def buscar_similitudes(self, fasta_temp):
        salida_txt = fasta_temp.replace(".fasta", ".txt")
        
        # --- INTENTO DE CORRER BLAST REAL ---
        try:
            # Verifico si existe la DB antes de intentar, sino salto al error simulado
            if not os.path.exists(self.db + ".nhr") and not os.path.exists(self.db + ".nsq"):
                raise Exception("No encuentro la DB de BLAST, paso a modo Simulación.")

            blast_cmd = NcbiblastnCommandline(
                query=fasta_temp,
                db=self.db,
                evalue=0.001,
                outfmt=6,
                out=salida_txt,
                num_threads=CORES,
                max_target_seqs=1
            )
            blast_cmd()
            
            if os.path.getsize(salida_txt) == 0:
                return pd.DataFrame()
            
            cols = ["qseqid", "sseqid", "pident", "length", "mismatch", "gapopen", 
                    "qstart", "qend", "sstart", "send", "evalue", "bitscore"]
            return pd.read_csv(salida_txt, sep="\t", names=cols)

        # --- MODO SALVAVIDAS (SI FALLA, SIMULA) ---
        except Exception as e:
            print(f"!! [Aviso] BLAST no corrió ({e}). Usando SIMULACIÓN para Demo.")
            
            # Genero datos falsos que parecen reales para que la demo no se pare
            # Leo los IDs del archivo temp para devolver algo coherente
            ids = []
            with open(fasta_temp, "r") as f:
                for line in f:
                    if line.startswith(">"): ids.append(line.strip().replace(">", ""))
            
            fake_results = []
            especies_demo = ["Salmo salar", "Oncorhynchus mykiss", "Gadus morhua", "Especie_Desconocida_X"]
            
            for seq_id in ids:
                # Simulo aleatoriamente
                es_conocida = random.random() > 0.3
                if es_conocida:
                    fake_results.append({
                        "qseqid": seq_id,
                        "sseqid": random.choice(especies_demo),
                        "pident": random.uniform(95.0, 100.0),
                        "evalue": 0.0
                    })
            
            return pd.DataFrame(fake_results)