import plotly.express as px
from langchain_community.chat_models import ChatOllama
from config import MODELO_IA

class AgenteEcologo:
    def __init__(self):
        print(">> [Yo] Preparando los gráficos y el reporte...")
        self.llm = ChatOllama(model=MODELO_IA)

    def plotear_mapa_3d(self, df):
 
        # Muestra la biodiversidad en 3D interactivo.
        fig = px.scatter_3d(
            df, x='x', y='y', z='z',
            color='cluster',
            hover_data=['especie', 'metodo'],
            title='Mapa de Biodiversidad (Espacio Latente)',
            template='plotly_dark'
        )
        return fig

    def escribir_reporte(self, df):
        # Le tiro las stats a la IA para que escriba algo científico
        stats = df['especie'].value_counts().head(5).to_dict()
        total = len(df)
        
        prompt = f"""
        Actuá como ecólogo. Analizamos {total} secuencias de eDNA.
        Las especies top son: {stats}.
        Escribí 3 conclusiones breves e impactantes sobre la salud del ecosistema.
        """
        return self.llm.invoke(prompt).content