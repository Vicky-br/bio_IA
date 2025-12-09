import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import IncrementalPCA

class AgenteEmbeddings:
    def __init__(self):
        print(">> [Yo] Levantando el modelo matemático...")
        
        # HashingVectorizer es clave: no guarda diccionarios en RAM.
        # Rompo el ADN en palabras de 4 letras (k-mers)
        self.vectorizer = HashingVectorizer(analyzer='char', ngram_range=(4, 4), n_features=2**12)
        
        # K-Means por lotes. Aprende de a poco, ideal para los 2 Millones.
        self.kmeans = MiniBatchKMeans(n_clusters=15, random_state=42, batch_size=1000)
        
        # PCA Incremental para bajar a 2D/3D y poder graficarlo después.
        self.pca = IncrementalPCA(n_components=3) 
        
        self.entrenado = False

    def aprender_sobre_la_marcha(self, secuencias):
        # Convierto letras a números
        X = self.vectorizer.transform(secuencias)
        X_denso = X.toarray()
        
        # Ajusto los modelos con lo nuevo que llegó
        self.pca.partial_fit(X_denso)
        X_red = self.pca.transform(X_denso)
        self.kmeans.partial_fit(X_red)
        
        self.entrenado = True

    def predecir_grupo(self, secuencias):
        if not self.entrenado: return pd.DataFrame() # Por si me apuro

        # Calculo coordenadas y cluster
        X = self.vectorizer.transform(secuencias)
        X_red = self.pca.transform(X.toarray())
        clusters = self.kmeans.predict(X_red)
        
        # Devuelvo todo en un DF lindo para el dashboard
        df = pd.DataFrame(X_red, columns=['x', 'y', 'z'])
        df['cluster'] = clusters
        return df