import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

# 1. Cargar datos (si ya tienes X_iris definido, puedes omitir estas líneas)
iris = load_iris()
X_iris = StandardScaler().fit_transform(iris.data)
y_iris = iris.target

# 2. Reducción no lineal con t-SNE a 2 dimensiones
tsne = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=1000)
X_tsne = tsne.fit_transform(X_iris)

print("=== REDUCCIÓN NO LINEAL CON t-SNE ===")
print(f"Dimensión Original de Entrada: {X_iris.shape}")
print(f"Dimensión Reducida con t-SNE:  {X_tsne.shape}")
print(f"Divergencia KL Final (Error): {tsne.kl_divergence_:.4f}")

# 3. Visualización rápida en 2D
plt.figure(figsize=(8, 5))
scatter = plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y_iris, cmap="viridis", alpha=0.85)
plt.title("t-SNE en 2D - Dataset Iris")
plt.xlabel("Componente t-SNE 1")
plt.ylabel("Componente t-SNE 2")
plt.colorbar(scatter, label="Clase")
plt.tight_layout()
plt.show()
plt.savefig("tsne_iris.png", dpi=150)