import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm

def plot_kl_divergence():
    x = np.linspace(0.01, 0.99, 100)
    y = np.linspace(0.01, 0.99, 100)
    X, Y = np.meshgrid(x, y)
    Z = X * np.log(X / Y)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(X, Y, Z, cmap=cm.viridis)
    ax.set_xlabel('P(x)')
    ax.set_ylabel('Q(x)')
    ax.set_zlabel('KL Divergence')
    ax.set_title('Kullback-Leibler Divergence')
    fig.colorbar(surf)
    plt.savefig('kl_divergence.png')
    plt.close()

def plot_mutual_information():
    x = np.linspace(0.01, 0.99, 100)
    y = np.linspace(0.01, 0.99, 100)
    X, Y = np.meshgrid(x, y)
    Z = X * np.log(X / (X * Y)) + (1 - X) * np.log((1 - X) / ((1 - X) * (1 - Y)))

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(X, Y, Z, cmap=cm.viridis)
    ax.set_xlabel('P(X=1)')
    ax.set_ylabel('P(Y=1)')
    ax.set_zlabel('Mutual Information')
    ax.set_title('Mutual Information for Binary Variables')
    fig.colorbar(surf)
    plt.savefig('mutual_information.png')
    plt.close()

def plot_mcmis_plus():
    tau = np.linspace(0, 1, 100)
    rewrite_iterations = np.linspace(1, 10, 10)
    X, Y = np.meshgrid(tau, rewrite_iterations)
    Z = np.sin(X * np.pi) * np.log(Y + 1)  # This is a placeholder function

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(X, Y, Z, cmap=cm.viridis)
    ax.set_xlabel('Scale (τ)')
    ax.set_ylabel('Rewrite Iterations')
    ax.set_zlabel('MCMIS+ Value')
    ax.set_title('MCMIS+ Visualization')
    fig.colorbar(surf)
    plt.savefig('mcmis_plus.png')
    plt.close()

def plot_hilbert_space():
    t = np.linspace(0, 2*np.pi, 100)
    x = np.sin(t)
    y = np.cos(t)
    z = t

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(x, y, z)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('Representation in Hilbert Space')
    plt.savefig('hilbert_space.png')
    plt.close()

def plot_martingale_convergence():
    n = 1000
    t = np.linspace(0, 1, n)
    paths = 5
    
    fig, ax = plt.subplots(figsize=(10, 6))
    for _ in range(paths):
        W = np.random.standard_normal(size=n)
        W = np.cumsum(W) * np.sqrt(1/n)
        ax.plot(t, W)
    
    ax.set_xlabel('Time')
    ax.set_ylabel('Value')
    ax.set_title('Martingale Convergence')
    plt.savefig('martingale_convergence.png')
    plt.close()

def plot_rewrite_invariance():
    x = np.linspace(0, 1, 100)
    y_human = 1 - np.exp(-5*x)
    y_ai = np.exp(-5*(1-x)) - np.exp(-5)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x, y_human, label='Human-authored')
    ax.plot(x, y_ai, label='AI-generated')
    ax.set_xlabel('Rewrite Iterations')
    ax.set_ylabel('MCMIS+ Value')
    ax.set_title('Modified Rewrite Invariance')
    ax.legend()
    plt.savefig('rewrite_invariance.png')
    plt.close()

if __name__ == "__main__":
    plot_kl_divergence()
    plot_mutual_information()
    plot_mcmis_plus()
    plot_hilbert_space()
    plot_martingale_convergence()
    plot_rewrite_invariance()
    print("All visualizations have been generated and saved.")