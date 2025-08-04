import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def generate_curve(is_ai, t):
    if is_ai:
        return np.cos(t), np.sin(t), t/3 + 0.7
    else:
        return np.cos(t), np.sin(t), np.sin(t/2)/3 + 0.3

t = np.linspace(0, 2*np.pi, 100)
x_ai, y_ai, z_ai = generate_curve(True, t)
x_human, y_human, z_human = generate_curve(False, t)

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

ax.plot(x_ai, y_ai, z_ai, 'b-', label='AI Generated')
ax.plot(x_human, y_human, z_human, 'r-', label='Human Written')

ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('MCMIS+ Value')
ax.set_title('MCMIS+ Representation in Hilbert Space')
ax.legend()

plt.savefig('hilbert_space_mcmis.png', dpi=300, bbox_inches='tight')
plt.close()

print("Hilbert space representation has been saved as 'hilbert_space_mcmis.png'.")