import numpy as np
import matplotlib.pyplot as plt

##################################################################################
#
# Droplet Splash (Shan Chen Model)   - LBM (2DQ9) - (Van der Waals)
#
##################################################################################

#########################################
#
# Parâmetros de Malha
#

n = 7
fn = 1
Nx = 2*fn*2**n
Ny = fn*2**n

####################################################
#
# LBM - D2Q9 
#

c_s = 1 / np.sqrt(3)
RT = 1/3

Ma = 0.1
U = Ma * c_s;

cx = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1])
cy = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1])
w  = np.array([4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36])

####################################################
#
# Flow Parameters 
#

Re = 100
nu = U * (Nx - 1) / Re
tau = (3 * nu) + 0.5

#########################################
#
# Shan Chen Parameters 
#

G = -1

#########################################
#
# Van der Waals Parameters - Lattice Units
#

R_lbm = 1.0
T_lbm = 1/3
a = 9/8
b = 1/3

#########################################
#
# Parâmetros de Iteração
#

maxIter = 5001
Iter_Tol = 1e-9
err = 1

#########################################
#
# Droplet Geometry 
#

Lx = 2*Nx

xc = Nx/2
yc = Ny/2



R = Ny/4
Lx = 16*R
Ly = 4*R

xc = Lx / 2.0
yc = Ly / 2.0

w_interface = 1.0
delta = np.sqrt(2.0) * w_interface

rho_vapor = 0.0375
rho_liquid = 1.187

U_droplet = 0.05

#########################################
#
# Inicialização 
#

x = np.arange(Nx)
y = np.arange(Ny)
X, Y = np.meshgrid(x, y)

r = np.sqrt((X - xc)**2 + (Y - yc)**2)

droplet = 0.5 * (1.0 - np.tanh((r - R) / delta))

film = 0.5 * (1.0 + np.tanh((R/2.0 - Y) / delta))

f = np.zeros((9, Ny, Nx))

rho = rho_vapor + (rho_liquid - rho_vapor) * (droplet + film)

ux = np.zeros((Ny, Nx))
uy = -U_droplet * droplet

cu = (cx[:, None, None] * ux[None, :, :] + cy[:, None, None] * uy[None, :, :])

u2 = ux**2 + uy**2

P = np.zeros((Ny, Nx))
psi = np.zeros((Ny, Nx))

Fx = np.zeros((Ny, Nx))
Fy = np.zeros((Ny, Nx))

ux_old = ux.copy()

for i in range(9):

    f[i] = w[i] * rho * ( 1.0  + 3.0 * cu[i]  + 4.5 * cu[i]**2  - 1.5 * u2)

####################################################
#
# Main Loop
#

for it in range(maxIter):

    rho = np.sum(f, axis=0)
    
    if it % 10 == 0:

        print(
            f"Iter: {it:5d} | "
            f"rho_min: {np.nanmin(rho):.6e} | "
            f"rho_max: {np.nanmax(rho):.6e} | "
            f"max|ux|: {np.nanmax(np.abs(ux)):.6e} | "
            f"max|uy|: {np.nanmax(np.abs(uy)):.6e}"
            )
    
    ux = np.sum(f * cx[:, None, None], axis=0) / rho
    uy = np.sum(f * cy[:, None, None], axis=0) / rho
    
    P = rho#(rho * R_lbm * T_lbm) / (1 - b * rho) - a * rho**2
    
    psi = np.sqrt(abs(6*(P-rho /3)))
    
    Fx = np.zeros_like(rho)
    Fy = np.zeros_like(rho)
    
   # Fx = -G*psi*(
  #  (1/9) * np.roll(psi, -1, axis=1) +
  #  -(1/9) * np.roll(psi, +1, axis=1) +
  #  (1/36) * np.roll(psi, shift=(-1,-1), axis=(0,1)) +
  #  -(1/36) * np.roll(psi, shift=(-1,+1), axis=(0,1)) +
  #  -(1/36) * np.roll(psi, shift=(+1,+1), axis=(0,1)) +
  #  (1/36) * np.roll(psi, shift=(+1,-1), axis=(0,1)))

  #  Fy = -G*psi*(
  #  (1/9) * np.roll(psi, -1, axis=0) +
  #  -(1/9) * np.roll(psi, +1, axis=0) +
  #  (1/36) * np.roll(psi, shift=(-1,-1), axis=(0,1)) +
 #   (1/36) * np.roll(psi, shift=(-1,+1), axis=(0,1)) +
  #  -(1/36) * np.roll(psi, shift=(+1,+1), axis=(0,1)) +
  #  -(1/36) * np.roll(psi, shift=(+1,-1), axis=(0,1)))

   # ux_eq = ux + tau*Fx/rho
  #  uy_eq = uy + tau*Fy/rho
  
    ux_eq = ux
    uy_eq = uy
    
    cu = cx[:, None, None] * ux_eq[None, :, :] + cy[:, None, None] * uy_eq[None, :, :]
    
    u2 = ux_eq**2 + uy_eq**2
    
    feq = w[:, None, None] * rho[None, :, :] * (1 + 3*cu + 4.5*cu**2 - 1.5*u2[None, :, :])

    f = f - (f - feq) / tau
    
    for i in range(9):
        f[i, :, :] = np.roll(f[i, :, :], shift=(cy[i], cx[i]), axis=(0, 1))
        
    # Add BCs

    if it % 200 == 0 and it > 0:
        print(f"Iter {it}, max ux = {np.max(ux):.4f}")
        err = np.max(np.abs(ux - ux_old)) / U
        ux_old = ux.copy()
    
    if err < Iter_Tol:

        break
    

####################################################
#
# Visualization and Plots
#

import os

# Directory for saving plots
output_dir = "resultados_lbm"
os.makedirs(output_dir, exist_ok=True)

# Recalculate macroscopic variables after the simulation
rho = np.sum(f, axis=0)

rho_safe = np.maximum(rho, 1e-12)

ux = np.sum(f * cx[:, None, None], axis=0) / rho_safe
uy = np.sum(f * cy[:, None, None], axis=0) / rho_safe

# Equation of state
P = (rho * R_lbm * T_lbm) / (1.0 - b * rho) - a * rho**2

# Pseudopotential
psi = np.sqrt(np.abs(6.0 * (P - rho / 3.0)))

# Velocity magnitude
U_mag = np.sqrt(ux**2 + uy**2)

# Central positions
x_mid = Nx // 2
y_mid = Ny // 2

# Common plot settings
extent = [0, Nx - 1, 0, Ny - 1]


####################################################
#
# 1. Density Field
#

plt.figure(figsize=(10, 5))

plt.imshow(
    rho,
    origin="lower",
    extent=extent,
    aspect="equal",
    cmap="viridis"
)

plt.colorbar(label="Density")

plt.xlabel("x")
plt.ylabel("y")
plt.title("Density Field")

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "01_density.png"), dpi=300)
plt.show()


####################################################
#
# 2. Pressure Field
#

plt.figure(figsize=(10, 5))

plt.imshow(
    P,
    origin="lower",
    extent=extent,
    aspect="equal",
    cmap="plasma"
)

plt.colorbar(label="Pressure")

plt.xlabel("x")
plt.ylabel("y")
plt.title("Van der Waals Pressure Field")

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "02_pressure.png"), dpi=300)
plt.show()


####################################################
#
# 3. Pseudopotential Field
#

plt.figure(figsize=(10, 5))

plt.imshow(
    psi,
    origin="lower",
    extent=extent,
    aspect="equal",
    cmap="inferno"
)

plt.colorbar(label="Pseudopotential")

plt.xlabel("x")
plt.ylabel("y")
plt.title("Shan-Chen Pseudopotential Field")

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "03_pseudopotential.png"), dpi=300)
plt.show()


####################################################
#
# 4. Velocity Magnitude
#

plt.figure(figsize=(10, 5))

plt.imshow(
    U_mag,
    origin="lower",
    extent=extent,
    aspect="equal",
    cmap="turbo"
)

plt.colorbar(label="Velocity magnitude")

plt.xlabel("x")
plt.ylabel("y")
plt.title("Velocity Magnitude Field")

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "04_velocity_magnitude.png"), dpi=300)
plt.show()


####################################################
#
# 5. Velocity Streamlines
#

plt.figure(figsize=(10, 5))

plt.streamplot(
    X,
    Y,
    ux,
    uy,
    density=1.5,
    linewidth=0.8,
    arrowsize=1.0
)

plt.xlabel("x")
plt.ylabel("y")
plt.title("Velocity Streamlines")

plt.xlim(0, Nx - 1)
plt.ylim(0, Ny - 1)

plt.gca().set_aspect("equal")

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "05_streamlines.png"), dpi=300)
plt.show()


####################################################
#
# 6. Velocity Vector Field
#

skip = 5

plt.figure(figsize=(10, 5))

plt.quiver(
    X[::skip, ::skip],
    Y[::skip, ::skip],
    ux[::skip, ::skip],
    uy[::skip, ::skip],
    U_mag[::skip, ::skip],
    cmap="viridis"
)

plt.colorbar(label="Velocity magnitude")

plt.xlabel("x")
plt.ylabel("y")
plt.title("Velocity Vector Field")

plt.gca().set_aspect("equal")

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "06_velocity_vectors.png"), dpi=300)
plt.show()


####################################################
#
# 7. Horizontal Velocity Profile (ux)
#    Along the vertical centerline
#

plt.figure(figsize=(7, 5))

plt.plot(
    ux[:, x_mid],
    y,
    linewidth=1.5
)

plt.xlabel("Horizontal velocity, ux")
plt.ylabel("y")
plt.title("Horizontal Velocity Profile at x = Nx/2")

plt.grid(True)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "07_ux_vertical_profile.png"), dpi=300)
plt.show()


####################################################
#
#    Vertical Velocity Profile (uy)
#    Along the horizontal centerline
#

plt.figure(figsize=(7, 5))

plt.plot(
    x,
    uy[y_mid, :],
    linewidth=1.5
)

plt.xlabel("x")
plt.ylabel("Vertical velocity, uy")
plt.title("Vertical Velocity Profile at y = Ny/2")

plt.grid(True)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "08_uy_horizontal_profile.png"), dpi=300)
plt.show()


####################################################
#
# 9. Density Profile
#    Along the vertical centerline
#

plt.figure(figsize=(7, 5))

plt.plot(
    rho[:, x_mid],
    y,
    linewidth=1.5
)

plt.xlabel("Density")
plt.ylabel("y")
plt.title("Density Profile at x = Nx/2")

plt.grid(True)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "09_density_profile.png"), dpi=300)
plt.show()


####################################################
#
# 10. Pressure Profile
#     Along the vertical centerline
#

plt.figure(figsize=(7, 5))

plt.plot(
    P[:, x_mid],
    y,
    linewidth=1.5
)

plt.xlabel("Pressure")
plt.ylabel("y")
plt.title("Pressure Profile at x = Nx/2")

plt.grid(True)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "10_pressure_profile.png"), dpi=300)
plt.show()


####################################################
#
# 11. Save Numerical Results
#

np.savez_compressed(
    os.path.join(output_dir, "lbm_results.npz"),
    rho=rho,
    P=P,
    psi=psi,
    ux=ux,
    uy=uy,
    U_mag=U_mag,
    Fx=Fx,
    Fy=Fy
)

print("\nVisualization completed.")
print(f"Plots and numerical data saved in: {os.path.abspath(output_dir)}")
