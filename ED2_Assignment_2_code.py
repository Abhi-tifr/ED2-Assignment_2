#!/usr/bin/env python
# coding: utf-8

# In[1]:


# Question 1.) 

import numpy as np
import matplotlib.pyplot as plt

# Physical constants
c = 1
q = 1
t = 3  # time snapshot

# Define 3D grid

N = 5
x = np.linspace(-1, 1, N)
y = np.linspace(-1, 1, N)
z = np.linspace(-1, 1, N)
X, Y, Z = np.meshgrid(x, y, z)

# Speeds (fractions of c)

velocities = [0.1 * c, 0.9 * c, 0.999 * c]

# Create one large figure

fig = plt.figure(figsize=(14, 12))
plot_index = 1

for v in velocities:
    beta = v / c
    gamma = 1

    # Compute r^3
    r3 = (gamma**2 * (X - v*t)**2 + Y**2 + Z**2)**(1.5)
    r3[r3 == 0] = np.nan  # avoid divide-by-zero

    # Electric field components 
    
    Ex = gamma * (X - v*t) / r3
    Ey = gamma * Y / r3
    Ez = gamma * Z / r3
    E_mag = np.sqrt(Ex**2 + Ey**2 + Ez**2)
    Exn, Eyn, Ezn = Ex / E_mag, Ey / E_mag, Ez / E_mag  # normalize for plotting

    # Magnetic field components 
    
    Bx = np.zeros_like(X)
    By = -gamma * beta * Z / r3
    Bz = gamma * beta * Y / r3
    B_mag = np.sqrt(Bx**2 + By**2 + Bz**2)
    Bxn, Byn, Bzn = Bx / B_mag, By / B_mag, Bz / B_mag  # normalize

    #  Electric Field subplot 
    
    axE = fig.add_subplot(3, 2, plot_index, projection='3d')
    axE.quiver(X, Y, Z, Exn, Eyn, Ezn, color='blue', length=0.3)
    axE.set_title(f"Electric Field (E)\n v = {v/c:.3f} c, t = {t}s", fontsize=10)
    axE.set_xlabel("x")
    axE.set_ylabel("y")
    axE.set_zlabel("z")
    axE.set_box_aspect([1, 1, 1])
    axE.view_init(30, 45)
    axE.set_xticks([]); axE.set_yticks([]); axE.set_zticks([])
    plot_index += 1

    # Magnetic Field subplot 
    
    axB = fig.add_subplot(3, 2, plot_index, projection='3d')
    axB.quiver(X, Y, Z, Bxn, Byn, Bzn, color='red', length=0.3)
    axB.set_title(f"Magnetic Field (B)\n v = {v/c:.3f} c, t = {t}s", fontsize=10)
    axB.set_xlabel("x")
    axB.set_ylabel("y")
    axB.set_zlabel("z")
    axB.set_box_aspect([1, 1, 1])
    axB.view_init(30, 45)
    axB.set_xticks([]); axB.set_yticks([]); axB.set_zticks([])
    plot_index += 1

plt.suptitle("Electric and Magnetic Fields for Different Velocities", fontsize=14)
plt.tight_layout()
plt.subplots_adjust(top=0.93)
plt.show()


# In[2]:


# Question 2.)

import numpy as np
import matplotlib.pyplot as plt

# Constants (natural units)
c = 1
R_far = 10.0    # Far-field distance
t = 1.0         # Evaluate at t = 1
N = 6           # Grid resolution


# Beta values (initial velocity)

beta_values=[0.1, 0.3, 0.999]


# Radiation field formula (far-field)

def radiation_field(beta, beta_dot, r):
    R= r / np.linalg.norm(r)
    k= 1 - np.dot(R, beta)
    E= np.cross(R, np.cross((R - beta), beta_dot)) / (k**3 * np.linalg.norm(r))
    B= np.cross(R, E)
    return E, B

# Compute E and B field grid


def field_grid(beta, beta_dot, R_far, N=6):
    x=np.linspace(-1, 1, N)
    y=np.linspace(-1, 1, N)
    z=np.linspace(-1, 1, N)
    X, Y, Z=np.meshgrid(x, y, z)

    # Each array must be independent
    Ex=np.zeros_like(X)
    Ey=np.zeros_like(X)
    Ez=np.zeros_like(X)
    Bx=np.zeros_like(X)
    By=np.zeros_like(X)
    Bz=np.zeros_like(X)

    for i in range(N):
        for j in range(N):
            for k in range(N):
                r =np.array([X[i, j, k], Y[i, j, k], Z[i, j, k]])
                if np.linalg.norm(r)==0:
                    continue
                    
                # Apply far-field condition
                
                r =R_far * r / np.linalg.norm(r)
                E, B = radiation_field(beta, beta_dot, r)
                Ex[i, j, k], Ey[i, j, k], Ez[i, j, k] = E
                Bx[i, j, k], By[i, j, k], Bz[i, j, k] = B

    # Normalize for direction plotting
    
    E_norm =np.sqrt(Ex**2 + Ey**2 + Ez**2) 
    B_norm =np.sqrt(Bx**2 + By**2 + Bz**2) 
    return X, Y, Z, Ex/E_norm, Ey/E_norm, Ez/E_norm, Bx/B_norm, By/B_norm, Bz/B_norm


fig = plt.figure(figsize=(14, 10))
plot_index = 1

# Case 1: acceleration along z-axis


for bx in beta_values:
    beta_dot = np.array([0, 0, 0.3])
    beta = np.array([bx, 0, beta_dot[2]*t]) # Assuming initial velocity in x direction 
    X, Y, Z, Ex, Ey, Ez, Bx, By, Bz = field_grid(beta, beta_dot, R_far, N)

    ax1= fig.add_subplot(3, 4, plot_index, projection='3d')
    ax1.quiver(X, Y, Z, Ex, Ey, Ez, color='blue', length=0.15)
    ax1.set_title(f"E Field (βx={bx}, β̇=0.3 z-axis)", fontsize=9)
    ax1.set_xticks([]); ax1.set_yticks([]); ax1.set_zticks([])
    plot_index+= 1

    ax2=fig.add_subplot(3, 4, plot_index, projection='3d')
    ax2.quiver(X, Y, Z, Bx, By, Bz, color='red', length=0.15)
    ax2.set_title(f"B Field (βx={bx}, β̇=0.3 z-axis)", fontsize=9)
    ax2.set_xticks([]); ax2.set_yticks([]); ax2.set_zticks([])
    plot_index += 1

# Case 2: acceleration along x-axis

for bx in beta_values:
    beta_dot=np.array([0.9, 0, 0])
    beta=np.array([bx + beta_dot[0]*t, 0, 0]) # Assuming initial velocity in x direction 
    X, Y, Z, Ex, Ey, Ez, Bx, By, Bz = field_grid(beta, beta_dot, R_far, N)

    ax1= fig.add_subplot(3, 4, plot_index, projection='3d')
    ax1.quiver(X, Y, Z, Ex, Ey, Ez, color='blue', length=0.15)
    ax1.set_title(f"E Field (βx={bx}, β̇=0.9 x-axis)", fontsize=9)
    ax1.set_xticks([]); ax1.set_yticks([]); ax1.set_zticks([])
    plot_index+= 1

    ax2= fig.add_subplot(3, 4, plot_index, projection='3d')
    ax2.quiver(X, Y, Z, Bx, By, Bz, color='red', length=0.15)
    ax2.set_title(f"B Field (βx={bx}, β̇=0.9 x-axis)", fontsize=9)
    ax2.set_xticks([]); ax2.set_yticks([]); ax2.set_zticks([])
    plot_index+= 1

plt.suptitle("Electric and Magnetic Fields for Different β and β̇ (Far Field, c=1)", fontsize=14)
plt.tight_layout()
plt.show()


# In[3]:


# Question 3) 

import numpy as np
import matplotlib.pyplot as plt


a = [0.3,0.9]   # acceleration [perpendicular, parllel]
betas = [0.1, 0.9, 0.999]  # beta along x-axis 
phi = 0                 # plane of velocity and acceleration (for plotting)

theta = np.linspace(0, 2*np.pi , 2000)

# When acceleration is perpendicular to velocity

def dP_perpendicular(theta, beta, phi=0):
    theta_prime= np.arccos(np.sin(theta))   # angle between velocity and n_cap 
    gamma = 1 / np.sqrt(1 - beta**2)
    numerator = a[0]**2 * (1 - (np.sin(theta_prime)**2 * np.cos(phi)**2) /
                        (gamma**2 * (1 - beta*np.cos(theta_prime))**2))
    denominator = (1 - beta * np.cos(theta_prime))**4
    return numerator / denominator


plt.figure(figsize=(8, 6))

for beta in betas:
    I1 = dP_perpendicular(theta, beta, phi)
    I1 = np.maximum(I1, 0)
    I1 /= np.max(I1)
    x1 = I1 * np.sin(theta)   
    z1 = I1 * np.cos(theta)   
    plt.plot(x1,z1, label=fr"$\beta = {beta}$")

plt.xlabel("x (direction of velocity)")
plt.ylabel("z (direction of acceleration )")
plt.title("Angular distribution of power in x–z plane for perpendicular acceleration (a=0.3 along z axis )")
plt.axis("equal")
plt.legend()
plt.grid(True)
plt.show()
    
    
    
# when acceleration is parallel to velocity 

def dP_parallel(theta, beta, phi=0):
    theta_prime= np.arccos(np.sin(theta))  # angle between velcocity and n_cap
    gamma = 1 / np.sqrt(1 - beta**2)
    numerator = a[1]**2*np.sin(theta_prime)**2
    denominator = (1 - beta * np.cos(theta_prime ))**6
    return numerator / denominator


plt.figure(figsize=(8, 6))

for beta in betas:   
    I2 = dP_parallel(theta, beta, phi)
    I2 = np.maximum(I2, 0)
    I2 /= np.max(I2)
    x2 = I2 * np.sin(theta)  
    z2 = I2 * np.cos(theta)   
    plt.plot(x2, z2, label=fr"$\beta = {beta}$")



plt.xlabel("x (direction of velocity and acceleration )")
plt.ylabel("z axis ")
plt.title("Angular distribution of power in x–z plane for parallel acceleration (a=0.9 along x axis )")
plt.axis("equal")
plt.legend()
plt.grid(True)
plt.show()


# In[1]:


# Question 5

import numpy as np
import matplotlib.pyplot as plt 

e=4.803e-10  # (statcoulombs) charge of electron in gaussian unit 
c=3e10     # (cm/s) speed of light 

# defining radiation reaction force (in gaussian unit )

def f(t):
    return (2/3)*(e**2/c**3)*np.exp(t/100)*(0.6*np.cos(30*t)-899.99*np.sin(30*t))

tvalue=np.arange(0,1000,2.5)  # range of time 

force=[]   # to store the value of reaction force 

for t in tvalue:
    force.append(f(t))
    
# Plotting 

plt.plot(tvalue,force)
plt.xlabel("time(sec)")
plt.ylabel("Radiation reaction force (Gaussian unit)")
plt.title("Radiation reaction force vs time ")


# In[3]:


# Question 6)

import numpy as np
import matplotlib.pyplot as plt
import scipy.constants as sc

# Physical constants
h = sc.h      # Planck constant (J·s)
kB = sc.k     # Boltzmann constant (J/K)



def P_nu(T, nu):       # Defining  power per unit frequency (ignore constants)
    y = h * nu / (kB * T)
    return (T**-0.5) * np.exp(-y) * (1.1*(1 + y) + 0.3*y**2)

# Frequency range

nu = np.logspace(9, 19, 800)   # 10^9 Hz to 10^19 Hz

temps = [300, 1e6]


plt.figure(figsize=(9,6))
for T in temps:
    P = P_nu(T, nu)
    plt.loglog(nu, P / np.max(P), label=f"T = {T:.0e} K (normalized)")

plt.xlabel("Frequency ν (Hz)")
plt.ylabel("Normalized Power per Frequency (arb. units)")
plt.title(" Power Spectrum")
plt.legend()
plt.grid(which='both', ls=':', alpha=0.5)
plt.show()


# In[ ]:




