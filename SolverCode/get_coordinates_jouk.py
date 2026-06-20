import numpy as np
import matplotlib.pyplot as plt
from setup_jouk import initialise

N_r = 450
N_s = int(4*N_r /3)
r_max, s_max = 3.2, 3.29
shift_x = 0
A =  0.166250
shift_y = np.sqrt(A/(2-A))
k = np.sqrt(1-shift_y**2) - 5e-3
angle_of_attack = 0
Re = 10
res = initialise(N_r, N_s, Re, r_max, s_max, shift_x, shift_y,
                         k=k, angle_of_attack=angle_of_attack)

mapped_z = res[3]
inner_boundary = res[8]
profile = mapped_z[inner_boundary]

x = np.append(profile.real, profile.real[0])   # close the curve
y = np.append(profile.imag, profile.imag[0])
plt.plot(x, y)
plt.axis('equal')
plt.show()

np.savetxt('coordinates_jouk.txt', np.column_stack((x, y)))