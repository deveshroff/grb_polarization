import numpy as np
import matplotlib.pyplot as plt
from mpmath import gammainc

#functions
def band(E, alpha, beta, A, E_p):
    N_E = np.ones_like(E)
    E_o = E_p/(2 + alpha)
    mask_low = (E < (alpha - beta)*E_o)
    N_E[mask_low] = A * (E[mask_low]/100)**alpha * np.exp(-E[mask_low]/E_o)
    mask_high = (E >= (alpha - beta)*E_o)
    N_E[mask_high] = A * ((alpha - beta)*E_o/100)**(alpha - beta) * (E[mask_high]/100)**beta * np.exp(beta - alpha)
    
    return N_E

def bandpl(E, alpha, beta, A, E_p, tau):
    N_E = np.ones_like(E)
    E_o = E_p/(2 + alpha)
    mask_low = (E < (alpha - beta)*E_o)
    N_E[mask_low] = A * (E[mask_low]/100)**alpha * np.exp(-E[mask_low]/E_o)
    mask_high = (E >= (alpha - beta)*E_o)
    N_E[mask_high] = A * ((alpha - beta)*E_o/100)**(alpha - beta) * (E[mask_high]/100)**beta * np.exp(beta - alpha)
    N_E += A * (E/100)**tau
    return N_E
    
def sbpl(E, A, alpha, beta, E_b):
    N_E = np.ones_like(E)
    delta = 0.3
    m = (beta - alpha)/2
    b = (beta + alpha)/2
    q = np.log10(E/E_b)/delta
    q_piv = np.log10(100/E_b)/delta
    a = m*delta*np.log((np.exp(q) + np.exp(-q))/2)
    a_piv = m*delta*np.log((np.exp(q_piv) + np.exp(-q_piv))/2)
    
    N_E = A* (E/100)**b * 10**(a - a_piv) 
    
    return N_E #photon/s/cm^2/keV

def nuL_nu(E, N_E, D, z):
    nuF_nu = (E**2)*N_E*1.602e-9   #erg/s/cm^2 #keV --> ergs (1.602e-9)
    nuL_nu = 4*np.pi*(D**2)*nuF_nu/(1 + z) 
    return nuL_nu #erg/s

def boole(f,s, x_o,x_n, m):
    N = 4*m + 1
    x = np.linspace(x_o,x_n,N)
    h = x[1] - x[0]
    return (2*h*(7*(f(s, x[0]) + f(s, x[-1])) + 32*np.sum(f(s, x[1:-1:2])) + 12*np.sum(f(s, x[2:-1:4])) + 14*np.sum(f(s, x[4:-1:4])))/45)

def gamma(s,x):
    return x**(s-1) * np.exp(-x)

def inc_gamma(s,x):
    return boole(gamma, s, x, 10e100, 1000)

def f_syn_nsc(E, k, E_st):
    h = 6.626e-27
    v = E/h
    v_st = E_st/h
    G = np.array([gammainc(-(k+0.5),v_/v_st) for v_ in v])
    return (k + 0.5)* (v/v_st)**(k+0.5) * G 

def sync(E, e_b, e_st, L, k, E_st, e_kn, e_rad):
    h = 6.626e-27
    v = E/h
    v_st = E_st/h
    return (e_b/(e_b + e_kn*e_rad))*(e_st*L* (v/v_st)**-k)
    
def nuL_syn(E, e_b, e_kn, e_rad, e_st, L, r_f, r_i, k, R, t):
    h = 6.626e-27
    v = E/h
    v_max = v[-1]
    vL_syn = 2*(e_b/(e_b + e_kn*e_rad))*(e_st*L*(r_f**k - r_i**k)/k)*(v/v_max)**0.5 *(1 - (v/v_max)**1.5)*np.exp(-t)/(R**k)
    
    return vL_syn

#GRB090902B
E = np.logspace(0,5,100) #keV
alpha = 0.07
beta = -3.9
tau = -1.94
A = 0.0275 #photon/s/cm^2/keV 
E_p = 908 #keV
z = 1.822
D = 4.31e28 #cm
N_E = bandpl(E, alpha, beta, A, E_p, tau)
vL_v = nuL_nu(E, N_E, D, z)
e_b = 0.011
e_kn =  0.07
e_rad = 0.5
e_st = 0.015
L = 2.3e54
#r_i = 3 * 10e10
k = -0.25
R = 10e13
E_st = 140
vL_syn = sync(E, e_b, e_st, L, k, E_st, e_kn, e_rad)
f = f_syn_nsc(E, k, E_st)
vL_syn = vL_syn*f

fig,ax = plt.subplots(figsize = (10,6))
plt.grid()
ax.loglog(E, vL_v, color = "k", label = "Luminosity Spectrum (Band + PLAW)")
ax.loglog(E, vL_syn, color = "k", ls = "--", label="Synchrotron Spectrum")
plt.xlabel('Energy (keV)')
plt.ylabel(r'$\nu L_\nu$ (erg/s)')
plt.legend()
plt.ylim(10e48, 10e53)
plt.xlim(1,1e5)
fig.savefig("plots/spectrum_090902B.png", dpi = 300)
plt.show()
p_degree = (vL_syn/vL_v)*50
fig1,ax1 = plt.subplots(figsize = (10,6))
plt.grid()
ax1.plot(E, p_degree, color = "k")
plt.xlabel('Energy (keV)')
plt.ylabel('Polarization Degree $\\pi$ (%)')
ax1.set_xscale("log")
plt.ylim(0,30)
plt.xlim(1,1e5)
plt.show()
fig1.savefig("plots/pd_090902B.png", dpi = 300)