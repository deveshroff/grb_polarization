import numpy as np 
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


def compute_pi(p, Gamma):
    beta = np.sqrt(1 - 1/Gamma**2)
    
    N_theta, N_phi = 1000, 1000
    theta = np.linspace(0, np.pi, N_theta)
    phi   = np.linspace(0, 2*np.pi, N_phi)
    dtheta = theta[1] - theta[0]
    dphi   = phi[1]   - phi[0]
    
    THETA, PHI = np.meshgrid(theta, phi, indexing='ij') 
    
    theta_obs_arr = np.linspace(0, 0.3, 50)
    pi_arr = []
    for theta_obs in theta_obs_arr:
        mu = np.cos(THETA)*np.cos(theta_obs) + np.sin(THETA)*np.sin(theta_obs)*np.cos(PHI)
        D = 1/(Gamma*(1 - beta*mu))
        #D = 1/(Gamma*(1 - beta))
        sin_x_prime = np.sqrt(1 - (np.sin(PHI)**2 * np.sin(theta_obs)**2)/(Gamma**2 * (1 - beta * mu)**2))
        num_1 = np.sin(PHI) * (beta * np.cos(THETA) - np.cos(theta_obs))
        num_2 = (1 - beta*mu) * np.cos(PHI) - beta * np.sin(THETA) * np.sin(theta_obs) * np.sin(PHI)**2
        den = np.sqrt((1 - beta*mu)**2 - np.sin(theta_obs)**2 * np.sin(PHI)**2 /Gamma**2)
        sin_x_tilde = num_1/den
        cos_x_tilde = num_2/den

        cos_2x_tilde =  cos_x_tilde**2 - sin_x_tilde**2
        sin_2x_tilde = 2 * cos_x_tilde * sin_x_tilde

        
        core = np.sin(THETA) * D**(2 + (p-1)/2) * np.abs(sin_x_prime)**((p+1)/2)
        I = np.sum(core * ((p+7/3)/(p+1))) * dtheta * dphi
        Q = np.sum(core * cos_2x_tilde) * dtheta * dphi
        pi_arr.append(Q/I)
    
    return np.array(pi_arr), theta_obs_arr

def asymptotic_polarization():
    
    N_sig, N_tau = 2000, 1000
    
    sig  = np.linspace(1e-4, 100, N_sig)
    tau  = np.linspace(0, 2*np.pi, N_tau)
    
    SIG, TAU = np.meshgrid(sig, tau, indexing='ij')
    
    
    brac_1 = (1 + SIG**2 * np.cos(2*TAU) - 2*SIG*np.cos(TAU))
    brac_2 = np.clip(1 + SIG**2 - 2*SIG*np.cos(TAU), 1e-10, np.inf)
    brac_3 = (1 + SIG)
    
    p_arr  = np.linspace(0, 4, 50)
    pi_arr = []
    
    for p in p_arr:
        num_integrand = brac_1 * brac_2**((p-3)/4) / brac_3**(2+p)
        den_integrand = brac_2**((p+1)/4) / brac_3**(2+p)
        
        num = np.trapz(np.trapz(num_integrand, tau, axis=1), sig)
        den = np.trapz(np.trapz(den_integrand, tau, axis=1), sig)
        
        pi_arr.append((p+1)/(p+7/3) * num/den)
    
    return np.array(pi_arr), p_arr

#lyutikov Fig 3
pi_1_10, theta_arr = compute_pi(1,10)
pi_1_50, theta_arr = compute_pi(1,50)
pi_1_100, theta_arr = compute_pi(1,100)
pi_3_10, theta_arr = compute_pi(3,10)
pi_3_50, theta_arr = compute_pi(3,50)
pi_3_100, theta_arr = compute_pi(3,100)


fig, ax = plt.subplots(figsize = (8,8))
plt.grid()
plt.yticks()
plt.xticks()
ax.tick_params(axis='both', which='both', direction='in', top=True, right=True, bottom=True, left=True)
ax.xaxis.set_major_locator(ticker.MultipleLocator(0.1))
ax.xaxis.set_minor_locator(ticker.MultipleLocator(0.02))
ax.yaxis.set_major_locator(ticker.MultipleLocator(0.1))
ax.yaxis.set_minor_locator(ticker.MultipleLocator(0.02))
ax.tick_params(which='major', length=6)
ax.tick_params(which='minor', length=3)
ax.plot(theta_arr, pi_1_10, label = "P = 1, $\\Gamma$ = 10")
ax.plot(theta_arr, pi_1_50, label = "P = 1, $\\Gamma$ = 50")
ax.plot(theta_arr, pi_1_100, label = "P = 1, $\\Gamma$ = 100")
ax.plot(theta_arr, pi_3_10, label = "P = 3, $\\Gamma$ = 10")
ax.plot(theta_arr, pi_3_50, label = "P = 3, $\\Gamma$ = 50")
ax.plot(theta_arr, pi_3_100, label = "P = 3, $\\Gamma$ = 100")
plt.xlabel("$\\theta_{obs}$")
plt.ylabel("$\\Pi$")
plt.legend()
plt.show()
fig.savefig("plots/lyutikov_fig_3.png", dpi = 300)

#lyutikov Fig 5
fig, ax = plt.subplots(figsize = (8,8))
plt.grid()
plt.yticks()
plt.xticks()
pi, p = asymptotic_polarization()
plt.plot(p, pi)
plt.ylim(0, 1)
plt.xlabel("p")
plt.ylabel("$\\Pi$")
fig.savefig("plots/lyutikov_fig_5.png", dpi = 300)
plt.show()
