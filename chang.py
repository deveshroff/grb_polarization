import numpy as np
import matplotlib.pyplot as plt
import scipy
Gamma = 334 #200 
B = np.sqrt(1 - 1/Gamma**2)
mec2 = 0.51099895 #MeV

def epsilon(gamma, theta_dt):
	return (gamma**2)*np.sqrt(1 - gamma**(-2))*np.exp(-gamma/theta_dt)/(theta_dt*scipy.special.kn(2,1/theta_dt))

def N(gamma, case, E):
	if case == "NT":
		return gamma**(-3)
	else:
		mec2_keV = 511.0
		theta_dt = E / mec2_keV
		delta = 1.8
		gamma_min = 1 + 3*theta_dt 
		eps = epsilon(gamma_min, theta_dt)
		t1 = (gamma**2)*np.sqrt(1 - gamma**(-2))*np.exp(-gamma/theta_dt)/(theta_dt*scipy.special.kn(2,1/theta_dt))
		t2 = eps*((gamma/theta_dt)**(-delta))*np.heaviside(gamma/gamma_min - 1,1)
		return t1 + t2

#Electron at rest
'''X_o = np.pi/2
def theta(theta_bar):
	cos_theta = (np.cos(theta_bar) - B)/(1 - B*np.cos(theta_bar))
	return np.arccos(cos_theta)

def e1_by_e0(theta_bar, eps_1_bar):

	return 1 - Gamma*eps_1_bar*(1 + B)*(1 - np.cos(theta_bar))/(mec2)

def eps_3_f(pi_o, theta_bar, eps_1_bar):
	num = np.sin(theta(theta_bar))**2 + pi_o*np.cos(2*X_o)*(1 + np.cos(theta(theta_bar))**2)
	den = e1_by_e0(theta_bar, eps_1_bar) + 1/e1_by_e0(theta_bar, eps_1_bar) - (1 - pi_o*np.cos(2*X_o))*np.sin(theta(theta_bar))**2 
	return num/den

theta_bar = np.linspace(0, 10, 100)/Gamma
eps_1_bar = np.logspace(-2, 2, 100)
fig,ax = plt.subplots(2,2, figsize = (10,10))
fig.suptitle("Electron at rest")
ax[0,0].grid()
ax[0,1].grid()
ax[1,0].grid()
ax[1,1].grid()
pi_1 = -eps_3_f(0.75, theta_bar, 1)
pi_2 = -eps_3_f(0, theta_bar, 1)
ax[0,0].plot(theta_bar*Gamma, pi_1, label = "$\\Pi_o = 0.75, \\bar{\\epsilon_1} = 1$")
ax[0,0].legend()
ax[1,0].plot(theta_bar*Gamma, pi_2, label = "$\\Pi_o = 0, \\bar{\\epsilon_1} = 1$")
ax[1,0].legend()
ax[0,0].set_ylabel("$\\Pi$")
ax[0,0].set_xlabel("$\\bar{\\theta}\\Gamma$")
ax[1,0].set_xlabel("$\\bar{\\theta}\\Gamma$")
ax[1,0].set_ylabel("$\\Pi$")
pi_3 = -eps_3_f(0.75, 1/Gamma, eps_1_bar)
pi_4 = -eps_3_f(0, 1/Gamma, eps_1_bar)
ax[0,1].plot(eps_1_bar, pi_3, label = "$\\Pi_o = 0.75, \\bar{\\theta}\\Gamma = 1$")
ax[0,1].legend()
ax[1,1].plot(eps_1_bar, pi_4, label = "$\\Pi_o = 0, \\bar{\\theta}\\Gamma = 1$")
ax[1,1].legend()
ax[0,1].set_xscale("log")
ax[1,1].set_xscale("log")
ax[0,1].set_ylabel("$\\Pi$")
ax[1,1].set_ylabel("$\\Pi$")
ax[0,1].set_xlabel("$\\bar{\\epsilon_1}$")
ax[1,1].set_xlabel("$\\bar{\\epsilon_1}$")
ax[0,0].set_ylim(-1,1)
ax[1,0].set_ylim(-1,0.2)
ax[0,1].set_ylim(-1,1)
ax[1,1].set_ylim(-1,0.2)
plt.tight_layout()
plt.savefig("plots/chang_fig_2.png")
'''

#Thompson limit
def theta(theta_bar):
	cos_theta = (np.cos(theta_bar) - B)/(1 - B*np.cos(theta_bar))
	return np.arccos(cos_theta)

def theta_1(theta_bar, theta_2, phi_2):
	theta_ = theta(theta_bar)
	cos_theta_1 = np.cos(theta_)*np.cos(theta_2) + np.sin(theta_)*np.sin(theta_2)*np.sin(phi_2)
	return np.arccos(cos_theta_1)

def e1_by_e0(theta_bar, theta_2, phi_2, gamma):
	beta = np.sqrt(1 - 1/gamma**2)
	return (1 - beta*np.cos(theta_2))/(1 - beta*np.cos(theta_1(theta_bar, theta_2, phi_2)))

def F_0(theta_bar, theta_2, phi_2, gamma):
	theta_ = theta(theta_bar)
	return e1_by_e0(theta_bar, theta_2, phi_2, gamma) + 1/e1_by_e0(theta_bar, theta_2, phi_2, gamma) - np.sin(theta_)**2

def F_11(theta_bar, theta_2, phi_2, gamma):
	beta = np.sqrt(1 - 1/gamma**2)
	theta_ = theta(theta_bar)
	t1 = 4/(gamma**2 * (1 - beta*np.cos(theta_2))**2)
	t2 = 1 -(beta*np.sin(theta_2)*np.sin(phi_2)*np.tan(theta_/2))/(1 - beta*np.cos(theta_2))
	return 0.5*t1*t2

def F_0_avg(theta_bar, case, E):

	gamma_vals = np.linspace(1, 10, 100)
	theta_2_vals = np.linspace(0, np.pi, 100)
	phi_2_vals = np.linspace(0, 2*np.pi, 100)

	GAMMA, THETA_2, PHI_2 = np.meshgrid(gamma_vals, theta_2_vals, phi_2_vals, indexing = "ij")
	f_0 = []
	for theta_b in theta_bar:
		integrand = N(GAMMA, case, E) * np.sin(THETA_2) * e1_by_e0(theta_b, THETA_2, PHI_2, GAMMA)**2 * F_0(theta_b, THETA_2, PHI_2, GAMMA)

		step1 = np.trapz(integrand, phi_2_vals, axis=2)
		step2 = np.trapz(step1, theta_2_vals, axis=1)
		avg = np.trapz(step2, gamma_vals, axis=0)
		f_0.append(avg)

	return np.array(f_0)

def F_11_avg(theta_bar, case, E):

	gamma_vals = np.linspace(1, 10, 100)
	theta_2_vals = np.linspace(0, np.pi, 100)
	phi_2_vals = np.linspace(0, 2*np.pi, 100)
	
	GAMMA, THETA_2, PHI_2 = np.meshgrid(gamma_vals, theta_2_vals, phi_2_vals, indexing = "ij")
	f_11 = []
	for theta_b in theta_bar:
		integrand = N(GAMMA, case, E) * np.sin(THETA_2) * e1_by_e0(theta_b, THETA_2, PHI_2, GAMMA)**2 * F_11(theta_b, THETA_2, PHI_2, GAMMA)

		step1 = np.trapz(integrand, phi_2_vals, axis=2)
		step2 = np.trapz(step1, theta_2_vals, axis=1)
		avg = np.trapz(step2, gamma_vals, axis=0)
		f_11.append(avg)

	return np.array(f_11)	

fig, ax = plt.subplots(figsize = (10,10))
theta_bar = np.linspace(0, 1, 50)/Gamma
pi_o_vals = [0, 0.25, 0.50, 0.75, 1.0]
multiply_term_1 = F_11_avg(theta_bar, "NT", 0)/F_0_avg(theta_bar, "NT", 0)
multiply_term_2 = F_11_avg(theta_bar, "NT+T", 20)/F_0_avg(theta_bar, "NT+T", 20)
multiply_term_3 = F_11_avg(theta_bar, "NT+T", 140)/F_0_avg(theta_bar, "NT+T", 140)
multiply_term_4 = F_11_avg(theta_bar, "NT+T", 300)/F_0_avg(theta_bar, "NT+T", 300)
pi_o = 0.75
pi_1 = pi_o*multiply_term_1
pi_2 = pi_o*multiply_term_2
pi_3 = pi_o*multiply_term_3
pi_4 = pi_o*multiply_term_4
ax.plot(theta_bar*Gamma, pi_1, label = f"$, NT$", color = "k", ls = "--")
ax.plot(theta_bar*Gamma, pi_2, label = f"$NT+T, E = 20 keV$")
ax.plot(theta_bar*Gamma, pi_3, label = f"$NT+T, E = 140 keV$")
ax.plot(theta_bar*Gamma, pi_4, label = f"$NT+T, E = 300 keV$")
ax.legend()
plt.title(f"Thompson Limit, $\\Pi_o = {pi_o}$")
plt.ylabel("$\\Pi$")
plt.xlabel("$\\bar{\\theta}\\Gamma$")
plt.grid()
plt.ylim(0,1)
plt.xlim(0,1)
plt.tight_layout()
plt.savefig("plots/chang_bordoloi_3.png")


#Head-on collision
X_o = 0
def theta(theta_bar):
	cos_theta = (np.cos(theta_bar) - B)/(1 - B*np.cos(theta_bar))
	return np.arccos(cos_theta)

def e0_by_e1(theta_bar, eps_1_bar, gamma):
	beta = np.sqrt(1 - 1/gamma**2)
	theta_ = theta(theta_bar)
	num = 1 + beta*np.cos(theta_)
	den = (1 + beta) - (1 + B)*(1 - np.cos(theta_bar))*(Gamma*eps_1_bar)/(gamma*mec2)
	return num/den

def gamma_range(theta_b, eps_1):
	K2 = Gamma*eps_1*(theta_b**2)/mec2
	if K2 < 1:
		return 1, 10
	elif K2 >= 1 and (1 + K2**2)/(2*K2) < 10:
		return (1 + K2**2)/(2*K2), 10
	else:
		return None
def F_0(theta_bar, eps_1_bar, gamma):
	theta_ = theta(theta_bar)
	return e0_by_e1(theta_bar, eps_1_bar, gamma) + 1/e0_by_e1(theta_bar, eps_1_bar, gamma) - np.sin(theta_)**2

def F_3(theta_bar, eps_1_bar, gamma):
	theta_ = theta(theta_bar)
	beta = np.sqrt(1 - 1/gamma**2)
	A = -(1 - beta)*(np.sin(theta_/2)**2)/(1 + beta*np.cos(theta_))
	sig = 4*(1 - beta)/(1 + beta)
	return -(A**2 + A)*sig

def F_33(theta_bar, eps_1_bar, gamma):
	theta_ = theta(theta_bar)
	beta = np.sqrt(1 - 1/gamma**2)
	A = -(1 - beta)*(np.sin(theta_/2)**2)/(1 + beta*np.cos(theta_))
	sig = 4*(1 - beta)/(1 + beta)
	return (A**2 + A + 0.5)*sig

def F_0_avg(theta_bar, eps_1_bar, case, E):
	
	f_0 = []
	if np.ndim(theta_bar) > 0:
		for theta_b in theta_bar:
			bounds = gamma_range(theta_b, eps_1_bar)
			if bounds is None:
				f_0.append(np.nan)
				continue
			gamma_vals = np.linspace(bounds[0], bounds[1], 100)
			integrand = N(gamma_vals, case, E) * (1/e0_by_e1(theta_b, eps_1_bar, gamma_vals)**2) * F_0(theta_b, eps_1_bar, gamma_vals)
			avg = np.trapz(integrand, gamma_vals)
			f_0.append(avg)
	else:
		for eps_1 in eps_1_bar:
			bounds = gamma_range(theta_bar, eps_1)
			if bounds is None:
				f_0.append(np.nan)
				continue
			gamma_vals = np.linspace(bounds[0], bounds[1], 100)
			integrand = N(gamma_vals, case, E) * (1/e0_by_e1(theta_bar, eps_1, gamma_vals)**2) * F_0(theta_bar, eps_1, gamma_vals)
			avg = np.trapz(integrand, gamma_vals)
			f_0.append(avg)

	return np.array(f_0)

def F_3_avg(theta_bar, eps_1_bar, case, E):
	
	f_3 = []
	if np.ndim(theta_bar) > 0:
		for theta_b in theta_bar:
			bounds = gamma_range(theta_b, eps_1_bar)
			if bounds is None:
				f_3.append(np.nan)
				continue
			gamma_vals = np.linspace(bounds[0], bounds[1], 100)
			integrand = N(gamma_vals, case, E) * (1/e0_by_e1(theta_b, eps_1_bar, gamma_vals)**2) * F_3(theta_b, eps_1_bar, gamma_vals)
			avg = np.trapz(integrand, gamma_vals)
			f_3.append(avg)
	else:
		for eps_1 in eps_1_bar:
			bounds = gamma_range(theta_bar, eps_1)
			if bounds is None:
				f_3.append(np.nan)
				continue
			gamma_vals = np.linspace(bounds[0], bounds[1], 100)
			integrand = N(gamma_vals, case, E) * (1/e0_by_e1(theta_bar, eps_1, gamma_vals)**2) * F_3(theta_bar, eps_1, gamma_vals)
			avg = np.trapz(integrand, gamma_vals)
			f_3.append(avg)

	return np.array(f_3)

def F_33_avg(theta_bar, eps_1_bar, case, E):

	f_33 = []
	if np.ndim(theta_bar) > 0:
		for theta_b in theta_bar:
			bounds = gamma_range(theta_b, eps_1_bar)
			if bounds is None:
				f_33.append(np.nan)
				continue
			gamma_vals = np.linspace(bounds[0], bounds[1], 100)
			integrand = N(gamma_vals, case, E) * (1/e0_by_e1(theta_b, eps_1_bar, gamma_vals)**2) * F_33(theta_b, eps_1_bar, gamma_vals)
			avg = np.trapz(integrand, gamma_vals)
			f_33.append(avg)
	else:
		for eps_1 in eps_1_bar:
			bounds = gamma_range(theta_bar, eps_1)
			if bounds is None:
				f_33.append(np.nan)
				continue
			gamma_vals = np.linspace(bounds[0], bounds[1], 100)
			integrand = N(gamma_vals, case, E) * (1/e0_by_e1(theta_bar, eps_1, gamma_vals)**2) * F_33(theta_bar, eps_1, gamma_vals)
			avg = np.trapz(integrand, gamma_vals)
			f_33.append(avg)

	return np.array(f_33)

def head_pi(pi_o, theta_bar, eps_1_bar, case, E):
	eps_3 = pi_o*np.cos(2*X_o)
	f_0 = F_0_avg(theta_bar, eps_1_bar, case, E)
	f_3 = F_3_avg(theta_bar, eps_1_bar, case, E)
	f_33 = F_33_avg(theta_bar, eps_1_bar, case, E)
	return np.abs(f_3 + eps_3*f_33)/(f_0 + eps_3*f_3)

theta_bar = np.linspace(0, 4, 100)/Gamma
eps_1_bar = np.logspace(-1, 2, 100)
fig,ax = plt.subplots(2,2, figsize = (10,10))
fig.suptitle("Head-on collision")
ax[0,0].set_title("$\\Pi_o = 0.75, \\bar{\\epsilon_1} = 100 MeV$")
ax[0,0].grid()
ax[0,1].grid()
ax[0,1].set_title("$\\Pi_o = 0.75, \\bar{\\theta}\\Gamma = 2$")
ax[1,0].grid()
ax[1,0].set_title("$\\Pi_o = 0, \\bar{\\epsilon_1} = 100 MeV$")
ax[1,1].grid()
ax[1,1].set_title("$\\Pi_o = 0, \\bar{\\theta}\\Gamma = 2$")
pi_1_nt = head_pi(0.75, theta_bar, 100, "NT", 0)
pi_1_1_ntt = head_pi(0.75, theta_bar, 100, "NT+T", 20)
pi_1_2_ntt = head_pi(0.75, theta_bar, 100, "NT+T", 140)
pi_1_3_ntt = head_pi(0.75, theta_bar, 100, "NT+T", 300)
ax[0,0].plot(theta_bar*Gamma, pi_1_nt, label = "NT", color = "k", ls = "--")
ax[0,0].plot(theta_bar*Gamma, pi_1_1_ntt, label = "NT+T, E = 20 keV")
ax[0,0].plot(theta_bar*Gamma, pi_1_2_ntt, label = "NT+T, E = 140 keV")
ax[0,0].plot(theta_bar*Gamma, pi_1_3_ntt, label = "NT+T, E = 300 keV")
pi_2_nt = head_pi(0, theta_bar, 100, "NT", 0)
pi_2_1_ntt = head_pi(0, theta_bar, 100, "NT+T", 20)
pi_2_2_ntt = head_pi(0, theta_bar, 100, "NT+T", 140)
pi_2_3_ntt = head_pi(0, theta_bar, 100, "NT+T", 300)
ax[1,0].plot(theta_bar*Gamma, pi_2_nt, label = "NT", color = "k", ls = "--")
ax[1,0].plot(theta_bar*Gamma, pi_2_1_ntt, label = "NT+T, E = 20 keV")
ax[1,0].plot(theta_bar*Gamma, pi_2_2_ntt, label = "NT+T, E = 140 keV")
ax[1,0].plot(theta_bar*Gamma, pi_2_3_ntt, label = "NT+T, E = 300 keV")
ax[0,0].legend()
ax[1,0].legend()
ax[0,0].set_ylabel("$\\Pi$")
ax[0,0].set_xlabel("$\\bar{\\theta}\\Gamma$")
ax[1,0].set_xlabel("$\\bar{\\theta}\\Gamma$")
ax[1,0].set_ylabel("$\\Pi$")
pi_3_nt = head_pi(0.75, 2/Gamma, eps_1_bar, "NT", 0)
pi_3_1_ntt = head_pi(0.75, 2/Gamma, eps_1_bar, "NT+T", 20)
pi_3_2_ntt = head_pi(0.75, 2/Gamma, eps_1_bar, "NT+T", 140)
pi_3_3_ntt = head_pi(0.75, 2/Gamma, eps_1_bar, "NT+T", 300)
ax[0,1].plot(eps_1_bar, pi_3_nt, label = "NT", color = "k", ls = "--")
ax[0,1].plot(eps_1_bar, pi_3_1_ntt, label = "NT+T, E = 20 keV")
ax[0,1].plot(eps_1_bar, pi_3_2_ntt, label = "NT+T, E = 140 keV")
ax[0,1].plot(eps_1_bar, pi_3_3_ntt, label = "NT+T, E = 300 keV")
pi_4_nt = head_pi(0, 2/Gamma, eps_1_bar, "NT", 0)
pi_4_1_ntt = head_pi(0, 2/Gamma, eps_1_bar, "NT+T", 20)
pi_4_2_ntt = head_pi(0, 2/Gamma, eps_1_bar, "NT+T", 140)
pi_4_3_ntt = head_pi(0, 2/Gamma, eps_1_bar, "NT+T", 300)
ax[1,1].plot(eps_1_bar, pi_4_nt, label = "NT", color = "k", ls = "--")
ax[1,1].plot(eps_1_bar, pi_4_1_ntt, label = "NT+T, E = 20 keV")
ax[1,1].plot(eps_1_bar, pi_4_2_ntt, label = "NT+T, E = 140 keV")
ax[1,1].plot(eps_1_bar, pi_4_3_ntt, label = "NT+T, E = 300 keV")
ax[0,1].legend()
ax[1,1].legend()
ax[0,1].set_xscale("log")
ax[1,1].set_xscale("log")
ax[0,1].set_ylabel("$\\Pi$")
ax[1,1].set_ylabel("$\\Pi$")
ax[0,1].set_xlabel("$\\bar{\\epsilon_1}$")
ax[1,1].set_xlabel("$\\bar{\\epsilon_1}$")
#ax[0,0].set_ylim(0,0.3)
#ax[1,0].set_ylim(0,0.12)
#ax[0,1].set_ylim(0,0.25)
#ax[1,1].set_ylim(0,0.1)
plt.tight_layout()
plt.savefig("plots/chang_bordoloi_4.png")

#Monochromatic electrons
X_o = 0
def theta(theta_bar):
	cos_theta = (np.cos(theta_bar) - B)/(1 - B*np.cos(theta_bar))
	return np.arccos(cos_theta)

def theta_1(theta_bar, theta_2, phi_2):
	theta_ = theta(theta_bar)
	cos_theta_1 = np.cos(theta_)*np.cos(theta_2) + np.sin(theta_)*np.sin(theta_2)*np.sin(phi_2)
	return np.arccos(cos_theta_1)

def e0_by_e1(theta_bar, eps_1_bar, gamma, theta_2, phi_2):
	beta = np.sqrt(1 - 1/gamma**2)
	theta_ = theta(theta_bar)
	theta_1_ = theta_1(theta_bar, theta_2, phi_2)
	num = 1 - beta*np.cos(theta_1_)
	den = (1 - beta*np.cos(theta_2)) - (1 + B)*(1 - np.cos(theta_bar))*(Gamma*eps_1_bar)/(gamma*mec2)
	return num/den

def theta_2_range(theta_b, eps_1, gamma):
	beta = np.sqrt(1 - 1/gamma**2)
	K1 = (1 - Gamma*eps_1*(theta_b**2)/(gamma*mec2))/beta
	if K1 > 1:
		return 0, np.pi
	elif K1 > -1 and K1 <= 1:
		return np.arccos(K1), np.pi
	else:
		return None

def F_0(theta_bar, eps_1_bar, gamma, theta_2, phi_2):
	theta_ = theta(theta_bar)
	return e0_by_e1(theta_bar, eps_1_bar, gamma, theta_2, phi_2) + 1/e0_by_e1(theta_bar, eps_1_bar, gamma, theta_2, phi_2) - np.sin(theta_)**2

def F_3(theta_bar, eps_1_bar, gamma, theta_2, phi_2):
	theta_ = theta(theta_bar)
	theta_1_ = theta_1(theta_bar, theta_2, phi_2)
	beta = np.sqrt(1 - 1/gamma**2)
	eps_1 = eps_1_bar / (Gamma * (1 + B * np.cos(theta_)))
	eps_0 = e0_by_e1(theta_bar, eps_1_bar, gamma, theta_2, phi_2)*eps_1
	x = 2*gamma*eps_0*(1 - beta*np.cos(theta_2))/mec2
	y = 2*gamma*eps_1*(1 - beta*np.cos(theta_1_))/mec2
	A = 1/x - 1/y
	t1 = 4/(gamma**2 * (1 - beta*np.cos(theta_2))**2)
	t2 = 1 - (beta*np.sin(theta_2)*np.sin(phi_2)*np.tan(theta_/2))/(1 - beta*np.cos(theta_2))
	sig = t1*t2
	return -(A**2 + A)*sig

def F_33(theta_bar, eps_1_bar, gamma, theta_2, phi_2):
	theta_ = theta(theta_bar)
	theta_1_ = theta_1(theta_bar, theta_2, phi_2)
	beta = np.sqrt(1 - 1/gamma**2)
	eps_1 = eps_1_bar / (Gamma * (1 + B * np.cos(theta_)))
	eps_0 = e0_by_e1(theta_bar, eps_1_bar, gamma, theta_2, phi_2)*eps_1
	x = 2*gamma*eps_0*(1 - beta*np.cos(theta_2))/mec2
	y = 2*gamma*eps_1*(1 - beta*np.cos(theta_1_))/mec2
	A = 1/x - 1/y
	t1 = 4/(gamma**2 * (1 - beta*np.cos(theta_2))**2)
	t2 = 1 - (beta*np.sin(theta_2)*np.sin(phi_2)*np.tan(theta_/2))/(1 - beta*np.cos(theta_2))
	sig = t1*t2
	return (A**2 + A + 0.5)*sig

def F_0_avg(theta_b, eps_1_bar, gamma, case, E):
	phi_2_vals = np.linspace(0, 2*np.pi, 100)
	f_0 = []
	for eps_1 in eps_1_bar:	
		bounds = theta_2_range(theta_b, eps_1, gamma)
		if bounds is None:
				f_0.append(np.nan)
				continue
		theta_2_vals = np.linspace(bounds[0], bounds[1], 100)
		THETA_2, PHI_2 = np.meshgrid(theta_2_vals, phi_2_vals, indexing = "ij")
		integrand = N(gamma, case, E) * np.sin(THETA_2)*(1/e0_by_e1(theta_b, eps_1, gamma, THETA_2, PHI_2)**2) * F_0(theta_b, eps_1, gamma, THETA_2, PHI_2)
		step = np.trapz(integrand, phi_2_vals, axis = 1)
		avg = np.trapz(step, theta_2_vals, axis = 0)
		f_0.append(avg)

	return np.array(f_0)

def F_3_avg(theta_b, eps_1_bar, gamma, case, E):
	phi_2_vals = np.linspace(0, 2*np.pi, 100)
	f_3 = []
	for eps_1 in eps_1_bar:	
		bounds = theta_2_range(theta_b, eps_1, gamma)
		if bounds is None:
				f_3.append(np.nan)
				continue
		theta_2_vals = np.linspace(bounds[0], bounds[1], 100)
		THETA_2, PHI_2 = np.meshgrid(theta_2_vals, phi_2_vals, indexing = "ij")
		integrand = N(gamma, case, E) * np.sin(THETA_2)*(1/e0_by_e1(theta_b, eps_1, gamma, THETA_2, PHI_2)**2) * F_3(theta_b, eps_1, gamma, THETA_2, PHI_2)
		step = np.trapz(integrand, phi_2_vals, axis = 1)
		avg = np.trapz(step, theta_2_vals, axis = 0)
		f_3.append(avg)

	return np.array(f_3)

def F_33_avg(theta_b, eps_1_bar, gamma, case, E):
	phi_2_vals = np.linspace(0, 2*np.pi, 100)
	f_33 = []
	for eps_1 in eps_1_bar:	
		bounds = theta_2_range(theta_b, eps_1, gamma)
		if bounds is None:
				f_33.append(np.nan)
				continue
		theta_2_vals = np.linspace(bounds[0], bounds[1], 100)
		THETA_2, PHI_2 = np.meshgrid(theta_2_vals, phi_2_vals, indexing = "ij")
		integrand = N(gamma, case, E) * np.sin(THETA_2)*(1/e0_by_e1(theta_b, eps_1, gamma, THETA_2, PHI_2)**2) * F_33(theta_b, eps_1, gamma, THETA_2, PHI_2)
		step = np.trapz(integrand, phi_2_vals, axis = 1)
		avg = np.trapz(step, theta_2_vals, axis = 0)
		f_33.append(avg)

	return np.array(f_33)

def head_pi(pi_o, theta_bar, eps_1_bar, gamma, case, E):
	eps_3 = pi_o*np.cos(2*X_o)
	f_0 = F_0_avg(theta_bar, eps_1_bar, gamma, case, E)
	f_3 = F_3_avg(theta_bar, eps_1_bar, gamma, case, E)
	f_33 = F_33_avg(theta_bar, eps_1_bar, gamma, case, E)
	return np.abs(f_3 + eps_3*f_33)/(f_0 + eps_3*f_3)


eps_1_bar = np.logspace(-2, 3, 100)
fig,ax = plt.subplots(2,2, figsize = (10,10))
fig.suptitle("Monochromatic electrons")
ax[0,0].set_title("$\\Pi_o = 0.75, \\bar{\\theta}\\Gamma = 1$")
ax[0,0].grid()
ax[0,1].set_title("$\\Pi_o = 0.75, \\bar{\\theta}\\Gamma = 0.5$")
ax[0,1].grid()
ax[1,0].set_title("$\\Pi_o = 0, \\bar{\\theta}\\Gamma = 1$")
ax[1,0].grid()
ax[1,1].set_title("$\\Pi_o = 0, \\bar{\\theta}\\Gamma = 0.5$")
ax[1,1].grid()
pi_1_nt = head_pi(0.75, 1/Gamma, eps_1_bar, 2, "NT", 0)
pi_1_1_ntt = head_pi(0.75, 1/Gamma, eps_1_bar, 2, "NT+T", 20)
pi_1_2_ntt = head_pi(0.75, 1/Gamma, eps_1_bar, 2, "NT+T", 140)
pi_1_3_ntt = head_pi(0.75, 1/Gamma, eps_1_bar, 2, "NT+T", 300)
ax[0,0].plot(eps_1_bar, pi_1_nt, label = "NT", color = "k", ls = "--")
ax[0,0].plot(eps_1_bar, pi_1_1_ntt, label = "NT+T, E = 20 keV")
ax[0,0].plot(eps_1_bar, pi_1_2_ntt, label = "NT+T, E = 140 keV")
ax[0,0].plot(eps_1_bar, pi_1_3_ntt, label = "NT+T, E = 300 keV")
pi_2_nt = head_pi(0, 1/Gamma, eps_1_bar, 2, "NT", 0)
pi_2_1_ntt = head_pi(0, 1/Gamma, eps_1_bar, 2, "NT+T", 20)
pi_2_2_ntt = head_pi(0, 1/Gamma, eps_1_bar, 2, "NT+T", 140)
pi_2_3_ntt = head_pi(0, 1/Gamma, eps_1_bar, 2, "NT+T", 300)
ax[1,0].plot(eps_1_bar, pi_2_nt, label = "NT", color = "k", ls = "--")
ax[1,0].plot(eps_1_bar, pi_2_1_ntt, label = "NT+T, E = 20 keV")
ax[1,0].plot(eps_1_bar, pi_2_2_ntt, label = "NT+T, E = 140 keV")
ax[1,0].plot(eps_1_bar, pi_2_3_ntt, label = "NT+T, E = 300 keV")
ax[0,0].legend()
ax[1,0].legend()
ax[0,0].set_ylabel("$\\Pi$")
ax[0,0].set_xlabel("$\\bar{\\epsilon_1} MeV$")
ax[1,0].set_xlabel("$\\bar{\\epsilon_1} MeV$")
ax[1,0].set_ylabel("$\\Pi$")
pi_3_nt = head_pi(0.75, 0.5/Gamma, eps_1_bar, 2, "NT", 0)
pi_3_1_ntt = head_pi(0.75, 0.5/Gamma, eps_1_bar, 2, "NT+T", 20)
pi_3_2_ntt = head_pi(0.75, 0.5/Gamma, eps_1_bar, 2, "NT+T", 140)
pi_3_3_ntt = head_pi(0.75, 0.5/Gamma, eps_1_bar, 2, "NT+T", 300)
ax[0,1].plot(eps_1_bar, pi_3_nt, label = "NT", color = "k", ls = "--")
ax[0,1].plot(eps_1_bar, pi_3_1_ntt, label = "NT+T, E = 20 keV")
ax[0,1].plot(eps_1_bar, pi_3_2_ntt, label = "NT+T, E = 140 keV")
ax[0,1].plot(eps_1_bar, pi_3_3_ntt, label = "NT+T, E = 300 keV")
pi_4_nt = head_pi(0, 0.5/Gamma, eps_1_bar, 2, "NT", 0)
pi_4_1_ntt = head_pi(0, 0.5/Gamma, eps_1_bar, 2, "NT+T", 20)
pi_4_2_ntt = head_pi(0, 0.5/Gamma, eps_1_bar, 2, "NT+T", 140)
pi_4_3_ntt = head_pi(0, 0.5/Gamma, eps_1_bar, 2, "NT+T", 300)
ax[1,1].plot(eps_1_bar, pi_4_nt, label = "NT", color = "k", ls = "--")
ax[1,1].plot(eps_1_bar, pi_4_1_ntt, label = "NT+T, E = 20 keV")
ax[1,1].plot(eps_1_bar, pi_4_2_ntt, label = "NT+T, E = 140 keV")
ax[1,1].plot(eps_1_bar, pi_4_3_ntt, label = "NT+T, E = 300 keV")
ax[0,1].legend()
ax[1,1].legend()
ax[0,0].set_xscale("log")
ax[1,0].set_xscale("log")
ax[0,1].set_xscale("log")
ax[1,1].set_xscale("log")
ax[0,1].set_ylabel("$\\Pi$")
ax[1,1].set_ylabel("$\\Pi$")
ax[0,1].set_xlabel("$\\bar{\\epsilon_1} MeV$")
ax[1,1].set_xlabel("$\\bar{\\epsilon_1} MeV$")
ax[0,0].set_ylim(0,0.1)
ax[1,0].set_ylim(0,0.04)
ax[0,1].set_ylim(0,0.2)
ax[1,1].set_ylim(0,0.08)
plt.tight_layout()
plt.savefig("plots/chang_bordoloi_5.png")
