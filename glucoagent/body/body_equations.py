"""
Body model equations: UVA/Padova 2008 ODE + our modifiers.

State vector x has 15 numbers:
    0   q_sto1  solid food in stomach                       (mg)
    1   q_sto2  liquid/ground food in stomach               (mg)
    2   q_gut   glucose in the gut                          (mg)
    3   g_p     glucose in plasma (blood)                   (mg/kg)
    4   g_t     glucose in tissue (muscle, fat)             (mg/kg)
    5   i_p     insulin in plasma                           (pmol/kg)
    6   x_ins   insulin action on glucose use               (pmol/L)    above basal
    7   i_1     delayed insulin signal, step 1              (pmol/L)
    8   i_d     delayed insulin signal, step 2              (pmol/L)    turns down liver output
    9   i_l     insulin in liver                            (pmol/kg)
    10  i_sc1   insulin under the skin, depot 1             (pmol/kg)
    11  i_sc2   insulin under the skin, depot 2             (pmol/kg)
    12  g_s     glucose under the skin (what CGM senses)    (mg/kg)
    13  h_ex    exercise: fast heart-rate state             (bpm)       ours
    14  th_ex   exercise: slow after-effect state (0..1)                ours

"""

import numpy as np

from glucoagent.body.params import PARAM_NAMES

STATE_NAMES = ["q_sto1", "q_sto2", "q_gut", "g_p", "g_t", "i_p", "x_ins", "i_1", "i_d", "i_l", 
               "i_sc1", "i_sc2", "g_s", "h_ex", "th_ex"]

# Can be used instead of indices
Q_STO1, Q_STO2, Q_GUT, G_P, G_T, I_P, X_INS, I_1, I_D, I_L, I_SC1, I_SC2, G_S, H_EX, TH_EX = range(15)

# exercise params (our addition)
EX_PARAM_NAMES = ["beta_ex", "gamma_ex", "tau_h", "tau_th"]

ALL_PARAM_NAMES = PARAM_NAMES + EX_PARAM_NAMES

# modifier vector
MOD_SI, MOD_EGP, MOD_KABS, MOD_KMAX, MOD_HR = range(5)
NEUTRAL_MODS = np.array([1.0, 0.0, 1.0, 1.0, 0.0])


def compute_derivatives(x, cho_mg, ins, params, Dbar, mod):
    """How fast each of the 15 states is changing right now. Their first derivative.

    Args:
        x:      current state (15,)
        cho_mg: carbs intake in this minute (mg/min)
        ins:    insulin input (pmol/kg/min)
        params:      params (36,) in ALL_PARAM_NAMES order
        Dbar:   size of the current meal (mg). Used to shape the kgut tanh curve (0 for no meal)
        mod:    modifiers (5,) `[si, egp_add, kabs_m, kmax_m, hr_up]`

    Returns:
        dx:     (15,) derivative representing change per minute.
    """
    # Unpack parameters
    (BW, kabs, kmax, kmin, b, d, Vg, Vi, Vmx, Km0, k2, k1, p2u, m1, m2, m4, m30, ki,
     kp1, kp2, kp3, f, ke1, ke2, Fsnc, Vm0, kd, ksc, ka1, ka2, Ib, EGPb,
     beta_ex, gamma_ex, tau_h, tau_th) = params

    # Meal type modifiers
    si, egp_add, kabs_m, kmax_m, hr_up = mod
    kabs = kabs * kabs_m    # meal type: gut absorption speed
    kmax = kmax * kmax_m    # meal type: stomach emptying speed
    kmin = kmin * kmax_m

    # initialize the derivative vector
    dx = np.zeros(15)

    # Food travels from stomach -> gut -> Ra
    q_sto_total = x[0] + x[1]           # total quantity of food in stomach
    dx[0] = -kmax * x[0] + cho_mg

    # stomach empties slower in the middle of a meal
    if Dbar > 0: 
        aa = 5.0 / (2.0 * Dbar * (1.0 - b))
        cc = 5.0 / (2.0 * Dbar * d)
        kgut = kmin + (kmax - kmin) / 2.0 * (np.tanh(aa * (q_sto_total - b * Dbar)) - np.tanh(cc * (q_sto_total - d * Dbar)) + 2.0)
    else:
        kgut = kmax

    dx[1] = kmax * x[0] - kgut * x[1]
    dx[2] = kgut * x[1] - kabs * x[2]
    Ra = f * kabs * x[2] / BW           # glucose entering blood (mg/kg/min)

    # glucose in liver, kidneys, tissue use
    EGP = max(kp1 - kp2 * x[3] - kp3 * si * x[8] + egp_add * EGPb, 0.0) # Liver output
    E = ke1 * (x[3] - ke2) if x[3] > ke2 else 0.0   # Kidney
    dx[3] = (EGP + Ra - Fsnc - E - k1 * x[3] + k2 * x[4]) * (x[3] >= 0) # glucose change in Blood
    Vm0_eff = Vm0 * (1.0 + beta_ex * max(x[13], 0.0))   # exercise burns glucose
    Vmx_eff = Vmx * si * (1.0 + gamma_ex * x[14])   # insulin works better after exercise
    Uid = (Vm0_eff + Vmx_eff * x[6]) * x[4] / (Km0 + x[4]) # Tissue use
    dx[4] = (-Uid + k1 * x[3] - k2 * x[4]) * (x[4] >= 0) # glucose change in Tissue

    # insulin present under skin -> plasma <-> liver -> action
    dx[10] = (ins - (ka1 + kd) * x[10]) * (x[10] >= 0)
    dx[11] = (kd * x[10] - ka2 * x[11]) * (x[11] >= 0)
    dx[5] = (-(m2 + m4) * x[5] + m1 * x[9] + ka1 * x[10] + ka2 * x[11]) * (x[5] >= 0)
    dx[9] = (-(m1 + m30) * x[9] + m2 * x[5]) * (x[9] >= 0)
    I = x[5] / Vi    # plasma insulin (pmol/L)
    dx[6] = -p2u * x[6] + p2u * (I - Ib)
    dx[7] = -ki * (x[7] - I)
    dx[8] = -ki * (x[8] - x[7])

    # CGM site lags blood glucose
    dx[12] = (-ksc * x[12] + ksc * x[3]) * (x[12] >= 0)

    # exercise states
    dx[13] = -(x[13] - hr_up) / tau_h
    phi = hr_up / (1.0 + hr_up) if hr_up > 0 else 0.0
    dx[14] = -(phi + 1.0 / tau_th) * x[14] + phi
    
    return dx


def rk4_minute(x, cho_mg, ins, params, Dbar, mod):
    """Move the body forward by exactly 1 minute (following Runge Kutta 4th order forward move).

    Args:
        x:      current state (15,)
        cho_mg: carbs intake in this minute (mg/min)
        ins:    insulin input (pmol/kg/min)
        params:      params (36,) in ALL_PARAM_NAMES order
        Dbar:   size of the current meal (mg). Used to shape the kgut tanh curve (0 for no meal)
        mod:    modifiers (5,) `[si, egp_add, kabs_m, kmax_m, hr_up]`
    
    Returns:
        state:  (15,) one minute later.
    """
    k1 = compute_derivatives(x, cho_mg, ins, params, Dbar, mod)
    k2 = compute_derivatives(x + 0.5 * k1, cho_mg, ins, params, Dbar, mod)
    k3 = compute_derivatives(x + 0.5 * k2, cho_mg, ins, params, Dbar, mod)
    k4 = compute_derivatives(x + k3, cho_mg, ins, params, Dbar, mod)
    return x + (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0

