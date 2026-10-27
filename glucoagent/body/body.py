import numpy as np

from glucoagent.body.params import load_patient, param_array
from glucoagent.body.body_equations import EX_PARAM_NAMES, G_P, G_T, G_S, Q_STO1, Q_STO2, NEUTRAL_MODS, rk4_minute


class Body:
    """Single Patient's Body"""

    def __init__(self, name, beta_ex=0.03, gamma_ex=1.2, tau_h=10.0, tau_th=180.0, eat_rate=5.0):
        """Load the patient, params (36,) and initial x0 (15,)."""
        self.patient = load_patient(name)
        self.therapy = self.patient.therapy

        # Additional exercise params
        ex = {"beta_ex": beta_ex, "gamma_ex": gamma_ex, "tau_h": tau_h, "tau_th": tau_th}
        self.params = np.array(param_array(self.patient) + [ex[n] for n in EX_PARAM_NAMES], dtype=np.float64)
        self.x0 = np.array(list(self.patient.x0) + [0.0, 0.0], dtype=np.float64)

        self.x = self.x0.copy()

        self.Vg = self.patient.params["Vg"]
        self.BW = self.patient.params["BW"]

        self.eat_rate = eat_rate    # grams of carbs eaten per minute
        self.plate = 0.0            # Food to be eaten
        self.last_cho = 0.0         # Carbs eaten in last minute
        self.food_taken = 0.0       # grams eaten in current meal
        self.last_qsto = self.x[Q_STO1] + self.x[Q_STO2]    # food in stomach when current meal starts

        self.reset()

    def reset(self, start_bg=None):
        """Reset back to initial x0. If `start_bg` (mg/dL) is given, then scale `g_p`, `g_t`,
        `g_s` so that `bg` is same as `start_bg`.

        Args:
            start_bg: Defaults to `None`. Used to scale `g_p`, `g_t`, `g_s`
        """
        self.x = self.x0.copy()
        if start_bg is not None:
            if start_bg <= 0:
                raise ValueError(f"start_bg should be > 0: {start_bg}")
            self.x[[G_P, G_T, G_S]] *= start_bg / self.bg

        self.plate = 0.0 
        self.last_cho = 0.0
        self.food_taken = 0.0
        self.last_qsto = self.x[Q_STO1] + self.x[Q_STO2]

    def eat(self, grams):
        """Add carbs to the plate."""
        if grams < 0:
            raise ValueError(f"grams shoul be >= 0, got {grams}")
        self.plate += grams

    def step_minute(self, insulin_u_per_min, mod=NEUTRAL_MODS):
        """Eat and update meal, convert units, RK4 forward 1 min. 
        
        Args:
            insulin_u_per_min: insulin use per min
            mod: Modifiers
        Returns:
            grams eaten
        """
        if insulin_u_per_min < 0:
            raise ValueError(f"insulin_u_per_min should be >= 0: {insulin_u_per_min}")

        # Eat
        cho = min(self.eat_rate, self.plate)
        self.plate -= cho

        # New meal starts
        if cho > 0 and self.last_cho <= 0:
            self.last_qsto = self.x[Q_STO1] + self.x[Q_STO2]
            self.food_taken = 0.0
        if cho > 0:
            self.food_taken += cho
        self.last_cho = cho

        # Convert insulin
        ins = insulin_u_per_min * 6000 / self.BW    # U/min -> pmol/kg/min

        # Step forward
        self.x = rk4_minute(self.x, cho * 1000, ins, self.params, self.dbar, mod)
        
        return cho

    @property
    def bg(self): 
        return self.x[G_P] / self.Vg    # mg/dL

    @property
    def g_sub(self):
        return self.x[G_S] / self.Vg    # mg/dL

    @property
    def dbar(self):
        return self.last_qsto + self.food_taken * 1000  # mg

    @property
    def basal_u_per_min(self):
        return self.therapy.basal_u_per_h / 60  # U/min
