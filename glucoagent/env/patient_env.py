import copy
from collections import deque

import numpy as np

import gymnasium as gym

from glucoagent.body.body import Body
from glucoagent.cgm.cgm import CGM
from glucoagent.tracker.insulin_tracker import InsulinTracker
from glucoagent.tracker.carb_tracker import CarbTracker
from glucoagent.meal.meals import make_meals, MINUTES_PER_DAY
from glucoagent.patients.planner import DayPlanner
from glucoagent.env.actions import make_action_space, basal_step, action_to_units, raw_action, is_clipped
from glucoagent.env.observation import make_observation_space, build_obs, CGM_HISTORY, INSULIN_HISTORY, DECISION_STEP_MIN
from glucoagent.env.rewards import compute_reward, is_terminal, risk, terminal_reason

IOB_WARMUP_MIN = 300    # Minutes basal runs in body before the episode starts (5 hrs)

class PatientEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(self, 
                 patient_name="adult#001", 
                 action_mode="discrete", 
                 n_days=1, 
                 cgm_noise="AR1",
                 persona=None, 
                 start_hour=0, 
                 start_bg_range=(80, 200), 
                 warmup_min=120,
                 body_seed=42,
                 cgm_seed=42):
        """One single patient.

        Args:
            patient_name: virtual patient from data e.g. "adult#001"
            action_mode: Action space. Can be "discrete" or "continuous".
            n_days: Length of episode in days
            cgm_noise: Noise added to CGM reading. Can be "AR1" or "none".
            persona: Used for meals which come from its DayPlanner.
            start_hour: start hour of the episode
            start_bg_range: starting blood glucose is drawn uniformly from this range (mg/dL).
            warmup_min: minutes on basal before the episode to fill the CGM history
            body_seed: Seed for Body
            cgm_seed: Seed for CGM device
        """
        self.patient_name = patient_name
        self.action_mode = action_mode
        self.n_days = n_days
        self.cgm_noise = cgm_noise
        self.start_hour = start_hour
        self.start_bg_range = start_bg_range
        self.warmup_min = warmup_min
        self.persona = persona
        self.planner = DayPlanner(persona) if persona is not None else None

        self.body = Body(patient_name)
        self.therapy = self.body.therapy
        self.basal_step_u = basal_step(self.therapy.basal_u_per_h, DECISION_STEP_MIN)

        # Seeds and RNGs
        self.body_seed = body_seed
        self.body_rng = np.random.default_rng(seed=body_seed)
        self.cgm_seed = cgm_seed
        self.cgm_rng = np.random.default_rng(seed=cgm_seed)

        # Devices
        self.insulin_tracker = InsulinTracker()
        self.carbs_tracker = CarbTracker()
        self.cgm = CGM(self.cgm_rng, self.cgm_noise)
        
        self.cgm_hist = deque(maxlen=CGM_HISTORY) # Last CGM readings (mg/dL)
        self.ins_hist = deque([self.basal_step_u] * INSULIN_HISTORY, maxlen=INSULIN_HISTORY) # Last insulin doses (U)        

        # Episode states
        self.t_start = start_hour * 60
        self.t = start_hour * 60
        self.t_end = self.t_start + (self.n_days * MINUTES_PER_DAY)

        # Meals
        if self.planner is not None:
            self.meals = self.planner.make_meals(self.body_rng, self.t_start, self.n_days)
        else:
            self.meals = make_meals(self.body_rng, self.t_start, self.n_days)
        self.meal_idx = 0

        self.last_dose = 0.0        # Insulin delivered in last step (U)
        self.carbs_eaten = 0.0      # True carbs eaten in last step (g)
        self.carbs_now = 0          # Carbs announced for next step (g)
        self.last_meal_time = None  # Time of last announced meal
        self.last_meal_carbs = 0    # Carbs of last announced meal (g)
        self.last_action = None     # Raw action of last step
        self.last_clipped = False   # True if the last continuous action was clipped
        self.last_reward = None     # Reward of last step

        self.action_space = make_action_space(action_mode)
        self.observation_space = make_observation_space()

        # Reset body and devices
        start_bg = self.body_rng.uniform(*self.start_bg_range)
        self.start_bg = float(start_bg)
        self.body.reset(start_bg)
        self.insulin_tracker.reset()
        self.carbs_tracker.reset()
        self.cgm.reset()

        # Fill CGM history with Basal
        for minute in range(1, self.warmup_min + 1):
            self.body.step_minute(self.body.basal_u_per_min)
            if minute % self.cgm.sample_rate == 0:
                self.cgm_hist.append(self.cgm.measure(self.body.g_sub))

        # Fill Insulin history with basal
        for t in range(self.t_start - IOB_WARMUP_MIN, self.t_start, DECISION_STEP_MIN):
            self.insulin_tracker.add(t, self.basal_step_u)

        # Announce meal initially
        self._announce()


    def _get_obs(self):
        since_meal = None if self.last_meal_time is None else self.t - self.last_meal_time
        return build_obs(list(self.cgm_hist), 
                         list(self.ins_hist),
                         self.insulin_tracker.iob(self.t), 
                         self.carbs_tracker.cob(self.t), 
                         self.carbs_now,
                         since_meal, 
                         self.last_meal_carbs, 
                         self.t,
                         self.therapy.basal_u_per_h, 
                         self.basal_step_u, 
                         self.therapy.cr)

    def _get_info(self):
        return {
            "action": self.last_action,
            "clipped": self.last_clipped,
            "reward": self.last_reward,
            "terminal_reason": terminal_reason(self.body.bg),
            "cgm_noise": float(self.cgm_hist[-1] - self.body.g_sub),
            "cgm": self.cgm_hist[-1],
            "carbs_announced_g": self.carbs_now,
            "basal_u_per_h": self.therapy.basal_u_per_h,
            "cr": self.therapy.cr,
            "cf": self.therapy.cf,
            "iob": self.insulin_tracker.iob(self.t),
            "cob": self.carbs_tracker.cob(self.t),
            "dose_u": self.last_dose,
            "bg": self.body.bg,
            "g_sub": self.body.g_sub,
            "risk": risk(self.body.bg),
            "carbs_eaten_g": self.carbs_eaten,
            "sim_minute": self.t,
            "patient": self.patient_name,
            "persona": self.persona.id if self.persona is not None else None,
        }

    def _get_reset_info(self):
        """Info returned by `reset()` plus the fixed episode metadata (start, seeds and the full meal plan)."""
        info = self._get_info()
        info.update({
            "start_bg": self.start_bg,
            "start_hour": self.t_start // 60,
            "t_start": self.t_start,
            "t_end": self.t_end,
            "body_seed": self.body_seed,
            "cgm_seed": self.cgm_seed,
            # Each meal: {"time", "name", "carbs", "announced", "foods"}
            "meals": copy.deepcopy(self.meals),
        })
        return info

    def _announce(self):
        """Announce meals."""
        self.carbs_now = 0
        for meal in self.meals:
            if self.t <= meal["time"] < self.t + DECISION_STEP_MIN and meal["announced"] > 0:
                self.carbs_now += meal["announced"]
                self.carbs_tracker.add(meal["time"], meal["announced"])
                self.last_meal_time = meal["time"]
                self.last_meal_carbs = meal["announced"]

    def reset(self, seed=None, options=None):
        """Resets the environment. Options can be `{"start_hour", "start_bg"}`"""
        super().reset(seed=seed)
        options = options or {}

        # Seeds
        self.body_rng = np.random.default_rng(self.body_seed)
        self.cgm = CGM(np.random.default_rng(self.cgm_seed), noise=self.cgm_noise)

        # History
        self.cgm_hist = deque(maxlen=CGM_HISTORY)
        self.ins_hist = deque([self.basal_step_u] * INSULIN_HISTORY, maxlen=INSULIN_HISTORY)

        # Episode states
        start_hour = options.get("start_hour", self.start_hour)
        if start_hour is None:
            start_hour = int(self.body_rng.integers(0, 24))

        self.t_start = self.t = start_hour * 60
        self.t_end = self.t_start + self.n_days * MINUTES_PER_DAY

        # Meals
        if self.planner is not None:
            self.meals = self.planner.make_meals(self.body_rng, self.t_start, self.n_days)
        else:
            self.meals = make_meals(self.body_rng, self.t_start, self.n_days)
        self.meal_idx = 0
        
        self.last_dose = 0.0
        self.carbs_eaten = 0.0
        self.last_meal_time = None
        self.last_meal_carbs = 0
        self.last_action = None
        self.last_clipped = False
        self.last_reward = None

        start_bg = options.get("start_bg")
        if start_bg is None:
            start_bg = self.body_rng.uniform(*self.start_bg_range)
        self.start_bg = float(start_bg)

        # Reset body and devices
        self.body.reset(start_bg)
        self.insulin_tracker.reset()
        self.carbs_tracker.reset()
        self.cgm.reset()

        # Fill CGM history with Basal
        for minute in range(1, self.warmup_min + 1):
            self.body.step_minute(self.body.basal_u_per_min)
            if minute % self.cgm.sample_rate == 0:
                self.cgm_hist.append(self.cgm.measure(self.body.g_sub))

        # Fill Insulin history with basal
        for t in range(self.t_start - IOB_WARMUP_MIN, self.t_start, DECISION_STEP_MIN):
            self.insulin_tracker.add(t, self.basal_step_u)

        # Announce meal initially
        self._announce()

        return self._get_obs(), self._get_reset_info()

    def step(self, action):
        """One step forward in evironment. One step forward is equal to 10 min (`DECISION_STEP_MIN`)
        forward for the body.
        
        For Each minute
         - A meal is added to the body if eaten and eaten at 5g per min rate.
         - Body variables are updated for stepping forward in time in 1 min.

        Every 5 minutes, a CGM measurement is recorded and added to the history.
        After every step, a meal is announced to the CarbTracker if possible.
        """
        # convert action to units of insulin dosage
        dose = action_to_units(action, self.action_mode, self.basal_step_u)
        self.last_action = raw_action(action, self.action_mode)
        self.last_clipped = is_clipped(action, self.action_mode)
        # Spread dose evenly per min
        per_min = dose / DECISION_STEP_MIN 

        self.carbs_eaten = 0.0

        # Loop each minute
        for _ in range(DECISION_STEP_MIN):
            # Eat meal if possible and update meal index
            while self.meal_idx < len(self.meals) and self.meals[self.meal_idx]["time"] <= self.t:
                self.body.eat(self.meals[self.meal_idx]["carbs"])
                self.meal_idx += 1

            # Update the body variables by stepping 1 minute forward
            # Also, the meal is eaten at the rate of 5g per minute
            self.carbs_eaten += self.body.step_minute(per_min)

            self.t += 1

            # Measure CGM reading
            if (self.t - self.t_start) % self.cgm.sample_rate == 0:
                self.cgm_hist.append(self.cgm.measure(self.body.g_sub))

        # Add the dose to the tracker and history
        self.insulin_tracker.add(self.t - DECISION_STEP_MIN, dose)
        self.ins_hist.append(dose)
        self.last_dose = dose

        # Record Actual Blood Glucose
        bg = self.body.bg

        # Compute episode metrics
        reward = float(compute_reward(bg))
        terminated = bool(is_terminal(bg))
        truncated = not terminated and self.t >= self.t_end
        self.last_reward = reward

        # Announce meal if any
        self._announce()

        return self._get_obs(), reward, terminated, truncated, self._get_info()

    def render(self):
        pass