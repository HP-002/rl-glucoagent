"""
Carbohydrate Tracker

Additional device to keep track of carbohydrate intake for announced meals.
"""

class CarbTracker:
    def __init__(self, absorb_duration=180.0):
        self.absorb_duration = absorb_duration
        self.meals = []

    def reset(self):
        self.meals = []

    def add(self, current_t, grams):
        """Adds the meal to the list of meals.
                
        Args:
            current_t: current time for the dosage.
            grams: grams of carbohydrates given.
        """
        if grams > 0:
            self.meals.append((current_t, grams))

    def cob(self, now):
        """Returns the carbs on board right now. Simple linear absorption is followed unlike
        exponential for insulin. Will be wrong if patient forgets to add the meal.
                
        Args:
            now: current time.
        
        Returns:
            grams of carbohydrates.
        """
        self.meals = [(t, g) for t, g in self.meals if now - t < self.absorb_duration]
        return sum(g * min(1.0, 1 - (now - t) / self.absorb_duration) for t, g in self.meals)