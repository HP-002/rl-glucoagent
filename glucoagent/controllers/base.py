class Policy:
    """Interface for anything that picks an action for `PatientEnv`.

    Controllers (like basal-bolus) and learned agents can both follow this, so the
    same evaluation loop works for all of them.
    """

    def reset(self):
        """Called at the start of each episode. Clear any internal state here."""

    def act(self, obs, info):
        """Return the action for the next step.

        Args:
            obs: observation from the environment
            info: info dict from the environment

        Returns:
            An action that fits the environment's action space.
        """
        raise NotImplementedError
