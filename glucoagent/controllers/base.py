from abc import ABC, abstractmethod


class Policy(ABC):
    """Interface for anything that picks insulin doses in `PatientEnv`."""

    def reset(self):
        pass

    @abstractmethod
    def act(self, obs, info):
        """Returns the action for the given observation and info."""
        