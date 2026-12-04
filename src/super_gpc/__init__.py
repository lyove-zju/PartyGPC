"""SuperGPC training for the Unitree G1 29-DoF on MJLab."""

# Import MJLab first: it loads ``mjlab.tasks`` plugins (including this package's
# tasks) on import, which must not run while one of our modules is half-built.
import mjlab  # noqa: F401
