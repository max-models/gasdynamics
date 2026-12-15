"""The scope-profiler tag of gasdynamics's profiling regions.

The regions are opt-in: :mod:`gasdynamics` registers the tag on import, so they
record nothing unless the application enables it, e.g. with
``scope_profiler.setup(enable_tags=["gasdynamics"])``.
"""

#: Tags of every gasdynamics region; the first is the opt-in tag.
PROFILE_TAGS = ("gasdynamics",)
