# The medshift runner of mediation-incremental (plan X5 5.4, 5.5), a declared placeholder.
#
# The comparator is pending: the study driver never starts this runner.  The comparator change
# replaces this file with the runner that fits medshift at the pinned commit on the study's S0
# samples.  Until then it refuses, so that no run can read a placeholder as a result.
stop(
  "the mediation-incremental medshift runner is a placeholder until the comparator change ",
  "(plan X5 5.5)",
  call. = FALSE
)
