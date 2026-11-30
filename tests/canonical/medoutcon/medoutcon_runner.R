# The medoutcon runner of mediation-static (plan X5 5.5), a declared placeholder.
#
# The comparator is pending: the study driver never starts this runner.  The comparator change
# replaces this file with the runner that fits medoutcon at the pinned commit on the study's
# S and S0 samples.  Until then it refuses, so that no run can read a placeholder as a result.
stop(
  "the mediation-static medoutcon runner is a placeholder until the comparator change ",
  "(plan X5 5.5)",
  call. = FALSE
)
