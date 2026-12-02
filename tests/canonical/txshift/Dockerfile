# The txshift 0.3.8 comparator of two-phase-tmle (X7 study S3), declared before S3 lands.
# A placeholder: the S3 change pins sl3 and hal9001 to the commits it fits with and adapts
# run_txshift.R to them; the gated two-phase-tmle record names this image and runner only as
# its pending comparator's declared sources.
FROM rocker/r-ver:4.5.2@sha256:fd4ccdd3a4a6f7ef805e2daeee2a0fe3bf126bc231f36351223baecf5a595a4c

ARG TXSHIFT_VERSION=0.3.8

RUN install2.r --error --skipinstalled remotes data.table \
    && Rscript -e "remotes::install_version('hal9001', upgrade = 'never', dependencies = NA)" \
    && Rscript -e "remotes::install_github('tlverse/sl3', upgrade = 'never', dependencies = NA)" \
    && Rscript -e "remotes::install_version('txshift', version = '${TXSHIFT_VERSION}', upgrade = 'never', dependencies = NA)" \
    && Rscript -e "stopifnot(as.character(packageVersion('txshift')) == '${TXSHIFT_VERSION}')"

ENV TXSHIFT_VERSION=${TXSHIFT_VERSION}
WORKDIR /work
ENTRYPOINT ["Rscript"]
