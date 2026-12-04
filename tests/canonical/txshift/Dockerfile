# The txshift 0.4.0 comparator of two-phase-tmle's shift family (X7 study S3).
# txshift is installed from its CRAN source tarball, checked by hash; its imports come from the
# base image's dated CRAN snapshot. The runner hands txshift every nuisance through its external
# routes, so neither hal9001 nor haldensify fits anything here (both are hard imports).
FROM rocker/r-ver:4.5.2@sha256:fd4ccdd3a4a6f7ef805e2daeee2a0fe3bf126bc231f36351223baecf5a595a4c

ARG TXSHIFT_VERSION=0.4.0
ARG TXSHIFT_SHA256=b7d06e0dafcc0aecfececf70a794421d76968290d061453b43f25f737d15bc90

RUN install2.r --error --skipinstalled \
      data.table stringr assertthat mvtnorm hal9001 haldensify lspline ggplot2 scales \
      latex2exp Rdpack \
    && Rscript -e "u <- sprintf('https://cran.r-project.org/src/contrib/%s/txshift_${TXSHIFT_VERSION}.tar.gz', c('.', 'Archive/txshift')); ok <- FALSE; for (x in u) if (!ok) ok <- tryCatch({download.file(x, '/tmp/txshift.tar.gz', mode = 'wb'); TRUE}, error = function(e) FALSE); stopifnot(ok)" \
    && echo "${TXSHIFT_SHA256}  /tmp/txshift.tar.gz" | sha256sum -c - \
    && R CMD INSTALL /tmp/txshift.tar.gz \
    && Rscript -e "stopifnot(as.character(packageVersion('txshift')) == '${TXSHIFT_VERSION}')" \
    && rm /tmp/txshift.tar.gz

ENV TXSHIFT_VERSION=${TXSHIFT_VERSION}
WORKDIR /work
ENTRYPOINT ["Rscript"]
