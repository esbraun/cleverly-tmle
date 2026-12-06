# The medoutcon comparator of mediation-static (X135; plan X5 5.5).
#
# medoutcon is pinned at commit 307b576790e52c70d05fef8af00e9a88a2147e06 (plan X5, "Comparators,
# pinned as decided"), version 0.2.5.  Its learner framework sl3 is not on CRAN; it is pinned at
# commit 4bb008e655592123e11cc0135fa1c52d19d2e37a (version 1.4.5, the tlverse r-universe build of
# 2026-11-08).  GitHub archives are content-pinned by commit; the cloud cannot download them to
# record their sha256, so the build prints each archive's sha256 into its log, and the run log
# keeps it.  Every other dependency is CRAN at the image's snapshot.  speedglm is in neither
# package's DESCRIPTION, but medoutcon's default Lrnr_glm_fast (its d learner, and q and r on the
# natural effects) needs it.
FROM rocker/r-ver:4.5.2@sha256:fd4ccdd3a4a6f7ef805e2daeee2a0fe3bf126bc231f36351223baecf5a595a4c

# igraph (an sl3 import) comes as a binary from the image's package manager snapshot and links
# GLPK, GMP and libxml2, which the rocker base does not ship.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libglpk40 libgmp10 libxml2 \
    && rm -rf /var/lib/apt/lists/*

RUN install2.r --error --skipinstalled \
      R6 data.table assertthat tibble dplyr zeallot scales stringr origami glm2 \
      uuid BBmisc delayed digest Rdpack ggplot2 caret ROCR speedglm \
    && Rscript -e "download.file('https://github.com/tlverse/sl3/archive/4bb008e655592123e11cc0135fa1c52d19d2e37a.tar.gz', '/tmp/sl3.tar.gz', mode = 'wb')" \
    && sha256sum /tmp/sl3.tar.gz \
    && R CMD INSTALL /tmp/sl3.tar.gz \
    && Rscript -e "download.file('https://github.com/nhejazi/medoutcon/archive/307b576790e52c70d05fef8af00e9a88a2147e06.tar.gz', '/tmp/medoutcon.tar.gz', mode = 'wb')" \
    && sha256sum /tmp/medoutcon.tar.gz \
    && R CMD INSTALL /tmp/medoutcon.tar.gz \
    && Rscript -e "stopifnot(as.character(packageVersion('sl3')) == '1.4.5', as.character(packageVersion('medoutcon')) == '0.2.5')" \
    && rm /tmp/sl3.tar.gz /tmp/medoutcon.tar.gz

WORKDIR /work
ENTRYPOINT ["Rscript"]
