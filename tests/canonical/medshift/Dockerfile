# The medshift comparator of mediation-incremental (plan X5 5.4, 5.5), a declared placeholder.
#
# medshift is pinned at commit 0ae0572fc5e37a8595b798909057afbc48304236 (plan X5, "Comparators,
# pinned as decided"); it fits the IPSI effects on law S0 only, since it has no Z.  The
# comparator change, which runs in a later local phase, adds the archive's sha256 and the
# package dependencies, builds this image and replaces the runner.  Until then the comparator
# is pending: the study driver starts no container and the manifest records these bytes as the
# declared reference sources.
FROM rocker/r-ver:4.5.2@sha256:fd4ccdd3a4a6f7ef805e2daeee2a0fe3bf126bc231f36351223baecf5a595a4c

RUN Rscript -e "download.file('https://github.com/nhejazi/medshift/archive/0ae0572fc5e37a8595b798909057afbc48304236.tar.gz', '/tmp/medshift.tar.gz', mode = 'wb')" \
    && R CMD INSTALL /tmp/medshift.tar.gz \
    && rm /tmp/medshift.tar.gz

WORKDIR /work
ENTRYPOINT ["Rscript"]
